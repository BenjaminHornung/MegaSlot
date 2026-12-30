#pragma once
// ============================================================================
// Wave-79: mFlashKV-GPU (4-Way Set-Associative Pure-GPU CLOCK VRAM KV Cache)
//        + Fused EDEN-K4V2 / Uniform-K4V2 -> BF16 Pre-Dequant Gather
//
// Design properties:
//   - Fits strictly inside <= 66 MiB (default: 8L x 8,192 sets x 4 ways x 240 B
//     = 62.752 MiB incl. tags, epoch/meta, clock hands, per-layer miss lists, and
//     per-layer control blocks), co-existing inside the 72 MiB d_vram_idx_slab_
//     alongside GpuSid64 (9.248 MiB free; or 4,096 sets = 31.377 MiB leaving
//     40.623 MiB free for 2M+ token GpuSid64!).
//   - Configurable via MFlashKvGpuConfig (power-of-2 sets, 1..16 layers,
//     slot_bytes in {224, 240, 256}).
//   - Zero CPU syncs, zero cudaMemcpyAsync / cudaMemsetAsync, zero __device__
//     mutable globals, zero Arg::Opaque (AQL-2Q & hipGraph 100% compatible).
//   - O(1) sequence reset / truncate_to via 1-kernel per-layer epoch bump
//     (22-bit epoch = 4,194,303 resets; wraparound triggers lock-free per-owner
//     slice wipe with force_miss=1 — zero stale hits, zero 66 MiB memset).
//   - Race-free 2-phase lookup/fill/install:
//       Phase 1 (probe_gather): strictly READ-ONLY on kv_pool/tag/clock_hand.
//         Hits stream from VRAM (800+ GB/s); misses stream once from pinned
//         DDR5 via 16-B coalesced global_load_b128 ... slc dlc and append
//         {slot, row_idx} to the layer's miss list.
//       Phase 2 (admit_misses): static set-modulo owner waves ((set & (G-1)) == b)
//         are sole writers to their disjoint sets -> 0 spinlocks, 0 torn 240-B
//         rows, duplicate suppression, 2-pass CLOCK + step-hit shield.
//   - Fused EDEN-K4V2 / Uniform-K4V2 -> BF16 pre-dequant gather matching
//     nemochonk_kernels.cu bit-for-bit (both rotated space and full inverse
//     FWHT-256 + Rademacher original space) so V4 m=1..3 skip 3x dequant.
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#if defined(__CUDACC__) || defined(__HIPCC__) || defined(NEFON_MFLASHKV_GPU_WITH_RUNTIME)
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

#if defined(__CUDACC__) || defined(__HIPCC__)
#define MFLASHKV_HD __host__ __device__ __forceinline__
#else
#define MFLASHKV_HD inline
#endif

namespace hf {
namespace nemochonk {
namespace mflashkv_gpu {

// ----------------------------------------------------------------------------
// Constants
// ----------------------------------------------------------------------------
inline constexpr uint32_t kWays                = 4u;
inline constexpr uint32_t kDefaultLayers       = 8u;
inline constexpr uint32_t kMaxLayers           = 16u;
inline constexpr uint32_t kDefaultSets         = 8192u;
inline constexpr uint32_t kMinSets             = 64u;
inline constexpr uint32_t kDefaultSlotBytes    = 240u; // 15 x uint4: lossless for both EDEN & Uniform K4V2
inline constexpr uint32_t kCompactEdenBytes    = 224u; // 14 x uint4: lossless for EDEN-K4V2 only
inline constexpr uint32_t kExternalRowBytes    = 256u; // 16 x uint4: engine kv_cache row stride
inline constexpr uint32_t kDefaultMaxMisses    = 8192u;
inline constexpr uint32_t kDefaultOwnerBlocks  = 256u;
inline constexpr uint32_t kHeadDim             = 256u;
inline constexpr size_t   kMaxBudgetBytes      = 66ULL << 20; // 66.000 MiB hard target inside 72 MiB slab
inline constexpr size_t   kSlabTotalBytes      = 72ULL << 20; // 72.000 MiB d_vram_idx_slab_

// Tag encoding (uint32_t):
//   [31]    valid (1 = occupied, 0 = empty; tag == 0 is always invalid)
//   [30:27] layer_id (0..15)
//   [26:0]  row_idx (0..134,217,727 — covers 16x over 8M context)
inline constexpr uint32_t kTagValidBit         = 0x80000000u;
inline constexpr uint32_t kTagLayerShift       = 27u;
inline constexpr uint32_t kTagLayerMask        = 0x0Fu;
inline constexpr uint32_t kTagRowMask          = 0x07FFFFFFu;
inline constexpr int32_t  kMaxCacheableRowIdx  = static_cast<int32_t>(kTagRowMask); // 134,217,727

// Meta encoding (uint32_t):
//   Legacy (NOPE_FAS=false):
//     [31:10] epoch (22 bits: 1..4,194,303; 0 = invalid/empty)
//     [9:1]   step_stamp (9 bits: 0..511, shields lines hit in current step)
//     [0]     ref (1 bit: CLOCK reference bit)
//   NoPE-FAS Priority-CLOCK (NOPE_FAS=true, 0 B extra slab VRAM!):
//     [31:10] epoch (22 bits: unchanged)
//     [9:8]   prio (2 bits: 0..3, quantized |<k, u_l>| affinity; 3 = pin sink/hub)
//     [7:1]   step_stamp (7 bits: 0..127, shields lines hit in current step)
//     [0]     ref (1 bit: CLOCK reference bit)
inline constexpr uint32_t kMetaRefBit          = 0x00000001u;
inline constexpr uint32_t kMetaStepShift       = 1u;
inline constexpr uint32_t kMetaStepMask        = 0x000001FFu;
inline constexpr uint32_t kMetaPrioStepMask    = 0x0000007Fu;
inline constexpr uint32_t kMetaPrioShift       = 8u;
inline constexpr uint32_t kMetaPrioMask        = 0x00000003u;
inline constexpr uint32_t kMetaEpochShift      = 10u;
inline constexpr uint32_t kMetaEpochMask       = 0x003FFFFFu; // 4,194,303

// Dyadic |<k, u_l>| thresholds mapping FP32 affinity into 2-bit priority {0..3}.
// Separates unit-norm QK-normed keys (cos = 0.1/0.35/0.6/0.9 -> 0/1/2/3) while
// preserving high-energy attention sinks (||k|| >> 1 -> prio 3).
inline constexpr float    kNopeFasPrioT1       = 0.25f;
inline constexpr float    kNopeFasPrioT2       = 0.50f;
inline constexpr float    kNopeFasPrioT3       = 0.75f;

// Exact EDEN-K4V2 constants matching nemochonk_kernels.cu:15120-15155 verbatim.
inline constexpr uint32_t kEdenRoleKey         = 0x4B455931u; // "KEY1"
inline constexpr uint32_t kEdenRoleValue       = 0x56414C31u; // "VAL1"
inline constexpr uint64_t kEdenDefaultSeed     = 0x4544454E5F4B5631ULL; // "EDEN_KV1"

inline constexpr float kEdenLloydMax2b[4] = {
    -1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f
};

inline constexpr float kEdenLloydMax4b[16] = {
    -2.7325896f, -2.0690172f, -1.6180464f, -1.2562312f,
    -0.9423405f, -0.6567591f, -0.3880483f, -0.1283950f,
     0.1283950f,  0.3880483f,  0.6567591f,  0.9423405f,
     1.2562312f,  1.6180464f,  2.0690172f,  2.7325896f
};

// ----------------------------------------------------------------------------
// Alignment & bit-packing helpers (host + device)
// ----------------------------------------------------------------------------
MFLASHKV_HD constexpr size_t align_up_256(size_t n) noexcept {
    return (n + 255ULL) & ~255ULL;
}

MFLASHKV_HD constexpr bool is_pow2_u32(uint32_t x) noexcept {
    return x != 0u && (x & (x - 1u)) == 0u;
}

MFLASHKV_HD constexpr uint32_t set_shift_for(uint32_t sets_per_layer) noexcept {
    uint32_t s = 0u;
    uint32_t v = sets_per_layer;
    while (v > 1u) {
        v >>= 1u;
        ++s;
    }
    return s;
}

// Exact bijection on every aligned sets_per_layer-token window:
// (u >> shift) ^ (u >> (shift + 8)) is constant inside any aligned [k*S, (k+1)*S)
// range, so zero conflict misses occur within sinks or recent sliding windows.
MFLASHKV_HD constexpr uint32_t hash_set(int32_t row_idx, uint32_t sets_mask, uint32_t sets_shift) noexcept {
    const uint32_t u = static_cast<uint32_t>(row_idx);
    return (u ^ (u >> sets_shift) ^ (u >> (sets_shift + 8u))) & sets_mask;
}

MFLASHKV_HD constexpr bool row_idx_cacheable(int32_t row_idx) noexcept {
    return row_idx >= 0 && row_idx <= kMaxCacheableRowIdx;
}

MFLASHKV_HD constexpr uint32_t pack_tag(uint32_t layer_id, int32_t row_idx) noexcept {
    return kTagValidBit
         | ((layer_id & kTagLayerMask) << kTagLayerShift)
         | (static_cast<uint32_t>(row_idx) & kTagRowMask);
}

MFLASHKV_HD constexpr uint32_t pack_meta(uint32_t epoch, uint32_t step_stamp, uint32_t ref_bit) noexcept {
    return ((epoch & kMetaEpochMask) << kMetaEpochShift)
         | ((step_stamp & kMetaStepMask) << kMetaStepShift)
         | (ref_bit & kMetaRefBit);
}

MFLASHKV_HD constexpr uint32_t meta_epoch(uint32_t m) noexcept {
    return (m >> kMetaEpochShift) & kMetaEpochMask;
}

MFLASHKV_HD constexpr uint32_t meta_step(uint32_t m) noexcept {
    return (m >> kMetaStepShift) & kMetaStepMask;
}

MFLASHKV_HD constexpr uint32_t meta_ref(uint32_t m) noexcept {
    return m & kMetaRefBit;
}

MFLASHKV_HD constexpr uint32_t pack_meta_prio(
    uint32_t epoch, uint32_t step_stamp, uint32_t prio2, uint32_t ref_bit) noexcept {
    return ((epoch & kMetaEpochMask) << kMetaEpochShift)
         | ((prio2 & kMetaPrioMask) << kMetaPrioShift)
         | ((step_stamp & kMetaPrioStepMask) << kMetaStepShift)
         | (ref_bit & kMetaRefBit);
}

MFLASHKV_HD constexpr uint32_t meta_prio(uint32_t m) noexcept {
    return (m >> kMetaPrioShift) & kMetaPrioMask;
}

MFLASHKV_HD constexpr uint32_t meta_step7(uint32_t m) noexcept {
    return (m >> kMetaStepShift) & kMetaPrioStepMask;
}

MFLASHKV_HD uint32_t nope_fas_score_to_prio2(float abs_dot) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    if (!isfinite(abs_dot)) return 0u;
#else
    if (!std::isfinite(abs_dot)) return 0u;
#endif
    if (abs_dot >= kNopeFasPrioT3) return 3u;
    if (abs_dot >= kNopeFasPrioT2) return 2u;
    if (abs_dot >= kNopeFasPrioT1) return 1u;
    return 0u;
}

// ----------------------------------------------------------------------------
// Per-layer control block (256 B cacheline-isolated: zero false sharing)
// ----------------------------------------------------------------------------
struct alignas(256) MFlashKvLayerCtrl {
    uint32_t epoch;              // valid non-zero epoch in [1..kMetaEpochMask]
    uint32_t step_seq;           // incremented by admit_misses once all owner blocks finish (release)
    int32_t  miss_cnt[2];        // ping-ponged by step_seq & 1u
    uint32_t admit_done_cnt;     // barrier-free block completion counter for admit_misses
    uint32_t force_miss;         // 1 only on 1-in-4.19M epoch wraparound until slices wiped
    uint32_t last_misses;        // telemetry: miss count from last completed step
    uint32_t miss_overflow_cnt;  // telemetry: count of steps where miss_cnt > max_misses
    uint32_t epoch_bumps;        // telemetry: cumulative O(1) epoch invalidations
    uint32_t force_miss_skipped; // 1 if any admit_misses owner skipped wraparound wipe via early_stop
    uint32_t pad[54];
};
static_assert(sizeof(MFlashKvLayerCtrl) == 256, "MFlashKvLayerCtrl must be 256 B");

// ----------------------------------------------------------------------------
// Configurable slab layout calculator (host + device)
// ----------------------------------------------------------------------------
struct MFlashKvGpuConfig {
    uint32_t num_layers           = kDefaultLayers;
    uint32_t sets_per_layer       = kDefaultSets;
    uint32_t slot_bytes           = kDefaultSlotBytes;
    uint32_t max_misses_per_layer = kDefaultMaxMisses;
    size_t   budget_bytes         = kMaxBudgetBytes;
};

struct MFlashKvGpuLayout {
    bool     valid                = false;
    uint32_t num_layers           = 0u;
    uint32_t sets_per_layer       = 0u;
    uint32_t sets_mask            = 0u;
    uint32_t sets_shift           = 0u;
    uint32_t ways                 = kWays;
    uint32_t slot_bytes           = 0u;
    uint32_t max_misses_per_layer = 0u;
    size_t   lines_per_layer      = 0u;
    size_t   total_lines          = 0u;
    size_t   total_sets           = 0u;

    size_t   pool_off             = 0u;
    size_t   pool_bytes           = 0u;
    size_t   tags_off             = 0u;
    size_t   tags_bytes           = 0u;
    size_t   meta_off             = 0u;
    size_t   meta_bytes           = 0u;
    size_t   clock_off            = 0u;
    size_t   clock_bytes          = 0u;
    size_t   miss_off             = 0u;
    size_t   miss_bytes           = 0u;
    size_t   ctrl_off             = 0u;
    size_t   ctrl_bytes           = 0u;
    size_t   total_bytes          = 0u;

    // Layer-relative element helpers (host + device safe, zero division).
    MFLASHKV_HD size_t layer_pool_byte_off(uint32_t layer) const noexcept {
        return pool_off + static_cast<size_t>(layer) * lines_per_layer * static_cast<size_t>(slot_bytes);
    }
    MFLASHKV_HD size_t layer_line_off(uint32_t layer) const noexcept {
        return static_cast<size_t>(layer) * lines_per_layer;
    }
    MFLASHKV_HD size_t layer_set_off(uint32_t layer) const noexcept {
        return static_cast<size_t>(layer) * static_cast<size_t>(sets_per_layer);
    }
    MFLASHKV_HD size_t layer_miss_elem_off(uint32_t layer) const noexcept {
        return static_cast<size_t>(layer) * static_cast<size_t>(max_misses_per_layer);
    }
};

MFLASHKV_HD constexpr MFlashKvGpuLayout compute_layout(const MFlashKvGpuConfig& cfg) noexcept {
    MFlashKvGpuLayout l{};
    if (cfg.num_layers == 0u || cfg.num_layers > kMaxLayers) return l;
    if (cfg.sets_per_layer < kMinSets || !is_pow2_u32(cfg.sets_per_layer)) return l;
    if (cfg.slot_bytes != 224u && cfg.slot_bytes != 240u && cfg.slot_bytes != 256u) return l;
    if (cfg.max_misses_per_layer == 0u || cfg.max_misses_per_layer > 65536u) return l;
    if (cfg.budget_bytes == 0u) return l;

    const size_t max_sz = ~size_t(0);
    const size_t lines_per_layer = static_cast<size_t>(cfg.sets_per_layer) * static_cast<size_t>(kWays);
    if (lines_per_layer > max_sz / cfg.num_layers) return l;
    const size_t total_lines = lines_per_layer * static_cast<size_t>(cfg.num_layers);
    const size_t total_sets  = static_cast<size_t>(cfg.sets_per_layer) * static_cast<size_t>(cfg.num_layers);
    if (total_lines > max_sz / cfg.slot_bytes) return l;

    const size_t pool_raw  = total_lines * static_cast<size_t>(cfg.slot_bytes);
    const size_t tags_raw  = total_lines * sizeof(uint32_t);
    const size_t meta_raw  = total_lines * sizeof(uint32_t);
    const size_t clock_raw = total_sets * sizeof(uint32_t);
    const size_t miss_raw  = static_cast<size_t>(cfg.num_layers) * static_cast<size_t>(cfg.max_misses_per_layer) * 8ULL;
    const size_t ctrl_raw  = static_cast<size_t>(cfg.num_layers) * sizeof(MFlashKvLayerCtrl);

    const size_t pool_b  = align_up_256(pool_raw);
    const size_t tags_b  = align_up_256(tags_raw);
    const size_t meta_b  = align_up_256(meta_raw);
    const size_t clock_b = align_up_256(clock_raw);
    const size_t miss_b  = align_up_256(miss_raw);
    const size_t ctrl_b  = align_up_256(ctrl_raw);

    size_t off = 0u;
    if (pool_b > max_sz - off) return l;
    l.pool_off = off; l.pool_bytes = pool_b; off += pool_b;
    if (tags_b > max_sz - off) return l;
    l.tags_off = off; l.tags_bytes = tags_b; off += tags_b;
    if (meta_b > max_sz - off) return l;
    l.meta_off = off; l.meta_bytes = meta_b; off += meta_b;
    if (clock_b > max_sz - off) return l;
    l.clock_off = off; l.clock_bytes = clock_b; off += clock_b;
    if (miss_b > max_sz - off) return l;
    l.miss_off = off; l.miss_bytes = miss_b; off += miss_b;
    if (ctrl_b > max_sz - off) return l;
    l.ctrl_off = off; l.ctrl_bytes = ctrl_b; off += ctrl_b;

    if (off > cfg.budget_bytes) return l;

    l.valid                = true;
    l.num_layers           = cfg.num_layers;
    l.sets_per_layer       = cfg.sets_per_layer;
    l.sets_mask            = cfg.sets_per_layer - 1u;
    l.sets_shift           = set_shift_for(cfg.sets_per_layer);
    l.ways                 = kWays;
    l.slot_bytes           = cfg.slot_bytes;
    l.max_misses_per_layer = cfg.max_misses_per_layer;
    l.lines_per_layer      = lines_per_layer;
    l.total_lines          = total_lines;
    l.total_sets           = total_sets;
    l.total_bytes          = off;
    return l;
}

static_assert(compute_layout(MFlashKvGpuConfig{}).valid,
              "Default 8L x 8192 x 4 x 240 B mFlashKV-GPU layout must fit in 66 MiB");
static_assert(compute_layout(MFlashKvGpuConfig{}).total_bytes <= kMaxBudgetBytes,
              "Default mFlashKV-GPU layout must be <= 66 MiB");

// ----------------------------------------------------------------------------
// Shared 4-way CLOCK victim selector (host + device, bounded & livelock-free)
//
// Returns:
//   already_present = true  -> victim_way is the matching line to refresh (no copy needed)
//   already_present = false -> victim_way is in [0..3] to overwrite
// ----------------------------------------------------------------------------
MFLASHKV_HD uint32_t mflashkv_get4(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t idx) noexcept {
    return (idx == 0u) ? a0 : ((idx == 1u) ? a1 : ((idx == 2u) ? a2 : a3));
}

MFLASHKV_HD void mflashkv_set4(uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint32_t idx, uint32_t v) noexcept {
    if (idx == 0u) a0 = v;
    else if (idx == 1u) a1 = v;
    else if (idx == 2u) a2 = v;
    else a3 = v;
}

MFLASHKV_HD uint32_t clock_select_victim_regs(
    uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3,
    uint32_t& m0, uint32_t& m1, uint32_t& m2, uint32_t& m3,
    uint32_t& hand,
    uint32_t expected_tag,
    uint32_t cur_epoch,
    uint32_t cur_step_stamp,
    bool& already_present) noexcept
{
    already_present = false;
    const uint32_t stamp = cur_step_stamp & kMetaStepMask;

    // 1. Duplicate suppression: if tag already installed in cur_epoch, refresh in place.
    if (t0 == expected_tag && meta_epoch(m0) == cur_epoch) { m0 = pack_meta(cur_epoch, stamp, 1u); already_present = true; return 0u; }
    if (t1 == expected_tag && meta_epoch(m1) == cur_epoch) { m1 = pack_meta(cur_epoch, stamp, 1u); already_present = true; return 1u; }
    if (t2 == expected_tag && meta_epoch(m2) == cur_epoch) { m2 = pack_meta(cur_epoch, stamp, 1u); already_present = true; return 2u; }
    if (t3 == expected_tag && meta_epoch(m3) == cur_epoch) { m3 = pack_meta(cur_epoch, stamp, 1u); already_present = true; return 3u; }

    // 2. Empty or stale-epoch way: take immediately without eviction.
    if (t0 == 0u || meta_epoch(m0) != cur_epoch) return 0u;
    if (t1 == 0u || meta_epoch(m1) != cur_epoch) return 1u;
    if (t2 == 0u || meta_epoch(m2) != cur_epoch) return 2u;
    if (t3 == 0u || meta_epoch(m3) != cur_epoch) return 3u;

    // 3. 2-pass CLOCK sweep with same-step hit shield (pure cmov/select, 0 B scratch!).
    const uint32_t start = hand & 3u;
    const uint32_t cleared_m = pack_meta(cur_epoch, 0u, 0u);
    auto step_pass0 = [&](uint32_t w, bool& found, uint32_t& vic) noexcept {
        if (found) return;
        const uint32_t m = mflashkv_get4(m0, m1, m2, m3, w);
        const uint32_t ref = meta_ref(m);
        const bool shielded = (ref != 0u) && (meta_step(m) == stamp);
        if (!shielded && ref == 0u) {
            found = true;
            vic = w;
            hand = (w + 1u) & 3u;
        } else if (!shielded) {
            m0 = (w == 0u) ? cleared_m : m0;
            m1 = (w == 1u) ? cleared_m : m1;
            m2 = (w == 2u) ? cleared_m : m2;
            m3 = (w == 3u) ? cleared_m : m3;
        }
    };
    bool found = false;
    uint32_t vic = start;
    step_pass0(start, found, vic);
    step_pass0((start + 1u) & 3u, found, vic);
    step_pass0((start + 2u) & 3u, found, vic);
    step_pass0((start + 3u) & 3u, found, vic);
    if (found) return vic;

    auto step_pass1 = [&](uint32_t w, bool& f, uint32_t& v) noexcept {
        if (f) return;
        const uint32_t m = mflashkv_get4(m0, m1, m2, m3, w);
        const uint32_t ref = meta_ref(m);
        const bool shielded = (ref != 0u) && (meta_step(m) == stamp);
        if (!shielded) {
            m0 = (w == 0u) ? cleared_m : m0;
            m1 = (w == 1u) ? cleared_m : m1;
            m2 = (w == 2u) ? cleared_m : m2;
            m3 = (w == 3u) ? cleared_m : m3;
            f = true;
            v = w;
            hand = (w + 1u) & 3u;
        }
    };
    step_pass1(start, found, vic);
    step_pass1((start + 1u) & 3u, found, vic);
    step_pass1((start + 2u) & 3u, found, vic);
    step_pass1((start + 3u) & 3u, found, vic);
    if (found) return vic;

    // 4. Deterministic fallback if all 4 ways were hit in the exact same step.
    hand = (start + 1u) & 3u;
    return start;
}

MFLASHKV_HD uint32_t clock_select_victim(
    const uint32_t tags4[4],
    uint32_t meta4[4],
    uint32_t& hand,
    uint32_t expected_tag,
    uint32_t cur_epoch,
    uint32_t cur_step_stamp,
    bool& already_present) noexcept
{
    return clock_select_victim_regs(
        tags4[0], tags4[1], tags4[2], tags4[3],
        meta4[0], meta4[1], meta4[2], meta4[3],
        hand, expected_tag, cur_epoch, cur_step_stamp, already_present);
}

// ----------------------------------------------------------------------------
// Wave-84 Track C: 4-way NoPE-FAS-KV Priority-CLOCK victim selector
//
// Uses 2-bit priority stored in meta[9:8] and 7-bit step_stamp in meta[7:1]
// (0 B extra slab VRAM). Effective eviction rank for unshielded ways is
//   evict_rank = (prio << 1) | ref   in [0..7]
// so:
//   - prio=0 churn (rank 0..1) is ALWAYS evicted before prio=3 sinks (rank 6..7)
//     even across consecutive steps after ref-bit sweeps!
//   - Equal-priority entries behave identically to CLOCK (ref=0 before ref=1,
//     tie-broken in CLOCK hand order starting at `hand`).
//   - Same-step hit shield (ref==1 && step7==stamp7) protects active ways.
//   - Duplicate suppression refreshes ref=1 & step7 while preserving max/new prio.
// ----------------------------------------------------------------------------
MFLASHKV_HD uint32_t priority_clock_select_victim_regs(
    uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3,
    uint32_t& m0, uint32_t& m1, uint32_t& m2, uint32_t& m3,
    uint32_t& hand,
    uint32_t expected_tag,
    uint32_t cur_epoch,
    uint32_t cur_step_stamp,
    uint32_t new_prio,
    bool& already_present) noexcept
{
    already_present = false;
    const uint32_t stamp = cur_step_stamp & kMetaPrioStepMask;
    const uint32_t np = new_prio & kMetaPrioMask;

    // 1. Duplicate suppression: refresh matching tag in current epoch.
    if (t0 == expected_tag && meta_epoch(m0) == cur_epoch) { m0 = pack_meta_prio(cur_epoch, stamp, np, 1u); already_present = true; return 0u; }
    if (t1 == expected_tag && meta_epoch(m1) == cur_epoch) { m1 = pack_meta_prio(cur_epoch, stamp, np, 1u); already_present = true; return 1u; }
    if (t2 == expected_tag && meta_epoch(m2) == cur_epoch) { m2 = pack_meta_prio(cur_epoch, stamp, np, 1u); already_present = true; return 2u; }
    if (t3 == expected_tag && meta_epoch(m3) == cur_epoch) { m3 = pack_meta_prio(cur_epoch, stamp, np, 1u); already_present = true; return 3u; }

    // 2. Empty or stale-epoch way: claim immediately without eviction.
    if (t0 == 0u || meta_epoch(m0) != cur_epoch) return 0u;
    if (t1 == 0u || meta_epoch(m1) != cur_epoch) return 1u;
    if (t2 == 0u || meta_epoch(m2) != cur_epoch) return 2u;
    if (t3 == 0u || meta_epoch(m3) != cur_epoch) return 3u;

    // 3. Single bounded 4-way Priority-CLOCK sweep (CLOCK hand tie-break).
    const uint32_t start = hand & 3u;
    bool found = false;
    uint32_t best_w = start;
    uint32_t best_rank = 0xFFu;
    bool found_fb = false;
    uint32_t fb_w = start;
    uint32_t fb_prio = 0xFFu;

    for (uint32_t off = 0u; off < 4u; ++off) {
        const uint32_t w = (start + off) & 3u;
        const uint32_t m = mflashkv_get4(m0, m1, m2, m3, w);
        const uint32_t ref = meta_ref(m);
        const uint32_t pr = meta_prio(m);
        const bool shielded = (ref != 0u) && (meta_step7(m) == stamp);
        if (!shielded) {
            const uint32_t rank = (pr << 1) | ref;
            if (!found || rank < best_rank) {
                found = true;
                best_w = w;
                best_rank = rank;
            }
        }
        if (!found_fb || pr < fb_prio) {
            found_fb = true;
            fb_w = w;
            fb_prio = pr;
        }
    }

    if (found) {
        // Clear ref bits on unshielded ref=1 ways ONLY when the selected victim itself had ref=1
        // (preserving prio bits so high-priority sinks remain shielded from future churn).
        if ((best_rank & 1u) != 0u) {
            for (uint32_t w = 0u; w < 4u; ++w) {
                if (w == best_w) continue;
                const uint32_t m = mflashkv_get4(m0, m1, m2, m3, w);
                const uint32_t ref = meta_ref(m);
                const bool shielded = (ref != 0u) && (meta_step7(m) == stamp);
                if (!shielded && ref != 0u) {
                    const uint32_t cleared = pack_meta_prio(cur_epoch, 0u, meta_prio(m), 0u);
                    mflashkv_set4(m0, m1, m2, m3, w, cleared);
                }
            }
        }
        hand = (best_w + 1u) & 3u;
        return best_w;
    }

    // 4. All 4 ways shielded in the exact same step: deterministic lowest-prio fallback.
    hand = (fb_w + 1u) & 3u;
    return fb_w;
}

MFLASHKV_HD uint32_t priority_clock_select_victim(
    const uint32_t tags4[4],
    uint32_t meta4[4],
    uint32_t& hand,
    uint32_t expected_tag,
    uint32_t cur_epoch,
    uint32_t cur_step_stamp,
    uint32_t new_prio,
    bool& already_present) noexcept
{
    return priority_clock_select_victim_regs(
        tags4[0], tags4[1], tags4[2], tags4[3],
        meta4[0], meta4[1], meta4[2], meta4[3],
        hand, expected_tag, cur_epoch, cur_step_stamp, new_prio, already_present);
}

// ----------------------------------------------------------------------------
// Shared exact FP16 / BF16 / EDEN Rademacher / FWHT-256 math (host + device)
// Matches nemochonk_kernels.cu:209, 15135-15195 verbatim.
// ----------------------------------------------------------------------------
MFLASHKV_HD float u32_to_f32_bits(uint32_t u) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(u);
#else
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
#endif
}

MFLASHKV_HD uint32_t f32_to_u32_bits(float f) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __float_as_uint(f);
#else
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
#endif
}

MFLASHKV_HD uint64_t eden_splitmix64(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

MFLASHKV_HD uint8_t eden_rademacher_byte(uint32_t layer_idx, uint32_t role_tag, int lane) noexcept {
    uint64_t state = kEdenDefaultSeed
                   ^ (static_cast<uint64_t>(layer_idx) * 0xD1B54A32D192ED03ULL)
                   ^ (static_cast<uint64_t>(role_tag) * 0x94D049BB133111EBULL);
    const int target_chunk = lane >> 3; // 0..3
    uint64_t chosen = 0ULL;
    for (int c = 0; c < 4; ++c) {
        const uint64_t bits = eden_splitmix64(state);
        if (c == target_chunk) {
            chosen = bits;
        }
    }
    return static_cast<uint8_t>((chosen >> ((lane & 7) << 3)) & 0xFFULL);
}

MFLASHKV_HD float fp16_bits_to_f32(uint16_t h) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __half2float(__ushort_as_half(h));
#else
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
    return u32_to_f32_bits(f_bits);
#endif
}

// IEEE round-to-nearest-even FP32 -> BF16 bit conversion (bit-identical host + device).
MFLASHKV_HD uint16_t f32_to_bf16_rne_bits(float v) noexcept {
    const uint32_t bits = f32_to_u32_bits(v);
    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u) {
        return 0x7FC0u; // canonical quiet NaN
    }
    const uint32_t lsb = (bits >> 16) & 1u;
    return static_cast<uint16_t>((bits + 0x00007FFFu + lsb) >> 16);
}

MFLASHKV_HD float bf16_bits_to_f32(uint16_t b) noexcept {
    return u32_to_f32_bits(static_cast<uint32_t>(b) << 16);
}

MFLASHKV_HD bool f32_is_finite(float x) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return isfinite(x);
#else
    return std::isfinite(x);
#endif
}

// Dequant layout guard (MF-P1-1): uniform K4V2 stores ks/vs/vz at bytes 192..239
// and therefore requires >= 240 B internal rows; 224 B rows are EDEN-K4V2 only.
MFLASHKV_HD constexpr bool dequant_layout_valid(bool eden_unbiased, uint32_t slot_bytes) noexcept {
    return (slot_bytes == 224u || slot_bytes == 240u || slot_bytes == 256u) &&
           (eden_unbiased || slot_bytes >= 240u);
}

// Pure-CPU exact match of device wht256_warp_inplace (orthonormal FWHT-256, 1/16 scale).
inline void fwht256_cpu_inplace(float x[256]) noexcept {
    for (int len = 1; len < 256; len <<= 1) {
        const int step = len << 1;
        for (int base = 0; base < 256; base += step) {
            for (int i = 0; i < len; ++i) {
                const float a = x[base + i];
                const float b = x[base + i + len];
                x[base + i]       = a + b;
                x[base + i + len] = a - b;
            }
        }
    }
    constexpr float kInvSqrt256 = 0.0625f;
    for (int i = 0; i < 256; ++i) {
        x[i] *= kInvSqrt256;
    }
}

// Applies exact EDEN key orthogonal transform: y = FWHT_256(D_l * x).
// Because (FWHT_256 * D_l) is orthogonal, <k_raw, u_l> == <k_rot, u_l_rot>,
// letting the GPU score priority directly on stored K4V2 keys with zero inverse WHT.
inline void eden_rotate_key_cpu(const float k_in[256], uint32_t layer_idx, float k_out[256]) noexcept {
    for (int lane = 0; lane < 32; ++lane) {
        const uint8_t kb = eden_rademacher_byte(layer_idx, kEdenRoleKey, lane);
        for (int j = 0; j < 8; ++j) {
            k_out[lane * 8 + j] = k_in[lane * 8 + j] * (((kb >> j) & 1u) ? 1.0f : -1.0f);
        }
    }
    fwht256_cpu_inplace(k_out);
}

// Minimal fail-closed safetensors loader compatible with export_nope_fas_u_v75s.py
// (nope_fas_u_v75s.safetensors: [8, 256] BF16 = 4,096 B or FP32 = 8,192 B) and
// Wave-83 NopeFasUStore format. Zero external deps; normalizes each row to unit L2
// norm in FP32 and optionally pre-rotates with EDEN D_l + FWHT-256 on CPU once at init.
#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
namespace nope_fas_io {

inline constexpr uint32_t kMaxDsaLayers = 16u;
inline constexpr uint64_t kMaxFileBytes = 16ULL << 20;
inline constexpr uint64_t kMaxHdrBytes  = 1ULL << 20;

enum class Dtype : uint8_t { Unknown = 0, BF16 = 1, F32 = 2, I32 = 3 };

struct TensorSpan {
    std::string name;
    Dtype dtype = Dtype::Unknown;
    std::vector<uint64_t> shape;
    uint64_t begin = 0ULL;
    uint64_t end = 0ULL;
};

struct MiniJson {
    const char* p = nullptr;
    const char* end = nullptr;
    void ws() noexcept { while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p; }
    bool take(char c) noexcept { ws(); if (p < end && *p == c) { ++p; return true; } return false; }
    bool parse_str(std::string& out) {
        out.clear(); ws();
        if (p >= end || *p != '"') return false;
        ++p;
        while (p < end) {
            const unsigned char c = static_cast<unsigned char>(*p++);
            if (c == '"') return true;
            if (c == '\\') {
                if (p >= end) return false;
                const char e = *p++;
                if (e == '"' || e == '\\' || e == '/') out.push_back(e);
                else if (e == 'b') out.push_back('\b');
                else if (e == 'f') out.push_back('\f');
                else if (e == 'n') out.push_back('\n');
                else if (e == 'r') out.push_back('\r');
                else if (e == 't') out.push_back('\t');
                else if (e == 'u') {
                    if (end - p < 4) return false;
                    uint32_t cp = 0u;
                    for (int i = 0; i < 4; ++i) {
                        const char ch = *p++;
                        uint32_t d = 0u;
                        if (ch >= '0' && ch <= '9') d = static_cast<uint32_t>(ch - '0');
                        else if (ch >= 'a' && ch <= 'f') d = static_cast<uint32_t>(10 + ch - 'a');
                        else if (ch >= 'A' && ch <= 'F') d = static_cast<uint32_t>(10 + ch - 'A');
                        else return false;
                        cp = (cp << 4) | d;
                    }
                    out.push_back((cp < 0x80u) ? static_cast<char>(cp) : '?');
                } else return false;
            } else if (c < 0x20u) return false;
            else out.push_back(static_cast<char>(c));
        }
        return false;
    }
    bool parse_u64(uint64_t& out) noexcept {
        ws();
        if (p >= end || *p < '0' || *p > '9') return false;
        uint64_t v = 0ULL;
        while (p < end && *p >= '0' && *p <= '9') {
            const uint64_t d = static_cast<uint64_t>(*p++ - '0');
            if (v > (std::numeric_limits<uint64_t>::max() - d) / 10ULL) return false;
            v = v * 10ULL + d;
        }
        out = v;
        return true;
    }
    bool skip_val(int depth = 0) {
        if (depth > 32) return false;
        ws();
        if (p >= end) return false;
        if (*p == '"') { std::string t; return parse_str(t); }
        if (*p == '{') {
            ++p;
            if (take('}')) return true;
            for (;;) {
                std::string k;
                if (!parse_str(k) || !take(':') || !skip_val(depth + 1)) return false;
                if (take('}')) return true;
                if (!take(',')) return false;
            }
        }
        if (*p == '[') {
            ++p;
            if (take(']')) return true;
            for (;;) {
                if (!skip_val(depth + 1)) return false;
                if (take(']')) return true;
                if (!take(',')) return false;
            }
        }
        if (end - p >= 4 && std::memcmp(p, "true", 4) == 0) { p += 4; return true; }
        if (end - p >= 5 && std::memcmp(p, "false", 5) == 0) { p += 5; return true; }
        if (end - p >= 4 && std::memcmp(p, "null", 4) == 0) { p += 4; return true; }
        if (*p == '-' || (*p >= '0' && *p <= '9')) {
            if (*p == '-') ++p;
            if (p >= end || *p < '0' || *p > '9') return false;
            while (p < end && *p >= '0' && *p <= '9') ++p;
            if (p < end && *p == '.') { ++p; if (p >= end || *p < '0' || *p > '9') return false;
                                        while (p < end && *p >= '0' && *p <= '9') ++p; }
            if (p < end && (*p == 'e' || *p == 'E')) {
                ++p; if (p < end && (*p == '+' || *p == '-')) ++p;
                if (p >= end || *p < '0' || *p > '9') return false;
                while (p < end && *p >= '0' && *p <= '9') ++p;
            }
            return true;
        }
        return false;
    }
};

inline bool parse_header(const uint8_t* data, size_t size, uint64_t& payload_off,
                         std::vector<TensorSpan>& out, std::string& err) {
    out.clear();
    payload_off = 0ULL;
    if (!data || size < 10u || size > kMaxFileBytes) {
        err = "NoPE-FAS-KV: invalid safetensors buffer size";
        return false;
    }
    uint64_t hdr_len = 0ULL;
    std::memcpy(&hdr_len, data, sizeof(uint64_t));
    if (hdr_len == 0ULL || hdr_len > kMaxHdrBytes || hdr_len > static_cast<uint64_t>(size) - 8ULL) {
        err = "NoPE-FAS-KV: invalid safetensors header length";
        return false;
    }
    payload_off = 8ULL + hdr_len;
    const uint64_t payload_sz = static_cast<uint64_t>(size) - payload_off;
    MiniJson js{reinterpret_cast<const char*>(data + 8u), reinterpret_cast<const char*>(data + 8u + hdr_len)};
    if (!js.take('{')) { err = "NoPE-FAS-KV: header must be JSON object"; return false; }
    if (!js.take('}')) {
        for (;;) {
            std::string key;
            if (!js.parse_str(key) || !js.take(':')) { err = "NoPE-FAS-KV: malformed header key"; return false; }
            if (key == "__metadata__") {
                if (!js.skip_val(1)) { err = "NoPE-FAS-KV: malformed __metadata__"; return false; }
            } else {
                if (!js.take('{')) { err = "NoPE-FAS-KV: tensor entry must be object"; return false; }
                TensorSpan sp; sp.name = key;
                bool hd = false, hs = false, ho = false;
                if (!js.take('}')) {
                    for (;;) {
                        std::string fk;
                        if (!js.parse_str(fk) || !js.take(':')) { err = "NoPE-FAS-KV: malformed tensor field"; return false; }
                        if (fk == "dtype") {
                            std::string ds; if (!js.parse_str(ds)) { err = "NoPE-FAS-KV: invalid dtype"; return false; }
                            if (ds == "BF16") sp.dtype = Dtype::BF16;
                            else if (ds == "F32") sp.dtype = Dtype::F32;
                            else if (ds == "I32") sp.dtype = Dtype::I32;
                            hd = true;
                        } else if (fk == "shape") {
                            if (!js.take('[')) { err = "NoPE-FAS-KV: invalid shape"; return false; }
                            if (!js.take(']')) {
                                for (;;) {
                                    uint64_t d = 0ULL;
                                    if (!js.parse_u64(d)) { err = "NoPE-FAS-KV: invalid shape dim"; return false; }
                                    sp.shape.push_back(d);
                                    if (js.take(']')) break;
                                    if (!js.take(',')) { err = "NoPE-FAS-KV: malformed shape array"; return false; }
                                }
                            }
                            hs = true;
                        } else if (fk == "data_offsets") {
                            if (!js.take('[') || !js.parse_u64(sp.begin) || !js.take(',') ||
                                !js.parse_u64(sp.end) || !js.take(']')) {
                                err = "NoPE-FAS-KV: invalid data_offsets";
                                return false;
                            }
                            ho = true;
                        } else {
                            if (!js.skip_val(2)) { err = "NoPE-FAS-KV: malformed extra field"; return false; }
                        }
                        if (js.take('}')) break;
                        if (!js.take(',')) { err = "NoPE-FAS-KV: malformed tensor object"; return false; }
                    }
                }
                if (!hd || !hs || !ho || sp.end < sp.begin || sp.end > payload_sz) {
                    err = "NoPE-FAS-KV: incomplete or out-of-bounds tensor: " + key;
                    return false;
                }
                out.push_back(std::move(sp));
            }
            if (js.take('}')) break;
            if (!js.take(',')) { err = "NoPE-FAS-KV: malformed header object"; return false; }
        }
    }
    js.ws();
    if (js.p != js.end) { err = "NoPE-FAS-KV: trailing garbage in header"; return false; }
    return true;
}

} // namespace nope_fas_io
#endif

inline bool load_nope_fas_u_safetensors_bytes(
    const uint8_t* data,
    size_t size,
    uint32_t expected_layers,
    bool eden_rotate,
    std::vector<float>& out_u_f32,
    std::string& err,
    std::string* out_tensor_name = nullptr)
{
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    (void)data; (void)size; (void)expected_layers; (void)eden_rotate;
    (void)out_u_f32; (void)err; (void)out_tensor_name;
    return false;
#else
    out_u_f32.clear();
    uint64_t payload_off = 0ULL;
    std::vector<nope_fas_io::TensorSpan> tensors;
    if (!nope_fas_io::parse_header(data, size, payload_off, tensors, err)) return false;
    const uint8_t* payload = data + payload_off;

    auto find_t = [&](std::string_view nm) -> const nope_fas_io::TensorSpan* {
        for (const auto& t : tensors) if (t.name == nm) return &t;
        return nullptr;
    };
    static constexpr std::array<std::string_view, 8> kPriority = {{
        "u_attn_svd1_fp32", "u_attn_svd1_bf16", "nope_fas.u_l",
        "u_attn_clip_mean_fp32", "u_attn_clip_mean_bf16",
        "u_attn_mean_fp32", "u_attn_mean_bf16", "u_l",
    }};
    const nope_fas_io::TensorSpan* chosen = nullptr;
    for (std::string_view nm : kPriority) {
        if ((chosen = find_t(nm)) != nullptr) break;
    }
    if (!chosen) {
        for (const auto& t : tensors) {
            if (t.shape.size() == 2u && t.shape[1] == kHeadDim &&
                (t.dtype == nope_fas_io::Dtype::BF16 || t.dtype == nope_fas_io::Dtype::F32)) {
                chosen = &t;
                break;
            }
        }
    }
    if (!chosen || (chosen->dtype != nope_fas_io::Dtype::BF16 && chosen->dtype != nope_fas_io::Dtype::F32) ||
        chosen->shape.size() != 2u || chosen->shape[1] != kHeadDim) {
        err = "NoPE-FAS-KV: missing compatible [num_dsa_layers, 256] BF16/F32 u_l tensor";
        return false;
    }
    const uint64_t nl_u64 = chosen->shape[0];
    if (nl_u64 == 0ULL || nl_u64 > nope_fas_io::kMaxDsaLayers) {
        err = "NoPE-FAS-KV: num_dsa_layers out of range [1..16]";
        return false;
    }
    if (expected_layers > 0u && nl_u64 != static_cast<uint64_t>(expected_layers)) {
        err = "NoPE-FAS-KV: layer count mismatch";
        return false;
    }
    const size_t elem_sz = (chosen->dtype == nope_fas_io::Dtype::F32) ? 4u : 2u;
    const uint64_t total_elems = nl_u64 * kHeadDim;
    if ((chosen->end - chosen->begin) != total_elems * elem_sz) {
        err = "NoPE-FAS-KV: tensor byte length mismatch";
        return false;
    }
    const uint8_t* ptr = payload + chosen->begin;
    out_u_f32.resize(static_cast<size_t>(total_elems));
    const uint32_t nl = static_cast<uint32_t>(nl_u64);
    for (uint32_t l = 0u; l < nl; ++l) {
        float row[256];
        double ss = 0.0;
        const size_t row_off = static_cast<size_t>(l) * kHeadDim;
        for (uint32_t d = 0u; d < kHeadDim; ++d) {
            float v = 0.0f;
            if (chosen->dtype == nope_fas_io::Dtype::F32) {
                std::memcpy(&v, ptr + (row_off + d) * 4u, 4u);
            } else {
                uint16_t b = 0u;
                std::memcpy(&b, ptr + (row_off + d) * 2u, 2u);
                v = bf16_bits_to_f32(b);
            }
            if (!std::isfinite(v)) {
                out_u_f32.clear();
                err = "NoPE-FAS-KV: non-finite u_l element";
                return false;
            }
            row[d] = v;
            ss += static_cast<double>(v) * static_cast<double>(v);
        }
        const double rn = std::sqrt(ss);
        if (!std::isfinite(rn) || rn < 1e-6) {
            out_u_f32.clear();
            err = "NoPE-FAS-KV: degenerate zero u_l row";
            return false;
        }
        const double inv = 1.0 / rn;
        for (uint32_t d = 0u; d < kHeadDim; ++d) {
            row[d] = static_cast<float>(static_cast<double>(row[d]) * inv);
        }
        if (eden_rotate) {
            eden_rotate_key_cpu(row, l, out_u_f32.data() + row_off);
        } else {
            std::memcpy(out_u_f32.data() + row_off, row, sizeof(row));
        }
    }
    if (out_tensor_name) *out_tensor_name = chosen->name;
    return true;
#endif
}

inline bool load_nope_fas_u_safetensors(
    const std::string& path,
    uint32_t expected_layers,
    bool eden_rotate,
    std::vector<float>& out_u_f32,
    std::string& err,
    std::string* out_tensor_name = nullptr)
{
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    (void)path; (void)expected_layers; (void)eden_rotate;
    (void)out_u_f32; (void)err; (void)out_tensor_name;
    return false;
#else
    out_u_f32.clear();
    if (path.empty()) {
        err = "NoPE-FAS-KV: empty safetensors path";
        return false;
    }
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) {
        err = "NoPE-FAS-KV: failed to open '" + path + "'";
        return false;
    }
    const std::streamoff sz = f.tellg();
    if (sz <= 0 || static_cast<uint64_t>(sz) > nope_fas_io::kMaxFileBytes) {
        err = "NoPE-FAS-KV: invalid file size for '" + path + "'";
        return false;
    }
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    f.seekg(0, std::ios::beg);
    if (!f.read(reinterpret_cast<char*>(buf.data()), sz)) {
        err = "NoPE-FAS-KV: failed to read '" + path + "'";
        return false;
    }
    return load_nope_fas_u_safetensors_bytes(buf.data(), buf.size(), expected_layers, eden_rotate, out_u_f32, err, out_tensor_name);
#endif
}

// Pure-CPU exact match of nemochonk_kernels.cu EDEN-K4V2 / Uniform-K4V2 row dequant -> BF16.
inline void dequant_k4v2_row_to_bf16_cpu(
    const uint8_t* row_bytes,
    bool eden_unbiased,
    uint32_t layer_idx,
    bool inverse_wht_to_orig,
    uint16_t k_bf16_out[256],
    uint16_t v_bf16_out[256]) noexcept
{
    float k_f32[256];
    float v_f32[256];

    for (int lane = 0; lane < 32; ++lane) {
        uint32_t k_raw = 0u;
        uint16_t v_raw = 0u;
        std::memcpy(&k_raw, row_bytes + (lane << 2), sizeof(uint32_t));
        std::memcpy(&v_raw, row_bytes + 128 + (lane << 1), sizeof(uint16_t));

        if (eden_unbiased) {
            uint16_t ks_bits = 0u;
            uint16_t vs_bits = 0u;
            std::memcpy(&ks_bits, row_bytes + 192, sizeof(uint16_t));
            std::memcpy(&vs_bits, row_bytes + 208, sizeof(uint16_t));
            float ks = fp16_bits_to_f32(ks_bits);
            float vs = fp16_bits_to_f32(vs_bits);
            if (!f32_is_finite(ks)) ks = 0.0f;
            if (!f32_is_finite(vs)) vs = 0.0f;
            for (int i = 0; i < 8; ++i) {
                k_f32[lane * 8 + i] = kEdenLloydMax4b[(k_raw >> (i * 4)) & 0xFu] * ks;
                v_f32[lane * 8 + i] = kEdenLloydMax2b[(v_raw >> (i * 2)) & 0x3u] * vs;
            }
        } else {
            const int g = lane >> 2;
            uint16_t ks_bits = 0u, vs_bits = 0u, vz_bits = 0u;
            std::memcpy(&ks_bits, row_bytes + 192 + (g << 1), sizeof(uint16_t));
            std::memcpy(&vs_bits, row_bytes + 208 + (g << 1), sizeof(uint16_t));
            std::memcpy(&vz_bits, row_bytes + 224 + (g << 1), sizeof(uint16_t));
            const float ks = fp16_bits_to_f32(ks_bits);
            const float vs = fp16_bits_to_f32(vs_bits);
            const float vz = fp16_bits_to_f32(vz_bits);
            for (int i = 0; i < 8; ++i) {
                const uint32_t nib  = (k_raw >> (i * 4)) & 0xFu;
                const uint32_t code = (v_raw >> (i * 2)) & 0x3u;
                k_f32[lane * 8 + i] = (static_cast<float>(nib) - 8.0f) * ks;
                v_f32[lane * 8 + i] = std::fmaf(static_cast<float>(code), vs, vz);
            }
        }
    }

    if (eden_unbiased && inverse_wht_to_orig) {
        fwht256_cpu_inplace(k_f32);
        fwht256_cpu_inplace(v_f32);
        for (int lane = 0; lane < 32; ++lane) {
            const uint8_t ks_byte = eden_rademacher_byte(layer_idx, kEdenRoleKey, lane);
            const uint8_t vs_byte = eden_rademacher_byte(layer_idx, kEdenRoleValue, lane);
            for (int i = 0; i < 8; ++i) {
                k_f32[lane * 8 + i] *= ((ks_byte >> i) & 1u) ? 1.0f : -1.0f;
                v_f32[lane * 8 + i] *= ((vs_byte >> i) & 1u) ? 1.0f : -1.0f;
            }
        }
    }

    for (int d = 0; d < 256; ++d) {
        k_bf16_out[d] = f32_to_bf16_rne_bits(k_f32[d]);
        v_bf16_out[d] = f32_to_bf16_rne_bits(v_f32[d]);
    }
}

// ----------------------------------------------------------------------------
// Host convenience view (never passed by value to __global__ kernels!)
// ----------------------------------------------------------------------------
struct MFlashKvGpuSlab {
    uint8_t*          base = nullptr;
    MFlashKvGpuLayout lay{};
    // Wave-84 Track C: optional read-only [num_layers, 256] FP32 NoPE-FAS-KV u_l table
    // (8 KiB outside arena for 8 DSA layers; pre-rotated with D_l + FWHT-256 when nope_fas_eden==true).
    const float*      nope_fas_u = nullptr;
    bool              nope_fas_eden = false;

    uint8_t* pool_ptr(uint32_t layer) const noexcept {
        return base + lay.layer_pool_byte_off(layer);
    }
    uint32_t* tags_ptr(uint32_t layer) const noexcept {
        return reinterpret_cast<uint32_t*>(base + lay.tags_off) + lay.layer_line_off(layer);
    }
    uint32_t* meta_ptr(uint32_t layer) const noexcept {
        return reinterpret_cast<uint32_t*>(base + lay.meta_off) + lay.layer_line_off(layer);
    }
    uint32_t* clock_ptr(uint32_t layer) const noexcept {
        return reinterpret_cast<uint32_t*>(base + lay.clock_off) + lay.layer_set_off(layer);
    }
    uint8_t* miss_raw_ptr(uint32_t layer) const noexcept {
        return base + lay.miss_off + lay.layer_miss_elem_off(layer) * 8ULL;
    }
    MFlashKvLayerCtrl* ctrl_ptr(uint32_t layer) const noexcept {
        return reinterpret_cast<MFlashKvLayerCtrl*>(base + lay.ctrl_off) + layer;
    }
};

// ----------------------------------------------------------------------------
// GPU Launcher Declarations (all 0 Arg::Opaque, 0 sync, 0 Memset/MemcpyAsync)
// ----------------------------------------------------------------------------
#if defined(__CUDACC__) || defined(__HIPCC__) || defined(NEFON_MFLASHKV_GPU_WITH_RUNTIME)

// Initializes tags, meta, clock hands, and per-layer control blocks with a pure
// GPU kernel (epoch = 1, step_seq = 0). Call once after slab allocation or after
// prefill M>8 overwrites d_vram_idx_slab_.
void launch_mflashkv_gpu_init_all(
    const MFlashKvGpuSlab& slab,
    cudaStream_t stream);

// O(1) epoch bump invalidating all layers (no 66 MiB memset!).
// Wraparound from kMetaEpochMask -> 1 arms force_miss=1 for lock-free slice wipe.
void launch_mflashkv_gpu_invalidate_all(
    const MFlashKvGpuSlab& slab,
    cudaStream_t stream);

// O(1) epoch bump invalidating a single DSA layer (e.g., partial rebuild).
void launch_mflashkv_gpu_invalidate_layer(
    const MFlashKvGpuSlab& slab,
    uint32_t layer_id,
    cudaStream_t stream);

// O(1) 1-block pure-GPU range invalidation clearing matching tag slots for
// [target_pos, target_pos + count) across layers in `layer_mask` (count <= 8;
// count > 8 safely falls back to per-layer/all epoch invalidation).
// 0 memcpy/memset, 0 Arg::Opaque, AQL-safe — ideal for rollback_last_verify().
void launch_mflashkv_gpu_invalidate_range(
    const MFlashKvGpuSlab& slab,
    uint32_t layer_mask,
    int32_t target_pos,
    int count,
    cudaStream_t stream);

// Single-wave write-through epilogue for M newly stored rows (M <= 8) after
// dsa_kv_quant_store_k4v2*_dpos. Overwrites matching pos in-place (rollback-safe)
// or installs via 4-way CLOCK. Callers MUST pass d_early_stop = nullptr to match
// DDR5 quant-store (nemochonk_engine.cu:26390, 26402).
void launch_mflashkv_gpu_write_through(
    const MFlashKvGpuSlab& slab,
    uint32_t layer_id,
    const uint8_t* kv_cache_host_dev, // [max_seq_cap, 256 B], 16-B aligned
    int host_past_len,
    const int32_t* d_past_len,
    int M,
    int max_seq_cap,
    cudaStream_t stream,
    const int32_t* d_early_stop = nullptr,
    const int32_t* d_write_pos = nullptr);

// Phase 1 (drop-in replacement for dsa_eu_gather_rows_k4v2_256_nt & M==1 V4 stash):
// Reads strictly from kv_pool on hits (800+ GB/s VRAM); streams misses once from
// pinned DDR5 via 16-B coalesced global_load_b128 ... slc dlc into d_compact_kv
// (256 B/row). When record_misses == true (pass false on dsa_read_only passes!),
// updates hit meta and appends {slot, src_p} into the layer's miss list.
// When d_union_count == nullptr, uses fixed_count (if >= 0) or max_union_slots.
// Optional d_past_len enforces src_p <= *d_past_len (i.e. < *d_past_len + 1), or
// host_past_len_plus_m (> 0) when d_past_len == nullptr. Optional d_out_id_topk
// writes valid ? slot : -1 across all [0, max_union_slots).
void launch_mflashkv_gpu_probe_gather(
    const MFlashKvGpuSlab& slab,
    uint32_t layer_id,
    const uint8_t* kv_cache_host_dev, // [max_seq_cap, 256 B], 16-B aligned
    const int32_t* d_unique_pos,      // [max_union_slots]
    const int32_t* d_union_count,     // [1], or nullptr (uses fixed_count / max_union_slots)
    uint8_t* d_compact_kv,            // [max_union_slots, 256 B], 16-B aligned
    int max_union_slots,
    int max_seq_cap,
    cudaStream_t stream,
    const int32_t* d_early_stop = nullptr,
    bool record_misses = true,
    const int32_t* d_past_len = nullptr,
    int host_past_len_plus_m = 0,
    int32_t* d_out_id_topk = nullptr,
    int fixed_count = -1);

// Phase 2 (runs after probe_gather; overlaps with MQA m=1 under graph level-order):
// Static set-modulo owner waves ((set & (owner_blocks - 1)) == blockIdx.x) install
// missed rows from VRAM d_compact_kv (or kv_cache_host_dev if d_compact_kv == nullptr)
// into 4-way CLOCK slots with 0 spinlocks, 0 torn rows, and duplicate suppression.
// Even when *d_early_stop != 0, every block still participates in admit_done_cnt
// and the final block resets miss_cnt[parity] and release-bumps step_seq.
void launch_mflashkv_gpu_admit_misses(
    const MFlashKvGpuSlab& slab,
    uint32_t layer_id,
    const uint8_t* d_compact_kv,      // preferred VRAM source [max_union_slots, 256 B], or nullptr
    const uint8_t* kv_cache_host_dev, // fallback source when d_compact_kv == nullptr
    int max_union_slots,
    int max_seq_cap,
    cudaStream_t stream,
    const int32_t* d_early_stop = nullptr,
    uint32_t owner_blocks = kDefaultOwnerBlocks);

// Fused Phase-1 cache probe + global_load_b128 slc dlc miss + bit-exact
// EDEN-K4V2 / Uniform-K4V2 -> BF16 pre-dequant gather into d_eu_k_bf16 / d_eu_v_bf16.
// Optionally mirrors raw 256-B rows into d_compact_raw_kv (for 0-extra-PCIe Phase 2).
// If inverse_wht_to_orig == false: outputs rotated-space K/V (exact match to MQA s_k/s_v).
// If inverse_wht_to_orig == true : applies exact inverse FWHT-256 + Rademacher signs.
// Fail-closed: rejects !eden_unbiased && slab.lay.slot_bytes < 240u.
void launch_mflashkv_gpu_probe_gather_dequant_bf16(
    const MFlashKvGpuSlab& slab,
    uint32_t layer_id,
    const uint8_t* kv_cache_host_dev, // [max_seq_cap, 256 B], 16-B aligned
    const int32_t* d_unique_pos,      // [max_union_slots]
    const int32_t* d_union_count,     // [1]
    uint16_t* d_eu_k_bf16,            // [max_union_slots, 256], 16-B aligned
    uint16_t* d_eu_v_bf16,            // [max_union_slots, 256], 16-B aligned
    uint8_t* d_compact_raw_kv,        // optional [max_union_slots, 256 B], 16-B aligned (or nullptr)
    int max_union_slots,
    int max_seq_cap,
    bool eden_unbiased,
    bool inverse_wht_to_orig,
    cudaStream_t stream,
    const int32_t* d_early_stop = nullptr,
    bool record_misses = true);

// Standalone compact K4V2/EDEN [ucnt, row_stride] -> BF16 staging converter.
// Supports row_stride in {224, 240, 256} (16-B aligned).
void launch_mflashkv_gpu_dequant_k4v2_to_bf16(
    const uint8_t* d_compact_kv,      // [max_union_slots, row_stride], 16-B aligned
    const int32_t* d_unique_pos,      // optional gap guard (skip if < 0), or nullptr
    const int32_t* d_union_count,     // [1] (or nullptr -> use max_union_slots)
    uint16_t* d_eu_k_bf16,            // [max_union_slots, 256], 16-B aligned
    uint16_t* d_eu_v_bf16,            // [max_union_slots, 256], 16-B aligned
    int max_union_slots,
    uint32_t row_stride,
    uint32_t layer_idx,
    bool eden_unbiased,
    bool inverse_wht_to_orig,
    cudaStream_t stream,
    const int32_t* d_early_stop = nullptr);

// Wave-97 T1: HSR strictly VRAM-resident current-epoch top-K selector.
// Scans mFlashKV-GPU tags/meta purely in VRAM (0 PCIe reads, 0 indexer GEMMs,
// 0 mutable globals), prioritizing sinks [0..256), recent local window, and
// other cached hot needles while honoring optional SA-HCB cycle-span mask
// [mask_lo, mask_hi). Returns count = 0 if force_miss != 0 or epoch == 0.
void launch_mflashkv_gpu_build_hsr_resident_topk(
    const MFlashKvGpuSlab& slab,
    uint32_t layer_id,
    int32_t* d_topk_idx,
    int32_t* d_topk_counts,
    const int32_t* d_past_len,
    int host_past_len,
    int M,
    int topk_cap,
    int local_window,
    int32_t mask_lo,
    int32_t mask_hi,
    cudaStream_t stream,
    const int32_t* d_early_stop = nullptr);

#endif // runtime declarations

} // namespace mflashkv_gpu
} // namespace nemochonk
} // namespace hf
