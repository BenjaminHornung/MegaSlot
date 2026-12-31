#pragma once
// ============================================================================
// Wave-115 P0 (Opus-1): pure C++20 helpers for two B=4 (cohort_b4) defects that
// showed up once NEFON_BATCH_HUGEPAGE_AND_UNLOCK=1 spilled the W49A Hot-VRAM tier
// into disjoint 2-MiB host partitions (`W108-A Multi-Slot Spill Hot-VRAM -> 2MiB
// Pageable`, pageable_slot_cap = 2,097,152 rows/slot).
//
// BUG 1 (KV/attention corruption, all 4 slots):
//   After the spill, activate_pageable_8m_pointers() sets dsa_idx_is_host_ = true. The
//   AVX-512 host indexer (built at init, while idx was still host-resident) is then picked
//   for the B=4 decode top-k in forward DSA: run_avx512_slab_batch_idx(). That routine was
//   written for NEFON_BATCH_SLAB_MODE=1 only and derives every per-slot quantity from
//   slot_slab_cap_, which is 0 under W49A (batch_slab_mode_ = 0):
//     slab_base     = slot * 0 = 0               -> slots 1..3 scan slot 0's idx rows
//     blks_per_slot = max(1, 0 / 256) = 1        -> every slot scans block 0 only (256 of
//                                                   68,285 rows; the [SYSTEM] prefix)
//     built counter = cpu_idx_built_blocks_at()  -> one counter shared by all 4 slots
//   so every slot's DSA top-k is drawn from the first 256 rows of slot 0.
//   Fix: resolve the per-slot host idx stride from the active disjoint layout (slab ->
//   slot_slab_cap_, W49A spilled -> pageable_slot_cap_, anything else -> fail closed) and
//   keep W49A per-slot block summaries + built counters in their own storage (the solo
//   path rebuilds cpu_idx_summaries_[layer][0..] for whichever slot it is prefilling).
//
// BUG 2 (per-slot decode timer):
//   With should_drain_all_prefills() the scheduler prefills slots 0..3 back-to-back and only
//   then runs the first B=4 decode step, but decode_start_tp was stamped at the end of each
//   slot's OWN prefill. Slot s therefore billed (3 - s) peer prefills (~39 s each) to
//   decode_ms. Fix: stamp the decode clock at the first decode step that includes the slot.
// ============================================================================

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>

namespace hf::nemochonk::w115 {

// ---------------------------------------------------------------- BUG 1 --

// Physical row stride between slot partitions of the host idx pool that
// run_avx512_slab_batch_idx() scans. 0 = no valid disjoint layout (caller must fail closed
// instead of aliasing every slot onto partition 0).
constexpr int b4_host_idx_slot_stride(bool batch_slab_mode, int slot_slab_cap,
                                      bool w49a_spilled_active, int pageable_slot_cap) noexcept {
    if (batch_slab_mode) return slot_slab_cap > 0 ? slot_slab_cap : 0;
    if (w49a_spilled_active) return pageable_slot_cap > 0 ? pageable_slot_cap : 0;
    return 0;
}

// Summary blocks per slot partition (identical to the legacy slab formula max(1, cap / blk)).
constexpr int32_t b4_blocks_per_slot(int slot_stride, int32_t blk) noexcept {
    return (slot_stride > 0 && blk > 0) ? std::max<int32_t>(1, slot_stride / blk) : 0;
}

// First physical row of `slot` inside the per-layer host idx pool (64-bit: no int overflow).
constexpr size_t b4_slot_row_base(int slot, int slot_stride) noexcept {
    return (slot <= 0 || slot_stride <= 0) ? size_t{0}
                                           : static_cast<size_t>(slot) * static_cast<size_t>(slot_stride);
}

// Blocks that are fully below the committed prefix [0, row_len0 - 1) stay valid.
constexpr int32_t b4_clamp_built(int32_t built, int32_t row_len0, int32_t blk) noexcept {
    if (blk <= 0) return 0;
    return std::max<int32_t>(0, std::min<int32_t>(built, std::max<int32_t>(0, row_len0 - 1) / blk));
}

// Slot rows [keep_rows, ...) are about to change: drop every summary block touching them.
constexpr int32_t b4_invalidate_built(int32_t built, int32_t keep_rows, int32_t blk) noexcept {
    if (blk <= 0 || keep_rows <= 0) return 0;
    return std::max<int32_t>(0, std::min<int32_t>(built, keep_rows / blk));
}

constexpr int32_t b4_full_blocks(int32_t max_rlen, int32_t blk, int32_t blks_per_slot) noexcept {
    return (blk > 0 && max_rlen > 0) ? std::min<int32_t>(blks_per_slot, max_rlen / blk) : 0;
}

constexpr int32_t b4_expected_blocks(int32_t max_rlen, int32_t blk, int32_t blks_per_slot) noexcept {
    return (blk > 0 && max_rlen > 0) ? std::min<int32_t>(blks_per_slot, (max_rlen + blk - 1) / blk) : 0;
}

// Index of the (indexer layer, slot) summary array / built counter.
constexpr size_t b4_layer_slot_index(int idx_o, int slot, int num_slots) noexcept {
    return static_cast<size_t>(idx_o) * static_cast<size_t>(num_slots) + static_cast<size_t>(slot);
}

// ---------------------------------------------------------------- BUG 2 --

// Start the per-slot decode clock exactly once: at the first decode step that includes the slot.
template <class TimePoint>
inline void stamp_decode_start(bool& started, TimePoint& start_tp, TimePoint step_tp) noexcept {
    if (!started) {
        start_tp = step_tp;
        started = true;
    }
}

// decode_ms reported to the client (predicted_ms): 0 until the slot has run a decode step.
template <class TimePoint>
inline double decode_ms_since_start(bool started, TimePoint start_tp, TimePoint now) noexcept {
    if (!started) return 0.0;
    const double ms = std::chrono::duration<double, std::milli>(now - start_tp).count();
    return ms > 0.0 ? ms : 0.0;
}

} // namespace hf::nemochonk::w115
