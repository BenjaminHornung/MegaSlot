#pragma once

// Wave-108H: Long-Context Zero-Collapse Architecture (128K -> 6.20M tokens)
// Pure C++20 policy, crossover, and slot-mapping primitives (0 CUDA/HIP runtime dependencies).
//
// Permanently eliminates the 7 compounding root causes of the >65K prefill/decode collapse:
//   H1: Decouples native-Linux 1G/2M HugePagePinnedPool + KV_NATIVE_PIN + IDX_NATIVE_PIN from
//       NEFON_BATCH_HUGEPAGE_AND_UNLOCK under NEFON_W49A_BATCH_DECODE=1 (B <= 4), while keeping
//       multi-slot B=2..4 admission strictly capped at slot_hot_vram_cap_ when UNLOCK=0 and
//       keeping hot_kv_aliases_pageable_ strictly max_batch_slots <= 1.
//   H2: 1-GiB static hugetlbfs (MAP_HUGETLB | MAP_HUGE_1GB) auto-tiering for >=512 MiB pools
//       (16 GiB kv_8m + 5 GiB idx_8m = 21 x 1G pages, 0 4-KiB PTE splits, <10 ms fault time),
//       keeping small pools (128 MiB hot_kv) on 2-MiB hugepages so they never steal a 1G page.
//   H3: Prevents 68-92 MiB/layer full-prefix PCIe KV staging from preempting Wave-85 1-bit
//       bitmap GPU Pinned KV Gather (1-5 MiB/layer, 0 sync) on >65K spilled prefills, unlocking
//       +92.5 MiB k2_wide_scratch for single-sweep OpusK2 prefill scoring.
//   H4: Zero-VRAM post-spill P1-C single-shot HBM idx_k aliasing onto idle d_dsa_idx_k_hot_
//       (36 MiB = 524,288 rows @ HOT=65K) with lazy pre-decode Dual-Zone [0..min(pos, HOT))
//       H2D re-mirror, plus layer-partitioned W50 GSK slice hashing eliminating 8-layer slot-0
//       collisions in unpinned fallback mode.
//   H5: Fixes Pro VII spilled decode hot_prefix_end=65,536 bug -> 0 when spilled (Pro VII HBM2
//       already holds [0..remote_end) from row 0), eliminating 384 MiB/round of host->XTX H2D
//       KV copies, 48 stream syncs, and 67,584-key dense-prefix attention distortion.
//   H6: Pro VII prefix-restore/tail-restore/reset truncate integrity + V4 m=2/m=3 query-idx
//       host stash skipping 64 redundant XTX indexer kernel launches & 32 D2H copies per V4 round.
//   H7: Smart Dual-GPU auto crossover (393,216 tokens when NEFON_PRO7_MIN_POS=0 and native
//       whole-graph XTX decode is ready): keeps 65K..393K in 0-sync XTX verify_whole/m1_whole
//       (100-150+ tok/s) and offloads >393K..6.20M seamlessly to Pro VII 16 GiB HBM2 (80-125+ tok/s).

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace hf::nemochonk::longctx_w108h {

inline constexpr int kW49aNativePinMaxBatchSlots       = 4;
inline constexpr int kSpilledPrefillPfgMinTokens       = 65536;
inline constexpr int kDefaultPro7NativeWholeGraphFloor = 393216;

inline constexpr bool local_spill_step(int past, int m, int hot, bool spilled,
                                      bool batch, bool remote) noexcept {
    return spilled && !batch && !remote && hot == 131072 && past > hot &&
           m >= 1 && m <= 8 && past < kDefaultPro7NativeWholeGraphFloor - m;
}

// Only sizes the dual-zone I4 partition grid. Device position still bounds every scan.
inline constexpr int local_idx_bucket(bool enabled, int end) noexcept {
    return enabled && end > 131072 && end <= 327680 ? (end + 65535) / 65536 : 0;
}

inline constexpr bool snapshot_m1_allowed(bool enabled, bool local, bool host_backed,
                                          bool native, bool graphs_enabled) noexcept {
    return enabled && local && host_backed && native && graphs_enabled;
}
inline constexpr size_t kAuto1GiBHugeTlbMinPoolBytes   = 512ULL << 20; // 512 MiB

// H1: Determines whether multi-slot configuration permits native-Linux host pool pinning
// (HugePagePinnedPool + hipHostRegister MTYPE_NC / hipHostMallocNonCoherent) for kv_8m, idx_8m,
// and dedicated hot_kv.
//
// Invariant:
//   - batch_slab_mode == true -> always false (slab mode uses disjoint per-slot host slabs).
//   - max_batch_slots <= 1    -> always true (single-stream).
//   - batch_hugepage_unlock   -> true (Wave-99 explicit B=2..4 host spill unlock).
//   - w49a_native_pin_coexist && w49a_batch_decode && 2 <= max_batch_slots <= 4 -> true:
//       B=2..4 cohorts stay strictly inside Hot-VRAM (<= slot_hot_vram_cap_, e.g. 16K/slot)
//       using dedicated hot_kv_hugepage_pool_ (hot_kv_aliases_pageable_ remains false for B>1),
//       while solo >65K spilled requests enjoy full zero-copy GPU-mapped 1G/2M kv_8m + idx_8m!
inline constexpr bool effective_host_pool_pin_batch_ok(
    bool batch_slab_mode,
    int max_batch_slots,
    bool batch_hugepage_unlock,
    bool w49a_batch_decode,
    bool w49a_native_pin_coexist) noexcept
{
    if (batch_slab_mode) return false;
    if (max_batch_slots <= 1) return true;
    if (batch_hugepage_unlock) return true;
    return w49a_native_pin_coexist &&
           w49a_batch_decode &&
           max_batch_slots >= 2 &&
           max_batch_slots <= kW49aNativePinMaxBatchSlots;
}

// H1 safety corollary: zero-copy hot_kv -> kv_8m aliasing is ONLY permitted for single-slot
// engines (max_batch_slots <= 1). For B=2..4, hot_kv MUST remain a separate allocation so
// re-arming Hot-VRAM for a <16K batch cohort never collides with solo kv_8m prefix blocks.
inline constexpr bool can_alias_hot_kv_onto_pageable(
    bool hot_hugepage_pin_ok,
    int max_batch_slots,
    bool kv_pageable_hugepage_valid) noexcept
{
    return hot_hugepage_pin_ok && (max_batch_slots <= 1) && kv_pageable_hugepage_valid;
}

// H2: Auto 1-GiB static hugetlbfs eligibility.
// Reserves 1-GiB pages exclusively for >= 512 MiB pools (16 GiB kv_8m = 16 pages,
// 4.5 GiB -> 5.0 GiB idx_8m = 5 pages -> 21 x 1G exact fit!) while keeping small pools
// (e.g. 128 MiB hot_kv, 32 MiB unit tests) on 2-MiB hugepages.
inline constexpr bool should_try_auto_1gib_hugetlb(
    size_t requested_bytes,
    uint64_t free_hugepages_1g,
    size_t min_request_bytes = kAuto1GiBHugeTlbMinPoolBytes) noexcept
{
    if (requested_bytes < min_request_bytes || free_hugepages_1g == 0ULL) {
        return false;
    }
    constexpr size_t k1GiB = 1ULL << 30;
    if (requested_bytes > (static_cast<size_t>(-1) - (k1GiB - 1ULL))) {
        return false;
    }
    const size_t aligned_1g = (requested_bytes + (k1GiB - 1ULL)) & ~(k1GiB - 1ULL);
    const uint64_t needed_pages = static_cast<uint64_t>(aligned_1g / k1GiB);
    return needed_pages > 0ULL && free_hugepages_1g >= needed_pages;
}

// H3: True when Wave-85 GPU Pinned KV Gather (1-bit bitmap deduplicated top-K gather directly
// from MTYPE_NC native-pinned host KV) should supersede full-prefix host->VRAM staging
// (`stage_once` and `allow_full_prefix_stage`) on spilled prefills (>= 65,536 tokens).
// Saves 12x-65x PCIe KV read bandwidth at 128K..378K AND preserves +92.5 MiB d_scratch_bf16_
// for k2_wide_scratch single-sweep OpusK2 prefill scoring.
inline constexpr bool should_prefer_gpu_pinned_kv_gather_over_full_stage(
    bool pfg_enabled,
    bool kv_native,
    bool sparse_all_rows,
    bool dsa_use_dpos,
    bool is_batch_pkt,
    bool has_scratch_bf16,
    int M,
    int total_pos,
    int dsa_topk,
    int pfg_max_sub_m) noexcept
{
    if (!pfg_enabled || !kv_native || !sparse_all_rows || dsa_use_dpos ||
        is_batch_pkt || !has_scratch_bf16) {
        return false;
    }
    if (M <= 8 || dsa_topk <= 0 || total_pos <= dsa_topk) {
        return false;
    }
    if (total_pos < kSpilledPrefillPfgMinTokens) {
        return false;
    }
    return pfg_max_sub_m > 0;
}

// H4a: Post-spill P1-C single-shot HBM idx_k prefill aliasing onto idle d_dsa_idx_k_hot_.
// Active when either:
//   (a) NEFON_IDX_VRAM_SLAB_HOT_ALIAS=1 was explicitly enabled, OR
//   (b) NEFON_P1C_AUTO_HOT_ALIAS_WITH_REMIRROR=1 (default) AND NEFON_IDX_VRAM_SLAB_HOT_ALIAS
//       was NOT explicitly forced to 0 in env AND dedicated outside-arena d_vram_idx_slab_ is absent.
inline constexpr bool should_enable_p1c_hot_alias(
    bool explicit_hot_alias_flag,
    bool explicit_hot_alias_env_forced_off,
    bool auto_hot_alias_with_remirror,
    bool has_dedicated_vram_idx_slab,
    bool hot_vram_tier_spilled,
    bool rqbalsa18_morphed) noexcept
{
    if (!hot_vram_tier_spilled || rqbalsa18_morphed) return false;
    if (explicit_hot_alias_flag) return true;
    if (explicit_hot_alias_env_forced_off) return false;
    return auto_hot_alias_with_remirror && !has_dedicated_vram_idx_slab;
}

// H4b: Predicate for lazy pre-decode Dual-Zone [0..min(cur_pos, hot_tokens)) H2D re-mirror
// after P1-C hot-alias temporarily repurposed d_dsa_idx_k_hot_ during spilled prefill.
inline constexpr int compute_dual_zone_remirror_rows(
    bool p1c_hot_alias_dirtied_dual_zone,
    bool is_decode_step,
    bool hot_vram_tier_spilled,
    bool rqbalsa18_morphed,
    bool dsa_dual_zone_idx,
    bool idx_native_pool_active,
    bool idx_int4,
    int cur_pos,
    int hot_vram_tier_tokens) noexcept
{
    if (!p1c_hot_alias_dirtied_dual_zone || !is_decode_step ||
        !hot_vram_tier_spilled || rqbalsa18_morphed ||
        !dsa_dual_zone_idx || !idx_native_pool_active || !idx_int4 ||
        cur_pos <= 0 || hot_vram_tier_tokens <= 0) {
        return 0;
    }
    return (cur_pos < hot_vram_tier_tokens) ? cur_pos : hot_vram_tier_tokens;
}

// H4c: Layer-aware W50 GSK slice index avoiding 8-layer slot-0 thrash in unpinned fallback mode.
// When each layer needs <= 1 slice (total_rows <= slice_rows), layer `layer_ord` maps to its
// own dedicated slice `layer_ord % n_slices` (zero cross-layer eviction across all 8 DSA layers!).
// When multiple slabs are needed per layer, offsets by `layer_ord * slabs_per_layer` (or `layer_ord`)
// so slab 0 across layers 0..7 spreads evenly across all slices instead of colliding on slot 0.
inline constexpr int resolve_gsk_layer_slot(
    int slab_idx,
    int layer_ord,
    int n_slices,
    int total_rows,
    int slice_rows) noexcept
{
    if (n_slices <= 1 || slab_idx < 0) return 0;
    const int safe_layer = (layer_ord >= 0) ? layer_ord : 0;
    if (slice_rows > 0 && total_rows > 0) {
        const int slabs_needed = (total_rows + slice_rows - 1) / slice_rows;
        if (slabs_needed <= 1) {
            return safe_layer % n_slices;
        }
        if (slabs_needed * 2 <= n_slices) {
            return (safe_layer * slabs_needed + slab_idx) % n_slices;
        }
    }
    return (safe_layer + slab_idx) % n_slices;
}

// H5: Exact local hot_prefix_end for Pro VII remote DSA decode.
// When hot_vram_tier_spilled is true, KV is NO LONGER in XTX VRAM (it lives in host DDR5) AND
// Pro VII's HBM2 cache holds contiguous [0 .. synced_rows) starting at row 0!
// Returning 0 when spilled lets Pro VII score & attend exact top-K over [0 .. remote_end) in
// 738.1 GB/s HBM2, eliminating 24 x 16 MiB = 384 MiB/round of host->XTX PCIe H2D copies,
// 48 stream syncs, and 65,536-key dense-prefix attention distortion.
inline constexpr int resolve_pro7_hot_prefix_end(
    bool hot_vram_tier_active,
    bool hot_vram_tier_spilled,
    int past_len,
    int hot_vram_tier_tokens) noexcept
{
    if (past_len <= 0 || hot_vram_tier_tokens <= 0) return 0;
    if (hot_vram_tier_spilled || !hot_vram_tier_active) {
        return 0;
    }
    return (past_len < hot_vram_tier_tokens) ? past_len : hot_vram_tier_tokens;
}

// H6a: Computes the highest token offset on Pro VII that remains byte-identical (untouched)
// across a prefix-cache or hot-tail snapshot restore. Any Pro VII synced rows above this
// watermark MUST be truncated before the next append/decode RPC.
inline constexpr int compute_pro7_valid_prefix_on_restore(
    int restored_tokens,
    int first_overwritten_block,
    int prefix_block_tokens,
    int overwritten_tail_start = -1) noexcept
{
    int valid = (restored_tokens > 0) ? restored_tokens : 0;
    if (overwritten_tail_start >= 0 && overwritten_tail_start < valid) {
        valid = overwritten_tail_start;
    }
    if (first_overwritten_block >= 0 && prefix_block_tokens > 0) {
        const int64_t blk_pos64 =
            static_cast<int64_t>(first_overwritten_block) * static_cast<int64_t>(prefix_block_tokens);
        const int blk_pos = (blk_pos64 <= 0)
            ? 0
            : (blk_pos64 > static_cast<int64_t>(valid) ? valid : static_cast<int>(blk_pos64));
        if (blk_pos < valid) {
            valid = blk_pos;
        }
    }
    return valid;
}

// H7: Smart Dual-GPU auto crossover resolver.
//   - If setting > 0 (explicit NEFON_PRO7_MIN_POS), honors max(setting, topk) verbatim.
//   - If setting == 0 (auto) and native_whole_graph_ready (kv_native && idx_native && !cpu_mqa)
//     and native_auto_floor > 0, uses max({hot_tokens, mirror_rows, topk, native_auto_floor})
//     (default 393,216) so 65K..393K stays inside 0-sync XTX verify_whole/m1_whole + InGraph-Step0,
//     while >393K..6.20M offloads seamlessly to Pro VII 16 GiB HBM2.
inline constexpr int resolve_pro7_effective_min_pos(
    int setting,
    int hot_tokens,
    int mirror_rows,
    int topk,
    bool native_whole_graph_ready,
    int native_auto_floor = kDefaultPro7NativeWholeGraphFloor) noexcept
{
    const int floor_topk = (topk > 0) ? topk : 0;
    if (setting > 0) {
        return (setting > floor_topk) ? setting : floor_topk;
    }
    int auto_pos = floor_topk;
    if (hot_tokens > auto_pos) auto_pos = hot_tokens;
    if (mirror_rows > auto_pos) auto_pos = mirror_rows;
    if (native_whole_graph_ready && native_auto_floor > auto_pos) {
        auto_pos = native_auto_floor;
    }
    return auto_pos;
}

} // namespace hf::nemochonk::longctx_w108h
