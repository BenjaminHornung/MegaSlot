#pragma once

// ============================================================================
// Wave-129A:
//   1) Elastic Zero-TTM-Cliff XTX GDDR6 VRAM Index Pool for Spilled B=4 Decode
//      (NEFON_B4_VRAM_IDX_POOL_TOKENS, default "0" = OFF):
//      - Keeps spilled B=4 INT4-128 DSA indexer keys (72 B/row x 8 layers) in
//        RX 7900 XTX GDDR6 (960 GB/s instead of ~22 GB/s PCIe Gen4) up to the
//        per-slot capacity S_eff (e.g. 131,072 / 196,608 / 229,376 / 262,144).
//      - Reuses the 72.00 MiB d_dsa_idx_k_hot_ buffer (idle in arena_ once
//        W49A multi-slot hot tier spills >32K/slot) for full contiguous index
//        layers [0, hot_reused_layers) and allocates the remaining layers
//        [hot_reused_layers, 8) in a single outside-arena GDDR6 slab guarded
//        by pre/post cudaMemGetInfo free-VRAM floor (>= 450 MiB default) and
//        start->end GDDR6 D2D bandwidth probe (>= 250 GB/s default) with
//        automatic elastic rung stepdown / immediate cudaFree rollback.
//      - Write-through dual-store during decode keeps Host-DDR5
//        (h_dsa_idx_k_pageable_ / d_dsa_idx_k_pageable_) 100% authoritative at
//        every token so any slot exceeding S_eff (or triggering Pro VII / W122
//        checkpoint / CPU fallback) fails closed seamlessly to Host-DDR5 PCIe
//        with zero copy stall and zero data loss.
//
//   2) MTP-1L-Only Asymmetric Top-K Probability-Mass Routing
//      (NEFON_MTP_ONLY_TOPK_TAU, default "0" = OFF;
//       NEFON_MTP_ONLY_MIN_K,    default "0" = OFF):
//      - Applies aggressive draft expert pruning (e.g. tau=0.70, min_k=3 ->
//        94.2 MB <= 96 MiB RX 7900 XTX Infinity Cache L3) STRICTLY inside
//        draft_mtp_batch without touching verify draft rows (100% TVD=0,
//        zero verify router_root_row_mask expansion, zero extra graph keys,
//        zero extra VRAM).
//
// Pure C++20 header (zero HIP/CUDA runtime headers) for direct CPU ASan+UBSan
// unit testing and GPU translation unit inclusion.
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace hf::nemochonk::w129a {

// ============================================================================
// Part 1: Elastic Zero-TTM-Cliff XTX GDDR6 VRAM Index Pool
// ============================================================================

inline constexpr int    kB4VramIdxNumLayers         = 8;
inline constexpr size_t kB4VramIdxRowBytes          = 72ULL;
inline constexpr int    kB4VramIdxMaxSlots          = 4;
inline constexpr int    kB4VramIdxMaxRowsPerStep    = 16;
inline constexpr int    kB4VramIdxTokenAlign        = 4096;
inline constexpr int    kB4VramIdxMinSlotTokens     = 32768;
inline constexpr int    kB4VramIdxMaxSlotTokens     = 524288;
inline constexpr int    kB4VramIdxProbeStepdownToks = 16384;
inline constexpr int    kB4VramIdxMaxProbeAttempts  = 3;

inline constexpr size_t kDefaultB4VramIdxMinFreeMib  = 450ULL;
inline constexpr double kDefaultB4VramIdxProbeMinGbs = 250.0;
inline constexpr size_t kB4VramIdxMaxProbeChunkBytes = 32ULL << 20; // 32 MiB
inline constexpr size_t kB4VramIdxMinProbeChunkBytes = 256ULL;
inline constexpr int    kB4VramIdxProbeIters         = 4;
inline constexpr size_t kB4VramIdxAlignBytes         = 256ULL;

enum class B4VramIdxPoolDecision : uint8_t {
    Eligible                = 0,
    Disabled                = 1,
    BadTopology             = 2,
    BelowHotSlotCap         = 3,
    InsufficientFreeFloor   = 4,
    PostAllocBelowFreeFloor = 5,
    ProbeBelowMinGbs        = 6,
    AllocFailed             = 7,
};

[[nodiscard]] inline constexpr const char* b4_vram_idx_decision_name(B4VramIdxPoolDecision d) noexcept {
    switch (d) {
        case B4VramIdxPoolDecision::Eligible:                return "eligible";
        case B4VramIdxPoolDecision::Disabled:                return "disabled";
        case B4VramIdxPoolDecision::BadTopology:             return "bad_topology";
        case B4VramIdxPoolDecision::BelowHotSlotCap:         return "below_hot_slot_cap";
        case B4VramIdxPoolDecision::InsufficientFreeFloor:   return "below_min_free_floor";
        case B4VramIdxPoolDecision::PostAllocBelowFreeFloor: return "post_alloc_below_free_floor";
        case B4VramIdxPoolDecision::ProbeBelowMinGbs:        return "probe_below_min_gbs";
        case B4VramIdxPoolDecision::AllocFailed:             return "cuda_malloc_failed";
    }
    return "unknown";
}

struct B4VramIdxPoolConfig {
    int    requested_slot_tokens = 0; // 0 = OFF (default)
    int    max_batch_slots       = 4;
    int    slot_hot_vram_cap     = 32768;
    int    pageable_slot_cap     = 2097152;
    int    num_idx_layers        = kB4VramIdxNumLayers;
    size_t idx_row_bytes         = kB4VramIdxRowBytes;
    size_t hot_idx_total_bytes   = 0;
    bool   allow_hot_idx_reuse   = false;
    size_t min_free_mib          = kDefaultB4VramIdxMinFreeMib;
    double probe_min_gbs         = kDefaultB4VramIdxProbeMinGbs;
};

struct B4VramIdxPoolPlan {
    bool                  valid                 = false;
    B4VramIdxPoolDecision decision              = B4VramIdxPoolDecision::Disabled;
    int                   effective_slot_tokens = 0;
    int                   num_slots             = 0;
    int                   num_layers            = 0;
    int                   total_layer_rows      = 0;
    size_t                layer_bytes           = 0;
    int                   hot_reused_layers     = 0;
    int                   outside_layers        = 0;
    size_t                hot_reused_bytes      = 0;
    size_t                outside_bytes         = 0;
    size_t                total_pool_bytes      = 0;
};

[[nodiscard]] inline constexpr size_t align_down_256(size_t n) noexcept {
    return n & ~(kB4VramIdxAlignBytes - 1ULL);
}

[[nodiscard]] inline constexpr size_t mib_to_bytes_clamped(size_t mib) noexcept {
    constexpr size_t kMaxMib = std::numeric_limits<size_t>::max() >> 20;
    return (mib >= kMaxMib) ? std::numeric_limits<size_t>::max() : (mib << 20);
}

[[nodiscard]] inline constexpr int align_down_tokens(int n) noexcept {
    return (n <= 0) ? 0 : ((n / kB4VramIdxTokenAlign) * kB4VramIdxTokenAlign);
}

[[nodiscard]] inline constexpr int align_up_tokens(int n) noexcept {
    return (n <= 0) ? 0 : (((n + kB4VramIdxTokenAlign - 1) / kB4VramIdxTokenAlign) * kB4VramIdxTokenAlign);
}

// Resolve companion min_free_mib setting: "0" / 0 => safe default 450 MiB; < 0 => 0 MiB; > 0 => explicit MiB.
[[nodiscard]] inline constexpr size_t resolve_min_free_mib(int raw_env_val) noexcept {
    if (raw_env_val == 0) return kDefaultB4VramIdxMinFreeMib;
    if (raw_env_val < 0) return 0ULL;
    return static_cast<size_t>(std::min(raw_env_val, 16384));
}

// Resolve companion probe_min_gbs setting: "0" / 0.0 => safe default 250 GB/s; < 0 => 0.0; > 0 => explicit GB/s.
[[nodiscard]] inline double resolve_probe_min_gbs(double raw_env_val) noexcept {
    if (!std::isfinite(raw_env_val) || std::fabs(raw_env_val) <= 1e-9) {
        return kDefaultB4VramIdxProbeMinGbs;
    }
    if (raw_env_val < 0.0) return 0.0;
    return std::min(raw_env_val, 2000.0);
}

[[nodiscard]] inline constexpr B4VramIdxPoolPlan build_candidate_plan(
    const B4VramIdxPoolConfig& cfg,
    int slot_tokens) noexcept
{
    B4VramIdxPoolPlan p{};
    p.effective_slot_tokens = slot_tokens;
    p.num_slots             = cfg.max_batch_slots;
    p.num_layers            = cfg.num_idx_layers;
    p.total_layer_rows      = cfg.max_batch_slots * slot_tokens;
    p.layer_bytes           = static_cast<size_t>(p.total_layer_rows) * cfg.idx_row_bytes;
    const size_t avail_hot  = cfg.allow_hot_idx_reuse ? cfg.hot_idx_total_bytes : 0ULL;
    p.hot_reused_layers     = (p.layer_bytes > 0ULL && avail_hot >= p.layer_bytes)
        ? static_cast<int>(std::min<size_t>(static_cast<size_t>(cfg.num_idx_layers), avail_hot / p.layer_bytes))
        : 0;
    p.outside_layers        = cfg.num_idx_layers - p.hot_reused_layers;
    p.hot_reused_bytes      = static_cast<size_t>(p.hot_reused_layers) * p.layer_bytes;
    p.outside_bytes         = static_cast<size_t>(p.outside_layers) * p.layer_bytes;
    p.total_pool_bytes      = static_cast<size_t>(cfg.num_idx_layers) * p.layer_bytes;
    return p;
}

// Elastic Zero-TTM-Cliff pre-allocation planner:
// Finds the largest 4096-aligned per-slot token capacity S_eff <= requested_slot_tokens
// (and strictly above slot_hot_vram_cap) such that allocating outside_bytes leaves at
// least min_free_mib * 1 MiB of free GDDR6 VRAM.
[[nodiscard]] inline constexpr B4VramIdxPoolPlan plan_b4_vram_idx_pool(
    const B4VramIdxPoolConfig& cfg,
    size_t free_vram_bytes) noexcept
{
    B4VramIdxPoolPlan out{};
    if (cfg.requested_slot_tokens <= 0) {
        out.decision = B4VramIdxPoolDecision::Disabled;
        return out;
    }
    if (cfg.max_batch_slots < 2 || cfg.max_batch_slots > kB4VramIdxMaxSlots ||
        cfg.num_idx_layers != kB4VramIdxNumLayers ||
        cfg.idx_row_bytes != kB4VramIdxRowBytes ||
        cfg.slot_hot_vram_cap < 0 ||
        cfg.pageable_slot_cap <= 0 ||
        cfg.pageable_slot_cap < cfg.slot_hot_vram_cap) {
        out.decision = B4VramIdxPoolDecision::BadTopology;
        return out;
    }

    const int max_allowed = std::min({cfg.requested_slot_tokens, cfg.pageable_slot_cap, kB4VramIdxMaxSlotTokens});
    const int s_hi = align_down_tokens(max_allowed);
    const int min_useful = std::max(kB4VramIdxMinSlotTokens, cfg.slot_hot_vram_cap + kB4VramIdxTokenAlign);
    const int s_lo = align_up_tokens(min_useful);
    if (s_hi < s_lo || s_hi <= cfg.slot_hot_vram_cap) {
        out.decision = B4VramIdxPoolDecision::BelowHotSlotCap;
        return out;
    }

    const size_t min_free_bytes = mib_to_bytes_clamped(cfg.min_free_mib);
    for (int s = s_hi; s >= s_lo; s -= kB4VramIdxTokenAlign) {
        const B4VramIdxPoolPlan cand = build_candidate_plan(cfg, s);
        if (free_vram_bytes >= cand.outside_bytes &&
            (free_vram_bytes - cand.outside_bytes) >= min_free_bytes) {
            out = cand;
            out.valid = true;
            out.decision = B4VramIdxPoolDecision::Eligible;
            return out;
        }
    }

    out.decision = B4VramIdxPoolDecision::InsufficientFreeFloor;
    return out;
}

[[nodiscard]] inline constexpr size_t compute_probe_chunk_bytes(
    size_t slab_bytes,
    size_t max_probe_bytes = kB4VramIdxMaxProbeChunkBytes) noexcept
{
    const size_t half_slab = slab_bytes / 2ULL;
    const size_t cap = (max_probe_bytes > 0ULL) ? max_probe_bytes : kB4VramIdxMaxProbeChunkBytes;
    const size_t raw = (half_slab < cap) ? half_slab : cap;
    const size_t aligned = align_down_256(raw);
    return (aligned >= kB4VramIdxMinProbeChunkBytes) ? aligned : 0ULL;
}

[[nodiscard]] inline double compute_one_way_gbs(size_t chunk_bytes, int iters, double elapsed_ms) noexcept {
    if (chunk_bytes == 0ULL || iters <= 0 || !std::isfinite(elapsed_ms) || elapsed_ms <= 0.0) {
        return 0.0;
    }
    return (static_cast<double>(chunk_bytes) * static_cast<double>(iters)) / (elapsed_ms * 1.0e6);
}

[[nodiscard]] inline B4VramIdxPoolDecision evaluate_b4_vram_idx_post_alloc(
    size_t min_free_mib,
    double probe_min_gbs,
    size_t free_after_bytes,
    double measured_one_way_gbs,
    bool probe_required) noexcept
{
    const size_t min_free_bytes = mib_to_bytes_clamped(min_free_mib);
    if (free_after_bytes < min_free_bytes) {
        return B4VramIdxPoolDecision::PostAllocBelowFreeFloor;
    }
    if (probe_required && probe_min_gbs > 0.0) {
        if (!std::isfinite(measured_one_way_gbs) || measured_one_way_gbs < probe_min_gbs) {
            return B4VramIdxPoolDecision::ProbeBelowMinGbs;
        }
    }
    return B4VramIdxPoolDecision::Eligible;
}

// 64-bit per-layer pointer resolver:
//   - layers [0, hot_reused_layers) -> contiguous slices inside d_dsa_idx_k_hot_
//   - layers [hot_reused_layers, num_layers) -> contiguous slices inside d_outside_slab
[[nodiscard]] inline uint8_t* resolve_b4_vram_idx_layer_ptr(
    int layer_ord,
    int hot_reused_layers,
    int num_layers,
    size_t layer_bytes,
    uint8_t* d_hot_base,
    uint8_t* d_outside_base) noexcept
{
    if (layer_ord < 0 || layer_ord >= num_layers || layer_bytes == 0ULL) return nullptr;
    if (layer_ord < hot_reused_layers) {
        return d_hot_base ? (d_hot_base + static_cast<size_t>(layer_ord) * layer_bytes) : nullptr;
    }
    const int out_idx = layer_ord - hot_reused_layers;
    return d_outside_base ? (d_outside_base + static_cast<size_t>(out_idx) * layer_bytes) : nullptr;
}

[[nodiscard]] inline const uint8_t* resolve_b4_vram_idx_layer_ptr(
    int layer_ord,
    int hot_reused_layers,
    int num_layers,
    size_t layer_bytes,
    const uint8_t* d_hot_base,
    const uint8_t* d_outside_base) noexcept
{
    if (layer_ord < 0 || layer_ord >= num_layers || layer_bytes == 0ULL) return nullptr;
    if (layer_ord < hot_reused_layers) {
        return d_hot_base ? (d_hot_base + static_cast<size_t>(layer_ord) * layer_bytes) : nullptr;
    }
    const int out_idx = layer_ord - hot_reused_layers;
    return d_outside_base ? (d_outside_base + static_cast<size_t>(out_idx) * layer_bytes) : nullptr;
}

// Per-slot watermark state machine tracking valid rows [0, valid_rows[slot]) mirrored
// inside the XTX GDDR6 VRAM Index Pool across prefill, W122 restore, multislot spill,
// decode append, tool-peek truncation, and hot-tier re-arm.
struct B4VramIdxWatermarkTracker {
    int slot_cap = 0;
    int num_slots = 0;
    std::array<int32_t, 8> valid_rows{};

    constexpr void reset(int cap, int slots) noexcept {
        slot_cap = std::max(0, cap);
        num_slots = std::clamp(slots, 0, 8);
        valid_rows.fill(0);
    }

    constexpr void invalidate_all() noexcept {
        valid_rows.fill(0);
    }

    constexpr void invalidate_slot(int slot, int32_t keep_rows) noexcept {
        if (slot < 0 || slot >= num_slots) return;
        const int32_t clamped = std::clamp<int32_t>(keep_rows, 0, slot_cap);
        if (valid_rows[static_cast<size_t>(slot)] > clamped) {
            valid_rows[static_cast<size_t>(slot)] = clamped;
        }
    }

    // Computes exact range [out_beg, out_end) to copy from Host-DDR5 into VRAM for
    // an eager sync covering [start_tok, end_tok). Never writes past slot_cap;
    // automatically extends backward to valid_rows[slot] if there was an unmirrored gap.
    [[nodiscard]] constexpr bool compute_sync_range(
        int slot, int start_tok, int end_tok, int& out_beg, int& out_end) const noexcept
    {
        out_beg = 0;
        out_end = 0;
        if (slot < 0 || slot >= num_slots || slot_cap <= 0 || end_tok <= 0) return false;
        const int capped_end = std::min(end_tok, slot_cap);
        const int cur_valid = static_cast<int>(valid_rows[static_cast<size_t>(slot)]);
        const int eff_start = std::max(0, std::min(start_tok, cur_valid));
        if (capped_end <= eff_start) return false;
        out_beg = eff_start;
        out_end = capped_end;
        return true;
    }

    constexpr void record_synced(int slot, int synced_end) noexcept {
        if (slot < 0 || slot >= num_slots || slot_cap <= 0) return;
        const int32_t clamped = static_cast<int32_t>(std::clamp(synced_end, 0, slot_cap));
        if (clamped > valid_rows[static_cast<size_t>(slot)]) {
            valid_rows[static_cast<size_t>(slot)] = clamped;
        }
    }

    // Computes missing prefix [out_beg, out_end) needed before a decode/verify step
    // whose earliest written position in `slot` is `required_prior_rows`.
    // Clamps `required_prior_rows` to `slot_cap` so Wave-130-D split-tail slots
    // (> slot_cap) still sync [0, slot_cap) without ever failing or exceeding slot_cap.
    [[nodiscard]] constexpr bool compute_catchup_range(
        int slot, int required_prior_rows, int& out_beg, int& out_end) const noexcept
    {
        out_beg = 0;
        out_end = 0;
        if (slot < 0 || slot >= num_slots || slot_cap <= 0 || required_prior_rows <= 0) return false;
        const int target_rows = std::min(required_prior_rows, slot_cap);
        const int cur_valid = static_cast<int>(valid_rows[static_cast<size_t>(slot)]);
        if (cur_valid >= target_rows) return false;
        out_beg = std::max(0, cur_valid);
        out_end = target_rows;
        return out_end > out_beg;
    }

    // Advances committed watermark after a decode/verify step commits `n_emitted` tokens
    // starting from `prior_rows` (i.e. rows [0, min(prior_rows + n_emitted, slot_cap)) are valid).
    constexpr void record_committed(int slot, int prior_rows, int n_emitted) noexcept {
        if (slot < 0 || slot >= num_slots || slot_cap <= 0 || prior_rows < 0 || n_emitted <= 0) return;
        if (prior_rows >= slot_cap) return;
        const int64_t end64 = static_cast<int64_t>(prior_rows) + static_cast<int64_t>(n_emitted);
        const int32_t clamped_end = static_cast<int32_t>(std::min<int64_t>(end64, static_cast<int64_t>(slot_cap)));
        if (static_cast<int>(valid_rows[static_cast<size_t>(slot)]) >= prior_rows) {
            valid_rows[static_cast<size_t>(slot)] = clamped_end;
        }
    }
};

enum class B4VramIdxStepReject : uint8_t {
    None              = 0,
    PoolInactive      = 1,
    NotSpilledDisjoint = 2,
    BadFormatOrShape  = 3,
    Pro7WouldDispatch = 4,
    CapExceeded       = 5, // at least one active row has row_len > vram_slot_cap -> Host-DDR5 fallback
    PacketMismatch    = 6,
};

struct B4VramIdxStepInput {
    bool           pool_active         = false;
    bool           w49a_spilled_active = false;
    bool           disjoint_slot_mode  = false;
    bool           pkt_slab_mode       = false;
    bool           idx_int4            = false;
    size_t         idx_row_bytes       = 0;
    bool           pro7_would_dispatch = false;
    // W144-A (NEFON_B4_SEG_PRO7_SPLITK=1): tolerate a would-be remote step (the Pro VII batch RPC
    // then serves those layers between captured GDP segments; the VRAM mirror write-through still
    // runs for the m=1 pass so the pool stays coherent). The plan carries pro7_remote_intent=true.
    // Default false => exact legacy Pro7WouldDispatch reject (Host-DDR5 fallback).
    bool           seg_pro7_splitk     = false;
    int            M                   = 0;
    int            num_slots           = 0;
    int            pageable_slot_cap   = 0;
    int            vram_slot_cap       = 0;
    int            topk_cap            = 2048;
    const int32_t* gdp_slots           = nullptr;
    const int32_t* slot_phys_base      = nullptr;
    const int32_t* write_pos           = nullptr;
    const int32_t* row_lens            = nullptr;
    const int32_t* row_last_pos        = nullptr;
    bool           allow_split_tail    = false; // Wave-130-D: NEFON_B4_VRAM_IDX_SPLIT_TAIL=1 (default false => 7330681)
};

struct B4VramIdxStepPlan {
    bool                eligible = false;
    B4VramIdxStepReject reject   = B4VramIdxStepReject::PoolInactive;
    bool                split_tail_active = false;
    // W144-A: the step was planned despite a would-be Pro VII dispatch (seg_pro7_splitk=true).
    bool                pro7_remote_intent = false;
    uint32_t            slot_mask = 0u;
    std::array<int32_t, kB4VramIdxMaxSlots> slot_min_prior_rows{};
    std::array<int32_t, kB4VramIdxMaxSlots> slot_max_row_len{};
    std::array<int32_t, kB4VramIdxMaxRowsPerStep> remapped_slot_phys_base{};
    std::array<int32_t, kB4VramIdxMaxRowsPerStep> remapped_write_pos{};
    uint64_t            sparse_scan_bytes_per_layer    = 0ULL;
    uint64_t            host_tail_scan_bytes_per_layer = 0ULL;
};

// Evaluates step-level eligibility and computes remapped slot_phys_base / write_pos
// at stride `vram_slot_cap`.
//   - When allow_split_tail == false (default): fails closed to Host-DDR5 (`CapExceeded`)
//     whenever ANY row exceeds `vram_slot_cap` (100% identical to 7330681).
//   - When allow_split_tail == true (Wave-130-D): keeps [0, vram_slot_cap) in GDDR6 for
//     every slot (even when one or more slots exceed vram_slot_cap up to pageable_slot_cap),
//     emits remapped_write_pos[r] = -1 for overflow rows (skip VRAM mirror write while Host
//     still writes normally), clamps slot_min_prior_rows <= vram_slot_cap, and splits scan
//     byte accounting into sparse_scan_bytes_per_layer (GDDR6) + host_tail_scan_bytes_per_layer.
[[nodiscard]] inline B4VramIdxStepPlan evaluate_b4_vram_idx_step(const B4VramIdxStepInput& in) noexcept {
    B4VramIdxStepPlan out{};
    out.slot_min_prior_rows.fill(std::numeric_limits<int32_t>::max());
    out.slot_max_row_len.fill(0);

    if (!in.pool_active) {
        out.reject = B4VramIdxStepReject::PoolInactive;
        return out;
    }
    if (!in.w49a_spilled_active || !in.disjoint_slot_mode || !in.pkt_slab_mode) {
        out.reject = B4VramIdxStepReject::NotSpilledDisjoint;
        return out;
    }
    if (!in.idx_int4 || in.idx_row_bytes != kB4VramIdxRowBytes ||
        in.M < 1 || in.M > kB4VramIdxMaxRowsPerStep ||
        in.num_slots < 2 || in.num_slots > kB4VramIdxMaxSlots ||
        in.pageable_slot_cap <= 0 || in.vram_slot_cap <= 0 ||
        in.vram_slot_cap > in.pageable_slot_cap ||
        !in.gdp_slots || !in.slot_phys_base || !in.write_pos || !in.row_lens || !in.row_last_pos) {
        out.reject = B4VramIdxStepReject::BadFormatOrShape;
        return out;
    }
    if (in.pro7_would_dispatch && !in.seg_pro7_splitk) {
        out.reject = B4VramIdxStepReject::Pro7WouldDispatch;
        return out;
    }
    // W144-A: tolerated remote intent -- plan the step normally (remapped packet for the local
    // scan path, VRAM mirror write-through for the m=1 pass). The engine's in-body batch RPC call
    // site passes the HOST physical stride (not the W129A VRAM stride) so an append RPC inside the
    // scan scope can never compute a wrong host KV pointer.
    out.pro7_remote_intent = in.pro7_would_dispatch;

    bool any_split_tail = false;
    for (int r = 0; r < in.M; ++r) {
        const int slot = in.gdp_slots[r];
        const int rlen = in.row_lens[r];
        const int rlast = in.row_last_pos[r];
        if (slot < 0 || slot >= in.num_slots || rlen <= 0 || rlast != rlen - 1) {
            out.reject = B4VramIdxStepReject::PacketMismatch;
            return out;
        }
        const int64_t expected_host_base = static_cast<int64_t>(slot) * static_cast<int64_t>(in.pageable_slot_cap);
        if (static_cast<int64_t>(in.slot_phys_base[r]) != expected_host_base ||
            static_cast<int64_t>(in.write_pos[r]) != expected_host_base + static_cast<int64_t>(rlast)) {
            out.reject = B4VramIdxStepReject::PacketMismatch;
            return out;
        }
        if (!in.allow_split_tail) {
            if (rlen > in.vram_slot_cap) {
                out.reject = B4VramIdxStepReject::CapExceeded;
                return out;
            }
        } else {
            if (rlen > in.pageable_slot_cap) {
                out.reject = B4VramIdxStepReject::CapExceeded;
                return out;
            }
            if (rlen > in.vram_slot_cap) {
                any_split_tail = true;
            }
        }
        const int32_t vram_base = static_cast<int32_t>(slot * in.vram_slot_cap);
        out.remapped_slot_phys_base[static_cast<size_t>(r)] = vram_base;
        out.remapped_write_pos[static_cast<size_t>(r)] =
            (rlast < in.vram_slot_cap) ? (vram_base + rlast) : -1;
        out.slot_mask |= (1u << static_cast<uint32_t>(slot));
        const int clamped_prior = std::min(rlast, in.vram_slot_cap);
        if (clamped_prior < out.slot_min_prior_rows[static_cast<size_t>(slot)]) {
            out.slot_min_prior_rows[static_cast<size_t>(slot)] = clamped_prior;
        }
        if (rlen > out.slot_max_row_len[static_cast<size_t>(slot)]) {
            out.slot_max_row_len[static_cast<size_t>(slot)] = rlen;
        }
    }

    uint64_t scan_bytes = 0ULL;
    uint64_t host_tail_bytes = 0ULL;
    for (int s = 0; s < in.num_slots; ++s) {
        if ((out.slot_mask & (1u << static_cast<uint32_t>(s))) == 0u) {
            out.slot_min_prior_rows[static_cast<size_t>(s)] = 0;
            continue;
        }
        const int max_len = out.slot_max_row_len[static_cast<size_t>(s)];
        if (max_len > in.topk_cap) {
            const int vram_rows = std::min(max_len, in.vram_slot_cap);
            const int tail_rows = std::max(0, max_len - in.vram_slot_cap);
            scan_bytes      += static_cast<uint64_t>(vram_rows) * kB4VramIdxRowBytes;
            host_tail_bytes += static_cast<uint64_t>(tail_rows) * kB4VramIdxRowBytes;
        }
    }
    out.sparse_scan_bytes_per_layer    = scan_bytes;
    out.host_tail_scan_bytes_per_layer = host_tail_bytes;
    out.split_tail_active              = any_split_tail;
    out.eligible                       = true;
    out.reject                         = B4VramIdxStepReject::None;
    return out;
}

// Host mirror of the GPU split-tail zone selector (`w78_resolve_i4_tile64` / `w78_resolve_i4_row_ptr`
// with hot_sink_len=0, hot_ring_cap=0, hot_prefix_end=vram_slot_cap):
//   - Full 64-token tile [tok_lo, tok_lo + 64) with tok_lo + 64 <= vram_slot_cap => VramFastTile64
//   - Full 64-token tile [tok_lo, tok_lo + 64) with tok_lo >= vram_slot_cap      => HostFastTile64
//   - Straddling tile (tok_lo < vram_slot_cap < tok_lo + 64) or partial tail     => RowFallback
enum class SplitTailTileZone : uint8_t {
    VramFastTile64 = 0,
    HostFastTile64 = 1,
    RowFallback    = 2,
};

[[nodiscard]] inline constexpr SplitTailTileZone classify_split_tail_tile64(
    int tok_lo, int max_seq, int vram_slot_cap) noexcept
{
    const int tok_hi = tok_lo + 64;
    if (tok_lo < 0 || tok_hi > max_seq) return SplitTailTileZone::RowFallback;
    if (vram_slot_cap > 0) {
        if (tok_hi <= vram_slot_cap) return SplitTailTileZone::VramFastTile64;
        if (tok_lo < vram_slot_cap && tok_hi > vram_slot_cap) return SplitTailTileZone::RowFallback;
    }
    return SplitTailTileZone::HostFastTile64;
}

[[nodiscard]] inline const uint8_t* resolve_split_tail_row_ptr(
    int tok,
    const uint8_t* vram_slot_base,
    const uint8_t* host_slot_base,
    int vram_slot_cap,
    size_t row_bytes = kB4VramIdxRowBytes) noexcept
{
    if (vram_slot_base != nullptr && tok >= 0 && tok < vram_slot_cap) {
        return vram_slot_base + static_cast<size_t>(tok) * row_bytes;
    }
    return host_slot_base + static_cast<size_t>(tok) * row_bytes;
}

// ============================================================================
// Part 2: MTP-1L-Only Asymmetric Top-K Routing (TVD=0, <= 96 MiB L3 Cache)
// ============================================================================

inline constexpr float kMtpOnlyTauDisabled  = 0.0f;
inline constexpr float kMtpOnlyTauMin       = 0.50f;
inline constexpr float kMtpOnlyTauMax       = 1.00f;
inline constexpr int   kMtpOnlyMinKDisabled = 0;
inline constexpr int   kMtpOnlyMinKLo       = 3;
inline constexpr int   kMtpOnlyMinKHi       = 10;

// Parses NEFON_MTP_ONLY_TOPK_TAU: nullptr / "" / "0" / <= 0 => 0.0f (disabled, bit-identical
// inheritance of NEFON_MOE_TOPK_TAU_DRAFT); > 0 => clamped to [0.50, 1.00].
[[nodiscard]] inline float parse_mtp_only_topk_tau(const char* s) noexcept {
    if (!s || s[0] == '\0') return kMtpOnlyTauDisabled;
    char* end = nullptr;
    const float v = std::strtof(s, &end);
    if (end == s || !std::isfinite(v) || v <= 0.0f) return kMtpOnlyTauDisabled;
    return std::clamp(v, kMtpOnlyTauMin, kMtpOnlyTauMax);
}

// Parses NEFON_MTP_ONLY_MIN_K: nullptr / "" / "0" / <= 0 => 0 (disabled, bit-identical
// inheritance of NEFON_MOE_TOPK_MIN_K_DRAFT); > 0 => clamped to [3, 10].
[[nodiscard]] inline int parse_mtp_only_min_k(const char* s) noexcept {
    if (!s || s[0] == '\0') return kMtpOnlyMinKDisabled;
    char* end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (end == s || v <= 0L) return kMtpOnlyMinKDisabled;
    return static_cast<int>(std::clamp<long>(v, kMtpOnlyMinKLo, kMtpOnlyMinKHi));
}

struct EffectiveDraftRouterParams {
    float tau_draft   = 1.0f;
    int   min_k_draft = 6;
    bool  apply_kdown = false;
};

// Resolves effective draft routing parameters for launch_nemochonk_router_topk.
// When overrides are 0 (default OFF), returns (base_tau_draft, base_min_k_draft)
// bit-for-bit identically to 776b299.
[[nodiscard]] inline constexpr EffectiveDraftRouterParams resolve_effective_draft_router_params(
    float base_tau_root,
    float base_tau_draft,
    int   base_min_k_draft,
    float mtp_only_tau_override,
    int   mtp_only_min_k_override,
    bool  any_draft_row,
    int   M,
    int   eff_k) noexcept
{
    EffectiveDraftRouterParams out{};
    out.tau_draft = (mtp_only_tau_override > 0.0f)
        ? std::clamp(mtp_only_tau_override, kMtpOnlyTauMin, kMtpOnlyTauMax)
        : base_tau_draft;
    out.min_k_draft = (mtp_only_min_k_override > 0)
        ? std::clamp(mtp_only_min_k_override, kMtpOnlyMinKLo, kMtpOnlyMinKHi)
        : base_min_k_draft;
    out.apply_kdown = ((base_tau_root < 0.9999f) ||
                       (out.tau_draft < 0.9999f && any_draft_row)) &&
                      (M >= 1 && M <= 17) && (eff_k >= 8);
    return out;
}

} // namespace hf::nemochonk::w129a
