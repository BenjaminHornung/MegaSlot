#pragma once

// W50 GSK double-buffered slab planner (Wave-59C design) + W49A Hot-VRAM tier sizing.
//
// 100% header-only C++20, CPU-only (0 CUs, 0 B VRAM, zero CUDA/HIP dependencies, no dependency on
// any other nemochonk header). Namespace: hf::nemochonk::gsk.
//
// Background (nemochonk_engine.cu, READ-ONLY reference):
//   - CpuMqaState owns `num_indexer_layers_` persistent mapped-pinned bounce slices of
//     `idx_bounce_per_layer_bytes` each (16 MiB / layer, 233,016 i4 rows of 72 B at the 8M profile).
//   - GSK (`use_slab_ko_here`, :20679) stages the unpinned DDR5 idx layer slab-by-slab through those
//     slices; every call ends with `cpu_mqa_state_->reset_idx_bounce_valid()` (:21309), so no staged
//     slab ever survives to the next sequential tool chunk, and each slab is staged on the critical
//     path of the scorer (stage -> score -> stage ...).
//
// What this planner decides (pure arithmetic, deterministic):
//   1. Slab geometry: gsk_slab_rows in {4096, 8192}, clamped to (bounce_rows / 2) rounded down to the
//      512-row engine alignment, so that at least TWO ping-pong slots ALWAYS fit inside the existing
//      per-layer bounce slice. Extra VRAM = 0 B, extra pinned RAM = 0 B (slots live inside the slice).
//   2. Residency / validity: each layer slice is a ring of D = floor(bounce_rows / slab_rows) >= 2 slab
//      slots with per-slot tags {slab, rows_valid}. A sequential chunk [start, end) with
//      start == previous end keeps every tag; only a rewind (start < previous end), a gap, a reset /
//      new sequence, or an explicit dirty range invalidates - and then only the affected rows
//      (rewind / dirty: keep everything below the first modified row, trim the straddling slab).
//   3. Schedule: for every slab 0..S-1 an exact op {slab_idx, src_row, row_count, ping_pong_slot,
//      wait_event_slot} so that slab N+1 can be staged on kv_stage_stream_ while slab N is scored on
//      stream_. slot = slab % D, so adjacent slabs never share a slot; a slot is rewritten only after
//      the persistent slot-free event of its previous user (wait_event_slot) - `armed` survives
//      invalidation exactly like the engine's persistent per-slice events.
//   4. W49A Hot-VRAM tier sizing (65,536 -> 131,072 -> 262,144 tokens).
//
// Runtime opt-in (read by the Phase-C wiring, NOT by this header): NEFON_8M_GSK_DOUBLE_BUF=1.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <queue>
#include <vector>

#include "nemochonk_avx512_indexer.hpp"

namespace hf {
namespace nemochonk {
namespace gsk {

inline constexpr uint32_t kSlabRowAlign   = 512;      // engine slab alignment (gsk_slab_rows % 512 == 0)
inline constexpr uint32_t kSlabRowsSmall  = 4096;
inline constexpr uint32_t kSlabRowsLarge  = 8192;
inline constexpr uint32_t kLegacySlabRows = 512;      // slab width assumed by the blueprint's 1,128-copy estimate
inline constexpr uint32_t kIdxRowBytesI4  = 72;       // dsa_idx_k_row_bytes_ (i4, idx_d = 128)
inline constexpr uint32_t kMaxRingSlots   = 64;
inline constexpr uint32_t kMaxLayers      = 16;
inline constexpr uint32_t kMaxRows        = 0x7FFFFFFFu;  // engine positions are int
inline constexpr uint32_t kMinGskTotalRows = 16384;   // engine: total_pos > 16384
inline constexpr uint32_t kMinGskChunkRows = 128;     // engine: M >= 128

// ---------------------------------------------------------------------------
// 1. Slab geometry
// ---------------------------------------------------------------------------

struct GskGeometry {
    uint64_t per_layer_bytes = 0;                 // idx_bounce_per_layer_bytes (4 KiB aligned)
    uint32_t row_bytes       = kIdxRowBytesI4;    // dsa_idx_k_row_bytes_
    uint32_t num_layers      = 8;                 // idx_bounce_num_layers (= num_indexer_layers_)
};

struct GskConfig {
    uint32_t requested_rows = kSlabRowsLarge;     // 4096 or 8192
    uint32_t max_slots      = 0;                  // 0 = use every slot that fits (>= 2 guaranteed)
};

enum class LayoutStatus : uint8_t {
    Ok = 0,
    BadGeometry,        // zero / absurd geometry
    BadRequestedRows,   // not 4096 / 8192
    BounceTooSmall,     // fewer than 2 x 512 rows fit: GSK double buffering is not possible
};

struct GskSlabLayout {
    LayoutStatus status = LayoutStatus::BadGeometry;
    uint32_t requested_rows = 0;
    uint32_t slab_rows      = 0;
    uint32_t slots          = 0;     // D: ring depth per layer slice (>= 2 when ok)
    bool     clamped        = false; // slab_rows < requested_rows
    uint32_t bounce_rows    = 0;     // per_layer_bytes / row_bytes
    uint32_t row_bytes      = 0;
    uint32_t num_layers     = 0;
    uint64_t per_layer_bytes = 0;
    uint64_t slab_bytes     = 0;     // slab_rows * row_bytes
    uint64_t used_bytes_per_layer = 0;  // slots * slab_bytes (<= per_layer_bytes)

    static constexpr uint64_t extra_vram_bytes   = 0;  // slots live inside the existing bounce slices
    static constexpr uint64_t extra_pinned_bytes = 0;

    bool ok() const noexcept { return status == LayoutStatus::Ok; }
    uint64_t slot_offset_bytes(uint32_t slot) const noexcept { return static_cast<uint64_t>(slot) * slab_bytes; }
    uint32_t slab_count(uint32_t total_rows) const noexcept {
        return slab_rows ? static_cast<uint32_t>((static_cast<uint64_t>(total_rows) + slab_rows - 1) / slab_rows) : 0u;
    }

    static GskSlabLayout make(const GskGeometry& g, const GskConfig& c) noexcept {
        GskSlabLayout l;
        l.requested_rows  = c.requested_rows;
        l.row_bytes       = g.row_bytes;
        l.num_layers      = g.num_layers;
        l.per_layer_bytes = g.per_layer_bytes;
        if (g.row_bytes == 0 || g.num_layers == 0 || g.num_layers > kMaxLayers || g.per_layer_bytes == 0) {
            l.status = LayoutStatus::BadGeometry;
            return l;
        }
        const uint64_t rows64 = g.per_layer_bytes / g.row_bytes;
        l.bounce_rows = static_cast<uint32_t>(std::min<uint64_t>(rows64, kMaxRows));
        if (c.requested_rows != kSlabRowsSmall && c.requested_rows != kSlabRowsLarge) {
            l.status = LayoutStatus::BadRequestedRows;
            return l;
        }
        // Two ping-pong slots must fit: slab <= bounce_rows / 2, kept a multiple of 512.
        const uint32_t cap = (l.bounce_rows / 2) / kSlabRowAlign * kSlabRowAlign;
        if (cap < kSlabRowAlign) {
            l.status = LayoutStatus::BounceTooSmall;
            return l;
        }
        l.slab_rows  = std::min(c.requested_rows, cap);
        l.clamped    = l.slab_rows < c.requested_rows;
        l.slab_bytes = static_cast<uint64_t>(l.slab_rows) * g.row_bytes;
        uint32_t d   = static_cast<uint32_t>(std::min<uint64_t>(g.per_layer_bytes / l.slab_bytes, kMaxRingSlots));
        if (c.max_slots != 0) d = std::min(d, std::max<uint32_t>(c.max_slots, 2u));
        l.slots = d;
        l.used_bytes_per_layer = static_cast<uint64_t>(l.slots) * l.slab_bytes;
        l.status = (l.slots >= 2 && l.used_bytes_per_layer <= g.per_layer_bytes) ? LayoutStatus::Ok
                                                                                  : LayoutStatus::BounceTooSmall;
        return l;
    }
};

// The engine's current formula (nemochonk_engine.cu:20676), kept for comparison / documentation.
inline uint32_t engine_legacy_slab_rows(uint32_t bounce_rows) noexcept {
    return bounce_rows >= kSlabRowAlign ? (bounce_rows / kSlabRowAlign) * kSlabRowAlign : 0u;
}

// Numeric part of the engine's `use_slab_ko_here` gate (the pointer / flag conditions stay in the engine).
inline bool gsk_numerically_eligible(uint32_t m_rows, uint32_t total_pos, uint32_t bounce_rows) noexcept {
    return m_rows >= kMinGskChunkRows && total_pos > kMinGskTotalRows && total_pos > bounce_rows;
}

// ---------------------------------------------------------------------------
// 2. Residency / monotonic validity + ping-pong schedule
// ---------------------------------------------------------------------------

struct DirtyRange {
    uint32_t lo = 0;
    uint32_t hi = 0;  // exclusive
    bool empty() const noexcept { return hi <= lo; }
};

struct ChunkRequest {
    uint32_t   layer = 0;
    uint32_t   start = 0;      // past_len
    uint32_t   end   = 0;      // total_pos = past_len + M
    bool       reset = false;  // explicit invalidation (new request / cache flush)
    DirtyRange dirty{};        // host idx rows rewritten since the last chunk (e.g. spec-decode rollback)
};

enum class InvalidateReason : uint8_t { None = 0, NewSequence, Reset, Gap, Rewind, Dirty };

// One entry per slab of the [0, end) sweep, in scoring order.
struct GskOp {
    uint32_t slab_idx        = 0;
    uint32_t src_row         = 0;   // first host row to stage (absolute)
    uint32_t row_count       = 0;   // rows to stage; 0 = slab fully resident (reuse)
    int32_t  ping_pong_slot  = 0;   // slab % slots
    int32_t  wait_event_slot = -1;  // slot-free event to wait on before staging, -1 = none
    uint32_t dst_row         = 0;   // row offset inside the slot (src_row - slab_start)
    uint32_t score_rows      = 0;   // rows the scorer reads from this slab
    bool stage() const noexcept { return row_count > 0; }
};

struct ChunkResult {
    bool             ok = false;
    InvalidateReason reason = InvalidateReason::None;
    uint32_t         rows_kept = 0;          // resident rows that survived the validity step
    uint32_t         slots_invalidated = 0;  // tags dropped or trimmed by the validity step
    uint32_t         slabs_total = 0;
    uint32_t         slabs_staged = 0;
    uint32_t         slabs_reused = 0;
    uint64_t         rows_staged = 0;
};

struct GskSidPruneResult;

class GskSlabPlanner {
public:
    explicit GskSlabPlanner(const GskSlabLayout& layout) : layout_(layout) { reset_all(); }

    const GskSlabLayout& layout() const noexcept { return layout_; }

    // Drops every residency tag but keeps the armed bits (events recorded by earlier GPU work are
    // still pending, exactly like the engine's persistent per-slice events).
    void reset_all() {
        const size_t n = static_cast<size_t>(layout_.ok() ? layout_.num_layers : 0u) * layout_.slots;
        if (tags_.size() != n) {
            tags_.assign(n, Tag{});
        } else {
            for (Tag& t : tags_) {
                t.slab = -1;
                t.rows_valid = 0;
            }
        }
        last_end_.assign(layout_.ok() ? layout_.num_layers : 0u, 0u);
    }

    uint32_t last_end(uint32_t layer) const noexcept { return layer < last_end_.size() ? last_end_[layer] : 0u; }
    // Resident rows of (layer, slab) or 0.
    uint32_t resident_rows(uint32_t layer, uint32_t slab) const noexcept {
        if (!layout_.ok() || layer >= layout_.num_layers) return 0;
        const Tag& t = tags_[idx(layer, slab % layout_.slots)];
        return t.slab == static_cast<int32_t>(slab) ? t.rows_valid : 0u;
    }
    bool slot_armed(uint32_t layer, uint32_t slot) const noexcept {
        return layout_.ok() && layer < layout_.num_layers && slot < layout_.slots && tags_[idx(layer, slot)].armed;
    }

    // Applies the validity step, then emits the full [0, end) sweep and updates the residency state as if
    // the schedule had been executed. `ops` is cleared first. On bad input nothing changes (ok == false).
    ChunkResult plan_chunk(const ChunkRequest& req, std::vector<GskOp>& ops) {
        ops.clear();
        ChunkResult r;
        if (!layout_.ok() || req.layer >= layout_.num_layers || req.end < req.start || req.end > kMaxRows) return r;
        const uint32_t D = layout_.slots, R = layout_.slab_rows;

        // ---- validity: invalidate ONLY on non-monotonic / reset / dirty ----------------------------
        const uint32_t prev_end = last_end_[req.layer];
        uint32_t limit = std::numeric_limits<uint32_t>::max();  // rows >= limit may have changed
        InvalidateReason why = InvalidateReason::None;
        if (req.reset) {
            limit = 0;
            why = InvalidateReason::Reset;
        } else if (req.start == 0) {
            limit = 0;
            why = (prev_end != 0) ? InvalidateReason::NewSequence : InvalidateReason::None;
        } else if (req.start > prev_end) {
            limit = 0;                       // rows in between were written by an unknown party
            why = InvalidateReason::Gap;
        } else if (req.start < prev_end) {
            limit = req.start;               // rewind: everything below `start` is still byte-identical
            why = InvalidateReason::Rewind;
        }                                    // start == prev_end: monotonic append, keep everything
        if (!req.dirty.empty() && req.dirty.lo < limit) {
            limit = req.dirty.lo;
            why = InvalidateReason::Dirty;
        }
        if (skip_trim_ && (why == InvalidateReason::Rewind || why == InvalidateReason::Dirty)) {
            limit = std::numeric_limits<uint32_t>::max();  // injected bug: stale validity survives a rewrite
        }
        for (uint32_t s = 0; s < D; ++s) {
            Tag& t = tags_[idx(req.layer, s)];
            if (t.slab < 0) continue;
            const uint64_t slab_start = static_cast<uint64_t>(t.slab) * R;
            if (slab_start >= limit) {
                t.slab = -1;
                t.rows_valid = 0;
                ++r.slots_invalidated;
            } else if (slab_start + t.rows_valid > limit) {
                t.rows_valid = static_cast<uint32_t>(limit - slab_start);  // straddling slab: keep the clean head
                ++r.slots_invalidated;
            }
        }
        r.reason = why;
        for (uint32_t s = 0; s < D; ++s) r.rows_kept += tags_[idx(req.layer, s)].slab >= 0 ? tags_[idx(req.layer, s)].rows_valid : 0u;

        // ---- sweep: stage only what is missing ------------------------------------------------------
        std::array<uint8_t, kMaxRingSlots> used{};
        const uint32_t S = layout_.slab_count(req.end);
        ops.reserve(S);
        for (uint32_t s = 0; s < S; ++s) {
            const uint32_t slot = s % D;
            Tag& t = tags_[idx(req.layer, slot)];
            const uint64_t slab_start = static_cast<uint64_t>(s) * R;
            const uint32_t need = static_cast<uint32_t>(std::min<uint64_t>(R, req.end - slab_start));
            const uint32_t have = (t.slab == static_cast<int32_t>(s)) ? std::min(t.rows_valid, need) : 0u;
            GskOp op;
            op.slab_idx = s;
            op.ping_pong_slot = static_cast<int32_t>(slot);
            op.score_rows = need;
            if (have >= need) {
                op.src_row = static_cast<uint32_t>(slab_start) + need;
                op.dst_row = need;
                ++r.slabs_reused;
            } else {
                op.src_row = static_cast<uint32_t>(slab_start) + have;
                op.row_count = need - have;
                op.dst_row = have;
                op.wait_event_slot = (used[slot] || t.armed) ? static_cast<int32_t>(slot) : -1;
                t.slab = static_cast<int32_t>(s);
                t.rows_valid = need;
                ++r.slabs_staged;
                r.rows_staged += op.row_count;
            }
            used[slot] = 1;
            ops.push_back(op);
        }
        for (uint32_t s = 0; s < D; ++s) {
            if (used[s]) tags_[idx(req.layer, s)].armed = 1;  // slot-free event is recorded after scoring
        }
        last_end_[req.layer] = req.end;
        r.slabs_total = S;
        r.ok = true;
        return r;
    }

    // Filtered sweep (Wave-67A / Wave-75): emits ops ONLY for slabs with active_slabs[s] != 0.
    // Skipped slabs neither modify residency tags nor consume ring slots.
    // Fail-closed: active_slabs MUST match the exact slab count S for layout_.slab_rows
    // (rejects both undersized masks and wrong-granularity / oversized masks such as a
    // 4096-row mask passed to an 8192-row planner!), and for S > 0 at least one slab must be active.
    ChunkResult plan_chunk_filtered(const ChunkRequest& req,
                                    const std::vector<uint8_t>& active_slabs,
                                    std::vector<GskOp>& ops) {
        if (!layout_.ok() || req.layer >= layout_.num_layers || req.end < req.start || req.end > kMaxRows) {
            ops.clear();
            return ChunkResult{};
        }
        const uint32_t S = layout_.slab_count(req.end);
        if (active_slabs.size() != S) {
            return plan_chunk(req, ops);
        }
        if (S > 0u) {
            bool any_active = false;
            for (uint32_t s = 0; s < S; ++s) {
                if (active_slabs[s] != 0u) {
                    any_active = true;
                    break;
                }
            }
            if (!any_active) {
                return plan_chunk(req, ops);
            }
        }
        ops.clear();
        ChunkResult r;
        const uint32_t D = layout_.slots, R = layout_.slab_rows;

        // ---- validity: identical monotonic/rewind/dirty/gap/reset logic ----
        const uint32_t prev_end = last_end_[req.layer];
        uint32_t limit = std::numeric_limits<uint32_t>::max();
        InvalidateReason why = InvalidateReason::None;
        if (req.reset) {
            limit = 0;
            why = InvalidateReason::Reset;
        } else if (req.start == 0) {
            limit = 0;
            why = (prev_end != 0) ? InvalidateReason::NewSequence : InvalidateReason::None;
        } else if (req.start > prev_end) {
            limit = 0;
            why = InvalidateReason::Gap;
        } else if (req.start < prev_end) {
            limit = req.start;
            why = InvalidateReason::Rewind;
        }
        if (!req.dirty.empty() && req.dirty.lo < limit) {
            limit = req.dirty.lo;
            why = InvalidateReason::Dirty;
        }
        if (skip_trim_ && (why == InvalidateReason::Rewind || why == InvalidateReason::Dirty)) {
            limit = std::numeric_limits<uint32_t>::max();
        }
        for (uint32_t s = 0; s < D; ++s) {
            Tag& t = tags_[idx(req.layer, s)];
            if (t.slab < 0) continue;
            const uint64_t slab_start = static_cast<uint64_t>(t.slab) * R;
            if (slab_start >= limit) {
                t.slab = -1;
                t.rows_valid = 0;
                ++r.slots_invalidated;
            } else if (slab_start + t.rows_valid > limit) {
                t.rows_valid = static_cast<uint32_t>(limit - slab_start);
                ++r.slots_invalidated;
            }
        }
        r.reason = why;
        for (uint32_t s = 0; s < D; ++s) {
            r.rows_kept += tags_[idx(req.layer, s)].slab >= 0 ? tags_[idx(req.layer, s)].rows_valid : 0u;
        }

        // ---- filtered sweep: stage/reuse only active slabs ----
        std::array<uint8_t, kMaxRingSlots> used{};
        ops.reserve(S);
        for (uint32_t s = 0; s < S; ++s) {
            if (active_slabs[s] == 0u) continue;
            const uint32_t slot = s % D;
            Tag& t = tags_[idx(req.layer, slot)];
            const uint64_t slab_start = static_cast<uint64_t>(s) * R;
            const uint32_t need = static_cast<uint32_t>(std::min<uint64_t>(R, req.end - slab_start));
            const uint32_t have = (t.slab == static_cast<int32_t>(s)) ? std::min(t.rows_valid, need) : 0u;
            GskOp op;
            op.slab_idx = s;
            op.ping_pong_slot = static_cast<int32_t>(slot);
            op.score_rows = need;
            if (have >= need) {
                op.src_row = static_cast<uint32_t>(slab_start) + need;
                op.dst_row = need;
                ++r.slabs_reused;
            } else {
                op.src_row = static_cast<uint32_t>(slab_start) + have;
                op.row_count = need - have;
                op.dst_row = have;
                op.wait_event_slot = (used[slot] || t.armed) ? static_cast<int32_t>(slot) : -1;
                t.slab = static_cast<int32_t>(s);
                t.rows_valid = need;
                ++r.slabs_staged;
                r.rows_staged += op.row_count;
            }
            used[slot] = 1;
            ops.push_back(op);
        }
        for (uint32_t s = 0; s < D; ++s) {
            if (used[s]) tags_[idx(req.layer, s)].armed = 1;
        }
        last_end_[req.layer] = req.end;
        r.slabs_total = S;
        r.ok = true;
        return r;
    }

    // Typed filtered sweep (Wave-75): verifies slab_rows granularity + exact mask length
    // against layout_ before pruning; fails closed to full plan_chunk() on any mismatch.
    inline ChunkResult plan_chunk_filtered(const ChunkRequest& req,
                                           const GskSidPruneResult& prune_res,
                                           std::vector<GskOp>& ops);

    // Fault injection for the mutation tests: skips the rewind / dirty trim (stale validity bug).
    void set_skip_nonmonotonic_invalidation_for_test(bool v) noexcept { skip_trim_ = v; }

private:
    struct Tag {
        int32_t  slab = -1;
        uint32_t rows_valid = 0;
        uint8_t  armed = 0;
    };
    size_t idx(uint32_t layer, uint32_t slot) const noexcept { return static_cast<size_t>(layer) * layout_.slots + slot; }

    GskSlabLayout        layout_;
    std::vector<Tag>     tags_;
    std::vector<uint32_t> last_end_;
    bool                 skip_trim_ = false;
};

// Structural verifier for one layer's sweep (independent of the planner state).
inline bool verify_schedule(const GskSlabLayout& L, const std::vector<GskOp>& ops, uint32_t total_rows) noexcept {
    if (!L.ok()) return false;
    const uint32_t S = L.slab_count(total_rows);
    if (ops.size() != S) return false;
    uint64_t scored = 0;
    std::array<int64_t, kMaxRingSlots> last_user;
    last_user.fill(-1);
    for (uint32_t j = 0; j < S; ++j) {
        const GskOp& op = ops[j];
        if (op.slab_idx != j) return false;
        const uint64_t slab_start = static_cast<uint64_t>(j) * L.slab_rows;
        const uint32_t need = static_cast<uint32_t>(std::min<uint64_t>(L.slab_rows, total_rows - slab_start));
        if (op.score_rows != need) return false;
        scored += op.score_rows;
        if (op.ping_pong_slot < 0 || static_cast<uint32_t>(op.ping_pong_slot) >= L.slots) return false;
        if (static_cast<uint32_t>(op.ping_pong_slot) != j % L.slots) return false;
        // staged rows stay inside the slab, the slab inside the slot, the slot inside the bounce slice
        if (op.src_row < slab_start) return false;
        if (op.dst_row != op.src_row - slab_start) return false;
        if (op.row_count > 0) {
            if (op.src_row + static_cast<uint64_t>(op.row_count) != slab_start + need) return false;  // completes the slab
            if (static_cast<uint64_t>(op.dst_row) + op.row_count > L.slab_rows) return false;
            const uint64_t end_byte = L.slot_offset_bytes(static_cast<uint32_t>(op.ping_pong_slot)) +
                                      (static_cast<uint64_t>(op.dst_row) + op.row_count) * L.row_bytes;
            if (end_byte > L.per_layer_bytes) return false;
            const int64_t prev = last_user[static_cast<size_t>(op.ping_pong_slot)];
            if (prev >= 0) {
                // overlapped stage(j) with score(j-1) requires distinct slots; reuse needs the slot-free event
                if (static_cast<int64_t>(j) - prev < 2) return false;
                if (op.wait_event_slot != op.ping_pong_slot) return false;
            }
            if (op.wait_event_slot != -1 && op.wait_event_slot != op.ping_pong_slot) return false;
        } else if (op.src_row != slab_start + need) {
            return false;  // a reuse op must describe a fully resident slab
        }
        last_user[static_cast<size_t>(op.ping_pong_slot)] = j;
    }
    return scored == total_rows;
}

// Structural verifier for a filtered slab schedule produced by plan_chunk_filtered().
// Enforces exact mask length active_slabs.size() == L.slab_count(total_rows).
inline bool verify_filtered_schedule(const GskSlabLayout& L,
                                     const std::vector<GskOp>& ops,
                                     uint32_t total_rows,
                                     const std::vector<uint8_t>& active_slabs) noexcept {
    if (!L.ok()) return false;
    const uint32_t S = L.slab_count(total_rows);
    if (active_slabs.size() != S) return false;
    size_t expected_ops = 0;
    for (uint32_t s = 0; s < S; ++s) {
        if (active_slabs[s] != 0u) ++expected_ops;
    }
    if (ops.size() != expected_ops) return false;
    std::array<int64_t, kMaxRingSlots> last_pos;
    last_pos.fill(-1);
    int64_t prev_slab = -1;
    for (size_t j = 0; j < ops.size(); ++j) {
        const GskOp& op = ops[j];
        if (op.slab_idx >= S || static_cast<int64_t>(op.slab_idx) <= prev_slab) return false;
        if (active_slabs[op.slab_idx] == 0u) return false;
        prev_slab = static_cast<int64_t>(op.slab_idx);
        const uint64_t slab_start = static_cast<uint64_t>(op.slab_idx) * L.slab_rows;
        const uint32_t need = static_cast<uint32_t>(std::min<uint64_t>(L.slab_rows, total_rows - slab_start));
        if (op.score_rows != need) return false;
        if (op.ping_pong_slot < 0 || static_cast<uint32_t>(op.ping_pong_slot) >= L.slots) return false;
        if (static_cast<uint32_t>(op.ping_pong_slot) != op.slab_idx % L.slots) return false;
        if (op.src_row < slab_start) return false;
        if (op.dst_row != op.src_row - slab_start) return false;
        if (op.row_count > 0) {
            if (op.src_row + static_cast<uint64_t>(op.row_count) != slab_start + need) return false;
            if (static_cast<uint64_t>(op.dst_row) + op.row_count > L.slab_rows) return false;
            const uint64_t end_byte = L.slot_offset_bytes(static_cast<uint32_t>(op.ping_pong_slot)) +
                                      (static_cast<uint64_t>(op.dst_row) + op.row_count) * L.row_bytes;
            if (end_byte > L.per_layer_bytes) return false;
            const int64_t prev = last_pos[static_cast<size_t>(op.ping_pong_slot)];
            if (prev >= 0 && op.wait_event_slot != op.ping_pong_slot) return false;
            if (op.wait_event_slot != -1 && op.wait_event_slot != op.ping_pong_slot) return false;
        } else if (op.src_row != slab_start + need) {
            return false;
        }
        last_pos[static_cast<size_t>(op.ping_pong_slot)] = static_cast<int64_t>(j);
    }
    return true;
}

struct PipelineSim {
    double   serial_ns       = 0;  // stage then score, one slab at a time
    double   pipelined_ns    = 0;  // slab N+1 staged on kv_stage_stream_ while slab N is scored on stream_
    uint32_t hazards         = 0;  // stage that began before the previous user of its slot finished scoring
    uint32_t max_inflight_stage_overlap = 0;  // slabs staged while an earlier slab was still being scored
};

// Two-stream timeline: a single copy engine (kv_stage_stream_) and a single compute stream (stream_).
inline PipelineSim simulate_pipeline(const std::vector<GskOp>& ops, double stage_ns_per_row,
                                     double score_ns_per_row) noexcept {
    PipelineSim sim;
    std::vector<double> score_end(ops.size(), 0.0);
    std::array<int64_t, kMaxRingSlots> last_user;
    last_user.fill(-1);
    double stage_free = 0.0, compute_free = 0.0;
    for (size_t j = 0; j < ops.size(); ++j) {
        const GskOp& op = ops[j];
        const size_t slot = static_cast<size_t>(op.ping_pong_slot) % kMaxRingSlots;
        double stage_end = 0.0;
        sim.serial_ns += stage_ns_per_row * op.row_count + score_ns_per_row * op.score_rows;
        if (op.stage()) {
            double start = stage_free;
            const int64_t prev = last_user[slot];
            if (op.wait_event_slot >= 0 && prev >= 0) start = std::max(start, score_end[static_cast<size_t>(prev)]);
            if (prev >= 0 && start + 1e-9 < score_end[static_cast<size_t>(prev)]) ++sim.hazards;  // overwrote a slot still being read
            stage_end = start + stage_ns_per_row * op.row_count;
            stage_free = stage_end;
            if (j > 0 && start + 1e-9 < compute_free) ++sim.max_inflight_stage_overlap;
        }
        const double s0 = std::max(compute_free, stage_end);
        score_end[j] = s0 + score_ns_per_row * op.score_rows;
        compute_free = score_end[j];
        last_user[slot] = static_cast<int64_t>(j);
    }
    sim.pipelined_ns = compute_free;
    return sim;
}

// Slab copies the blueprint charges to a chunk: ceil(total / 512) per layer, none retained across chunks.
inline uint64_t legacy_slab_copies(uint32_t total_rows, uint32_t num_layers) noexcept {
    return static_cast<uint64_t>((static_cast<uint64_t>(total_rows) + kLegacySlabRows - 1) / kLegacySlabRows) * num_layers;
}

// ---------------------------------------------------------------------------
// 3. W49A Hot-VRAM tier sizing (nemochonk_engine.cu:7379-7460)
// ---------------------------------------------------------------------------

inline constexpr uint64_t kMiB = uint64_t{1} << 20;
inline constexpr uint32_t kTier65K  = 65536;
inline constexpr uint32_t kTier131K = 131072;
inline constexpr uint32_t kTier262K = 262144;
inline constexpr uint32_t kDsaKvRowBytes = 256;     // dsa_kv_row_bytes_
// NEFON_LORA_AUTO_INT8=1 frees ~31.3 MiB of VRAM (measured, blueprint Leak #3A): ceil(31.3 MiB).
inline constexpr uint64_t kAutoInt8SavedBytes = 32820429ull;

struct HotTierParams {
    uint32_t idx_layers      = 8;                  // num_indexer_layers_
    uint32_t idx_row_bytes   = kIdxRowBytesI4;     // dsa_idx_k_row_bytes_
    uint32_t dsa_layers      = 8;                  // cfg_.num_dsa_layers
    uint32_t kv_row_bytes    = kDsaKvRowBytes;     // dsa_kv_row_bytes_
    bool     auto_int8       = true;               // NEFON_LORA_AUTO_INT8=1 pays part of the upgrade
    uint64_t auto_int8_saved_bytes = kAutoInt8SavedBytes;
    uint64_t pinned_cap_bytes = 0;                 // kWsl2ZeroCopyCapBytes for the headroom check (0 = not checked)
    uint64_t pinned_already_bytes = 0;             // other mapped-pinned RAM already planned
};

struct HotTierSizing {
    bool     ok = false;
    uint32_t tier_tokens = 0;
    uint64_t idx_vram_bytes = 0;     // arena_ (VRAM)
    uint64_t kv_pinned_bytes = 0;    // mapped pinned host RAM (0 B VRAM)
    int64_t  net_vram_vs_65k_bytes = 0;
    int64_t  net_vram_with_int8_bytes = 0;  // == net_vram_vs_65k when auto_int8 is off
    uint64_t auto_int8_saved_bytes = 0;     // 0 when auto_int8 is off
    bool     pinned_fits_cap = true;
};

inline HotTierSizing size_hot_tier(uint32_t tier_tokens, const HotTierParams& p = HotTierParams{}) noexcept {
    HotTierSizing s;
    s.tier_tokens = tier_tokens;
    if (tier_tokens == 0 || tier_tokens > 524288u || tier_tokens % kSlabRowAlign != 0) return s;
    if (p.idx_layers == 0 || p.idx_row_bytes == 0 || p.dsa_layers == 0 || p.kv_row_bytes == 0) return s;
    s.idx_vram_bytes  = static_cast<uint64_t>(p.idx_layers) * tier_tokens * p.idx_row_bytes;
    s.kv_pinned_bytes = static_cast<uint64_t>(p.dsa_layers) * tier_tokens * p.kv_row_bytes;
    const uint64_t base = static_cast<uint64_t>(p.idx_layers) * kTier65K * p.idx_row_bytes;
    s.net_vram_vs_65k_bytes = static_cast<int64_t>(s.idx_vram_bytes) - static_cast<int64_t>(base);
    s.auto_int8_saved_bytes = p.auto_int8 ? p.auto_int8_saved_bytes : 0;
    s.net_vram_with_int8_bytes = s.net_vram_vs_65k_bytes - static_cast<int64_t>(s.auto_int8_saved_bytes);
    if (p.pinned_cap_bytes != 0) s.pinned_fits_cap = (p.pinned_already_bytes + s.kv_pinned_bytes) <= p.pinned_cap_bytes;
    s.ok = s.pinned_fits_cap;
    return s;
}

// ---------------------------------------------------------------------------
// 4. Wave-67A Exact 0-FN Slab-Level SID Pruner for Prefill (> 512K PCIe fix)
// ---------------------------------------------------------------------------
//
// A 4096-row slab equals exactly 16 consecutive 256-token Avx512BlockSummary
// entries (1 SuperArray superblock); 8192-row slabs aggregate 32 consecutive
// entries using the exact same FP64 enclosing-ball math as
// avx512_idx::super_detail::build_superblock.
//
// Exact 0-False-Negative invariant (per subchunk [q0, q1)):
//   - For every query m in [q0, q1) with causal length row_pos_m = past_len + m + 1:
//     * If !pq_m.all_finite or row_pos_m <= top_k: query m keeps all causal slabs active.
//     * Any causal-tail slab (r0 < row_pos_m < r1) or incomplete/vaulted/mutable/non-finite
//       slab stays unconditionally active and never contributes to tau_m.
//     * A certified lower bound tau_m <= K-th true score on [0, row_pos_m) is computed
//       from (a) full causal slab LB summaries, (b) full causal child-block LB summaries,
//       and (c) optional exact INT4 scoring of unique deduplicated full causal seed blocks
//       (only when every scored seed value for query m is finite).
//     * For each full causal slab s, UB(m, s) = min(UB_slab(m, s), max_{b in s} UB_blk(m, b))
//       (failing closed to +inf if any child bound is non-finite).
//     * Slab s is pruned for the subchunk IFF for EVERY active query m with s < full_causal_slabs[m],
//       UB(m, s) < margin_down(tau_m) (strict inequality preserves exact ties!).
//   - Therefore no top-K token (nor tie with the K-th token) of any query m can ever be skipped.

enum class QueryEvalFormat : uint8_t {
    ExactF32    = 0, // Exact FP32 q & k (CPU Avx512SidIndexer / GPU FP32 non-WMMA kernels)
    WmmaFp16    = 1, // GPU dsa_idx_score_h4_d128_wmma_i4_tm_kernel (FP16 prenorm Q & FP16 K, FP32 out)
    Bf16Fused   = 2, // GPU WmmaFp16 + BF16 score output rounding (dsa_idx_bf16_fused_)
    Unsupported = 3, // Fail-closed: unmodeled GPU kernel / operand rounding format
    OpusK2Q12   = 4, // GPU opus_k2_int4_wmma_scan_kernel<Q_BITS=12> (group-32 INT12 Q & exact INT4 K)
    OpusK2Q8    = 5, // GPU opus_k2_int4_wmma_scan_kernel<Q_BITS=8>  (group-32 INT8 Q & exact INT4 K)
};

struct GskSidPruneConfig {
    uint32_t        slab_rows             = kSlabRowsSmall; // must be a positive multiple of avx512_idx::kBlockSize (256)
    uint32_t        subchunk_queries      = 64;             // B_q (e.g. 64, 128, 512); 0 = single chunk [0, M)
    uint32_t        seed_blocks_per_query = 24;             // top-UB full causal 256-tok seed blocks per query (0 = summary-only)
    uint32_t        max_seed_blocks_total = 0;              // optional cap on unique DDR5 seed blocks per subchunk (0 = uncapped)
    bool            include_eps_i4        = false;          // match Avx512SidIndexer default (false)
    bool            refine_child_blocks   = true;           // refine surviving slabs via 16/32 child block summaries
    bool            pin_newest_causal     = false;          // optionally add newest full causal block per query to seed set
    avx512_idx::BoundMode bound_mode      = avx512_idx::BoundMode::SubsetNorm15;
    QueryEvalFormat eval_format           = QueryEvalFormat::ExactF32;
    // Optional extra downward relative margin on finite tau: tau_adj = tau - |tau| * tau_rel_margin.
    // Note: operand rounding (WmmaFp16), accumulation error (gamma_128), and BF16 output rounding
    // (Bf16Fused) are already bounded rigorously and additively even when tau_rel_margin == 0.0.
    double          tau_rel_margin        = 0.0;
};

struct GskSidSubchunkPlan {
    uint32_t q_begin          = 0;
    uint32_t q_end            = 0;  // exclusive
    uint32_t slab_rows        = 0;  // slab granularity R used to build active_mask
    uint32_t slabs_total      = 0;  // ceil(min(total_pos, past_len + q_end) / slab_rows)
    uint32_t slabs_active     = 0;
    uint32_t slabs_skipped    = 0;
    uint32_t seed_blocks_read = 0;
    uint64_t bytes_full       = 0;
    uint64_t bytes_active     = 0;
    std::vector<uint8_t>  active_mask;     // [slabs_total]: 1 = active, 0 = 0-FN safe skip
    std::vector<uint32_t> active_slab_ids; // sorted ascending indices of active slabs
    bool     fail_closed      = false;

    double slab_skip_ratio() const noexcept {
        return slabs_total ? static_cast<double>(slabs_skipped) / static_cast<double>(slabs_total) : 0.0;
    }
    double byte_skip_ratio() const noexcept {
        return bytes_full ? 1.0 - static_cast<double>(bytes_active) / static_cast<double>(bytes_full) : 0.0;
    }
};

struct GskSidPruneResult {
    bool        ok                     = false;
    bool        fail_closed            = false;
    const char* fallback_reason        = nullptr;
    uint32_t    slab_rows              = 0;  // slab granularity R (4096 / 8192 / aligned)
    uint32_t    slabs_total            = 0;
    uint32_t    slabs_active           = 0;
    uint32_t    slabs_skipped          = 0;
    uint32_t    seed_blocks_read_total = 0;
    uint64_t    chunk_bytes_full       = 0;
    uint64_t    chunk_bytes_active     = 0;
    uint64_t    subchunk_bytes_full    = 0;
    uint64_t    subchunk_bytes_active  = 0;
    std::vector<uint8_t>            active_mask;     // [slabs_total]: union across subchunks
    std::vector<uint32_t>           active_slab_ids; // sorted ascending indices of union active slabs
    std::vector<GskSidSubchunkPlan> subchunks;

    double slab_skip_ratio() const noexcept {
        return slabs_total ? static_cast<double>(slabs_skipped) / static_cast<double>(slabs_total) : 0.0;
    }
    double chunk_byte_skip_ratio() const noexcept {
        return chunk_bytes_full ? 1.0 - static_cast<double>(chunk_bytes_active) / static_cast<double>(chunk_bytes_full) : 0.0;
    }
    double subchunk_byte_skip_ratio() const noexcept {
        return subchunk_bytes_full ? 1.0 - static_cast<double>(subchunk_bytes_active) / static_cast<double>(subchunk_bytes_full) : 0.0;
    }
};

// ---------------------------------------------------------------------------
// Wave-77B: 0-FN active-slab range compaction for the 72 MiB single-shot VRAM idx slab.
//
// Wave-75 stages up to 1,048,576 i4 idx rows (72 MiB @ 72 B/row) into VRAM in one shot and lets
// the GPU brute-force scan them (SID_PRUNE=0: idx=31.5 s @ 513K, 53.0 s @ 670K). Above 512K the
// GskSidSlabPruner already returns an exact 0-FN slab mask for the super-batch (e.g. only slabs
// 10..55 of 256 active at 1M). This helper turns that mask into the minimal set of contiguous
// DMA ranges covering exactly the active rows, packs them into shots of <= max_vram_slab_rows
// rows (split slab-aligned once the active set exceeds one shot) and emits the exact
// compact_row -> orig_row remap. Rows of pruned slabs are never staged: the pruner's 0-FN proof is
// inherited unchanged, so the GPU scans only the compact active subset with a 100% 0-FN guarantee.
//
// Pure arithmetic, header-only, deterministic; no engine dependency.
// ---------------------------------------------------------------------------

inline constexpr uint32_t kVramIdxSlabRows72MiB = 1048576u;   // 72 MiB / kIdxRowBytesI4

struct CompactSlabShot {
    uint32_t compact_begin = 0;   // global compact row of the shot's first row
    uint32_t compact_end   = 0;   // exclusive
    uint32_t rows          = 0;   // compact_end - compact_begin (<= max_vram_slab_rows)
};

struct CompactSlabRange {
    uint32_t shot_idx   = 0;      // VRAM slab shot this chunk is packed into
    uint32_t slab_begin = 0;      // first source slab of the chunk (always slab-aligned)
    uint32_t src_row    = 0;      // = slab_begin * slab_rows
    uint32_t row_count  = 0;      // rows staged from [src_row, src_row + row_count); whole slabs except the tail
    uint32_t dst_row    = 0;      // offset inside the shot; global compact row = shot_table[shot_idx].compact_begin + dst_row
};

struct CompactActiveSlabPlan {
    bool        ok            = false;
    const char* error         = nullptr;   // null when ok; on failure every vector is empty
    uint32_t    total_rows    = 0;         // super-batch rows after tail clamping
    uint32_t    slab_rows     = 0;
    uint32_t    n_slabs       = 0;
    uint32_t    slabs_active  = 0;         // active slabs holding >= 1 real row
    uint32_t    active_rows   = 0;         // rows staged == compact_to_orig_row.size()
    uint32_t    max_shot_rows = 0;
    uint32_t    shots         = 0;         // = shot_table.size() = ceil(active_rows / max_shot_rows)
    std::vector<CompactSlabShot>  shot_table;          // [shots]; every shot but the last is exactly full
    std::vector<CompactSlabRange> ranges;              // ascending src_row, tiling [0, active_rows) compactly
    std::vector<uint32_t>         compact_to_orig_row; // [active_rows]: strict bijection onto the active rows
    std::vector<uint32_t>         active_slab_ids;     // sorted ascending

    double row_compaction_ratio() const noexcept {     // total_rows / active_rows (>= 1)
        return active_rows ? static_cast<double>(total_rows) / static_cast<double>(active_rows) : 0.0;
    }
    double row_skip_ratio() const noexcept {
        return total_rows ? 1.0 - static_cast<double>(active_rows) / static_cast<double>(total_rows) : 0.0;
    }
};

// `active_mask[s] != 0` marks slab s (rows [s * slab_rows, min(total_rows, (s + 1) * slab_rows)))
// as 0-FN required. `total_rows` = 0 means "all n_slabs slabs are full". Active slabs that lie
// entirely beyond total_rows (mask longer than the real super-batch) stage nothing and are dropped.
// Fails closed (ok = false, empty vectors) on null mask / zero geometry / mask too short for
// total_rows / slab_rows > max_vram_slab_rows (a single slab must fit one shot).
inline CompactActiveSlabPlan build_compact_slab_ranges(
    const uint8_t* active_mask, uint32_t n_slabs, uint32_t slab_rows,
    uint32_t total_rows, uint32_t max_vram_slab_rows)
{
    CompactActiveSlabPlan p;
    auto fail = [&](const char* why) {
        p.ok = false;
        p.error = why;
        p.shot_table.clear();
        p.ranges.clear();
        p.compact_to_orig_row.clear();
        p.active_slab_ids.clear();
        return p;
    };
    if (slab_rows == 0 || max_vram_slab_rows == 0) return fail("zero slab geometry");
    if (n_slabs > kMaxRows / slab_rows) return fail("slab grid overflows the row index space");
    const uint64_t grid_rows = static_cast<uint64_t>(n_slabs) * slab_rows;
    if (total_rows > grid_rows) return fail("total_rows exceeds n_slabs * slab_rows (mask too short)");
    if (slab_rows > max_vram_slab_rows) return fail("slab_rows exceeds max_vram_slab_rows (one slab must fit one shot)");
    if (n_slabs > 0 && active_mask == nullptr) return fail("null active_mask");
    if (total_rows == 0) total_rows = static_cast<uint32_t>(grid_rows);
    p.total_rows    = total_rows;
    p.slab_rows     = slab_rows;
    p.n_slabs       = n_slabs;
    p.max_shot_rows = max_vram_slab_rows;

    // Pass 1: active slabs that hold real rows (tail-clamped) -> ascending active_slab_ids.
    uint64_t active_rows = 0;
    for (uint32_t s = 0; s < n_slabs; ++s) {
        if (active_mask[s] == 0) continue;
        const uint64_t r0 = static_cast<uint64_t>(s) * slab_rows;
        if (r0 >= total_rows) continue;
        active_rows += std::min<uint64_t>(total_rows, r0 + slab_rows) - r0;
        p.active_slab_ids.push_back(s);
    }
    p.slabs_active = static_cast<uint32_t>(p.active_slab_ids.size());
    p.active_rows  = static_cast<uint32_t>(active_rows);   // <= total_rows <= kMaxRows by construction
    if (active_rows == 0) {
        p.ok = true;
        return p;
    }

    // Pass 2: maximal runs of consecutive active slabs (the minimal DMA ranges before chunking).
    std::vector<std::pair<uint32_t, uint32_t>> runs;   // [slab_begin, slab_end)
    for (uint32_t i = 0; i < p.active_slab_ids.size();) {
        uint32_t j = i;
        while (j + 1 < p.active_slab_ids.size() &&
               p.active_slab_ids[j + 1] == p.active_slab_ids[j] + 1) {
            ++j;
        }
        runs.emplace_back(p.active_slab_ids[i], p.active_slab_ids[j] + 1);
        i = j + 1;
    }

    // Pass 3: pack whole slabs into shots of slabs_per_shot slabs; a run that crosses a shot
    // boundary is split there (slab-aligned), so every shot but the last is exactly full and the
    // shot count is the row-exact minimum ceil(active_rows / max_vram_slab_rows).
    const uint32_t slabs_per_shot = max_vram_slab_rows / slab_rows;   // >= 1 (validated above)
    p.compact_to_orig_row.reserve(active_rows);
    uint32_t shot_idx = 0, shot_slabs = 0, compact_begin = 0, dst = 0;
    for (const auto& run : runs) {
        uint32_t sb = run.first;
        while (sb < run.second) {
            if (shot_slabs == slabs_per_shot) {
                p.shot_table.push_back(CompactSlabShot{compact_begin, compact_begin + dst, dst});
                ++shot_idx;
                shot_slabs   = 0;
                compact_begin += dst;
                dst          = 0;
            }
            const uint32_t take = std::min(run.second - sb, slabs_per_shot - shot_slabs);
            const uint64_t src  = static_cast<uint64_t>(sb) * slab_rows;
            const uint32_t cnt  = static_cast<uint32_t>(
                std::min<uint64_t>(static_cast<uint64_t>(slab_rows) * take, total_rows - src));
            p.ranges.push_back(CompactSlabRange{shot_idx, sb, static_cast<uint32_t>(src), cnt, dst});
            for (uint32_t k = 0; k < cnt; ++k) p.compact_to_orig_row.push_back(static_cast<uint32_t>(src) + k);
            dst       += cnt;
            shot_slabs += take;
            sb        += take;
        }
    }
    p.shot_table.push_back(CompactSlabShot{compact_begin, compact_begin + dst, dst});
    p.shots = shot_idx + 1;
    p.ok    = true;
    return p;
}

namespace sid_prune_detail {

inline bool summary_fields_usable(const avx512_idx::Avx512BlockSummary& s, uint32_t expected_count) noexcept {
    if ((s.flags & (avx512_idx::kFlagVaultedInf | avx512_idx::kFlagMutableTail)) != 0u) return false;
    if (s.valid_count != expected_count || expected_count == 0u) return false;
    if (!std::isfinite(s.radius_l2) || s.radius_l2 < 0.0f) return false;
    if (!std::isfinite(s.max_norm_l2) || s.max_norm_l2 < 0.0f) return false;
    if (!std::isfinite(s.eps_i4_max) || s.eps_i4_max < 0.0f) return false;
    for (int d = 0; d < avx512_idx::kHeadDim; ++d) {
        if (!std::isfinite(s.centroid[d])) return false;
    }
    return true;
}

inline double apply_tau_down_margin(double tau, double rel_margin) noexcept {
    if (!std::isfinite(tau) || rel_margin <= 0.0) return tau;
    return tau - std::fabs(tau) * rel_margin;
}

// Exact IEEE-754 error constants for Wave-75 airtight WMMA/OpusK2/BF16 bounds.
// - kGamma128Rtz covers worst-case arbitrary-order directed/RTZ 128-term tensor-core
//   FP32 accumulation (u_rtz = 2^-23 = 2 * u_f32), strictly covering both AMD RDNA3
//   v_wmma_f32_16x16x16_f16 and NVIDIA mma.sync.m16n8k16.f32.f16.f16.f32.
// - kMinNormalF32 = 2^-126 bounds single-op FP32/BF16 flush-to-zero (FTZ) error.
// - kRcpUlpBracket = 8 brackets HIP v_rcp_f32 / CUDA rcp.approx.f32 divergence on
//   1.0f / q_sc so midpoint-sensitive coordinates get exact 1-ULP operand uncertainty
//   while 99.99% of coordinates incur 0 uncertainty.
inline constexpr double kMinNormalF32     = 1.1754943508222875e-38; // 2^-126
inline constexpr double kUnitRoundoffRtz  = 1.0 / 8388608.0;        // 2^-23
inline constexpr double kGamma128Rtz      =
    (128.0 * kUnitRoundoffRtz) / (1.0 - 128.0 * kUnitRoundoffRtz);
inline constexpr double kMaxSafeF32Dot    = 1.0e36;                 // fail closed well before FLT_MAX
inline constexpr double kMaxSafeF32Score  = 3.3e38;                 // fail closed before F32/BF16 Inf
inline constexpr int    kRcpUlpBracket    = 8;

inline float step_f32_ulps(float x, int steps) noexcept {
    if (!std::isfinite(x)) return x;
    const float dir = (steps >= 0) ? std::numeric_limits<float>::infinity()
                                   : -std::numeric_limits<float>::infinity();
    const int n = (steps >= 0) ? steps : -steps;
    float y = x;
    for (int i = 0; i < n; ++i) {
        y = std::nextafter(y, dir);
    }
    return y;
}

// Certified error profile for the target scorer (Wave-67A/Wave-75 Astra P0/P1 airtight fix).
struct EvalErrorSpec {
    bool    supported   = false;
    bool    fp16_q      = false;
    int32_t k2_qmax     = 0;    // 2047 for OpusK2Q12, 127 for OpusK2Q8, 0 otherwise
    double  k_rel_err   = 0.0;  // |k_eval[d] - k_f32[d]| <= k_rel_err * |k_f32[d]| + k_abs_err
    double  k_abs_err   = 0.0;
    double  max_k_norm  = std::numeric_limits<double>::infinity(); // fail-closed above FP16 overflow margin
    double  out_rel_err = 0.0;  // output rounding (e.g., BF16 2^-8)
    double  out_abs_err = 0.0;
};

inline EvalErrorSpec make_eval_error_spec(QueryEvalFormat fmt) noexcept {
    EvalErrorSpec s;
    switch (fmt) {
        case QueryEvalFormat::ExactF32:
            s.supported = true;
            return s;
        case QueryEvalFormat::WmmaFp16:
            // Matches dsa_idx_q_prepare_wht128_kernel<true> (:6357-6366) and
            // dsa_idx_score_h4_d128_wmma_i4_tm_kernel (:7889-8060):
            //   q16 = fp16_rn(q * (1 / q_sc)), w_eff = w * q_sc
            //   hs  = fp16_rn(0.5 * sc), |hs - 0.5*sc| <= 2^-25
            //   k16 = hfma2(nibble - 8, sc_h, hs)
            //   => |k16 - k_f32| <= 2^-11 * |k_f32| + (2 + 2^-11) * 2^-25 < 2^-11 * |k_f32| + 2^-23.
            // Because every group-32 element has |nibble - 7.5| >= 0.5:
            //   if nibble==0 appears, ||k||_2 >= sqrt(7.5^2 + 31*0.25)*|sc| = 8*|sc|,
            //   so ||k||_2 <= 55000 guarantees |-8*sc| <= 55000 < 65504 (zero FP16 overflow!).
            s.supported  = true;
            s.fp16_q     = true;
            s.k_rel_err  = 1.0 / 2048.0;               // 2^-11
            s.k_abs_err  = 1.0 / 8388608.0;            // 2^-23
            s.max_k_norm = 55000.0;
            return s;
        case QueryEvalFormat::Bf16Fused:
            // GPU WmmaFp16 operands + BF16 score output rounding (u_bf16 = 2^-8, FTZ <= 2^-126).
            s.supported   = true;
            s.fp16_q      = true;
            s.k_rel_err   = 1.0 / 2048.0;
            s.k_abs_err   = 1.0 / 8388608.0;
            s.max_k_norm  = 55000.0;
            s.out_rel_err = 1.0 / 256.0;               // 2^-8
            s.out_abs_err = kMinNormalF32;             // >= 2^-133 BF16 subnormal & covers FTZ 2^-126
            return s;
        case QueryEvalFormat::OpusK2Q12:
            // GPU opus_k2_prep_q_i4_kernel<12> + k2_wmma_score_tile_loaded<12>:
            // Exact INT4 keys & exact FP32 group scales (k_rel_err = k_abs_err = 0),
            // exact int32 group-32 dot products with group-32 INT12 quantized Q.
            s.supported = true;
            s.k2_qmax   = 2047;
            return s;
        case QueryEvalFormat::OpusK2Q8:
            // GPU opus_k2_prep_q_i4_kernel<8> + k2_wmma_score_tile_loaded<8>.
            s.supported = true;
            s.k2_qmax   = 127;
            return s;
        case QueryEvalFormat::Unsupported:
        default:
            return s;
    }
}

struct PreparedEvalMeta {
    double q_l1_group[avx512_idx::kNumHeads][avx512_idx::kNumGroups]{};
    double q_l1_total[avx512_idx::kNumHeads]{};
    // Per-head / per-group operand rounding uncertainty from approximate GPU 1.0f/q_sc
    // (v_rcp_f32 / rcp.approx.f32) across FP16 or INT12/INT8 rounding midpoints.
    // Exactly 0 on non-midpoint coordinates -> zero pruning loss on normal workloads.
    double q_uncert_l1_group[avx512_idx::kNumHeads][avx512_idx::kNumGroups]{};
    double q_uncert_l1_total[avx512_idx::kNumHeads]{};
    double q_uncert_l2[avx512_idx::kNumHeads]{};
};

// Prepares PreparedQuery matching the exact operand quantization of `spec`:
// - ExactF32: identical to prepare_query(q_in, w_in, pq_out).
// - WmmaFp16 / Bf16Fused: quantizes q per head using the exact GPU pre-norm FP16 formula
//   (am = max |q|, q_sc = (am > 1e-6f) ? am * (1/16) : 1.0f, inv_q = 1.0f / q_sc,
//    q16 = fp16_rn(q * inv_q), w_eff = w * q_sc) and brackets ±8 FP32 ULPs on q * inv_q
//   to absorb approximate GPU reciprocal (v_rcp_f32) rounding flips at FP16 midpoints.
// - OpusK2Q12 / OpusK2Q8: quantizes q per (head, group-32) matching opus_k2_prep_q_i4_kernel
//   with ±8 FP32 ULP midpoint bracketing.
inline void prepare_eval_query(const float* q_in,
                               const float* w_in,
                               const EvalErrorSpec& spec,
                               avx512_idx::PreparedQuery& pq_out,
                               PreparedEvalMeta& meta_out) noexcept {
    constexpr int H = avx512_idx::kNumHeads;
    constexpr int D = avx512_idx::kHeadDim;
    constexpr int G = avx512_idx::kNumGroups;
    constexpr int GS = avx512_idx::kGroupSize;

    alignas(64) float q_eval[H * D];
    double q_uncert[H * D]{};
    float w_eval[H];
    bool ok = spec.supported;

    for (int h = 0; h < H; ++h) {
        const float* qh = q_in + static_cast<size_t>(h) * D;
        const float wh = w_in[h];
        if (!std::isfinite(wh)) ok = false;
        if (spec.fp16_q) {
            float am = 0.0f;
            for (int d = 0; d < D; ++d) {
                const float v = qh[d];
                if (!std::isfinite(v)) {
                    ok = false;
                    am = std::numeric_limits<float>::infinity();
                    break;
                }
                const float av = std::fabs(v);
                if (av > am) am = av;
            }
            const bool scaled = std::isfinite(am) && (am > 1e-6f);
            const float q_sc = scaled ? (am * (1.0f / 16.0f)) : 1.0f;
            const float inv_q = (q_sc > 0.0f && std::isfinite(q_sc)) ? (1.0f / q_sc) : 1.0f;
            w_eval[h] = wh * q_sc;
            if (!std::isfinite(inv_q) || !std::isfinite(w_eval[h])) ok = false;
            for (int d = 0; d < D; ++d) {
                const float x_mid = qh[d] * inv_q;
                const uint16_t h16 = avx512_idx::f32_to_fp16_bits(x_mid);
                const float v16 = avx512_idx::fp16_bits_to_f32(h16);
                q_eval[h * D + d] = v16;
                if (!std::isfinite(x_mid) || !std::isfinite(v16)) {
                    ok = false;
                    q_uncert[h * D + d] = 0.0;
                    continue;
                }
                if (scaled) {
                    const float x_lo = step_f32_ulps(x_mid, -kRcpUlpBracket);
                    const float x_hi = step_f32_ulps(x_mid,  kRcpUlpBracket);
                    const float v_lo = avx512_idx::fp16_bits_to_f32(avx512_idx::f32_to_fp16_bits(x_lo));
                    const float v_hi = avx512_idx::fp16_bits_to_f32(avx512_idx::f32_to_fp16_bits(x_hi));
                    if (!std::isfinite(v_lo) || !std::isfinite(v_hi)) {
                        ok = false;
                        q_uncert[h * D + d] = 0.0;
                    } else {
                        q_uncert[h * D + d] = std::max(
                            std::fabs(static_cast<double>(v_hi) - static_cast<double>(v16)),
                            std::fabs(static_cast<double>(v16) - static_cast<double>(v_lo)));
                    }
                } else {
                    q_uncert[h * D + d] = 0.0;
                }
            }
        } else if (spec.k2_qmax > 0) {
            w_eval[h] = wh;
            const float inv_qmax = 1.0f / static_cast<float>(spec.k2_qmax);
            const float qmax_f = static_cast<float>(spec.k2_qmax);
            auto quant_k2 = [&](float s) noexcept -> int32_t {
                const float r = std::nearbyint(s); // RTNE, matches CUDA/HIP rintf() in default mode
                if (r >= qmax_f) return spec.k2_qmax;
                if (r <= -qmax_f) return -spec.k2_qmax;
                return static_cast<int32_t>(r);
            };
            for (int g = 0; g < G; ++g) {
                const int base = g * GS;
                float amax = 0.0f;
                for (int i = 0; i < GS; ++i) {
                    const float v = qh[base + i];
                    if (!std::isfinite(v)) {
                        ok = false;
                        amax = std::numeric_limits<float>::infinity();
                        break;
                    }
                    const float av = std::fabs(v);
                    if (av > amax) amax = av;
                }
                const float q_sc = (std::isfinite(amax) && amax > 0.0f) ? (amax * inv_qmax) : 0.0f;
                const float inv_sc = (q_sc > 0.0f && std::isfinite(q_sc)) ? (1.0f / q_sc) : 0.0f;
                if (q_sc > 0.0f && !std::isfinite(inv_sc)) ok = false;
                for (int i = 0; i < GS; ++i) {
                    const int idx = h * D + base + i;
                    if (!(inv_sc > 0.0f) || !std::isfinite(inv_sc)) {
                        q_eval[idx] = 0.0f;
                        q_uncert[idx] = 0.0;
                        continue;
                    }
                    const float x_mid = qh[base + i] * inv_sc;
                    const int32_t qi = quant_k2(x_mid);
                    const double q_exact = static_cast<double>(qi) * static_cast<double>(q_sc);
                    const float q_f = static_cast<float>(q_exact);
                    q_eval[idx] = q_f;
                    if (!std::isfinite(x_mid) || !std::isfinite(q_f)) {
                        ok = false;
                        q_uncert[idx] = 0.0;
                        continue;
                    }
                    const int32_t qi_lo = quant_k2(step_f32_ulps(x_mid, -kRcpUlpBracket));
                    const int32_t qi_hi = quant_k2(step_f32_ulps(x_mid,  kRcpUlpBracket));
                    const double dq_lo = std::fabs(static_cast<double>(qi_lo) * static_cast<double>(q_sc) - static_cast<double>(q_f));
                    const double dq_hi = std::fabs(static_cast<double>(qi_hi) * static_cast<double>(q_sc) - static_cast<double>(q_f));
                    const double dq_rep = std::fabs(q_exact - static_cast<double>(q_f));
                    q_uncert[idx] = std::max({dq_lo, dq_hi, dq_rep});
                }
            }
        } else {
            w_eval[h] = wh;
            for (int d = 0; d < D; ++d) {
                const float v = qh[d];
                q_eval[h * D + d] = v;
                q_uncert[h * D + d] = 0.0;
                if (!std::isfinite(v)) ok = false;
            }
        }
    }

    avx512_idx::prepare_query(q_eval, w_eval, pq_out);
    if (!ok) pq_out.all_finite = false;

    for (int h = 0; h < H; ++h) {
        double tot = 0.0;
        double u_tot = 0.0;
        double u_sq = 0.0;
        for (int g = 0; g < G; ++g) {
            double gl1 = 0.0;
            double ul1 = 0.0;
            const int base = h * D + g * GS;
            for (int i = 0; i < GS; ++i) {
                const double av = std::fabs(static_cast<double>(q_eval[base + i]));
                if (std::isfinite(av)) gl1 += av;
                const double uv = q_uncert[base + i];
                if (std::isfinite(uv) && uv > 0.0) {
                    ul1 += uv;
                    u_sq += uv * uv;
                }
            }
            meta_out.q_l1_group[h][g] = gl1;
            meta_out.q_uncert_l1_group[h][g] = ul1;
            tot += gl1;
            u_tot += ul1;
        }
        meta_out.q_l1_total[h] = tot;
        meta_out.q_uncert_l1_total[h] = u_tot;
        meta_out.q_uncert_l2[h] = std::sqrt(u_sq) * (1.0 + 1e-12);
    }
}

// Certified 0-FN block/slab bounds accounting for:
//   - exact quantized operands (q_eval, w_eval) + GPU v_rcp_f32 midpoint uncertainty
//   - k operand rounding error (e.g. FP16 hfma2 k_h16 in WmmaFp16)
//   - worst-case arbitrary-order RTZ+FTZ D=128 FP32 dot-product accumulation (kGamma128Rtz)
//   - per-head weighting & 4-head FMA reduction rounding + FP32 overflow guard
//   - output rounding error (e.g. BF16 2^-8 + FTZ in Bf16Fused)
inline void compute_eval_bounds_0fn(const avx512_idx::PreparedQuery& pq_eval,
                                    const PreparedEvalMeta& meta,
                                    const EvalErrorSpec& spec,
                                    const avx512_idx::Avx512BlockSummary& blk,
                                    bool include_eps_i4,
                                    avx512_idx::BoundMode bound_mode,
                                    double& out_lb,
                                    double& out_ub) noexcept {
    constexpr double kInf = std::numeric_limits<double>::infinity();
    if (!spec.supported || !pq_eval.all_finite ||
        (blk.flags & (avx512_idx::kFlagVaultedInf | avx512_idx::kFlagMutableTail)) != 0u ||
        !std::isfinite(blk.max_norm_l2) || blk.max_norm_l2 < 0.0f ||
        static_cast<double>(blk.max_norm_l2) > spec.max_k_norm) {
        out_lb = -kInf;
        out_ub =  kInf;
        return;
    }

    double lb = -kInf;
    double ub =  kInf;
    avx512_idx::compute_block_bounds_zero_fn_mode(pq_eval, blk, include_eps_i4, bound_mode, lb, ub);
    if (!std::isfinite(lb) || !std::isfinite(ub)) {
        out_lb = -kInf;
        out_ub =  kInf;
        return;
    }

    const double k_norm_eff =
        (static_cast<double>(blk.max_norm_l2) +
         (include_eps_i4 ? static_cast<double>(blk.eps_i4_max) : 0.0)) * (1.0 + 1e-5);
    double extra_err = 0.0;
    for (int h = 0; h < avx512_idx::kNumHeads; ++h) {
        const double aw = std::fabs(static_cast<double>(pq_eval.w[h]));
        const double qn = pq_eval.q_norm[h];
        const double q1 = meta.q_l1_total[h];
        const double qu2 = meta.q_uncert_l2[h];
        const double qu1 = meta.q_uncert_l1_total[h];
        const double s1 = qn * k_norm_eff;
        const double q_unc_s1 = qu2 * k_norm_eff;
        const double s1_gpu =
            (s1 + q_unc_s1) * (1.0 + spec.k_rel_err) + spec.k_abs_err * (q1 + qu1);
        // Fail closed before any GPU FP32 intermediate dot or weighted head term can overflow.
        if (!std::isfinite(s1_gpu) || s1_gpu > kMaxSafeF32Dot || aw * s1_gpu > kMaxSafeF32Dot) {
            out_lb = -kInf;
            out_ub =  kInf;
            return;
        }
        const double k_err = spec.k_rel_err * s1 + spec.k_abs_err * q1;
        const double q_unc_err = q_unc_s1 * (1.0 + spec.k_rel_err) + spec.k_abs_err * qu1;
        const double acc_err = kGamma128Rtz * s1_gpu + 128.0 * kMinNormalF32;
        const double sum_err = 16.0 * avx512_idx::kUnitRoundoffF32 * s1_gpu;
        extra_err += aw * (k_err + q_unc_err + acc_err + sum_err);
    }
    extra_err = extra_err * (1.0 + 1e-12) + 16.0 * kMinNormalF32;
    if (extra_err > 0.0) extra_err += 1e-30;
    lb -= extra_err;
    ub += extra_err;
    if (!pq_eval.has_neg_weight && lb < 0.0) lb = 0.0;
    if (spec.out_rel_err > 0.0 || spec.out_abs_err > 0.0) {
        lb -= std::fabs(lb) * spec.out_rel_err + spec.out_abs_err;
        ub += std::fabs(ub) * spec.out_rel_err + spec.out_abs_err;
        if (!pq_eval.has_neg_weight && lb < 0.0) lb = 0.0;
    }
    if (!std::isfinite(lb) || !std::isfinite(ub) ||
        std::fabs(lb) > kMaxSafeF32Score || std::fabs(ub) > kMaxSafeF32Score) {
        out_lb = -kInf;
        out_ub =  kInf;
        return;
    }
    out_lb = std::nextafter(lb, -kInf);
    out_ub = std::nextafter(ub,  kInf);
}

// Certified worst-case absolute error between score_block_multi_exact_avx512(pq_eval, row)
// and ANY target reduction order / operand rounding described by `spec` (Astra P1 fix).
// Uses block-wide max_g_sc[0..3] so the error bound is O(1) per (block, query).
inline bool compute_block_max_group_scales(const uint8_t* blk_rows,
                                           int32_t count,
                                           const EvalErrorSpec& spec,
                                           double out_max_sc[avx512_idx::kNumGroups]) noexcept {
    for (int g = 0; g < avx512_idx::kNumGroups; ++g) out_max_sc[g] = 0.0;
    for (int32_t t = 0; t < count; ++t) {
        const uint8_t* row = blk_rows + static_cast<size_t>(t) * avx512_idx::kRowBytesI4;
        double norm_sq_upper = 0.0;
        for (int g = 0; g < avx512_idx::kNumGroups; ++g) {
            uint16_t h_sc = 0;
            std::memcpy(&h_sc, row + avx512_idx::kPackedBytes + g * 2, sizeof(uint16_t));
            const float sc_f = avx512_idx::fp16_bits_to_f32(h_sc);
            if (!std::isfinite(sc_f) || sc_f < 0.0f) return false;
            const double sc_d = static_cast<double>(sc_f);
            if (sc_d > out_max_sc[g]) out_max_sc[g] = sc_d;
            // Conservative per-row FP16 k_h16 overflow guard (WmmaFp16/Bf16Fused only).
            norm_sq_upper += 32.0 * (8.0 * sc_d) * (8.0 * sc_d);
            if (spec.fp16_q && 8.0 * sc_d > 65000.0) return false;
        }
        if (std::isfinite(spec.max_k_norm) && std::sqrt(norm_sq_upper) > spec.max_k_norm * 1.1) {
            return false;
        }
    }
    return true;
}

// Backwards-compatible overload preserving the Wave-67A signature.
inline bool compute_block_max_group_scales(const uint8_t* blk_rows,
                                           int32_t count,
                                           double max_k_norm,
                                           double out_max_sc[avx512_idx::kNumGroups]) noexcept {
    EvalErrorSpec s;
    s.supported = true;
    s.fp16_q = std::isfinite(max_k_norm);
    s.max_k_norm = max_k_norm;
    return compute_block_max_group_scales(blk_rows, count, s, out_max_sc);
}

inline double compute_row_score_err_bound(const avx512_idx::PreparedQuery& pq_eval,
                                          const PreparedEvalMeta& meta,
                                          const EvalErrorSpec& spec,
                                          const double max_g_sc[avx512_idx::kNumGroups]) noexcept {
    constexpr double kInf = std::numeric_limits<double>::infinity();
    constexpr double kG128 = avx512_idx::kGamma128;
    double err = 0.0;
    for (int h = 0; h < avx512_idx::kNumHeads; ++h) {
        const double aw = std::fabs(static_cast<double>(pq_eval.w[h]));
        double s1 = 0.0;
        double q_unc_s1 = 0.0;
        for (int g = 0; g < avx512_idx::kNumGroups; ++g) {
            const double kmax = 7.5 * max_g_sc[g];
            s1 += kmax * meta.q_l1_group[h][g];
            q_unc_s1 += kmax * meta.q_uncert_l1_group[h][g];
        }
        const double q1 = meta.q_l1_total[h];
        const double qu1 = meta.q_uncert_l1_total[h];
        const double s1_gpu =
            (s1 + q_unc_s1) * (1.0 + spec.k_rel_err) + spec.k_abs_err * (q1 + qu1);
        if (!std::isfinite(s1_gpu) || s1_gpu > kMaxSafeF32Dot || aw * s1_gpu > kMaxSafeF32Dot) {
            return kInf; // fail-closed: caller invalidates seed heap for this query
        }
        // |fl_cpu_avx(dot(q_eval, k)) - fl_target(dot(q_gpu, k_gpu))|:
        //   CPU RTNE dot error:    kG128 * s1 + 128 * kMinNormalF32
        //   Target RTZ dot error:  kGamma128Rtz * s1_gpu + 128 * kMinNormalF32
        //   Key operand error:     k_rel_err * s1 + k_abs_err * q1
        //   Query rcp error:       q_unc_s1 * (1 + k_rel_err) + k_abs_err * qu1
        const double dot_err =
            kG128 * s1 +
            kGamma128Rtz * s1_gpu +
            spec.k_rel_err * s1 + spec.k_abs_err * q1 +
            q_unc_s1 * (1.0 + spec.k_rel_err) + spec.k_abs_err * qu1 +
            256.0 * kMinNormalF32;
        // Account for w_eval[h] * relu(dot_h) multiply and 4-head FMA vs AVX hsum difference.
        const double sum_err = 16.0 * avx512_idx::kUnitRoundoffF32 * (s1 + s1_gpu);
        err += aw * (dot_err + sum_err);
    }
    return err * (1.0 + 1e-12) + 16.0 * kMinNormalF32 + 1e-30;
}

// Generalized enclosing superblock builder matching avx512_idx::super_detail::build_superblock
// for any contiguous child block range [b0, b1) (e.g. 16 for 4096 rows, 32 for 8192 rows).
// Returns true iff the resulting slab summary is complete, finite, and safe for pruning/LB.
inline bool build_slab_summary(const avx512_idx::Avx512BlockSummary* block_sums,
                               int32_t b0,
                               int32_t b1,
                               int32_t num_block_summaries,
                               uint32_t expected_rows,
                               avx512_idx::Avx512BlockSummary& out) noexcept {
    std::memset(&out, 0, sizeof(avx512_idx::Avx512BlockSummary));
    out.pad[0] = avx512_idx::kSuperMagic;
    if (block_sums == nullptr || b0 < 0 || b1 <= b0 || b1 > num_block_summaries || expected_rows == 0u) {
        out.flags = avx512_idx::kFlagMutableTail;
        return false;
    }
    const uint32_t expected_children = expected_rows / static_cast<uint32_t>(avx512_idx::kBlockSize);
    if ((expected_rows % static_cast<uint32_t>(avx512_idx::kBlockSize)) != 0u ||
        static_cast<uint32_t>(b1 - b0) != expected_children) {
        out.flags = avx512_idx::kFlagMutableTail;
        return false;
    }

    double csum[avx512_idx::kHeadDim];
    for (int d = 0; d < avx512_idx::kHeadDim; ++d) csum[d] = 0.0;
    double e_max = 0.0;
    uint32_t flags = 0u;
    uint32_t vcnt = 0u;
    bool fail_closed = false;
    int32_t n = 0;

    for (int32_t b = b0; b < b1; ++b) {
        const avx512_idx::Avx512BlockSummary& c = block_sums[b];
        flags |= c.flags;
        vcnt += c.valid_count;
        if (!summary_fields_usable(c, static_cast<uint32_t>(avx512_idx::kBlockSize))) {
            fail_closed = true;
            continue;
        }
        for (int d = 0; d < avx512_idx::kHeadDim; ++d) {
            csum[d] += static_cast<double>(c.centroid[d]);
        }
        e_max = std::max(e_max, static_cast<double>(c.eps_i4_max));
        ++n;
    }

    if (fail_closed || vcnt != expected_rows || n != static_cast<int32_t>(expected_children)) {
        out.valid_count = vcnt;
        out.flags = flags | avx512_idx::kFlagMutableTail;
        return false;
    }

    const double inv = 1.0 / static_cast<double>(n);
    double cs_sq = 0.0;
    for (int d = 0; d < avx512_idx::kHeadDim; ++d) {
        out.centroid[d] = static_cast<float>(csum[d] * inv);
        if (!std::isfinite(out.centroid[d])) {
            out.valid_count = vcnt;
            out.flags = flags | avx512_idx::kFlagMutableTail;
            return false;
        }
        cs_sq += static_cast<double>(out.centroid[d]) * static_cast<double>(out.centroid[d]);
    }
    const double cs_norm = std::sqrt(cs_sq);
    double r_req = 0.0;
    double m_req = 0.0;
    for (int32_t b = b0; b < b1; ++b) {
        const avx512_idx::Avx512BlockSummary& c = block_sums[b];
        double d_sq = 0.0;
        double cb_sq = 0.0;
        for (int d = 0; d < avx512_idx::kHeadDim; ++d) {
            const double cv = static_cast<double>(c.centroid[d]);
            const double diff = cv - static_cast<double>(out.centroid[d]);
            d_sq += diff * diff;
            cb_sq += cv * cv;
        }
        const double db = std::sqrt(d_sq);
        const double cbn = std::sqrt(cb_sq);
        r_req = std::max(r_req, static_cast<double>(c.radius_l2) + db);
        m_req = std::max(m_req, std::max(static_cast<double>(c.max_norm_l2), cbn * (1.0 + 1e-6))
                                    + 0.14 * db + 1e-6 * cbn);
    }

    out.radius_l2   = avx512_idx::super_detail::ceil_f32_up(r_req * (1.0 + 1e-5) + 1e-5 * (cs_norm + 1.0));
    out.max_norm_l2 = avx512_idx::super_detail::ceil_f32_up(m_req * (1.0 + 1e-5) + 1e-5 * (cs_norm + 1.0));
    out.eps_i4_max  = avx512_idx::super_detail::ceil_f32_up(e_max);
    out.valid_count = vcnt;
    out.flags       = flags;
    return summary_fields_usable(out, expected_rows);
}

struct LbEntry {
    double   lb    = 0.0;
    uint32_t count = 0;
};

inline double static_tau_from_lbs(std::vector<LbEntry>& entries, int32_t top_k) noexcept {
    if (entries.empty() || top_k <= 0) return -std::numeric_limits<double>::infinity();
    auto desc = [](const LbEntry& a, const LbEntry& b) noexcept { return a.lb > b.lb; };
    std::sort(entries.begin(), entries.end(), desc);
    int64_t covered = 0;
    for (const LbEntry& e : entries) {
        covered += static_cast<int64_t>(e.count);
        if (covered >= top_k) return e.lb;
    }
    return -std::numeric_limits<double>::infinity();
}

struct SeedBlkCand {
    double  ub  = -std::numeric_limits<double>::infinity();
    double  lb  = -std::numeric_limits<double>::infinity();
    int32_t blk = -1;
};

struct UniqueSeedReq {
    int32_t blk    = -1;
    uint32_t votes = 0;
    double  max_ub = -std::numeric_limits<double>::infinity();
};

}  // namespace sid_prune_detail

class GskSidSlabPruner {
public:
    GskSidSlabPruner() = default;

    // Computes an exact 0-FN slab-level active mask for prefill queries q_batch[0..M-1]
    // covering historical + causal positions [0, past_len + M).
    //
    // `block_summaries` holds Avx512BlockSummary entries starting at token 0 (256 tok/blk);
    // `num_block_summaries` is the number of entries present/built in that array.
    // `idx_k_bytes` is optional [past_len + M, 72] DDR5 INT4 keys for exact seed-wave tau raising.
    // `prebuilt_slab_summaries` is optional (e.g. avx512_idx::superblock_view when slab_rows == 4096).
    GskSidPruneResult select_active_slabs_0fn(
        const float* q_batch,
        const float* iw_batch,
        int32_t M,
        int32_t past_len,
        int32_t top_k,
        const avx512_idx::Avx512BlockSummary* block_summaries,
        int32_t num_block_summaries,
        const uint8_t* idx_k_bytes = nullptr,
        const GskSidPruneConfig& cfg = GskSidPruneConfig{},
        const avx512_idx::Avx512BlockSummary* prebuilt_slab_summaries = nullptr,
        int32_t num_prebuilt_slabs = 0) {
        GskSidPruneResult res;
        if (M <= 0 || past_len < 0 || top_k <= 0) {
            return res;
        }
        const int64_t total_pos64 = static_cast<int64_t>(past_len) + static_cast<int64_t>(M);
        if (total_pos64 <= 0 || total_pos64 > static_cast<int64_t>(kMaxRows)) {
            return res;
        }
        const int32_t total_pos = static_cast<int32_t>(total_pos64);
        if (cfg.slab_rows == 0) {
            return res;
        }
        const uint32_t R = cfg.slab_rows;
        const uint32_t S_total = static_cast<uint32_t>((static_cast<uint64_t>(total_pos) + R - 1u) / R);
        const uint32_t bq = (cfg.subchunk_queries == 0u) ? static_cast<uint32_t>(M) : cfg.subchunk_queries;

        auto fill_all_active = [&](const char* reason) -> GskSidPruneResult {
            res.ok = true;
            res.fail_closed = true;
            res.fallback_reason = reason;
            res.slab_rows = R;
            res.slabs_total = S_total;
            res.slabs_active = S_total;
            res.slabs_skipped = 0;
            res.chunk_bytes_full = static_cast<uint64_t>(total_pos) * kIdxRowBytesI4;
            res.chunk_bytes_active = res.chunk_bytes_full;
            res.active_mask.assign(S_total, 1u);
            res.active_slab_ids.resize(S_total);
            for (uint32_t s = 0; s < S_total; ++s) res.active_slab_ids[s] = s;
            res.subchunks.clear();
            for (uint32_t q0 = 0; q0 < static_cast<uint32_t>(M); q0 += bq) {
                const uint32_t q1 = std::min<uint32_t>(static_cast<uint32_t>(M), q0 + bq);
                const uint32_t max_pos = static_cast<uint32_t>(past_len) + q1;
                const uint32_t sub_s = static_cast<uint32_t>((static_cast<uint64_t>(max_pos) + R - 1u) / R);
                GskSidSubchunkPlan sp;
                sp.q_begin = q0;
                sp.q_end = q1;
                sp.slab_rows = R;
                sp.slabs_total = sub_s;
                sp.slabs_active = sub_s;
                sp.slabs_skipped = 0;
                sp.bytes_full = static_cast<uint64_t>(max_pos) * kIdxRowBytesI4;
                sp.bytes_active = sp.bytes_full;
                sp.active_mask.assign(sub_s, 1u);
                sp.active_slab_ids.resize(sub_s);
                for (uint32_t s = 0; s < sub_s; ++s) sp.active_slab_ids[s] = s;
                sp.fail_closed = true;
                res.subchunk_bytes_full += sp.bytes_full;
                res.subchunk_bytes_active += sp.bytes_active;
                res.subchunks.push_back(std::move(sp));
            }
            return res;
        };

        if (q_batch == nullptr || iw_batch == nullptr || block_summaries == nullptr || num_block_summaries <= 0) {
            return fill_all_active("missing_summaries_or_queries");
        }
        constexpr uint32_t kBlkSz = static_cast<uint32_t>(avx512_idx::kBlockSize);
        if ((R % kBlkSz) != 0u) {
            return fill_all_active("slab_rows_not_block_aligned");
        }
        if (!std::isfinite(cfg.tau_rel_margin) || cfg.tau_rel_margin < 0.0 || cfg.tau_rel_margin >= 1.0) {
            return fill_all_active("invalid_tau_rel_margin");
        }
        const sid_prune_detail::EvalErrorSpec eval_spec = sid_prune_detail::make_eval_error_spec(cfg.eval_format);
        if (!eval_spec.supported) {
            return fill_all_active("unsupported_eval_format");
        }
        if (total_pos <= top_k) {
            return fill_all_active("dense_prefix_le_topk");
        }
        const int32_t blocks_per_slab = static_cast<int32_t>(R / kBlkSz);
        if (num_block_summaries < blocks_per_slab) {
            return fill_all_active("insufficient_built_blocks");
        }

        // ---- Step 1: Build or reuse slab-level Avx512BlockSummary array ----
        slab_sums_.resize(S_total);
        slab_ptrs_.resize(S_total);
        slab_usable_.assign(S_total, 0u);
        for (uint32_t s = 0; s < S_total; ++s) {
            const uint64_t r0 = static_cast<uint64_t>(s) * R;
            const uint64_t r1 = std::min<uint64_t>(r0 + R, static_cast<uint64_t>(total_pos));
            const uint32_t rows_s = static_cast<uint32_t>(r1 - r0);
            const int32_t b0 = static_cast<int32_t>(s) * blocks_per_slab;
            const int32_t b1 = static_cast<int32_t>((r1 + kBlkSz - 1u) / kBlkSz);
            const bool is_full = (rows_s == R) && (b1 <= num_block_summaries);
            if (!is_full) {
                slab_ptrs_[s] = &slab_sums_[s];
                slab_usable_[s] = 0u;
                continue;
            }
            bool reused = false;
            if (prebuilt_slab_summaries != nullptr &&
                static_cast<int32_t>(s) < num_prebuilt_slabs &&
                R == kSlabRowsSmall) {
                const avx512_idx::Avx512BlockSummary& ps = prebuilt_slab_summaries[s];
                if (ps.valid_count == R) {
                    slab_ptrs_[s] = &ps;
                    slab_usable_[s] = sid_prune_detail::summary_fields_usable(ps, R) ? 1u : 0u;
                    reused = true;
                }
            }
            if (!reused) {
                const bool ok = sid_prune_detail::build_slab_summary(
                    block_summaries, b0, b1, num_block_summaries, R, slab_sums_[s]);
                slab_ptrs_[s] = &slab_sums_[s];
                slab_usable_[s] = ok ? 1u : 0u;
            }
        }

        // Precompute usable flag per block once (avoids repeating centroid finite scans per query).
        const int32_t max_usable_blks = std::min<int32_t>(
            num_block_summaries, total_pos / static_cast<int32_t>(kBlkSz));
        blk_usable_.assign(static_cast<size_t>(std::max(0, num_block_summaries)), 0u);
        for (int32_t b = 0; b < max_usable_blks; ++b) {
            blk_usable_[static_cast<size_t>(b)] =
                sid_prune_detail::summary_fields_usable(block_summaries[b], kBlkSz) ? 1u : 0u;
        }

        // ---- Step 2: Per-subchunk exact 0-FN slab pruning ----
        constexpr double kInf = std::numeric_limits<double>::infinity();
        res.ok = true;
        res.fail_closed = false;
        res.fallback_reason = nullptr;
        res.slab_rows = R;
        res.slabs_total = S_total;
        res.chunk_bytes_full = static_cast<uint64_t>(total_pos) * kIdxRowBytesI4;
        res.active_mask.assign(S_total, 0u);
        res.subchunks.clear();
        res.subchunks.reserve((static_cast<size_t>(M) + bq - 1u) / bq);

        const size_t q_dim = static_cast<size_t>(avx512_idx::kNumHeads * avx512_idx::kHeadDim);
        const size_t w_dim = static_cast<size_t>(avx512_idx::kNumHeads);

        for (uint32_t q0 = 0; q0 < static_cast<uint32_t>(M); q0 += bq) {
            const uint32_t q1 = std::min<uint32_t>(static_cast<uint32_t>(M), q0 + bq);
            const int32_t mg = static_cast<int32_t>(q1 - q0);
            const uint32_t max_pos = static_cast<uint32_t>(past_len) + q1;
            const uint32_t sub_s = static_cast<uint32_t>((static_cast<uint64_t>(max_pos) + R - 1u) / R);

            GskSidSubchunkPlan sp;
            sp.q_begin = q0;
            sp.q_end = q1;
            sp.slab_rows = R;
            sp.slabs_total = sub_s;
            sp.active_mask.assign(sub_s, 0u);

            pqs_.resize(static_cast<size_t>(mg));
            pq_metas_.resize(static_cast<size_t>(mg));
            row_pos_.resize(static_cast<size_t>(mg));
            full_slabs_.resize(static_cast<size_t>(mg));
            full_blks_.resize(static_cast<size_t>(mg));
            q_eligible_.assign(static_cast<size_t>(mg), 0u);
            q_needs_seed_.assign(static_cast<size_t>(mg), 0u);
            tau_.assign(static_cast<size_t>(mg), -kInf);
            slab_ub_.assign(static_cast<size_t>(mg) * sub_s, kInf);
            slab_dead_.assign(static_cast<size_t>(mg) * sub_s, 0u);

            int32_t n_eligible = 0;
            for (int32_t qi = 0; qi < mg; ++qi) {
                const uint32_t m_abs = q0 + static_cast<uint32_t>(qi);
                sid_prune_detail::prepare_eval_query(
                    q_batch + static_cast<size_t>(m_abs) * q_dim,
                    iw_batch + static_cast<size_t>(m_abs) * w_dim,
                    eval_spec,
                    pqs_[static_cast<size_t>(qi)],
                    pq_metas_[static_cast<size_t>(qi)]);
                const int32_t rp = past_len + static_cast<int32_t>(m_abs) + 1;
                row_pos_[static_cast<size_t>(qi)] = rp;
                const uint32_t fs = static_cast<uint32_t>(rp) / R;
                full_slabs_[static_cast<size_t>(qi)] = fs;
                full_blks_[static_cast<size_t>(qi)] = std::min<int32_t>(
                    num_block_summaries, rp / static_cast<int32_t>(kBlkSz));

                if (!pqs_[static_cast<size_t>(qi)].all_finite || rp <= top_k) {
                    const uint32_t c_slabs = std::min<uint32_t>(
                        sub_s, static_cast<uint32_t>((static_cast<uint64_t>(rp) + R - 1u) / R));
                    for (uint32_t s = 0; s < c_slabs; ++s) sp.active_mask[s] = 1u;
                    q_eligible_[static_cast<size_t>(qi)] = 0u;
                    continue;
                }
                q_eligible_[static_cast<size_t>(qi)] = 1u;
                ++n_eligible;
                // Partial causal-tail slab for query qi MUST remain active.
                if (static_cast<uint64_t>(fs) * R < static_cast<uint64_t>(rp) && fs < sub_s) {
                    sp.active_mask[fs] = 1u;
                }
                // Any unusable full causal slab stays active unconditionally.
                for (uint32_t s = 0; s < fs; ++s) {
                    if (slab_usable_[s] == 0u) sp.active_mask[s] = 1u;
                }
            }

            if (n_eligible > 0) {
                // Stage-0: Slab-level certified 0-FN bounds + static tau_slab[qi].
                for (int32_t qi = 0; qi < mg; ++qi) {
                    if (q_eligible_[static_cast<size_t>(qi)] == 0u) continue;
                    const uint32_t fs = full_slabs_[static_cast<size_t>(qi)];
                    const auto& pq = pqs_[static_cast<size_t>(qi)];
                    lb_entries_.clear();
                    lb_entries_.reserve(fs);
                    double* ub_row = slab_ub_.data() + static_cast<size_t>(qi) * sub_s;
                    uint8_t* dead_row = slab_dead_.data() + static_cast<size_t>(qi) * sub_s;
                    for (uint32_t s = 0; s < fs; ++s) {
                        if (slab_usable_[s] == 0u) {
                            ub_row[s] = kInf;
                            continue;
                        }
                        double lb_s = -kInf;
                        double ub_s = kInf;
                        sid_prune_detail::compute_eval_bounds_0fn(
                            pq, pq_metas_[static_cast<size_t>(qi)], eval_spec,
                            *slab_ptrs_[s], cfg.include_eps_i4, cfg.bound_mode, lb_s, ub_s);
                        ub_row[s] = ub_s;
                        if (std::isfinite(lb_s)) {
                            lb_entries_.push_back(sid_prune_detail::LbEntry{lb_s, R});
                        }
                    }
                    const double tau_s = sid_prune_detail::static_tau_from_lbs(lb_entries_, top_k);
                    tau_[static_cast<size_t>(qi)] = tau_s;
                    const double t_adj = sid_prune_detail::apply_tau_down_margin(tau_s, cfg.tau_rel_margin);
                    if (std::isfinite(t_adj)) {
                        for (uint32_t s = 0; s < fs; ++s) {
                            if (slab_usable_[s] != 0u && std::isfinite(ub_row[s]) && ub_row[s] < t_adj) {
                                dead_row[s] = 1u;
                            }
                        }
                    }
                }

                // Stage-1: Child-block bound refinement + tighter static tau_blk + seed candidates.
                const bool want_seed = (idx_k_bytes != nullptr) && (cfg.seed_blocks_per_query > 0u);
                seed_cands_per_q_.resize(static_cast<size_t>(mg));
                for (int32_t qi = 0; qi < mg; ++qi) seed_cands_per_q_[static_cast<size_t>(qi)].clear();

                if (cfg.refine_child_blocks) {
                    for (int32_t qi = 0; qi < mg; ++qi) {
                        if (q_eligible_[static_cast<size_t>(qi)] == 0u) continue;
                        const uint32_t fs = full_slabs_[static_cast<size_t>(qi)];
                        const auto& pq = pqs_[static_cast<size_t>(qi)];
                        double* ub_row = slab_ub_.data() + static_cast<size_t>(qi) * sub_s;
                        const uint8_t* dead_row = slab_dead_.data() + static_cast<size_t>(qi) * sub_s;
                        lb_entries_.clear();
                        lb_entries_.reserve(static_cast<size_t>(fs) * static_cast<size_t>(blocks_per_slab));
                        auto& cands = seed_cands_per_q_[static_cast<size_t>(qi)];
                        if (want_seed) {
                            cands.reserve(static_cast<size_t>(fs) * static_cast<size_t>(blocks_per_slab));
                        }
                        for (uint32_t s = 0; s < fs; ++s) {
                            if (dead_row[s] != 0u) continue; // Stage-0 already certified UB_slab < tau_slab
                            if (slab_usable_[s] == 0u) {
                                ub_row[s] = kInf;
                                continue;
                            }
                            const int32_t b0 = static_cast<int32_t>(s) * blocks_per_slab;
                            const int32_t b1 = b0 + blocks_per_slab;
                            double max_ub_blk = -kInf;
                            bool any_nonfinite_child = false;
                            for (int32_t b = b0; b < b1; ++b) {
                                if (blk_usable_[static_cast<size_t>(b)] == 0u) {
                                    any_nonfinite_child = true;
                                    break;
                                }
                                double lb_b = -kInf;
                                double ub_b = kInf;
                                sid_prune_detail::compute_eval_bounds_0fn(
                                    pq, pq_metas_[static_cast<size_t>(qi)], eval_spec,
                                    block_summaries[b], cfg.include_eps_i4, cfg.bound_mode, lb_b, ub_b);
                                if (!std::isfinite(ub_b)) {
                                    any_nonfinite_child = true;
                                    break;
                                }
                                if (ub_b > max_ub_blk) max_ub_blk = ub_b;
                                if (std::isfinite(lb_b)) {
                                    lb_entries_.push_back(sid_prune_detail::LbEntry{lb_b, kBlkSz});
                                }
                                if (want_seed) {
                                    cands.push_back(sid_prune_detail::SeedBlkCand{ub_b, lb_b, b});
                                }
                            }
                            if (any_nonfinite_child || !std::isfinite(max_ub_blk)) {
                                ub_row[s] = kInf;
                            } else {
                                ub_row[s] = std::min(ub_row[s], max_ub_blk);
                            }
                        }
                        const double tau_b = sid_prune_detail::static_tau_from_lbs(lb_entries_, top_k);
                        if (std::isfinite(tau_b) && tau_b > tau_[static_cast<size_t>(qi)]) {
                            tau_[static_cast<size_t>(qi)] = tau_b;
                        }
                    }
                } else if (want_seed) {
                    // Summary-only Stage-1: seed from blocks inside the highest-UB alive slabs.
                    for (int32_t qi = 0; qi < mg; ++qi) {
                        if (q_eligible_[static_cast<size_t>(qi)] == 0u) continue;
                        const uint32_t fs = full_slabs_[static_cast<size_t>(qi)];
                        const double* ub_row = slab_ub_.data() + static_cast<size_t>(qi) * sub_s;
                        const uint8_t* dead_row = slab_dead_.data() + static_cast<size_t>(qi) * sub_s;
                        auto& cands = seed_cands_per_q_[static_cast<size_t>(qi)];
                        for (uint32_t s = 0; s < fs; ++s) {
                            if (dead_row[s] != 0u || slab_usable_[s] == 0u || !std::isfinite(ub_row[s])) continue;
                            const int32_t b0 = static_cast<int32_t>(s) * blocks_per_slab;
                            for (int32_t b = b0; b < b0 + blocks_per_slab; ++b) {
                                if (blk_usable_[static_cast<size_t>(b)] != 0u) {
                                    cands.push_back(sid_prune_detail::SeedBlkCand{ub_row[s], -kInf, b});
                                }
                            }
                        }
                    }
                }

                // Update dead flags with the tightened static tau before picking seed blocks.
                for (int32_t qi = 0; qi < mg; ++qi) {
                    if (q_eligible_[static_cast<size_t>(qi)] == 0u) continue;
                    const uint32_t fs = full_slabs_[static_cast<size_t>(qi)];
                    const double* ub_row = slab_ub_.data() + static_cast<size_t>(qi) * sub_s;
                    uint8_t* dead_row = slab_dead_.data() + static_cast<size_t>(qi) * sub_s;
                    const double t_adj = sid_prune_detail::apply_tau_down_margin(
                        tau_[static_cast<size_t>(qi)], cfg.tau_rel_margin);
                    uint64_t alive_tokens = 0;
                    for (uint32_t s = 0; s < fs; ++s) {
                        if (dead_row[s] == 0u && slab_usable_[s] != 0u &&
                            std::isfinite(t_adj) && std::isfinite(ub_row[s]) && ub_row[s] < t_adj) {
                            dead_row[s] = 1u;
                        }
                        if (dead_row[s] == 0u) alive_tokens += R;
                    }
                    if (want_seed && alive_tokens > static_cast<uint64_t>(top_k)) {
                        q_needs_seed_[static_cast<size_t>(qi)] = 1u;
                    }
                }

                // Stage-1b: Exact DDR5 INT4 seed wave (deduplicated blocks scored via multi_exact<4>).
                if (want_seed) {
                    seed_votes_.assign(static_cast<size_t>(num_block_summaries), 0u);
                    seed_max_ub_.assign(static_cast<size_t>(num_block_summaries), -kInf);
                    unique_seeds_.clear();
                    for (int32_t qi = 0; qi < mg; ++qi) {
                        if (q_needs_seed_[static_cast<size_t>(qi)] == 0u) continue;
                        auto& cands = seed_cands_per_q_[static_cast<size_t>(qi)];
                        const uint32_t fs = full_slabs_[static_cast<size_t>(qi)];
                        const uint8_t* dead_row = slab_dead_.data() + static_cast<size_t>(qi) * sub_s;
                        const double t_adj = sid_prune_detail::apply_tau_down_margin(
                            tau_[static_cast<size_t>(qi)], cfg.tau_rel_margin);
                        // Filter to alive, usable blocks whose parent slab isn't dead.
                        size_t w = 0;
                        for (size_t i = 0; i < cands.size(); ++i) {
                            const int32_t b = cands[i].blk;
                            const uint32_t s = static_cast<uint32_t>(b / blocks_per_slab);
                            if (s >= fs || dead_row[s] != 0u) continue;
                            if (std::isfinite(t_adj) && cands[i].ub < t_adj) continue;
                            cands[w++] = cands[i];
                        }
                        cands.resize(w);
                        const size_t k_pick = std::min<size_t>(cands.size(), cfg.seed_blocks_per_query);
                        if (k_pick < cands.size()) {
                            std::partial_sort(
                                cands.begin(), cands.begin() + static_cast<ptrdiff_t>(k_pick), cands.end(),
                                [](const sid_prune_detail::SeedBlkCand& a,
                                   const sid_prune_detail::SeedBlkCand& b) noexcept {
                                    if (a.ub != b.ub) return a.ub > b.ub;
                                    if (a.lb != b.lb) return a.lb > b.lb;
                                    return a.blk > b.blk;
                                });
                            cands.resize(k_pick);
                        }
                        auto add_vote = [&](int32_t b, double ub) {
                            if (b < 0 || b >= full_blks_[static_cast<size_t>(qi)]) return;
                            if (blk_usable_[static_cast<size_t>(b)] == 0u) return;
                            if (seed_votes_[static_cast<size_t>(b)] == 0u) {
                                unique_seeds_.push_back(sid_prune_detail::UniqueSeedReq{b, 1u, ub});
                            }
                            ++seed_votes_[static_cast<size_t>(b)];
                            if (ub > seed_max_ub_[static_cast<size_t>(b)]) {
                                seed_max_ub_[static_cast<size_t>(b)] = ub;
                            }
                        };
                        for (const auto& c : cands) add_vote(c.blk, c.ub);
                        if (cfg.pin_newest_causal && full_blks_[static_cast<size_t>(qi)] > 0) {
                            const int32_t nb = full_blks_[static_cast<size_t>(qi)] - 1;
                            const uint32_t ns = static_cast<uint32_t>(nb / blocks_per_slab);
                            if (ns < fs && dead_row[ns] == 0u && blk_usable_[static_cast<size_t>(nb)] != 0u) {
                                add_vote(nb, 0.0);
                            }
                        }
                    }

                    if (!unique_seeds_.empty()) {
                        for (auto& u : unique_seeds_) {
                            u.votes = seed_votes_[static_cast<size_t>(u.blk)];
                            u.max_ub = seed_max_ub_[static_cast<size_t>(u.blk)];
                        }
                        if (cfg.max_seed_blocks_total > 0u &&
                            unique_seeds_.size() > static_cast<size_t>(cfg.max_seed_blocks_total)) {
                            const size_t cap = static_cast<size_t>(cfg.max_seed_blocks_total);
                            std::partial_sort(
                                unique_seeds_.begin(), unique_seeds_.begin() + static_cast<ptrdiff_t>(cap),
                                unique_seeds_.end(),
                                [](const sid_prune_detail::UniqueSeedReq& a,
                                   const sid_prune_detail::UniqueSeedReq& b) noexcept {
                                    if (a.votes != b.votes) return a.votes > b.votes;
                                    if (a.max_ub != b.max_ub) return a.max_ub > b.max_ub;
                                    return a.blk < b.blk;
                                });
                            unique_seeds_.resize(cap);
                        }
                        std::sort(unique_seeds_.begin(), unique_seeds_.end(),
                                  [](const sid_prune_detail::UniqueSeedReq& a,
                                     const sid_prune_detail::UniqueSeedReq& b) noexcept {
                                      return a.blk < b.blk;
                                  });
                        sp.seed_blocks_read = static_cast<uint32_t>(unique_seeds_.size());

                        // Per-query min-heaps holding the current top_k highest CERTIFIED LOWER BOUNDS
                        // (double precision, accounting for FP32 gamma_128 + k_h16 + BF16 output rounding!)
                        // over distinct causal seed blocks (guaranteed <= true target K-th score!).
                        seed_heaps_.resize(static_cast<size_t>(mg));
                        seed_nonfinite_.assign(static_cast<size_t>(mg), 0u);
                        for (int32_t qi = 0; qi < mg; ++qi) {
                            seed_heaps_[static_cast<size_t>(qi)].clear();
                            if (q_needs_seed_[static_cast<size_t>(qi)] != 0u &&
                                seed_heaps_[static_cast<size_t>(qi)].capacity() < static_cast<size_t>(top_k)) {
                                seed_heaps_[static_cast<size_t>(qi)].reserve(static_cast<size_t>(top_k));
                            }
                        }

                        alignas(64) float multi_scores[4 * avx512_idx::kBlockSize];
                        std::vector<int32_t> qlist;
                        qlist.reserve(static_cast<size_t>(mg));
                        for (const auto& u : unique_seeds_) {
                            const int32_t b = u.blk;
                            const uint32_t s = static_cast<uint32_t>(b / blocks_per_slab);
                            const uint8_t* blk_rows =
                                idx_k_bytes + static_cast<size_t>(b) * kBlkSz * kIdxRowBytesI4;
                            double max_g_sc[avx512_idx::kNumGroups]{};
                            if (!sid_prune_detail::compute_block_max_group_scales(
                                    blk_rows, avx512_idx::kBlockSize, eval_spec, max_g_sc)) {
                                continue; // fail-closed: skip non-finite / FP16-overflowing seed block
                            }
                            qlist.clear();
                            for (int32_t qi = 0; qi < mg; ++qi) {
                                if (q_needs_seed_[static_cast<size_t>(qi)] == 0u ||
                                    seed_nonfinite_[static_cast<size_t>(qi)] != 0u) {
                                    continue;
                                }
                                if (b >= full_blks_[static_cast<size_t>(qi)]) continue;
                                // Only score queries for whom this slab is not already certified dead.
                                if (s < full_slabs_[static_cast<size_t>(qi)] &&
                                    slab_dead_[static_cast<size_t>(qi) * sub_s + s] != 0u) {
                                    continue;
                                }
                                qlist.push_back(qi);
                            }
                            size_t qi_off = 0;
                            while (qi_off < qlist.size()) {
                                const size_t rem = qlist.size() - qi_off;
                                const int nq = static_cast<int>(std::min<size_t>(4u, rem));
                                const avx512_idx::PreparedQuery* pq_ptrs[4]{};
                                for (int i = 0; i < nq; ++i) {
                                    pq_ptrs[i] = &pqs_[static_cast<size_t>(qlist[qi_off + static_cast<size_t>(i)])];
                                }
                                if (nq == 4) {
                                    avx512_idx::score_block_multi_exact_avx512<4>(
                                        pq_ptrs, blk_rows, avx512_idx::kBlockSize, multi_scores);
                                } else if (nq == 3) {
                                    avx512_idx::score_block_multi_exact_avx512<3>(
                                        pq_ptrs, blk_rows, avx512_idx::kBlockSize, multi_scores);
                                } else if (nq == 2) {
                                    avx512_idx::score_block_multi_exact_avx512<2>(
                                        pq_ptrs, blk_rows, avx512_idx::kBlockSize, multi_scores);
                                } else {
                                    avx512_idx::score_block_multi_exact_avx512<1>(
                                        pq_ptrs, blk_rows, avx512_idx::kBlockSize, multi_scores);
                                }
                                for (int i = 0; i < nq; ++i) {
                                    const int32_t qi = qlist[qi_off + static_cast<size_t>(i)];
                                    const auto& pq_q = pqs_[static_cast<size_t>(qi)];
                                    const double row_err = sid_prune_detail::compute_row_score_err_bound(
                                        pq_q, pq_metas_[static_cast<size_t>(qi)], eval_spec, max_g_sc);
                                    auto& heap = seed_heaps_[static_cast<size_t>(qi)];
                                    const float* sc_ptr = multi_scores + static_cast<size_t>(i) * avx512_idx::kBlockSize;
                                    bool bad = !std::isfinite(row_err);
                                    for (int32_t t = 0; t < avx512_idx::kBlockSize && !bad; ++t) {
                                        const float sc = sc_ptr[t];
                                        if (!std::isfinite(sc) ||
                                            std::fabs(static_cast<double>(sc)) > sid_prune_detail::kMaxSafeF32Score) {
                                            bad = true;
                                            break;
                                        }
                                        // Certified lower endpoint guaranteed <= target GPU/scalar score!
                                        double sc_lb = static_cast<double>(sc) - row_err;
                                        if (!pq_q.has_neg_weight && sc_lb < 0.0) sc_lb = 0.0;
                                        if (eval_spec.out_rel_err > 0.0 || eval_spec.out_abs_err > 0.0) {
                                            sc_lb -= std::fabs(sc_lb) * eval_spec.out_rel_err + eval_spec.out_abs_err;
                                            if (!pq_q.has_neg_weight && sc_lb < 0.0) sc_lb = 0.0;
                                        }
                                        sc_lb = std::nextafter(sc_lb, -kInf);
                                        if (!std::isfinite(sc_lb)) {
                                            bad = true;
                                            break;
                                        }
                                        if (static_cast<int32_t>(heap.size()) < top_k) {
                                            heap.push_back(sc_lb);
                                            std::push_heap(heap.begin(), heap.end(), std::greater<double>());
                                        } else if (sc_lb > heap.front()) {
                                            std::pop_heap(heap.begin(), heap.end(), std::greater<double>());
                                            heap.back() = sc_lb;
                                            std::push_heap(heap.begin(), heap.end(), std::greater<double>());
                                        }
                                    }
                                    if (bad) {
                                        seed_nonfinite_[static_cast<size_t>(qi)] = 1u;
                                        heap.clear();
                                    }
                                }
                                qi_off += static_cast<size_t>(nq);
                            }
                        }

                        for (int32_t qi = 0; qi < mg; ++qi) {
                            if (seed_nonfinite_[static_cast<size_t>(qi)] != 0u) continue;
                            const auto& heap = seed_heaps_[static_cast<size_t>(qi)];
                            if (static_cast<int32_t>(heap.size()) == top_k) {
                                const double seed_tau = heap.front();
                                if (std::isfinite(seed_tau) && seed_tau > tau_[static_cast<size_t>(qi)]) {
                                    tau_[static_cast<size_t>(qi)] = seed_tau;
                                }
                            }
                        }
                    }
                }

                // Stage-2: Mark slab s active iff ANY eligible query qi cannot strictly prune it.
                for (uint32_t s = 0; s < sub_s; ++s) {
                    if (sp.active_mask[s] != 0u) continue;
                    for (int32_t qi = 0; qi < mg; ++qi) {
                        if (q_eligible_[static_cast<size_t>(qi)] == 0u) continue;
                        if (s >= full_slabs_[static_cast<size_t>(qi)]) continue; // strictly future for qi
                        const double t_adj = sid_prune_detail::apply_tau_down_margin(
                            tau_[static_cast<size_t>(qi)], cfg.tau_rel_margin);
                        const double ub = slab_ub_[static_cast<size_t>(qi) * sub_s + s];
                        if (!(std::isfinite(t_adj) && std::isfinite(ub) && ub < t_adj)) {
                            sp.active_mask[s] = 1u;
                            break;
                        }
                    }
                }
            }

            for (uint32_t s = 0; s < sub_s; ++s) {
                const uint64_t r0 = static_cast<uint64_t>(s) * R;
                const uint64_t r1 = std::min<uint64_t>(r0 + R, static_cast<uint64_t>(max_pos));
                const uint64_t bytes_s = (r1 - r0) * kIdxRowBytesI4;
                sp.bytes_full += bytes_s;
                if (sp.active_mask[s] != 0u) {
                    sp.active_slab_ids.push_back(s);
                    sp.bytes_active += bytes_s;
                    res.active_mask[s] = 1u;
                }
            }
            sp.slabs_active = static_cast<uint32_t>(sp.active_slab_ids.size());
            sp.slabs_skipped = sp.slabs_total - sp.slabs_active;
            res.seed_blocks_read_total += sp.seed_blocks_read;
            res.subchunk_bytes_full += sp.bytes_full;
            res.subchunk_bytes_active += sp.bytes_active;
            res.subchunks.push_back(std::move(sp));
        }

        for (uint32_t s = 0; s < S_total; ++s) {
            const uint64_t r0 = static_cast<uint64_t>(s) * R;
            const uint64_t r1 = std::min<uint64_t>(r0 + R, static_cast<uint64_t>(total_pos));
            const uint64_t bytes_s = (r1 - r0) * kIdxRowBytesI4;
            if (res.active_mask[s] != 0u) {
                res.active_slab_ids.push_back(s);
                res.chunk_bytes_active += bytes_s;
            }
        }
        res.slabs_active = static_cast<uint32_t>(res.active_slab_ids.size());
        res.slabs_skipped = res.slabs_total - res.slabs_active;
        return res;
    }

private:
    std::vector<avx512_idx::Avx512BlockSummary>        slab_sums_;
    std::vector<const avx512_idx::Avx512BlockSummary*> slab_ptrs_;
    std::vector<uint8_t>                               slab_usable_;
    std::vector<uint8_t>                               blk_usable_;
    std::vector<avx512_idx::PreparedQuery>             pqs_;
    std::vector<sid_prune_detail::PreparedEvalMeta>    pq_metas_;
    std::vector<int32_t>                               row_pos_;
    std::vector<uint32_t>                              full_slabs_;
    std::vector<int32_t>                               full_blks_;
    std::vector<uint8_t>                               q_eligible_;
    std::vector<uint8_t>                               q_needs_seed_;
    std::vector<double>                                tau_;
    std::vector<double>                                slab_ub_;
    std::vector<uint8_t>                               slab_dead_;
    std::vector<sid_prune_detail::LbEntry>             lb_entries_;
    std::vector<std::vector<sid_prune_detail::SeedBlkCand>> seed_cands_per_q_;
    std::vector<uint32_t>                              seed_votes_;
    std::vector<double>                                seed_max_ub_;
    std::vector<sid_prune_detail::UniqueSeedReq>       unique_seeds_;
    std::vector<std::vector<double>>                   seed_heaps_;
    std::vector<uint8_t>                               seed_nonfinite_;
};

// Inline definition of typed GskSlabPlanner::plan_chunk_filtered(req, GskSidPruneResult, ops).
inline ChunkResult GskSlabPlanner::plan_chunk_filtered(const ChunkRequest& req,
                                                       const GskSidPruneResult& prune_res,
                                                       std::vector<GskOp>& ops) {
    if (!layout_.ok() || req.layer >= layout_.num_layers || req.end < req.start || req.end > kMaxRows) {
        ops.clear();
        return ChunkResult{};
    }
    const uint32_t S = layout_.slab_count(req.end);
    if (!prune_res.ok || prune_res.fail_closed ||
        prune_res.slab_rows != layout_.slab_rows ||
        prune_res.active_mask.size() != S) {
        return plan_chunk(req, ops);
    }
    return plan_chunk_filtered(req, prune_res.active_mask, ops);
}

// Stateless convenience wrapper around GskSidSlabPruner.
inline GskSidPruneResult select_active_slabs_0fn(
    const float* q_batch,
    const float* iw_batch,
    int32_t M,
    int32_t past_len,
    int32_t top_k,
    const avx512_idx::Avx512BlockSummary* block_summaries,
    int32_t num_block_summaries,
    const uint8_t* idx_k_bytes = nullptr,
    const GskSidPruneConfig& cfg = GskSidPruneConfig{},
    const avx512_idx::Avx512BlockSummary* prebuilt_slab_summaries = nullptr,
    int32_t num_prebuilt_slabs = 0) {
    GskSidSlabPruner pruner;
    return pruner.select_active_slabs_0fn(
        q_batch, iw_batch, M, past_len, top_k,
        block_summaries, num_block_summaries, idx_k_bytes,
        cfg, prebuilt_slab_summaries, num_prebuilt_slabs);
}

}  // namespace gsk
}  // namespace nemochonk
}  // namespace hf
