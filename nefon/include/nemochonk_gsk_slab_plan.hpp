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
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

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

}  // namespace gsk
}  // namespace nemochonk
}  // namespace hf
