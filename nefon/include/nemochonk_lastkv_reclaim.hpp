#pragma once
// ============================================================================
// Wave-123 Track A: LastKV v2.1 Phase 2, compact per-layer hot tier (NEFON_LASTKV_RECLAIM=1).
//
// Donor layers keep linear rows for the whole slot. Consumer layers keep only the local window as a
// ring of kRingRows rows per slot: logical row t lives at ring row t % kRingRows.
//
// A ring alone cannot undo a write: a rejected speculative row t has already replaced row
// t - kRingRows, and the V4 read-only passes re-read a chunk after all of it was stored. Each consumer
// slot therefore also has an undo ring of `undo_rows` rows (outside the hot budget, pinned host) that
// receives every row the ring drops. Ring and undo ring together hold the contiguous logical rows
// [lo, end) tracked by LayerLedger; anything outside that range is refused, never read.
//
// Pure C++ (no HIP). The kernels in nemochonk_lastkv_device.cu and the CPU test share the index functions.
// ============================================================================
#include "nemochonk_lastkv_device.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

namespace hf::nemochonk::lastkv {

inline constexpr uint32_t kRingRows = v2c::kSRecent;  // 5,120
inline constexpr uint64_t kKvRowBytes = 256;
inline constexpr uint64_t kIdxRowBytes = 72;
inline constexpr uint32_t kHotBudgetTokens = 131072;  // uniform tier the certified caps are derived from
static_assert(kKvRowBytes + kIdxRowBytes == kHotRowBytes);
static_assert(uint64_t(kHotBudgetTokens) * 8 * kHotRowBytes == kHotBudgetBytes);

// ---------------------------------------------------------------------------
// 1. Per-layer tables. Inactive = uniform stride, byte-identical to the pre-reclaim addressing.
// ---------------------------------------------------------------------------
struct HotLayout {
    bool active = false;
    Mode mode = Mode::full_8l;
    uint32_t slots = 1;
    uint32_t slot_hot_cap = 0;    // logical rows one slot may hold (donor rows per slot)
    uint32_t hot_tokens_cap = 0;  // slots * slot_hot_cap
    std::array<uint64_t, 8> hot_kv_layer_off{};
    std::array<uint64_t, 8> hot_idx_layer_off{};
    std::array<uint32_t, 8> hot_kv_layer_cap{};  // physical rows of the layer
    std::array<uint32_t, 8> hot_idx_layer_cap{};
    std::array<uint32_t, 8> hot_kv_slot_cap{};   // physical rows per slot
    std::array<bool, 8> hot_kv_is_ring{};
    uint64_t kv_bytes = 0;      // end of the last KV layer inside its allocation
    uint64_t idx_bytes = 0;
    uint64_t budget_bytes = 0;  // contract accounting: matrices + KV rows + idx rows

    constexpr uint64_t kv_off(int qo, uint64_t uniform_stride) const noexcept {
        return active ? hot_kv_layer_off[size_t(qo)] : uint64_t(qo) * uniform_stride;
    }
    constexpr uint64_t idx_off(int qo, uint64_t uniform_stride) const noexcept {
        return active ? hot_idx_layer_off[size_t(qo)] : uint64_t(qo) * uniform_stride;
    }
    // Physical row of logical row t of `slot` inside layer qo.
    constexpr uint64_t phys_row(int qo, uint32_t slot, uint32_t t) const noexcept {
        const uint64_t base = uint64_t(slot) * hot_kv_slot_cap[size_t(qo)];
        return base + (hot_kv_is_ring[size_t(qo)] ? t % kRingRows : t);
    }
};

struct ReclaimFacts {
    bool requested = false;        // NEFON_LASTKV_RECLAIM=1
    bool routing_active = false;
    Mode mode = Mode::full_8l;
    int batch_slots = 1;
    bool disjoint_batch = false;   // W49A hot batch decode; required for batch_slots > 1
    int hot_tokens = 0;            // live uniform tier
    bool hot_tier_active = false;
    uint64_t kv_row_bytes = 0, idx_row_bytes = 0;
    uint64_t kv_alloc_bytes = 0;   // whole hot KV allocation
    uint64_t idx_alloc_bytes = 0;  // whole hot idx allocation (arena)
    uint64_t kv_alias_stride = 0;  // > 0: hot KV aliases the pageable pool and keeps its layer stride
    int max_block = 0;             // widest run of rows stored before the first of them is re-read
    bool stream_index = false;
    const char* conflict = nullptr;  // engine feature that reads hot rows with a uniform stride
};

struct ReclaimPlan {
    bool ok = false;
    const char* reason = "NEFON_LASTKV_RECLAIM=0";
    HotLayout layout{};
};

// Offsets and caps for an explicit donor cap. kv_alias_stride > 0 keeps the pageable KV stride.
constexpr HotLayout build_hot_layout(Mode mode, uint32_t slots, uint32_t slot_hot_cap,
                                     uint64_t kv_alias_stride = 0) noexcept {
    HotLayout l;
    l.active = true;
    l.mode = mode;
    l.slots = slots;
    l.slot_hot_cap = slot_hot_cap;
    l.hot_tokens_cap = slots * slot_hot_cap;
    uint64_t rows = 0;
    for (int q = 0; q < 8; ++q) {
        const size_t i = size_t(q);
        const bool ring = donor(mode, q) != q;
        l.hot_kv_is_ring[i] = ring;
        l.hot_kv_slot_cap[i] = ring ? kRingRows : slot_hot_cap;
        l.hot_kv_layer_cap[i] = l.hot_idx_layer_cap[i] = slots * l.hot_kv_slot_cap[i];
        l.hot_kv_layer_off[i] = kv_alias_stride ? uint64_t(q) * kv_alias_stride : rows * kKvRowBytes;
        l.hot_idx_layer_off[i] = rows * kIdxRowBytes;
        l.kv_bytes = l.hot_kv_layer_off[i] + uint64_t(l.hot_kv_layer_cap[i]) * kKvRowBytes;
        rows += l.hot_kv_layer_cap[i];
    }
    l.idx_bytes = rows * kIdxRowBytes;
    l.budget_bytes = matrix_buffer(mode).matrix_bytes + rows * kHotRowBytes;
    return l;
}

// Per-slot donor cap of the certified contract; 0 = no certified cap for this batch width.
constexpr uint32_t certified_slot_cap(Mode mode, int batch_slots) noexcept {
    if (mode == Mode::two) return batch_slots == 1 ? 506530u : batch_slots == 4 ? 115112u : 0u;
    if (mode == Mode::one) return batch_slots == 1 ? 1007141u : batch_slots == 4 ? 224905u : 0u;
    return 0u;
}

constexpr ReclaimPlan plan_reclaim(const ReclaimFacts& f) noexcept {
    ReclaimPlan p;
    auto refuse = [&p](const char* why) { p.reason = why; return p; };
    if (!f.requested) return p;
    if (!f.routing_active) return refuse("routing is not active (NEFON_LASTKV_ROUTING_ENABLE=1 and all probes required)");
    if (!f.hot_tier_active || f.hot_tokens != int(kHotBudgetTokens))
        return refuse("needs an active 131,072-token hot tier (certified budget)");
    if (f.kv_row_bytes != kKvRowBytes || f.idx_row_bytes != kIdxRowBytes)
        return refuse("needs K4V2 256 B KV rows and INT4 72 B idx rows");
    if (f.batch_slots != 1 && !f.disjoint_batch) return refuse("batching without disjoint hot slots");
    const uint32_t cap = certified_slot_cap(f.mode, f.batch_slots);
    if (cap == 0) return refuse("no certified compact layout for this mode and batch width (B=1 or B=4)");
    if (!f.stream_index) return refuse("needs NEFON_DSA_STREAM_INDEX=1 (bounded donor score buffer)");
    if (f.max_block <= 0 || f.max_block > int(kRingRows)) return refuse("super-batch wider than the 5,120-row local window");
    if (f.conflict) return refuse(f.conflict);
    const auto certified = v2c::compact_layout(contract_mode(f.mode), cap, uint32_t(f.batch_slots));
    HotLayout l = build_hot_layout(f.mode, uint32_t(f.batch_slots), cap, f.kv_alias_stride);
    if (!certified.within_budget || certified.total_bytes != l.budget_bytes)
        return refuse("layout differs from the certified contract");
    if (l.idx_bytes > f.idx_alloc_bytes) return refuse("compact idx rows exceed the hot idx allocation");
    if (f.kv_alias_stride && uint64_t(l.hot_tokens_cap) * kKvRowBytes > f.kv_alias_stride)
        return refuse("aliased pageable KV layers are shorter than the donor cap");
    if (l.kv_bytes > f.kv_alloc_bytes) return refuse("compact KV rows exceed the hot KV allocation");
    p.ok = true;
    p.reason = "compact";
    p.layout = l;
    return p;
}

// ---------------------------------------------------------------------------
// 2. Ring + undo ring addressing, shared with the kernels (plain arithmetic, usable on the device
//    because constexpr functions are implicitly host/device in the HIP build).
// ---------------------------------------------------------------------------
constexpr uint32_t window_lo(uint32_t t_end) noexcept { return t_end > kRingRows ? t_end - kRingRows : 0u; }

struct RowHome {
    bool in_undo = false;
    uint32_t row = 0;
};
// Where logical row r lives when the ring holds rows [window_lo(end), end).
constexpr RowHome row_home(uint32_t r, uint32_t end, uint32_t undo_rows) noexcept {
    return r >= window_lo(end) ? RowHome{false, r % kRingRows} : RowHome{true, r % undo_rows};
}

// ---------------------------------------------------------------------------
// 3. Ledger: which logical rows of one (slot, consumer layer) still exist.
// ---------------------------------------------------------------------------
struct LayerLedger {
    uint32_t lo = 0;   // first row still stored in ring or undo ring
    uint32_t end = 0;  // one past the last stored row
};

enum class LedgerError : uint8_t { none, block_too_wide, over_cap, gap, rewind_lost, not_stored };

constexpr const char* ledger_error_name(LedgerError e) noexcept {
    switch (e) {
        case LedgerError::none: return "none";
        case LedgerError::block_too_wide: return "block wider than the undo ring";
        case LedgerError::over_cap: return "row beyond slot_hot_cap";
        case LedgerError::gap: return "write starts past the last stored row";
        case LedgerError::rewind_lost: return "rewind deeper than the undo ring";
        case LedgerError::not_stored: return "read of rows that are not stored";
    }
    return "unknown";
}

struct WritePlan {
    LedgerError error = LedgerError::none;
    uint32_t first = 0;                      // local rows [first, past) the block reads
    uint32_t restore_lo = 0, restore_hi = 0; // copied undo -> ring before anything else
    LayerLedger next{};
};

// Store rows [past, past + m). past < end is a rewind (rejected draft, tool peek, new prompt).
constexpr WritePlan plan_write(const LayerLedger& s, uint32_t past, uint32_t m, uint32_t undo_rows,
                               uint32_t cap) noexcept {
    WritePlan p;
    if (m == 0 || m > undo_rows || m > kRingRows) { p.error = LedgerError::block_too_wide; return p; }
    if (past > cap || m > cap - past) { p.error = LedgerError::over_cap; return p; }
    const LayerLedger cur = past == 0 ? LayerLedger{} : s;  // a new sequence needs no old row
    if (past > cur.end) { p.error = LedgerError::gap; return p; }
    p.first = window_lo(past);
    if (past > 0 && p.first < cur.lo) { p.error = LedgerError::rewind_lost; return p; }
    // Rows the ring must hold again but lost to the rewound ones.
    const uint32_t ring_lo = window_lo(cur.end);
    p.restore_lo = p.first;
    p.restore_hi = past < ring_lo ? past : ring_lo;
    if (p.restore_hi < p.restore_lo) p.restore_hi = p.restore_lo;
    p.next.end = past + m;
    const uint32_t ring_next = window_lo(p.next.end);
    const uint32_t undo_lo = ring_next > undo_rows ? ring_next - undo_rows : 0u;
    p.next.lo = undo_lo > cur.lo ? undo_lo : cur.lo;
    return p;
}

struct ReadPlan {
    LedgerError error = LedgerError::none;
    uint32_t first = 0;  // rows [first, past + m)
};
constexpr ReadPlan plan_read(const LayerLedger& s, uint32_t past, uint32_t m, uint32_t undo_rows) noexcept {
    ReadPlan p;
    if (m == 0 || m > undo_rows) { p.error = LedgerError::block_too_wide; return p; }
    p.first = window_lo(past);
    if (past > s.end || m > s.end - past || p.first < s.lo) p.error = LedgerError::not_stored;
    return p;
}

// ---------------------------------------------------------------------------
// 4. Run planner. A run is a block of consecutive rows of one slot; groups never mix cold rows
//    (t < kRingRows, own indexer over [0, t]) with warm rows (local window + donor far branch).
// ---------------------------------------------------------------------------
struct RowGroup {
    uint32_t t0 = 0, rows = 0;
    bool warm = false;
};
constexpr RowGroup next_group(uint32_t t, uint32_t t_end) noexcept {
    if (t < kRingRows) return {t, (t_end < kRingRows ? t_end : kRingRows) - t, false};
    const uint32_t left = t_end - t;
    return {t, left < uint32_t(kMaxM) ? left : uint32_t(kMaxM), true};
}

// Single outside-arena VRAM staging buffer: [kv rows | idx rows | control words | LSE vectors].
struct StageLayout {
    uint32_t rows = 0;
    uint64_t idx_offset = 0, ctl_offset = 0, lse_offset = 0, total_bytes = 0;
};
constexpr StageLayout stage_layout(uint32_t max_chunk) noexcept {
    StageLayout s;
    s.rows = kRingRows + max_chunk;
    auto up = [](uint64_t n) { return (n + 255u) & ~uint64_t(255); };
    s.idx_offset = up(uint64_t(s.rows) * kKvRowBytes);
    s.ctl_offset = up(s.idx_offset + uint64_t(s.rows) * kIdxRowBytes);
    s.lse_offset = up(s.ctl_offset + 4ull * kMaxM * sizeof(int32_t));
    s.total_bytes = up(s.lse_offset + 3ull * kMaxM * kHeads * sizeof(float));
    return s;
}

// Undo rings: [consumer ordinal][slot] blocks of undo_rows KV rows, then the same for idx.
struct UndoLayout {
    uint32_t rows = 0, slots = 0, consumers = 0;
    uint64_t idx_offset = 0, total_bytes = 0;
    constexpr uint64_t block(int consumer, uint32_t slot) const noexcept {
        return (uint64_t(consumer) * slots + slot) * rows;
    }
    constexpr uint64_t kv_off(int consumer, uint32_t slot) const noexcept { return block(consumer, slot) * kKvRowBytes; }
    constexpr uint64_t idx_off(int consumer, uint32_t slot) const noexcept {
        return idx_offset + block(consumer, slot) * kIdxRowBytes;
    }
};
constexpr int consumer_ordinal(Mode mode, int qo) noexcept {
    int n = 0;
    for (int q = 0; q < qo; ++q) n += donor(mode, q) != q;
    return donor(mode, qo) != qo ? n : -1;
}
constexpr UndoLayout undo_layout(Mode mode, uint32_t slots, uint32_t undo_rows) noexcept {
    UndoLayout u;
    u.rows = undo_rows;
    u.slots = slots;
    for (int q = 0; q < 8; ++q) u.consumers += donor(mode, q) != q ? 1u : 0u;
    const uint64_t rows = uint64_t(u.consumers) * slots * undo_rows;
    u.idx_offset = rows * kKvRowBytes;
    u.total_bytes = rows * kHotRowBytes;
    return u;
}

static_assert(build_hot_layout(Mode::two, 1, 506530).budget_bytes == 343932704ull);
static_assert(build_hot_layout(Mode::one, 1, 1007141).budget_bytes == 343932776ull);
static_assert(build_hot_layout(Mode::two, 4, 115112).budget_bytes <= kHotBudgetBytes);
static_assert(build_hot_layout(Mode::one, 4, 224905).budget_bytes <= kHotBudgetBytes);

} // namespace hf::nemochonk::lastkv
