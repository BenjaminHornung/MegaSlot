#pragma once

// ============================================================================
// Wave-146-B (N96-H39B): Slotwise-Pro7 (DsaDecodeSlotwise = 19) + Elastic-16
// Hot-XTX Coordinator.
//
// Exact decision rule on real per-slot query row counts R_s (R = sum_{s in S} R_s,
// n_sp = |S|):
//   - n_sp == 0 && R == 0 : XTX-only Elastic-16 (M <= 16, W143-F), 0 Pro7 RPCs
//   - n_sp <= 2 && R <= 12: XTX stays on Elastic-16 (M <= 16, W143-F); spilled
//                           rows are packed into ONE DsaDecodeSlotwise = 19 RPC
//                           (n_tokens = R) via alignas(64) int32_t slot_row_map[12]
//                           = (slot << 4) | row_in_slot; response scattered back
//                           to exact flat rows row_off[slot] + row_in_slot.
//   - n_sp >= 3 || R > 12 : fail-closed clean downshift to Elastic-12 (M <= 12).
//
// Graph-key budget: 8 (M16) + 5 (M12) + 3 (B1 core) = 16 / 16 (0 extra key slots).
// Optional deterministic slot_row_map hash helper provided for key safety when
// baked pointers depend on the packed row mapping.
//
// Zero external dependencies (no <regex>, no HIP/CUDA runtime).
// Single-header C++20, Clang/GCC strict-clean.
// ============================================================================

#include "../pro7_sidecar/pro7_ipc_protocol.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace hf::nemochonk::w146b {

namespace ps = hf::pro7_sidecar;

inline constexpr uint32_t kMaxPro7Slots        = ps::kMaxPro7Slots; // 4
inline constexpr uint32_t kMaxDecodeM          = ps::kMaxDecodeM;   // 12
inline constexpr uint32_t kElastic16MaxM       = 16u;
inline constexpr uint32_t kElastic12MaxM       = 12u;
inline constexpr uint32_t kSafeMaxSpilledSlots = 2u;
inline constexpr uint32_t kMaxRowInSlot        = 15u; // 4-bit encoding in (slot << 4) | row_in_slot
inline constexpr int32_t  kInvalidSlotRow      = -1;

// Graph-key budget verification constants (N96-H39B).
inline constexpr uint32_t kGraphKeyBudgetMax   = 16u;
inline constexpr uint32_t kM16GraphKeys        = 8u;
inline constexpr uint32_t kM12GraphKeys        = 5u;
inline constexpr uint32_t kB1CoreGraphKeys     = 3u;
inline constexpr uint32_t kSlotwiseExtraKeys   = 0u;

// Zero-ABI-break compile-time proof anchored directly to pro7_ipc_protocol.hpp.
static_assert(sizeof(ps::Pro7CmdDesc) == 64u && alignof(ps::Pro7CmdDesc) == 64u,
              "W146-B: Pro7CmdDesc ABI must remain 64 B");
static_assert(sizeof(ps::Pro7BatchSlotsHdr) == 128u && alignof(ps::Pro7BatchSlotsHdr) == 64u,
              "W146-B: Pro7BatchSlotsHdr ABI must remain 128 B");
static_assert(sizeof(ps::Pro7SlotwiseHdr) == 256u && alignof(ps::Pro7SlotwiseHdr) == 64u,
              "W146-B: Pro7SlotwiseHdr must be 256 B, 64 B aligned");
static_assert(ps::kShmAbiVer == 2u, "W146-B: kShmAbiVer must remain 2");
static_assert(ps::kMaxDecodeM == 12u, "W146-B: kMaxDecodeM must remain 12");
static_assert(ps::kPro7MaxOpcode >= 19u, "W146-B/W150-B: kPro7MaxOpcode must be >= 19 (20 with DiffCacheKvRefresh)");
static_assert(static_cast<uint16_t>(ps::Pro7Opcode::DsaDecodeSlotwise) == 19u,
              "W146-B: DsaDecodeSlotwise must be opcode 19");
static_assert(ps::Pro7ShmLayout::kQoSlotBytes == 140ull * 1024ull,
              "W146-B: kQoSlotBytes must remain 140 KiB");
static_assert(ps::Pro7ShmLayout::kAppendSlabOffset == 0x008C5000ull,
              "W146-B: kAppendSlabOffset must remain 0x008C5000");
static_assert(ps::slotwise_req_bytes(12u) == 111040ull,
              "W146-B: slotwise_req_bytes(12) must be 111,040 B");
static_assert(ps::slotwise_rsp_bytes(12u) == 99072ull,
              "W146-B: slotwise_rsp_bytes(12) must be 99,072 B");
static_assert(ps::slotwise_req_bytes(12u) <= ps::Pro7ShmLayout::kQoSlotBytes,
              "W146-B: R=12 slotwise req must fit in 140 KiB slot");
static_assert(ps::slotwise_rsp_bytes(12u) <= ps::Pro7ShmLayout::kQoSlotBytes,
              "W146-B: R=12 slotwise rsp must fit in 140 KiB slot");
static_assert(kM16GraphKeys + kM12GraphKeys + kB1CoreGraphKeys + kSlotwiseExtraKeys == kGraphKeyBudgetMax,
              "W146-B: graph-key budget must be 8+5+3+0 = 16");

enum class DispatchMode : uint8_t {
    XtxOnlyElastic16      = 0, // n_sp == 0 && R == 0 -> XTX M <= 16, 0 Pro7 RPCs
    SlotwisePro7Elastic16 = 1, // n_sp <= 2 && 1 <= R <= 12 -> XTX M <= 16 + 1 DsaDecodeSlotwise RPC
    FallbackElastic12     = 2, // n_sp >= 3 || R > 12 -> clean downshift to Elastic-12 (M <= 12)
    Invalid               = 3, // fail-closed on malformed slot/row descriptors
};

struct SlotDescriptor {
    uint32_t slot_id        = 0u;
    uint32_t row_off        = 0u;    // Starting flat row offset in step batch buffer
    uint32_t row_len        = 0u;    // Real query rows R_s for this slot (in [0..16])
    uint32_t past_len       = 0u;    // Slot-relative exclusive visible KV end
    uint32_t hot_prefix_end = 0u;    // Slot-relative hot prefix served on XTX (<= past_len)
    uint32_t topk           = 2048u; // [1..kMaxTopK]
    bool     spilled_to_pro7 = false;
};

struct alignas(64) SlotRowMap64 {
    alignas(64) int32_t entries[kMaxDecodeM]; // 48 B payload, 64 B aligned allocation
};
static_assert(sizeof(SlotRowMap64) == 64u && alignof(SlotRowMap64) == 64u,
              "W146-B: SlotRowMap64 must be 64 B allocation (48 B payload)");

struct alignas(64) SlotwisePlan {
    DispatchMode        mode                    = DispatchMode::Invalid;
    uint32_t            xtx_elastic_cap         = 0u; // 16, 12, or 0 (invalid)
    uint32_t            n_spilled_slots         = 0u; // |S|
    uint32_t            n_spilled_rows          = 0u; // R = sum_{s in S} R_s
    uint32_t            n_xtx_rows              = 0u;
    uint32_t            total_rows              = 0u;
    bool                uses_single_slotwise_rpc = false;
    bool                fail_closed             = true;
    uint64_t            slot_row_map_hash       = 0ull;
    alignas(64) int32_t slot_row_map[kMaxDecodeM]; // (slot << 4) | row_in_slot, -1 unused
    ps::Pro7SlotwiseHdr hdr{};
};

// Graph-key budget check (N96-H39B: 8 M16 + 5 M12 + 3 B1 = 16, 0 extra keys).
struct GraphKeyBudget {
    uint32_t m16_keys      = kM16GraphKeys;
    uint32_t m12_keys      = kM12GraphKeys;
    uint32_t b1_core_keys  = kB1CoreGraphKeys;
    uint32_t slotwise_extra = kSlotwiseExtraKeys;
};

[[nodiscard]] constexpr uint32_t total_graph_keys(const GraphKeyBudget& b) noexcept {
    return b.m16_keys + b.m12_keys + b.b1_core_keys + b.slotwise_extra;
}

[[nodiscard]] constexpr bool verify_graph_key_budget(const GraphKeyBudget& b = GraphKeyBudget{}) noexcept {
    return b.slotwise_extra == 0u && total_graph_keys(b) <= kGraphKeyBudgetMax;
}
static_assert(verify_graph_key_budget(), "W146-B: default graph-key budget must pass <= 16 with 0 extra");

// Exact (slot << 4) | row_in_slot encoding for slot in [0..3], row_in_slot in [0..15].
[[nodiscard]] constexpr int32_t encode_slot_row(uint32_t slot_id, uint32_t row_in_slot) noexcept {
    if (slot_id >= kMaxPro7Slots || row_in_slot > kMaxRowInSlot) {
        return kInvalidSlotRow;
    }
    return static_cast<int32_t>((slot_id << 4) | row_in_slot);
}

[[nodiscard]] constexpr bool is_valid_slot_row(int32_t packed, uint32_t num_slots = kMaxPro7Slots) noexcept {
    if (packed < 0) return false;
    const uint32_t u = static_cast<uint32_t>(packed);
    if ((u >> 6) != 0u) return false; // only bits [0..5] valid for 4 slots x 16 rows
    const uint32_t s = (u >> 4) & 0x3u;
    const uint32_t r = u & 0xFu;
    return s < num_slots && s < kMaxPro7Slots && r <= kMaxRowInSlot;
}

[[nodiscard]] constexpr uint32_t decode_slot_id(int32_t packed) noexcept {
    return (packed >= 0) ? ((static_cast<uint32_t>(packed) >> 4) & 0x3u) : 0xFFFFFFFFu;
}

[[nodiscard]] constexpr uint32_t decode_row_in_slot(int32_t packed) noexcept {
    return (packed >= 0) ? (static_cast<uint32_t>(packed) & 0xFu) : 0xFFFFFFFFu;
}

// Deterministic SplitMix64 hash over active packed slot_row_map entries.
[[nodiscard]] inline uint64_t hash_slot_row_map(
    const int32_t (&map)[kMaxDecodeM],
    uint32_t n_rows) noexcept
{
    uint64_t h = 0x57313436424D4150ULL; // "W146BMAP"
    h = ps::splitmix64_mix(h ^ uint64_t{n_rows});
    const uint32_t lim = (n_rows <= kMaxDecodeM) ? n_rows : kMaxDecodeM;
    for (uint32_t r = 0u; r < lim; ++r) {
        h = ps::splitmix64_mix(h ^ (uint64_t{static_cast<uint32_t>(map[r])} | (uint64_t{r} << 32)));
    }
    return h;
}

// Pure N96-H39B decision predicate on real (n_sp, R).
[[nodiscard]] constexpr DispatchMode classify_slotwise_e16(
    uint32_t n_spilled_slots,
    uint32_t total_spilled_rows) noexcept
{
    if (n_spilled_slots == 0u && total_spilled_rows == 0u) {
        return DispatchMode::XtxOnlyElastic16;
    }
    if (n_spilled_slots == 0u || total_spilled_rows == 0u) {
        // Inconsistent counts: fail closed.
        return DispatchMode::Invalid;
    }
    if (n_spilled_slots <= kSafeMaxSpilledSlots && total_spilled_rows <= kMaxDecodeM) {
        return DispatchMode::SlotwisePro7Elastic16;
    }
    return DispatchMode::FallbackElastic12;
}

// Builds a complete SlotwisePlan and Pro7SlotwiseHdr from per-slot descriptors.
// Fails closed on out-of-range slot IDs, duplicate slot IDs, overlapping flat row
// ranges, row_len > 16, or invalid past_len / hot_prefix_end / topk bounds.
// Note: when causal_per_row is false (default), entries[r].past_len = slot.past_len.
// When causal_per_row is true, entries[r].past_len = slot.past_len + row_in_slot.
[[nodiscard]] inline SlotwisePlan build_slotwise_plan(
    const SlotDescriptor* slots,
    uint32_t n_slots,
    uint64_t slot_stride,
    bool causal_per_row = false) noexcept
{
    SlotwisePlan plan{};
    for (uint32_t i = 0u; i < kMaxDecodeM; ++i) {
        plan.slot_row_map[i] = kInvalidSlotRow;
    }
    if (slots == nullptr || n_slots == 0u || n_slots > kMaxPro7Slots || slot_stride == 0ull) {
        return plan;
    }

    uint32_t seen_slot_mask = 0u;
    uint32_t n_sp = 0u;
    uint32_t r_sp = 0u;
    uint32_t r_xtx = 0u;
    uint32_t r_total = 0u;

    for (uint32_t i = 0u; i < n_slots; ++i) {
        const SlotDescriptor& s = slots[i];
        if (s.slot_id >= kMaxPro7Slots) return plan;
        const uint32_t bit = 1u << s.slot_id;
        if ((seen_slot_mask & bit) != 0u) return plan; // duplicate slot_id
        seen_slot_mask |= bit;

        if (s.row_len > kElastic16MaxM) return plan;
        if (uint64_t{s.past_len} > slot_stride || s.hot_prefix_end > s.past_len) return plan;
        if (s.topk == 0u || s.topk > ps::kMaxTopK) return plan;

        // Check disjoint flat row ranges against earlier slots.
        if (s.row_len > 0u) {
            if (UINT32_MAX - s.row_off < s.row_len) return plan;
            const uint32_t s_end = s.row_off + s.row_len;
            for (uint32_t j = 0u; j < i; ++j) {
                const SlotDescriptor& o = slots[j];
                if (o.row_len == 0u) continue;
                const uint32_t o_end = o.row_off + o.row_len;
                if (s.row_off < o_end && o.row_off < s_end) return plan;
            }
        }

        if (UINT32_MAX - r_total < s.row_len) return plan;
        r_total += s.row_len;

        if (s.spilled_to_pro7) {
            if (s.row_len == 0u) return plan; // spilled slot must carry real rows
            ++n_sp;
            r_sp += s.row_len;
        } else {
            r_xtx += s.row_len;
        }
    }

    plan.n_spilled_slots = n_sp;
    plan.n_spilled_rows  = r_sp;
    plan.n_xtx_rows      = r_xtx;
    plan.total_rows      = r_total;
    plan.mode            = classify_slotwise_e16(n_sp, r_sp);

    if (plan.mode == DispatchMode::XtxOnlyElastic16) {
        plan.xtx_elastic_cap          = kElastic16MaxM;
        plan.uses_single_slotwise_rpc = false;
        plan.fail_closed              = false;
        plan.slot_row_map_hash        = hash_slot_row_map(plan.slot_row_map, 0u);
        return plan;
    }

    if (plan.mode == DispatchMode::FallbackElastic12) {
        plan.xtx_elastic_cap          = kElastic12MaxM;
        plan.uses_single_slotwise_rpc = false;
        plan.fail_closed              = false;
        plan.slot_row_map_hash        = hash_slot_row_map(plan.slot_row_map, 0u);
        return plan;
    }

    if (plan.mode != DispatchMode::SlotwisePro7Elastic16) {
        return plan;
    }

    // Safe case: n_sp <= 2 && 1 <= R <= 12 -> pack into one DsaDecodeSlotwise = 19 RPC.
    uint32_t out_r = 0u;
    ps::Pro7SlotwiseHdr hdr{};
    hdr.n_rows = r_sp;
    for (uint32_t i = 0u; i < n_slots; ++i) {
        const SlotDescriptor& s = slots[i];
        if (!s.spilled_to_pro7) continue;
        for (uint32_t j = 0u; j < s.row_len; ++j) {
            const uint64_t eff_past = causal_per_row ? (uint64_t{s.past_len} + j) : uint64_t{s.past_len};
            if (eff_past > slot_stride || out_r >= kMaxDecodeM) {
                plan = SlotwisePlan{};
                for (uint32_t k = 0u; k < kMaxDecodeM; ++k) plan.slot_row_map[k] = kInvalidSlotRow;
                return plan;
            }
            const int32_t packed = encode_slot_row(s.slot_id, j);
            if (packed < 0) {
                plan = SlotwisePlan{};
                for (uint32_t k = 0u; k < kMaxDecodeM; ++k) plan.slot_row_map[k] = kInvalidSlotRow;
                return plan;
            }
            plan.slot_row_map[out_r] = packed;
            hdr.entries[out_r].slot_id        = s.slot_id;
            hdr.entries[out_r].past_len       = static_cast<uint32_t>(eff_past);
            hdr.entries[out_r].hot_prefix_end = s.hot_prefix_end;
            hdr.entries[out_r].topk           = s.topk;
            ++out_r;
        }
    }

    if (out_r != r_sp || !ps::validate_slotwise_hdr(hdr, r_sp, kMaxPro7Slots, slot_stride)) {
        plan = SlotwisePlan{};
        for (uint32_t k = 0u; k < kMaxDecodeM; ++k) plan.slot_row_map[k] = kInvalidSlotRow;
        return plan;
    }

    plan.hdr                      = hdr;
    plan.xtx_elastic_cap          = kElastic16MaxM;
    plan.uses_single_slotwise_rpc = true;
    plan.fail_closed              = false;
    plan.slot_row_map_hash        = hash_slot_row_map(plan.slot_row_map, r_sp);
    return plan;
}

// Helper: find flat row_off for a given slot_id. Returns false if not found or OOB.
[[nodiscard]] inline bool resolve_flat_row(
    const SlotDescriptor* slots,
    uint32_t n_slots,
    int32_t packed_slot_row,
    uint32_t& out_flat_row) noexcept
{
    if (slots == nullptr || !is_valid_slot_row(packed_slot_row, kMaxPro7Slots)) return false;
    const uint32_t target_slot = decode_slot_id(packed_slot_row);
    const uint32_t row_in_slot = decode_row_in_slot(packed_slot_row);
    for (uint32_t i = 0u; i < n_slots; ++i) {
        if (slots[i].slot_id == target_slot) {
            if (row_in_slot >= slots[i].row_len) return false;
            if (UINT32_MAX - slots[i].row_off < row_in_slot) return false;
            out_flat_row = slots[i].row_off + row_in_slot;
            return true;
        }
    }
    return false;
}

// Packs spilled query rows from flat batch buffer into packed DsaDecodeSlotwise payload order.
template <typename T>
[[nodiscard]] inline bool pack_slotwise_rows(
    const SlotwisePlan& plan,
    const SlotDescriptor* slots,
    uint32_t n_slots,
    const T* flat_src,
    uint32_t elems_per_row,
    T* packed_dst) noexcept
{
    if (plan.mode != DispatchMode::SlotwisePro7Elastic16 || !plan.uses_single_slotwise_rpc ||
        plan.fail_closed || slots == nullptr || flat_src == nullptr || packed_dst == nullptr ||
        elems_per_row == 0u || plan.n_spilled_rows == 0u || plan.n_spilled_rows > kMaxDecodeM) {
        return false;
    }
    const size_t row_bytes = static_cast<size_t>(elems_per_row) * sizeof(T);
    for (uint32_t r = 0u; r < plan.n_spilled_rows; ++r) {
        uint32_t flat_row = 0u;
        if (!resolve_flat_row(slots, n_slots, plan.slot_row_map[r], flat_row)) {
            return false;
        }
        std::memcpy(packed_dst + static_cast<size_t>(r) * elems_per_row,
                    flat_src + static_cast<size_t>(flat_row) * elems_per_row,
                    row_bytes);
    }
    return true;
}

// Scatters DsaDecodeSlotwise response rows back into exact flat rows row_off[slot] + row_in_slot.
// Non-spilled rows in flat_dst remain untouched.
template <typename T>
[[nodiscard]] inline bool scatter_slotwise_rows(
    const SlotwisePlan& plan,
    const SlotDescriptor* slots,
    uint32_t n_slots,
    const T* packed_src,
    uint32_t elems_per_row,
    T* flat_dst) noexcept
{
    if (plan.mode != DispatchMode::SlotwisePro7Elastic16 || !plan.uses_single_slotwise_rpc ||
        plan.fail_closed || slots == nullptr || packed_src == nullptr || flat_dst == nullptr ||
        elems_per_row == 0u || plan.n_spilled_rows == 0u || plan.n_spilled_rows > kMaxDecodeM) {
        return false;
    }
    const size_t row_bytes = static_cast<size_t>(elems_per_row) * sizeof(T);
    for (uint32_t r = 0u; r < plan.n_spilled_rows; ++r) {
        uint32_t flat_row = 0u;
        if (!resolve_flat_row(slots, n_slots, plan.slot_row_map[r], flat_row)) {
            return false;
        }
        std::memcpy(flat_dst + static_cast<size_t>(flat_row) * elems_per_row,
                    packed_src + static_cast<size_t>(r) * elems_per_row,
                    row_bytes);
    }
    return true;
}

// Constructs and signs a single DsaDecodeSlotwise = 19 Pro7CmdDesc.
[[nodiscard]] inline bool build_slotwise_cmd(
    const SlotwisePlan& plan,
    uint64_t seq,
    uint64_t payload_offset,
    uint32_t layer,
    uint32_t step,
    uint32_t flags,
    uint64_t ts_host_ns,
    ps::Pro7CmdDesc& out_cmd) noexcept
{
    if (plan.mode != DispatchMode::SlotwisePro7Elastic16 || !plan.uses_single_slotwise_rpc ||
        plan.fail_closed || seq == 0ull || layer >= ps::kDsaLayers ||
        (payload_offset % ps::kCacheLine) != 0ull) {
        return false;
    }
    const uint64_t req_bytes = ps::slotwise_req_bytes(plan.n_spilled_rows);
    const uint64_t rsp_bytes = ps::slotwise_rsp_bytes(plan.n_spilled_rows);
    if (req_bytes > ps::Pro7ShmLayout::kQoSlotBytes ||
        rsp_bytes > ps::Pro7ShmLayout::kQoSlotBytes ||
        payload_offset > ps::Pro7ShmLayout::kQoSlabBytes ||
        req_bytes > ps::Pro7ShmLayout::kQoSlabBytes - payload_offset ||
        rsp_bytes > ps::Pro7ShmLayout::kQoSlabBytes - payload_offset) {
        return false;
    }
    ps::Pro7CmdDesc cmd{};
    cmd.seq            = seq;
    cmd.payload_offset = payload_offset;
    cmd.payload_bytes  = static_cast<uint32_t>(req_bytes);
    cmd.layer          = layer;
    cmd.step           = step;
    cmd.n_tokens       = plan.n_spilled_rows;
    cmd.past_len       = 0u;
    cmd.flags          = flags;
    cmd.opcode         = static_cast<uint16_t>(ps::Pro7Opcode::DsaDecodeSlotwise);
    cmd.topk           = static_cast<uint16_t>(plan.hdr.entries[0].topk);
    cmd.aux            = 0u;
    cmd.ts_host_ns     = ts_host_ns;
    ps::sign_cmd(cmd);
    out_cmd = cmd;
    return true;
}

} // namespace hf::nemochonk::w146b
