#pragma once
// ============================================================================
// Wave-120 Track C: keep the legacy solo deferred Hot-VRAM re-arm out of W49A
// batch-slot prefill. Pure C++20 (no HIP), shared by the engine and the CPU test.
//
// The legacy hook (Wave-78 T3A Bug B1 / Wave-110 C sticky pending):
//     if (past_len == 0 && should_rearm_hot_vram_now(rearm_pending, !tier_active,
//             max(M, prefill_abs_end), hot_vram_tier_tokens_))
//         rearm_hot_vram_tier_from_spilled();
// lives in forward_chunk() and forward_prefill_superbatch(), which prefill_slot_range()
// and append_tokens_to_slot() also call. Nothing told it that a W49A batch slot is being
// prefilled, so after any solo turn that left the tier spilled it fired inside the FIRST
// batch-slot chunk whose start_tok == 0:
//
//   * prefill_slot_range() had already computed eff_slot_cap with the stride of the tier
//     active on entry (spilled => pageable_slot_cap_, 2,097,152) and set
//     kv_row_offset_ = slot * eff_slot_cap BEFORE the chunk ran. The hook then flipped the
//     tier to hot (stride slot_hot_vram_cap_ = 32,768, 131,072 hot rows per layer), so for
//     a root / unique suffix with start_tok == 0 in slot >= 1 every GPU KV and idx quant
//     store of that chunk landed at base + slot * 2,097,152 rows: 512 MiB (KV) / 144 MiB
//     (idx) past the start of a 32 MiB / 9 MiB hot layer. Out-of-bounds writes [C].
//   * for slot 0 (offset 0 either way) it re-armed Hot-VRAM mid-cohort although the runner's
//     admission (w111::resolve_b4_cohort_hot_vram_action) had deliberately answered
//     ReadyAsIs for a cohort whose prompts exceed slot_hot_vram_cap_: the root then ran on
//     the hot tier (and, being slot 0 with no other active slot, through the KV scratch
//     mirror), the first suffix forced a W108-A hot -> pageable re-spill plus
//     destroy_m1_graphs() in the middle of the cohort, and the W119-A scrub fired inside the
//     root chunk (live W119b: w119_rearm_scrub_count 0 -> 1 before any decode, 2 at drain).
//
// Fix: the hook is unchanged for every solo request and never fires while a W49A batch slot
// prefill is on the stack (batch_slot_prefill_depth_ > 0). The tier is then left exactly as
// admission decided it; the runner's own drain-time re-arm (try_rearm_hot_vram_for_batch)
// is not touched.
// ============================================================================

#include <cstddef>
#include <cstdint>

namespace hf::nemochonk::w120c {

struct RearmHookInput {
    bool     rearm_pending            = false; // hot_vram_rearm_pending_
    bool     tier_active              = false; // hot_vram_tier_active_
    int      target_tokens            = 0;     // std::max(M, prefill_abs_end) / std::max(M_wide, prefill_abs_end)
    int      hot_tier_tokens          = 0;     // hot_vram_tier_tokens_
    bool     w49a_batch_decode        = false; // w49a_batch_decode_
    int      max_batch_slots          = 1;     // max_batch_slots_
    int      batch_slot_prefill_depth = 0;     // batch_slot_prefill_depth_ (RAII in prefill_slot_range / append_tokens_to_slot)
};

// Wave-110 C decision, verbatim (nemochonk_w110_b4_spec_revive.hpp::should_rearm_hot_vram_now).
constexpr bool solo_rearm_wants(const RearmHookInput& in) noexcept {
    return in.rearm_pending && !in.tier_active && in.hot_tier_tokens > 0 &&
           in.target_tokens <= in.hot_tier_tokens;
}

// The hook exactly as it shipped at cf400f4 (no batch-slot awareness). Test oracle only.
constexpr bool legacy_rearm_hook_fires(const RearmHookInput& in) noexcept {
    return solo_rearm_wants(in);
}

// True while a W49A (non-slab) batch slot prefill is on the call stack.
constexpr bool batch_slot_prefill_active(const RearmHookInput& in) noexcept {
    return in.w49a_batch_decode && in.max_batch_slots >= 2 && in.batch_slot_prefill_depth > 0;
}

// Wave-120 C hook: identical to legacy for every solo call, never inside a batch slot prefill.
constexpr bool rearm_hook_fires(const RearmHookInput& in) noexcept {
    return solo_rearm_wants(in) && !batch_slot_prefill_active(in);
}

// True when the legacy hook would have re-armed and Wave-120 C refused (diagnostic counter).
constexpr bool rearm_hook_suppressed(const RearmHookInput& in) noexcept {
    return legacy_rearm_hook_fires(in) && !rearm_hook_fires(in);
}

static_assert(rearm_hook_fires({true, false, 256, 131072, false, 1, 0}) == true,  "solo 256-token prompt still re-arms");
static_assert(rearm_hook_fires({true, false, 256, 131072, true, 4, 1}) == false,  "batch slot root never re-arms");
static_assert(rearm_hook_fires({true, false, 256, 131072, true, 4, 0}) == true,   "solo request on a W49A engine still re-arms");
static_assert(rearm_hook_fires({true, false, 68285, 131072, false, 1, 0}) == true, "solo 68K prompt re-arms (fits 131072)");
static_assert(rearm_hook_fires({true, false, 432281, 131072, false, 1, 0}) == false, "solo 432K prompt stays spilled");
static_assert(rearm_hook_fires({false, false, 256, 131072, false, 1, 0}) == false, "nothing pending: no re-arm");
static_assert(rearm_hook_suppressed({true, false, 256, 131072, true, 4, 1}) == true, "suppressed counter increments");
static_assert(rearm_hook_suppressed({true, false, 256, 131072, true, 4, 0}) == false, "solo call is not a suppression");

// ---- stride / tier arithmetic mirrored from the engine ---------------------------------

// prefill_slot_range() entry: ensure_w49a_batch_slot_capacity() returns
// batch_active_slot_phys_stride() = slot_hot_vram_cap_ while hot, pageable_slot_cap_ while spilled.
constexpr int entry_slot_stride(bool tier_active_on_entry, int slot_hot_vram_cap, int pageable_slot_cap) noexcept {
    return tier_active_on_entry ? slot_hot_vram_cap : pageable_slot_cap;
}

struct HotStoreCheck {
    size_t row_offset    = 0;   // rows added to the hot layer base by the quant store
    bool   out_of_bounds = false;
};

// Did the chunk's KV / idx stores stay inside one hot layer? `entry_stride_rows` is the stride
// prefill_slot_range() used for kv_row_offset_; `tier_hot_at_store` is the tier AFTER the hook ran.
// In the spilled tier the entry stride IS the store stride (disjoint pageable partitions).
constexpr HotStoreCheck hot_store_check(int slot, int entry_stride_rows, bool tier_hot_at_store,
                                        int hot_tier_tokens) noexcept {
    HotStoreCheck c{};
    if (slot <= 0 || entry_stride_rows <= 0) return c; // slot 0 is offset 0 under either stride
    c.row_offset = static_cast<size_t>(slot) * static_cast<size_t>(entry_stride_rows);
    c.out_of_bounds = tier_hot_at_store &&
                      hot_tier_tokens > 0 &&
                      c.row_offset >= static_cast<size_t>(hot_tier_tokens);
    return c;
}

static_assert(!hot_store_check(0, 2097152, true, 131072).out_of_bounds, "slot 0 offset is 0 under either stride");
static_assert(hot_store_check(1, 2097152, true, 131072).out_of_bounds, "legacy: slot 1 root stored 2,097,152 rows into a 131,072-row hot layer");
static_assert(hot_store_check(3, 2097152, true, 131072).out_of_bounds, "legacy: slot 3 root stored 6,291,456 rows into a 131,072-row hot layer");
static_assert(!hot_store_check(3, 2097152, false, 131072).out_of_bounds, "fixed: tier stays spilled, partition stride matches");
static_assert(!hot_store_check(3, 32768, true, 131072).out_of_bounds, "fresh boot: hot stride, 4 x 32,768 fit 131,072");

// ---- the KV scratch mirror entry gate, as far as slot identity is concerned ---------------
// (KvScratchMirror::step_blocker: RowOffset for kv_row_offset_ != 0, Pageable8m while spilled,
//  OtherSlotActive when any batch_slot_phase_[s>=1] != 0.)
constexpr bool kv_mirror_can_enter(bool mirror_enabled, bool tier_hot, int slot,
                                   bool other_batch_slot_active, int max_batch_slots) noexcept {
    return mirror_enabled && tier_hot && slot == 0 && max_batch_slots >= 2 && !other_batch_slot_active;
}

} // namespace hf::nemochonk::w120c
