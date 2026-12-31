#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace hf::nemochonk::w109g {

inline constexpr size_t align_up_256(size_t n) noexcept {
    return (n + 255ULL) & ~255ULL;
}

// Wave-109 Track G: Slot-2 Runtime Multi-LoRA outside-arena placement policy.
// NEFON_LORA_OUTSIDE_ARENA=1 previously applied only to Slot 0 and Slot 1, leaving
// Slot-2 hotpool weights (~121.56 MiB) + cold staging weights (~48.62 MiB) = ~170.18 MiB
// inside arena_ and evicting 106/512 MTP experts at arena=22700 MiB even while ~1,148 MiB
// of GPU VRAM remained free outside arena_.
struct Slot2LoraOutsidePlan {
    bool allocate_outside = false;
    bool encode_mslot_rt_lora = false;
    size_t resident_weights_bytes = 0;
    size_t active_slots_bytes = 0;
    size_t cold_weights_bytes = 0;
    size_t cold_slots_bytes = 0;
    size_t arena_bytes_reclaimed = 0;
};

inline constexpr bool should_alloc_slot2_lora_outside_arena(
    bool env_lora_outside_arena,
    bool mslot_hit,
    bool mslot_rt_lora_present) noexcept
{
    if (!env_lora_outside_arena) return false;
    // Legacy non-v3 .mslot images store Slot-2 weights inside an arena span;
    // preserve exact pointer relocation when restoring such a legacy image.
    if (mslot_hit && mslot_rt_lora_present) return false;
    return true;
}

inline constexpr bool should_encode_mslot_rt_lora(
    bool has_runtime_lora,
    bool mslot_v3_lora,
    bool slot2_outside_arena) noexcept
{
    return has_runtime_lora && !mslot_v3_lora && !slot2_outside_arena;
}

inline constexpr Slot2LoraOutsidePlan plan_slot2_lora_outside_arena(
    bool env_lora_outside_arena,
    bool mslot_hit,
    bool mslot_rt_lora_present,
    bool mslot_v3_lora,
    size_t resident_weight_elems,
    size_t cold_weight_elems,
    size_t num_slots,
    size_t desc_size_bytes) noexcept
{
    Slot2LoraOutsidePlan p{};
    p.allocate_outside = should_alloc_slot2_lora_outside_arena(
        env_lora_outside_arena, mslot_hit, mslot_rt_lora_present);
    p.resident_weights_bytes = resident_weight_elems * sizeof(uint16_t);
    p.active_slots_bytes = (num_slots > 0) ? (num_slots * desc_size_bytes) : 0ULL;
    p.cold_weights_bytes = cold_weight_elems * sizeof(uint16_t);
    p.cold_slots_bytes = (cold_weight_elems > 0 && num_slots > 0)
        ? (num_slots * desc_size_bytes)
        : 0ULL;
    if (p.allocate_outside) {
        size_t saved = 0ULL;
        if (p.resident_weights_bytes > 0) saved += align_up_256(p.resident_weights_bytes);
        if (p.active_slots_bytes > 0)     saved += align_up_256(p.active_slots_bytes);
        if (p.cold_weights_bytes > 0)     saved += align_up_256(p.cold_weights_bytes);
        if (p.cold_slots_bytes > 0)       saved += align_up_256(p.cold_slots_bytes);
        p.arena_bytes_reclaimed = saved;
    }
    p.encode_mslot_rt_lora = should_encode_mslot_rt_lora(
        (p.resident_weights_bytes > 0 || p.cold_weights_bytes > 0 || p.active_slots_bytes > 0),
        mslot_v3_lora,
        p.allocate_outside);
    return p;
}

// Wave-109 Track G: Exact B=2..4 V4 speed-bridge mask synchronization policy.
// When d_batch_pkt != nullptr, run_v4_pair_micro_loop never applies row_gate
// (all active batch slots execute full V4 3x1 when step_v4_active == true).
// Previously:
//   (1) For M > v4_speed_row_cap_ (e.g. B=3/4 K=2 -> M=9..12 > 8), d_v4_speed_mask_ was
//       never updated, leaving stale 0s from prior effort=none turns and silently zeroing
//       CD-DAB + DH16-delta in draft_mtp_batch.
//   (2) For M <= 8, PreBlock2Gate ran with auto tau=0.635 (after v4_request_policy_set_
//       was cleared) and wrote 0s into d_v4_speed_mask_ for rows that ran full V4 3x1.
enum class BatchV4SpeedMaskAction : uint8_t {
    None      = 0,
    FillOnes  = 1,
    FillZeros = 2,
};

inline constexpr BatchV4SpeedMaskAction resolve_batch_v4_speed_mask_action(
    bool v4_speed_enabled,
    bool has_mask_buf,
    bool step_v4_active,
    int B,
    int v4_speed_row_cap) noexcept
{
    if (!v4_speed_enabled || !has_mask_buf || B <= 0 || B > v4_speed_row_cap) {
        return BatchV4SpeedMaskAction::None;
    }
    return step_v4_active
        ? BatchV4SpeedMaskAction::FillOnes
        : BatchV4SpeedMaskAction::FillZeros;
}

// Wave-109 Track G: DSA indexer query & key-projection skip policies for B=2..4 V4 3x1.
// In dpos batch mode (d_batch_pkt != nullptr, dsa_use_dpos == true):
//   - When !dsa_sparse_mode (context <= dsa_topk), dense MQA reads all keys directly and
//     never invokes the indexer scorer; running idx_q projections merely because M > 8
//     (e.g. B=4 K=2 M=12) was 100% dead work (96 kernel launches/step).
//   - When dsa_read_only (V4 m=2/m=3 passes) and !audit_dump, d_idx_k_ is never written to
//     idx_k_cache; launching idx_wk was 16 dead GEMMs/step on both solo and B=4 V4 3x1.
inline constexpr bool dsa_need_idx_query(
    bool v4_m2_reuse_topk_here,
    bool pro7_v4_reuse_q_idx_here,
    bool dsa_use_dpos,
    bool dsa_sparse_mode,
    int M,
    bool is_batch_pkt,
    bool audit_dump_enabled) noexcept
{
    if (v4_m2_reuse_topk_here || pro7_v4_reuse_q_idx_here) return false;
    return (!dsa_use_dpos || dsa_sparse_mode || (M > 8 && !is_batch_pkt) || audit_dump_enabled);
}

inline constexpr bool dsa_need_idx_wk(
    bool idx_wk_fused,
    bool v4_m2_reuse_topk_here,
    bool dsa_read_only,
    bool audit_dump_enabled) noexcept
{
    if (idx_wk_fused || v4_m2_reuse_topk_here) return false;
    return (!dsa_read_only || audit_dump_enabled);
}

// Wave-109 Track G: Enable V4 m=1 -> m=2/3 top-K reuse in B=2..4 batch mode while
// keeping zero-copy pointer swap solo-only (avoiding any alias with batch d_packed tail).
inline constexpr bool v4_m2_reuse_m1_topk_eligible(
    bool v4_m2_reuse_m1_topk,
    bool has_topk_slab,
    int M,
    int raw_topk_cap_m,
    bool audit_dump_enabled) noexcept
{
    return v4_m2_reuse_m1_topk && has_topk_slab &&
           (M >= 1 && M <= raw_topk_cap_m) && !audit_dump_enabled;
}

inline constexpr bool v4_m2_zero_copy_swap_eligible(
    bool in_v4_micro_m1_pair,
    bool is_batch_pkt,
    int M,
    bool has_raw_topk_and_counts) noexcept
{
    return in_v4_micro_m1_pair && !is_batch_pkt && (M <= 8) && has_raw_topk_and_counts;
}

// Wave-109 Track G: Size V4 LeapStep max_m to cover B=4 K=2/3 packed verify (M=12..16).
inline constexpr int compute_v4_leapstep_max_m(
    int hard_cap_m,
    int verify_buf_rows,
    int max_batch_slots,
    int batch_mtp_max_spec_m) noexcept
{
    int want = 1;
    if (verify_buf_rows > want) want = verify_buf_rows;
    if (max_batch_slots > want) want = max_batch_slots;
    if (batch_mtp_max_spec_m > want) want = batch_mtp_max_spec_m;
    return (hard_cap_m > 0 && want > hard_cap_m) ? hard_cap_m : want;
}

} // namespace hf::nemochonk::w109g
