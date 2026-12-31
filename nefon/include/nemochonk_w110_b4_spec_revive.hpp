#pragma once

// ============================================================================
// Wave-110 Track C — B=4 Batch-MTP spec-acceptance collapse kill + queue fixes
//
// Pure C++20 policy helpers (zero CUDA/HIP) shared by:
//   - nefon/csrc/nemochonk/nemochonk_engine.cu   (prefill MTP-ring populate redirect,
//                                                 sticky hot-VRAM re-arm decision)
//   - nefon/include/nemochonk_http_server.hpp    (post-prefill MTP cursor, per-step LoRA)
//   - nefon/tests/test_w110_b4_spec_collapse_cpu.cpp
//
// Root cause (live aad087c, 4x_max_slot3a, spec 0.58 vs solo 2.44):
//   In per-slot-disjoint MTP mode (NEFON_BATCH_MTP_ISOLATED=1 + DIG window W) each slot
//   owns a private MTP KV/IdxK ring slice [slot*W, (slot+1)*W). The prefill's
//   populate_mtp_kv_batch() wrote the prompt's MTP rows with the SOLO ring layout
//   (pos % mtp_kv_cap_, 8192) -- never into the slot slice -- and the streaming runner
//   then started every slot at mtp_suffix_len = 0. draft_mtp_batch therefore scanned
//   row_lens = 0 + 1 = 1 MTP row (its own fresh write) for the whole generation: the
//   MTP head drafted context-free (token-emb + h_prev only) while solo draft_mtp
//   attended the full DIG window at mtp_kv_pos_ = count - 1.
//
// Prefill row convention (forward_chunk readout, verbatim):
//   MTP ring row q = MTP(token[q + 1], trunk_hidden[q])   for q in [tail, count - 2]
//   with count = prompt_len - 1 prefill tokens; next write position = count - 1.
// ============================================================================

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace hf {
namespace nemochonk {
namespace w110c {

// ---------------------------------------------------------------------------
// 1. Slot MTP-ring prefill populate + post-prefill cursor
// ---------------------------------------------------------------------------

// NEFON_B4_MTP_SLOT_RING_PREFILL (default 1): route the prefill MTP KV/IdxK populate of
// an isolated-DIG slot into that slot's ring slice and seed the runner cursor at the
// prompt tail. 0 restores the aad087c context-free drafting.
inline constexpr bool kDefaultMtpSlotRingPrefill = true;

inline constexpr bool slot_ring_prefill_active(
    bool isolated_mode, bool dig_active, int slice_cap, bool env_enabled) noexcept {
    return env_enabled && isolated_mode && dig_active && slice_cap > 0;
}

// Post-prefill MTP logical cursor for a slot (the runner's mtp_suffix_len).
//   ring mode : prompt_len - 2  == count - 1  (next write row; == reset_slot_for_fresh_prompt)
//   linear    : 0 (unchanged legacy behaviour; linear slices cannot address long prompts)
inline constexpr int post_prefill_mtp_suffix_len(bool slot_ring_active, int prompt_len) noexcept {
    return slot_ring_active ? std::max(0, prompt_len - 2) : 0;
}

// Physical destination base/cap that populate_mtp_kv_batch() must use.
struct PopulateTarget {
    int base; // physical row base (slot * W) -- 0 = legacy solo ring
    int cap;  // ring capacity -- 0 = legacy (mtp_kv_cap_ / mtp_idx_cap_)
};

inline constexpr PopulateTarget populate_target(bool slot_ring_active, int slice_begin, int slice_cap,
                                               bool kv_cache_ok, bool idx_cache_ok) noexcept {
    if (slot_ring_active && slice_begin >= 0 && slice_cap > 0 && kv_cache_ok && idx_cache_ok) {
        return PopulateTarget{slice_begin, slice_cap};
    }
    return PopulateTarget{0, 0};
}

// Exact mirror of w78_t3a::dig_mtp_batch_write_slices() for a single contiguous run
// [kv_pos, kv_pos + count) in a sink+ring buffer (sink == live config: 0).
inline constexpr int ring_phys_row(int logical_pos, int cap, int base) noexcept {
    if (cap <= 0 || logical_pos < 0) return base;
    return base + (logical_pos % cap);
}

// Rows the draft step-0 attends for a slot: BatchMtpDraftCtrl::set_dig_row() writes at
// ring_phys_row(cursor) and scans physical rows [base, base + min(cursor, W - 1)].
inline constexpr int draft_scan_rows(int cursor, int slice_cap) noexcept {
    return std::min(std::max(0, cursor), std::max(0, slice_cap - 1)) + 1;
}

// Continuation (CoW shared-prefix) prefill cursor: skip the row-0 h_prev dependency by
// starting at start_tok (rows [start_tok, ...) are populated from the slice's own hiddens).
inline constexpr int prefill_mtp_cursor_start(int start_tok) noexcept {
    return std::max(0, start_tok);
}

// ---------------------------------------------------------------------------
// 2. Sticky Hot-VRAM re-arm decision (Opus 2.4)
// ---------------------------------------------------------------------------

// aad087c cleared hot_vram_rearm_pending_ whenever the *current* request did not fit the
// hot tier, so one >131K solo turn after a spill left every later short request in
// pageable mode. The flag now stays pending until a re-arm actually succeeds.
//   returns true  -> re-arm now (request fits)
//   returns false -> leave spilled AND keep the flag pending
inline constexpr bool should_rearm_hot_vram_now(
    bool rearm_pending, bool tier_active, int target_tokens, int hot_tier_tokens) noexcept {
    return rearm_pending && !tier_active && hot_tier_tokens > 0 && target_tokens <= hot_tier_tokens;
}

// Drain-time re-arm (runner holds the turn-gate lease, 0 active slots): allowed whenever
// a re-arm is pending and the tier is still spilled.
inline constexpr bool should_rearm_on_runner_drain(bool rearm_pending, bool tier_active,
                                                   bool env_enabled) noexcept {
    return env_enabled && rearm_pending && !tier_active;
}
// NEFON_W49A_REARM_ON_DRAIN (default 1): 0 restores admission-time-only re-arm.
inline constexpr bool kDefaultRearmOnDrain = true;

// ---------------------------------------------------------------------------
// 3. Solo-bypass coalescer window (peak=3 burst race)
// ---------------------------------------------------------------------------

// 4 HTTP threads staggered ~2-6 ms across parse + tokenization; a 1200 us window let the
// first arrival time out and leak to solo_bypass (peak=3). 6000 us covers the observed
// stagger; a true solo request pays the window exactly once.
inline constexpr int kDefaultSoloBypassCoalesceUs = 6000;
inline constexpr int kMaxSoloBypassCoalesceUs     = 8000;

// ---------------------------------------------------------------------------
// 4. Per-step resident-LoRA selection for mixed :answer cohorts (B=4)
// ---------------------------------------------------------------------------

// NEFON_B4_MIXED_RESIDENT_LORA (default 0): admit requests whose hot-pool-resident
// cassette differs from the cohort's. The engine applies ONE active slot-2 table per
// launch (device pointer swap, 0 us for resident cassettes), so the runner selects the
// adapter per decode step from the rows that actually apply LoRA this step.
inline constexpr bool kDefaultB4MixedResidentLora = false;

struct SlotLoraStep {
    int slot      = -1;
    int phase     = 0;   // batch slot phase: 0 prefill/system, 1 [THINK], 2 answer
    int lora_idx  = 0;   // 0 = Base, 1..N = runtime_lora_index_
    int gate_mask = 0;   // lora_phase_gate_bitmask() of this slot's own adapter
    bool applies  = false; // phase matches the adapter's gate (Base never applies)
};

struct StepLoraChoice {
    int  distinct    = 0;   // distinct applying adapters this step (0, 1, 2+)
    int  chosen_idx  = 0;   // adapter to make active (0 = Base)
    bool park_any    = false;
};

inline constexpr bool lora_gate_applies(int phase, int gate_bitmask, int lora_idx) noexcept {
    if (lora_idx <= 0) return false; // Base never requests LoRA
    if (phase < 0 || phase > 2) return false;
    return ((gate_bitmask >> phase) & 1u) != 0u;
}

// Exact per-step selection for ONE active slot-2 table per launch:
//   * rows of slot s carry LoRA iff phase_s matches gate(a_s)  -> s "applies" with a_s
//   * the engine applies the active adapter to EVERY row whose phase matches its gate, so a
//     Base (or other-adapter) slot whose phase matches the chosen adapter's gate must be
//     parked for this tick; otherwise it would receive a foreign adapter.
//   * nothing applies -> active = Base (idx 0). Any slot may then advance safely.
//   * conflict (2+ applying adapters) -> keep the adapter with the most applying rows (ties:
//     lower adapter id), park the others for this tick (re-evaluated next tick).
// Known limit (documented): a [THINK]-phase slot whose accepted draft contains [/THINK]
// emits <= K-1 post-transition tokens under the step's active adapter when another slot is
// answering with a different adapter in that same step.
inline StepLoraChoice choose_step_lora_adapter(
    const SlotLoraStep* slots, int B, uint8_t* park) noexcept {
    StepLoraChoice out{};
    for (int b = 0; B > 0 && park && b < B; ++b) park[b] = 0u;
    if (!slots || B <= 0) return out;
    constexpr int kMaxAdapters = 8;
    int idx[kMaxAdapters] = {};
    int cnt[kMaxAdapters] = {};
    int gate[kMaxAdapters] = {};
    int distinct = 0;
    for (int b = 0; b < B; ++b) {
        if (!slots[b].applies) continue;
        int a = 0;
        for (; a < distinct; ++a) {
            if (idx[a] == slots[b].lora_idx) break;
        }
        if (a == distinct) {
            if (distinct >= kMaxAdapters) continue; // >8 adapters: keep the first 8
            idx[distinct] = slots[b].lora_idx;
            gate[distinct] = slots[b].gate_mask;
            ++distinct;
        }
        ++cnt[a];
    }
    out.distinct = distinct;
    if (distinct == 0) return out; // chosen_idx = 0 (Base)
    int keep = 0;
    for (int a = 1; a < distinct; ++a) {
        if (cnt[a] > cnt[keep] || (cnt[a] == cnt[keep] && idx[a] < idx[keep])) keep = a;
    }
    out.chosen_idx = idx[keep];
    const int keep_gate = gate[keep];
    for (int b = 0; b < B; ++b) {
        if (slots[b].lora_idx == out.chosen_idx) continue;       // own adapter == active
        const bool would_receive = ((keep_gate >> slots[b].phase) & 1u) != 0u;
        if (would_receive) {
            park[b] = 1u;
            out.park_any = true;
        }
    }
    return out;
}

} // namespace w110c
} // namespace nemochonk
} // namespace hf
