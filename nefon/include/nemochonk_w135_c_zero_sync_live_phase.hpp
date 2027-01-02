#pragma once

#include <cstdint>
#include <type_traits>

#include "nemochonk_w132_a_per_row_lora.hpp"          // RuntimeLoRASlotDesc (per-slot desc), resolve_row (parity oracle)
#include "nemochonk_w134_c_zero_sync_draft_verify.hpp"  // clamp_n_emit, resolve_effective_dk, kMaxDraftK

// Wave-135-C: Full-Live Zero-Sync (NEFON_B4_ZERO_SYNC_LIVE_PHASE_SPLICE, default "0").
//
// Wave-134-C made the B=4 Draft host sync skippable on a fixed-layout step, but had to fail closed on the
// live :4481 production config because three tiny per-row inputs of forward_batch_verify were still
// computed on the HOST from the synced draft ids:
//
//   (1) decensor think-state  -> BatchDecodePacket::decensor_mode_s[r]        (has_decensor_loaded())
//   (2) per-row LoRA phase    -> BatchDecodePacket::lora_phase[r], row_tables[r] (per_row / runtime LoRA)
//   (3) b4_splice::Round::select overwrites result.draft_k / draft_ids on the host (NEFON_B4_SPECSPLICE_K4)
//
// All three depend ONLY on (a) per-slot state that is known before the draft (batch_slot_decensor_think_,
// batch_slot_phase_, slot_loras_, the pending token, the marker ids, the CPU-side splice suffix) plus
// (b) the draft ids themselves -- which the 1x32 pack kernel already reads straight from the device
// BatchMtpDraftCtrl. So this wave moves them INTO w134c_pack_verify_draft_pkt_kernel:
//
//   decensor_mode_s[r] = in_think ? s_true : s_false       (s_* precomputed by the host, no device math)
//   lora_phase[r]      = phase_step(...)                   (verbatim port of the host loop)
//   row_tables[r]      = pred ? tables[lora_idx] : nullptr (verbatim w132a::resolve_row predicate)
//   draft rows         = splice ids when select() would have merged them, else MTP ids
//
// and after the single remaining (Verify) sync the host REPLAYS the same step functions over the synced
// ids to rebuild row_phase_post / row_decensor_think_post exactly as legacy did, so the committed
// batch_slot_phase_ / batch_slot_decensor_think_ state transition is bit-identical.
//
// Graph-key safety [C]: BatchVerifyGraphKey::lora_active = lora_batch_active_ is the ONLY host-visible
// quantity in this path that depends on the draft ids. It is deterministic (draft-id independent) iff
// per_row_active_ (always true) or active_runtime_lora_idx_ == 0 (always false) or the adapter gate is
// LoRAPhaseGate::All (mask & 0x7 != 0 for any row). A single adapter gated to ThinkOnly / AnswerOnly
// would make it depend on the unsynced draft rows, so that corner stays INELIGIBLE (fail-closed, legacy
// 2-sync path). lora_batch_phase_mask_ is write-only (never read) and is recomputed post-sync for parity.
//
// This header is pure C++20 and is instantiated three ways: by the HIP kernel (device), by the engine
// host path (post-Verify-sync replay), and by the CPU unit test (oracle). ONE implementation.

#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__) || defined(__HIP__) || \
    defined(__HIP_DEVICE_COMPILE__) || defined(__HCC__)
#define W135C_HD __host__ __device__
#else
#define W135C_HD
#endif

namespace hf::nemochonk::w135c {

inline constexpr const char* kEnvName = "NEFON_B4_ZERO_SYNC_LIVE_PHASE_SPLICE";
inline constexpr int kMaxSlots = 8;  // == kBatchMtpMaxSlots == NemoChonkEngine::MAX_BATCH_SLOTS

// Determinism of lora_batch_active_ with respect to the (unsynced) draft ids.
enum class LoraBatchActive : int {
    AlwaysTrue = 0,   // per_row_active_
    AlwaysFalse = 1,  // no active slot-2 adapter (active_runtime_lora_idx_ == 0)
    GateAllTrue = 2,  // single adapter, LoRAPhaseGate::All -> mask & 0x7 != 0 for any row
    Ambiguous = 3,    // single adapter gated ThinkOnly / AnswerOnly -> depends on draft rows
    // Wave-136-E: root row (pending token, known on host before draft sync) already satisfies the
    // gated phase, so lora_batch_active_ is guaranteed true regardless of draft tokens (the host
    // loop ORs all rows including row 0). Deterministic-true; bit-identical to legacy.
    RootRowGuaranteedActive = 4,
};

[[nodiscard]] inline const char* lora_batch_active_name(LoraBatchActive d) noexcept {
    switch (d) {
        case LoraBatchActive::AlwaysTrue: return "always_true";
        case LoraBatchActive::AlwaysFalse: return "always_false";
        case LoraBatchActive::GateAllTrue: return "gate_all_true";
        case LoraBatchActive::Ambiguous: return "ambiguous";
        case LoraBatchActive::RootRowGuaranteedActive: return "root_row_guaranteed_active";
    }
    return "unknown";
}

// `phase_gate` is the active adapter's LoRAPhaseGate (0 = All, 1 = ThinkOnly, 2 = AnswerOnly).
[[nodiscard]] constexpr LoraBatchActive classify_lora_batch_active(
    bool phase_tracking, bool per_row_active, bool slot2_active, int phase_gate) noexcept {
    if (!phase_tracking) return LoraBatchActive::AlwaysFalse;  // else-branch: lora_batch_active_ = false
    if (per_row_active) return LoraBatchActive::AlwaysTrue;
    if (!slot2_active) return LoraBatchActive::AlwaysFalse;
    return phase_gate == 0 ? LoraBatchActive::GateAllTrue : LoraBatchActive::Ambiguous;
}

[[nodiscard]] constexpr bool lora_batch_active_is_ambiguous(LoraBatchActive d) noexcept {
    return d == LoraBatchActive::Ambiguous;
}

[[nodiscard]] constexpr bool lora_batch_active_deterministic_value(LoraBatchActive d) noexcept {
    // Only meaningful when !lora_batch_active_is_ambiguous(d).
    return d == LoraBatchActive::AlwaysTrue || d == LoraBatchActive::GateAllTrue ||
           d == LoraBatchActive::RootRowGuaranteedActive;
}

// Refine an Ambiguous classification with root-row evidence. Only the Ambiguous case
// (single adapter, gated ThinkOnly/AnswerOnly) can be lifted; deterministic cases pass through.
[[nodiscard]] constexpr LoraBatchActive classify_lora_batch_active_with_root(
    bool phase_tracking, bool per_row_active, bool slot2_active, int phase_gate,
    bool root_row_guaranteed_active) noexcept {
    const LoraBatchActive base = classify_lora_batch_active(phase_tracking, per_row_active, slot2_active, phase_gate);
    if (base == LoraBatchActive::Ambiguous && root_row_guaranteed_active) {
        return LoraBatchActive::RootRowGuaranteedActive;
    }
    return base;
}

// ---- marker-driven per-row state transitions -----------------------------------------------------
// Verbatim ports of the two host loops in NemoChonkEngine::forward_batch_verify. Every marker id is a
// token id or -1 (absent); `tid` is a sanitized token id in [0, vocab).

struct Markers {
    int64_t think_open = -1;
    int64_t think_close = -1;
    int64_t inst_open = -1;
    int64_t inst_close = -1;
    int64_t tool_calls = -1;
    int64_t phase_eos = -1;
    bool answer_skip_tool_calls = false;
    bool expect_think = false;
};

// `if (has_decensor_loaded())` loop: think_open -> true, think_close -> false, else carry.
W135C_HD inline bool think_step(bool in_think, int64_t tid, const Markers& m) noexcept {
    if (m.think_open >= 0 && tid == m.think_open) return true;
    if (m.think_close >= 0 && tid == m.think_close) return false;
    return in_think;
}

// `(per_row_active_ || has_effective_runtime_lora()) && ...` loop (if / else-if chain, early returns).
W135C_HD inline uint8_t phase_step(uint8_t ph, int64_t tid, const Markers& m) noexcept {
    const bool has_chat_markers = (m.inst_open >= 0 && m.inst_close >= 0);
    if (m.think_open >= 0 && tid == m.think_open) return 1u;
    if (m.think_close >= 0 && tid == m.think_close) return 2u;
    if (m.answer_skip_tool_calls && m.tool_calls >= 0 && tid == m.tool_calls) return 0u;
    if (has_chat_markers) {
        if (tid == m.inst_open || (m.phase_eos >= 0 && tid == m.phase_eos)) return 0u;
        if (tid == m.inst_close) return m.expect_think ? 0u : 2u;
    }
    return ph;
}

// True when stepping the root (pending) token from phase0 yields a phase that satisfies
// `phase_gate` (1=ThinkOnly -> phase 1, 2=AnswerOnly -> phase 2). Wave-136-E Case A:
// if ANY slot's root row already satisfies the gate, lora_batch_active_ is guaranteed
// true regardless of draft tokens (the host loop ORs all rows including row 0).
W135C_HD inline bool root_row_satisfies_phase_gate(
    uint8_t phase0, int64_t pending, const Markers& m, int phase_gate) noexcept {
    const uint8_t ph = phase_step(phase0, pending, m);
    if (phase_gate == 1) return ph == 1u;
    if (phase_gate == 2) return ph == 2u;
    return false;  // gate 0 (All) is never Ambiguous; unknown gates fail closed
}

// row_tables[r] predicate: (w132a::resolve_row(desc, phase, gate, tables) != nullptr) with
// tables[desc.lora_idx] == `table` (the host resolves that single pointer per slot before the launch).
W135C_HD inline const void* resolve_row_table(
    w132a::RuntimeLoRASlotDesc desc, uint8_t phase, uint32_t gate, const void* table) noexcept {
    return (desc.enabled && desc.rank && desc.lora_idx && (!gate || phase == gate)) ? table : nullptr;
}

// ---- SpecSplice merge ---------------------------------------------------------------------------
// Verbatim port of b4_splice::Round::select for the branch that called mtp() (skip == false -- the only
// branch in which a zero-sync draft step can exist; skip == true never calls draft_mtp_batch). Legacy
// mutates suffix.draft_k[b] to the merged count (0 when the splice lost); the same value is produced here
// as k_final[b] and published post-sync for the caller's stats. `dc` is duck-typed on BatchMtpDraftCtrl.

struct SpliceOverride {
    bool valid = false;        // published by the caller for THIS draft step
    int B = 0;                 // slots published (== draft B)
    int budget = 0;            // eng.b4_splice_budget(B)
    bool keep_shape = false;   // eng.b4_specdepth_enabled()
    int32_t slot_ids[kMaxSlots] = {};
    int32_t suffix_k[kMaxSlots] = {};        // raw CPU lookup counts (pre-merge)
    int32_t suffix_ids[kMaxSlots][4] = {};   // raw CPU lookup ids
};

// Per-slot decision of select() given the running `budget` (advanced exactly as legacy does on a win).
W135C_HD inline int splice_decide(const SpliceOverride& sp, int b, int old, int& budget) noexcept {
    int k = sp.suffix_k[b];
    const int spare = sp.keep_shape ? 0 : (budget > 0 ? budget : 0);
    const int cap = old + spare;
    if (k > cap) k = cap;
    if (k < 2 || (sp.keep_shape && k != old) || budget < 0) return 0;
    budget += old - k;
    return k;
}

template <class Ctrl>
W135C_HD inline int clamp_slot_n_emit(const Ctrl& dc, int b) noexcept {
    return w134c::clamp_n_emit(dc.n_emit[b], dc.want_k[b]);
}

// Host / oracle form: all slots at once.
template <class Ctrl>
W135C_HD inline void resolve_splice_merge(const Ctrl& dc, const SpliceOverride& sp, int32_t* k_final) noexcept {
    int budget = sp.budget;
    for (int b = 0; b < sp.B; ++b) budget -= clamp_slot_n_emit(dc, b);
    for (int b = 0; b < sp.B; ++b) k_final[b] = splice_decide(sp, b, clamp_slot_n_emit(dc, b), budget);
}

// Device form: only slot `b`'s decision, by replaying the budget prefix of slots 0..b-1 (scalar loads from
// the ctrl; no local array, no smem, no __syncthreads -- the 1x32 kernel stays 0 B private segment).
template <class Ctrl>
W135C_HD inline int resolve_splice_merge_slot(const Ctrl& dc, const SpliceOverride& sp, int b) noexcept {
    int budget = sp.budget;
    for (int i = 0; i < sp.B; ++i) budget -= clamp_slot_n_emit(dc, i);
    for (int i = 0; i < b; ++i) (void)splice_decide(sp, i, clamp_slot_n_emit(dc, i), budget);
    return splice_decide(sp, b, clamp_slot_n_emit(dc, b), budget);
}

// ---- per-slot context published by the host before the launch ------------------------------------

struct SlotCtx {
    int64_t pending = 0;  // sanitized pending token (row 0), host rule: out-of-vocab -> 0
    uint8_t phase0 = 0;   // batch_slot_phase_[slot]
    bool think0 = false;  // batch_slot_decensor_think_[slot]
    w132a::RuntimeLoRASlotDesc desc{};  // slot_loras_[slot]
    uint32_t gate = 0;                  // runtime_lora_phase_gates_[desc.lora_idx - 1] (0 when lora_idx == 0)
    const void* table = nullptr;        // d_slot2_tables_[desc.lora_idx] (nullptr when lora_idx == 0)
};

struct LivePhaseArgs {
    bool do_decensor = false;  // has_decensor_loaded()
    bool do_phase = false;     // the LoRA host loop ran (per_row_active_ || has_effective_runtime_lora()) && buffers
    bool per_row = false;      // per_row_active_ -> write row_tables[r]
    bool splice = false;       // apply SpliceOverride
    float dec_s_false = 0.0f;  // decensor_gpu_.effective_mode_strength(false, cfg) (host-evaluated)
    float dec_s_true = 0.0f;   // decensor_gpu_.effective_mode_strength(true,  cfg) (host-evaluated)
    Markers m{};
    SlotCtx slot[kMaxSlots]{};
    SpliceOverride sp{};
};

// ---- one slot of the fixed-layout packet --------------------------------------------------------

// Packet view duck-typed on the BatchDecodePacket arrays the kernel touches.
template <class Pkt, class Ctrl>
W135C_HD inline void pack_verify_draft_slot_live(
    Pkt& pkt, const Ctrl& dc, int b, int K, int vocab, const LivePhaseArgs& a,
    int k_sp /* resolve_splice_merge_slot() when a.splice, else 0 */) noexcept
{
    if (pkt.slot_dk[b] <= 0) return;  // host mask is authoritative (cg_ass / stop-guard): accept nothing
    if (K < 1 || K > w134c::kMaxDraftK || dc.want_k[b] != K || dc.slot_ids[b] != pkt.slot_ids[b]) {
        pkt.slot_dk[b] = 0;  // fail-closed: stale / mismatched ctrl never proposes drafts
        return;
    }
    const int ro = pkt.row_off[b];

    // Effective draft ids: splice ids when select() merged them (k_sp in [2, K]), else MTP ids. The
    // eligibility guarantees suffix_k <= K, hence k_sp <= K; the range check below is a defensive fail-closed.
    int32_t ids[w134c::kMaxDraftK];
    int dk_eff = 0;
    if (k_sp >= 2 && k_sp <= K) {
        for (int j = 0; j < k_sp; ++j) ids[j] = a.sp.suffix_ids[b][j];
        dk_eff = w134c::resolve_effective_dk(ids, k_sp, K, vocab);
    } else {
        for (int j = 0; j < K; ++j) ids[j] = dc.out_draft_ids[b][j];
        dk_eff = w134c::resolve_effective_dk(ids, dc.n_emit[b], K, vocab);
    }

    const SlotCtx& s = a.slot[b];
    bool in_think = s.think0;
    uint8_t ph = s.phase0;
    for (int j = 0; j < dk_eff; ++j) {
        pkt.token_ids[ro + j + 1] = ids[j];
        pkt.verify_draft_ids[ro + j] = ids[j];
    }
    // Live rows 0..dk_eff: row 0 is the pending token, row j+1 is draft j. Dead rows (> dk_eff) keep the
    // host's placeholder-derived values; they are never consulted by accept / sampler / commit.
    for (int k = 0; k <= dk_eff; ++k) {
        const int64_t tid = (k == 0) ? s.pending : static_cast<int64_t>(ids[k - 1]);
        if (a.do_decensor) {
            in_think = think_step(in_think, tid, a.m);
            pkt.decensor_mode_s[ro + k] = in_think ? a.dec_s_true : a.dec_s_false;
        }
        if (a.do_phase) {
            ph = phase_step(ph, tid, a.m);
            pkt.lora_phase[ro + k] = ph;
            if (a.per_row) {
                // Cast to the packet's own row-table element type (BatchDecodePacket::row_tables holds
                // hf::nemochonk::RuntimeLoRASlotDesc*, the desc itself is w132a::RuntimeLoRASlotDesc).
                using RowTablePtr = std::remove_reference_t<decltype(pkt.row_tables[0])>;
                pkt.row_tables[ro + k] = static_cast<RowTablePtr>(resolve_row_table(s.desc, ph, s.gate, s.table));
            }
        }
    }
    pkt.slot_dk[b] = dk_eff;
}

// ---- host post-Verify-sync replay ---------------------------------------------------------------
// Rebuilds the per-row think / phase arrays of one slot from the effective ids exactly as the legacy host
// loop did (row 0 = pending, row j+1 = ids[j]), for rows 0..n_rows. `Fn` is called per row as
// fn(k, in_think_after_row_k, phase_after_row_k). The host uses it to overwrite row_*_post, the packet
// mirror and lora_batch_phase_mask_ before the commit loop reads row_*_post[ro + acc].
template <class Fn>
inline void replay_slot_rows(
    uint8_t phase0, bool think0, int64_t pending, const int32_t* ids, int n_rows,
    const Markers& m, bool do_decensor, bool do_phase, Fn&& fn) noexcept
{
    bool in_think = think0;
    uint8_t ph = phase0;
    for (int k = 0; k <= n_rows; ++k) {
        const int64_t tid = (k == 0) ? pending : static_cast<int64_t>(ids[k - 1]);
        if (do_decensor) in_think = think_step(in_think, tid, m);
        if (do_phase) ph = phase_step(ph, tid, m);
        fn(k, in_think, ph);
    }
}

struct Telemetry {
    bool enabled = false;
    uint64_t steps = 0;               // zero-sync steps taken with the live-phase path armed
    uint64_t splice_merged_slots = 0; // slots (cumulative) whose splice override was merged on a zero-sync step
};

} // namespace hf::nemochonk::w135c
