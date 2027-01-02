#pragma once

#include <cstdint>

// Wave-134-C: Zero-Sync B=4 Verify<->Draft device packet (NEFON_B4_ZERO_SYNC_DRAFT_VERIFY, default "0").
//
// Legacy (flag 0, bit-identical): every B=4 MTP step pays TWO host syncs on stream_:
//   (1) Draft sync  draft_mtp_batch      : cudaStreamSynchronize(stream_) right after the D2H of
//                                          BatchMtpDraftCtrl, only so the host can copy n_emit /
//                                          out_draft_ids / out_draft_probs into BatchMtpDraftResult.
//   (2) Verify sync forward_batch_verify : cudaStreamSynchronize(stream_) after the verify results.
//
// Flag 1 (opt-in): on an ELIGIBLE step the Draft sync is skipped. The ctrl D2H stays queued on
// stream_ and lands before the Verify sync (stream order), so the host reads the very same bytes
// after the single remaining sync. forward_batch_verify receives draft_ids == draft_k == nullptr,
// builds a FIXED-layout packet (slot_dk[b] = K, row_off[b] = b*(K+1), M = B*(K+1)), uploads it,
// and a 1-block kernel patches the draft rows straight from the device ctrl:
//   token_ids[ro+j+1] = verify_draft_ids[ro+j] = dc.out_draft_ids[b][j]   for j < dk_eff
//   slot_dk[b] = dk_eff = clamp(n_emit[b], 0, K) with the first out-of-vocab id truncating the tail
// batch_compute_accept_counts_kernel loops `while (acc < slot_dk[b])`, so rows >= dk_eff are never
// consulted and the device accept count equals the legacy count for the same target logits.
//
// TVD=0 argument (greedy): row ro+j (j <= dk_eff) is computed from the same input token as in
// legacy (pending token, then the draft chain dc.out_draft_ids[b][0..dk_eff-1]), hence the same
// target logits/argmax; the accept kernel compares argmax[ro+acc] against token_ids[ro+acc+1]
// for acc < dk_eff, which is exactly the legacy compare `t == draft_ids[b][k]` the host re-runs
// after the Verify sync against the synced hc.out_draft_ids. Sampled (T>0): the sampler's
// per-row `accepted` flag is computed against verify_draft_ids[ro+j], same per-row ids.
//
// Fail-closed: a host mask (packet slot_dk[b] <= 0: cg_ass marginal-utility mask or stop-guard
// without GPU buffer) is authoritative and left untouched; a ctrl/packet disagreement on want_k
// or slot_ids forces slot_dk[b] = 0 (accept nothing). Ineligible steps take the legacy 2-sync path.
//
// This header is pure C++20 and is instantiated three ways: by the HIP kernel (device), by the
// engine host path (post-Verify-sync), and by the CPU unit test (oracle). ONE implementation.

#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__) || defined(__HIP__) || \
    defined(__HIP_DEVICE_COMPILE__) || defined(__HCC__)
#define W134C_HD __host__ __device__
#else
#define W134C_HD
#endif

namespace hf::nemochonk::w134c {

inline constexpr const char* kEnvName = "NEFON_B4_ZERO_SYNC_DRAFT_VERIFY";
inline constexpr int kMaxDraftK = 4;        // BatchMtpDraftCtrl::out_draft_ids[b][4]
inline constexpr int kInvalidDraftId = -1;  // BatchDecodePacket::verify_draft_ids sentinel
inline constexpr int kHardMaxSpecM = 16;    // NemoChonkEngine::MAX_BATCH_SPEC_M

// n_emit clamped to [0, min(want_k, 4)] -- the draft_mtp_batch legacy clamp (res.draft_k rule).
W134C_HD inline int clamp_n_emit(int n_emit, int want_k) noexcept {
    int hi = want_k < kMaxDraftK ? want_k : kMaxDraftK;
    if (hi < 0) hi = 0;
    if (n_emit < 0) return 0;
    return n_emit > hi ? hi : n_emit;
}

// Effective draft count of one slot: clamped n_emit, then truncated at the first out-of-vocab id
// ("drop an invalid draft tail", legacy forward_batch_verify). `ids_b` is the slot's row of 4 ids.
W134C_HD inline int resolve_effective_dk(const int32_t* ids_b, int n_emit, int want_k, int vocab) noexcept {
    const int n = clamp_n_emit(n_emit, want_k);
    for (int j = 0; j < n; ++j) {
        const int32_t id = ids_b[j];
        if (id < 0 || id >= vocab) return j;
    }
    return n;
}

// Patch one slot of the fixed-layout device packet from the device draft ctrl.
// `dc` is duck-typed on BatchMtpDraftCtrl (n_emit, want_k, slot_ids, out_draft_ids[b][4]).
template <class Ctrl>
W134C_HD inline void pack_verify_draft_slot(
    const Ctrl& dc,
    int b,
    int K,
    int vocab,
    int32_t* token_ids,            // [MAX_BATCH_SPEC_M] rows
    int32_t* verify_draft_ids,     // [MAX_BATCH_SPEC_M] rows
    const int32_t* row_off,        // [slots]
    int32_t* slot_dk,              // [slots] in: host K (or 0 = masked); out: dk_eff
    const int32_t* slot_ids) noexcept     // [slots]
{
    if (slot_dk[b] <= 0) return;  // host mask is authoritative: accept nothing on this slot
    if (K < 1 || K > kMaxDraftK || dc.want_k[b] != K || dc.slot_ids[b] != slot_ids[b]) {
        slot_dk[b] = 0;  // fail-closed: stale / mismatched ctrl never proposes drafts
        return;
    }
    const int ro = row_off[b];
    const int dk_eff = resolve_effective_dk(dc.out_draft_ids[b], dc.n_emit[b], K, vocab);
    for (int j = 0; j < dk_eff; ++j) {
        const int32_t id = dc.out_draft_ids[b][j];
        token_ids[ro + j + 1] = id;
        verify_draft_ids[ro + j] = id;
    }
    slot_dk[b] = dk_eff;
}

// ---- eligibility ---------------------------------------------------------------------------------
enum class Ineligible : int {
    Ok = 0,
    FlagOff,
    NotGraphPath,
    NoDraftCtrl,
    KOutOfRange,
    NonUniformWantK,
    MCapacity,
    DraftsCapacity,
    SlotDone,
    DecensorLoaded,
    PerRowLoraPhase,
    W49aHotTier,
    HostSpliceEnabled,
    // Wave-135-C (NEFON_B4_ZERO_SYNC_LIVE_PHASE_SPLICE): the only per-row-LoRA corner the on-device phase
    // pack cannot make draft-id independent -- a single slot-2 adapter gated ThinkOnly / AnswerOnly makes
    // lora_batch_active_ (a BatchVerifyGraphKey field) depend on the unsynced draft rows. Default false
    // (= W134-C never sets it, bit-identical).
    LoraBatchActiveAmbiguous,
};
inline constexpr int kIneligibleCount = static_cast<int>(Ineligible::LoraBatchActiveAmbiguous) + 1;

[[nodiscard]] inline const char* ineligible_name(Ineligible r) noexcept {
    switch (r) {
        case Ineligible::Ok: return "ok";
        case Ineligible::FlagOff: return "flag_off";
        case Ineligible::NotGraphPath: return "not_graph_path";
        case Ineligible::NoDraftCtrl: return "no_draft_ctrl";
        case Ineligible::KOutOfRange: return "k_out_of_range";
        case Ineligible::NonUniformWantK: return "non_uniform_want_k";
        case Ineligible::MCapacity: return "m_capacity";
        case Ineligible::DraftsCapacity: return "drafts_capacity";
        case Ineligible::SlotDone: return "slot_done";
        case Ineligible::DecensorLoaded: return "decensor_loaded";
        case Ineligible::PerRowLoraPhase: return "per_row_lora_phase";
        case Ineligible::W49aHotTier: return "w49a_hot_tier";
        case Ineligible::HostSpliceEnabled: return "host_splice_enabled";
        case Ineligible::LoraBatchActiveAmbiguous: return "lora_batch_active_ambiguous";
    }
    return "unknown";
}

struct EligibilityInput {
    bool flag_enabled = false;
    bool graph_draft_path = false;    // draft_mtp_batch took the can_graph (captured chain) branch
    bool has_draft_ctrl = false;      // d_batch_mtp_ctrl_ && h_batch_mtp_ctrl_
    bool dev_emb = true;              // d_tok_emb_mapped_ && !tok_emb_wide_ (no host embedding lookup)
    int B = 0;
    int chain_k = 0;                  // max_b want_k[b]
    const int32_t* want_k = nullptr;  // [B]
    int batch_mtp_max_k = 0;          // engine batch_mtp_max_k_
    int max_spec_m = 0;               // engine batch_mtp_max_spec_m_
    int max_chunk = 0;                // engine max_chunk_
    int drafts_cap = 0;               // engine batch_gdp_delta_max_drafts_
    bool drafts_cap_applies = false;  // ragged_k4_ || cfg_.num_gdp_layers > 0
    bool all_slots_live = true;       // no slot_done[b] (eos_skip / base_wk<=0 rows keep a nonzero want_k)
    // Host consumers of draft token ids inside forward_batch_verify that feed the forward pass:
    // decensor think-state rows (39203-39216) and per-row LoRA phase rows (39227-39260) scan the
    // HOST row_tok_hist; without the synced ids they would compute wrong per-row forward modes.
    bool decensor_loaded = false;     // has_decensor_loaded()
    bool per_row_phase_lora = false;  // per_row_active_ || has_effective_runtime_lora()
    // ensure_w49a_batch_slot_capacity(needed_end = suffix+1+K) may spill / change the physical
    // stride in the W49A hot tier; the upper bound K must not drive that side effect.
    bool w49a_hot_active = false;     // w49a_batch_hot_active()
    // b4_splice::Round::select reads result.draft_k and overwrites result.draft_ids on the host.
    bool host_splice_enabled = false; // NEFON_B4_SPECSPLICE_K4=1
    // Wave-135-C: true only for the non-deterministic lora_batch_active_ corner (see w135c::classify_lora_batch_active).
    bool lora_batch_active_ambiguous = false;
    // Wave-137-D Fix 2 (NEFON_B4_ZERO_SYNC_RAGGED_WANT_K): allow non-uniform per-slot want_k.
    bool ragged_want_k = false;
};

struct EligibilityDecision {
    bool eligible = false;
    Ineligible reason = Ineligible::FlagOff;
    int B = 0;
    int K = 0;
    int M = 0;  // fixed layout M = B*(K+1)
};

[[nodiscard]] inline EligibilityDecision evaluate_eligibility(const EligibilityInput& in) noexcept {
    EligibilityDecision d;
    d.B = in.B;
    d.K = in.chain_k;
    d.reason = Ineligible::FlagOff;
    d.eligible = false;
    if (!in.flag_enabled) return d;
    d.reason = Ineligible::NotGraphPath;
    if (!in.graph_draft_path) return d;
    d.reason = Ineligible::NoDraftCtrl;
    if (!in.has_draft_ctrl || !in.dev_emb) return d;
    d.reason = Ineligible::KOutOfRange;
    if (in.B < 1 || in.want_k == nullptr || in.chain_k < 0 || in.chain_k > kMaxDraftK ||
        in.chain_k > in.batch_mtp_max_k) {
        return d;
    }
    // Validate per-slot want_k and compute M / total drafts (W137-D Fix 2: ragged want_k).
    int M = 0;
    int total_drafts = 0;
    bool non_uniform = false;
    for (int b = 0; b < in.B; ++b) {
        const int wk = in.want_k[b];
        if (wk < 0 || wk > kMaxDraftK || wk > in.batch_mtp_max_k) return d; // KOutOfRange
        if (wk > in.chain_k) return d; // inconsistent max
        if (wk != in.chain_k) non_uniform = true;
        M += (1 + wk);
        total_drafts += wk;
    }
    d.M = M;
    if (!in.ragged_want_k) {
        if (in.chain_k < 1) return d;  // uniform mode requires K >= 1 (legacy)
        d.reason = Ineligible::NonUniformWantK;
        if (non_uniform) return d;
        d.M = in.B * (in.chain_k + 1); // uniform layout
    } else {
        // W137-D Fix 2: non-uniform want_k allowed (ragged layout).
        d.reason = Ineligible::KOutOfRange;
        if (in.chain_k < 0) return d;
    }
    d.reason = Ineligible::MCapacity;
    if (d.M < 0 || d.M > in.max_spec_m || d.M > kHardMaxSpecM || d.M > in.max_chunk) return d;
    d.reason = Ineligible::DraftsCapacity;
    if (in.drafts_cap_applies && (in.chain_k > in.drafts_cap || total_drafts > in.drafts_cap)) return d;
    d.reason = Ineligible::SlotDone;
    if (!in.all_slots_live) return d;
    d.reason = Ineligible::DecensorLoaded;
    if (in.decensor_loaded) return d;
    d.reason = Ineligible::PerRowLoraPhase;
    if (in.per_row_phase_lora) return d;
    d.reason = Ineligible::LoraBatchActiveAmbiguous;
    if (in.lora_batch_active_ambiguous) return d;
    d.reason = Ineligible::W49aHotTier;
    if (in.w49a_hot_active) return d;
    d.reason = Ineligible::HostSpliceEnabled;
    if (in.host_splice_enabled) return d;
    d.eligible = true;
    d.reason = Ineligible::Ok;
    return d;
}

// Fixed-layout row offset of slot b.
[[nodiscard]] inline int fixed_row_off(int b, int K) noexcept { return b * (K + 1); }

struct Telemetry {
    bool enabled = false;
    uint64_t steps = 0;        // steps that took the zero-sync path (one Draft sync skipped each)
    uint64_t fallbacks = 0;    // flag ON but ineligible -> legacy 2-sync path
    uint64_t syncs_saved = 0;  // == steps (kept as a separate counter for the /api/stats contract)
    // Wave-136-E: per-reason fallback histogram (indexed by Ineligible). 0 B VRAM.
    uint64_t reject_counts[kIneligibleCount] = {};
};

} // namespace hf::nemochonk::w134c
