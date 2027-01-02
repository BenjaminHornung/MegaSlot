#pragma once

// Wave-143-C: Elastic-12 isolated-slot capacity theorem, Pro-VII V4 `B4HardRows` compaction unlock
// decisions and the W136-C full-occupancy early-stop contract -- all as PURE C++20.
//
// Zero CUDA/HIP dependencies, zero external deps (no <regex>, no json, no env reads), namespace
// hf::nemochonk::w143c only. The engine, the HIP kernel launchers and the CPU regression test
// (tests/test_w143_c_elastic12_v4compact_gdp_cpu.cpp) all read the SAME functions below, so the test
// cannot drift from production.
//
// ============================================================================================
// PILLAR 1 -- why "verify draft_k exceeds configured max_draft_k" was reachable (W142-A live catch)
// ============================================================================================
// W142-A Elastic-12 invariant [C]: NEFON_BATCH_MTP_K=K keeps M = B + sum_b(K_b) <= B*(K+1) <= 12
// while any INDIVIDUAL slot may hold K_b in {0..4}. K is therefore a BUDGET, not a per-slot cap.
// The isolated slot manager enforced `draft_k[b] <= cfg.max_draft_k` (a per-slot cap) and the engine
// latched `max_draft_k` twice: correctly in the ctor (`elastic12_ ? 4 : batch_mtp_max_k_`) and again,
// un-promoted, in init_pro7_dual_gpu_if_enabled() (`= batch_mtp_max_k_`, still == NEFON_BATCH_MTP_K
// because the Elastic-12 promotion to 3/4 happens ~50 lines LATER). With NEFON_PRO7_DUAL_GPU=1 +
// NEFON_PRO7_B4_MULTI_SLOT=1 the second configure() clobbered the first, so the first K=3/4 plan was
// rejected. derive_elastic12_caps() makes the mapping a single order-independent pure function of
// (B, K, packed-M cap, GDP draft cap); per_slot_max_draft_k is latched from the invariant, never from
// the mutable batch_mtp_max_k_.
//
// ============================================================================================
// PILLAR 2 -- Pro-VII remote MQA cannot run during a compacted m=2..k pass [C]
// ============================================================================================
// (1) A compacted pass is always dsa_read_only [C nemochonk_engine.cu:47686 fail-loud net].
// (2) b4_packet_will_use_pro7_route() returns false while b4_pair_compact_.active
//     [C include/nemochonk_engine.hpp:35367-35371 engine-side guard: "a compacted m=2..k pass
//      (M_hard rows) mirrors its FULL-M step ... Never let the smaller M flip the route here"].
// (3) The single remote batch RPC site is gated by `pro7_b4_multi_slot_active() &&
//     !v4_m2_reuse_topk_here` [C nemochonk_engine.cu:47988-47991], and a compacted pass always has
//     v4_m2_reuse_topk_here == true (otherwise the engine throws before any launch).
// (4) try_pro7_replay() requires d_batch_pkt == nullptr [C nemochonk_engine.cu:44425] -> never on the
//     B=4 packet path.
// => With the flag, a compacted pass degrades to exactly today's PROVEN local-XTX DSA configuration
//    (M_hard local rows, m=1 stashed top-K). No sidecar RPC is raced with a compacted packet.
//
// ============================================================================================
// PILLAR 3 -- W136-C full-occupancy kernel + d_early_stop (0-ULP)
// ============================================================================================
// The legacy M<=8 branch (bf16_gemv_pair_splitk_kernel) honours d_early_stop with a scalar
// MEGA_EARLY_EXIT_IF_STOPPED() at the very top: when the flag is set the kernel returns and stores
// NOTHING. The M>8 direct-small-N branch cannot express that, which is why wave-141 booked 220,880
// `b4_gdp_launch_collapse_fallbacks` (M=4/8 -> MTooSmall, M=12 -> EarlyStop). Opting the M=9..16
// full-occupancy kernel into the SAME top-of-kernel test is bit-identical for every live row
// (flag == 0 -> untouched arithmetic; flag != 0 -> identical "no store" semantics as the M<=8 path).

#include <algorithm>
#include <cstdint>

namespace hf::nemochonk::w143c {

// -------------------------------------------------------------------------------------------
// Constants mirrored from the two hard limits of the isolated slot manager
// (nemochonk_batch_mtp_slots.hpp: kMaxDraftK, kMaxSpecM).
// -------------------------------------------------------------------------------------------
inline constexpr int kMaxDraftK = 4;
inline constexpr int kMaxSpecM = 16;
inline constexpr int kMaxSlots = 8;
inline constexpr int kElastic12SpecM = 12;

// -------------------------------------------------------------------------------------------
// PILLAR 1: BatchMtpSlotStateManager::Config derivation
// -------------------------------------------------------------------------------------------
// Per-slot cap + budget + packed-M cap for the isolated slot manager. `per_slot_max_draft_k == 0`
// means "legacy: per-slot cap == max_draft_k, budget == B*max_draft_k, packed M == kMaxSpecM", which
// reproduces the pre-W143-C manager byte for byte.
struct Elastic12Caps {
    int max_draft_k = 0;            // NEFON_BATCH_MTP_K (per-slot budget parameter)
    int per_slot_max_draft_k = 0;   // hard per-slot cap; 0 => max_draft_k
    int max_total_drafts = 0;       // per-step draft budget; 0 => B*per_slot cap
    int max_packed_m = 0;           // packed row cap; 0 => kMaxSpecM
    bool elastic = false;           // true iff the W142-A asymmetric mapping was derived
    bool ok = true;                 // false => caller must fail closed to the legacy mapping
};

// Legacy (non-Elastic-12) mapping: identical to the pre-W143-C values.
constexpr Elastic12Caps legacy_caps(int batch_mtp_max_k) noexcept {
    Elastic12Caps c{};
    c.max_draft_k = std::clamp(batch_mtp_max_k, 0, kMaxDraftK);
    c.ok = batch_mtp_max_k >= 0 && batch_mtp_max_k <= kMaxDraftK;
    return c;
}

// Elastic-12 (W142-A) mapping. B slots, K draft budget per slot, `max_spec_m` packed-row cap the
// engine really allocated (batch_mtp_max_spec_m_), `gdp_drafts` the GDP delta slab depth
// (batch_gdp_delta_max_drafts_). Fails closed (ok == false) instead of guessing.
constexpr Elastic12Caps derive_elastic12_caps(int B, int K, int max_spec_m, int gdp_drafts) noexcept {
    Elastic12Caps c{};
    c.elastic = true;
    if (B < 1 || B > kMaxSlots || K < 1 || K > kMaxDraftK) {
        c.ok = false;
        return c;
    }
    const int spec_m = (max_spec_m > 0) ? std::min(max_spec_m, kMaxSpecM) : kMaxSpecM;
    const int budget = (gdp_drafts > 0) ? std::min(gdp_drafts, kMaxSpecM) : std::min(B * K, kMaxSpecM);
    c.max_draft_k = K;
    c.per_slot_max_draft_k = kMaxDraftK;   // W142-A: any single slot may hold K_b in {0..4}
    c.max_total_drafts = budget;
    c.max_packed_m = spec_m;
    // The step must be able to place the worst legal plan: B pending rows + the full draft budget.
    if (spec_m < B || B + budget > spec_m) {
        c.ok = false;
        return c;
    }
    c.ok = true;
    return c;
}

// One verify step under the caps above: M = B + sum(K_b), drafts = sum(K_b).
struct StepFit {
    bool ok = true;
    const char* reason = "ok";
    int total_drafts = 0;
    int packed_m = 0;
};

constexpr StepFit elastic12_step_fit(const int* slot_k, int B, const Elastic12Caps& caps) noexcept {
    StepFit f{};
    if (slot_k == nullptr || B < 1 || B > kMaxSlots) {
        f.ok = false;
        f.reason = "bad arguments";
        return f;
    }
    const int per_slot_cap =
        (caps.per_slot_max_draft_k > 0) ? std::min(caps.per_slot_max_draft_k, kMaxDraftK) : caps.max_draft_k;
    const int budget = (caps.max_total_drafts > 0) ? caps.max_total_drafts : std::min(B * per_slot_cap, kMaxSpecM);
    const int packed_cap = (caps.max_packed_m > 0) ? std::min(caps.max_packed_m, kMaxSpecM) : kMaxSpecM;
    // Exactly the manager's control flow: per-slot cap first, then the packed-row cap as each row of
    // that slot is placed, and the draft budget once the whole step is packed. Keeping this order is
    // what makes the reasons comparable to plan_verify_step() over random plans.
    int m = 0;
    int d = 0;
    for (int b = 0; b < B; ++b) {
        const int kb = slot_k[b];
        if (kb < 0 || kb > per_slot_cap) {
            f.ok = false;
            f.reason = "verify draft_k exceeds configured max_draft_k";
            return f;
        }
        for (int k = 0; k <= kb; ++k) {
            if (m >= packed_cap) {
                f.ok = false;
                f.reason = (packed_cap < kMaxSpecM) ? "packed M exceeds configured max_packed_m"
                                                    : "packed M exceeds MAX_BATCH_SPEC_M";
                return f;
            }
            ++m;
        }
        d += kb;
    }
    f.total_drafts = d;
    f.packed_m = m;
    if (d > budget) {
        f.ok = false;
        f.reason = "verify draft total exceeds per-step budget";
        return f;
    }
    return f;
}

// -------------------------------------------------------------------------------------------
// PILLAR 2: Pro-VII + V4 `B4HardRows` compaction unlock (NEFON_B4_V4_COMPACT_PRO7_UNLOCK)
// -------------------------------------------------------------------------------------------
// Gate inside b4_step_compaction_eligible(): before W143-C the Pro-VII multi-slot sidecar vetoed
// compaction unless NEFON_B4_LOCAL_TOPK_REUSE was ALSO flipped. The unlock lifts only that veto and
// re-establishes the exact invariant the veto was protecting (see the [C] proof above).
constexpr bool pro7_compact_gate(bool pro7_multi_slot_active, bool local_topk_reuse, bool unlock) noexcept {
    return !pro7_multi_slot_active || local_topk_reuse || unlock;
}

// The m=2..k top-K reuse opt-in. Legacy behaviour is preserved bit for bit; the unlock extends reuse
// to a compacted pass ONLY (never to a non-compacted Pro-VII pass, where the remote RPC may fire).
constexpr bool reuse_optin(bool local_topk_reuse, bool unlock, bool compact_pass_active) noexcept {
    return local_topk_reuse || (unlock && compact_pass_active);
}

// Soundness invariant: a compacted pass must be RPC-free (no Pro-VII route) AND must be reusing the
// m=1 stash (an indexer re-scan would clobber the W125-B control region).
constexpr bool compact_pro7_rpc_free(bool compact_pass_active, bool reuse_here, bool pro7_route) noexcept {
    return !compact_pass_active || (!pro7_route && reuse_here);
}

struct Pro7CompactInput {
    bool unlock = false;
    bool compact_pass_active = false;
    bool pro7_multi_slot_active = false;
    bool local_topk_reuse = false;
    bool reuse_here = false;
    bool pro7_route = false;
};

struct Pro7CompactDecision {
    bool reuse_effective = false;   // value the run_mixer reuse expression must use
    bool compact_gate_ok = true;    // b4_step_compaction_eligible() Pro-VII gate
    bool rpc_free = true;           // compacted pass cannot reach the Pro-VII RPC
    bool sound = true;              // all of the above
};

constexpr Pro7CompactDecision decide_pro7_compact(const Pro7CompactInput& in) noexcept {
    Pro7CompactDecision d{};
    d.reuse_effective = reuse_optin(in.local_topk_reuse, in.unlock, in.compact_pass_active);
    d.compact_gate_ok = pro7_compact_gate(in.pro7_multi_slot_active, in.local_topk_reuse, in.unlock);
    d.rpc_free = compact_pro7_rpc_free(in.compact_pass_active, in.reuse_here, in.pro7_route);
    d.sound = d.compact_gate_ok && d.rpc_free;
    return d;
}

// -------------------------------------------------------------------------------------------
// PILLAR 3: W136-C early-stop contract (NEFON_B4_GDP_FULLOCC_EARLY_STOP)
// -------------------------------------------------------------------------------------------
// Masked-store semantics: the opt-in kernel is launched with d_early_stop; a live (flag == 0) pass
// computes and stores exactly like the 9-arg kernel, a stopped (flag != 0) pass stores nothing --
// identical to MEGA_EARLY_EXIT_IF_STOPPED() in every other decode kernel.
struct EarlyStopContract {
    bool dispatch_fullocc = false;  // route [2] decay+beta to the full-occupancy kernel
    bool masked_store = false;      // kernel must be launched with d_early_stop
    bool legacy_null_only = false;  // M>8 legacy dispatcher: unchanged, still requires nullptr
};

constexpr EarlyStopContract early_stop_contract(bool eligible_without_early_stop, bool d_early_stop_nonnull,
                                               bool early_stop_flag_on) noexcept {
    EarlyStopContract c{};
    c.dispatch_fullocc = eligible_without_early_stop && (!d_early_stop_nonnull || early_stop_flag_on);
    c.masked_store = c.dispatch_fullocc && d_early_stop_nonnull;
    c.legacy_null_only = !c.dispatch_fullocc;
    return c;
}

} // namespace hf::nemochonk::w143c
