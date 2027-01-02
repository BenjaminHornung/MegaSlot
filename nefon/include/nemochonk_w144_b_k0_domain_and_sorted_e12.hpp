#pragma once
//
// Wave-144-B: N91-Inv30B fail-closed domain/runlen K=0 MTP gate, N92-H9B acceptance-gated hybrid
// fill, and N94-H23B canonical sorted B=4 Elastic-12 graph keys. Both runtime flags default "0".
//
// WHY THIS IS TVD=0 BY CONSTRUCTION
//   Every function here is a *gate* (refuse a bypass) or a *selector* (which EXISTING draft source
//   fills a slot). Nothing touches the target model, the sampler or the verify math: a V-Cache
//   draft and an MTP draft both go through the unchanged exact verify, so a wrong choice costs
//   verify rows and nothing else. Canonical sorting only relabels a graph key by slot
//   permutation; it never changes which token ids are drafted for which slot. 0 B GPU VRAM.
//
// Pure C++20 header, zero external dependencies (no CUDA/HIP/torch/engine/tokenizer headers),
// no <regex>, and it never declares anything in the top-level `nemochonk` namespace.

#include <algorithm>
#include <array>
#include <cstdint>
#include <string_view>

namespace hf::nemochonk::w144b {

inline constexpr const char* kEnvAcceptGatedHybrid = "NEFON_B4_VCACHE_ACCEPT_GATED_HYBRID";
inline constexpr const char* kEnvElastic12CanonicalSort = "NEFON_B4_ELASTIC12_CANONICAL_SORT";

// Elastic-12 shape constants. Mirrored from w142a / w143a on purpose so this header has no internal
// dependency and can be static_asserted and unit-tested on its own (drift is caught by the test).
inline constexpr int kE12Slots = 4;
inline constexpr int kE12MaxK = 4;
inline constexpr int kE12M = 12;

// ==========================================================================================
// Pillar 1 - N91-Inv30B: fail-closed domain / run-length K=0 gate
// ==========================================================================================
//
// W143-A's K=0 bypass only looked at shape, EMA and confidence, so general prose could certify a
// K=0 step whenever those guards passed (the N91 "-26.9% prose trap"). The N91 policy mapping is:
//   Prose   : KILL            -> hard reject
//   Coding  : GO at k >= 3    -> require host_k >= 3
//   JSON    : GO at k >= 3    -> require host_k >= 3
//   Lean    : GO at k >= 4    -> require host_k >= 4
//   Unknown / runlen < 3      -> fail closed
// The percentages above are N91's supplied [SIM] findings; this header only encodes the policy.

enum class DraftDomain : uint8_t { Unknown = 0, Prose = 1, Coding = 2, Json = 3, Lean = 4 };

inline constexpr int kK0MinRunlen = 3;       // current-turn committed tokens before K=0 may apply
inline constexpr int kK0StrictMinDraftK = 3; // strict-path floor for K0Config::min_draft_k

[[nodiscard]] constexpr const char* domain_name(DraftDomain d) noexcept {
    switch (d) {
        case DraftDomain::Unknown: return "unknown";
        case DraftDomain::Prose: return "prose";
        case DraftDomain::Coding: return "coding";
        case DraftDomain::Json: return "json";
        case DraftDomain::Lean: return "lean";
    }
    return "unknown";
}

// Domain-specific minimum host draft depth. Unknown / Prose return an unsatisfiable depth.
[[nodiscard]] constexpr int domain_required_host_k(DraftDomain d) noexcept {
    switch (d) {
        case DraftDomain::Coding:
        case DraftDomain::Json: return 3;
        case DraftDomain::Lean: return 4;
        default: return kE12MaxK + 1;
    }
}

struct DomainGateResult {
    bool allowed = false;
    const char* reason = "domain_unknown";
    int required_host_k = 0;
};

// Order of refusal is deliberate: identity first (Unknown / Prose), then run length, then depth.
[[nodiscard]] constexpr DomainGateResult k0_domain_gate(DraftDomain d, int runlen, int host_k) noexcept {
    if (d == DraftDomain::Unknown) return {false, "domain_unknown", 0};
    if (d == DraftDomain::Prose) return {false, "domain_prose", 0};
    if (runlen < kK0MinRunlen) return {false, "runlen", 0};
    const int need = domain_required_host_k(d);
    if (host_k < need) return {false, "domain_depth", need};
    return {true, "certified", need};
}

// True for every reason string the domain gate can emit (used for the k0_domain_rejected counter).
[[nodiscard]] constexpr bool is_domain_reject_reason(const char* reason) noexcept {
    if (!reason) return false;
    const std::string_view r(reason);
    return r == "domain_unknown" || r == "domain_prose" || r == "runlen" || r == "domain_depth";
}

// Derive the domain from EXISTING server request metadata only - never from draft text.
//   json_active                    -> Json  (active response_format / grammar schema / bound tools)
//   "slot3a" in the LoRA cassette  -> Coding
//   "slot3b" in the LoRA cassette  -> Lean
//   general / empty                -> Prose (hard-rejected for K=0)
// Unknown is reserved for "metadata was not supplied" and is the default of every fresh slot, so a
// caller that forgets to pass metadata fails closed instead of silently inheriting prose or coding.
[[nodiscard]] constexpr DraftDomain derive_domain(std::string_view lora_adapter, bool json_active) noexcept {
    if (json_active) return DraftDomain::Json;
    if (lora_adapter.find("slot3a") != std::string_view::npos) return DraftDomain::Coding;
    if (lora_adapter.find("slot3b") != std::string_view::npos) return DraftDomain::Lean;
    return DraftDomain::Prose;
}

// ==========================================================================================
// Pillar 2 - N92-H9B: acceptance-gated hybrid fill (+ N94-H24B cost-aware Kmax "stkCA")
// ==========================================================================================
//
// Blindly preferring V-Cache drafts over MTP loses whenever MTP is the better drafter on a slot
// (N92: -2.8% Lean, -9.2% Prose [SIM]). Instead, keep TWO online acceptance EMAs per slot - p_vc
// for steps the V-Cache filled and p_mtp for steps MTP filled - and hand the slot to V-Cache only
// while p_vc >= p_mtp. MTP is the fail-closed default at every stage where evidence is missing.
//
// stkCA (cost-aware Kmax) keeps a 4xCoding batch from regressing: V-Cache may only take the WHOLE
// MTP draft shape when its own acceptance pays for that depth (round(p_vc * shape) == shape), and
// after max_consec_vc consecutive V-Cache fills one MTP probe step is forced so p_mtp stays fresh.
// The projected +30.8% Coding / +15.0% JSON and 0.0% Lean/Prose regression are N92 [SIM] numbers.

struct HybridSlotInput {
    double p_vc = 0.0;   // online acceptance EMA of V-Cache-filled steps for this slot
    double p_mtp = 0.0;  // online acceptance EMA of MTP-filled steps for this slot
    int n_vc = 0;        // samples behind p_vc
    int n_mtp = 0;       // samples behind p_mtp
    int vc_k = 0;        // host draft length available right now (0 = none)
    int mtp_k = 0;       // MTP draft length the engine produced (the exact shape to fill)
    int consec_vc = 0;   // consecutive V-Cache-filled steps (stkCA probe budget)
    int since_vc = 0;    // steps since the last V-Cache fill (exploration cadence)
    bool kmax_ok = false;  // hysteresis latch: V-Cache has cleared the cost-aware Kmax bar before
};

inline constexpr double kHybridAlpha = 0.15;  // same EMA constant as the W143-A K=0 accountant
inline constexpr double kHybridPrior = 0.75;  // neutral prior shared by BOTH EMAs (fair comparison)
// A V-Cache sample that arrives after >= kHybridStaleAfter silent steps is a regime-change
// observation (V-Cache was refused, or only exploration-probed): weight it kHybridAlphaStale so a
// drafter that became good is re-discovered in ~4 probes instead of ~10, at zero extra probe cost.
inline constexpr int kHybridStaleAfter = 16;
inline constexpr double kHybridAlphaStale = 0.40;
// Cost-aware Kmax bar (N94-H24B stkCA) for the deepest Elastic-12 shape: round(p * 4) == 4 iff p >= 0.875.
// ENTER at kStkcaEnter; once entered, STAY while p_vc >= kStkcaStay. The band is deliberately wide:
// at alpha = 0.15 the EMA's 1-sigma noise is ~0.05, and a refused V-Cache receives NO new samples, so
// its EMA is frozen until the next exploration probe - a narrow band would lock a good drafter out
// for ~4 probes. At 0.70 a release needs ~4 consecutive bad samples (~1e-7 at q = 0.98).
inline constexpr double kStkcaEnter = 0.875;
inline constexpr double kStkcaStay = 0.70;

inline void update_acceptance_ema(double& ema, int drafted, int accepted,
                                   double alpha = kHybridAlpha) noexcept {
    if (drafted <= 0) return;
    const double sample = static_cast<double>(std::clamp(accepted, 0, drafted)) /
                          static_cast<double>(drafted);
    ema = alpha * sample + (1.0 - alpha) * ema;
}

// The one accountant both the drafter and the offline [SIM] use, so they can never drift apart.
// Decode-thread only (no atomics): the server calls note() once per step and slot.
struct HybridAccountant {
    double p_vc = kHybridPrior;
    double p_mtp = kHybridPrior;
    int n_vc = 0;
    int n_mtp = 0;
    int consec_vc = 0;
    int since_vc = 0;
    bool kmax_ok = false;

    void note(bool used_vc, int drafted, int accepted) noexcept {
        if (used_vc) {
            update_acceptance_ema(p_vc, drafted, accepted,
                                  since_vc >= kHybridStaleAfter ? kHybridAlphaStale : kHybridAlpha);
            if (drafted > 0 && n_vc != 0x7fffffff) ++n_vc;
            if (consec_vc < 1 << 20) ++consec_vc;
            since_vc = 0;
            // Hysteresis on the cost-aware Kmax bar (shape 4: 0.875). A single token miss makes the
            // per-step sample 0 and drops the EMA by ~13%; without hysteresis that would lock a
            // genuinely good V-Cache drafter out until the next exploration probe.
            if (p_vc >= kStkcaEnter) kmax_ok = true;
            else if (p_vc < kStkcaStay) kmax_ok = false;
        } else {
            update_acceptance_ema(p_mtp, drafted, accepted);
            if (drafted > 0 && n_mtp != 0x7fffffff) ++n_mtp;
            consec_vc = 0;
            if (since_vc < 1 << 20) ++since_vc;
        }
    }
    void reset_cadence() noexcept { consec_vc = 0; since_vc = 0; }
    [[nodiscard]] HybridSlotInput input(int vc_k_now, int mtp_k_now) const noexcept {
        HybridSlotInput s{};
        s.p_vc = p_vc;
        s.p_mtp = p_mtp;
        s.n_vc = n_vc;
        s.n_mtp = n_mtp;
        s.vc_k = vc_k_now;
        s.mtp_k = mtp_k_now;
        s.consec_vc = consec_vc;
        s.since_vc = since_vc;
        s.kmax_ok = kmax_ok;
        return s;
    }
};

struct HybridConfig {
    bool enabled = false;
    double margin = 0.0;       // VC must beat MTP by at least this much: VC iff p_vc >= p_mtp + margin
    int min_samples = 4;       // MTP samples required before VC may win on evidence
    int bootstrap_samples = 16; // VC exploration fills granted before VC must stand on evidence.
                                 // The shared 0.75 prior needs ~7-13 clean samples before p_vc clears
                                 // the shape-4 stkCA bar (0.875) under sampling noise; fewer would
                                 // strand a genuinely better drafter.
    int max_consec_vc = 4;     // N94-H24B stkCA: after this many VC fills, force one MTP probe step
    int probe_every = 4;       // while bootstrapping, one VC exploration fill per N steps
    int explore_every = 32;    // after bootstrap, one VC exploration fill per N steps forever, so p_vc
                                // can never go stale while MTP is winning (bounded regret, TVD=0)
    int min_fill_k = 2;        // never fill a 1-token shape
};

struct HybridDecision {
    bool use_vc = false;
    const char* reason = "off";
    int k = 0;
};

[[nodiscard]] constexpr HybridDecision decide_hybrid_fill(const HybridConfig& c, const HybridSlotInput& s,
                                                          DraftDomain d) noexcept {
    if (!c.enabled) return {false, "off", 0};
    // Same identity rule as the K=0 gate: prose and unknown metadata never take a V-Cache draft.
    if (d == DraftDomain::Unknown || d == DraftDomain::Prose) return {false, "domain", 0};
    // The MTP shape is filled EXACTLY (draft_k never changes), so V-Cache must cover it whole.
    const int shape = std::clamp(std::min(s.vc_k, s.mtp_k), 0, kE12MaxK);
    const int need = domain_required_host_k(d);
    if (shape < need || shape < c.min_fill_k) return {false, "coverage", 0};
    if (s.consec_vc >= c.max_consec_vc) return {false, "stkca_probe", 0};
    // Exploration keeps p_vc current: one V-Cache fill every probe_every steps while bootstrapping
    // (n_vc < bootstrap_samples), then one every explore_every steps forever. Exact verify -> TVD=0,
    // so the regret of an exploration fill is bounded to the cadence.
    const int cadence = s.n_vc < c.bootstrap_samples ? c.probe_every : c.explore_every;
    if (s.since_vc >= cadence) return {true, "vc_probe", shape};
    if (s.n_vc < c.bootstrap_samples || s.n_mtp < c.min_samples) {
        return {false, "insufficient_evidence", 0};
    }
    if (!(s.p_vc >= 0.0 && s.p_vc <= 1.0) || !(s.p_mtp >= 0.0 && s.p_mtp <= 1.0)) {
        return {false, "ema_invalid", 0};  // NaN-safe: both comparisons are false for NaN
    }
    // Cost-aware Kmax (N94-H24B stkCA): V-Cache keeps the whole shape only if its own acceptance pays
    // for that depth, round(p_vc * shape) == shape, with a hysteresis latch so one bad sample cannot
    // evict a drafter that has already proven it pays.
    const int k_ca = std::clamp(static_cast<int>(s.p_vc * static_cast<double>(shape) + 0.5), 1, shape);
    const bool pays = k_ca >= shape || (s.kmax_ok && s.p_vc >= kStkcaStay);
    if (!pays) return {false, "stkca_kmax", 0};
    if (s.p_vc >= s.p_mtp + c.margin) return {true, "vc_wins", shape};
    return {false, "mtp_wins", 0};
}




// ==========================================================================================
// Pillar 3 - N94-H23B: canonical sorted Elastic-12 graph keys + fairness floor
// ==========================================================================================
//
// Slot-permutation invariance: two Elastic-12 plans that differ only by which slot carries which
// depth execute the same GPU graph (same M, same per-row depth multiset). The canonical key is the
// depth tuple sorted descending and packed 4 bits per slot, so every permutation maps to ONE key.
//
// The cardinality below is EXACT and enumerated (and static_asserted) - not estimated:
//   B=4, rows = B + sum(k) <= 12, k in [0,4]        : 355 unsorted tuples -> 39 canonical keys
//   B=4, rows = B + sum(k) <= 12, k in [1,4] (floor):  66 unsorted tuples -> 11 canonical keys
// The mission's "125 -> 11 / 5" is NOT reproduced by this model: 11 matches only the k_min = 1
// (fairness-floor) row, while 125, 5 and the "<= 14" bound do not arise from the Elastic-12
// invariant. The CPU test cross-checks these numbers with an independent DP.

[[nodiscard]] constexpr uint32_t sorted_key(const int* k, int B) noexcept {
    if (!k || B < 1 || B > kE12Slots) return 0u;
    int s[kE12Slots] = {0, 0, 0, 0};
    for (int b = 0; b < B; ++b) s[b] = std::clamp(k[b], 0, 15);
    for (int i = 1; i < B; ++i) {  // insertion sort, descending
        const int v = s[i];
        int j = i - 1;
        while (j >= 0 && s[j] < v) {
            s[j + 1] = s[j];
            --j;
        }
        s[j + 1] = v;
    }
    uint32_t key = 0u;
    for (int b = 0; b < B; ++b) key = (key << 4) | static_cast<uint32_t>(s[b]);
    return key;
}

struct TupleCardinality {
    int unsorted = 0;  // distinct (K_0, .., K_{B-1}) tuples satisfying the Elastic-12 invariant
    int sorted = 0;    // distinct canonical sorted keys they collapse to
};

// Exhaustive enumeration of every B-tuple with k_i in [k_min, k_max] and B + sum(k) <= M.
// At most 5^4 = 625 tuples, so this is constexpr-cheap and exact.
[[nodiscard]] constexpr TupleCardinality tuple_cardinality(int B, int M, int k_max, int k_min) noexcept {
    if (B < 1 || B > kE12Slots || k_min < 0 || k_max < k_min || k_max > kE12MaxK || M < B) return {};
    const int span = k_max - k_min + 1;
    int total = 1;
    for (int b = 0; b < B; ++b) total *= span;
    std::array<uint32_t, 625> keys{};
    int n = 0;
    for (int code = 0; code < total; ++code) {
        int c = code;
        int sum = 0;
        int k[kE12Slots] = {0, 0, 0, 0};
        for (int b = 0; b < B; ++b) {
            k[b] = k_min + c % span;
            c /= span;
            sum += k[b];
        }
        if (B + sum > M) continue;
        keys[static_cast<size_t>(n++)] = sorted_key(k, B);
    }
    std::sort(keys.begin(), keys.begin() + n, [](uint32_t a, uint32_t b) noexcept { return a < b; });
    TupleCardinality out{};
    out.unsorted = n;
    for (int i = 0; i < n; ++i) {
        if (i == 0 || keys[static_cast<size_t>(i)] != keys[static_cast<size_t>(i - 1)]) ++out.sorted;
    }
    return out;
}

// Compile-time proof of the exact cardinalities quoted above.
static_assert(tuple_cardinality(4, 12, 4, 0).unsorted == 355, "W144-B: 355 unsorted B=4/M<=12 tuples");
static_assert(tuple_cardinality(4, 12, 4, 0).sorted == 39, "W144-B: 39 canonical sorted keys");
static_assert(tuple_cardinality(4, 12, 4, 1).unsorted == 66, "W144-B: 66 unsorted tuples under k_min=1");
static_assert(tuple_cardinality(4, 12, 4, 1).sorted == 11, "W144-B: 11 canonical sorted keys under k_min=1");

// Canonical key count for the live floor mode (what /api/stats reports).
[[nodiscard]] constexpr int canonical_key_count(bool fairness_floor) noexcept {
    return tuple_cardinality(kE12Slots, kE12M, kE12MaxK, fairness_floor ? 1 : 0).sorted;
}

// N94-H23B fairness floor: every DRAFTING slot (cap >= 1) gets at least k_min rows before any
// neighbour sits above k_min, so a starved slot can never be pinned at k = 0 by higher-priority
// slots. Rows come from the Elastic-12 headroom first, then from the deepest donor above k_min.
// If the floor cannot be met for every drafting slot the plan is returned UNCHANGED (fail closed).
struct FloorResult {
    int k[kE12Slots] = {};
    int rows = 0;
    int lifted = 0;
    bool ok = false;
};

[[nodiscard]] constexpr FloorResult apply_fairness_floor(const int* k, const int* cap, int B, int M,
                                                         int k_min) noexcept {
    FloorResult r{};
    if (!k || !cap || B < 1 || B > kE12Slots || k_min < 0 || k_min > kE12MaxK) return r;
    int rows = B;
    for (int b = 0; b < B; ++b) {
        r.k[b] = std::clamp(k[b], 0, kE12MaxK);
        rows += r.k[b];
    }
    r.rows = rows;
    if (rows > M) return r;  // invalid plan: fail closed, unchanged
    for (int b = 0; b < B; ++b) {
        if (cap[b] < 1) continue;  // non-drafting slot: no floor applies
        while (r.k[b] < k_min) {
            if (r.rows < M) {
                ++r.k[b];
                ++r.rows;
                ++r.lifted;
                continue;
            }
            int donor = -1;
            for (int j = 0; j < B; ++j) {
                if (j != b && r.k[j] > k_min && (donor < 0 || r.k[j] > r.k[donor])) donor = j;
            }
            if (donor < 0) {
                FloorResult orig{};
                for (int i = 0; i < B; ++i) orig.k[i] = std::clamp(k[i], 0, kE12MaxK);
                orig.rows = rows;
                return orig;
            }
            --r.k[donor];
            ++r.k[b];
            ++r.lifted;
        }
    }
    r.ok = true;
    return r;
}

}  // namespace hf::nemochonk::w144b
