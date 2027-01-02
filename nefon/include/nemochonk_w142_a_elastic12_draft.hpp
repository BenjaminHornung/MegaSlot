#pragma once

#include <algorithm>
#include <array>
#include <cstdint>

#include "nemochonk_w144_b_k0_domain_and_sorted_e12.hpp"  // W144-B: canonical key + fairness floor
namespace hf::nemochonk::w142a {

struct SlotSignals {
    int cap = 0; // scheduler limit, including NoDraft
    int splice = 0;
    int trie = 0;
    float probability = -1.f; // unknown
    float ema = 0.f;
};

struct Elastic12Plan {
    int k[4]{};
    int rows = 0;
    int redistributed = 0;
    bool ok = false;
};

// Only a shape-changing splice can supply a tail beyond n_emit.
constexpr int mtp_steps(int k, int splice, bool keep_shape) noexcept {
    return !keep_shape && splice >= k ? std::min(k, 2) : k;
}

constexpr Elastic12Plan allocate_elastic12(int B, const SlotSignals slots[4],
                                           int max_spec_m = 12, int max_slot_k = 4) noexcept {
    if (!slots || B < 1 || B > 4 || max_spec_m < B || max_slot_k < 0) return {};
    Elastic12Plan out{};
    out.rows = B;
    const int limit = std::min(12, max_spec_m);
    int target[4]{}, priority[4]{};
    for (int b = 0; b < B; ++b) {
        const auto& s = slots[b];
        const int cap = std::clamp(s.cap, 0, std::min(4, max_slot_k));
        const bool low = s.probability >= 0.f && s.probability < 0.35f;
        const bool high = s.probability >= 0.78f && s.probability <= 1.f &&
                          s.ema >= 0.85f && s.ema <= 1.f;
        const int hit = s.splice >= 2 ? s.splice : s.trie;
        target[b] = std::min(cap, hit >= 2 ? hit : low ? 1 : high ? 3 : 2);
        priority[b] = s.splice >= 2 ? 3 : s.trie >= 2 ? 2 : 1;
    }
    // Reserve both baseline rounds before promoting anyone. Stable ties favor lower slot indices.
    for (int depth = 1; depth <= 2; ++depth)
        for (int b = 0; b < B && out.rows < limit; ++b)
            if (target[b] >= depth) {
                ++out.k[b];
                ++out.rows;
            }
    for (int rank = 3; rank > 0; --rank)
        for (int depth = 3; depth <= 4; ++depth)
            for (int b = 0; b < B && out.rows < limit; ++b)
                if (priority[b] == rank && target[b] >= depth) {
                    ++out.k[b];
                    ++out.rows;
                    ++out.redistributed;
                }
    out.ok = true;
    return out;
}

// ==========================================================================================
// Wave-144-B (N94-H23B): canonical sorted Elastic-12 graph keys + fairness floor.
// allocate_elastic12() above is byte-identical; these are additive, opt-in helpers.
// ==========================================================================================

// Canonical graph key of a plan: the per-slot depths sorted descending and packed 4 bits per slot,
// so every slot permutation of the same depth multiset maps to ONE key (0 when !ok). The engine's
// graph cache can be keyed on this instead of the raw tuple.
[[nodiscard]] inline uint32_t canonical_key(const Elastic12Plan& p, int B) noexcept {
    return p.ok ? w144b::sorted_key(p.k, B) : 0u;
}

// Exact number of distinct canonical keys a B=4 / M<=12 / k<=4 plan can ever take
// (39 without the fairness floor, 11 with k_min = 1). Compile-time proven in w144b.
[[nodiscard]] constexpr int canonical_key_count(bool fairness_floor) noexcept {
    return w144b::canonical_key_count(fairness_floor);
}

// Fairness floor (k_min = 1): every DRAFTING slot (cap >= 1) is lifted to at least one row, taking
// rows from the Elastic-12 headroom first and then from the deepest donor above the floor. If the
// floor cannot be met for every drafting slot, the plan is returned UNCHANGED (fail closed).
// `redistributed` is recomputed as sum(max(0, k - 2)), preserving the W142-A invariant that it
// equals the number of rows handed out beyond the two baseline rounds.
[[nodiscard]] inline Elastic12Plan with_fairness_floor(const Elastic12Plan& p,
                                                       const SlotSignals slots[4], int B,
                                                       int max_spec_m, bool enabled) noexcept {
    if (!enabled || !p.ok || !slots || B < 1 || B > 4) return p;
    int cap[4] = {0, 0, 0, 0};
    for (int b = 0; b < B; ++b) cap[b] = slots[b].cap;
    const w144b::FloorResult f =
        w144b::apply_fairness_floor(p.k, cap, B, std::min(12, max_spec_m), 1);
    if (!f.ok) return p;
    Elastic12Plan q = p;
    int extra = 0;
    for (int b = 0; b < B; ++b) {
        q.k[b] = f.k[b];
        extra += std::max(0, q.k[b] - 2);
    }
    q.rows = f.rows;
    q.redistributed = extra;
    return q;
}

// ==========================================================================================
// Wave-145-A (N94-H23B live hookup): fail-closed gate for collapsing a B=4 verify graph key to the
// canonical sorted key, plus a bounded distinct-key observer. Additive; nothing above changes.
// ==========================================================================================
//
// [C] AUDIT RESULT (nemochonk_engine.cu @ 35785d4). The Elastic-12 depth tuple k[0..B-1] enters the
// verify graph key ONLY in sample_mode == 1 (sampled, non-uniform, non-packet sampler):
//   - key.slot_dk_packed is set only under `sampled && !b4_pkt_sampler_used && !uniform_sampling`.
//   - key.slot_perm_key (disjoint mode) is the per-ROW slot map gdp_slots[row]; w128a::collapsed_perm_key
//     never collapses it for `sampled && !uniform_sampling`.
// In exactly that mode the capture BAKES k[b] as host scalars: the per-slot sampler loop launches with
// `rows = 1 + slot_dk[b]` and pointer offsets `res.row_off[b]` (and the user-bias branch likewise).
// The row layout is a slot-order running cursor, and slot_dk[b] is re-masked AFTER the layout is built,
// so the canonical order is not even known when rows are laid out. A replay of a graph captured for one
// slot permutation with another permutation would sample the wrong row count at the wrong offsets.
// => Sorting the key is replay-valid ONLY where no kernel bakes k[b]: the gate below refuses otherwise.
// The k_min = 1 fairness floor (with_fairness_floor) is independent of keys and always safe to apply.

struct CanonicalSortGateInput {
    bool elastic12 = false;          // plan came from allocate_elastic12
    bool sampled = false;            // sampled verify (else greedy argmax; key carries no tuple)
    bool uniform_sampling = false;   // one packed launch for all rows
    bool pkt_sampler_used = false;   // device-packet-driven per-row sampler
    bool has_user_bias = false;      // launch_sampler_apply_penalties_bias bakes 1 + slot_dk[b]
    bool disjoint_slot_mode = false; // slot_perm_key = per-row slot map (never collapsed in mode 1)
};

enum class CanonicalSortVerdict : uint8_t {
    CollapseOk = 0,          // key may carry the canonical sorted tuple (nothing baked)
    NotElastic12 = 1,        // not an Elastic-12 step: nothing to canonicalize
    Mode1BakesSlotK = 2,     // per-slot sampler loop bakes rows/row_off per slot
    UserBiasBakesSlotK = 3,  // bias kernel bakes 1 + slot_dk[b]
    DisjointPermKey = 4,     // disjoint slot_perm_key encodes the row->slot map
};

// Order of refusal is deliberate: identity first (not Elastic-12), then the two k[b]-baking paths, then
// the row->slot map. Every refusal is a reason to keep the legacy unsorted key (bit-identical).
[[nodiscard]] constexpr CanonicalSortVerdict canonical_sort_gate(const CanonicalSortGateInput& in) noexcept {
    if (!in.elastic12) return CanonicalSortVerdict::NotElastic12;
    if (in.sampled && !in.uniform_sampling && !in.pkt_sampler_used) return CanonicalSortVerdict::Mode1BakesSlotK;
    if (in.sampled && in.has_user_bias) return CanonicalSortVerdict::UserBiasBakesSlotK;
    if (in.disjoint_slot_mode) return CanonicalSortVerdict::DisjointPermKey;
    return CanonicalSortVerdict::CollapseOk;
}

[[nodiscard]] constexpr const char* canonical_sort_verdict_name(CanonicalSortVerdict v) noexcept {
    switch (v) {
        case CanonicalSortVerdict::CollapseOk: return "collapse_ok";
        case CanonicalSortVerdict::NotElastic12: return "not_elastic12";
        case CanonicalSortVerdict::Mode1BakesSlotK: return "mode1_bakes_slot_k";
        case CanonicalSortVerdict::UserBiasBakesSlotK: return "user_bias_bakes_slot_k";
        case CanonicalSortVerdict::DisjointPermKey: return "disjoint_perm_key";
    }
    return "?";
}

// True when the graph key may be relabeled with canonical_key(plan, B) without changing any replay.
[[nodiscard]] constexpr bool may_collapse_to_canonical_key(const CanonicalSortGateInput& in) noexcept {
    return canonical_sort_gate(in) == CanonicalSortVerdict::CollapseOk;
}

// Bounded observer for `b4_elastic12_canonical_keys_observed`: a bitmap over the canonical key space.
// sorted_key packs k descending, 4 bits per slot: max (4,4,4,4) -> 0x4444 = 17476. O(1) insert, exact
// distinct count, 2184 B. Decode-thread only (no atomics); reset() on engine re-init.
class CanonicalKeyTracker {
public:
    void observe(uint32_t canonical_key) noexcept {
        if (canonical_key >= kKeySpace) return;
        const uint64_t m = 1ULL << (canonical_key & 63u);
        uint64_t& w = bits_[canonical_key >> 6];
        if ((w & m) == 0u) { w |= m; ++distinct_; }
        ++observations_;
    }
    [[nodiscard]] uint32_t distinct() const noexcept { return distinct_; }
    [[nodiscard]] uint64_t observations() const noexcept { return observations_; }
    [[nodiscard]] bool seen(uint32_t canonical_key) const noexcept {
        return canonical_key < kKeySpace && ((bits_[canonical_key >> 6] >> (canonical_key & 63u)) & 1ULL) != 0ULL;
    }
    void reset() noexcept { bits_.fill(0ULL); distinct_ = 0u; observations_ = 0u; }
private:
    static constexpr uint32_t kKeySpace = 0x4445u; // 17477 keys -> 273 x 64-bit words
    std::array<uint64_t, 273> bits_{};
    uint32_t distinct_ = 0u;
    uint64_t observations_ = 0u;
};

} // namespace hf::nemochonk::w142a
