#pragma once

#include <algorithm>
#include <algorithm>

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

} // namespace hf::nemochonk::w142a
