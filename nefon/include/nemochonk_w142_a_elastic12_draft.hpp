#pragma once

#include <algorithm>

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

} // namespace hf::nemochonk::w142a
