#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace hf::nemochonk::w127a {

inline constexpr int kMaxDrafts = 12;

// Keep rectangular storage planning for WY, GDP and verify. Only the
// per-slot limit changes at B=4, where 12 packed drafts already fit.
constexpr int storage_k(int slots) noexcept { return slots == 4 ? 3 : 4; }

constexpr uint32_t pack_slot_k(int b, int dk, bool ragged) noexcept {
    return static_cast<uint32_t>(dk) << ((ragged ? 3 : 2) * b);
}

struct History {
    float ema = 0.65f;
    int observations = 0;
    int previous_request = 2;

    void observe(int accepted, int drafted) noexcept {
        if (drafted <= 0) return;
        ema = 0.75f * ema + 0.25f * (float(accepted) / drafted);
        observations = std::min(3, observations + 1);
    }
};

struct Slot {
    bool prob_valid = false;
    float last_draft_prob = 0;
    float ema_accept_rate = 0;
    int cap = 0;
    int previous_request = 2;
};

struct Plan {
    int k[4] = {};
    int request[4] = {};
    int trims = 0;
    bool ok = false;
};

inline Plan allocate_ragged_slot_k(int B, const Slot* slots, int max_spec_m,
                                   int max_total_drafts, float hi, float mid, float lo) noexcept {
    if (!slots || B < 1 || B > 4 || max_spec_m < B || max_total_drafts < 0) return {};
    const int budget = std::min({max_spec_m - B, max_total_drafts, kMaxDrafts});
    Plan out{};
    float confidence[4]{};
    int total = 0;
    for (int b = 0; b < B; ++b) {
        const auto& s = slots[b];
        const float p = s.last_draft_prob;
        const bool valid = s.prob_valid && std::isfinite(p);
        const int request = !valid ? 2 : p < lo ? 1 :
            p >= hi && s.ema_accept_rate >= 0.85f ? 4 :
            p >= mid && s.ema_accept_rate >= 0.72f ? 3 : 2;
        // Confirm promotions twice. Never retain a promotion after a failed gate.
        out.request[b] = request;
        const int desired = std::min(request, std::max(2, s.previous_request));
        out.k[b] = std::clamp(s.cap, 0, desired);
        total += out.k[b];
        // Missing observations still request two. Use acceptance only to rank them.
        confidence[b] = valid ? p : (std::isfinite(s.ema_accept_rate) ? s.ema_accept_rate : 0.f);
    }
    while (total > budget) {
        int victim = -1;
        for (int b = 0; b < B; ++b) {
            if (out.k[b] > 1 && (victim < 0 || confidence[b] < confidence[victim])) victim = b;
        }
        if (victim < 0) return {}; // Cannot preserve one draft per eligible slot.
        --out.k[victim];
        --total;
        ++out.trims;
    }
    out.ok = true;
    return out;
}

} // namespace hf::nemochonk::w127a
