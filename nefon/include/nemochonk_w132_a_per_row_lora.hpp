#pragma once
#include <cstddef>
#include <cstdint>
#include <span>

namespace hf::nemochonk::w132a {

struct RuntimeLoRASlotDesc {
    uint8_t lora_idx, rank, enabled, pad;
};
static_assert(sizeof(RuntimeLoRASlotDesc) == 4);

constexpr bool compatible(bool resident, bool certified, int leaks, double norm,
                          size_t pool_bytes, int idx, int rank) noexcept {
    return resident && certified && leaks == 0 && norm >= 0 && norm <= 0.18 &&
           pool_bytes <= 192u * 1024 * 1024 && idx > 0 && idx <= 255 && rank > 0 && rank <= 255;
}

constexpr bool can_unpark(bool enabled, std::span<const RuntimeLoRASlotDesc> slots) noexcept {
    if (!enabled || slots.size() < 2 || slots.size() > 4) return false;
    bool mixed = false;
    for (auto s : slots) {
        if (s.lora_idx ? (!s.enabled || !s.rank) : (s.enabled || s.rank)) return false;
        mixed |= s.lora_idx != slots.front().lora_idx;
    }
    return mixed;
}

template<class T>
constexpr const T* resolve_row(RuntimeLoRASlotDesc slot, uint8_t phase,
                               uint32_t gate, const T* const* tables) noexcept {
    return slot.enabled && slot.rank && slot.lora_idx && (!gate || phase == gate)
        ? tables[slot.lora_idx] : nullptr;
}

struct HitSummary {
    uint64_t total_hits = 0;
    size_t zero_hit_experts = 0, le25_hit_experts = 0;
};
inline HitSummary summarize(std::span<const uint32_t> counts) noexcept {
    HitSummary s;
    for (auto n : counts) {
        s.total_hits += n;
        s.zero_hit_experts += n == 0;
        s.le25_hit_experts += n <= 25;
    }
    return s;
}
} // namespace hf::nemochonk::w132a
