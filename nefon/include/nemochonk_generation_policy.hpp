#pragma once

#include <atomic>
#include <cstddef>

namespace hf::nemochonk {

struct RuntimeLoRAState {
    bool loaded;
    int active_index;
    bool slot0;
    bool slot1;

    constexpr bool has_any_runtime_lora() const noexcept { return loaded || slot0 || slot1; }
    constexpr bool has_active_runtime_lora() const noexcept { return active_index != 0; }
    constexpr bool has_effective_runtime_lora() const noexcept {
        return slot0 || slot1 || has_active_runtime_lora();
    }
};

inline constexpr bool should_bypass_hetero_for_solo(
    bool bypass_enabled, size_t hetero_active, size_t hetero_pending, size_t in_flight_reqs) noexcept {
    return bypass_enabled && !hetero_active && !hetero_pending && in_flight_reqs <= 1;
}

struct GenerationRequestGuard {
    std::atomic<size_t>& count;
    explicit GenerationRequestGuard(std::atomic<size_t>& n) noexcept : count(n) { ++count; }
    ~GenerationRequestGuard() { --count; }
    GenerationRequestGuard(const GenerationRequestGuard&) = delete;
    GenerationRequestGuard& operator=(const GenerationRequestGuard&) = delete;
};

} // namespace hf::nemochonk
