#pragma once

#include <algorithm>
#include <cstdint>

namespace hf::nemochonk::w131b {

// 0 is the legacy sentinel; positive values select the effective per-bucket cap.
inline int graph_cache_slots(int cap) noexcept {
    return cap > 0 ? std::clamp(cap, 8, 512) : 0;
}

// Pure scheduling predicate: no waiter or a disabled threshold never pauses admission.
inline bool solo_starvation_paused(int threshold_ms, int64_t oldest_solo_wait_ms) noexcept {
    return threshold_ms > 0 && oldest_solo_wait_ms >= threshold_ms;
}

} // namespace hf::nemochonk::w131b
