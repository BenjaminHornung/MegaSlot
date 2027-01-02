#pragma once

#include <algorithm>
#include <array>
#include <concepts> // Wave-152-B: std::convertible_to for the requires-expression liveness probe
#include <cstddef>
#include <cstdint>
#include "nemochonk_gdp_wy_shadow.cuh"

namespace hf::nemochonk::w124 {

inline constexpr int decode_slots = 64;
inline constexpr int mtp_slots = 128;

// Wave-152-B: entry liveness probe. Prefers the entry's own is_live() when it exposes one
// (Wave-145-A zero-exec slots are live with exec == nullptr because they own a built AQL
// session), and falls back to the legacy `exec != nullptr` sentinel otherwise. Both branches
// are resolved at compile time, so entry types without is_live() keep their exact old behavior.
template <class E>
constexpr bool entry_is_live(const E& e) noexcept {
    if constexpr (requires { { e.is_live() } -> std::convertible_to<bool>; }) {
        return static_cast<bool>(e.is_live());
    } else {
        return e.exec != nullptr;
    }
}

// Wave-152-B: true only for a live slot that owns no hipGraphExec_t (AQL session only).
template <class E>
constexpr bool entry_is_zero_exec(const E& e) noexcept {
    if constexpr (requires { { e.is_zero_exec() } -> std::convertible_to<bool>; }) {
        return static_cast<bool>(e.is_zero_exec());
    } else {
        return false;
    }
}

// Bounded-cap LRU lookup. Wave-152-B: a Zero-Exec slot (exec == nullptr && is_live()) now
// (a) MATCHES on key like any live slot and (b) is never chosen as the eviction victim while a
// dead slot exists. destroy() is only ever invoked with a non-null exec, so a zero-exec eviction
// tears its session down through *pick = {} (Slot<AqlSession> owns it via unique_ptr) and never
// dereferences / passes nullptr. `evicted_zero_exec` (optional) reports that case to the caller.
template<class Cache, class Key, class Destroy>
auto& graph_entry(Cache& cache, const Key& key, bool enabled, Destroy destroy,
                  Key* evicted = nullptr, bool* evicted_zero_exec = nullptr) {
    if (evicted_zero_exec) *evicted_zero_exec = false;
    auto* pick = &cache.front();
    for (size_t i = 0; i < (enabled ? cache.size() : 1); ++i) {
        auto& e = cache[i];
        const bool e_live = entry_is_live(e);
        if (e_live && e.key == key) return e; // Wave-152-B: zero-exec slots match via is_live()
        const bool pick_live = entry_is_live(*pick);
        if (pick_live && (!e_live || e.last_use < pick->last_use)) pick = &e;
    }
    if (entry_is_live(*pick)) { // Wave-152-B: was `if (pick->exec)` which mis-classified zero-exec as dead
        const bool zero_exec = entry_is_zero_exec(*pick);
        if (evicted) *evicted = pick->key;
        if (evicted_zero_exec) *evicted_zero_exec = zero_exec;
        if (pick->exec) destroy(pick->exec); // never destroy(nullptr): zero-exec owns no hipGraphExec_t
    }
    *pick = {};
    pick->key = key;
    return *pick;
}
enum class VerifyGraph { eager, prefix, full };

constexpr VerifyGraph verify_graph(bool eligible, bool user_bias, bool fix) {
    if (!eligible) return VerifyGraph::eager;
    if (!user_bias) return VerifyGraph::full;
    return fix ? VerifyGraph::prefix : VerifyGraph::eager;
}

// Batch-only WY uses the two history slabs for GDP deltas, never the solo factorizer.
struct WyPlan {
    size_t scratch;
    size_t commit;
    size_t history;
    // Three separately arena-aligned solo commit scalars.
    constexpr size_t bytes() const { return scratch + commit + history + (scratch ? 3 * 256 : 0); }

    template<class Allocate>
    void* solo_scratch(Allocate allocate) const {
        if (!scratch) return nullptr;
        const auto raw = reinterpret_cast<uintptr_t>(allocate(scratch));
        return reinterpret_cast<void*>((raw + 255) & ~uintptr_t(255));
    }
};

constexpr WyPlan wy_plan(bool reclaim, bool batch_only, int max_drafts, int m, int layers,
                         int heads, int dk, int dv, int rank, int channels) {
    if (reclaim && batch_only) m = std::min(m, max_drafts);
    if (m <= 0) return {};
    const auto slab = [=](int cols) {
        return gdp_wy_align256(size_t(m) * heads * cols * sizeof(float));
    };
    const WyPlan legacy{
        compute_gdp_wy_shadow_layer_layout(m, heads, dk, dv, rank).total_bytes + 256,
        compute_gdp_wy_shadow_commit_cache_layout(m, layers, heads, dk, dv, rank).total_bytes,
        size_t(layers) * gdp_wy_align256(size_t(m) * channels * sizeof(float))};
    if (!reclaim || !batch_only) return legacy;
    // Same aligned Kn, DV and FP32 g_exp planes as batch_gdp_delta_for_layer.
    return {0, size_t(layers) * (slab(rank * dk) + slab(rank * dv) + slab(1)), legacy.history};
}

constexpr bool reserve_fastloop(bool reclaim, bool allow_macro, bool rtr_ro) {
    return !reclaim || (allow_macro && rtr_ro);
}

} // namespace hf::nemochonk::w124
