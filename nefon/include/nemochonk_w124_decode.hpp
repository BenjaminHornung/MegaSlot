#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include "nemochonk_gdp_wy_shadow.cuh"

namespace hf::nemochonk::w124 {

inline constexpr int decode_slots = 64;
inline constexpr int mtp_slots = 128;

template<class Cache, class Key, class Destroy>
auto& graph_entry(Cache& cache, const Key& key, bool enabled, Destroy destroy, Key* evicted = nullptr) {
    auto* pick = &cache.front();
    for (size_t i = 0; i < (enabled ? cache.size() : 1); ++i) {
        auto& e = cache[i];
        if (e.exec && e.key == key) return e;
        if (pick->exec && (!e.exec || e.last_use < pick->last_use)) pick = &e;
    }
    if (pick->exec) {
        if (evicted) *evicted = pick->key;
        destroy(pick->exec);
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
