#pragma once

#include <algorithm>
#include <concepts>
#include <cstdint>

namespace hf::nemochonk::w133e {

// Wave-133-E: collapse the spilled verify graph active_slot_mask when the packet
// permutation is already collapsed (collapsed_perm_key != 0). Audit [C] (2026-05-08):
// emit_trunk_and_head/emit_mtp_kv/emit_select/emit_gdp_commit/emit_last_hidden read
// slot IDs only via device pointers (d_batch_pkt_->gdp_slots/slot_ids/...) and never
// bake gdp_slots[m]/slot_ids[b] as host scalar kernel args, so the captured graph
// body is invariant to physical slot identity when the permutation key is collapsed.
// Fail-closed: flag OFF or non-collapsed permutation keeps the legacy mask.
[[nodiscard]] inline uint32_t collapse_spilled_verify_slot_mask(
    bool flag_enabled, uint64_t collapsed_perm_key, uint32_t legacy_slot_mask) noexcept {
    if (!flag_enabled) return legacy_slot_mask;
    if (collapsed_perm_key == 0u) return legacy_slot_mask;
    return 0u;
}

[[nodiscard]] inline bool should_count_slot_mask_collapse(
    bool flag_enabled, uint64_t collapsed_perm_key, uint32_t legacy_slot_mask) noexcept {
    return flag_enabled && collapsed_perm_key != 0u && legacy_slot_mask != 0u;
}

// 0 = disabled (legacy per-bucket cap only). >0 => clamp to [16,256].
[[nodiscard]] inline int clamp_b4_graph_global_cap(int raw) noexcept {
    if (raw <= 0) return 0;
    return std::clamp(raw, 16, 256);
}

// Wave-153-A: liveness helper matching w124::entry_is_live so zero-exec entries
// (exec == nullptr && aql.want_replay()) are accounted for during global-cap eviction
// without passing nullptr to destroy().
template <class E>
[[nodiscard]] constexpr bool verify_entry_is_live(const E& e) noexcept {
    if constexpr (requires { { e.is_live() } -> std::convertible_to<bool>; }) {
        return static_cast<bool>(e.is_live());
    } else {
        return e.exec != nullptr;
    }
}

// Evict one globally least-recently-used spilled verify graph across buckets [1..max_bucket].
// Only entries with a live exec/session and key.w123.tier_spilled are candidates. On eviction, calls
// destroy(exec) when exec is non-null, clears the entry to a default-constructed value, and returns true.
// Counters (live/evictions/global_evictions) are owned by the caller.
template <class CacheByBucket, class Destroy>
[[nodiscard]] inline bool evict_one_global_lru_spilled_verify_graph(
    CacheByBucket& cache_by_bucket, int max_bucket, Destroy destroy) {
    using Entry = typename CacheByBucket::value_type::value_type;
    Entry* victim = nullptr;
    uint64_t victim_use = 0;
    const int hi = std::min<int>(max_bucket, static_cast<int>(cache_by_bucket.size()) - 1);
    for (int b = 1; b <= hi; ++b) {
        for (auto& e : cache_by_bucket[b]) {
            if (!verify_entry_is_live(e) || !e.key.w123.tier_spilled) continue;
            if (!victim || e.last_use < victim_use) {
                victim = &e;
                victim_use = e.last_use;
            }
        }
    }
    if (!victim) return false;
    if (victim->exec) destroy(victim->exec);
    *victim = Entry{};
    return true;
}

// Evict globally-LRU spilled verify graphs until there is room for one new entry
// (live < cap). Prompt contract: trigger when live >= cap before a new spilled capture.
// Returns number of evicted entries.
template <class CacheByBucket, class Destroy>
inline int evict_global_lru_spilled_verify_graphs_to_fit(
    CacheByBucket& cache_by_bucket, int max_bucket, int live, int cap, Destroy destroy) {
    if (cap <= 0) return 0;
    int evicted = 0;
    while (live >= cap) {
        if (!evict_one_global_lru_spilled_verify_graph(cache_by_bucket, max_bucket, destroy)) break;
        --live;
        ++evicted;
    }
    return evicted;
}

// Wave-133E flag #3 (NEFON_B4_PKT_BANS_UNIFIED): safe only when no captured kernel bakes
// ban_a/ban_b as host scalar args. Routes the shared-ban execution through pkt row bans so
// the graph key always sees banned_tok/banned_tok2=-1 + pkt_row_bans=true on safe paths
// (unifying no-ban and 1-step loop_guard ban steps into one graph key). Fails closed on
// fused argmax, unsampled argmax, user bias path, nowait-in-graph static bias (which takes
// ban_a/ban_b host scalars), missing row-param buffers, or LP without ban-saved buffer.
[[nodiscard]] inline bool can_unify_shared_bans_for_graph_key(
    bool flag_enabled,
    bool sampled,
    bool bv_fused_argmax,
    bool has_user_bias,
    bool batch_ingraph_nowait,
    bool pkt_row_bans_used,
    bool has_row_params_buf,
    bool want_lp,
    bool has_ban_saved_buf) noexcept {
    if (!flag_enabled) return false;
    if (pkt_row_bans_used) return false;  // already routed through pkt row bans
    if (!sampled) return false;            // unsampled argmax bakes ban host scalars
    if (bv_fused_argmax) return false;     // fused LM-head+argmax bakes ban host scalars
    if (has_user_bias) return false;       // per-slot bias path; keep fail-closed
    if (batch_ingraph_nowait) return false; // static bias kernels bake ban host scalars
    if (!has_row_params_buf) return false;
    if (want_lp && !has_ban_saved_buf) return false;
    return true;
}

} // namespace hf::nemochonk::w133e
