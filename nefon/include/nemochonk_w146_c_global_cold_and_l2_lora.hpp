#pragma once

// Wave-146-C:
//   - N98-H70A: Global Cold-Expert Selector (0 B extra VRAM, TVD=0, deterministic tie-break,
//               HotPerm inv_perm remapping, uniform per-layer baseline comparison).
//   - N96-H37B: 64-byte per-row mixed-adapter INT8 table metadata & L2-only policy helpers
//               (pure C++20 CPU-side header; GPU ld_weight_l2_only lives in runtime_lora).
//
// Header-only C++20, ZERO CUDA/HIP dependencies, NO <regex>.
// All new flags default OFF ("0").

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <numeric>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace hf {
namespace nemochonk {
namespace w146c {

// =============================================================================
// N98-H70A: Global Cold-Expert Selector (0 B VRAM, TVD=0)
// =============================================================================

// Build inv_perm[l][orig_e] = new_e from perm[l][new_e] = orig_e.
// Fails closed (returns false) on shape mismatch, out-of-range, or duplicate entries.
inline bool build_inv_perm_from_perm(
    const std::vector<std::vector<int32_t>>& perm,
    int num_layers,
    int experts_per_layer,
    std::vector<std::vector<int32_t>>& out_inv_perm,
    std::string* err = nullptr)
{
    out_inv_perm.clear();
    if (num_layers <= 0 || experts_per_layer <= 0) {
        if (err) *err = "w146c: invalid L or E for build_inv_perm_from_perm";
        return false;
    }
    if (static_cast<int>(perm.size()) < num_layers) {
        if (err) *err = "w146c: perm layer count smaller than num_layers";
        return false;
    }
    out_inv_perm.assign(static_cast<size_t>(num_layers),
                        std::vector<int32_t>(static_cast<size_t>(experts_per_layer), -1));
    std::vector<uint8_t> seen(static_cast<size_t>(experts_per_layer), 0u);
    for (int l = 0; l < num_layers; ++l) {
        const auto& p = perm[static_cast<size_t>(l)];
        if (static_cast<int>(p.size()) != experts_per_layer) {
            out_inv_perm.clear();
            if (err) *err = "w146c: non-uniform perm row length at layer " + std::to_string(l);
            return false;
        }
        std::fill(seen.begin(), seen.end(), uint8_t{0});
        auto& inv = out_inv_perm[static_cast<size_t>(l)];
        for (int new_e = 0; new_e < experts_per_layer; ++new_e) {
            const int32_t orig_e = p[static_cast<size_t>(new_e)];
            if (orig_e < 0 || orig_e >= experts_per_layer ||
                seen[static_cast<size_t>(orig_e)] != 0u) {
                out_inv_perm.clear();
                if (err) *err = "w146c: invalid or duplicate perm entry at layer " + std::to_string(l);
                return false;
            }
            seen[static_cast<size_t>(orig_e)] = 1u;
            inv[static_cast<size_t>(orig_e)] = static_cast<int32_t>(new_e);
        }
    }
    return true;
}

// Validate that inv_perm[l][orig_e] = new_e is a bijection for every layer in [0, L).
inline bool validate_inv_perm(
    const std::vector<std::vector<int32_t>>& inv_perm,
    int num_layers,
    int experts_per_layer,
    std::string* err = nullptr)
{
    if (num_layers <= 0 || experts_per_layer <= 0) {
        if (err) *err = "w146c: invalid L or E for validate_inv_perm";
        return false;
    }
    if (static_cast<int>(inv_perm.size()) < num_layers) {
        if (err) *err = "w146c: inv_perm layer count smaller than num_layers";
        return false;
    }
    std::vector<uint8_t> seen(static_cast<size_t>(experts_per_layer), 0u);
    for (int l = 0; l < num_layers; ++l) {
        const auto& inv = inv_perm[static_cast<size_t>(l)];
        if (static_cast<int>(inv.size()) != experts_per_layer) {
            if (err) *err = "w146c: non-uniform inv_perm row length at layer " + std::to_string(l);
            return false;
        }
        std::fill(seen.begin(), seen.end(), uint8_t{0});
        for (int orig_e = 0; orig_e < experts_per_layer; ++orig_e) {
            const int32_t new_e = inv[static_cast<size_t>(orig_e)];
            if (new_e < 0 || new_e >= experts_per_layer ||
                seen[static_cast<size_t>(new_e)] != 0u) {
                if (err) *err = "w146c: invalid or duplicate inv_perm entry at layer " + std::to_string(l);
                return false;
            }
            seen[static_cast<size_t>(new_e)] = 1u;
        }
    }
    return true;
}

// Remap hit counts from HotPerm new_e coordinates to original expert coordinates:
//   inv_perm[l][orig_e] = new_e  =>  out_orig[l * E + orig_e] = counts_new[l * E + new_e]
// When inv_perm is empty, returns a copy (identity). Fails closed on malformed input.
template <typename CountT>
inline std::vector<uint64_t> remap_counts_new_to_original(
    const std::vector<CountT>& counts_new,
    int num_layers,
    int experts_per_layer,
    const std::vector<std::vector<int32_t>>& inv_perm,
    bool* ok_out = nullptr,
    std::string* err = nullptr)
{
    if (ok_out) *ok_out = false;
    if (num_layers <= 0 || experts_per_layer <= 0) {
        if (err) *err = "w146c: invalid L or E for remap_counts_new_to_original";
        return {};
    }
    const size_t total = static_cast<size_t>(num_layers) * static_cast<size_t>(experts_per_layer);
    if (counts_new.size() != total) {
        if (err) *err = "w146c: counts_new size mismatch";
        return {};
    }
    std::vector<uint64_t> out(total, 0ULL);
    if (inv_perm.empty()) {
        for (size_t i = 0; i < total; ++i) out[i] = static_cast<uint64_t>(counts_new[i]);
        if (ok_out) *ok_out = true;
        return out;
    }
    if (!validate_inv_perm(inv_perm, num_layers, experts_per_layer, err)) {
        return {};
    }
    for (int l = 0; l < num_layers; ++l) {
        const size_t base = static_cast<size_t>(l) * static_cast<size_t>(experts_per_layer);
        const auto& inv = inv_perm[static_cast<size_t>(l)];
        for (int orig_e = 0; orig_e < experts_per_layer; ++orig_e) {
            const int32_t new_e = inv[static_cast<size_t>(orig_e)];
            out[base + static_cast<size_t>(orig_e)] =
                static_cast<uint64_t>(counts_new[base + static_cast<size_t>(new_e)]);
        }
    }
    if (ok_out) *ok_out = true;
    return out;
}

// Remap hit counts from original coordinates to HotPerm new_e coordinates:
//   inv_perm[l][orig_e] = new_e  =>  out_new[l * E + new_e] = counts_orig[l * E + orig_e]
inline std::vector<uint64_t> remap_counts_original_to_new(
    const std::vector<uint64_t>& counts_orig,
    int num_layers,
    int experts_per_layer,
    const std::vector<std::vector<int32_t>>& inv_perm,
    bool* ok_out = nullptr,
    std::string* err = nullptr)
{
    if (ok_out) *ok_out = false;
    if (num_layers <= 0 || experts_per_layer <= 0) {
        if (err) *err = "w146c: invalid L or E for remap_counts_original_to_new";
        return {};
    }
    const size_t total = static_cast<size_t>(num_layers) * static_cast<size_t>(experts_per_layer);
    if (counts_orig.size() != total) {
        if (err) *err = "w146c: counts_orig size mismatch";
        return {};
    }
    if (inv_perm.empty()) {
        if (ok_out) *ok_out = true;
        return counts_orig;
    }
    if (!validate_inv_perm(inv_perm, num_layers, experts_per_layer, err)) {
        return {};
    }
    std::vector<uint64_t> out(total, 0ULL);
    for (int l = 0; l < num_layers; ++l) {
        const size_t base = static_cast<size_t>(l) * static_cast<size_t>(experts_per_layer);
        const auto& inv = inv_perm[static_cast<size_t>(l)];
        for (int orig_e = 0; orig_e < experts_per_layer; ++orig_e) {
            const int32_t new_e = inv[static_cast<size_t>(orig_e)];
            out[base + static_cast<size_t>(new_e)] = counts_orig[base + static_cast<size_t>(orig_e)];
        }
    }
    if (ok_out) *ok_out = true;
    return out;
}

struct GlobalColdSelectionResult {
    bool ok = false;
    int num_layers = 0;
    int experts_per_layer = 0;
    int cold_slots_requested = 0;
    int cold_slots_selected = 0;
    int resident_experts = 0;
    uint64_t total_hits = 0;
    uint64_t global_cold_hits = 0;
    uint64_t uniform_cold_hits = 0;
    double global_cold_hit_pct = 0.0;
    double uniform_cold_hit_pct = 0.0;
    double reduction_vs_uniform_pct = 0.0;
    double speedup_factor = 0.0;
    // [L * E] flags in original expert space (1 = cold/non-resident, 0 = resident)
    std::vector<uint8_t> is_cold_orig;
    // [L * E] flags in HotPerm new_e space (equals is_cold_orig when inv_perm is empty)
    std::vector<uint8_t> is_cold_new;
    // Cold list in (layer, orig_e) ascending hotness (deterministic tie-break: l*E+orig_e)
    std::vector<std::pair<int, int>> cold_orig_list;
    // Cold list in (layer, new_e) coordinates for direct MoE pool residency metadata updates
    std::vector<std::pair<int, int>> cold_new_list;
    // Full global upload priority order in (layer, new_e) coordinates (hottest FIRST -> coldest LAST)
    std::vector<std::pair<int, int>> upload_order_new;
    // Number of cold experts selected per layer
    std::vector<int> per_layer_cold_count;
    std::string error;
};

// Select the coldest `cold_slots` experts globally across all (layer, expert) pairs.
// Tie-break is strictly deterministic: (hits ascending, layer * E + orig_e ascending).
// Modifies ONLY residency metadata; 0 B extra VRAM, TVD = 0 (weights/router untouched).
// `cold_slots == 0` is allowed to compute the full global hot->cold upload priority order
// without forcing any fixed skip count (useful when `resident_budget` drives eviction).
inline GlobalColdSelectionResult select_global_cold_experts(
    const std::vector<uint64_t>& hits_orig,
    int num_layers,
    int experts_per_layer,
    int cold_slots,
    const std::vector<std::vector<int32_t>>& inv_perm = {})
{
    GlobalColdSelectionResult res;
    if (num_layers <= 0 || experts_per_layer <= 0 || cold_slots < 0) {
        res.error = "w146c: invalid arguments (L<=0, E<=0, or cold_slots<0)";
        return res;
    }
    const size_t total = static_cast<size_t>(num_layers) * static_cast<size_t>(experts_per_layer);
    if (hits_orig.size() != total) {
        res.error = "w146c: hits_orig size mismatch with L*E";
        return res;
    }
    const bool use_inv = !inv_perm.empty();
    if (use_inv && !validate_inv_perm(inv_perm, num_layers, experts_per_layer, &res.error)) {
        return res;
    }

    res.num_layers = num_layers;
    res.experts_per_layer = experts_per_layer;
    res.cold_slots_requested = cold_slots;
    res.is_cold_orig.assign(total, uint8_t{0});
    res.is_cold_new.assign(total, uint8_t{0});
    res.per_layer_cold_count.assign(static_cast<size_t>(num_layers), 0);

    std::vector<std::pair<uint64_t, int>> rank;
    rank.reserve(total);
    uint64_t total_hits = 0ULL;
    for (int l = 0; l < num_layers; ++l) {
        const size_t base = static_cast<size_t>(l) * static_cast<size_t>(experts_per_layer);
        for (int e = 0; e < experts_per_layer; ++e) {
            const uint64_t h = hits_orig[base + static_cast<size_t>(e)];
            total_hits += h;
            rank.emplace_back(h, l * experts_per_layer + e);
        }
    }
    std::stable_sort(rank.begin(), rank.end(),
                     [](const std::pair<uint64_t, int>& a, const std::pair<uint64_t, int>& b) {
                         if (a.first != b.first) return a.first < b.first;
                         return a.second < b.second;  // deterministic tie-break
                     });

    const size_t k_cold = std::min<size_t>(static_cast<size_t>(cold_slots), rank.size());
    res.cold_slots_selected = static_cast<int>(k_cold);
    res.resident_experts = static_cast<int>(total - k_cold);
    res.total_hits = total_hits;

    res.cold_orig_list.reserve(k_cold);
    res.cold_new_list.reserve(k_cold);
    uint64_t global_cold_hits = 0ULL;
    for (size_t i = 0; i < k_cold; ++i) {
        const uint64_t h = rank[i].first;
        const int id = rank[i].second;
        const int l = id / experts_per_layer;
        const int orig_e = id % experts_per_layer;
        const int new_e = use_inv ? inv_perm[static_cast<size_t>(l)][static_cast<size_t>(orig_e)] : orig_e;
        const size_t base = static_cast<size_t>(l) * static_cast<size_t>(experts_per_layer);
        res.is_cold_orig[base + static_cast<size_t>(orig_e)] = 1u;
        res.is_cold_new[base + static_cast<size_t>(new_e)] = 1u;
        res.cold_orig_list.emplace_back(l, orig_e);
        res.cold_new_list.emplace_back(l, new_e);
        res.per_layer_cold_count[static_cast<size_t>(l)] += 1;
        global_cold_hits += h;
    }
    res.global_cold_hits = global_cold_hits;

    // Upload order: hottest globally first -> coldest globally last.
    res.upload_order_new.reserve(total);
    for (size_t i = total; i > 0; --i) {
        const int id = rank[i - 1u].second;
        const int l = id / experts_per_layer;
        const int orig_e = id % experts_per_layer;
        const int new_e = use_inv ? inv_perm[static_cast<size_t>(l)][static_cast<size_t>(orig_e)] : orig_e;
        res.upload_order_new.emplace_back(l, new_e);
    }

    // Uniform per-layer cold baseline: (k_cold / L) + 1 for first (k_cold % L) layers.
    uint64_t uniform_cold_hits = 0ULL;
    if (k_cold > 0) {
        const size_t per_l = k_cold / static_cast<size_t>(num_layers);
        const size_t rem = k_cold % static_cast<size_t>(num_layers);
        std::vector<uint64_t> row(static_cast<size_t>(experts_per_layer), 0ULL);
        for (int l = 0; l < num_layers; ++l) {
            const size_t base = static_cast<size_t>(l) * static_cast<size_t>(experts_per_layer);
            for (int e = 0; e < experts_per_layer; ++e) {
                row[static_cast<size_t>(e)] = hits_orig[base + static_cast<size_t>(e)];
            }
            const size_t take = std::min<size_t>(
                per_l + (static_cast<size_t>(l) < rem ? 1u : 0u), row.size());
            std::nth_element(row.begin(), row.begin() + static_cast<ptrdiff_t>(take), row.end());
            for (size_t e = 0; e < take; ++e) uniform_cold_hits += row[e];
        }
    }
    res.uniform_cold_hits = uniform_cold_hits;

    if (total_hits > 0ULL) {
        res.global_cold_hit_pct =
            100.0 * static_cast<double>(global_cold_hits) / static_cast<double>(total_hits);
        res.uniform_cold_hit_pct =
            100.0 * static_cast<double>(uniform_cold_hits) / static_cast<double>(total_hits);
    }
    if (uniform_cold_hits > 0ULL) {
        res.reduction_vs_uniform_pct =
            100.0 * (1.0 - static_cast<double>(global_cold_hits) /
                               static_cast<double>(uniform_cold_hits));
    }
    if (global_cold_hits > 0ULL) {
        res.speedup_factor =
            static_cast<double>(uniform_cold_hits) / static_cast<double>(global_cold_hits);
    }
    res.ok = true;
    return res;
}

// Convenience overload: accepts counts in HotPerm new_e space + inv_perm, remaps to original,
// and executes global cold selection. Fails closed on any shape/bijection error.
template <typename CountT>
inline GlobalColdSelectionResult select_global_cold_from_new_counts(
    const std::vector<CountT>& counts_new,
    int num_layers,
    int experts_per_layer,
    int cold_slots,
    const std::vector<std::vector<int32_t>>& inv_perm)
{
    bool ok = false;
    std::string err;
    auto hits_orig = remap_counts_new_to_original(
        counts_new, num_layers, experts_per_layer, inv_perm, &ok, &err);
    if (!ok) {
        GlobalColdSelectionResult fail;
        fail.error = err;
        return fail;
    }
    return select_global_cold_experts(hits_orig, num_layers, experts_per_layer, cold_slots, inv_perm);
}

// Wave-147-D (H161C): HYBRID_MIN* Starvation-Proof Global Cold-Expert Floor.
// Reserves `min_per_layer` coldest experts in every layer first (sorted by hits asc, orig_e asc),
// then assigns the remaining `cold_slots - L * min_per_layer` slots globally by lowest hit count
// with exact deterministic tie-break (hits asc, l * E + orig_e asc).
// Fail-closed if L <= 0, E <= 0, cold_slots < 0, min_per_layer < 0, min_per_layer > E,
// or L * min_per_layer > cold_slots.
// Modifies ONLY residency metadata; 0 B extra VRAM, TVD = 0.
inline GlobalColdSelectionResult select_global_cold_experts_hybrid_min(
    const std::vector<uint64_t>& hits_orig,
    int num_layers,
    int experts_per_layer,
    int cold_slots,
    int min_per_layer,
    const std::vector<std::vector<int32_t>>& inv_perm = {})
{
    GlobalColdSelectionResult res;
    if (num_layers <= 0 || experts_per_layer <= 0 || cold_slots < 0 || min_per_layer < 0) {
        res.error = "w146c: invalid arguments for select_global_cold_experts_hybrid_min";
        return res;
    }
    if (min_per_layer > experts_per_layer) {
        res.error = "w146c: min_per_layer exceeds experts_per_layer";
        return res;
    }
    const int64_t reserved_floor =
        static_cast<int64_t>(num_layers) * static_cast<int64_t>(min_per_layer);
    if (reserved_floor > static_cast<int64_t>(cold_slots)) {
        res.error = "w146c: L * min_per_layer exceeds cold_slots (fail-closed)";
        return res;
    }
    const size_t total = static_cast<size_t>(num_layers) * static_cast<size_t>(experts_per_layer);
    if (hits_orig.size() != total) {
        res.error = "w146c: hits_orig size mismatch with L*E";
        return res;
    }
    const bool use_inv = !inv_perm.empty();
    if (use_inv && !validate_inv_perm(inv_perm, num_layers, experts_per_layer, &res.error)) {
        return res;
    }

    if (min_per_layer == 0) {
        return select_global_cold_experts(hits_orig, num_layers, experts_per_layer, cold_slots, inv_perm);
    }

    res.num_layers = num_layers;
    res.experts_per_layer = experts_per_layer;
    res.cold_slots_requested = cold_slots;
    res.is_cold_orig.assign(total, uint8_t{0});
    res.is_cold_new.assign(total, uint8_t{0});
    res.per_layer_cold_count.assign(static_cast<size_t>(num_layers), 0);

    const size_t k_cold = std::min<size_t>(static_cast<size_t>(cold_slots), total);
    res.cold_slots_selected = static_cast<int>(k_cold);
    res.resident_experts = static_cast<int>(total - k_cold);

    uint64_t total_hits = 0ULL;
    for (uint64_t h : hits_orig) total_hits += h;
    res.total_hits = total_hits;

    std::vector<std::pair<uint64_t, int>> selected;
    selected.reserve(k_cold);
    std::vector<uint8_t> taken(total, uint8_t{0});

    // Pass 1: reserve `min_per_layer` coldest experts per layer.
    std::vector<std::pair<uint64_t, int>> layer_rank(static_cast<size_t>(experts_per_layer));
    for (int l = 0; l < num_layers; ++l) {
        const size_t base = static_cast<size_t>(l) * static_cast<size_t>(experts_per_layer);
        for (int e = 0; e < experts_per_layer; ++e) {
            layer_rank[static_cast<size_t>(e)] = {
                hits_orig[base + static_cast<size_t>(e)],
                l * experts_per_layer + e
            };
        }
        std::stable_sort(layer_rank.begin(), layer_rank.end(),
                         [](const std::pair<uint64_t, int>& a, const std::pair<uint64_t, int>& b) {
                             if (a.first != b.first) return a.first < b.first;
                             return a.second < b.second;
                         });
        for (int i = 0; i < min_per_layer; ++i) {
            const auto& entry = layer_rank[static_cast<size_t>(i)];
            taken[static_cast<size_t>(entry.second)] = 1u;
            selected.push_back(entry);
        }
    }

    // Pass 2: assign remaining slots globally by ascending hit count (tie-break: l*E + orig_e).
    const size_t remaining = (k_cold > selected.size()) ? (k_cold - selected.size()) : 0u;
    if (remaining > 0u) {
        std::vector<std::pair<uint64_t, int>> pool;
        pool.reserve(total - selected.size());
        for (size_t id = 0; id < total; ++id) {
            if (!taken[id]) {
                pool.emplace_back(hits_orig[id], static_cast<int>(id));
            }
        }
        std::stable_sort(pool.begin(), pool.end(),
                         [](const std::pair<uint64_t, int>& a, const std::pair<uint64_t, int>& b) {
                             if (a.first != b.first) return a.first < b.first;
                             return a.second < b.second;
                         });
        for (size_t i = 0; i < remaining; ++i) {
            taken[static_cast<size_t>(pool[i].second)] = 1u;
            selected.push_back(pool[i]);
        }
    }

    // Sort selected cold list deterministically by (hits asc, l*E + orig_e asc).
    std::stable_sort(selected.begin(), selected.end(),
                     [](const std::pair<uint64_t, int>& a, const std::pair<uint64_t, int>& b) {
                         if (a.first != b.first) return a.first < b.first;
                         return a.second < b.second;
                     });

    res.cold_orig_list.reserve(k_cold);
    res.cold_new_list.reserve(k_cold);
    uint64_t global_cold_hits = 0ULL;
    for (const auto& entry : selected) {
        const uint64_t h = entry.first;
        const int id = entry.second;
        const int l = id / experts_per_layer;
        const int orig_e = id % experts_per_layer;
        const int new_e = use_inv ? inv_perm[static_cast<size_t>(l)][static_cast<size_t>(orig_e)] : orig_e;
        const size_t base = static_cast<size_t>(l) * static_cast<size_t>(experts_per_layer);
        res.is_cold_orig[base + static_cast<size_t>(orig_e)] = 1u;
        res.is_cold_new[base + static_cast<size_t>(new_e)] = 1u;
        res.cold_orig_list.emplace_back(l, orig_e);
        res.cold_new_list.emplace_back(l, new_e);
        res.per_layer_cold_count[static_cast<size_t>(l)] += 1;
        global_cold_hits += h;
    }
    res.global_cold_hits = global_cold_hits;

    // Upload order: resident experts hottest-first, then selected cold experts hottest->coldest.
    std::vector<std::pair<uint64_t, int>> resident_rank;
    resident_rank.reserve(total - k_cold);
    for (size_t id = 0; id < total; ++id) {
        if (!taken[id]) resident_rank.emplace_back(hits_orig[id], static_cast<int>(id));
    }
    std::stable_sort(resident_rank.begin(), resident_rank.end(),
                     [](const std::pair<uint64_t, int>& a, const std::pair<uint64_t, int>& b) {
                         if (a.first != b.first) return a.first < b.first;
                         return a.second < b.second;
                     });
    res.upload_order_new.reserve(total);
    for (size_t i = resident_rank.size(); i > 0; --i) {
        const int id = resident_rank[i - 1u].second;
        const int l = id / experts_per_layer;
        const int orig_e = id % experts_per_layer;
        const int new_e = use_inv ? inv_perm[static_cast<size_t>(l)][static_cast<size_t>(orig_e)] : orig_e;
        res.upload_order_new.emplace_back(l, new_e);
    }
    for (size_t i = selected.size(); i > 0; --i) {
        const int id = selected[i - 1u].second;
        const int l = id / experts_per_layer;
        const int orig_e = id % experts_per_layer;
        const int new_e = use_inv ? inv_perm[static_cast<size_t>(l)][static_cast<size_t>(orig_e)] : orig_e;
        res.upload_order_new.emplace_back(l, new_e);
    }

    // Uniform per-layer cold baseline.
    uint64_t uniform_cold_hits = 0ULL;
    if (k_cold > 0) {
        const size_t per_l = k_cold / static_cast<size_t>(num_layers);
        const size_t rem = k_cold % static_cast<size_t>(num_layers);
        std::vector<uint64_t> row(static_cast<size_t>(experts_per_layer), 0ULL);
        for (int l = 0; l < num_layers; ++l) {
            const size_t base = static_cast<size_t>(l) * static_cast<size_t>(experts_per_layer);
            for (int e = 0; e < experts_per_layer; ++e) {
                row[static_cast<size_t>(e)] = hits_orig[base + static_cast<size_t>(e)];
            }
            const size_t take = std::min<size_t>(
                per_l + (static_cast<size_t>(l) < rem ? 1u : 0u), row.size());
            std::nth_element(row.begin(), row.begin() + static_cast<ptrdiff_t>(take), row.end());
            for (size_t e = 0; e < take; ++e) uniform_cold_hits += row[e];
        }
    }
    res.uniform_cold_hits = uniform_cold_hits;

    if (total_hits > 0ULL) {
        res.global_cold_hit_pct =
            100.0 * static_cast<double>(global_cold_hits) / static_cast<double>(total_hits);
        res.uniform_cold_hit_pct =
            100.0 * static_cast<double>(uniform_cold_hits) / static_cast<double>(total_hits);
    }
    if (uniform_cold_hits > 0ULL) {
        res.reduction_vs_uniform_pct =
            100.0 * (1.0 - static_cast<double>(global_cold_hits) /
                               static_cast<double>(uniform_cold_hits));
    }
    if (global_cold_hits > 0ULL) {
        res.speedup_factor =
            static_cast<double>(uniform_cold_hits) / static_cast<double>(global_cold_hits);
    }
    res.ok = true;
    return res;
}

// Minimal, zero-dependency, no-regex loader for the "counts": [[...], ...] 2D array in a
// live_expert_hits_*.json file. Fails closed on missing/malformed arrays or non-uniform rows.
inline bool load_expert_hits_counts_json_minimal(
    const std::string& path,
    int expected_layers,
    int expected_experts,
    std::vector<uint64_t>& out_counts,
    std::string* err = nullptr)
{
    out_counts.clear();
    if (path.empty() || expected_layers <= 0 || expected_experts <= 0) {
        if (err) *err = "w146c: invalid hits JSON path or dimensions";
        return false;
    }
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        if (err) *err = "w146c: cannot open hits JSON: " + path;
        return false;
    }
    std::string buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    const std::string needle = "\"counts\"";
    size_t pos = buf.find(needle);
    if (pos == std::string::npos) {
        if (err) *err = "w146c: missing \"counts\" key in hits JSON";
        return false;
    }
    pos = buf.find('[', pos + needle.size());
    if (pos == std::string::npos) {
        if (err) *err = "w146c: missing outer '[' for counts array";
        return false;
    }
    ++pos;  // inside outer '['

    auto skip_ws = [&](size_t& p) {
        while (p < buf.size() && std::isspace(static_cast<unsigned char>(buf[p]))) ++p;
    };

    out_counts.reserve(static_cast<size_t>(expected_layers) * static_cast<size_t>(expected_experts));
    int layer_idx = 0;
    for (;;) {
        skip_ws(pos);
        if (pos >= buf.size()) {
            out_counts.clear();
            if (err) *err = "w146c: truncated counts array";
            return false;
        }
        if (buf[pos] == ']') {
            break;
        }
        if (buf[pos] != '[') {
            out_counts.clear();
            if (err) *err = "w146c: expected '[' for layer row";
            return false;
        }
        ++pos;
        int col = 0;
        for (;;) {
            skip_ws(pos);
            if (pos >= buf.size()) {
                out_counts.clear();
                if (err) *err = "w146c: truncated layer row";
                return false;
            }
            if (buf[pos] == ']') {
                ++pos;
                break;
            }
            if (!std::isdigit(static_cast<unsigned char>(buf[pos]))) {
                out_counts.clear();
                if (err) *err = "w146c: non-digit in counts row";
                return false;
            }
            uint64_t val = 0ULL;
            while (pos < buf.size() && std::isdigit(static_cast<unsigned char>(buf[pos]))) {
                const uint64_t d = static_cast<uint64_t>(buf[pos] - '0');
                if (val > (std::numeric_limits<uint64_t>::max() - d) / 10ULL) {
                    out_counts.clear();
                    if (err) *err = "w146c: uint64 overflow in counts row";
                    return false;
                }
                val = val * 10ULL + d;
                ++pos;
            }
            out_counts.push_back(val);
            ++col;
            skip_ws(pos);
            if (pos < buf.size() && buf[pos] == ',') {
                ++pos;
                continue;
            }
            if (pos < buf.size() && buf[pos] == ']') {
                ++pos;
                break;
            }
            out_counts.clear();
            if (err) *err = "w146c: expected ',' or ']' in counts row";
            return false;
        }
        if (col != expected_experts) {
            out_counts.clear();
            if (err) *err = "w146c: counts row width mismatch at layer " + std::to_string(layer_idx);
            return false;
        }
        ++layer_idx;
        skip_ws(pos);
        if (pos < buf.size() && buf[pos] == ',') {
            ++pos;
            continue;
        }
        if (pos < buf.size() && buf[pos] == ']') {
            break;
        }
        out_counts.clear();
        if (err) *err = "w146c: expected ',' or ']' between layers";
        return false;
    }
    if (layer_idx != expected_layers) {
        out_counts.clear();
        if (err) *err = "w146c: counts layer count mismatch";
        return false;
    }
    return true;
}

// =============================================================================
// N96-H37B: INT8_PER_RANK Footprint & 64-byte Per-Row Table Constants
// =============================================================================

inline constexpr size_t kB4PerRowTableSlots = 8u;
inline constexpr size_t kB4LiveSlots = 4u;
inline constexpr size_t kInt8LoRAHidden = 3072u;
inline constexpr size_t kInt8LoRARank = 8u;
inline constexpr size_t kInt8LoRALayers = 40u;
inline constexpr size_t kInt8LoRATargetsPerLayer = 4u;  // 160 targets/adapter
inline constexpr size_t kInt8LoRABytesPerTarget =
    2u * kInt8LoRAHidden * kInt8LoRARank * 1u + 2u * kInt8LoRARank * 2u;  // 49,184 B
inline constexpr size_t kInt8LoRABytesPerAdapter =
    kInt8LoRALayers * kInt8LoRATargetsPerLayer * kInt8LoRABytesPerTarget;  // 7,869,440 B (7.5048828125 MiB)

static_assert(kInt8LoRABytesPerAdapter == 7869440u,
              "H37B INT8_PER_RANK adapter bytes mismatch");

// Compute exact gfx1100 global_load CPOL bits [15:13] = (slc, glc, dlc).
inline constexpr uint32_t gfx1100_cpol_bits(bool slc, bool glc, bool dlc) noexcept {
    return (slc ? 4u : 0u) | (glc ? 2u : 0u) | (dlc ? 1u : 0u);
}

inline constexpr uint32_t kGfx1100CpolL2Only = gfx1100_cpol_bits(/*slc=*/true, /*glc=*/false, /*dlc=*/false);
static_assert(kGfx1100CpolL2Only == 4u, "slc=1, glc=0, dlc=0 encodes to CPOL=0b100 (0x8000 in word0)");

// Exact 64-byte single-cache-line pointer table layout (mirrors B4PerRowLoRAInt8Table in runtime_lora.cuh).
template <typename DescT>
struct alignas(64) PerRowPtrTable8 {
    const DescT* row_table[kB4PerRowTableSlots] = {
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr
    };

    constexpr bool is_slot_parked(size_t r) const noexcept {
        return (r >= kB4PerRowTableSlots) || (row_table[r] == nullptr);
    }

    constexpr size_t active_slot_count() const noexcept {
        size_t n = 0u;
        for (size_t r = 0; r < kB4PerRowTableSlots; ++r) {
            if (row_table[r] != nullptr) ++n;
        }
        return n;
    }
};

static_assert(sizeof(PerRowPtrTable8<void>) == 64, "PerRowPtrTable8 must be exact 64 bytes");
static_assert(alignof(PerRowPtrTable8<void>) == 64, "PerRowPtrTable8 must be 64-byte aligned");

// Check that a pre-capture H2D table update preserves graph key stability (0 extra HIP graph keys).
struct StableTableAddressGuard {
    uintptr_t pinned_device_addr = 0u;
    bool synced_before_capture = false;

    bool check_reuse(uintptr_t current_device_addr, bool h2d_synced) const noexcept {
        return (pinned_device_addr != 0u) &&
               (current_device_addr == pinned_device_addr) &&
               h2d_synced;
    }
};

} // namespace w146c
} // namespace nemochonk
} // namespace hf
