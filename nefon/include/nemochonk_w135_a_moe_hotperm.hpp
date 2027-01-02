#pragma once

// Wave-135-A (CONTRACT_12a): Load-time 100% TVD=0 frequency-ordered expert +
// router-column permutation planner for intra-layer L3 locality.
// 0 B extra VRAM, 0 kernel changes, default OFF, 0 external deps.
//
// CONTRACT_12(b): exact integer Iso-Byte 2.0b hot-upgrade budget verifier
// (196,608 B/half-bit/matrix, cold ∩ hot_upgrade == ∅, spent + kv_reserve <= freed).
//
// Reference: /home/hornung/AI/scratch/CONTRACT_12_N60_HOTPERM_TVD0_AND_ISOBYTE_UPGRADE.md
// Python source of truth (semantics): scripts/plan_core_v8_hotperm_and_isobyte_upgrade.py
// Tags: [C] code/constant, [M] real 600.7M live hits JSON, [SIM] budget arithmetic.

#include "json.hpp"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nemochonk::w135a {

inline constexpr uint64_t kMinLiveHits = 20000000ULL;  // CONTRACT_12(c): N_min >= 20M
inline constexpr uint64_t kQuantumBytesPerHalfBitPerMatrix = 196608ULL;  // Q
inline constexpr uint64_t kMatrixOverheadBytes = 9732ULL;  // OV
inline constexpr uint32_t kMatricesPerExpert = 2U;        // w1 + w2
inline constexpr uint64_t kColdBytesPerExpert =
    kMatricesPerExpert * kMatrixOverheadBytes + 4ULL * kQuantumBytesPerHalfBitPerMatrix;  // 805896 (1.0/1.0 bpw)

struct HotpermPlan {
    int num_layers = 0;
    int num_experts = 0;
    uint64_t total_hits = 0;
    // perm[layer][new_e] = old_e (descending live hits, tie-break ascending old_e)
    std::vector<std::vector<int32_t>> perm;
    // inv_perm[layer][old_e] = new_e (exact bijection)
    std::vector<std::vector<int32_t>> inv_perm;
    // Top-K cumulative hit mass in the contiguous prefix of the permuted order.
    double top32_pct = 0.0;
    double top64_pct = 0.0;
    // Per-layer Top-K % (for audit/reporting).
    std::vector<double> layer_top32_pct;
    std::vector<double> layer_top64_pct;
    bool low_hits_override = false;
};

struct IsoByteBudgetInput {
    // Flat expert ids in [0, num_layers*num_experts). Duplicates/out-of-range fail closed.
    std::vector<int32_t> cold_ids;
    std::vector<int32_t> hot_upgrade_ids;
    std::vector<int32_t> high_hessian_ids;  // protected; cold ∩ high_hessian must be empty
    uint64_t freed_bytes = 0;
    uint64_t spent_bytes = 0;
    uint64_t kv_reserve_bytes = 0;
    int32_t num_layers = 0;
    int32_t num_experts = 0;
};

struct IsoByteBudgetResult {
    bool ok = false;
    bool disjoint_cold_hot = false;
    bool disjoint_cold_high_hessian = false;
    bool budget_ok = false;
    uint64_t freed_bytes = 0;
    uint64_t spent_bytes = 0;
    uint64_t kv_reserve_bytes = 0;
    uint64_t remaining_bytes = 0;  // freed - (spent + kv_reserve), valid only when budget_ok
    std::string error;
};

inline std::string hotperm_err(const std::string& msg) {
    return std::string("W135-A hotperm: ") + msg;
}

inline bool read_file_to_string(const std::string& path, std::string* out, std::string* err) {
    if (!out) {
        if (err) *err = hotperm_err("internal: null out");
        return false;
    }
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        if (err) *err = hotperm_err("cannot open hits JSON: " + path);
        return false;
    }
    f.seekg(0, std::ios::end);
    const std::streamoff n = f.tellg();
    if (n < 0) {
        if (err) *err = hotperm_err("cannot stat hits JSON: " + path);
        return false;
    }
    out->assign(static_cast<size_t>(n), '\0');
    f.seekg(0, std::ios::beg);
    if (n > 0) f.read(out->data(), n);
    if (!f.good() && !f.eof()) {
        if (err) *err = hotperm_err("cannot read hits JSON: " + path);
        return false;
    }
    return true;
}

inline bool parse_u64_json(const nlohmann::json& j, const char* key, uint64_t* out, std::string* err) {
    if (!j.contains(key)) {
        if (err) *err = hotperm_err(std::string("missing key: ") + key);
        return false;
    }
    const auto& v = j.at(key);
    if (!v.is_number_unsigned() && !v.is_number_integer()) {
        if (err) *err = hotperm_err(std::string("key must be integer: ") + key);
        return false;
    }
    if (v.is_number_integer() && v.get<int64_t>() < 0) {
        if (err) *err = hotperm_err(std::string("key must be non-negative: ") + key);
        return false;
    }
    // nlohmann may store unsigned as number_unsigned; get<uint64_t> is safe for non-negative ints.
    const uint64_t val = v.get<uint64_t>();
    *out = val;
    return true;
}

inline bool parse_i32_json(const nlohmann::json& j, const char* key, int32_t* out, std::string* err) {
    uint64_t tmp = 0;
    if (!parse_u64_json(j, key, &tmp, err)) return false;
    if (tmp > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        if (err) *err = hotperm_err(std::string("key out of int32 range: ") + key);
        return false;
    }
    *out = static_cast<int32_t>(tmp);
    return true;
}

inline bool validate_id_list(const std::vector<int32_t>& ids,
                             const char* name,
                             int32_t n_total,
                             std::vector<uint8_t>* seen_out,
                             std::string* err) {
    if (n_total < 0) {
        if (err) *err = hotperm_err(std::string(name) + ": negative id space");
        return false;
    }
    std::vector<uint8_t> seen(static_cast<size_t>(n_total), uint8_t{0});
    for (size_t i = 0; i < ids.size(); ++i) {
        const int32_t v = ids[i];
        if (v < 0 || v >= n_total) {
            if (err) *err = hotperm_err(std::string(name) + ": id out of range: " + std::to_string(v));
            return false;
        }
        const size_t uv = static_cast<size_t>(v);
        if (seen[uv]) {
            if (err) *err = hotperm_err(std::string(name) + ": duplicate id: " + std::to_string(v));
            return false;
        }
        seen[uv] = uint8_t{1};
    }
    if (seen_out) *seen_out = std::move(seen);
    return true;
}

inline bool verify_isobyte_budget_2p0b(const IsoByteBudgetInput& in,
                                       IsoByteBudgetResult* out,
                                       std::string* err) {
    IsoByteBudgetResult res;
    res.freed_bytes = in.freed_bytes;
    res.spent_bytes = in.spent_bytes;
    res.kv_reserve_bytes = in.kv_reserve_bytes;

    if (in.num_layers < 0 || in.num_experts < 0) {
        res.error = hotperm_err("iso-byte: negative dimensions");
        if (err) *err = res.error;
        if (out) *out = res;
        return false;
    }
    const int64_t n_total64 = static_cast<int64_t>(in.num_layers) * static_cast<int64_t>(in.num_experts);
    if (n_total64 < 0 || n_total64 > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
        res.error = hotperm_err("iso-byte: invalid id space");
        if (err) *err = res.error;
        if (out) *out = res;
        return false;
    }
    const int32_t n_total = static_cast<int32_t>(n_total64);

    std::vector<uint8_t> cold_seen;
    std::vector<uint8_t> hot_seen;
    std::vector<uint8_t> hh_seen;
    std::string local_err;
    if (!validate_id_list(in.cold_ids, "cold_ids", n_total, &cold_seen, &local_err) ||
        !validate_id_list(in.hot_upgrade_ids, "hot_upgrade_ids", n_total, &hot_seen, &local_err) ||
        !validate_id_list(in.high_hessian_ids, "high_hessian_ids", n_total, &hh_seen, &local_err)) {
        res.error = local_err;
        if (err) *err = res.error;
        if (out) *out = res;
        return false;
    }

    res.disjoint_cold_hot = true;
    res.disjoint_cold_high_hessian = true;
    for (size_t i = 0; i < in.hot_upgrade_ids.size(); ++i) {
        const int32_t id = in.hot_upgrade_ids[i];
        if (id >= 0 && static_cast<size_t>(id) < cold_seen.size() && cold_seen[static_cast<size_t>(id)]) {
            res.disjoint_cold_hot = false;
            res.error = hotperm_err("iso-byte: cold ∩ hot_upgrade not empty (id=" + std::to_string(id) + ")");
            if (err) *err = res.error;
            if (out) *out = res;
            return false;
        }
    }
    for (size_t i = 0; i < in.high_hessian_ids.size(); ++i) {
        const int32_t id = in.high_hessian_ids[i];
        if (id >= 0 && static_cast<size_t>(id) < cold_seen.size() && cold_seen[static_cast<size_t>(id)]) {
            res.disjoint_cold_high_hessian = false;
            res.error = hotperm_err("iso-byte: cold ∩ high_hessian not empty (id=" + std::to_string(id) + ")");
            if (err) *err = res.error;
            if (out) *out = res;
            return false;
        }
    }

    // Budget: spent + kv_reserve <= freed (exact unsigned arithmetic, overflow-safe).
    if (in.kv_reserve_bytes > std::numeric_limits<uint64_t>::max() - in.spent_bytes) {
        res.budget_ok = false;
        res.error = hotperm_err("iso-byte: spent + kv_reserve overflows uint64");
        if (err) *err = res.error;
        if (out) *out = res;
        return false;
    }
    const uint64_t need = in.spent_bytes + in.kv_reserve_bytes;
    if (need > in.freed_bytes) {
        res.budget_ok = false;
        res.error = hotperm_err("iso-byte: spent + kv_reserve > freed (" +
                                std::to_string(need) + " > " + std::to_string(in.freed_bytes) + ")");
        if (err) *err = res.error;
        if (out) *out = res;
        return false;
    }
    res.budget_ok = true;
    res.remaining_bytes = in.freed_bytes - need;
    res.ok = true;
    if (out) *out = res;
    return true;
}

inline bool build_hotperm_plan_from_hits_json(const std::string& path,
                                              int expected_layers,
                                              int expected_experts,
                                              HotpermPlan* out,
                                              std::string* err,
                                              bool allow_synthetic_low_hits = false) {
    if (!out) {
        if (err) *err = hotperm_err("internal: null out");
        return false;
    }
    *out = HotpermPlan{};
    if (expected_layers <= 0 || expected_experts <= 0) {
        if (err) *err = hotperm_err("expected dimensions must be positive");
        return false;
    }

    std::string text;
    if (!read_file_to_string(path, &text, err)) return false;

    nlohmann::json j;
    try {
        j = nlohmann::json::parse(text);
    } catch (const std::exception& e) {
        if (err) *err = hotperm_err(std::string("JSON parse error: ") + e.what());
        return false;
    }
    if (!j.is_object()) {
        if (err) *err = hotperm_err("hits JSON root must be an object");
        return false;
    }

    int32_t total_layers = 0;
    int32_t experts_per_layer = 0;
    uint64_t total_hits_decl = 0;
    if (!parse_i32_json(j, "total_layers", &total_layers, err)) return false;
    if (!parse_i32_json(j, "experts_per_layer", &experts_per_layer, err)) return false;
    if (!parse_u64_json(j, "total_hits", &total_hits_decl, err)) return false;

    if (total_layers != expected_layers) {
        if (err) *err = hotperm_err("total_layers mismatch: json=" + std::to_string(total_layers) +
                                    " expected=" + std::to_string(expected_layers));
        return false;
    }
    if (experts_per_layer != expected_experts) {
        if (err) *err = hotperm_err("experts_per_layer mismatch: json=" + std::to_string(experts_per_layer) +
                                    " expected=" + std::to_string(expected_experts));
        return false;
    }

    if (!j.contains("counts") || !j.at("counts").is_array()) {
        if (err) *err = hotperm_err("missing or invalid 'counts' array");
        return false;
    }
    const auto& counts = j.at("counts");
    if (static_cast<int32_t>(counts.size()) != total_layers) {
        if (err) *err = hotperm_err("counts layer count mismatch: got " + std::to_string(counts.size()));
        return false;
    }

    // Parse and validate matrix; compute exact total_hits from counts.
    std::vector<std::vector<uint64_t>> mat(static_cast<size_t>(total_layers),
                                           std::vector<uint64_t>(static_cast<size_t>(experts_per_layer), 0ULL));
    uint64_t total_hits_sum = 0;
    for (int32_t l = 0; l < total_layers; ++l) {
        const auto& row = counts[static_cast<size_t>(l)];
        if (!row.is_array()) {
            if (err) *err = hotperm_err("counts[" + std::to_string(l) + "] is not an array");
            return false;
        }
        if (static_cast<int32_t>(row.size()) != experts_per_layer) {
            if (err) *err = hotperm_err("counts[" + std::to_string(l) + "] width mismatch: got " +
                                        std::to_string(row.size()) + " expected " + std::to_string(experts_per_layer));
            return false;
        }
        for (int32_t e = 0; e < experts_per_layer; ++e) {
            const auto& v = row[static_cast<size_t>(e)];
            if (!v.is_number_unsigned() && !v.is_number_integer()) {
                if (err) *err = hotperm_err("counts[" + std::to_string(l) + "][" + std::to_string(e) + "] not integer");
                return false;
            }
            if (v.is_number_integer() && v.get<int64_t>() < 0) {
                if (err) *err = hotperm_err("counts[" + std::to_string(l) + "][" + std::to_string(e) + "] negative");
                return false;
            }
            const uint64_t hv = v.get<uint64_t>();
            mat[static_cast<size_t>(l)][static_cast<size_t>(e)] = hv;
            if (total_hits_sum > std::numeric_limits<uint64_t>::max() - hv) {
                if (err) *err = hotperm_err("total_hits sum overflow");
                return false;
            }
            total_hits_sum += hv;
        }
    }

    // Fail-closed on inconsistent total_hits declaration.
    if (total_hits_sum != total_hits_decl) {
        if (err) *err = hotperm_err("total_hits mismatch: counts_sum=" + std::to_string(total_hits_sum) +
                                    " json.total_hits=" + std::to_string(total_hits_decl));
        return false;
    }

    if (total_hits_sum < kMinLiveHits && !allow_synthetic_low_hits) {
        if (err) *err = hotperm_err("insufficient live hits: " + std::to_string(total_hits_sum) +
                                    " < N_min " + std::to_string(kMinLiveHits) +
                                    " (set allow_synthetic_low_hits only for unit tests)");
        return false;
    }

    out->num_layers = total_layers;
    out->num_experts = experts_per_layer;
    out->total_hits = total_hits_sum;
    out->low_hits_override = (total_hits_sum < kMinLiveHits);
    out->perm.assign(static_cast<size_t>(total_layers), std::vector<int32_t>(static_cast<size_t>(experts_per_layer), 0));
    out->inv_perm.assign(static_cast<size_t>(total_layers), std::vector<int32_t>(static_cast<size_t>(experts_per_layer), -1));
    out->layer_top32_pct.assign(static_cast<size_t>(total_layers), 0.0);
    out->layer_top64_pct.assign(static_cast<size_t>(total_layers), 0.0);

    // Build per-layer permutation: descending hits, tie-break ascending original expert id.
    uint64_t top32_hits_all = 0;
    uint64_t top64_hits_all = 0;
    for (int32_t l = 0; l < total_layers; ++l) {
        std::vector<int32_t>& p = out->perm[static_cast<size_t>(l)];
        std::vector<int32_t>& inv = out->inv_perm[static_cast<size_t>(l)];
        std::iota(p.begin(), p.end(), 0);
        const auto& row = mat[static_cast<size_t>(l)];
        std::stable_sort(p.begin(), p.end(), [&](int32_t a, int32_t b) {
            const uint64_t ha = row[static_cast<size_t>(a)];
            const uint64_t hb = row[static_cast<size_t>(b)];
            if (ha != hb) return ha > hb;  // descending hits
            return a < b;                  // tie-break ascending original id
        });

        // Bijection checks.
        std::fill(inv.begin(), inv.end(), int32_t{-1});
        for (int32_t new_e = 0; new_e < experts_per_layer; ++new_e) {
            const int32_t old_e = p[static_cast<size_t>(new_e)];
            if (old_e < 0 || old_e >= experts_per_layer) {
                if (err) *err = hotperm_err("perm out of range at layer " + std::to_string(l));
                return false;
            }
            if (inv[static_cast<size_t>(old_e)] != -1) {
                if (err) *err = hotperm_err("perm not bijection (duplicate) at layer " + std::to_string(l));
                return false;
            }
            inv[static_cast<size_t>(old_e)] = new_e;
        }
        for (int32_t e = 0; e < experts_per_layer; ++e) {
            if (inv[static_cast<size_t>(e)] < 0) {
                if (err) *err = hotperm_err("perm not bijection (missing) at layer " + std::to_string(l));
                return false;
            }
            const int32_t new_e = inv[static_cast<size_t>(e)];
            if (p[static_cast<size_t>(new_e)] != e) {
                if (err) *err = hotperm_err("inv_perm inconsistent at layer " + std::to_string(l) +
                                            " expert " + std::to_string(e));
                return false;
            }
        }

        uint64_t layer_total = 0;
        uint64_t layer_top32 = 0;
        uint64_t layer_top64 = 0;
        for (int32_t new_e = 0; new_e < experts_per_layer; ++new_e) {
            const uint64_t hv = row[static_cast<size_t>(p[static_cast<size_t>(new_e)])];
            layer_total += hv;
            if (new_e < 32) layer_top32 += hv;
            if (new_e < 64) layer_top64 += hv;
        }
        top32_hits_all += layer_top32;
        top64_hits_all += layer_top64;
        out->layer_top32_pct[static_cast<size_t>(l)] =
            (layer_total > 0) ? (100.0 * static_cast<double>(layer_top32) / static_cast<double>(layer_total)) : 0.0;
        out->layer_top64_pct[static_cast<size_t>(l)] =
            (layer_total > 0) ? (100.0 * static_cast<double>(layer_top64) / static_cast<double>(layer_total)) : 0.0;
    }

    out->top32_pct = (total_hits_sum > 0)
        ? (100.0 * static_cast<double>(top32_hits_all) / static_cast<double>(total_hits_sum)) : 0.0;
    out->top64_pct = (total_hits_sum > 0)
        ? (100.0 * static_cast<double>(top64_hits_all) / static_cast<double>(total_hits_sum)) : 0.0;

    return true;
}

// Convenience overload for tests / callers that prefer exceptions off but no err string plumbing.
inline HotpermPlan load_hotperm_plan_or_throw(const std::string& path,
                                              int expected_layers,
                                              int expected_experts,
                                              bool allow_synthetic_low_hits = false) {
    HotpermPlan plan;
    std::string err;
    if (!build_hotperm_plan_from_hits_json(path, expected_layers, expected_experts, &plan, &err, allow_synthetic_low_hits)) {
        throw std::runtime_error(err.empty() ? hotperm_err("unknown error") : err);
    }
    return plan;
}

// Apply permutation to a row-major [num_experts, row_stride] matrix (e.g. BF16 gate weights).
// out[new_e, d] = in[perm[new_e], d]
template <typename T>
inline void gather_rows_by_perm(const T* in,
                                T* out,
                                int32_t num_experts,
                                size_t row_stride_elems,
                                const std::vector<int32_t>& perm) {
    if (!in || !out || num_experts <= 0) return;
    if (static_cast<size_t>(num_experts) != perm.size()) {
        throw std::runtime_error(hotperm_err("gather_rows_by_perm: perm size mismatch"));
    }
    for (int32_t new_e = 0; new_e < num_experts; ++new_e) {
        const int32_t old_e = perm[static_cast<size_t>(new_e)];
        if (old_e < 0 || old_e >= num_experts) {
            throw std::runtime_error(hotperm_err("gather_rows_by_perm: perm out of range"));
        }
        const T* src = in + static_cast<size_t>(old_e) * row_stride_elems;
        T* dst = out + static_cast<size_t>(new_e) * row_stride_elems;
        std::copy(src, src + row_stride_elems, dst);
    }
}

// Apply permutation to a vector indexed by expert id.
// out[new_e] = in[perm[new_e]]
template <typename T>
inline std::vector<T> gather_vector_by_perm(const std::vector<T>& in,
                                            const std::vector<int32_t>& perm) {
    if (in.size() != perm.size()) {
        throw std::runtime_error(hotperm_err("gather_vector_by_perm: size mismatch"));
    }
    std::vector<T> out(in.size());
    for (size_t new_e = 0; new_e < perm.size(); ++new_e) {
        const int32_t old_e = perm[new_e];
        if (old_e < 0 || static_cast<size_t>(old_e) >= in.size()) {
            throw std::runtime_error(hotperm_err("gather_vector_by_perm: perm out of range"));
        }
        out[new_e] = in[static_cast<size_t>(old_e)];
    }
    return out;
}

// Map a flat counts vector indexed by [layer, new_e] back to original expert ids
// so [layer, old_e] = counts_new[layer, inv_perm[layer][old_e]].
template <typename T>
inline std::vector<T> remap_counts_new_to_original(
    const std::vector<T>& counts_new,
    int32_t num_layers,
    int32_t num_experts,
    const std::vector<std::vector<int32_t>>& inv_perm) {
    const size_t expected = static_cast<size_t>(num_layers) * static_cast<size_t>(num_experts);
    if (counts_new.size() != expected) return counts_new;
    if (static_cast<size_t>(num_layers) != inv_perm.size()) return counts_new;
    std::vector<T> out(expected, T{});
    for (int32_t l = 0; l < num_layers; ++l) {
        const auto& inv = inv_perm[static_cast<size_t>(l)];
        if (static_cast<size_t>(num_experts) != inv.size()) return counts_new;
        for (int32_t old_e = 0; old_e < num_experts; ++old_e) {
            const int32_t new_e = inv[static_cast<size_t>(old_e)];
            if (new_e < 0 || new_e >= num_experts) return counts_new;
            out[static_cast<size_t>(l) * static_cast<size_t>(num_experts) + static_cast<size_t>(old_e)] =
                counts_new[static_cast<size_t>(l) * static_cast<size_t>(num_experts) + static_cast<size_t>(new_e)];
        }
    }
    return out;
}

}  // namespace nemochonk::w135a

namespace hf::nemochonk {
namespace w135a = ::nemochonk::w135a;
}  // namespace hf::nemochonk
