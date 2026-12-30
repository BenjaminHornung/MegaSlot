#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace hf {
namespace nemochonk {
namespace v4_ingraph {

// Pure C++20 decision, validation, and host-mirror helpers for Wave-83 Track 2:
//   - v_sampled_commit_ring (NEFON_V4_SAMPLED_INGRAPH_COMMIT, default 0):
//     In-graph sampled DICE verification + ring/DeltaLog commit on V4 turns.
//   - Static device-side nowait_bias table (<= 128 hesitation token IDs) keeping
//     in-graph sampled commit active during [THINK] with exact TVD=0.
//   - Optional DH16 draft-side matching hesitation bias (NEFON_DH16_NOWAIT_BIAS, default 0).
//
// Zero-dependency header shared between nemochonk_engine.cu and CPU unit tests.

inline constexpr int32_t kMaxStaticNowaitBiasTokens = 128;
// Supports 16K, 20K, and 24K draft heads (<= uint16_t max and <= 64 KiB/CU FP32 LDS in stage1).
inline constexpr uint32_t kDh16NowaitMaxRows = 24576u;

struct NowaitBiasMatch {
    bool  ingraph_ok = false;
    float strength   = 0.0f; // 0.0f when no bias active, else uniform negative delta (-nowait_bias)
};

inline bool prepare_static_nowait_table(
    const std::vector<int32_t>& raw_ids,
    int32_t vocab_size,
    std::vector<int32_t>& out_sorted_ids)
{
    out_sorted_ids.clear();
    if (vocab_size <= 0 || raw_ids.empty()) {
        return raw_ids.empty();
    }
    std::vector<int32_t> tmp;
    tmp.reserve(raw_ids.size());
    for (int32_t tid : raw_ids) {
        if (tid >= 0 && tid < vocab_size) {
            tmp.push_back(tid);
        }
    }
    std::sort(tmp.begin(), tmp.end());
    tmp.erase(std::unique(tmp.begin(), tmp.end()), tmp.end());
    if (static_cast<int32_t>(tmp.size()) > kMaxStaticNowaitBiasTokens) {
        return false; // Fail closed: fall back to out-of-graph bias kernel.
    }
    out_sorted_ids = std::move(tmp);
    return true;
}

inline void build_dh16_nowait_local_ids(
    const std::vector<int32_t>& sorted_global_ids,
    const std::vector<uint32_t>& dh16_local_to_global,
    std::vector<uint16_t>& out_local_ids)
{
    out_local_ids.clear();
    if (sorted_global_ids.empty() || dh16_local_to_global.empty() ||
        dh16_local_to_global.size() > kDh16NowaitMaxRows) {
        return;
    }
    for (size_t li = 0; li < dh16_local_to_global.size(); ++li) {
        const uint32_t gid = dh16_local_to_global[li];
        if (std::binary_search(sorted_global_ids.begin(), sorted_global_ids.end(),
                               static_cast<int32_t>(gid))) {
            out_local_ids.push_back(static_cast<uint16_t>(li));
            if (static_cast<int32_t>(out_local_ids.size()) >= kMaxStaticNowaitBiasTokens) {
                break;
            }
        }
    }
}

// Returns {true, 0.0f} when sp has neither penalties nor logit biases.
// Returns {true, neg} (neg < 0.0f) iff sp has no penalties and its logit_bias list is
// EXACTLY the registered sorted static hesitation table (with optional omission of
// banned_tok / banned_tok2, matching NoWaitBiasController::append_active_biases), with
// no duplicates and one identical finite negative strength on every entry.
// Any penalty, custom user bias, duplicate ID, positive think_close_ramp boost, or
// mismatch returns {false, 0.0f} (fail closed to the out-of-graph sampler path).
inline NowaitBiasMatch match_static_nowait_bias(
    const int32_t* bias_ids,
    const float*   bias_vals,
    int            n_bias,
    bool           has_penalties,
    const int32_t* table_ids,
    int            table_count,
    int32_t        banned_tok,
    int32_t        banned_tok2) noexcept
{
    if (has_penalties) {
        return {false, 0.0f};
    }
    if (n_bias <= 0) {
        return {true, 0.0f};
    }
    if (bias_ids == nullptr || bias_vals == nullptr ||
        table_ids == nullptr || table_count <= 0 || table_count > kMaxStaticNowaitBiasTokens ||
        n_bias > table_count) {
        return {false, 0.0f};
    }

    uint64_t seen_lo = 0ULL;
    uint64_t seen_hi = 0ULL;
    float uniform_neg = 0.0f;
    uint32_t uniform_bits = 0u;
    bool have_val = false;

    for (int i = 0; i < n_bias; ++i) {
        const float v = bias_vals[i];
        if (!std::isfinite(v) || !(v < 0.0f)) {
            return {false, 0.0f};
        }
        uint32_t vbits = 0u;
        std::memcpy(&vbits, &v, sizeof(uint32_t));
        if (!have_val) {
            uniform_neg = v;
            uniform_bits = vbits;
            have_val = true;
        } else if (vbits != uniform_bits) {
            return {false, 0.0f};
        }

        const int32_t tid = bias_ids[i];
        int lo = 0;
        int hi = table_count - 1;
        int found = -1;
        while (lo <= hi) {
            const int mid = lo + ((hi - lo) >> 1);
            const int32_t mv = table_ids[mid];
            if (mv == tid) {
                found = mid;
                break;
            }
            if (mv < tid) lo = mid + 1;
            else hi = mid - 1;
        }
        if (found < 0) {
            return {false, 0.0f};
        }
        if (found < 64) {
            const uint64_t bit = uint64_t{1} << found;
            if ((seen_lo & bit) != 0ULL) return {false, 0.0f};
            seen_lo |= bit;
        } else {
            const uint64_t bit = uint64_t{1} << (found - 64);
            if ((seen_hi & bit) != 0ULL) return {false, 0.0f};
            seen_hi |= bit;
        }
    }

    if (!have_val) {
        return {false, 0.0f};
    }

    // Verify every non-banned entry in the registered table is present.
    for (int j = 0; j < table_count; ++j) {
        const bool seen = (j < 64)
            ? ((seen_lo & (uint64_t{1} << j)) != 0ULL)
            : ((seen_hi & (uint64_t{1} << (j - 64))) != 0ULL);
        if (!seen) {
            const int32_t tid = table_ids[j];
            if (tid != banned_tok && tid != banned_tok2) {
                return {false, 0.0f};
            }
        }
    }
    return {true, uniform_neg};
}

struct V4SampledCommitRingInput {
    bool enabled = false;
    bool wy_ready = false;
    bool wy_shadow_single_active = false;
    bool v_mtp_spec = false;
    bool step_v4_macro_r2 = false;
    bool has_argmax_out = false;
    bool has_in_graph_sp = false;
    bool sp_ingraph_bias_ok = false;
    bool return_or_caller_logits = false;
    float bias_strength = 0.0f;
    bool rwf_or_wiener_active = false;
    int  draft_k = 0;               // M - 1
    int  max_spec_k = 0;
    bool has_sample_bufs = false;   // d_sample_out_, d/h_sample_draft_ids_, d/h_sample_row_seeds_
    bool has_ring_slot_ptr = false; // d_gdp_ring_slot_
    int  ring_slots = 0;
    bool deltalog_active = false;
    bool has_deltalog_bufs = false; // d_gdp_deltalog_ && d_gdp_state_
    int  deltalog_max_drafts = 0;
    bool deltalog_shape_ok = false; // QK_H==V_H, DK==128, DV==64, 1<=R<=8, conv_k>1
};

inline constexpr bool v_sampled_commit_ring_eligible(const V4SampledCommitRingInput& in) noexcept {
    if (!in.enabled || in.wy_ready || in.wy_shadow_single_active) return false;
    if (!in.v_mtp_spec || in.step_v4_macro_r2 || in.has_argmax_out) return false;
    if (!in.has_in_graph_sp || !in.sp_ingraph_bias_ok) return false;
    if (in.bias_strength != 0.0f && in.return_or_caller_logits) return false;
    if (in.rwf_or_wiener_active) return false;
    if (in.draft_k < 0 || in.draft_k > in.max_spec_k) return false;
    if (!in.has_sample_bufs || !in.has_ring_slot_ptr) return false;
    if (in.ring_slots > 1) return true;
    return in.deltalog_active && in.has_deltalog_bufs &&
           in.deltalog_shape_ok && (in.draft_k <= in.deltalog_max_drafts);
}

inline constexpr int32_t count_accepted_sampled_host(const int32_t* accepted_flags, int K) noexcept {
    if (accepted_flags == nullptr || K <= 0) return 0;
    int32_t n_acc = 0;
    while (n_acc < K && accepted_flags[n_acc] != 0) {
        ++n_acc;
    }
    return n_acc;
}

inline constexpr int32_t advance_ring_slot_host(
    int32_t old_slot,
    int32_t n_acc,
    int32_t ring_slots) noexcept
{
    return (ring_slots > 1) ? ((old_slot + n_acc) % ring_slots) : old_slot;
}

} // namespace v4_ingraph
} // namespace nemochonk
} // namespace hf
