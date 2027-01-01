#pragma once

#include "nemochonk_v4_ingraph_dice_nowait.hpp"
#include "nemochonk_w128_a_pkt_indexer.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <utility>

namespace hf::nemochonk::w128b {

inline constexpr int   kB4PktSamplerMaxRows  = 16;
inline constexpr int   kB4PktSamplerMaxSlots = 8;
inline constexpr float kB4HardBanThreshold   = -1e29f;

inline constexpr uint32_t kB4SampleFlagGreedy  = 1u << 0;
inline constexpr uint32_t kB4SampleFlagDice    = 1u << 1;
inline constexpr uint32_t kB4SampleFlagHasTopK = 1u << 2;
inline constexpr uint32_t kB4SampleFlagHasTopP = 1u << 3;
inline constexpr uint32_t kB4SampleFlagHasMinP = 1u << 4;

struct alignas(16) B4RowSampleParam {
    uint64_t rng_seed = 0;     // Slot RNG seed (paired with row_k for exact per-slot & DICE hash parity)
    float    temperature = 0;  // Sampling temperature (<= 1e-6f => greedy)
    float    inv_temp = 1.0f;  // greedy ? 1.0f : (1.0f / temperature)
    float    top_p = 1.0f;     // Nucleus threshold in (0, 1)
    float    min_p = 0.0f;     // Min-p threshold in (0, 1)
    int32_t  top_k = 0;        // Top-k cap in (0, V)
    int32_t  row_k = 0;        // Slot-local row offset k in [0..slot_dk[b]]
    uint32_t flags = 0;        // Bitmask of kB4SampleFlag*
    int32_t  ban_a = -1;       // Wave-130C: per-row hard-ban token A (-1 = none)
    int32_t  ban_b = -1;       // Wave-130C: per-row hard-ban token B (-1 = none)
    uint32_t _pad0 = 0;        // Explicit zero padding
};
static_assert(sizeof(B4RowSampleParam) == 48u);
static_assert(alignof(B4RowSampleParam) == 16u);
static_assert(std::is_trivially_copyable_v<B4RowSampleParam>);

struct B4SlotSampleInput {
    float    temperature = 0.0f;
    float    top_p = 1.0f;
    float    min_p = 0.0f;
    int32_t  top_k = 0;
    uint64_t rng_seed = 0;
    int32_t  ban_a = -1;
    int32_t  ban_b = -1;
};

struct B4SlotBiasInput {
    const int32_t* bias_ids = nullptr;
    const float*   bias_vals = nullptr;
    int            num_bias = 0;
};

struct B4PktRowBansPlan {
    bool    ingraph_ok = false;              // true iff every slot fits <=2 hard bans + optional static nowait_bias
    bool    any_hard_ban = false;            // true iff at least one slot has a hard ban (>= 0)
    bool    hetero_hard_bans = false;        // true iff slots have differing hard-ban pairs
    bool    any_nowait_nonzero = false;      // true iff at least one slot has static nowait_bias < 0
    bool    nowait_uniform = false;          // true iff all slots share identical nowait_bias < 0
    float   nowait_uniform_strength = 0.0f;
    int32_t slot_ban_a[kB4PktSamplerMaxSlots] = {-1, -1, -1, -1, -1, -1, -1, -1};
    int32_t slot_ban_b[kB4PktSamplerMaxSlots] = {-1, -1, -1, -1, -1, -1, -1, -1};
    float   slot_nowait_strength[kB4PktSamplerMaxSlots] = {};
};

constexpr bool b4_pkt_sampler_eligible(bool enabled, bool sampled, bool has_user_bias,
                                       bool has_dev_buf, int M, int V) noexcept {
    return enabled && sampled && !has_user_bias && has_dev_buf &&
           M >= 1 && M <= kB4PktSamplerMaxRows && V > 0;
}

// Wave-130C: Gate for per-row hard-ban promotion into B4RowSampleParam (strictly requires
// NEFON_B4_PKT_DRIVEN_SAMPLER=1 AND NEFON_B4_PKT_SAMPLER_ROW_BANS=1 and valid device buffers).
constexpr bool b4_pkt_row_bans_active(
    bool row_bans_flag_enabled, bool pkt_sampler_enabled, bool sampled, bool has_dev_buf,
    int B, int M, int V, bool want_lp, bool has_ban_saved_buf) noexcept {
    return row_bans_flag_enabled && pkt_sampler_enabled && sampled && has_dev_buf &&
           B >= 1 && B <= kB4PktSamplerMaxSlots &&
           M >= 1 && M <= kB4PktSamplerMaxRows && V > 0 &&
           (!want_lp || has_ban_saved_buf);
}

// Wave-130C: Extracts up to 2 per-slot hard bans (val <= -1e29f) plus optional static
// nowait_bias across B slots even when slots carry DIFFERENT hard-ban tokens (e.g. <think>
// slots banning [TOOL_CALLS]/[/THINK] alongside Answer slots banning [THINK] or nothing) and
// even when no slot has nowait_bias (any_nowait_nonzero == false). Fails closed (ingraph_ok=false)
// on >2 hard bans in any slot, any non-hard-ban user bias outside the static nowait table,
// non-finite (NaN/+Inf) bias values, or missing nowait table when non-hard-ban entries exist.
inline B4PktRowBansPlan plan_b4_pkt_row_bans_and_nowait(
    const B4SlotBiasInput* slots,
    int B,
    bool allow_nowait,
    const int32_t* nowait_table_ids,
    int nowait_table_len) noexcept
{
    B4PktRowBansPlan out{};
    if (!slots || B <= 0 || B > kB4PktSamplerMaxSlots) {
        return out;
    }

    int32_t rem_ids[v4_ingraph::kMaxStaticNowaitBiasTokens];
    float   rem_vals[v4_ingraph::kMaxStaticNowaitBiasTokens];

    bool any_ban = false;
    bool hetero_bans = false;
    bool any_nw = false;
    bool all_same_nw = true;
    uint32_t first_nw_bits = 0u;
    float first_nw_str = 0.0f;
    int32_t first_ban[2] = {-1, -1};

    for (int b = 0; b < B; ++b) {
        const auto& sp = slots[b];
        const int n = (sp.bias_ids && sp.bias_vals) ? std::max(0, sp.num_bias) : 0;
        int32_t cb[2] = {-1, -1};
        int nb = 0;
        int nr = 0;
        for (int i = 0; i < n; ++i) {
            const float v = sp.bias_vals[i];
            if (v <= kB4HardBanThreshold) {
                if (nb >= 2) return out;
                cb[nb++] = (sp.bias_ids[i] >= 0) ? sp.bias_ids[i] : -1;
            } else {
                if (nr >= v4_ingraph::kMaxStaticNowaitBiasTokens) return out;
                rem_ids[nr] = sp.bias_ids[i];
                rem_vals[nr] = v;
                ++nr;
            }
        }
        if (cb[0] == cb[1]) cb[1] = -1;
        if (cb[0] > cb[1]) std::swap(cb[0], cb[1]);
        if (cb[0] >= 0 || cb[1] >= 0) any_ban = true;

        if (b == 0) {
            first_ban[0] = cb[0];
            first_ban[1] = cb[1];
        } else if (cb[0] != first_ban[0] || cb[1] != first_ban[1]) {
            hetero_bans = true;
        }

        float s_b = 0.0f;
        if (nr > 0) {
            if (!allow_nowait || !nowait_table_ids || nowait_table_len <= 0) {
                return out;
            }
            const auto match = v4_ingraph::match_static_nowait_bias(
                rem_ids, rem_vals, nr,
                /*has_penalties=*/false,
                nowait_table_ids, nowait_table_len,
                cb[0], cb[1]);
            if (!match.ingraph_ok || !(match.strength < 0.0f)) {
                return out;
            }
            s_b = match.strength;
            any_nw = true;
        }

        out.slot_ban_a[b] = cb[0];
        out.slot_ban_b[b] = cb[1];
        out.slot_nowait_strength[b] = s_b;

        uint32_t bits = 0u;
        std::memcpy(&bits, &s_b, sizeof(uint32_t));
        if (b == 0) {
            first_nw_bits = bits;
            first_nw_str = s_b;
            if (!(s_b < 0.0f)) all_same_nw = false;
        } else if (bits != first_nw_bits) {
            all_same_nw = false;
        }
    }

    out.ingraph_ok = true;
    out.any_hard_ban = any_ban;
    out.hetero_hard_bans = hetero_bans;
    out.any_nowait_nonzero = any_nw;
    out.nowait_uniform = any_nw && all_same_nw;
    out.nowait_uniform_strength = out.nowait_uniform ? first_nw_str : 0.0f;
    return out;
}

// 0 = greedy argmax, 1 = per-slot sampler loop, 2 = uniform packed sampler,
// 3 = device-packet-driven per-row sampler (NEFON_B4_PKT_DRIVEN_SAMPLER).
constexpr int verify_sample_mode(bool sampled, bool uniform_sampling,
                                 bool pkt_sampler_used) noexcept {
    if (!sampled) return 0;
    if (pkt_sampler_used) return 3;
    return uniform_sampling ? 2 : 1;
}

constexpr uint64_t collapsed_perm_key_with_pkt_sampler(
    bool packet_scan, bool hist11, bool sampled, bool uniform_sampling,
    bool pkt_sampler_used, bool user_bias, uint32_t router_mask,
    bool compact_layout_safe) noexcept {
    return w128a::collapsed_perm_key(
        packet_scan, hist11, sampled, uniform_sampling || pkt_sampler_used,
        user_bias, router_mask, compact_layout_safe);
}

inline int pack_b4_row_sample_params(
    const B4SlotSampleInput* slots,
    const int* row_off,
    const int* slot_dk,
    int B, int M, int V,
    bool dice_enabled,
    B4RowSampleParam* out_rows) noexcept {
    if (!slots || !row_off || !slot_dk || !out_rows ||
        B <= 0 || B > kB4PktSamplerMaxSlots || M <= 0 || M > kB4PktSamplerMaxRows || V <= 0) {
        return -1;
    }
    for (int i = 0; i < M; ++i) out_rows[i] = B4RowSampleParam{};
    int packed = 0;
    for (int b = 0; b < B; ++b) {
        const int ro = row_off[b];
        const int dk = slot_dk[b];
        if (ro < 0 || dk < 0 || ro + dk >= M) return -1;
        const auto& sp = slots[b];
        const bool greedy = !(sp.temperature > 1e-6f);
        const float inv_t = greedy ? 1.0f : (1.0f / sp.temperature);
        uint32_t fl = 0u;
        if (greedy) {
            fl |= kB4SampleFlagGreedy;
        } else {
            if (dice_enabled) fl |= kB4SampleFlagDice;
            if (sp.top_k > 0 && sp.top_k < V) fl |= kB4SampleFlagHasTopK;
            if (sp.top_p > 0.0f && sp.top_p < 1.0f) fl |= kB4SampleFlagHasTopP;
            if (sp.min_p > 0.0f && sp.min_p < 1.0f) fl |= kB4SampleFlagHasMinP;
        }
        int32_t ba = (sp.ban_a >= 0 && sp.ban_a < V) ? sp.ban_a : -1;
        int32_t bb = (sp.ban_b >= 0 && sp.ban_b < V) ? sp.ban_b : -1;
        if (ba == bb) bb = -1;
        if (ba > bb) std::swap(ba, bb);
        for (int k = 0; k <= dk; ++k) {
            auto& dst = out_rows[ro + k];
            dst.rng_seed = sp.rng_seed;
            dst.temperature = sp.temperature;
            dst.inv_temp = inv_t;
            dst.top_p = sp.top_p;
            dst.min_p = sp.min_p;
            dst.top_k = sp.top_k;
            dst.row_k = k;
            dst.flags = fl;
            dst.ban_a = ba;
            dst.ban_b = bb;
            dst._pad0 = 0u;
            ++packed;
        }
    }
    return (packed == M) ? packed : -1;
}

} // namespace hf::nemochonk::w128b
