#pragma once

#include "nemochonk_w128_a_pkt_indexer.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace hf::nemochonk::w128b {

inline constexpr int kB4PktSamplerMaxRows = 16;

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
    uint32_t _pad[3] = {};     // Explicit zero padding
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
};

constexpr bool b4_pkt_sampler_eligible(bool enabled, bool sampled, bool has_user_bias,
                                       bool has_dev_buf, int M, int V) noexcept {
    return enabled && sampled && !has_user_bias && has_dev_buf &&
           M >= 1 && M <= kB4PktSamplerMaxRows && V > 0;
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
        B <= 0 || M <= 0 || M > kB4PktSamplerMaxRows || V <= 0) {
        return -1;
    }
    std::memset(out_rows, 0, static_cast<size_t>(M) * sizeof(B4RowSampleParam));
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
            ++packed;
        }
    }
    return (packed == M) ? packed : -1;
}

} // namespace hf::nemochonk::w128b
