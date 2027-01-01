#pragma once

#include "nemochonk_stream_index.hpp"

namespace hf::nemochonk::w128a {

inline bool b4_pkt_indexer_eligible(bool enabled, bool disjoint_slot_mode, bool stream_enabled,
                                    bool idx_int4, bool box64, int M, const int32_t* row_lens,
                                    size_t scores_buf_bytes, int topk, int scan_cap) noexcept {
    if (!enabled || !disjoint_slot_mode || !stream_enabled || !idx_int4 || box64 ||
        M < 2 || M > 16 || !row_lens || topk > kStreamIndexMaxTopK || scan_cap <= 0)
        return false;
    for (int m = 0; m < M; ++m) {
        if (row_lens[m] <= 0 || row_lens[m] > scan_cap ||
            (row_lens[m] >= 2048) != (row_lens[0] >= 2048)) return false;
    }
    return compute_stream_decode_partitions(scores_buf_bytes, M, topk,
                                            kStreamIndexMaxDecodeP, scan_cap) >= 1;
}

// Legacy nonempty keys have bit 3 set. Zero is reserved for shared prefixes.
constexpr uint64_t collapsed_perm_key(bool packet_scan, bool hist11, bool sampled,
                                      bool uniform_sampling, bool user_bias,
                                      uint32_t router_mask, bool compact_layout_safe) noexcept {
    if (!packet_scan || (sampled && !uniform_sampling) || user_bias || router_mask ||
        !compact_layout_safe) return 0;
    return hist11 ? 2 : 1;
}

} // namespace hf::nemochonk::w128a
