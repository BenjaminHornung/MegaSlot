#pragma once

#include "nemochonk_stream_index.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace hf::nemochonk::w128a {

inline constexpr int kPktIdxMaxSlotRows = 5;         // Covers K=0..4 (m_slot in [1..5])
inline constexpr int kPktIdxMaxSlots = 8;            // Matches NemoChonkEngine::MAX_BATCH_SLOTS
inline constexpr int kPktIdxMinPartitionsPerSlot = 8;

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

// Graph-invariant upper bound on rows per slot across any replay of a captured (B, M) graph.
// Depends only on session-constant batch_mtp_max_k and graph-keyed (B, M), never per-step slot_dk.
[[nodiscard]] constexpr int pkt_indexer_max_slot_rows(int batch_mtp_max_k, int B, int M) noexcept {
    if (B < 2 || B > kPktIdxMaxSlots || M < B || M > 16 || batch_mtp_max_k < 0) return 0;
    const int k_cap = 1 + batch_mtp_max_k;
    const int m_cap = M - B + 1;
    const int max_rows = (k_cap < m_cap) ? k_cap : m_cap;
    return (max_rows >= 1 && max_rows <= kPktIdxMaxSlotRows) ? max_rows : 0;
}

// Kernel FIXED_M dispatch bucket for max_slot_rows in [1..5]. Returns 0 if invalid.
[[nodiscard]] constexpr int pkt_indexer_fixed_m_bucket(int max_slot_rows) noexcept {
    if (max_slot_rows <= 0 || max_slot_rows > kPktIdxMaxSlotRows) return 0;
    if (max_slot_rows == 1) return 1;
    if (max_slot_rows <= 3) return 3;
    if (max_slot_rows == 4) return 4;
    return 5;
}

// Fail-closed structural validation for slot-grouped 1x-PCIe-sweep indexing:
// Every slot b in [0..B-1] owns contiguous rows [row_off[b], ro_next) with identical
// slot_phys_base and strictly sequential row_last_pos[ro + r] = row_last_pos[ro] + r.
[[nodiscard]] inline bool b4_pkt_slot_groups_valid(
    int B, int M, int max_slot_rows,
    const int32_t* row_off,
    const int32_t* slot_phys_base,
    const int32_t* row_last_pos,
    const int32_t* row_lens) noexcept
{
    if (B < 2 || B > kPktIdxMaxSlots || M < B || M > 16 ||
        max_slot_rows < 1 || max_slot_rows > kPktIdxMaxSlotRows ||
        !row_off || !slot_phys_base || !row_last_pos || !row_lens) {
        return false;
    }
    if (row_off[0] != 0) return false;
    for (int b = 0; b < B; ++b) {
        const int ro = row_off[b];
        const int ro_next = (b + 1 < B) ? row_off[b + 1] : M;
        const int m_slot = ro_next - ro;
        if (ro < 0 || m_slot <= 0 || m_slot > max_slot_rows || ro_next > M) return false;
        const int32_t base0 = slot_phys_base[ro];
        const int32_t past0 = row_last_pos[ro];
        if (base0 < 0 || past0 < 0) return false;
        for (int r = 0; r < m_slot; ++r) {
            if (slot_phys_base[ro + r] != base0) return false;
            if (row_last_pos[ro + r] != past0 + r) return false;
            if (row_lens[ro + r] != past0 + r + 1) return false;
        }
    }
    return true;
}

// Compute per-slot partition count P for dim3(P, B) slot-grouped packet indexing:
//   - Caps total concurrent CTAs P * B <= kStreamIndexMaxDecodeP (192 = 2 CTAs/CU on 96-CU XTX).
//   - When active_len_grid is enabled, sizes P from the graph-keyed cohort bucket upper bound
//     with floor min_ctas = max(8, pcie_min_ctas / B) for PCIe slots (8 for VRAM slots),
//     preventing over-fragmentation (e.g., P=78 on 32K rows) while saturating XTX at 128K+.
[[nodiscard]] inline int compute_pkt_indexer_partitions(
    size_t scores_buf_bytes,
    int M,
    int B,
    int topk,
    int slot_cap,
    bool active_len_grid,
    int bucket_upper,
    bool idx_is_vram,
    int pcie_min_ctas) noexcept
{
    if (B < 2 || B > kPktIdxMaxSlots || M < B || M > 16 || topk <= 0 ||
        topk > kStreamIndexMaxTopK || slot_cap <= 0) {
        return 0;
    }
    const int max_p = std::max(1, kStreamIndexMaxDecodeP / B);
    int eff_cap = slot_cap;
    if (active_len_grid) {
        const int scan_len = (bucket_upper > 0) ? std::min(slot_cap, bucket_upper) : slot_cap;
        const int min_p = idx_is_vram
            ? kPktIdxMinPartitionsPerSlot
            : std::clamp(std::max(kPktIdxMinPartitionsPerSlot, pcie_min_ctas / B),
                         kPktIdxMinPartitionsPerSlot, max_p);
        const int64_t align = static_cast<int64_t>(topk);
        const int64_t floor_cap = static_cast<int64_t>(min_p) * align;
        int64_t cap = ((static_cast<int64_t>(scan_len) + align - 1) / align) * align;
        cap = std::max(cap, floor_cap);
        cap = std::min(cap, static_cast<int64_t>(slot_cap));
        eff_cap = static_cast<int>(std::max<int64_t>(cap, 1));
    }
    return compute_stream_decode_partitions(
        scores_buf_bytes, M, topk, max_p, static_cast<size_t>(eff_cap));
}

// Host mirror of merge_fast_kernel<true>'s slot-grouped max_seq lookup so both fast_kernel
// and merge_fast_kernel compute identical tile counts and per_p at every 64-token boundary.
[[nodiscard]] inline int pkt_slot_max_seq_for_row(
    int m, int B, int M, const int32_t* row_off, const int32_t* row_last_pos) noexcept
{
    if (!row_last_pos || m < 0 || m >= M) return 0;
    if (row_off && B > 0) {
        for (int b = 0; b < B; ++b) {
            const int ro = row_off[b];
            const int ro_next = (b + 1 < B) ? row_off[b + 1] : M;
            if (m >= ro && m < ro_next) {
                return row_last_pos[ro] + (ro_next - ro);
            }
        }
    }
    return row_last_pos[m] + 1;
}

// Host mirror of w78_compute_per_p(..., tile_aligned_64=true, no active block list).
[[nodiscard]] constexpr int pkt_compute_per_p_tile64(int max_seq, int topk, int P) noexcept {
    if (P <= 0 || topk <= 0 || max_seq <= 0) return 0;
    const int64_t total_t64 = (static_cast<int64_t>(max_seq) + 63LL) >> 6;
    const int64_t max_t64 = (total_t64 + P - 1) / P;
    const int64_t bound = max_t64 * 64LL;
    return static_cast<int>((bound < topk) ? bound : static_cast<int64_t>(topk));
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
