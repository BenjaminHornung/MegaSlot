#pragma once

// Wave-96 T3 — Deliverable 1: Trunk-TopK-Mirrored MTP (TKM-MTP)
// Pure C++20 header (zero mandatory CUDA/HIP types so ASan/UBSan CPU tests compile verbatim).
//
// Design (ZOOMOUT_NEON2 §1.3):
//   - Replaces MTP's 16K local indexer (d_mtp_idx_k_cache_, 16384 * 72 B = 1,152 KiB = 1.125 MiB)
//     with a 2,048-row K4V2 VRAM mirror (d_mtp_mirror_kv_, 2048 * 256 B = 512 KiB) backed by a
//     linear DDR5 HugePage-Pin archive (h_mtp_kv_pageable_, 256 B/tok, 0 B VRAM).
//   - Net VRAM saved vs DIG-16K INT4: 1,152 KiB - 512 KiB = 640 KiB (0.625 MiB) on KV/Idx alone
//     (632 KiB / 0.617 MiB including the 8 KiB d_mtp_mirror_pos_ index table).
//   - Exact 1-offset mirror rule: trunk position p stores token t_p and hidden h_p; MTP slot j
//     stores (e(t_{j+1}), h_j). Mirroring {p-1, p} for each long-range trunk qo=7 position gives
//     MTP both the needle token embedding and its continuation state for recursive drafts.
//   - TKM-STR OOV needle matcher recovers rare token IDs absent from DraftHead-16K/20K strictly
//     from mirrored positions across 512K..8M contexts.
//
// Default OFF (NEFON_MTP_TKM_MIRROR=0): zero allocations, zero behavior change.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace hf::nemochonk::tkm_mtp {

inline constexpr int    kSinkRows              = 256;
inline constexpr int    kLocalRows             = 768;
inline constexpr int    kLongRangeBudget       = 1024;
inline constexpr int    kTotalMirrorRows       = kSinkRows + kLocalRows + kLongRangeBudget; // 2048
inline constexpr int    kTrunkTopkPick         = 512;  // top-512 long-range -> <= 1024 via {p-1, p}
inline constexpr size_t kRowBytes              = 256ULL;
inline constexpr size_t kMirrorKvBytes         = static_cast<size_t>(kTotalMirrorRows) * kRowBytes; // 512 KiB
inline constexpr size_t kMirrorPosBytes        = static_cast<size_t>(kTotalMirrorRows) * sizeof(int32_t); // 8 KiB
inline constexpr int    kDig16kIdxCap          = 16384;
inline constexpr size_t kInt4IdxRowBytes       = 72ULL; // 128 * 0.5B + 8B scale/meta
inline constexpr size_t kDig16kIdxBytesFreed   = static_cast<size_t>(kDig16kIdxCap) * kInt4IdxRowBytes; // 1,152 KiB (1.125 MiB)
inline constexpr int64_t kNetVramSavedBytes    =
    static_cast<int64_t>(kDig16kIdxBytesFreed) - static_cast<int64_t>(kMirrorKvBytes); // +640 KiB (+0.625 MiB)
inline constexpr int64_t kNetVramSavedInclPosBytes =
    kNetVramSavedBytes - static_cast<int64_t>(kMirrorPosBytes); // +632 KiB (+0.617 MiB)

inline constexpr int    kStrMinNgram           = 3;
inline constexpr int    kStrMaxNgram           = 6;
inline constexpr int    kMaxReservedDraftTail  = 8;

struct TkmMtpConfig {
    bool enabled            = false;
    int  sink_rows          = kSinkRows;
    int  local_rows         = kLocalRows;
    int  long_range_budget  = kLongRangeBudget;
    int  total_mirror_rows  = kTotalMirrorRows;
    int  trunk_topk_pick    = kTrunkTopkPick;

    bool eligible(bool batch_slab_mode, bool has_mtp, bool kv_is_k4v2, size_t kv_row_bytes) const noexcept {
        return enabled && !batch_slab_mode && has_mtp && kv_is_k4v2 &&
               kv_row_bytes == kRowBytes &&
               total_mirror_rows > 0 && total_mirror_rows <= kTotalMirrorRows &&
               sink_rows >= 0 && local_rows >= 0 && long_range_budget >= 0;
    }
};

struct TkmMtpVramAccounting {
    size_t  idx_k_freed_bytes          = 0;
    size_t  mirror_kv_bytes            = 0;
    size_t  mirror_pos_bytes           = 0;
    int64_t net_saved_kv_only_bytes    = 0; // idx_k_freed - mirror_kv (+640 KiB for DIG-16K INT4)
    int64_t net_saved_incl_pos_bytes   = 0; // idx_k_freed - mirror_kv - mirror_pos (+632 KiB)
    size_t  host_archive_bytes         = 0; // DDR5 pageable archive (0 B VRAM)
};

inline constexpr TkmMtpVramAccounting compute_tkm_vram_accounting(
    int idx_cap = kDig16kIdxCap,
    size_t idx_row_bytes = kInt4IdxRowBytes,
    int mirror_rows = kTotalMirrorRows,
    size_t kv_row_bytes = kRowBytes,
    int max_seq_len = 524288) noexcept
{
    TkmMtpVramAccounting a{};
    const size_t ic = (idx_cap > 0) ? static_cast<size_t>(idx_cap) : 0ULL;
    const size_t mr = (mirror_rows > 0) ? static_cast<size_t>(mirror_rows) : 0ULL;
    const size_t ms = (max_seq_len > 0) ? static_cast<size_t>(max_seq_len) : 0ULL;
    a.idx_k_freed_bytes = ic * idx_row_bytes;
    a.mirror_kv_bytes = mr * kv_row_bytes;
    a.mirror_pos_bytes = mr * sizeof(int32_t);
    a.net_saved_kv_only_bytes =
        static_cast<int64_t>(a.idx_k_freed_bytes) - static_cast<int64_t>(a.mirror_kv_bytes);
    a.net_saved_incl_pos_bytes =
        a.net_saved_kv_only_bytes - static_cast<int64_t>(a.mirror_pos_bytes);
    a.host_archive_bytes = ms * kv_row_bytes;
    return a;
}

struct TkmMtpMirrorPlan {
    int32_t total_rows       = 0;
    int32_t sink_count       = 0;
    int32_t local_count      = 0;
    int32_t long_range_count = 0;
    int32_t logical_pos[kTotalMirrorRows]{};

    bool valid(int32_t seq_len) const noexcept {
        if (total_rows < 0 || total_rows > kTotalMirrorRows) return false;
        if (sink_count < 0 || local_count < 0 || long_range_count < 0) return false;
        if (sink_count + local_count + long_range_count != total_rows) return false;
        for (int32_t i = 0; i < total_rows; ++i) {
            if (logical_pos[i] < 0 || logical_pos[i] >= seq_len) return false;
            if (i > 0 && logical_pos[i] <= logical_pos[i - 1]) return false;
        }
        return true;
    }

    bool contains_pos(int32_t p) const noexcept {
        return std::binary_search(logical_pos, logical_pos + total_rows, p);
    }
};

// Exact 1-offset mirror index builder.
// Takes trunk qo=7 top-K positions (in descending score/priority order), extracts long-range
// positions strictly outside [0, sink_end) and [local_start, seq_len), expands each p into
// exact {p-1, p} (in-bounds, strictly causal < seq_len, deduplicated), caps long-range rows
// to <= long_range_budget, and outputs strictly sorted unique positions in <= max_total_rows.
inline bool build_tkm_mirror_indices(
    const int32_t* trunk_topk,
    int trunk_topk_count,
    int32_t seq_len,
    TkmMtpMirrorPlan& out,
    int max_total_rows = kTotalMirrorRows,
    int sink_rows = kSinkRows,
    int local_rows = kLocalRows,
    int long_range_budget = kLongRangeBudget) noexcept
{
    out = {};
    if (seq_len <= 0) return true;
    const int eff_max = std::clamp(max_total_rows, 0, kTotalMirrorRows);
    if (eff_max == 0) return true;

    const int eff_sink_cfg = std::clamp(sink_rows, 0, eff_max);
    const int eff_local_cfg = std::clamp(local_rows, 0, eff_max - eff_sink_cfg);
    const int eff_lr_cfg = std::clamp(long_range_budget, 0, eff_max - eff_sink_cfg - eff_local_cfg);

    // 1. Pinned attention sinks [0, sink_end).
    const int32_t sink_end = std::min<int32_t>(seq_len, static_cast<int32_t>(eff_sink_cfg));
    int32_t n = 0;
    for (int32_t p = 0; p < sink_end && n < eff_max; ++p) {
        out.logical_pos[n++] = p;
    }
    out.sink_count = n;

    // 2. Trailing local window [local_start, seq_len).
    const int32_t local_span = std::min<int32_t>(seq_len - sink_end, static_cast<int32_t>(eff_local_cfg));
    const int32_t local_start = seq_len - std::max<int32_t>(0, local_span);
    int32_t local_buf[kTotalMirrorRows]{};
    int32_t n_local = 0;
    for (int32_t p = local_start; p < seq_len && n_local < eff_local_cfg; ++p) {
        local_buf[n_local++] = p;
    }

    // 3. Long-range {p-1, p} expansion from trunk top-K strictly outside sink & local.
    // Open-addressing hash table on stack (4096 * 4 B = 16 KiB, zero heap alloc).
    constexpr int kHtSize = 4096;
    constexpr int kHtMask = kHtSize - 1;
    int32_t ht[kHtSize];
    std::memset(ht, 0xFF, sizeof(ht)); // -1 sentinel

    auto ht_try_insert = [&](int32_t val) noexcept -> bool {
        if (val < sink_end || val >= local_start) return false;
        uint32_t slot = (static_cast<uint32_t>(val) * 2654435761u) & static_cast<uint32_t>(kHtMask);
        for (int step = 0; step < kHtSize; ++step) {
            const int32_t cur = ht[slot];
            if (cur == -1) {
                ht[slot] = val;
                return true;
            }
            if (cur == val) return false;
            slot = (slot + 1u) & static_cast<uint32_t>(kHtMask);
        }
        return false;
    };

    int32_t lr_buf[kTotalMirrorRows]{};
    int32_t n_lr = 0;
    const int lr_cap = std::min(eff_lr_cfg, eff_max - out.sink_count - n_local);
    if (trunk_topk != nullptr && trunk_topk_count > 0 && lr_cap > 0 && local_start > sink_end) {
        for (int i = 0; i < trunk_topk_count && n_lr < lr_cap; ++i) {
            const int32_t p = trunk_topk[i];
            if (p < sink_end || p >= local_start) continue;
            const bool need_prev = (p - 1 >= sink_end) && (p - 1 < local_start);
            if (n_lr + 1 == lr_cap) {
                // Only 1 slot remaining in budget: prioritize exact needle row p.
                if (ht_try_insert(p)) {
                    lr_buf[n_lr++] = p;
                }
                continue;
            }
            if (need_prev && n_lr < lr_cap) {
                if (ht_try_insert(p - 1)) {
                    lr_buf[n_lr++] = p - 1;
                }
            }
            if (n_lr < lr_cap) {
                if (ht_try_insert(p)) {
                    lr_buf[n_lr++] = p;
                }
            }
        }
    }

    if (n_lr > 1) {
        std::sort(lr_buf, lr_buf + n_lr);
    }

    // 4. Assemble strictly sorted [sink | long_range | local].
    for (int32_t i = 0; i < n_lr && n < eff_max; ++i) {
        out.logical_pos[n++] = lr_buf[i];
    }
    for (int32_t i = 0; i < n_local && n < eff_max; ++i) {
        out.logical_pos[n++] = local_buf[i];
    }
    out.long_range_count = n_lr;
    out.local_count = n_local;
    out.total_rows = n;
    return out.valid(seq_len);
}

// Exact TKM-STR OOV needle-token matcher.
// Given the trailing n-gram suffix prompt_tokens[seq_len - n_gram_len .. seq_len - 1]
// (n_gram_len in [3..6]) and mirrored logical positions, checks if any mirrored position p
// continues that exact n-gram verbatim (prompt_tokens[p - n + 1 .. p] == suffix), and returns
// the next token prompt_tokens[p + 1] (strictly causal: p + 1 < seq_len).
inline bool tkm_str_match_mirrored_span(
    const int64_t* prompt_tokens,
    int64_t seq_len,
    const int32_t* mirror_pos,
    int mirror_count,
    int n_gram_len,
    int64_t* out_next_tok,
    int32_t* out_match_pos = nullptr) noexcept
{
    if (!prompt_tokens || !mirror_pos || !out_next_tok) return false;
    if (n_gram_len < kStrMinNgram || n_gram_len > kStrMaxNgram) return false;
    if (mirror_count <= 0 || seq_len <= n_gram_len) return false;

    const int64_t suf_start = seq_len - static_cast<int64_t>(n_gram_len);
    const int64_t last_suf_tok = prompt_tokens[seq_len - 1];

    // Prefer the most recent matching mirrored occurrence (reverse scan when sorted).
    for (int i = mirror_count - 1; i >= 0; --i) {
        const int32_t p = mirror_pos[i];
        if (p < n_gram_len - 1) continue;
        if (static_cast<int64_t>(p) + 1 >= seq_len) continue; // strictly causal & non-self
        if (prompt_tokens[p] != last_suf_tok) continue;
        bool match = true;
        const int64_t cand_start = static_cast<int64_t>(p) - static_cast<int64_t>(n_gram_len) + 1;
        for (int k = 0; k < n_gram_len - 1; ++k) {
            if (prompt_tokens[cand_start + k] != prompt_tokens[suf_start + k]) {
                match = false;
                break;
            }
        }
        if (match) {
            *out_next_tok = prompt_tokens[static_cast<int64_t>(p) + 1];
            if (out_match_pos) *out_match_pos = p;
            return true;
        }
    }
    return false;
}

// Longest-first overload trying n = max_n down to min_n within [3..6].
inline bool tkm_str_match_mirrored_span_auto(
    const int64_t* prompt_tokens,
    int64_t seq_len,
    const int32_t* mirror_pos,
    int mirror_count,
    int64_t* out_next_tok,
    int32_t* out_match_pos = nullptr,
    int* out_matched_n = nullptr,
    int min_n = kStrMinNgram,
    int max_n = kStrMaxNgram) noexcept
{
    const int lo = std::clamp(min_n, kStrMinNgram, kStrMaxNgram);
    const int hi = std::clamp(max_n, lo, kStrMaxNgram);
    for (int n = hi; n >= lo; --n) {
        if (tkm_str_match_mirrored_span(
                prompt_tokens, seq_len, mirror_pos, mirror_count, n, out_next_tok, out_match_pos)) {
            if (out_matched_n) *out_matched_n = n;
            return true;
        }
    }
    return false;
}

} // namespace hf::nemochonk::tkm_mtp
