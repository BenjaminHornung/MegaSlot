#pragma once

// ============================================================================
// W4C-3: Tombstone-Journal + DSA Top-K Masking (0-Change Certificate)
//        + Compact DSA-RevIdx Reverse-Attention Block Graph
//
// Implements Opus Paket #3 §6.1:
//   Slashes 1M-8M repository commit KV updates from 9-96 min to 0.8-4.0 s via
//   append-only hunk journaling with O(span_len / 64) tombstoning, deterministic
//   Erratum Headers (mitigating arXiv:2606.17107 ghost-notes), exact DSA Top-K
//   tombstone masking with a mathematical 0-Change Certificate, and a compact
//   512-token block reverse-attention index (DSA-RevIdx) with automatic
//   suffix-prefill fallback on high-fanout central-header edits.
//
// Standalone, zero-dependency, pure C++20 header (CPU-only / host-safe).
// ============================================================================

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace hf {
namespace nemochonk {
namespace tombstone_journal {

inline constexpr size_t kRevIdxBlockTokens = 512;
inline constexpr double kDefaultCompactionDeadRatio = 0.25;
inline constexpr double kDefaultRevIdxFallbackRatio = 0.20;
inline constexpr uint32_t kDefaultRevIdxMaxHops = 2;

// Opus Audit Window #2 P1: hard cap on the tokens a single apply_edit may
// append. Bounds the per-call bitmap growth (2^20 tokens == 128 KiB) and,
// together with the overflow check inside apply_edit, makes a wrap-around
// SHRINK of the bitmap (which would erase existing tombstones) impossible.
// apply_edit throws std::length_error when the cap or the overflow check is
// violated — before any mutation, so the journal state is left unchanged.
inline constexpr size_t kMaxJournalAppendTokens = size_t{1} << 20;

// ============================================================================
// 1. TombstoneBitmap
//
// Packed uint64_t bitmap:
//   - 8 Mi (8,388,608) tokens -> 131,072 words = exact 1.00 MiB
//   - 1 Mi (1,048,576) tokens ->  16,384 words = exact 128 KiB
// O(1) point mark/query, O(span_len / 64) range tombstone, idempotent double-
// tombstoning, OOB-safe clamping, SIMD/POPCNT-friendly word-level operations.
// ============================================================================
class TombstoneBitmap {
public:
    explicit TombstoneBitmap(size_t num_tokens = 0) {
        if (num_tokens > 0) {
            total_tokens_ = num_tokens;
            const size_t n_words = words_for_tokens(num_tokens);
            words_.assign(n_words, 0ULL);
            words_.shrink_to_fit();
        }
    }

    static constexpr size_t words_for_tokens(size_t n_tokens) noexcept {
        return (n_tokens == 0) ? 0 : ((n_tokens - 1) >> 6) + 1;
    }

    void reserve(size_t cap_tokens) {
        words_.reserve(words_for_tokens(cap_tokens));
    }

    void resize(size_t new_num_tokens) {
        const size_t new_words = words_for_tokens(new_num_tokens);
        if (new_num_tokens >= total_tokens_) {
            if (new_words > words_.size()) {
                words_.resize(new_words, 0ULL);
            }
            total_tokens_ = new_num_tokens;
            return;
        }
        // Shrinking: mask off trailing bits >= new_num_tokens and recount.
        words_.resize(new_words);
        const unsigned rem_bits = static_cast<unsigned>(new_num_tokens & 63U);
        if (rem_bits != 0 && !words_.empty()) {
            const uint64_t keep_mask = (uint64_t{1} << rem_bits) - uint64_t{1};
            words_.back() &= keep_mask;
        }
        total_tokens_ = new_num_tokens;
        dead_count_ = recount_dead();
    }

    void shrink_to_fit() { words_.shrink_to_fit(); }

    void clear_all() noexcept {
        std::fill(words_.begin(), words_.end(), 0ULL);
        dead_count_ = 0;
    }

    // O(1) mark single token dead. Returns true iff state changed (0 -> 1).
    // Safe no-op on OOB position.
    bool mark_dead(size_t pos) noexcept {
        if (pos >= total_tokens_) {
            return false;
        }
        const size_t w = pos >> 6;
        const uint64_t bit = uint64_t{1} << (pos & 63U);
        if ((words_[w] & bit) != 0ULL) {
            return false;
        }
        words_[w] |= bit;
        ++dead_count_;
        return true;
    }

    // O((end - start) / 64 + 1) mark half-open range [start, end) dead.
    // Clamps to [0, total_tokens_). Returns count of newly tombstoned tokens.
    size_t mark_range_dead(size_t start, size_t end) noexcept {
        if (start >= total_tokens_ || start >= end) {
            return 0;
        }
        const size_t clamped_end = std::min(end, total_tokens_);
        const size_t first_word = start >> 6;
        const size_t last_word = (clamped_end - 1) >> 6;
        const unsigned first_bit = static_cast<unsigned>(start & 63U);
        const unsigned last_bit =
            static_cast<unsigned>((clamped_end - 1) & 63U);
        const uint64_t head_mask = (~uint64_t{0}) << first_bit;
        const uint64_t tail_mask = (~uint64_t{0}) >> (63U - last_bit);

        size_t newly_dead = 0;
        if (first_word == last_word) {
            const uint64_t mask = head_mask & tail_mask;
            const uint64_t prev = words_[first_word];
            const uint64_t added = mask & ~prev;
            words_[first_word] = prev | mask;
            newly_dead = static_cast<size_t>(std::popcount(added));
        } else {
            {
                const uint64_t prev = words_[first_word];
                const uint64_t added = head_mask & ~prev;
                words_[first_word] = prev | head_mask;
                newly_dead += static_cast<size_t>(std::popcount(added));
            }
            for (size_t w = first_word + 1; w < last_word; ++w) {
                const uint64_t prev = words_[w];
                if (prev != ~uint64_t{0}) {
                    newly_dead +=
                        static_cast<size_t>(64 - std::popcount(prev));
                    words_[w] = ~uint64_t{0};
                }
            }
            {
                const uint64_t prev = words_[last_word];
                const uint64_t added = tail_mask & ~prev;
                words_[last_word] = prev | tail_mask;
                newly_dead += static_cast<size_t>(std::popcount(added));
            }
        }
        dead_count_ += newly_dead;
        return newly_dead;
    }

    // O(1) point query. OOB positions safely report false (not dead).
    bool is_dead(size_t pos) const noexcept {
        if (pos >= total_tokens_) {
            return false;
        }
        return ((words_[pos >> 6] >> (pos & 63U)) & uint64_t{1}) != 0ULL;
    }

    // Word-level accessors for fast SIMD / branch-skipping scans.
    uint64_t word(size_t word_idx) const noexcept {
        return (word_idx < words_.size()) ? words_[word_idx] : 0ULL;
    }

    bool word_has_any_dead(size_t word_idx) const noexcept {
        return word(word_idx) != 0ULL;
    }

    bool word_all_dead(size_t word_idx) const noexcept {
        if (word_idx >= words_.size()) {
            return false;
        }
        const size_t base = word_idx << 6;
        const size_t valid_bits = std::min<size_t>(64, total_tokens_ - base);
        const uint64_t full_mask =
            (valid_bits == 64)
                ? ~uint64_t{0}
                : ((uint64_t{1} << valid_bits) - uint64_t{1});
        return (words_[word_idx] & full_mask) == full_mask;
    }

    // SIMD/POPCNT-friendly exact popcount over [start, end).
    size_t count_dead_in_range(size_t start, size_t end) const noexcept {
        if (start >= total_tokens_ || start >= end) {
            return 0;
        }
        const size_t clamped_end = std::min(end, total_tokens_);
        const size_t first_word = start >> 6;
        const size_t last_word = (clamped_end - 1) >> 6;
        const unsigned first_bit = static_cast<unsigned>(start & 63U);
        const unsigned last_bit =
            static_cast<unsigned>((clamped_end - 1) & 63U);
        const uint64_t head_mask = (~uint64_t{0}) << first_bit;
        const uint64_t tail_mask = (~uint64_t{0}) >> (63U - last_bit);

        if (first_word == last_word) {
            return static_cast<size_t>(
                std::popcount(words_[first_word] & head_mask & tail_mask));
        }
        size_t total =
            static_cast<size_t>(std::popcount(words_[first_word] & head_mask));
        for (size_t w = first_word + 1; w < last_word; ++w) {
            total += static_cast<size_t>(std::popcount(words_[w]));
        }
        total +=
            static_cast<size_t>(std::popcount(words_[last_word] & tail_mask));
        return total;
    }

    // Full word-level popcount across the entire bitmap (for audit/recount).
    size_t recount_dead() const noexcept {
        size_t total = 0;
        const size_t n = words_.size();
        const uint64_t* ptr = words_.data();
        for (size_t i = 0; i < n; ++i) {
            total += static_cast<size_t>(std::popcount(ptr[i]));
        }
        return total;
    }

    size_t num_tokens() const noexcept { return total_tokens_; }
    size_t word_count() const noexcept { return words_.size(); }
    size_t dead_count() const noexcept { return dead_count_; }
    size_t live_count() const noexcept { return total_tokens_ - dead_count_; }

    double dead_ratio() const noexcept {
        if (total_tokens_ == 0) {
            return 0.0;
        }
        return static_cast<double>(dead_count_) /
               static_cast<double>(total_tokens_);
    }

    size_t bitmap_bytes() const noexcept {
        return words_.size() * sizeof(uint64_t);
    }

    size_t memory_bytes() const noexcept {
        return sizeof(*this) + words_.capacity() * sizeof(uint64_t);
    }

    const uint64_t* raw_words() const noexcept { return words_.data(); }

private:
    std::vector<uint64_t> words_{};
    size_t total_tokens_ = 0;
    size_t dead_count_ = 0;
};

// ============================================================================
// 2. FileSpanIndex & AppendOnlyHunkJournal
//
// Tracks active token spans [token_start, token_end) per logical file/symbol
// ID, tombstones superseded spans in O(span_len / 64), appends new hunks with
// deterministic Erratum Headers (mitigating arXiv:2606.17107 ghost-notes),
// and records GDP Checkpoint Anchor metadata.
// ============================================================================
inline std::string format_erratum_header(const std::string& file_id,
                                         uint32_t line_start,
                                         uint32_t line_end) {
    const uint32_t lo = std::min(line_start, line_end);
    const uint32_t hi = std::max(line_start, line_end);
    return "[ERRATUM: supersedes " + file_id + " lines " + std::to_string(lo) +
           "-" + std::to_string(hi) + "; treat prior lines as obsolete]";
}

struct TokenSpan {
    uint64_t span_id = 0;
    std::string file_id;
    uint32_t line_start = 0;
    uint32_t line_end = 0;
    size_t token_start = 0;
    size_t token_end = 0;
    uint64_t commit_seq = 0;
    bool active = true;

    size_t token_length() const noexcept {
        return (token_end > token_start) ? (token_end - token_start) : 0;
    }

    bool overlaps_lines(uint32_t a, uint32_t b) const noexcept {
        const uint32_t lo = std::min(a, b);
        const uint32_t hi = std::max(a, b);
        return line_start <= hi && lo <= line_end;
    }
};

class FileSpanIndex {
public:
    uint64_t register_span(const std::string& file_id, uint32_t line_start,
                           uint32_t line_end, size_t token_start,
                           size_t token_end, uint64_t commit_seq = 0) {
        const uint32_t lo = std::min(line_start, line_end);
        const uint32_t hi = std::max(line_start, line_end);
        const size_t clamped_end = std::max(token_start, token_end);
        TokenSpan span{};
        span.span_id = ++next_span_id_;
        span.file_id = file_id;
        span.line_start = lo;
        span.line_end = hi;
        span.token_start = token_start;
        span.token_end = clamped_end;
        span.commit_seq = commit_seq;
        span.active = (clamped_end > token_start);

        const size_t slot = spans_.size();
        spans_.push_back(span);
        file_to_slots_[file_id].push_back(slot);
        if (span.active) {
            ++active_count_;
        }
        return span.span_id;
    }

    std::vector<TokenSpan> active_spans_for_file(
        const std::string& file_id) const {
        std::vector<TokenSpan> out;
        const auto it = file_to_slots_.find(file_id);
        if (it == file_to_slots_.end()) {
            return out;
        }
        for (size_t slot : it->second) {
            if (spans_[slot].active) {
                out.push_back(spans_[slot]);
            }
        }
        return out;
    }

    std::vector<TokenSpan> find_overlapping_active_spans(
        const std::string& file_id, uint32_t line_start,
        uint32_t line_end) const {
        std::vector<TokenSpan> out;
        const auto it = file_to_slots_.find(file_id);
        if (it == file_to_slots_.end()) {
            return out;
        }
        for (size_t slot : it->second) {
            const TokenSpan& s = spans_[slot];
            if (s.active && s.overlaps_lines(line_start, line_end)) {
                out.push_back(s);
            }
        }
        return out;
    }

    // Marks all active spans of file_id overlapping [line_start, line_end]
    // inactive and returns the superseded spans.
    std::vector<TokenSpan> supersede_overlapping_spans(
        const std::string& file_id, uint32_t line_start, uint32_t line_end) {
        std::vector<TokenSpan> superseded;
        const auto it = file_to_slots_.find(file_id);
        if (it == file_to_slots_.end()) {
            return superseded;
        }
        for (size_t slot : it->second) {
            TokenSpan& s = spans_[slot];
            if (s.active && s.overlaps_lines(line_start, line_end)) {
                s.active = false;
                --active_count_;
                superseded.push_back(s);
            }
        }
        return superseded;
    }

    // Marks the spans with the given ids inactive when currently active.
    // noexcept and allocation-free (pure id lookups + flag updates); used by
    // AppendOnlyHunkJournal::apply_edit so its mutation phase performs no
    // allocating bookkeeping (Opus Audit Window #2 P1 exception safety).
    size_t mark_spans_inactive(const std::vector<uint64_t>& span_ids) noexcept {
        size_t marked = 0;
        for (const uint64_t id : span_ids) {
            if (id == 0 || id > spans_.size()) {
                continue;
            }
            TokenSpan& s = spans_[static_cast<size_t>(id - 1)];
            if (s.span_id == id && s.active) {
                s.active = false;
                --active_count_;
                ++marked;
            }
        }
        return marked;
    }

    // Pre-allocates capacity for one more span registration for file_id so a
    // subsequent register_span cannot fail on vector/map growth. Call before
    // the mutation phase (Opus Audit Window #2 P1 exception safety).
    // Audit2b A5a: grow GEOMETRICALLY when full (reserve(max(16, cap*2)))
    // instead of reserve(size()+1) on every call — the old per-edit reserve
    // reallocated the span vector on every edit (quadratic total copy cost:
    // 32k edits took ~4.7 s instead of ~14 ms). Over-allocation stays bounded
    // at ~2x capacity; no shrink/re-reserve per call.
    void reserve_span_slot(const std::string& file_id) {
        if (spans_.size() == spans_.capacity()) {
            spans_.reserve(std::max<size_t>(16, spans_.capacity() * 2));
        }
        auto& slots = file_to_slots_[file_id];
        if (slots.size() == slots.capacity()) {
            slots.reserve(std::max<size_t>(16, slots.capacity() * 2));
        }
    }

    std::vector<TokenSpan> supersede_all_for_file(const std::string& file_id) {
        std::vector<TokenSpan> superseded;
        const auto it = file_to_slots_.find(file_id);
        if (it == file_to_slots_.end()) {
            return superseded;
        }
        for (size_t slot : it->second) {
            TokenSpan& s = spans_[slot];
            if (s.active) {
                s.active = false;
                --active_count_;
                superseded.push_back(s);
            }
        }
        return superseded;
    }

    const TokenSpan* find_span_by_id(uint64_t span_id) const noexcept {
        if (span_id == 0 || span_id > spans_.size()) {
            return nullptr;
        }
        const TokenSpan& s = spans_[static_cast<size_t>(span_id - 1)];
        return (s.span_id == span_id) ? &s : nullptr;
    }

    size_t active_span_count() const noexcept { return active_count_; }
    size_t total_span_count() const noexcept { return spans_.size(); }
    const std::vector<TokenSpan>& all_spans() const noexcept { return spans_; }

    void clear() noexcept {
        spans_.clear();
        file_to_slots_.clear();
        next_span_id_ = 0;
        active_count_ = 0;
    }

private:
    std::vector<TokenSpan> spans_{};
    std::unordered_map<std::string, std::vector<size_t>> file_to_slots_{};
    uint64_t next_span_id_ = 0;
    size_t active_count_ = 0;
};

struct GdpCheckpointAnchor {
    size_t anchor_pos = 0;
    uint64_t commit_seq = 0;
    size_t live_tokens_before = 0;
    size_t dead_tokens_before = 0;

    bool operator==(const GdpCheckpointAnchor& o) const noexcept {
        return anchor_pos == o.anchor_pos && commit_seq == o.commit_seq &&
               live_tokens_before == o.live_tokens_before &&
               dead_tokens_before == o.dead_tokens_before;
    }
};

struct HunkJournalEntry {
    uint64_t commit_seq = 0;
    std::string file_id;
    uint32_t superseded_line_start = 0;
    uint32_t superseded_line_end = 0;
    uint32_t new_line_start = 0;
    uint32_t new_line_end = 0;
    std::vector<std::pair<size_t, size_t>> tombstoned_ranges;
    size_t newly_tombstoned_tokens = 0;
    size_t appended_token_start = 0;
    size_t appended_token_end = 0;
    uint64_t new_span_id = 0;
    std::string erratum_header;
    GdpCheckpointAnchor gdp_anchor{};
};

class AppendOnlyHunkJournal {
public:
    explicit AppendOnlyHunkJournal(size_t initial_reserve_tokens = 0) {
        if (initial_reserve_tokens > 0) {
            bitmap_.reserve(initial_reserve_tokens);
        }
    }

    // Initial repository ingest: appends [prev_end, prev_end + token_count)
    // as a live span for (file_id, line_start..line_end).
    uint64_t ingest_span(const std::string& file_id, uint32_t line_start,
                         uint32_t line_end, size_t token_count) {
        const size_t start = bitmap_.num_tokens();
        const size_t end = start + token_count;
        bitmap_.resize(end);
        return index_.register_span(file_id, line_start, line_end, start, end,
                                    commit_seq_);
    }

    // Explicitly snapshot a GDP Checkpoint Anchor at the current tail.
    GdpCheckpointAnchor record_gdp_checkpoint() {
        GdpCheckpointAnchor anchor{};
        anchor.anchor_pos = bitmap_.num_tokens();
        anchor.commit_seq = commit_seq_;
        anchor.live_tokens_before = bitmap_.live_count();
        anchor.dead_tokens_before = bitmap_.dead_count();
        latest_anchor_ = anchor;
        checkpoints_.push_back(anchor);
        return anchor;
    }

    // Apply an append-only commit edit:
    //   1. Supersede overlapping active spans of file_id on [line_start..line_end]
    //      and tombstone them IN FULL in O(span_len / 64).
    //   2. Record GDP Checkpoint Anchor right before the appended hunk.
    //   3. Append new hunk [anchor_pos, anchor_pos + new_token_count).
    //   4. Generate deterministic Erratum Header.
    //
    // Opus Window #1 P2 (C5): because every overlapping span is tombstoned IN
    // FULL, the supersede metadata (superseded_line_start/end) and the erratum
    // header name the WHOLE affected span union — min/max over the edited line
    // range AND the line ranges of all fully-tombstoned spans — never just the
    // edited lines. A consumer reading the header can therefore never miss
    // tombstoned lines that lie outside the edited range.
    //
    // Opus Audit Window #2 P1 (overflow + exception safety): the function is
    // structured in phases so that NO mutation happens until every validation
    // and every large allocation has succeeded:
    //   phase 0 — validate new_token_count against kMaxJournalAppendTokens and
    //             against size_t overflow of app_start + new_token_count.
    //             Violation throws std::length_error with the journal
    //             completely unchanged (a near-2^64 value can no longer wrap
    //             and SHRINK the bitmap, erasing existing tombstones).
    //   phase 1 — compute the supersede set through const queries and build
    //             all entry metadata (strings/vectors) plus the returned
    //             copy; every allocation here precedes any mutation.
    //   phase 2 — grow the bitmap FIRST (the only large allocation) and
    //             reserve the entry/checkpoint/span bookkeeping vectors.
    //   phase 3 — mutate: bump commit_seq, mark spans inactive (noexcept),
    //             tombstone ranges (noexcept), record the GDP anchor, register
    //             the appended span, log the entry.
    // Strong guarantee: on std::length_error or on bad_alloc from the bitmap
    // growth / reserves / metadata builds, the journal state is unchanged.
    // Residual: a bad_alloc inside register_span's small string copy (only
    // when new_token_count > 0) can still strand a committed edit; callers
    // that need hard atomicity must pre-validate sizes (the HTTP bridge does).
    HunkJournalEntry apply_edit(const std::string& file_id,
                                uint32_t line_start, uint32_t line_end,
                                size_t new_token_count,
                                uint32_t new_line_start = 0,
                                uint32_t new_line_end = 0) {
        const uint32_t lo = std::min(line_start, line_end);
        const uint32_t hi = std::max(line_start, line_end);
        const uint32_t eff_new_lo =
            (new_line_start == 0 && new_line_end == 0)
                ? lo
                : std::min(new_line_start, new_line_end);
        const uint32_t eff_new_hi =
            (new_line_start == 0 && new_line_end == 0)
                ? hi
                : std::max(new_line_start, new_line_end);

        // ---- phase 0: validation, no mutation ------------------------------
        const size_t app_start = bitmap_.num_tokens();
        if (new_token_count > kMaxJournalAppendTokens ||
            app_start >
                std::numeric_limits<size_t>::max() - new_token_count) {
            throw std::length_error(
                "apply_edit: new_token_count exceeds kMaxJournalAppendTokens "
                "or overflows the token space");
        }
        const size_t app_end = app_start + new_token_count;

        // ---- phase 1: const supersede set + all metadata (allocations) -----
        const std::vector<TokenSpan> overlapping =
            index_.find_overlapping_active_spans(file_id, lo, hi);
        std::vector<uint64_t> supersede_ids;
        supersede_ids.reserve(overlapping.size());
        // C5: union of the edited range and ALL fully-tombstoned spans.
        uint32_t full_lo = lo;
        uint32_t full_hi = hi;
        std::vector<std::pair<size_t, size_t>> tombstoned_ranges;
        tombstoned_ranges.reserve(overlapping.size());
        for (const auto& s : overlapping) {
            supersede_ids.push_back(s.span_id);
            full_lo = std::min(full_lo, s.line_start);
            full_hi = std::max(full_hi, s.line_end);
            if (s.token_end > s.token_start) {
                tombstoned_ranges.emplace_back(s.token_start, s.token_end);
            }
        }
        HunkJournalEntry entry{};
        entry.file_id = file_id;
        entry.new_line_start = eff_new_lo;
        entry.new_line_end = eff_new_hi;
        entry.tombstoned_ranges = std::move(tombstoned_ranges);
        entry.superseded_line_start = full_lo;
        entry.superseded_line_end = full_hi;
        entry.erratum_header = format_erratum_header(file_id, full_lo, full_hi);
        entry.appended_token_start = app_start;
        entry.appended_token_end = app_end;
        // The returned copy is built now, while no mutation has happened yet.
        HunkJournalEntry out = entry;

        // ---- phase 2: remaining allocations, still pre-mutation ------------
        bitmap_.resize(app_end);  // grow-first: the only large allocation
        // Audit2b A5a: geometric growth when full instead of
        // reserve(size()+1) per edit — the old per-edit reserve reallocated
        // entries_/checkpoints_ on every edit (quadratic total copy cost).
        // Bounded at ~2x capacity; the +1 headroom the mutation phase needs
        // is preserved either way.
        if (entries_.size() == entries_.capacity()) {
            entries_.reserve(std::max<size_t>(16, entries_.capacity() * 2));
        }
        if (checkpoints_.size() == checkpoints_.capacity()) {
            checkpoints_.reserve(
                std::max<size_t>(16, checkpoints_.capacity() * 2));
        }
        if (new_token_count > 0) {
            index_.reserve_span_slot(file_id);
        }

        // ---- phase 3: mutation ----------------------------------------------
        ++commit_seq_;
        entry.commit_seq = commit_seq_;
        out.commit_seq = commit_seq_;
        index_.mark_spans_inactive(supersede_ids);
        size_t newly_tombstoned = 0;
        for (const auto& r : entry.tombstoned_ranges) {
            newly_tombstoned += bitmap_.mark_range_dead(r.first, r.second);
        }
        entry.newly_tombstoned_tokens = newly_tombstoned;
        out.newly_tombstoned_tokens = newly_tombstoned;

        // GDP checkpoint anchor immediately before the appended hunk. Built
        // manually (instead of record_gdp_checkpoint()) because the bitmap was
        // already grown in phase 2: anchor_pos must be the PRE-append tail and
        // live/dead must be measured against the pre-append extent, exactly as
        // record_gdp_checkpoint() would have reported them.
        GdpCheckpointAnchor anchor{};
        anchor.anchor_pos = app_start;
        anchor.commit_seq = commit_seq_;
        anchor.dead_tokens_before = bitmap_.dead_count();
        anchor.live_tokens_before = app_start - anchor.dead_tokens_before;
        latest_anchor_ = anchor;
        checkpoints_.push_back(anchor);
        entry.gdp_anchor = anchor;
        out.gdp_anchor = anchor;

        if (new_token_count > 0) {
            entry.new_span_id =
                index_.register_span(file_id, eff_new_lo, eff_new_hi,
                                     app_start, app_end, commit_seq_);
            out.new_span_id = entry.new_span_id;
        }
        entries_.push_back(std::move(entry));
        return out;
    }

    // Tombstone all active spans for a deleted file without appending live tokens
    // (or optionally appending an erratum-only notice hunk of notice_tokens).
    HunkJournalEntry delete_file(const std::string& file_id,
                                 size_t notice_tokens = 0) {
        ++commit_seq_;
        HunkJournalEntry entry{};
        entry.commit_seq = commit_seq_;
        entry.file_id = file_id;

        const auto superseded = index_.supersede_all_for_file(file_id);
        uint32_t min_line = std::numeric_limits<uint32_t>::max();
        uint32_t max_line = 0;
        entry.tombstoned_ranges.reserve(superseded.size());
        for (const auto& s : superseded) {
            min_line = std::min(min_line, s.line_start);
            max_line = std::max(max_line, s.line_end);
            if (s.token_end > s.token_start) {
                entry.tombstoned_ranges.emplace_back(s.token_start,
                                                     s.token_end);
                entry.newly_tombstoned_tokens +=
                    bitmap_.mark_range_dead(s.token_start, s.token_end);
            }
        }
        if (superseded.empty()) {
            min_line = 0;
            max_line = 0;
        }
        entry.superseded_line_start = min_line;
        entry.superseded_line_end = max_line;
        entry.gdp_anchor = record_gdp_checkpoint();

        const size_t app_start = bitmap_.num_tokens();
        const size_t app_end = app_start + notice_tokens;
        bitmap_.resize(app_end);
        entry.appended_token_start = app_start;
        entry.appended_token_end = app_end;
        entry.erratum_header =
            format_erratum_header(file_id, min_line, max_line);
        entries_.push_back(entry);
        return entry;
    }

    bool needs_compaction(
        double dead_ratio_thresh = kDefaultCompactionDeadRatio) const noexcept {
        if (!std::isfinite(dead_ratio_thresh) || dead_ratio_thresh <= 0.0) {
            return bitmap_.dead_count() > 0;
        }
        if (dead_ratio_thresh > 1.0) {
            return false;
        }
        return bitmap_.dead_ratio() >= dead_ratio_thresh;
    }

    // Sorted original positions of all currently live tokens (for compaction).
    std::vector<size_t> live_token_positions() const {
        std::vector<size_t> live;
        live.reserve(bitmap_.live_count());
        const size_t n_words = bitmap_.word_count();
        const size_t total = bitmap_.num_tokens();
        for (size_t w = 0; w < n_words; ++w) {
            const size_t base = w << 6;
            const size_t valid_bits = std::min<size_t>(64, total - base);
            const uint64_t valid_mask =
                (valid_bits == 64)
                    ? ~uint64_t{0}
                    : ((uint64_t{1} << valid_bits) - uint64_t{1});
            uint64_t live_bits = (~bitmap_.word(w)) & valid_mask;
            while (live_bits != 0ULL) {
                const unsigned bit =
                    static_cast<unsigned>(std::countr_zero(live_bits));
                live.push_back(base + static_cast<size_t>(bit));
                live_bits &= (live_bits - 1ULL);
            }
        }
        return live;
    }

    const TombstoneBitmap& bitmap() const noexcept { return bitmap_; }
    TombstoneBitmap& mutable_bitmap() noexcept { return bitmap_; }
    const FileSpanIndex& span_index() const noexcept { return index_; }
    const std::vector<HunkJournalEntry>& entries() const noexcept {
        return entries_;
    }
    const std::vector<GdpCheckpointAnchor>& checkpoints() const noexcept {
        return checkpoints_;
    }
    const GdpCheckpointAnchor& latest_anchor() const noexcept {
        return latest_anchor_;
    }
    uint64_t commit_seq() const noexcept { return commit_seq_; }
    size_t total_tokens() const noexcept { return bitmap_.num_tokens(); }
    size_t live_tokens() const noexcept { return bitmap_.live_count(); }
    size_t dead_tokens() const noexcept { return bitmap_.dead_count(); }
    double dead_ratio() const noexcept { return bitmap_.dead_ratio(); }

private:
    TombstoneBitmap bitmap_{};
    FileSpanIndex index_{};
    std::vector<HunkJournalEntry> entries_{};
    std::vector<GdpCheckpointAnchor> checkpoints_{};
    GdpCheckpointAnchor latest_anchor_{};
    uint64_t commit_seq_ = 0;
};

// ============================================================================
// 3. Exact DSA Top-K Tombstone Masking + 0-Change Certificate
//
// mask_scores_with_tombstones sets scores[i] = -FLT_MAX (or -DBL_MAX / -inf)
// iff bitmap.is_dead(i), skipping clean 64-token words in O(1) via word != 0.
//
// verify_zero_change_certificate proves:
//   (a) Masked Top-K over all tokens equals Top-K over physically compacted
//       live tokens (0 mismatches, exact original indices & bit-exact scores).
//   (b) Whenever unmasked Top-K contains 0 tombstoned tokens, masked Top-K is
//       bit-identical to unmasked Top-K.
// ============================================================================
enum class TombstoneMaskMode : uint8_t {
    NegMaxFinite = 0,  // -FLT_MAX / -DBL_MAX
    NegInfinity = 1,   // -infinity
};

template <typename T>
inline constexpr T tombstone_mask_value(
    TombstoneMaskMode mode = TombstoneMaskMode::NegMaxFinite) noexcept {
    static_assert(std::is_floating_point_v<T>);
    if (mode == TombstoneMaskMode::NegInfinity) {
        return -std::numeric_limits<T>::infinity();
    }
    return -std::numeric_limits<T>::max();
}

// Masks dead token positions in scores[0..n_tokens) in-place.
// Returns the number of masked entries.
template <typename T>
inline size_t mask_scores_with_tombstones(
    T* scores, size_t n_tokens, const TombstoneBitmap& bitmap,
    TombstoneMaskMode mode = TombstoneMaskMode::NegMaxFinite) noexcept {
    static_assert(std::is_floating_point_v<T>);
    if (scores == nullptr || n_tokens == 0 || bitmap.dead_count() == 0) {
        return 0;
    }
    const T mask_val = tombstone_mask_value<T>(mode);
    const size_t limit = std::min(n_tokens, bitmap.num_tokens());
    const size_t n_words = TombstoneBitmap::words_for_tokens(limit);
    size_t masked = 0;
    for (size_t w = 0; w < n_words; ++w) {
        uint64_t bits = bitmap.word(w);
        if (bits == 0ULL) {
            continue;
        }
        const size_t base = w << 6;
        const size_t valid_bits = std::min<size_t>(64, limit - base);
        if (valid_bits < 64) {
            bits &= ((uint64_t{1} << valid_bits) - uint64_t{1});
        }
        while (bits != 0ULL) {
            const unsigned bit = static_cast<unsigned>(std::countr_zero(bits));
            scores[base + static_cast<size_t>(bit)] = mask_val;
            ++masked;
            bits &= (bits - 1ULL);
        }
    }
    return masked;
}

template <typename T>
struct TopKScoreItem {
    size_t token_idx = 0;
    T score = static_cast<T>(0);

    bool bit_equals(const TopKScoreItem<T>& other) const noexcept {
        return token_idx == other.token_idx &&
               std::memcmp(&score, &other.score, sizeof(T)) == 0;
    }
};

// Deterministic Top-K selection descending by score; ties break by smaller index.
// Runs in O(N log K) time and O(K) memory via bounded min-heap.
template <typename T>
inline std::vector<TopKScoreItem<T>> select_topk_scores(const T* scores,
                                                        size_t n_tokens,
                                                        size_t top_k) {
    static_assert(std::is_floating_point_v<T>);
    if (scores == nullptr || n_tokens == 0 || top_k == 0) {
        return {};
    }
    const size_t eff_k = std::min(n_tokens, top_k);
    auto is_better = [](const TopKScoreItem<T>& a,
                        const TopKScoreItem<T>& b) noexcept {
        if (a.score != b.score) {
            return a.score > b.score;
        }
        return a.token_idx < b.token_idx;
    };
    std::vector<TopKScoreItem<T>> heap;
    heap.reserve(eff_k);
    for (size_t i = 0; i < n_tokens; ++i) {
        const TopKScoreItem<T> cand{i, scores[i]};
        if (heap.size() < eff_k) {
            heap.push_back(cand);
            std::push_heap(heap.begin(), heap.end(), is_better);
        } else if (is_better(cand, heap.front())) {
            std::pop_heap(heap.begin(), heap.end(), is_better);
            heap.back() = cand;
            std::push_heap(heap.begin(), heap.end(), is_better);
        }
    }
    std::sort(heap.begin(), heap.end(), is_better);
    return heap;
}

struct ZeroChangeCertificate {
    bool valid = false;
    bool exact_compacted_parity = false;
    bool unmasked_had_zero_tombstones = false;
    bool bit_identical_to_unmasked = false;
    bool certified = false;
    // Opus Window #1 P2 (C5) — SAFE TOP-K BOUND: effective_k == min(top_k,
    // live_count) is the largest k for which a Top-K selection over MASKED
    // scores cannot contain dead tokens. Consumers MUST clamp their requested
    // top_k to effective_k (or safe_top_k(requested)) before selecting: with
    // plain top_k > live_count the selection pads with dead sentinel entries
    // (the mask value) and returns DEAD token indices.
    size_t effective_k = 0;
    size_t live_count = 0;
    size_t compacted_mismatches = 0;
    size_t unmasked_tombstone_hits = 0;
    size_t dead_leaked_into_masked_topk = 0;
    // C5: true iff the requested top_k exceeded live_count (i.e. plain top_k
    // would have selected dead sentinel entries; effective_k is the safe bound).
    bool top_k_clamped = false;

    // C5: safe Top-K bound for consumers — min(requested, live_count).
    size_t safe_top_k(size_t requested_top_k) const noexcept {
        return std::min(requested_top_k, live_count);
    }
};

template <typename T>
inline ZeroChangeCertificate verify_zero_change_certificate(
    const T* raw_scores, size_t n_tokens, size_t top_k,
    const TombstoneBitmap& bitmap,
    TombstoneMaskMode mode = TombstoneMaskMode::NegMaxFinite) {
    static_assert(std::is_floating_point_v<T>);
    ZeroChangeCertificate cert{};
    if (raw_scores == nullptr || n_tokens == 0 || top_k == 0) {
        return cert;
    }

    const T mask_val = tombstone_mask_value<T>(mode);

    // Validate inputs and construct physically compacted live scores.
    std::vector<T> compacted_scores;
    std::vector<size_t> compacted_orig_idx;
    compacted_scores.reserve(n_tokens);
    compacted_orig_idx.reserve(n_tokens);

    for (size_t i = 0; i < n_tokens; ++i) {
        if (std::isnan(raw_scores[i])) {
            return cert;
        }
        if (!bitmap.is_dead(i)) {
            // Live scores must strictly exceed mask_val so dead sentinel
            // entries cannot collide with live entries.
            if (!(raw_scores[i] > mask_val)) {
                return cert;
            }
            compacted_scores.push_back(raw_scores[i]);
            compacted_orig_idx.push_back(i);
        }
    }

    cert.valid = true;
    cert.live_count = compacted_scores.size();
    cert.effective_k = std::min(top_k, cert.live_count);
    // C5: flag when the requested top_k exceeded the live count — consumers
    // must use effective_k / safe_top_k() as the selection bound.
    cert.top_k_clamped = (top_k > cert.live_count);

    // Unmasked Top-K over raw scores.
    const auto unmasked_topk = select_topk_scores(raw_scores, n_tokens, top_k);
    for (const auto& item : unmasked_topk) {
        if (bitmap.is_dead(item.token_idx)) {
            ++cert.unmasked_tombstone_hits;
        }
    }
    cert.unmasked_had_zero_tombstones = (cert.unmasked_tombstone_hits == 0);

    // Masked Top-K over full token array (NO bitmap consulted during Top-K!).
    std::vector<T> masked_scores(raw_scores, raw_scores + n_tokens);
    mask_scores_with_tombstones(masked_scores.data(), n_tokens, bitmap, mode);
    const auto masked_topk =
        select_topk_scores(masked_scores.data(), n_tokens, cert.effective_k);

    // Top-K over physically compacted live tokens, remapped to original indices.
    auto compacted_topk = select_topk_scores(
        compacted_scores.data(), compacted_scores.size(), cert.effective_k);
    for (auto& item : compacted_topk) {
        item.token_idx = compacted_orig_idx[item.token_idx];
    }

    // (a) Check exact parity between masked Top-K and physically compacted Top-K.
    size_t mismatches = 0;
    size_t dead_leaks = 0;
    if (masked_topk.size() != compacted_topk.size()) {
        mismatches = std::max(masked_topk.size(), compacted_topk.size());
    } else {
        for (size_t r = 0; r < masked_topk.size(); ++r) {
            if (bitmap.is_dead(masked_topk[r].token_idx)) {
                ++dead_leaks;
            }
            if (!masked_topk[r].bit_equals(compacted_topk[r])) {
                ++mismatches;
            }
        }
    }
    cert.compacted_mismatches = mismatches;
    cert.dead_leaked_into_masked_topk = dead_leaks;
    cert.exact_compacted_parity = (mismatches == 0 && dead_leaks == 0);

    // (b) Check bit-identical Top-K when unmasked Top-K had 0 tombstones.
    if (cert.unmasked_had_zero_tombstones) {
        bool identical = (masked_topk.size() == unmasked_topk.size());
        if (identical) {
            for (size_t r = 0; r < masked_topk.size(); ++r) {
                if (!masked_topk[r].bit_equals(unmasked_topk[r])) {
                    identical = false;
                    break;
                }
            }
        }
        cert.bit_identical_to_unmasked = identical;
    }

    cert.certified = cert.valid && cert.exact_compacted_parity &&
                     (!cert.unmasked_had_zero_tombstones ||
                      cert.bit_identical_to_unmasked);
    return cert;
}

// ============================================================================
// 4. Compact DSA-RevIdx Reverse-Attention Block Graph (512-token blocks)
//
// Lightweight host-RAM CSR tracker mapping src_block -> sorted unique causal
// downstream dst_blocks that attended to src_block.
// Answers affected_downstream_blocks(modified_src_blocks, max_hops,
// fallback_ratio_thresh): returns either the small sorted downstream block list
// for surgical re-append OR should_fallback_to_suffix_prefill = true when
// contamination fan-out exceeds fallback_ratio_thresh (e.g. central header).
// Opus Window #1 P2 (C5): queries NEVER fail open — out-of-range source blocks
// and max_hops cut-offs set DownstreamImpactResult::coverage_ok = false (with
// truncated / out_of_range_src_count / unexplored_block_count details and
// cumulative counters), so an empty affected_blocks list can no longer be
// mistaken for "nothing else affected".
// ============================================================================
struct DownstreamImpactResult {
    bool should_fallback_to_suffix_prefill = false;
    std::vector<uint32_t> affected_blocks;
    uint32_t min_modified_block = 0;
    size_t suffix_block_count = 0;
    size_t downstream_block_count = 0;
    double contamination_ratio = 0.0;
    double global_contamination_ratio = 0.0;
    uint32_t hops_explored = 0;
    // Opus Window #1 P2 (C5) — FAIL-OPEN GUARDS. coverage_ok == false whenever
    // the query could NOT cover the full downstream closure:
    //   - requested source blocks outside [0, num_blocks) were skipped
    //     (counted in out_of_range_src_count), or
    //   - the BFS hop budget was exhausted while unexplored frontier blocks
    //     remained (truncated == true, unexplored_block_count = frontier size).
    // Consumers MUST NOT treat affected_blocks as a complete affected-set when
    // !coverage_ok: an empty or partial list then means "unknown", not "none".
    bool coverage_ok = true;
    bool truncated = false;
    size_t out_of_range_src_count = 0;
    size_t unexplored_block_count = 0;
};

class DsaReverseAttentionIndex {
public:
    explicit DsaReverseAttentionIndex(
        size_t num_blocks = 0, size_t block_tokens = kRevIdxBlockTokens,
        bool enforce_causal = true)
        : num_blocks_(num_blocks),
          block_tokens_(block_tokens == 0 ? kRevIdxBlockTokens : block_tokens),
          enforce_causal_(enforce_causal) {
        csr_offsets_.assign(num_blocks_ + 1, 0U);
    }

    static DsaReverseAttentionIndex for_token_count(
        size_t num_tokens, size_t block_tokens = kRevIdxBlockTokens,
        bool enforce_causal = true) {
        const size_t bt = (block_tokens == 0) ? kRevIdxBlockTokens : block_tokens;
        const size_t blocks = (num_tokens == 0) ? 0 : ((num_tokens - 1) / bt) + 1;
        return DsaReverseAttentionIndex(blocks, bt, enforce_causal);
    }

    size_t block_of_token(size_t token_pos) const noexcept {
        return token_pos / block_tokens_;
    }

    size_t num_blocks() const noexcept { return num_blocks_; }
    size_t block_tokens() const noexcept { return block_tokens_; }
    bool enforce_causal() const noexcept { return enforce_causal_; }

    void resize_blocks(size_t new_num_blocks) {
        if (new_num_blocks == num_blocks_) {
            return;
        }
        if (new_num_blocks > num_blocks_) {
            const uint32_t tail_off =
                csr_offsets_.empty() ? 0U : csr_offsets_.back();
            csr_offsets_.resize(new_num_blocks + 1, tail_off);
            num_blocks_ = new_num_blocks;
        } else {
            // Rebuild CSR discarding out-of-range edges.
            materialize_csr();
            std::vector<std::pair<uint32_t, uint32_t>> kept;
            for (size_t s = 0; s < new_num_blocks; ++s) {
                for (uint32_t idx = csr_offsets_[s]; idx < csr_offsets_[s + 1];
                     ++idx) {
                    const uint32_t dst = csr_dst_blocks_[idx];
                    if (dst < new_num_blocks) {
                        kept.emplace_back(static_cast<uint32_t>(s), dst);
                    }
                }
            }
            num_blocks_ = new_num_blocks;
            csr_offsets_.assign(num_blocks_ + 1, 0U);
            csr_dst_blocks_.clear();
            pending_edges_ = std::move(kept);
            csr_dirty_ = !pending_edges_.empty();
        }
    }

    // Record that downstream block dst_block attended to upstream src_block.
    // Auto-grows num_blocks_ if dst_block or src_block >= num_blocks_.
    // Rejects self-edges (dst == src) and (when enforce_causal_) acausal edges
    // (dst < src).
    bool record_block_attention(uint32_t dst_block, uint32_t src_block) {
        if (dst_block == src_block) {
            return false;
        }
        if (enforce_causal_ && dst_block < src_block) {
            return false;
        }
        const size_t needed =
            static_cast<size_t>(std::max(dst_block, src_block)) + 1;
        if (needed > num_blocks_) {
            resize_blocks(needed);
        }
        pending_edges_.emplace_back(src_block, dst_block);
        csr_dirty_ = true;
        return true;
    }

    bool record_token_attention(size_t dst_token, size_t src_token) {
        return record_block_attention(
            static_cast<uint32_t>(block_of_token(dst_token)),
            static_cast<uint32_t>(block_of_token(src_token)));
    }

    // Compact all pending edges into deduplicated CSR arrays.
    void finalize_csr() const { materialize_csr(); }

    size_t edge_count() const {
        materialize_csr();
        return csr_dst_blocks_.size();
    }

    // Opus Window #1 P2 (C5): cumulative fail-open counters across all
    // affected_downstream_blocks*() queries on this index.
    uint64_t total_out_of_range_src_blocks() const noexcept {
        return total_out_of_range_src_blocks_;
    }
    uint64_t total_truncated_queries() const noexcept {
        return total_truncated_queries_;
    }

    size_t memory_bytes() const {
        materialize_csr();
        return sizeof(*this) + csr_offsets_.capacity() * sizeof(uint32_t) +
               csr_dst_blocks_.capacity() * sizeof(uint32_t) +
               pending_edges_.capacity() *
                   sizeof(std::pair<uint32_t, uint32_t>);
    }

    // Query direct 1-hop downstream neighbors of src_block.
    // NOTE (Opus Window #1 P2 C5): an out-of-range src_block returns an empty
    // vector — use affected_downstream_blocks() when the coverage_ok /
    // out_of_range_src_count guards are needed (this raw accessor keeps its
    // signature for existing callers).
    std::vector<uint32_t> direct_dependents(uint32_t src_block) const {
        materialize_csr();
        if (src_block >= num_blocks_) {
            return {};
        }
        return std::vector<uint32_t>(
            csr_dst_blocks_.begin() + csr_offsets_[src_block],
            csr_dst_blocks_.begin() + csr_offsets_[src_block + 1]);
    }

    // Multi-hop BFS from modified_src_blocks up to max_hops.
    // Returns either the small sorted downstream block list for surgical
    // re-append OR should_fallback_to_suffix_prefill = true if contamination
    // ratio exceeds fallback_ratio_thresh.
    //
    // Opus Window #1 P2 (C5): the result carries fail-open guards — see
    // DownstreamImpactResult::coverage_ok / truncated. Out-of-range source
    // blocks and max_hops cut-offs are COUNTED (per result and cumulatively
    // via total_out_of_range_src_blocks() / total_truncated_queries()) instead
    // of silently looking like "nothing else affected".
    DownstreamImpactResult affected_downstream_blocks(
        const std::vector<uint32_t>& modified_src_blocks,
        uint32_t max_hops = kDefaultRevIdxMaxHops,
        double fallback_ratio_thresh = kDefaultRevIdxFallbackRatio) const {
        materialize_csr();
        DownstreamImpactResult res{};
        if (modified_src_blocks.empty()) {
            return res;  // vacuous query: nothing requested, coverage OK
        }
        if (num_blocks_ == 0) {
            // C5: every requested source block is outside the (empty) index.
            res.out_of_range_src_count = modified_src_blocks.size();
            res.coverage_ok = false;
            total_out_of_range_src_blocks_ += res.out_of_range_src_count;
            return res;
        }

        // Deduplicate valid modified source blocks; count out-of-range ones.
        std::vector<uint8_t> is_source(num_blocks_, 0);
        std::vector<uint8_t> visited(num_blocks_, 0);
        std::vector<uint32_t> frontier;
        frontier.reserve(modified_src_blocks.size());

        uint32_t min_mod = std::numeric_limits<uint32_t>::max();
        for (uint32_t b : modified_src_blocks) {
            if (b >= num_blocks_) {
                ++res.out_of_range_src_count;  // C5: counted, never silent
                continue;
            }
            if (is_source[b] != 0) {
                continue;
            }
            is_source[b] = 1;
            visited[b] = 1;
            frontier.push_back(b);
            min_mod = std::min(min_mod, b);
        }
        if (res.out_of_range_src_count > 0) {
            res.coverage_ok = false;
            total_out_of_range_src_blocks_ += res.out_of_range_src_count;
        }
        if (frontier.empty()) {
            return res;  // all requested sources were out of range
        }

        res.min_modified_block = min_mod;
        res.suffix_block_count = num_blocks_ - static_cast<size_t>(min_mod);

        if (max_hops == 0) {
            // C5: zero hop budget with a non-empty frontier — the search is
            // cut off immediately; an empty affected_blocks would look like
            // "nothing else affected" although downstream blocks may exist.
            res.truncated = true;
            res.unexplored_block_count = frontier.size();
            res.coverage_ok = false;
            ++total_truncated_queries_;
            return res;
        }

        std::vector<uint32_t> downstream;
        std::vector<uint32_t> next_frontier;
        uint32_t hop = 0;
        while (hop < max_hops && !frontier.empty()) {
            next_frontier.clear();
            bool discovered_any = false;
            for (uint32_t src : frontier) {
                const uint32_t beg = csr_offsets_[src];
                const uint32_t end = csr_offsets_[src + 1];
                for (uint32_t e = beg; e < end; ++e) {
                    const uint32_t dst = csr_dst_blocks_[e];
                    if (dst < num_blocks_ && visited[dst] == 0) {
                        visited[dst] = 1;
                        downstream.push_back(dst);
                        next_frontier.push_back(dst);
                        discovered_any = true;
                    }
                }
            }
            ++hop;
            if (!discovered_any) {
                frontier.clear();  // fully explored: nothing left to visit
                break;
            }
            frontier.swap(next_frontier);
        }
        // C5: truncated iff the hop budget ran out while unexplored frontier
        // blocks remained (the loop can only exit with a non-empty frontier
        // via hop >= max_hops). affected_blocks may then be incomplete.
        if (!frontier.empty()) {
            res.truncated = true;
            res.unexplored_block_count = frontier.size();
            res.coverage_ok = false;
            ++total_truncated_queries_;
        }
        res.hops_explored = hop;
        res.downstream_block_count = downstream.size();

        if (res.suffix_block_count > 0) {
            res.contamination_ratio =
                static_cast<double>(res.downstream_block_count) /
                static_cast<double>(res.suffix_block_count);
        }
        res.global_contamination_ratio =
            static_cast<double>(res.downstream_block_count) /
            static_cast<double>(num_blocks_);

        const double eff_thresh =
            std::isfinite(fallback_ratio_thresh)
                ? std::clamp(fallback_ratio_thresh, 0.0, 1.0)
                : 0.0;

        if (res.downstream_block_count > 0 &&
            res.contamination_ratio > eff_thresh) {
            res.should_fallback_to_suffix_prefill = true;
            res.affected_blocks.clear();
        } else {
            std::sort(downstream.begin(), downstream.end());
            res.should_fallback_to_suffix_prefill = false;
            res.affected_blocks = std::move(downstream);
        }
        return res;
    }

    // Convenience overload converting tombstoned token ranges [start, end)
    // directly into modified source blocks.
    // Opus Window #1 P2 (C5): token ranges extending beyond the index are
    // COUNTED (out_of_range_src_count) and set coverage_ok = false instead of
    // being silently clipped.
    DownstreamImpactResult affected_downstream_blocks_for_ranges(
        const std::vector<std::pair<size_t, size_t>>& tombstoned_token_ranges,
        uint32_t max_hops = kDefaultRevIdxMaxHops,
        double fallback_ratio_thresh = kDefaultRevIdxFallbackRatio) const {
        std::vector<uint32_t> src_blocks;
        size_t clipped_blocks = 0;
        for (const auto& [t_start, t_end] : tombstoned_token_ranges) {
            if (t_end <= t_start) {
                continue;
            }
            const size_t b_start = block_of_token(t_start);
            const size_t b_end = block_of_token(t_end - 1);
            if (b_start < num_blocks_) {
                const size_t last = std::min(b_end, num_blocks_ - size_t{1});
                for (size_t b = b_start; b <= last; ++b) {
                    src_blocks.push_back(static_cast<uint32_t>(b));
                }
                if (b_end >= num_blocks_) {
                    clipped_blocks += (b_end - num_blocks_ + 1ULL);
                }
            } else {
                clipped_blocks += (b_end - b_start + 1ULL);
            }
        }
        DownstreamImpactResult res = affected_downstream_blocks(
            src_blocks, max_hops, fallback_ratio_thresh);
        if (clipped_blocks > 0) {
            res.out_of_range_src_count += clipped_blocks;
            res.coverage_ok = false;
            total_out_of_range_src_blocks_ += clipped_blocks;
        }
        return res;
    }

    void clear() noexcept {
        csr_offsets_.assign(num_blocks_ + 1, 0U);
        csr_dst_blocks_.clear();
        pending_edges_.clear();
        csr_dirty_ = false;
    }

private:
    void materialize_csr() const {
        if (!csr_dirty_) {
            return;
        }
        // Merge existing CSR edges + pending edges into sorted unique CSR.
        std::vector<std::pair<uint32_t, uint32_t>> all_edges;
        all_edges.reserve(csr_dst_blocks_.size() + pending_edges_.size());
        const size_t old_n =
            csr_offsets_.empty() ? 0 : (csr_offsets_.size() - 1);
        for (size_t s = 0; s < old_n && s < num_blocks_; ++s) {
            for (uint32_t idx = csr_offsets_[s]; idx < csr_offsets_[s + 1];
                 ++idx) {
                all_edges.emplace_back(static_cast<uint32_t>(s),
                                       csr_dst_blocks_[idx]);
            }
        }
        all_edges.insert(all_edges.end(), pending_edges_.begin(),
                         pending_edges_.end());
        pending_edges_.clear();
        pending_edges_.shrink_to_fit();

        std::sort(all_edges.begin(), all_edges.end());
        all_edges.erase(std::unique(all_edges.begin(), all_edges.end()),
                        all_edges.end());

        csr_offsets_.assign(num_blocks_ + 1, 0U);
        for (const auto& [src, dst] : all_edges) {
            if (src < num_blocks_ && dst < num_blocks_) {
                ++csr_offsets_[static_cast<size_t>(src) + 1];
            }
        }
        for (size_t s = 0; s < num_blocks_; ++s) {
            csr_offsets_[s + 1] += csr_offsets_[s];
        }
        csr_dst_blocks_.resize(csr_offsets_[num_blocks_]);
        std::vector<uint32_t> write_pos(csr_offsets_.begin(),
                                        csr_offsets_.begin() + num_blocks_);
        for (const auto& [src, dst] : all_edges) {
            if (src < num_blocks_ && dst < num_blocks_) {
                csr_dst_blocks_[write_pos[src]++] = dst;
            }
        }
        csr_dst_blocks_.shrink_to_fit();
        csr_dirty_ = false;
    }

    size_t num_blocks_ = 0;
    size_t block_tokens_ = kRevIdxBlockTokens;
    bool enforce_causal_ = true;
    mutable std::vector<uint32_t> csr_offsets_{};
    mutable std::vector<uint32_t> csr_dst_blocks_{};
    mutable std::vector<std::pair<uint32_t, uint32_t>> pending_edges_{};
    mutable bool csr_dirty_ = false;
    // C5: cumulative fail-open counters (updated by the const query methods;
    // the class is externally synchronized per its contract, like csr_ above).
    mutable uint64_t total_out_of_range_src_blocks_ = 0;
    mutable uint64_t total_truncated_queries_ = 0;
};

}  // namespace tombstone_journal
}  // namespace nemochonk
}  // namespace hf
