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
    //      and tombstone them in O(span_len / 64).
    //   2. Record GDP Checkpoint Anchor right before the appended hunk.
    //   3. Append new hunk [anchor_pos, anchor_pos + new_token_count).
    //   4. Generate deterministic Erratum Header.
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

        ++commit_seq_;

        HunkJournalEntry entry{};
        entry.commit_seq = commit_seq_;
        entry.file_id = file_id;
        entry.superseded_line_start = lo;
        entry.superseded_line_end = hi;
        entry.new_line_start = eff_new_lo;
        entry.new_line_end = eff_new_hi;

        const auto superseded =
            index_.supersede_overlapping_spans(file_id, lo, hi);
        entry.tombstoned_ranges.reserve(superseded.size());
        for (const auto& s : superseded) {
            if (s.token_end > s.token_start) {
                entry.tombstoned_ranges.emplace_back(s.token_start,
                                                     s.token_end);
                entry.newly_tombstoned_tokens +=
                    bitmap_.mark_range_dead(s.token_start, s.token_end);
            }
        }

        // Capture GDP checkpoint anchor immediately before appending new hunk.
        entry.gdp_anchor = record_gdp_checkpoint();

        const size_t app_start = bitmap_.num_tokens();
        const size_t app_end = app_start + new_token_count;
        bitmap_.resize(app_end);
        entry.appended_token_start = app_start;
        entry.appended_token_end = app_end;

        if (new_token_count > 0) {
            entry.new_span_id =
                index_.register_span(file_id, eff_new_lo, eff_new_hi,
                                     app_start, app_end, commit_seq_);
        }
        entry.erratum_header = format_erratum_header(file_id, lo, hi);
        entries_.push_back(entry);
        return entry;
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
    size_t effective_k = 0;
    size_t live_count = 0;
    size_t compacted_mismatches = 0;
    size_t unmasked_tombstone_hits = 0;
    size_t dead_leaked_into_masked_topk = 0;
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

    size_t memory_bytes() const {
        materialize_csr();
        return sizeof(*this) + csr_offsets_.capacity() * sizeof(uint32_t) +
               csr_dst_blocks_.capacity() * sizeof(uint32_t) +
               pending_edges_.capacity() *
                   sizeof(std::pair<uint32_t, uint32_t>);
    }

    // Query direct 1-hop downstream neighbors of src_block.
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
    DownstreamImpactResult affected_downstream_blocks(
        const std::vector<uint32_t>& modified_src_blocks,
        uint32_t max_hops = kDefaultRevIdxMaxHops,
        double fallback_ratio_thresh = kDefaultRevIdxFallbackRatio) const {
        materialize_csr();
        DownstreamImpactResult res{};
        if (num_blocks_ == 0 || modified_src_blocks.empty()) {
            return res;
        }

        // Deduplicate valid modified source blocks.
        std::vector<uint8_t> is_source(num_blocks_, 0);
        std::vector<uint8_t> visited(num_blocks_, 0);
        std::vector<uint32_t> frontier;
        frontier.reserve(modified_src_blocks.size());

        uint32_t min_mod = std::numeric_limits<uint32_t>::max();
        for (uint32_t b : modified_src_blocks) {
            if (b >= num_blocks_ || is_source[b] != 0) {
                continue;
            }
            is_source[b] = 1;
            visited[b] = 1;
            frontier.push_back(b);
            min_mod = std::min(min_mod, b);
        }
        if (frontier.empty()) {
            return res;
        }

        res.min_modified_block = min_mod;
        res.suffix_block_count = num_blocks_ - static_cast<size_t>(min_mod);

        if (max_hops == 0) {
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
                break;
            }
            frontier.swap(next_frontier);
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
    DownstreamImpactResult affected_downstream_blocks_for_ranges(
        const std::vector<std::pair<size_t, size_t>>& tombstoned_token_ranges,
        uint32_t max_hops = kDefaultRevIdxMaxHops,
        double fallback_ratio_thresh = kDefaultRevIdxFallbackRatio) const {
        std::vector<uint32_t> src_blocks;
        for (const auto& [t_start, t_end] : tombstoned_token_ranges) {
            if (t_end <= t_start) {
                continue;
            }
            const size_t b_start = block_of_token(t_start);
            const size_t b_end = block_of_token(t_end - 1);
            for (size_t b = b_start; b <= b_end && b < num_blocks_; ++b) {
                src_blocks.push_back(static_cast<uint32_t>(b));
            }
        }
        return affected_downstream_blocks(src_blocks, max_hops,
                                          fallback_ratio_thresh);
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
};

}  // namespace tombstone_journal
}  // namespace nemochonk
}  // namespace hf
