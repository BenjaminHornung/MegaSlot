#pragma once

// Wave-154-D (CONTRACT_53 / N114-B144): Radical Zero-Branch Indexing, Range Filtering &
// Random-Access Compression Pack.
//
// Five pure ISO C++20 primitives (ZERO <regex>, ZERO __int128, ZERO CUDA/HIP headers):
//   1. EytzingerBfsIndex<T> + PartitionedEliasFanoCodec + WaveletMatrix512  (H293-1)
//   2. SurfRangeFilter (LOUDS-Sparse FST: Base / Hash8 / Real8)             (Z57-1)
//   3. FasterHybridLogCpr (3-region HybridLog + fuzzy CPR checkpoint FSM)   (Z57-2)
//   4. FsstRandomAccessCodec (<=255 1..8-B symbols, escape 0xFF, O(1) dec)  (Z58-1)
//   5. BitWeavingSwarScanner (BitWeaving/H SWAR + BitWeaving/V early-prune) (Z58-2)
//
// All corresponding runtime flags in settings_registry.hpp default to "0" (opt-in).

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <queue>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace hf {
namespace nemochonk {
namespace w154d {

// ============================================================================
// Shared pure-C++20 deterministic helpers
// ============================================================================

inline constexpr std::uint64_t splitmix64_step(std::uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31U);
}

inline constexpr std::uint64_t fnv1a_bytes(std::string_view s) noexcept {
    std::uint64_t h = 14695981039346656037ULL;
    for (char ch : s) {
        h ^= static_cast<std::uint64_t>(static_cast<std::uint8_t>(ch));
        h *= 1099511628211ULL;
    }
    return h;
}

inline constexpr std::uint8_t surf_hash8(std::string_view s) noexcept {
    std::uint64_t h = splitmix64_step(fnv1a_bytes(s) ^ (static_cast<std::uint64_t>(s.size()) * 0xD6E8FEB86659FD93ULL));
    return static_cast<std::uint8_t>(h & 0xFFULL);
}

// ============================================================================
// Compact BitVector with 256-bit superblock rank1/rank0 and word-level select
// ============================================================================

class CompactBitVector {
public:
    static constexpr std::size_t kSuperblockWords = 4;   // 256 bits per superblock
    static constexpr std::size_t kSuperblockBits = 256;

    CompactBitVector() = default;

    explicit CompactBitVector(std::size_t n_bits)
        : n_bits_(n_bits), words_((n_bits + 63U) / 64U, 0ULL) {}

    void reset(std::size_t n_bits) {
        n_bits_ = n_bits;
        words_.assign((n_bits + 63U) / 64U, 0ULL);
        sb_rank1_.clear();
        total_ones_ = 0;
        built_ = false;
    }

    void push_back(bool bit) {
        const std::size_t idx = n_bits_++;
        if ((idx & 63U) == 0U) {
            words_.push_back(0ULL);
        }
        if (bit) {
            words_[idx >> 6U] |= (1ULL << (idx & 63U));
        }
        built_ = false;
    }

    void set(std::size_t idx, bool bit = true) noexcept {
        assert(idx < n_bits_);
        const std::uint64_t mask = 1ULL << (idx & 63U);
        if (bit) {
            words_[idx >> 6U] |= mask;
        } else {
            words_[idx >> 6U] &= ~mask;
        }
        built_ = false;
    }

    [[nodiscard]] bool get(std::size_t idx) const noexcept {
        assert(idx < n_bits_);
        return ((words_[idx >> 6U] >> (idx & 63U)) & 1ULL) != 0ULL;
    }

    [[nodiscard]] std::size_t size() const noexcept { return n_bits_; }
    [[nodiscard]] bool empty() const noexcept { return n_bits_ == 0U; }
    [[nodiscard]] std::size_t total_ones() const noexcept { return total_ones_; }
    [[nodiscard]] std::size_t total_zeros() const noexcept { return n_bits_ - total_ones_; }

    // Write `width` (1..32) bits of `value` starting at bit offset `bit_pos`.
    void set_bits(std::size_t bit_pos, unsigned width, std::uint32_t value) noexcept {
        if (width == 0U) return;
        assert(width <= 32U && bit_pos + width <= n_bits_);
        const std::size_t w_idx = bit_pos >> 6U;
        const unsigned off = static_cast<unsigned>(bit_pos & 63U);
        const std::uint64_t mask = (width == 64U) ? ~0ULL : ((1ULL << width) - 1ULL);
        const std::uint64_t v = static_cast<std::uint64_t>(value) & mask;
        words_[w_idx] = (words_[w_idx] & ~(mask << off)) | (v << off);
        if (off + width > 64U) {
            const unsigned spill = 64U - off;
            const std::uint64_t hi_mask = mask >> spill;
            words_[w_idx + 1U] = (words_[w_idx + 1U] & ~hi_mask) | (v >> spill);
        }
        built_ = false;
    }

    [[nodiscard]] std::uint32_t get_bits(std::size_t bit_pos, unsigned width) const noexcept {
        if (width == 0U) return 0U;
        assert(width <= 32U && bit_pos + width <= n_bits_);
        const std::size_t w_idx = bit_pos >> 6U;
        const unsigned off = static_cast<unsigned>(bit_pos & 63U);
        const std::uint64_t mask = (width == 64U) ? ~0ULL : ((1ULL << width) - 1ULL);
        std::uint64_t v = words_[w_idx] >> off;
        if (off + width > 64U) {
            v |= words_[w_idx + 1U] << (64U - off);
        }
        return static_cast<std::uint32_t>(v & mask);
    }

    void build_rank_directory() {
        // Mask out unused tail bits in the final word so popcount is exact.
        if (!words_.empty()) {
            const unsigned rem = static_cast<unsigned>(n_bits_ & 63U);
            if (rem != 0U) {
                words_.back() &= (1ULL << rem) - 1ULL;
            }
        }
        const std::size_t n_sb = (words_.size() + kSuperblockWords - 1U) / kSuperblockWords;
        sb_rank1_.assign(n_sb + 1U, 0U);
        std::size_t acc = 0;
        for (std::size_t i = 0; i < words_.size(); ++i) {
            if ((i & (kSuperblockWords - 1U)) == 0U) {
                sb_rank1_[i / kSuperblockWords] = static_cast<std::uint32_t>(acc);
            }
            acc += static_cast<std::size_t>(std::popcount(words_[i]));
        }
        sb_rank1_[n_sb] = static_cast<std::uint32_t>(acc);
        total_ones_ = acc;
        built_ = true;
    }

    // Number of 1-bits in [0, pos).
    [[nodiscard]] std::size_t rank1(std::size_t pos) const noexcept {
        assert(built_);
        if (pos == 0U) return 0U;
        if (pos >= n_bits_) return total_ones_;
        const std::size_t w_idx = pos >> 6U;
        const std::size_t sb = w_idx / kSuperblockWords;
        std::size_t acc = sb_rank1_[sb];
        const std::size_t sb_start = sb * kSuperblockWords;
        for (std::size_t i = sb_start; i < w_idx; ++i) {
            acc += static_cast<std::size_t>(std::popcount(words_[i]));
        }
        const unsigned rem = static_cast<unsigned>(pos & 63U);
        if (rem != 0U) {
            acc += static_cast<std::size_t>(std::popcount(words_[w_idx] & ((1ULL << rem) - 1ULL)));
        }
        return acc;
    }

    // Number of 0-bits in [0, pos).
    [[nodiscard]] std::size_t rank0(std::size_t pos) const noexcept {
        if (pos >= n_bits_) return n_bits_ - total_ones_;
        return pos - rank1(pos);
    }

    // Position of the k-th 1-bit (0-indexed). Returns npos if k >= total_ones().
    [[nodiscard]] std::size_t select1(std::size_t k) const noexcept {
        assert(built_);
        if (k >= total_ones_) return std::numeric_limits<std::size_t>::max();
        const std::size_t n_sb = sb_rank1_.size() - 1U;
        // Binary search for largest sb with sb_rank1_[sb] <= k.
        std::size_t lo = 0;
        std::size_t hi = n_sb;
        while (lo + 1U < hi) {
            const std::size_t mid = lo + ((hi - lo) >> 1U);
            if (sb_rank1_[mid] <= k) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        std::size_t rem = k - sb_rank1_[lo];
        const std::size_t w_end = std::min(words_.size(), (lo + 1U) * kSuperblockWords);
        for (std::size_t w = lo * kSuperblockWords; w < w_end; ++w) {
            const std::uint64_t word = words_[w];
            const std::size_t pc = static_cast<std::size_t>(std::popcount(word));
            if (rem < pc) {
                return (w << 6U) + select_in_word(word, rem);
            }
            rem -= pc;
        }
        return std::numeric_limits<std::size_t>::max();
    }

    // Position of the k-th 0-bit (0-indexed). Returns npos if k >= total_zeros().
    [[nodiscard]] std::size_t select0(std::size_t k) const noexcept {
        assert(built_);
        if (k >= total_zeros()) return std::numeric_limits<std::size_t>::max();
        const std::size_t n_sb = sb_rank1_.size() - 1U;
        std::size_t lo = 0;
        std::size_t hi = n_sb;
        while (lo + 1U < hi) {
            const std::size_t mid = lo + ((hi - lo) >> 1U);
            const std::size_t sb_bits = std::min(n_bits_, mid * kSuperblockBits);
            const std::size_t z = sb_bits - sb_rank1_[mid];
            if (z <= k) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        const std::size_t sb_start_bit = lo * kSuperblockBits;
        std::size_t rem = k - (sb_start_bit - sb_rank1_[lo]);
        const std::size_t w_end = std::min(words_.size(), (lo + 1U) * kSuperblockWords);
        for (std::size_t w = lo * kSuperblockWords; w < w_end; ++w) {
            const std::uint64_t valid = (w + 1U < words_.size() || (n_bits_ & 63U) == 0U)
                                            ? ~0ULL
                                            : ((1ULL << (n_bits_ & 63U)) - 1ULL);
            const std::uint64_t zword = (~words_[w]) & valid;
            const std::size_t zc = static_cast<std::size_t>(std::popcount(zword));
            if (rem < zc) {
                return (w << 6U) + select_in_word(zword, rem);
            }
            rem -= zc;
        }
        return std::numeric_limits<std::size_t>::max();
    }

    // Raw payload bits vs directory bits (conservative accounting).
    [[nodiscard]] std::size_t raw_bits() const noexcept { return n_bits_; }
    [[nodiscard]] std::size_t directory_bits() const noexcept {
        return sb_rank1_.size() * 32U;
    }
    [[nodiscard]] std::size_t total_bits() const noexcept {
        return words_.size() * 64U + directory_bits();
    }
    [[nodiscard]] std::size_t memory_bytes() const noexcept {
        return words_.size() * sizeof(std::uint64_t) + sb_rank1_.size() * sizeof(std::uint32_t);
    }

    [[nodiscard]] const std::vector<std::uint64_t>& words() const noexcept { return words_; }

private:
    static std::size_t select_in_word(std::uint64_t word, std::size_t k) noexcept {
        for (std::size_t i = 0; i < k; ++i) {
            word &= (word - 1ULL);
        }
        return static_cast<std::size_t>(std::countr_zero(word));
    }

    std::size_t n_bits_ = 0;
    std::vector<std::uint64_t> words_;
    std::vector<std::uint32_t> sb_rank1_;
    std::size_t total_ones_ = 0;
    bool built_ = false;
};

// ============================================================================
// P1a (H293-1): EytzingerBfsIndex<T> — 1-indexed BFS layout, branchless search
// ============================================================================

template <typename T>
class EytzingerBfsIndex {
    static_assert(std::totally_ordered<T>, "EytzingerBfsIndex requires totally ordered T");

public:
    static constexpr std::size_t kNotFound = 0;

    EytzingerBfsIndex() = default;

    // Build from a pre-sorted non-decreasing span. Returns false if unsorted.
    bool build_from_sorted(std::span<const T> sorted) {
        for (std::size_t i = 1; i < sorted.size(); ++i) {
            if (sorted[i] < sorted[i - 1U]) {
                return false;
            }
        }
        n_ = sorted.size();
        a_.assign(n_ + 1U, T{});
        std::size_t src_idx = 0;
        build_inorder_bfs(sorted.data(), n_, src_idx, 1U);
        assert(src_idx == n_);
        return true;
    }

    bool build_from_sorted(const std::vector<T>& sorted) {
        return build_from_sorted(std::span<const T>(sorted.data(), sorted.size()));
    }

    [[nodiscard]] std::size_t size() const noexcept { return n_; }
    [[nodiscard]] bool empty() const noexcept { return n_ == 0U; }

    // 1-indexed element access (valid for 1 <= slot <= size()).
    [[nodiscard]] const T& slot_value(std::size_t slot) const noexcept {
        assert(slot >= 1U && slot <= n_);
        return a_[slot];
    }

    // Raw 1-indexed BFS backing array (a[0] is sentinel, a[1..n] are keys).
    [[nodiscard]] const std::vector<T>& raw_layout() const noexcept { return a_; }

    // Branchless lower_bound returning 1-indexed BFS slot (or 0 if all elements < x).
    [[nodiscard]] std::size_t lower_bound_slot(const T& x) const noexcept {
        std::size_t k = 1U;
        const T* base = a_.data();
        const std::size_t n = n_;
        while (k <= n) {
#if defined(__GNUC__) || defined(__clang__)
            // Zero-UB branchless prefetch of grandchild a[4*k] (falls back to a[0] when past end).
            const std::size_t pf = (k <= (n >> 2U)) ? (k << 2U) : 0U;
            __builtin_prefetch(base + pf, 0, 3);
#endif
            k = (k << 1U) + static_cast<std::size_t>(base[k] < x);
        }
        // Shift past trailing 1-bits (equivalent to __builtin_ffs(~k) shift).
        k >>= (static_cast<unsigned>(std::countr_zero(~k)) + 1U);
        return k;
    }

    // Exact O(1) mapping from 1-indexed BFS slot (1..n) to 0-indexed sorted position (0..n-1).
    [[nodiscard]] static std::size_t slot_to_sorted_index(std::size_t slot, std::size_t n) noexcept {
        assert(slot >= 1U && slot <= n);
        const unsigned h = static_cast<unsigned>(std::bit_width(n));
        const unsigned lvl = static_cast<unsigned>(std::bit_width(slot));
        const std::size_t p = slot - (std::size_t{1} << (lvl - 1U));
        const std::size_t last_level_nodes = n - (std::size_t{1} << (h - 1U)) + 1U;
        const std::size_t shift = h - lvl;
        const std::size_t rank_full = (((p << 1U) + 1U) << shift) - 1U;
        const std::size_t leaves_before =
            (lvl == h) ? p : ((p << shift) + (std::size_t{1} << (shift - 1U)));
        const std::size_t missing_before =
            (leaves_before > last_level_nodes) ? (leaves_before - last_level_nodes) : 0U;
        return rank_full - missing_before;
    }

    // Returns 0-indexed sorted position in [0, size()], matching std::lower_bound index.
    [[nodiscard]] std::size_t lower_bound_index(const T& x) const noexcept {
        const std::size_t slot = lower_bound_slot(x);
        if (slot == kNotFound) return n_;
        return slot_to_sorted_index(slot, n_);
    }

    // Optional strict-binary-search-tree invariant check across all nodes.
    [[nodiscard]] bool verify_bst_invariant() const noexcept {
        for (std::size_t k = 1U; k <= n_; ++k) {
            const std::size_t l = k << 1U;
            const std::size_t r = l + 1U;
            if (l <= n_ && a_[k] < a_[l]) return false;
            if (r <= n_ && a_[r] < a_[k]) return false;
        }
        return true;
    }

private:
    void build_inorder_bfs(const T* sorted, std::size_t n, std::size_t& idx, std::size_t k) {
        if (k <= n) {
            build_inorder_bfs(sorted, n, idx, k << 1U);
            a_[k] = sorted[idx++];
            build_inorder_bfs(sorted, n, idx, (k << 1U) + 1U);
        }
    }

    std::size_t n_ = 0;
    std::vector<T> a_;
};

// ============================================================================
// P1b (H293-1): PartitionedEliasFanoCodec (PEF) — Run / DenseBitmap / ChunkEF
// ============================================================================

class PlainEliasFano {
public:
    PlainEliasFano() = default;

    bool encode(std::span<const std::uint32_t> vals) {
        n_ = vals.size();
        low_width_ = 0;
        base_ = 0;
        universe_ = 0;
        low_bits_.reset(0);
        high_bits_.reset(0);
        if (n_ == 0U) {
            high_bits_.build_rank_directory();
            return true;
        }
        for (std::size_t i = 1U; i < n_; ++i) {
            if (vals[i] < vals[i - 1U]) return false;  // Fail-closed on non-monotone
        }
        base_ = vals[0];
        universe_ = static_cast<std::uint64_t>(vals[n_ - 1U]) - static_cast<std::uint64_t>(base_);
        if (universe_ > 0U && n_ > 0U) {
            const std::uint64_t q = universe_ / static_cast<std::uint64_t>(n_);
            low_width_ = (q > 0U) ? static_cast<unsigned>(std::bit_width(q) - 1U) : 0U;
            if (low_width_ > 32U) low_width_ = 32U;
        }
        const std::uint64_t max_hi = universe_ >> low_width_;
        low_bits_.reset(n_ * low_width_);
        high_bits_.reset(static_cast<std::size_t>(max_hi) + n_);
        const std::uint64_t low_mask =
            (low_width_ == 32U) ? 0xFFFFFFFFULL : ((1ULL << low_width_) - 1ULL);
        for (std::size_t i = 0; i < n_; ++i) {
            const std::uint64_t d = static_cast<std::uint64_t>(vals[i]) - static_cast<std::uint64_t>(base_);
            if (low_width_ > 0U) {
                low_bits_.set_bits(i * low_width_, low_width_, static_cast<std::uint32_t>(d & low_mask));
            }
            const std::size_t hi_pos = static_cast<std::size_t>(d >> low_width_) + i;
            high_bits_.set(hi_pos, true);
        }
        high_bits_.build_rank_directory();
        return true;
    }

    [[nodiscard]] std::size_t size() const noexcept { return n_; }

    [[nodiscard]] std::uint32_t access(std::size_t i) const noexcept {
        assert(i < n_);
        const std::size_t hi_pos = high_bits_.select1(i);
        const std::uint64_t hi = static_cast<std::uint64_t>(hi_pos - i);
        const std::uint64_t lo =
            (low_width_ > 0U) ? static_cast<std::uint64_t>(low_bits_.get_bits(i * low_width_, low_width_)) : 0ULL;
        return static_cast<std::uint32_t>(static_cast<std::uint64_t>(base_) + ((hi << low_width_) | lo));
    }

    struct NextGeqResult {
        bool found = false;
        std::size_t index = 0;
        std::uint32_t value = 0;
    };

    [[nodiscard]] NextGeqResult next_geq(std::uint32_t target) const noexcept {
        if (n_ == 0U) return {};
        if (target <= base_) return {true, 0U, base_};
        const std::uint64_t max_val = static_cast<std::uint64_t>(base_) + universe_;
        if (static_cast<std::uint64_t>(target) > max_val) return {};
        const std::uint64_t rel = static_cast<std::uint64_t>(target) - static_cast<std::uint64_t>(base_);
        const std::uint64_t h_target = rel >> low_width_;
        std::size_t idx = 0;
        if (h_target > 0U) {
            const std::size_t z_pos = high_bits_.select0(static_cast<std::size_t>(h_target) - 1U);
            if (z_pos == std::numeric_limits<std::size_t>::max()) return {};
            idx = (z_pos + 1U) - static_cast<std::size_t>(h_target);
        }
        while (idx < n_) {
            const std::uint32_t v = access(idx);
            if (v >= target) return {true, idx, v};
            ++idx;
        }
        return {};
    }

    [[nodiscard]] std::size_t payload_bits() const noexcept {
        return n_ * low_width_ + high_bits_.raw_bits();
    }
    [[nodiscard]] std::size_t total_bits() const noexcept {
        return n_ * low_width_ + high_bits_.total_bits() + 128U;  // header metadata
    }
    [[nodiscard]] double bits_per_int() const noexcept {
        return n_ == 0U ? 0.0 : static_cast<double>(total_bits()) / static_cast<double>(n_);
    }

private:
    std::size_t n_ = 0;
    std::uint32_t base_ = 0;
    std::uint64_t universe_ = 0;
    unsigned low_width_ = 0;
    CompactBitVector low_bits_;
    CompactBitVector high_bits_;
};

class PartitionedEliasFanoCodec {
public:
    enum class ChunkKind : std::uint8_t {
        ImplicitAllEqual = 0,
        ImplicitContiguousRun = 1,
        DenseBitmap = 2,
        ChunkEliasFano = 3,
    };

    struct NextGeqResult {
        bool found = false;
        std::size_t index = 0;
        std::uint32_t value = 0;
    };

    struct Stats {
        std::size_t num_values = 0;
        std::size_t num_chunks = 0;
        std::size_t num_runs = 0;
        std::size_t num_bitmaps = 0;
        std::size_t num_ef = 0;
        std::size_t payload_bits = 0;
        std::size_t directory_bits = 0;
        std::size_t total_bits = 0;
        double bits_per_int = 0.0;
    };

    PartitionedEliasFanoCodec() = default;

    // Encode a monotone non-decreasing uint32_t sequence using DP partitioning.
    // Fails closed (returns false) if input is not non-decreasing.
    bool encode(std::span<const std::uint32_t> vals, std::size_t max_chunk_size = 256U) {
        clear();
        const std::size_t n = vals.size();
        if (n == 0U) return true;
        for (std::size_t i = 1U; i < n; ++i) {
            if (vals[i] < vals[i - 1U]) return false;  // Fail-closed on non-monotone
        }
        if (max_chunk_size < 16U) max_chunk_size = 16U;
        n_ = n;

        // Collect candidate boundaries: uniform strides + natural run/gap transitions.
        std::vector<std::size_t> cuts;
        cuts.reserve(n / 16U + 64U);
        cuts.push_back(0U);
        const std::size_t stride = std::max<std::size_t>(16U, max_chunk_size / 4U);
        for (std::size_t i = 1U; i < n; ++i) {
            const std::uint64_t diff = static_cast<std::uint64_t>(vals[i]) - static_cast<std::uint64_t>(vals[i - 1U]);
            bool is_boundary = (i % stride == 0U);
            if (!is_boundary && diff > 256ULL) is_boundary = true;
            if (!is_boundary && i >= 2U) {
                const std::uint64_t prev_diff =
                    static_cast<std::uint64_t>(vals[i - 1U]) - static_cast<std::uint64_t>(vals[i - 2U]);
                if ((prev_diff == 1ULL) != (diff == 1ULL) || (prev_diff == 0ULL) != (diff == 0ULL)) {
                    is_boundary = true;
                }
            }
            if (is_boundary) cuts.push_back(i);
        }
        if (cuts.back() != n) cuts.push_back(n);

        // Shortest-path DP over candidate cuts (windowed by max_chunk_size * 4).
        const std::size_t m = cuts.size();
        constexpr std::uint64_t kInf = std::numeric_limits<std::uint64_t>::max() / 4ULL;
        std::vector<std::uint64_t> dp(m, kInf);
        std::vector<std::size_t> prev(m, 0U);
        std::vector<ChunkKind> best_kind(m, ChunkKind::ChunkEliasFano);
        dp[0] = 0U;

        const std::size_t dp_span_limit = max_chunk_size * 4U;
        constexpr std::uint64_t kPerChunkHeaderBits = 48U;  // accounted conservatively

        for (std::size_t j = 1U; j < m; ++j) {
            const std::size_t end = cuts[j];
            for (std::size_t i = j; i-- > 0U;) {
                const std::size_t start = cuts[i];
                const std::size_t len = end - start;
                if (len > dp_span_limit && i + 1U < j) break;
                if (dp[i] >= kInf) continue;
                const auto est = estimate_chunk_cost(vals.subspan(start, len));
                const std::uint64_t cand = dp[i] + est.second + kPerChunkHeaderBits;
                if (cand < dp[j]) {
                    dp[j] = cand;
                    prev[j] = i;
                    best_kind[j] = est.first;
                }
            }
        }

        // Reconstruct optimal partition.
        std::vector<std::pair<std::size_t, std::size_t>> ranges;
        for (std::size_t cur = m - 1U; cur > 0U; cur = prev[cur]) {
            ranges.emplace_back(cuts[prev[cur]], cuts[cur]);
        }
        std::reverse(ranges.begin(), ranges.end());

        std::vector<std::uint32_t> endpoints;
        endpoints.reserve(ranges.size());
        std::vector<std::uint32_t> prefix_ends;
        prefix_ends.reserve(ranges.size());
        chunks_.reserve(ranges.size());

        std::size_t payload_bits = 0;
        for (const auto& [start, end] : ranges) {
            const auto span = vals.subspan(start, end - start);
            Chunk c;
            c.start_index = start;
            c.count = span.size();
            c.base = span.front();
            c.last = span.back();
            c.universe = static_cast<std::uint64_t>(c.last) - static_cast<std::uint64_t>(c.base);
            const auto est = estimate_chunk_cost(span);
            c.kind = est.first;

            if (c.kind == ChunkKind::ImplicitAllEqual || c.kind == ChunkKind::ImplicitContiguousRun) {
                // Zero payload bits!
            } else if (c.kind == ChunkKind::DenseBitmap) {
                const std::size_t span_bits = static_cast<std::size_t>(c.universe) + 1U;
                c.bitmap.reset(span_bits);
                for (std::uint32_t v : span) {
                    c.bitmap.set(static_cast<std::size_t>(v - c.base), true);
                }
                c.bitmap.build_rank_directory();
                payload_bits += c.bitmap.raw_bits();
            } else {
                const bool ok = c.ef.encode(span);
                assert(ok);
                (void)ok;
                payload_bits += c.ef.payload_bits();
            }

            endpoints.push_back(c.last);
            prefix_ends.push_back(static_cast<std::uint32_t>(end));
            chunks_.push_back(std::move(c));
        }

        const bool ok_ep = endpoints_ef_.encode(endpoints);
        const bool ok_px = prefix_ends_ef_.encode(prefix_ends);
        assert(ok_ep && ok_px);
        (void)ok_ep;
        (void)ok_px;

        stats_.num_values = n_;
        stats_.num_chunks = chunks_.size();
        stats_.payload_bits = payload_bits;
        stats_.directory_bits = 0;
        for (const auto& c : chunks_) {
            stats_.directory_bits += 32U;  // chunk metadata (base/kind/count via top-level EF)
            if (c.kind == ChunkKind::ImplicitAllEqual || c.kind == ChunkKind::ImplicitContiguousRun) {
                ++stats_.num_runs;
            } else if (c.kind == ChunkKind::DenseBitmap) {
                ++stats_.num_bitmaps;
                stats_.directory_bits += c.bitmap.directory_bits();
            } else {
                ++stats_.num_ef;
                stats_.directory_bits += (c.ef.total_bits() - c.ef.payload_bits());
            }
        }
        stats_.directory_bits += endpoints_ef_.total_bits() + prefix_ends_ef_.total_bits();
        stats_.total_bits = stats_.payload_bits + stats_.directory_bits;
        stats_.bits_per_int = static_cast<double>(stats_.total_bits) / static_cast<double>(n_);
        return true;
    }

    bool encode(const std::vector<std::uint32_t>& vals, std::size_t max_chunk_size = 256U) {
        return encode(std::span<const std::uint32_t>(vals.data(), vals.size()), max_chunk_size);
    }

    void clear() noexcept {
        n_ = 0;
        chunks_.clear();
        endpoints_ef_ = PlainEliasFano{};
        prefix_ends_ef_ = PlainEliasFano{};
        stats_ = Stats{};
    }

    [[nodiscard]] std::size_t size() const noexcept { return n_; }
    [[nodiscard]] const Stats& stats() const noexcept { return stats_; }

    [[nodiscard]] std::uint32_t access(std::size_t i) const noexcept {
        assert(i < n_);
        // Locate chunk via binary search on prefix_ends_ef_ (fast, exact).
        const std::size_t cid = find_chunk_by_index(i);
        const Chunk& c = chunks_[cid];
        const std::size_t local = i - c.start_index;
        switch (c.kind) {
            case ChunkKind::ImplicitAllEqual:
                return c.base;
            case ChunkKind::ImplicitContiguousRun:
                return static_cast<std::uint32_t>(static_cast<std::uint64_t>(c.base) + local);
            case ChunkKind::DenseBitmap:
                return static_cast<std::uint32_t>(static_cast<std::uint64_t>(c.base) + c.bitmap.select1(local));
            case ChunkKind::ChunkEliasFano:
                return c.ef.access(local);
        }
        return 0U;
    }

    [[nodiscard]] NextGeqResult next_geq(std::uint32_t target) const noexcept {
        if (n_ == 0U) return {};
        const auto ep = endpoints_ef_.next_geq(target);
        if (!ep.found) return {};
        const Chunk& c = chunks_[ep.index];
        if (target <= c.base) return {true, c.start_index, c.base};
        switch (c.kind) {
            case ChunkKind::ImplicitAllEqual:
                return {true, c.start_index, c.base};
            case ChunkKind::ImplicitContiguousRun: {
                const std::size_t off = static_cast<std::size_t>(target - c.base);
                return {true, c.start_index + off, target};
            }
            case ChunkKind::DenseBitmap: {
                const std::size_t rel = static_cast<std::size_t>(target - c.base);
                const std::size_t local_idx = c.bitmap.rank1(rel);
                const std::size_t pos = c.bitmap.select1(local_idx);
                if (pos == std::numeric_limits<std::size_t>::max()) return {};
                return {true, c.start_index + local_idx, static_cast<std::uint32_t>(c.base + pos)};
            }
            case ChunkKind::ChunkEliasFano: {
                const auto r = c.ef.next_geq(target);
                if (!r.found) return {};
                return {true, c.start_index + r.index, r.value};
            }
        }
        return {};
    }

private:
    struct Chunk {
        ChunkKind kind = ChunkKind::ChunkEliasFano;
        std::size_t start_index = 0;
        std::size_t count = 0;
        std::uint32_t base = 0;
        std::uint32_t last = 0;
        std::uint64_t universe = 0;
        CompactBitVector bitmap;
        PlainEliasFano ef;
    };

    static std::pair<ChunkKind, std::uint64_t> estimate_chunk_cost(std::span<const std::uint32_t> span) noexcept {
        const std::size_t n = span.size();
        assert(n > 0U);
        const std::uint64_t u = static_cast<std::uint64_t>(span.back()) - static_cast<std::uint64_t>(span.front());
        if (u == 0ULL) {
            return {ChunkKind::ImplicitAllEqual, 0ULL};
        }
        bool strictly_increasing = true;
        for (std::size_t i = 1U; i < n; ++i) {
            if (span[i] == span[i - 1U]) {
                strictly_increasing = false;
                break;
            }
        }
        if (strictly_increasing && u == static_cast<std::uint64_t>(n - 1U)) {
            return {ChunkKind::ImplicitContiguousRun, 0ULL};
        }
        // Compute ChunkEliasFano bit cost.
        const std::uint64_t q = u / static_cast<std::uint64_t>(n);
        const unsigned lw = (q > 0U) ? std::min<unsigned>(32U, static_cast<unsigned>(std::bit_width(q) - 1U)) : 0U;
        const std::uint64_t ef_raw = static_cast<std::uint64_t>(n) * lw + (u >> lw) + static_cast<std::uint64_t>(n);
        const std::uint64_t ef_dir = ((ef_raw - static_cast<std::uint64_t>(n) * lw) / 256U + 2U) * 32U;
        const std::uint64_t ef_cost = ef_raw + ef_dir;

        // DenseBitmap is valid strictly for distinct elements and capped span.
        if (strictly_increasing && u <= 65536ULL) {
            const std::uint64_t bm_raw = u + 1ULL;
            const std::uint64_t bm_dir = (bm_raw / 256U + 2U) * 32U;
            const std::uint64_t bm_cost = bm_raw + bm_dir;
            if (bm_cost < ef_cost) {
                return {ChunkKind::DenseBitmap, bm_cost};
            }
        }
        return {ChunkKind::ChunkEliasFano, ef_cost};
    }

    [[nodiscard]] std::size_t find_chunk_by_index(std::size_t idx) const noexcept {
        std::size_t lo = 0;
        std::size_t hi = chunks_.size();
        while (lo + 1U < hi) {
            const std::size_t mid = lo + ((hi - lo) >> 1U);
            if (chunks_[mid].start_index <= idx) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        return lo;
    }

    std::size_t n_ = 0;
    std::vector<Chunk> chunks_;
    PlainEliasFano endpoints_ef_;
    PlainEliasFano prefix_ends_ef_;
    Stats stats_;
};

// ============================================================================
// P1c (H293-1): WaveletMatrix512 (sigma = 512, 9 bit-planes, exact MoE alphabet)
// ============================================================================

class WaveletMatrix512 {
public:
    static constexpr std::size_t kSigma = 512;
    static constexpr unsigned kLevels = 9;
    static constexpr std::size_t kNotFound = std::numeric_limits<std::size_t>::max();

    WaveletMatrix512() = default;

    // Build over uint16_t symbols in [0, 511]. Returns false if any symbol >= 512.
    bool build(std::span<const std::uint16_t> symbols) {
        n_ = symbols.size();
        for (std::uint16_t s : symbols) {
            if (s >= kSigma) return false;
        }
        std::vector<std::uint16_t> cur(symbols.begin(), symbols.end());
        std::vector<std::uint16_t> nxt(n_);
        for (unsigned lvl = 0; lvl < kLevels; ++lvl) {
            const unsigned bit_shift = (kLevels - 1U) - lvl;
            levels_[lvl].reset(n_);
            std::size_t zeros = 0;
            for (std::size_t i = 0; i < n_; ++i) {
                if (((cur[i] >> bit_shift) & 1U) != 0U) {
                    levels_[lvl].set(i, true);
                } else {
                    ++zeros;
                }
            }
            levels_[lvl].build_rank_directory();
            zeros_[lvl] = zeros;

            std::size_t p0 = 0;
            std::size_t p1 = zeros;
            for (std::size_t i = 0; i < n_; ++i) {
                if (((cur[i] >> bit_shift) & 1U) == 0U) {
                    nxt[p0++] = cur[i];
                } else {
                    nxt[p1++] = cur[i];
                }
            }
            cur.swap(nxt);
        }
        return true;
    }

    bool build(const std::vector<std::uint16_t>& symbols) {
        return build(std::span<const std::uint16_t>(symbols.data(), symbols.size()));
    }

    [[nodiscard]] std::size_t size() const noexcept { return n_; }
    [[nodiscard]] bool empty() const noexcept { return n_ == 0U; }

    [[nodiscard]] std::uint16_t access(std::size_t i) const noexcept {
        assert(i < n_);
        std::uint16_t val = 0;
        for (unsigned lvl = 0; lvl < kLevels; ++lvl) {
            const bool b = levels_[lvl].get(i);
            val = static_cast<std::uint16_t>((val << 1U) | (b ? 1U : 0U));
            if (b) {
                i = zeros_[lvl] + levels_[lvl].rank1(i);
            } else {
                i = levels_[lvl].rank0(i);
            }
        }
        return val;
    }

    // Count occurrences of symbol c in [0, i).
    [[nodiscard]] std::size_t rank(std::uint16_t c, std::size_t i) const noexcept {
        if (c >= kSigma || i == 0U || n_ == 0U) return 0U;
        if (i > n_) i = n_;
        std::size_t l = 0;
        std::size_t r = i;
        for (unsigned lvl = 0; lvl < kLevels; ++lvl) {
            const unsigned bit = (c >> ((kLevels - 1U) - lvl)) & 1U;
            if (bit == 0U) {
                l = levels_[lvl].rank0(l);
                r = levels_[lvl].rank0(r);
            } else {
                l = zeros_[lvl] + levels_[lvl].rank1(l);
                r = zeros_[lvl] + levels_[lvl].rank1(r);
            }
            if (l >= r) return 0U;
        }
        return r - l;
    }

    // Index of k-th occurrence (0-indexed) of symbol c, or kNotFound.
    [[nodiscard]] std::size_t select(std::uint16_t c, std::size_t k) const noexcept {
        if (c >= kSigma || n_ == 0U) return kNotFound;
        std::size_t l = 0;
        std::size_t r = n_;
        for (unsigned lvl = 0; lvl < kLevels; ++lvl) {
            const unsigned bit = (c >> ((kLevels - 1U) - lvl)) & 1U;
            if (bit == 0U) {
                l = levels_[lvl].rank0(l);
                r = levels_[lvl].rank0(r);
            } else {
                l = zeros_[lvl] + levels_[lvl].rank1(l);
                r = zeros_[lvl] + levels_[lvl].rank1(r);
            }
            if (l >= r) return kNotFound;
        }
        if (k >= (r - l)) return kNotFound;
        std::size_t pos = l + k;
        for (unsigned lvl = kLevels; lvl-- > 0U;) {
            const unsigned bit = (c >> ((kLevels - 1U) - lvl)) & 1U;
            if (bit == 0U) {
                pos = levels_[lvl].select0(pos);
            } else {
                pos = levels_[lvl].select1(pos - zeros_[lvl]);
            }
            if (pos == kNotFound) return kNotFound;
        }
        return pos;
    }

    // Count elements in [lo, hi) with value in [c_lo, c_hi].
    [[nodiscard]] std::size_t range_count(
        std::size_t lo, std::size_t hi, std::uint16_t c_lo, std::uint16_t c_hi) const noexcept {
        if (lo >= hi || lo >= n_ || c_lo > c_hi || c_lo >= kSigma) return 0U;
        if (hi > n_) hi = n_;
        if (c_hi >= kSigma) c_hi = static_cast<std::uint16_t>(kSigma - 1U);
        return range_count_rec(0U, lo, hi, 0U, c_lo, c_hi);
    }

    // Top-K most frequent (symbol, count) pairs in [lo, hi), sorted by (count desc, symbol asc).
    [[nodiscard]] std::vector<std::pair<std::uint16_t, std::size_t>> range_topk(
        std::size_t lo, std::size_t hi, std::size_t K) const {
        std::vector<std::pair<std::uint16_t, std::size_t>> out;
        if (K == 0U || lo >= hi || lo >= n_) return out;
        if (hi > n_) hi = n_;

        struct Node {
            std::size_t count;
            unsigned lvl;
            std::size_t l;
            std::size_t r;
            std::uint16_t prefix;
        };
        struct NodeCmp {
            bool operator()(const Node& a, const Node& b) const noexcept {
                if (a.count != b.count) return a.count < b.count;  // max-heap on count
                if (a.lvl != b.lvl) return a.lvl > b.lvl;          // expand shallower tied nodes first
                return a.prefix > b.prefix;                        // smaller prefix first on tie
            }
        };

        std::priority_queue<Node, std::vector<Node>, NodeCmp> pq;
        pq.push(Node{hi - lo, 0U, lo, hi, 0U});
        out.reserve(K);
        std::size_t cutoff_count = 0;

        while (!pq.empty()) {
            const Node cur = pq.top();
            if (out.size() >= K && cur.count < cutoff_count) {
                break;
            }
            pq.pop();
            if (cur.lvl == kLevels) {
                out.emplace_back(cur.prefix, cur.count);
                if (out.size() == K) {
                    cutoff_count = cur.count;
                }
                continue;
            }
            const std::size_t l0 = levels_[cur.lvl].rank0(cur.l);
            const std::size_t r0 = levels_[cur.lvl].rank0(cur.r);
            const std::size_t c0 = r0 - l0;
            const std::size_t c1 = cur.count - c0;
            const std::uint16_t p0 = static_cast<std::uint16_t>(cur.prefix << 1U);
            if (c0 > 0U) {
                pq.push(Node{c0, cur.lvl + 1U, l0, r0, p0});
            }
            if (c1 > 0U) {
                const std::size_t l1 = zeros_[cur.lvl] + (cur.l - l0);
                const std::size_t r1 = zeros_[cur.lvl] + (cur.r - r0);
                pq.push(Node{c1, cur.lvl + 1U, l1, r1, static_cast<std::uint16_t>(p0 | 1U)});
            }
        }
        std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) {
            if (a.second != b.second) return a.second > b.second;
            return a.first < b.first;
        });
        if (out.size() > K) {
            out.resize(K);
        }
        return out;
    }

    // Exact raw bit-plane bytes (excluding rank directories).
    [[nodiscard]] std::size_t raw_bitplane_bytes() const noexcept {
        std::size_t bits = 0;
        for (unsigned lvl = 0; lvl < kLevels; ++lvl) bits += levels_[lvl].raw_bits();
        return (bits + 7U) / 8U;
    }

    // Total bytes including 256-bit superblock rank directories.
    [[nodiscard]] std::size_t memory_bytes() const noexcept {
        std::size_t bytes = sizeof(zeros_);
        for (unsigned lvl = 0; lvl < kLevels; ++lvl) bytes += levels_[lvl].memory_bytes();
        return bytes;
    }

private:
    std::size_t range_count_rec(
        unsigned lvl, std::size_t l, std::size_t r, std::uint16_t prefix,
        std::uint16_t c_lo, std::uint16_t c_hi) const noexcept {
        if (l >= r) return 0U;
        const unsigned rem = kLevels - lvl;
        const std::uint16_t lo_val = static_cast<std::uint16_t>(prefix << rem);
        const std::uint16_t hi_val = static_cast<std::uint16_t>(lo_val | ((1U << rem) - 1U));
        if (hi_val < c_lo || lo_val > c_hi) return 0U;
        if (lo_val >= c_lo && hi_val <= c_hi) return r - l;

        const std::size_t l0 = levels_[lvl].rank0(l);
        const std::size_t r0 = levels_[lvl].rank0(r);
        const std::size_t l1 = zeros_[lvl] + (l - l0);
        const std::size_t r1 = zeros_[lvl] + (r - r0);
        const std::uint16_t p0 = static_cast<std::uint16_t>(prefix << 1U);
        return range_count_rec(lvl + 1U, l0, r0, p0, c_lo, c_hi) +
               range_count_rec(lvl + 1U, l1, r1, static_cast<std::uint16_t>(p0 | 1U), c_lo, c_hi);
    }

    std::size_t n_ = 0;
    std::array<CompactBitVector, kLevels> levels_;
    std::array<std::size_t, kLevels> zeros_{};
};

// ============================================================================
// P2 (Z57-1): SurfRangeFilter — Succinct Range Filter (Base / Hash8 / Real8)
// ============================================================================

enum class SurfMode : std::uint8_t {
    Base = 0,
    Hash8 = 1,
    Real8 = 2,
};

class SurfRangeFilter {
public:
    explicit SurfRangeFilter(SurfMode mode = SurfMode::Real8) : mode_(mode) {}

    // Build from sorted strictly increasing byte-string keys.
    // Fails closed if keys are not strictly increasing.
    bool build(std::span<const std::string> sorted_keys) {
        clear();
        const std::size_t n = sorted_keys.size();
        if (n == 0U) return true;
        for (std::size_t i = 1U; i < n; ++i) {
            if (!(sorted_keys[i - 1U] < sorted_keys[i])) return false;
        }
        num_keys_ = n;

        // Build truncated minimal-unique-prefix trie temporarily, then emit LOUDS arrays.
        struct TempNode {
            bool is_prefix_key = false;
            bool leaf_has_real = false;
            std::uint8_t leaf_suffix = 0;
            std::vector<std::uint8_t> labels;
            std::vector<std::size_t> children;
            bool is_leaf = false;
        };
        std::vector<TempNode> nodes;
        nodes.reserve(n * 2U);
        nodes.emplace_back();

        auto build_sub = [&](auto&& self, std::size_t node_id, std::size_t lo, std::size_t hi, std::size_t depth) -> void {
            if (lo + 1U == hi) {
                // Single key in subtree: truncate right here!
                nodes[node_id].is_leaf = true;
                const std::string_view k = sorted_keys[lo];
                if (mode_ == SurfMode::Hash8) {
                    nodes[node_id].leaf_has_real = true;
                    nodes[node_id].leaf_suffix = surf_hash8(k);
                } else if (mode_ == SurfMode::Real8) {
                    if (depth < k.size()) {
                        nodes[node_id].leaf_has_real = true;
                        nodes[node_id].leaf_suffix = static_cast<std::uint8_t>(k[depth]);
                    } else {
                        nodes[node_id].leaf_has_real = false;
                        nodes[node_id].leaf_suffix = 0U;
                    }
                }
                return;
            }
            // If first key ends exactly at `depth`, mark as exact prefix key and advance lo.
            std::size_t cur = lo;
            if (sorted_keys[cur].size() == depth) {
                nodes[node_id].is_prefix_key = true;
                if (mode_ == SurfMode::Hash8) {
                    nodes[node_id].leaf_has_real = true;
                    nodes[node_id].leaf_suffix = surf_hash8(sorted_keys[cur]);
                } else {
                    nodes[node_id].leaf_has_real = false;
                }
                ++cur;
            }
            while (cur < hi) {
                const std::uint8_t ch = static_cast<std::uint8_t>(sorted_keys[cur][depth]);
                std::size_t next = cur + 1U;
                while (next < hi && static_cast<std::uint8_t>(sorted_keys[next][depth]) == ch) {
                    ++next;
                }
                const std::size_t child_id = nodes.size();
                nodes.emplace_back();
                nodes[node_id].labels.push_back(ch);
                nodes[node_id].children.push_back(child_id);
                self(self, child_id, cur, next, depth + 1U);
                cur = next;
            }
        };

        build_sub(build_sub, 0U, 0U, n, 0U);

        // Emit flat BFS LOUDS-Sparse representation (zero original keys retained!).
        // Each edge occupies one slot in (labels_, has_child_, is_louds_).
        std::vector<std::size_t> bfs_order;
        bfs_order.reserve(nodes.size());
        std::vector<std::size_t> node_to_pos(nodes.size(), 0U);
        bfs_order.push_back(0U);

        // Root edge metadata
        root_is_prefix_key_ = nodes[0].is_prefix_key;
        root_suffix_valid_ = nodes[0].leaf_has_real;
        root_suffix_ = nodes[0].leaf_suffix;
        root_is_leaf_ = nodes[0].is_leaf;

        for (std::size_t qi = 0; qi < bfs_order.size(); ++qi) {
            const std::size_t u = bfs_order[qi];
            const TempNode& tn = nodes[u];
            if (tn.is_leaf) continue;
            node_to_pos[u] = labels_.size();
            if (tn.is_prefix_key && u != 0U) {
                // Already recorded at its incoming edge.
            }
            for (std::size_t ei = 0; ei < tn.labels.size(); ++ei) {
                const std::size_t ch = tn.children[ei];
                const TempNode& cn = nodes[ch];
                labels_.push_back(tn.labels[ei]);
                is_louds_.push_back(ei == 0U);
                has_child_.push_back(!cn.is_leaf);
                is_prefix_key_.push_back(cn.is_prefix_key);
                if (mode_ != SurfMode::Base) {
                    if (cn.is_leaf || cn.is_prefix_key) {
                        suffix_has_real_.push_back(cn.leaf_has_real);
                        suffix_bytes_.push_back(cn.leaf_suffix);
                    }
                }
                if (!cn.is_leaf) {
                    bfs_order.push_back(ch);
                }
            }
        }
        is_louds_.build_rank_directory();
        has_child_.build_rank_directory();
        is_prefix_key_.build_rank_directory();
        if (mode_ != SurfMode::Base) {
            suffix_has_real_.build_rank_directory();
        }
        // Build edge-to-leaf-index mapping for prefix/leaf suffixes cleanly via (1-has_child) | is_prefix_key.
        num_nodes_ = nodes.size();
        num_edges_ = labels_.size();
        return true;
    }

    bool build(const std::vector<std::string>& sorted_keys) {
        return build(std::span<const std::string>(sorted_keys.data(), sorted_keys.size()));
    }

    void clear() noexcept {
        num_keys_ = 0;
        num_nodes_ = 0;
        num_edges_ = 0;
        labels_.clear();
        is_louds_.reset(0);
        has_child_.reset(0);
        is_prefix_key_.reset(0);
        suffix_has_real_.reset(0);
        suffix_bytes_.clear();
        root_is_prefix_key_ = false;
        root_is_leaf_ = false;
        root_suffix_valid_ = false;
        root_suffix_ = 0;
    }

    [[nodiscard]] SurfMode mode() const noexcept { return mode_; }
    [[nodiscard]] std::size_t size() const noexcept { return num_keys_; }
    [[nodiscard]] std::size_t num_nodes() const noexcept { return num_nodes_; }

    // Point lookup. Guaranteed ZERO false negatives (FN == 0).
    [[nodiscard]] bool lookup(std::string_view key) const noexcept {
        if (num_keys_ == 0U) return false;
        if (root_is_leaf_) {
            return match_suffix_at_leaf(true, root_suffix_valid_, root_suffix_, key, 0U);
        }
        if (key.empty()) {
            if (!root_is_prefix_key_) return false;
            return match_suffix_at_prefix(root_suffix_valid_, root_suffix_, key);
        }

        std::size_t node_start = 0U;
        for (std::size_t depth = 0; depth < key.size(); ++depth) {
            const std::size_t node_end = node_edge_end(node_start);
            const std::uint8_t ch = static_cast<std::uint8_t>(key[depth]);
            const std::size_t pos = find_edge(node_start, node_end, ch);
            if (pos == kNoEdge) return false;

            const bool child_internal = has_child_.get(pos);
            if (!child_internal) {
                // Reached a truncated leaf!
                const std::size_t sidx = suffix_slot_for_edge(pos);
                const bool has_real = (mode_ != SurfMode::Base) ? suffix_has_real_.get(sidx) : false;
                const std::uint8_t sb = (mode_ != SurfMode::Base) ? suffix_bytes_[sidx] : 0U;
                return match_suffix_at_leaf(false, has_real, sb, key, depth + 1U);
            }
            if (depth + 1U == key.size()) {
                if (!is_prefix_key_.get(pos)) return false;
                const std::size_t sidx = suffix_slot_for_edge(pos);
                const bool has_real = (mode_ != SurfMode::Base) ? suffix_has_real_.get(sidx) : false;
                const std::uint8_t sb = (mode_ != SurfMode::Base) ? suffix_bytes_[sidx] : 0U;
                return match_suffix_at_prefix(has_real, sb, key);
            }
            node_start = child_node_start(pos);
        }
        return false;
    }

    // Closed range query [lo, hi]. Guaranteed ZERO false negatives (FN == 0).
    [[nodiscard]] bool range_exists(std::string_view lo, std::string_view hi) const noexcept {
        if (num_keys_ == 0U || hi < lo) return false;
        if (lo == hi) return lookup(lo);
        if (root_is_leaf_) {
            return leaf_overlaps_range(root_suffix_valid_, root_suffix_, "", lo, hi);
        }
        // DFS over the compact LOUDS trie pruned strictly by [lo, hi] prefix + Real8 bounds.
        // Hash8 cannot prune non-point ranges (returns true for any leaf whose prefix is in range).
        return range_dfs_depth(0U, 0U, root_is_prefix_key_, lo, hi, /*lo_tight=*/true, /*hi_tight=*/true);
    }

    // Half-open range query [lo, hi) convenience wrapper (conservative FN == 0).
    [[nodiscard]] bool range_exists_half_open(std::string_view lo, std::string_view hi) const noexcept {
        if (num_keys_ == 0U || !(lo < hi)) return false;
        return range_exists(lo, hi);
    }

    [[nodiscard]] std::size_t memory_bytes() const noexcept {
        std::size_t b = labels_.size();
        b += is_louds_.memory_bytes();
        b += has_child_.memory_bytes();
        b += is_prefix_key_.memory_bytes();
        if (mode_ != SurfMode::Base) {
            b += suffix_has_real_.memory_bytes();
            b += suffix_bytes_.size();
        }
        return b;
    }

    [[nodiscard]] double bits_per_key() const noexcept {
        if (num_keys_ == 0U) return 0.0;
        return static_cast<double>(memory_bytes() * 8U) / static_cast<double>(num_keys_);
    }

private:
    static constexpr std::size_t kNoEdge = std::numeric_limits<std::size_t>::max();

    [[nodiscard]] std::size_t node_edge_end(std::size_t node_start) const noexcept {
        // Next edge with is_louds_ == 1 marks start of next node.
        std::size_t p = node_start + 1U;
        while (p < num_edges_ && !is_louds_.get(p)) {
            ++p;
        }
        return p;
    }

    [[nodiscard]] std::size_t child_node_start(std::size_t edge_pos) const noexcept {
        // Root is node 0 (rank 0). The c-th internal child maps to the (c+1)-th node start (is_louds_ == 1).
        const std::size_t child_rank = has_child_.rank1(edge_pos);
        return is_louds_.select1(child_rank + 1U);
    }

    [[nodiscard]] std::size_t suffix_slot_for_edge(std::size_t edge_pos) const noexcept {
        // Suffixes are stored for edges with (!has_child_ || is_prefix_key_).
        // Count preceding such edges via popcount on matching slots.
        std::size_t idx = 0;
        const std::size_t full_words = edge_pos >> 6U;
        const auto& hc = has_child_.words();
        const auto& pk = is_prefix_key_.words();
        for (std::size_t w = 0; w < full_words; ++w) {
            idx += static_cast<std::size_t>(std::popcount((~hc[w]) | pk[w]));
        }
        const unsigned rem = static_cast<unsigned>(edge_pos & 63U);
        if (rem != 0U) {
            const std::uint64_t mask = (1ULL << rem) - 1ULL;
            idx += static_cast<std::size_t>(std::popcount(((~hc[full_words]) | pk[full_words]) & mask));
        }
        return idx;
    }

    [[nodiscard]] std::size_t find_edge(std::size_t start, std::size_t end, std::uint8_t ch) const noexcept {
        std::size_t lo = start;
        std::size_t hi = end;
        while (lo < hi) {
            const std::size_t mid = lo + ((hi - lo) >> 1U);
            const std::uint8_t m = labels_[mid];
            if (m == ch) return mid;
            if (m < ch) lo = mid + 1U;
            else hi = mid;
        }
        return kNoEdge;
    }

    [[nodiscard]] bool match_suffix_at_leaf(
        bool /*is_root*/, bool has_real, std::uint8_t sb, std::string_view key, std::size_t depth) const noexcept {
        if (mode_ == SurfMode::Base) {
            return true;  // Conservative: any key matching truncated prefix passes.
        }
        if (mode_ == SurfMode::Hash8) {
            return !has_real || (surf_hash8(key) == sb);
        }
        // Real8:
        if (!has_real) {
            return key.size() == depth;
        }
        return (key.size() > depth) && (static_cast<std::uint8_t>(key[depth]) == sb);
    }

    [[nodiscard]] bool match_suffix_at_prefix(
        bool has_real, std::uint8_t sb, std::string_view key) const noexcept {
        if (mode_ == SurfMode::Hash8 && has_real) {
            return surf_hash8(key) == sb;
        }
        return true;
    }

    [[nodiscard]] bool leaf_overlaps_range(
        bool has_real, std::uint8_t sb, std::string_view prefix,
        std::string_view lo, std::string_view hi) const noexcept {
        const std::size_t d = prefix.size();
        // Compare prefix against lo / hi up to d bytes first.
        const std::size_t cmp_lo_len = std::min(d, lo.size());
        const int c_lo = std::memcmp(prefix.data(), lo.data(), cmp_lo_len);
        if (c_lo < 0) return false;
        const bool lo_prefix_match = (c_lo == 0);

        const std::size_t cmp_hi_len = std::min(d, hi.size());
        const int c_hi = std::memcmp(prefix.data(), hi.data(), cmp_hi_len);
        if (c_hi > 0) return false;
        const bool hi_prefix_match = (c_hi == 0);

        if (lo_prefix_match && d < lo.size()) {
            // prefix is strictly shorter than lo and matches lo[0..d).
            if (mode_ == SurfMode::Real8) {
                if (!has_real) return false;  // exact key K == prefix < lo
                const std::uint8_t lo_b = static_cast<std::uint8_t>(lo[d]);
                if (sb < lo_b) return false;  // K[d] < lo[d] => K < lo
            }
        }
        if (hi_prefix_match && d < hi.size()) {
            // prefix is strictly shorter than hi and matches hi[0..d).
            if (mode_ == SurfMode::Real8 && has_real) {
                const std::uint8_t hi_b = static_cast<std::uint8_t>(hi[d]);
                if (sb > hi_b) return false;  // K[d] > hi[d] => K > hi
            }
        } else if (hi_prefix_match && d == hi.size()) {
            // prefix == hi. If Real8 says the key has at least one more byte, K > hi.
            if (mode_ == SurfMode::Real8 && has_real) {
                return false;
            }
        } else if (hi_prefix_match && d > hi.size()) {
            return false;  // prefix extends strictly past hi => K > hi
        }
        return true;
    }

    bool range_dfs_depth(
        std::size_t node_start, std::size_t depth, bool node_is_prefix_key,
        std::string_view lo, std::string_view hi,
        bool lo_tight, bool hi_tight) const noexcept {
        if (!lo_tight && !hi_tight) {
            return true;  // Entire subtree lies strictly inside (lo, hi)!
        }
        if (node_is_prefix_key) {
            const bool ge_lo = !lo_tight || (depth >= lo.size());
            const bool le_hi = !hi_tight || (depth <= hi.size());
            if (ge_lo && le_hi) {
                return true;
            }
        }
        const std::size_t node_end = node_edge_end(node_start);
        const std::uint8_t min_ch =
            (lo_tight && depth < lo.size()) ? static_cast<std::uint8_t>(lo[depth]) : 0U;
        const bool hi_ended = (hi_tight && depth >= hi.size());
        if (hi_ended) return false;  // Any child edge extends strictly past hi.
        const std::uint8_t max_ch =
            hi_tight ? static_cast<std::uint8_t>(hi[depth]) : 255U;

        // Binary search to first edge >= min_ch.
        std::size_t lo_e = node_start;
        std::size_t hi_e = node_end;
        while (lo_e < hi_e) {
            const std::size_t mid = lo_e + ((hi_e - lo_e) >> 1U);
            if (labels_[mid] < min_ch) lo_e = mid + 1U;
            else hi_e = mid;
        }

        for (std::size_t p = lo_e; p < node_end; ++p) {
            const std::uint8_t ch = labels_[p];
            if (ch > max_ch) break;
            const bool next_lo_tight = lo_tight && (depth < lo.size()) && (ch == min_ch);
            const bool next_hi_tight = hi_tight && (ch == max_ch);
            if (!next_lo_tight && !next_hi_tight) {
                return true;  // Strictly inside (lo, hi)!
            }
            if (!has_child_.get(p)) {
                // Truncated leaf at depth + 1.
                const std::size_t d1 = depth + 1U;
                bool ok = true;
                if (mode_ == SurfMode::Real8) {
                    const std::size_t sidx = suffix_slot_for_edge(p);
                    const bool has_real = suffix_has_real_.get(sidx);
                    const std::uint8_t sb = suffix_bytes_[sidx];
                    if (next_lo_tight && d1 < lo.size()) {
                        if (!has_real || sb < static_cast<std::uint8_t>(lo[d1])) ok = false;
                    }
                    if (ok && next_hi_tight) {
                        if (d1 < hi.size()) {
                            if (has_real && sb > static_cast<std::uint8_t>(hi[d1])) ok = false;
                        } else if (d1 == hi.size()) {
                            if (has_real) ok = false;
                        } else {
                            ok = false;
                        }
                    }
                }
                if (ok) return true;
            } else {
                const std::size_t child_start = child_node_start(p);
                const bool child_pk = is_prefix_key_.get(p);
                if (range_dfs_depth(child_start, depth + 1U, child_pk, lo, hi, next_lo_tight, next_hi_tight)) {
                    return true;
                }
            }
        }
        return false;
    }

    SurfMode mode_ = SurfMode::Real8;
    std::size_t num_keys_ = 0;
    std::size_t num_nodes_ = 0;
    std::size_t num_edges_ = 0;

    std::vector<std::uint8_t> labels_;
    CompactBitVector is_louds_;
    CompactBitVector has_child_;
    CompactBitVector is_prefix_key_;
    CompactBitVector suffix_has_real_;
    std::vector<std::uint8_t> suffix_bytes_;

    bool root_is_prefix_key_ = false;
    bool root_is_leaf_ = false;
    bool root_suffix_valid_ = false;
    std::uint8_t root_suffix_ = 0;
};

// ============================================================================
// P3 (Z57-2): FasterHybridLogCpr — 3-Region HybridLog + Fuzzy CPR Checkpoint FSM
// ============================================================================

class FasterHybridLogCpr {
public:
    enum class CprPhase : std::uint8_t {
        REST = 0,
        PREPARE = 1,
        IN_PROGRESS = 2,
        WAIT_FLUSH = 3,
        COMPLETE = 4,
    };

    static constexpr std::uint64_t kInvalidAddr = std::numeric_limits<std::uint64_t>::max();
    static constexpr std::uint32_t kFlagValid = 1U;
    static constexpr std::uint32_t kFlagTombstone = 2U;

    struct alignas(64) Record {
        std::uint64_t key = 0;
        std::uint64_t value = 0;
        std::uint64_t prev_addr = kInvalidAddr;
        std::uint64_t version = 0;
        std::atomic<std::uint64_t> seq{0};  // even = stable, odd = writer active
        std::uint64_t checkpoint_epoch = 0;
        std::uint32_t flags = 0;
        std::uint32_t checksum = 0;
        std::uint64_t pad = 0;

        Record() = default;
        Record(const Record& o) noexcept
            : key(o.key),
              value(o.value),
              prev_addr(o.prev_addr),
              version(o.version),
              seq(o.seq.load(std::memory_order_relaxed)),
              checkpoint_epoch(o.checkpoint_epoch),
              flags(o.flags),
              checksum(o.checksum),
              pad(o.pad) {}
        Record& operator=(const Record& o) noexcept {
            if (this != &o) {
                key = o.key;
                value = o.value;
                prev_addr = o.prev_addr;
                version = o.version;
                seq.store(o.seq.load(std::memory_order_relaxed), std::memory_order_relaxed);
                checkpoint_epoch = o.checkpoint_epoch;
                flags = o.flags;
                checksum = o.checksum;
                pad = o.pad;
            }
            return *this;
        }
    };
    static_assert(sizeof(Record) == 64, "FASTER Record must fit cleanly in one 64-B cache line");

    struct WalEntry {
        std::uint64_t lsn = 0;
        std::uint64_t key = 0;
        std::uint64_t value = 0;
        std::uint64_t epoch = 0;
    };

    struct CheckpointSnapshot {
        std::uint64_t epoch = 0;
        std::uint64_t begin_addr = 0;
        std::uint64_t read_only_addr = 0;
        std::uint64_t wal_lsn = 0;
        std::vector<Record> frozen_records;  // immutable snapshot of [begin_addr, read_only_addr)
    };

    struct Stats {
        std::uint64_t inserts = 0;
        std::uint64_t in_place_updates = 0;
        std::uint64_t cow_updates = 0;
        std::uint64_t flushed_records = 0;
        std::uint64_t total_records_appended = 0;
        std::uint64_t append_only_equiv_records = 0;
        std::uint64_t checkpoints_completed = 0;
        std::uint64_t torn_reads_observed = 0;
        std::uint64_t corrupt_records_observed = 0;

        [[nodiscard]] double in_place_ratio_updates() const noexcept {
            const std::uint64_t upd = in_place_updates + cow_updates;
            return upd == 0U ? 0.0 : static_cast<double>(in_place_updates) / static_cast<double>(upd);
        }
        [[nodiscard]] double in_place_ratio_all() const noexcept {
            const std::uint64_t total = inserts + in_place_updates + cow_updates;
            return total == 0U ? 0.0 : static_cast<double>(in_place_updates) / static_cast<double>(total);
        }
        [[nodiscard]] double wa_reduction_vs_append_only() const noexcept {
            return total_records_appended == 0U
                       ? 1.0
                       : static_cast<double>(append_only_equiv_records) / static_cast<double>(total_records_appended);
        }
    };

    explicit FasterHybridLogCpr(
        std::uint64_t mutable_slots = 4096U,
        std::uint64_t readonly_slots = 1024U,
        std::size_t hash_table_cap = 32768U)
        : mutable_slots_(std::max<std::uint64_t>(16U, mutable_slots)),
          readonly_slots_(std::max<std::uint64_t>(16U, readonly_slots)),
          hash_cap_(std::bit_ceil(std::max<std::size_t>(64U, hash_table_cap))),
          hash_mask_(hash_cap_ - 1U),
          ht_keys_(hash_cap_, kEmptyKey),
          ht_addrs_(hash_cap_) {
        for (auto& a : ht_addrs_) a.store(kInvalidAddr, std::memory_order_relaxed);
        log_.reserve(static_cast<std::size_t>(mutable_slots_ + readonly_slots_ + 256U));
    }

    static std::uint32_t compute_checksum(
        std::uint64_t key, std::uint64_t value, std::uint64_t version,
        std::uint64_t epoch, std::uint32_t flags) noexcept {
        std::uint64_t h = splitmix64_step(key);
        h = splitmix64_step(h ^ value);
        h = splitmix64_step(h ^ version);
        h = splitmix64_step(h ^ epoch);
        h = splitmix64_step(h ^ flags);
        return static_cast<std::uint32_t>(h ^ (h >> 32U));
    }

    static bool verify_record(const Record& r) noexcept {
        return r.checksum == compute_checksum(r.key, r.value, r.version, r.checkpoint_epoch, r.flags);
    }

    [[nodiscard]] CprPhase phase() const noexcept { return phase_.load(std::memory_order_acquire); }
    [[nodiscard]] std::uint64_t current_epoch() const noexcept { return epoch_.load(std::memory_order_acquire); }
    [[nodiscard]] std::uint64_t head_addr() const noexcept { return head_addr_.load(std::memory_order_acquire); }
    [[nodiscard]] std::uint64_t read_only_addr() const noexcept { return read_only_addr_.load(std::memory_order_acquire); }
    [[nodiscard]] std::uint64_t tail_addr() const noexcept { return tail_addr_.load(std::memory_order_acquire); }
    [[nodiscard]] const Stats& stats() const noexcept { return stats_; }
    [[nodiscard]] const std::vector<WalEntry>& wal() const noexcept { return wal_; }

    // Upsert key -> value (single-writer / externally serialized writers, concurrent lock-free readers).
    void upsert(std::uint64_t key, std::uint64_t value) {
        assert(key != kEmptyKey);
        const std::uint64_t ep = epoch_.load(std::memory_order_acquire);
        const std::uint64_t ro = read_only_addr_.load(std::memory_order_acquire);
        const std::uint64_t cur_addr = lookup_index(key);
        const std::uint64_t lsn = ++next_wal_lsn_;
        wal_.push_back(WalEntry{lsn, key, value, ep});
        ++stats_.append_only_equiv_records;

        if (cur_addr != kInvalidAddr && cur_addr >= ro && cur_addr < tail_addr_.load(std::memory_order_relaxed)) {
            // Hot mutable region: IN-PLACE atomic update via seqlock (ZERO write amplification!).
            Record& rec = log_[static_cast<std::size_t>(cur_addr)];
            const std::uint64_t s = rec.seq.load(std::memory_order_relaxed);
            rec.seq.store(s + 1U, std::memory_order_release);  // odd: writer active
            std::atomic_thread_fence(std::memory_order_release);
            rec.value = value;
            rec.version += 1U;
            rec.checkpoint_epoch = ep;
            rec.checksum = compute_checksum(rec.key, rec.value, rec.version, rec.checkpoint_epoch, rec.flags);
            rec.seq.store(s + 2U, std::memory_order_release);  // even: committed
            ++stats_.in_place_updates;
            return;
        }

        // Either insert (not found) or read-only/disk COW append to tail.
        const std::uint64_t prev_ver = (cur_addr != kInvalidAddr) ? read_record_raw(cur_addr).version : 0U;
        Record nr;
        nr.key = key;
        nr.value = value;
        nr.prev_addr = cur_addr;
        nr.version = prev_ver + 1U;
        nr.seq.store(2U, std::memory_order_relaxed);
        nr.checkpoint_epoch = ep;
        nr.flags = kFlagValid;
        nr.checksum = compute_checksum(nr.key, nr.value, nr.version, nr.checkpoint_epoch, nr.flags);

        const std::uint64_t new_addr = log_.size();
        log_.push_back(nr);
        tail_addr_.store(new_addr + 1U, std::memory_order_release);
        ++stats_.total_records_appended;
        update_index(key, new_addr);

        if (cur_addr == kInvalidAddr) {
            ++stats_.inserts;
        } else {
            ++stats_.cow_updates;
        }

        // Maintain HybridLog region bounds (shift read_only_addr & head_addr during REST).
        maybe_shift_regions();
    }

    // Lock-free consistent read (returns {found, value}, verifying seqlock + CRC).
    [[nodiscard]] bool read(std::uint64_t key, std::uint64_t& out_value) const noexcept {
        if (key == kEmptyKey) return false;
        const std::uint64_t addr = lookup_index(key);
        if (addr == kInvalidAddr) return false;
        // Seqlock retry loop (max bounded iterations prevents livelock under adversarial pause).
        for (unsigned attempt = 0; attempt < 1024U; ++attempt) {
            const Record& r = log_[static_cast<std::size_t>(addr)];
            const std::uint64_t s1 = r.seq.load(std::memory_order_acquire);
            if ((s1 & 1ULL) != 0ULL) continue;
            const std::uint64_t rk = r.key;
            const std::uint64_t rv = r.value;
            const std::uint64_t rver = r.version;
            const std::uint64_t rep = r.checkpoint_epoch;
            const std::uint32_t rfl = r.flags;
            const std::uint32_t rcs = r.checksum;
            std::atomic_thread_fence(std::memory_order_acquire);
            const std::uint64_t s2 = r.seq.load(std::memory_order_acquire);
            if (s1 != s2) continue;
            if (rcs != compute_checksum(rk, rv, rver, rep, rfl)) {
                return false;
            }
            if (rk != key) {
                return false;
            }
            out_value = rv;
            return (rfl & kFlagValid) != 0U && (rfl & kFlagTombstone) == 0U;
        }
        return false;
    }

    // Concurrent-safe read that returns true ONLY if no torn/corrupt checksum was seen.
    [[nodiscard]] bool read_checked(std::uint64_t key, std::uint64_t& out_value, bool& corrupt) const noexcept {
        corrupt = false;
        if (key == kEmptyKey) return false;
        const std::uint64_t addr = lookup_index(key);
        if (addr == kInvalidAddr) return false;
        for (unsigned attempt = 0; attempt < 1024U; ++attempt) {
            const Record& r = log_[static_cast<std::size_t>(addr)];
            const std::uint64_t s1 = r.seq.load(std::memory_order_acquire);
            if ((s1 & 1ULL) != 0ULL) continue;
            const std::uint64_t rk = r.key;
            const std::uint64_t rv = r.value;
            const std::uint64_t rver = r.version;
            const std::uint64_t rep = r.checkpoint_epoch;
            const std::uint32_t rfl = r.flags;
            const std::uint32_t rcs = r.checksum;
            std::atomic_thread_fence(std::memory_order_acquire);
            const std::uint64_t s2 = r.seq.load(std::memory_order_acquire);
            if (s1 != s2) continue;
            if (rcs != compute_checksum(rk, rv, rver, rep, rfl)) {
                corrupt = true;
                return false;
            }
            out_value = rv;
            return rk == key && (rfl & kFlagValid) != 0U;
        }
        corrupt = true;
        return false;
    }

    // ---- CPR Fuzzy Checkpoint FSM: REST -> PREPARE -> IN_PROGRESS -> WAIT_FLUSH -> COMPLETE -> REST ----
    bool begin_checkpoint() {
        if (phase_.load(std::memory_order_acquire) != CprPhase::REST) return false;
        epoch_.fetch_add(1U, std::memory_order_acq_rel);
        phase_.store(CprPhase::PREPARE, std::memory_order_release);
        return true;
    }

    bool step_checkpoint_fsm(CheckpointSnapshot& out_snap) {
        const CprPhase p = phase_.load(std::memory_order_acquire);
        switch (p) {
            case CprPhase::REST:
                return begin_checkpoint();
            case CprPhase::PREPARE: {
                // Atomically shift read_only_addr = tail_addr so all pre-checkpoint records become immutable.
                const std::uint64_t frozen_tail = tail_addr_.load(std::memory_order_acquire);
                read_only_addr_.store(frozen_tail, std::memory_order_release);
                pending_snap_.epoch = epoch_.load(std::memory_order_acquire);
                pending_snap_.begin_addr = 0;
                pending_snap_.read_only_addr = frozen_tail;
                pending_snap_.wal_lsn = next_wal_lsn_;
                phase_.store(CprPhase::IN_PROGRESS, std::memory_order_release);
                return true;
            }
            case CprPhase::IN_PROGRESS: {
                // Capture immutable [0, read_only_addr) snapshot (safe: zero mutations can target < read_only_addr!).
                pending_snap_.frozen_records.clear();
                pending_snap_.frozen_records.reserve(static_cast<std::size_t>(pending_snap_.read_only_addr));
                for (std::uint64_t a = 0; a < pending_snap_.read_only_addr; ++a) {
                    const Record& r = log_[static_cast<std::size_t>(a)];
                    if (!verify_record(r)) {
                        ++stats_.corrupt_records_observed;
                    }
                    pending_snap_.frozen_records.push_back(r);
                }
                phase_.store(CprPhase::WAIT_FLUSH, std::memory_order_release);
                return true;
            }
            case CprPhase::WAIT_FLUSH: {
                // Flush frozen prefix to simulated persistent region.
                const std::uint64_t cur_head = head_addr_.load(std::memory_order_acquire);
                if (pending_snap_.read_only_addr > cur_head) {
                    stats_.flushed_records += (pending_snap_.read_only_addr - cur_head);
                    head_addr_.store(pending_snap_.read_only_addr, std::memory_order_release);
                }
                phase_.store(CprPhase::COMPLETE, std::memory_order_release);
                return true;
            }
            case CprPhase::COMPLETE: {
                out_snap = pending_snap_;
                ++stats_.checkpoints_completed;
                phase_.store(CprPhase::REST, std::memory_order_release);
                return true;
            }
        }
        return false;
    }

    // Convenience: execute one full CPR cycle and return the committed snapshot.
    CheckpointSnapshot run_checkpoint() {
        CheckpointSnapshot snap;
        if (phase() == CprPhase::REST) {
            (void)begin_checkpoint();
        }
        while (phase() != CprPhase::REST) {
            (void)step_checkpoint_fsm(snap);
        }
        return snap;
    }

    // Exact crash-recovery replay from a committed CPR snapshot + WAL tail.
    static bool recover_from_checkpoint(
        const CheckpointSnapshot& snap,
        std::span<const WalEntry> wal_entries,
        std::vector<std::pair<std::uint64_t, std::uint64_t>>& out_state,
        std::uint64_t& corrupt_count) {
        corrupt_count = 0;
        std::vector<std::pair<std::uint64_t, std::uint64_t>> kv;
        // Replay immutable snapshot records in address order (latest addr wins per key).
        for (const Record& r : snap.frozen_records) {
            if (!verify_record(r)) {
                ++corrupt_count;
                return false;
            }
            if ((r.flags & kFlagValid) == 0U) continue;
            auto it = std::lower_bound(
                kv.begin(), kv.end(), r.key,
                [](const auto& p, std::uint64_t k) { return p.first < k; });
            if (it != kv.end() && it->first == r.key) {
                it->second = r.value;
            } else {
                kv.insert(it, {r.key, r.value});
            }
        }
        // Replay WAL entries strictly after checkpoint LSN.
        for (const WalEntry& w : wal_entries) {
            if (w.lsn <= snap.wal_lsn) continue;
            auto it = std::lower_bound(
                kv.begin(), kv.end(), w.key,
                [](const auto& p, std::uint64_t k) { return p.first < k; });
            if (it != kv.end() && it->first == w.key) {
                it->second = w.value;
            } else {
                kv.insert(it, {w.key, w.value});
            }
        }
        out_state = std::move(kv);
        return true;
    }

    // Materialize exact key-value state directly from a snapshot (before WAL).
    static bool snapshot_to_map(
        const CheckpointSnapshot& snap,
        std::vector<std::pair<std::uint64_t, std::uint64_t>>& out_state,
        std::uint64_t& corrupt_count) {
        return recover_from_checkpoint(snap, {}, out_state, corrupt_count);
    }

    // Reserve log vector capacity ahead of multi-threaded tests so concurrent readers never see reallocation.
    void reserve_log_capacity(std::size_t cap) {
        log_.reserve(cap);
    }

private:
    static constexpr std::uint64_t kEmptyKey = std::numeric_limits<std::uint64_t>::max();

    void maybe_shift_regions() noexcept {
        if (phase_.load(std::memory_order_acquire) != CprPhase::REST) return;
        const std::uint64_t tail = tail_addr_.load(std::memory_order_relaxed);
        const std::uint64_t ro = read_only_addr_.load(std::memory_order_relaxed);
        const std::uint64_t head = head_addr_.load(std::memory_order_relaxed);
        if (tail > ro + mutable_slots_) {
            const std::uint64_t new_ro = tail - mutable_slots_;
            read_only_addr_.store(new_ro, std::memory_order_release);
            if (new_ro > head + readonly_slots_) {
                const std::uint64_t new_head = new_ro - readonly_slots_;
                stats_.flushed_records += (new_head - head);
                head_addr_.store(new_head, std::memory_order_release);
            }
        }
    }

    [[nodiscard]] const Record& read_record_raw(std::uint64_t addr) const noexcept {
        return log_[static_cast<std::size_t>(addr)];
    }

    [[nodiscard]] std::uint64_t lookup_index(std::uint64_t key) const noexcept {
        std::size_t slot = static_cast<std::size_t>(splitmix64_step(key)) & hash_mask_;
        for (std::size_t probe = 0; probe < hash_cap_; ++probe) {
            const std::uint64_t addr = ht_addrs_[slot].load(std::memory_order_acquire);
            if (addr == kInvalidAddr) return kInvalidAddr;
            if (ht_keys_[slot] == key) return addr;
            slot = (slot + 1U) & hash_mask_;
        }
        return kInvalidAddr;
    }

    void update_index(std::uint64_t key, std::uint64_t new_addr) noexcept {
        std::size_t slot = static_cast<std::size_t>(splitmix64_step(key)) & hash_mask_;
        for (std::size_t probe = 0; probe < hash_cap_; ++probe) {
            const std::uint64_t cur = ht_addrs_[slot].load(std::memory_order_relaxed);
            if (cur == kInvalidAddr) {
                ht_keys_[slot] = key;
                ht_addrs_[slot].store(new_addr, std::memory_order_release);
                return;
            }
            if (ht_keys_[slot] == key) {
                ht_addrs_[slot].store(new_addr, std::memory_order_release);
                return;
            }
            slot = (slot + 1U) & hash_mask_;
        }
        assert(false && "FASTER hash table full");
    }

    std::uint64_t mutable_slots_ = 4096U;
    std::uint64_t readonly_slots_ = 1024U;
    std::size_t hash_cap_ = 32768U;
    std::size_t hash_mask_ = 32767U;

    std::vector<std::uint64_t> ht_keys_;
    std::vector<std::atomic<std::uint64_t>> ht_addrs_;
    std::vector<Record> log_;
    std::vector<WalEntry> wal_;
    std::uint64_t next_wal_lsn_ = 0;

    std::atomic<std::uint64_t> head_addr_{0};
    std::atomic<std::uint64_t> read_only_addr_{0};
    std::atomic<std::uint64_t> tail_addr_{0};
    std::atomic<std::uint64_t> epoch_{1};
    std::atomic<CprPhase> phase_{CprPhase::REST};
    CheckpointSnapshot pending_snap_;
    Stats stats_;
};

// ============================================================================
// P4 (Z58-1): FsstRandomAccessCodec — Fast Static Symbol Table (VLDB'20)
// ============================================================================

class FsstRandomAccessCodec {
public:
    static constexpr std::uint8_t kEscapeByte = 0xFFU;
    static constexpr std::size_t kMaxSymbols = 255U;
    static constexpr std::size_t kMaxSymbolLen = 8U;

    FsstRandomAccessCodec() {
        byte_to_code_.fill(kEscapeByte);
        sym_len_.fill(0);
        sym_bytes_.fill({});
    }

    // Train compact <=255 symbol table (1..8 B each) over sample strings.
    void train(
        std::span<const std::string> samples,
        std::size_t max_sample_bytes = 16384U,
        unsigned generations = 5U) {
        clear();
        if (samples.empty()) return;

        // Collect deterministic sample subset bounded by max_sample_bytes.
        std::vector<std::string_view> sample;
        std::size_t total = 0;
        const std::size_t step = std::max<std::size_t>(1U, samples.size() / 256U);
        for (std::size_t pass = 0; pass < step && total < max_sample_bytes; ++pass) {
            for (std::size_t i = pass; i < samples.size() && total < max_sample_bytes; i += step) {
                sample.push_back(samples[i]);
                total += samples[i].size();
            }
        }
        if (sample.empty()) return;

        struct Sym {
            std::uint8_t len = 0;
            std::array<std::uint8_t, kMaxSymbolLen> bytes{};
            bool operator==(const Sym& o) const noexcept {
                return len == o.len && std::memcmp(bytes.data(), o.bytes.data(), len) == 0;
            }
        };

        auto concat_sym = [](const Sym& a, const Sym& b) noexcept -> Sym {
            Sym out;
            out.len = static_cast<std::uint8_t>(std::min<std::size_t>(kMaxSymbolLen, a.len + b.len));
            std::memcpy(out.bytes.data(), a.bytes.data(), a.len);
            const std::size_t copy_b = out.len - a.len;
            if (copy_b > 0U) {
                std::memcpy(out.bytes.data() + a.len, b.bytes.data(), copy_b);
            }
            return out;
        };

        auto single_sym = [](std::uint8_t b) noexcept -> Sym {
            Sym out;
            out.len = 1U;
            out.bytes[0] = b;
            return out;
        };

        auto sym_hash = [](const Sym& s) noexcept -> std::uint64_t {
            std::uint64_t h = 14695981039346656037ULL ^ s.len;
            for (std::uint8_t i = 0; i < s.len; ++i) {
                h ^= s.bytes[i];
                h *= 1099511628211ULL;
            }
            return h;
        };

        std::vector<Sym> cur_syms;
        for (unsigned gen = 0; gen < generations; ++gen) {
            install_symbols_from_list(cur_syms);

            // Count single symbols and adjacent symbol pairs observed while encoding sample.
            struct CounterEntry {
                Sym sym;
                std::uint64_t count = 0;
                bool used = false;
            };
            constexpr std::size_t kTblSize = 4096U;
            constexpr std::size_t kTblMask = kTblSize - 1U;
            std::vector<CounterEntry> table(kTblSize);
            std::vector<std::size_t> used_slots;
            used_slots.reserve(512U);

            auto add_count = [&](const Sym& s) {
                if (s.len == 0U) return;
                std::size_t slot = static_cast<std::size_t>(sym_hash(s)) & kTblMask;
                for (std::size_t probe = 0; probe < kTblSize; ++probe) {
                    if (!table[slot].used) {
                        table[slot].used = true;
                        table[slot].sym = s;
                        table[slot].count = 1U;
                        used_slots.push_back(slot);
                        return;
                    }
                    if (table[slot].sym == s) {
                        table[slot].count += 1U;
                        return;
                    }
                    slot = (slot + 1U) & kTblMask;
                }
            };

            for (std::string_view sv : sample) {
                const auto* data = reinterpret_cast<const std::uint8_t*>(sv.data());
                const std::size_t n = sv.size();
                std::size_t pos = 0;
                bool has_prev = false;
                Sym prev{};
                while (pos < n) {
                    const std::uint8_t code = match_longest(data + pos, n - pos);
                    Sym cur{};
                    if (code != kEscapeByte) {
                        cur.len = sym_len_[code];
                        std::memcpy(cur.bytes.data(), sym_bytes_[code].data(), cur.len);
                    } else {
                        cur = single_sym(data[pos]);
                    }
                    add_count(cur);
                    if (has_prev) {
                        const Sym merged = concat_sym(prev, cur);
                        if (merged.len > prev.len) {
                            add_count(merged);
                        }
                    }
                    prev = cur;
                    has_prev = true;
                    pos += cur.len;
                }
            }

            // Rank candidates by gain = count * len (Boncz et al., VLDB'20).
            struct Cand {
                Sym sym;
                std::uint64_t gain;
                std::uint64_t count;
            };
            std::vector<Cand> cands;
            cands.reserve(used_slots.size());
            for (std::size_t slot : used_slots) {
                const auto& e = table[slot];
                const std::uint64_t gain = e.count * static_cast<std::uint64_t>(e.sym.len);
                cands.push_back(Cand{e.sym, gain, e.count});
            }
            std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
                if (a.gain != b.gain) return a.gain > b.gain;
                if (a.sym.len != b.sym.len) return a.sym.len > b.sym.len;
                return std::memcmp(a.sym.bytes.data(), b.sym.bytes.data(),
                                   std::min(a.sym.len, b.sym.len)) < 0;
            });

            cur_syms.clear();
            const std::size_t limit = std::min<std::size_t>(kMaxSymbols, cands.size());
            for (std::size_t i = 0; i < limit; ++i) {
                cur_syms.push_back(cands[i].sym);
            }
        }
        install_symbols_from_list(cur_syms);
    }

    void train(const std::vector<std::string>& samples, std::size_t max_sample_bytes = 16384U, unsigned generations = 5U) {
        train(std::span<const std::string>(samples.data(), samples.size()), max_sample_bytes, generations);
    }

    void clear() noexcept {
        num_syms_ = 0;
        sym_len_.fill(0);
        sym_bytes_.fill({});
        byte_to_code_.fill(kEscapeByte);
        for (auto& b : buckets_) b.clear();
    }

    [[nodiscard]] std::size_t num_symbols() const noexcept { return num_syms_; }

    // Exact serialized symbol table bytes (1-B count + per-symbol (1-B len + bytes)).
    [[nodiscard]] std::size_t table_bytes() const noexcept {
        std::size_t bytes = 1U;
        for (std::size_t i = 0; i < num_syms_; ++i) {
            bytes += 1U + sym_len_[i];
        }
        return bytes;
    }

    // Encode a single string independently for O(1) random-access decode.
    void encode(std::string_view input, std::vector<std::uint8_t>& out) const {
        out.clear();
        out.reserve(input.size() + 8U);
        const auto* data = reinterpret_cast<const std::uint8_t*>(input.data());
        const std::size_t n = input.size();
        std::size_t pos = 0;
        while (pos < n) {
            const std::uint8_t code = match_longest(data + pos, n - pos);
            if (code != kEscapeByte) {
                out.push_back(code);
                pos += sym_len_[code];
            } else {
                out.push_back(kEscapeByte);
                out.push_back(data[pos]);
                ++pos;
            }
        }
    }

    // O(1) single-key random-access decode (zero neighbor/block read-amp).
    // Returns false if compressed stream is malformed/truncated.
    [[nodiscard]] bool decode(const std::uint8_t* src, std::size_t len, std::string& out) const {
        out.clear();
        out.reserve(len * 4U);
        std::size_t pos = 0;
        while (pos < len) {
            const std::uint8_t code = src[pos++];
            if (code == kEscapeByte) {
                if (pos >= len) return false;
                out.push_back(static_cast<char>(src[pos++]));
            } else {
                if (code >= num_syms_) return false;
                const std::uint8_t sl = sym_len_[code];
                out.append(reinterpret_cast<const char*>(sym_bytes_[code].data()), sl);
            }
        }
        return true;
    }

    [[nodiscard]] bool decode(const std::vector<std::uint8_t>& src, std::string& out) const {
        return decode(src.data(), src.size(), out);
    }

    // Zero-allocation single-key decode into caller buffer.
    [[nodiscard]] bool decode_into(
        const std::uint8_t* src, std::size_t src_len,
        char* dst, std::size_t dst_cap, std::size_t& out_len) const noexcept {
        std::size_t s = 0;
        std::size_t d = 0;
        while (s < src_len) {
            const std::uint8_t code = src[s++];
            if (code == kEscapeByte) {
                if (s >= src_len || d >= dst_cap) return false;
                dst[d++] = static_cast<char>(src[s++]);
            } else {
                if (code >= num_syms_) return false;
                const std::uint8_t sl = sym_len_[code];
                if (d + sl > dst_cap) return false;
                std::memcpy(dst + d, sym_bytes_[code].data(), sl);
                d += sl;
            }
        }
        out_len = d;
        return true;
    }

private:
    template <typename SymList>
    void install_symbols_from_list(const SymList& list) {
        clear();
        const std::size_t n = std::min<std::size_t>(kMaxSymbols, list.size());
        num_syms_ = n;
        for (std::size_t i = 0; i < n; ++i) {
            sym_len_[i] = list[i].len;
            sym_bytes_[i] = list[i].bytes;
            const std::uint8_t first = list[i].bytes[0];
            if (list[i].len == 1U) {
                if (byte_to_code_[first] == kEscapeByte) {
                    byte_to_code_[first] = static_cast<std::uint8_t>(i);
                }
            } else {
                buckets_[first].push_back(static_cast<std::uint8_t>(i));
            }
        }
        // Sort each first-byte bucket longest-first for greedy longest-match encoding.
        for (auto& b : buckets_) {
            std::sort(b.begin(), b.end(), [&](std::uint8_t a, std::uint8_t c) {
                return sym_len_[a] > sym_len_[c];
            });
        }
    }

    [[nodiscard]] std::uint8_t match_longest(const std::uint8_t* ptr, std::size_t rem) const noexcept {
        if (rem == 0U) return kEscapeByte;
        const std::uint8_t first = ptr[0];
        if (rem >= 2U) {
            const auto& bucket = buckets_[first];
            for (std::uint8_t code : bucket) {
                const std::uint8_t sl = sym_len_[code];
                if (sl <= rem && std::memcmp(sym_bytes_[code].data(), ptr, sl) == 0) {
                    return code;
                }
            }
        }
        return byte_to_code_[first];
    }

    std::size_t num_syms_ = 0;
    std::array<std::uint8_t, kMaxSymbols> sym_len_{};
    std::array<std::array<std::uint8_t, kMaxSymbolLen>, kMaxSymbols> sym_bytes_{};
    std::array<std::uint8_t, 256> byte_to_code_{};
    std::array<std::vector<std::uint8_t>, 256> buckets_;
};

// ============================================================================
// P5 (Z58-2): BitWeavingSwarScanner — BitWeaving/H SWAR + BitWeaving/V MSB-Prune
// ============================================================================

enum class BitWeavingOp : std::uint8_t {
    LT = 0,
    LE = 1,
    GT = 2,
    GE = 3,
    EQ = 4,
    NE = 5,
};

// BitWeaving/H: delimiter-bit SWAR with (K+1)-bit slots, ZERO inter-slot carry.
template <unsigned K>
class BitWeavingH {
    static_assert(K == 4U || K == 8U || K == 12U, "BitWeavingH supports K in {4, 8, 12}");

public:
    static constexpr unsigned kWidth = K;
    static constexpr unsigned kSlotBits = K + 1U;
    static constexpr std::size_t kSlotsPerWord = 64U / kSlotBits;
    static constexpr std::uint32_t kMaxValue = (1U << K) - 1U;

    static constexpr std::uint64_t make_mask(std::uint64_t slot_val) noexcept {
        std::uint64_t m = 0;
        for (std::size_t i = 0; i < kSlotsPerWord; ++i) {
            m |= (slot_val << (i * kSlotBits));
        }
        return m;
    }

    static constexpr std::uint64_t kDataMask = make_mask((1ULL << K) - 1ULL);
    static constexpr std::uint64_t kDelimMask = make_mask(1ULL << K);
    static constexpr std::uint64_t kOnesMask = make_mask(1ULL);

    void pack(std::span<const std::uint32_t> vals) {
        n_ = vals.size();
        const std::size_t n_words = (n_ + kSlotsPerWord - 1U) / kSlotsPerWord;
        words_.assign(n_words, 0ULL);
        for (std::size_t i = 0; i < n_; ++i) {
            assert(vals[i] <= kMaxValue);
            const std::size_t w = i / kSlotsPerWord;
            const std::size_t s = i % kSlotsPerWord;
            words_[w] |= (static_cast<std::uint64_t>(vals[i]) << (s * kSlotBits));
        }
    }

    void pack(const std::vector<std::uint32_t>& vals) {
        pack(std::span<const std::uint32_t>(vals.data(), vals.size()));
    }

    [[nodiscard]] std::size_t size() const noexcept { return n_; }
    [[nodiscard]] std::size_t num_words() const noexcept { return words_.size(); }

    // Single-word branchless SWAR predicate returning delimiter-bit mask (bit s*kSlotBits+K == 1 iff match).
    [[nodiscard]] static constexpr std::uint64_t eval_word(
        std::uint64_t x, std::uint64_t c_splat, BitWeavingOp op) noexcept {
        switch (op) {
            case BitWeavingOp::LT:
                return ((x ^ kDataMask) + c_splat) & kDelimMask;
            case BitWeavingOp::LE:
                return ((x ^ kDataMask) + c_splat + kOnesMask) & kDelimMask;
            case BitWeavingOp::GT:
                return ((c_splat ^ kDataMask) + x) & kDelimMask;
            case BitWeavingOp::GE:
                return ((c_splat ^ kDataMask) + x + kOnesMask) & kDelimMask;
            case BitWeavingOp::EQ:
                return kDelimMask ^ (((x ^ c_splat) + kDataMask) & kDelimMask);
            case BitWeavingOp::NE:
                return ((x ^ c_splat) + kDataMask) & kDelimMask;
        }
        return 0ULL;
    }

    // Scan entire column into a boolean bitset (uint64_t words, 1 bit per row).
    [[nodiscard]] std::vector<std::uint64_t> scan(BitWeavingOp op, std::uint32_t c) const {
        assert(c <= kMaxValue);
        const std::uint64_t c_splat = make_mask(static_cast<std::uint64_t>(c));
        std::vector<std::uint64_t> out((n_ + 63U) / 64U, 0ULL);
        for (std::size_t wi = 0; wi < words_.size(); ++wi) {
            const std::uint64_t dm = eval_word(words_[wi], c_splat, op);
            const std::size_t base = wi * kSlotsPerWord;
            const std::size_t count = std::min(kSlotsPerWord, n_ - base);
            for (std::size_t s = 0; s < count; ++s) {
                if ((dm & (1ULL << (s * kSlotBits + K))) != 0ULL) {
                    const std::size_t row = base + s;
                    out[row >> 6U] |= (1ULL << (row & 63U));
                }
            }
        }
        return out;
    }

    [[nodiscard]] std::vector<std::uint64_t> scan_range_closed(std::uint32_t lo, std::uint32_t hi) const {
        assert(lo <= kMaxValue && hi <= kMaxValue);
        std::vector<std::uint64_t> out((n_ + 63U) / 64U, 0ULL);
        if (lo > hi) return out;
        const std::uint64_t lo_splat = make_mask(static_cast<std::uint64_t>(lo));
        const std::uint64_t hi_splat = make_mask(static_cast<std::uint64_t>(hi));
        for (std::size_t wi = 0; wi < words_.size(); ++wi) {
            const std::uint64_t dm =
                eval_word(words_[wi], lo_splat, BitWeavingOp::GE) &
                eval_word(words_[wi], hi_splat, BitWeavingOp::LE);
            const std::size_t base = wi * kSlotsPerWord;
            const std::size_t count = std::min(kSlotsPerWord, n_ - base);
            for (std::size_t s = 0; s < count; ++s) {
                if ((dm & (1ULL << (s * kSlotBits + K))) != 0ULL) {
                    const std::size_t row = base + s;
                    out[row >> 6U] |= (1ULL << (row & 63U));
                }
            }
        }
        return out;
    }

private:
    std::size_t n_ = 0;
    std::vector<std::uint64_t> words_;
};

// BitWeaving/V: vertical MSB-first bit-planes with early-exit lane pruning.
template <unsigned K>
class BitWeavingV {
    static_assert(K == 4U || K == 8U || K == 12U, "BitWeavingV supports K in {4, 8, 12}");

public:
    static constexpr unsigned kWidth = K;
    static constexpr std::uint32_t kMaxValue = (1U << K) - 1U;

    struct ScanStats {
        std::size_t total_blocks = 0;
        std::size_t early_exit_blocks = 0;
        std::size_t total_planes = 0;
        std::size_t loaded_planes = 0;

        [[nodiscard]] double pruned_fraction() const noexcept {
            if (total_planes == 0U) return 0.0;
            return 1.0 - static_cast<double>(loaded_planes) / static_cast<double>(total_planes);
        }
    };

    void pack(std::span<const std::uint32_t> vals) {
        n_ = vals.size();
        n_blocks_ = (n_ + 63U) / 64U;
        // Layout: block b, MSB-first plane p (p=0 is bit K-1, p=K-1 is bit 0).
        planes_.assign(n_blocks_ * K, 0ULL);
        for (std::size_t i = 0; i < n_; ++i) {
            assert(vals[i] <= kMaxValue);
            const std::size_t b = i >> 6U;
            const unsigned lane = static_cast<unsigned>(i & 63U);
            const std::uint32_t v = vals[i];
            for (unsigned p = 0; p < K; ++p) {
                const unsigned shift = (K - 1U) - p;
                if (((v >> shift) & 1U) != 0U) {
                    planes_[b * K + p] |= (1ULL << lane);
                }
            }
        }
    }

    void pack(const std::vector<std::uint32_t>& vals) {
        pack(std::span<const std::uint32_t>(vals.data(), vals.size()));
    }

    [[nodiscard]] std::size_t size() const noexcept { return n_; }
    [[nodiscard]] std::size_t num_blocks() const noexcept { return n_blocks_; }

    // Closed range scan [lo, hi] with exact MSB early-exit pruning.
    [[nodiscard]] std::vector<std::uint64_t> scan_range_closed(
        std::uint32_t lo, std::uint32_t hi, ScanStats* out_stats = nullptr) const {
        assert(lo <= kMaxValue && hi <= kMaxValue);
        std::vector<std::uint64_t> out(n_blocks_, 0ULL);
        ScanStats st;
        st.total_blocks = n_blocks_;
        st.total_planes = n_blocks_ * K;

        if (lo > hi) {
            st.early_exit_blocks = n_blocks_;
            if (out_stats) *out_stats = st;
            return out;
        }
        if (lo == 0U && hi == kMaxValue) {
            for (std::size_t b = 0; b < n_blocks_; ++b) {
                out[b] = valid_mask_for_block(b);
            }
            st.early_exit_blocks = n_blocks_;
            if (out_stats) *out_stats = st;
            return out;
        }

        for (std::size_t b = 0; b < n_blocks_; ++b) {
            const std::uint64_t valid = valid_mask_for_block(b);
            std::uint64_t m_eq_lo = valid;
            std::uint64_t m_eq_hi = valid;
            std::uint64_t m_res = valid;
            const std::uint64_t* bp = planes_.data() + b * K;
            unsigned planes_used = 0;
            for (unsigned p = 0; p < K; ++p) {
                const std::uint64_t w = bp[p];
                ++planes_used;
                const unsigned shift = (K - 1U) - p;
                const bool lo_bit = ((lo >> shift) & 1U) != 0U;
                const bool hi_bit = ((hi >> shift) & 1U) != 0U;

                if (lo_bit) {
                    m_res &= ~(m_eq_lo & ~w);
                    m_eq_lo &= w;
                } else {
                    m_eq_lo &= ~w;
                }
                if (hi_bit) {
                    m_eq_hi &= w;
                } else {
                    m_res &= ~(m_eq_hi & w);
                    m_eq_hi &= ~w;
                }
                if (((m_eq_lo | m_eq_hi) & m_res) == 0ULL) {
                    break;
                }
            }
            if (planes_used < K) {
                ++st.early_exit_blocks;
            }
            st.loaded_planes += planes_used;
            out[b] = m_res;
        }
        if (out_stats) *out_stats = st;
        return out;
    }

    [[nodiscard]] std::vector<std::uint64_t> scan(
        BitWeavingOp op, std::uint32_t c, ScanStats* out_stats = nullptr) const {
        assert(c <= kMaxValue);
        switch (op) {
            case BitWeavingOp::LT:
                if (c == 0U) {
                    if (out_stats) {
                        *out_stats = ScanStats{n_blocks_, n_blocks_, n_blocks_ * K, 0U};
                    }
                    return std::vector<std::uint64_t>(n_blocks_, 0ULL);
                }
                return scan_range_closed(0U, c - 1U, out_stats);
            case BitWeavingOp::LE:
                return scan_range_closed(0U, c, out_stats);
            case BitWeavingOp::GT:
                if (c == kMaxValue) {
                    if (out_stats) {
                        *out_stats = ScanStats{n_blocks_, n_blocks_, n_blocks_ * K, 0U};
                    }
                    return std::vector<std::uint64_t>(n_blocks_, 0ULL);
                }
                return scan_range_closed(c + 1U, kMaxValue, out_stats);
            case BitWeavingOp::GE:
                return scan_range_closed(c, kMaxValue, out_stats);
            case BitWeavingOp::EQ:
                return scan_range_closed(c, c, out_stats);
            case BitWeavingOp::NE: {
                auto eq = scan_range_closed(c, c, out_stats);
                for (std::size_t b = 0; b < n_blocks_; ++b) {
                    eq[b] = (~eq[b]) & valid_mask_for_block(b);
                }
                return eq;
            }
        }
        return std::vector<std::uint64_t>(n_blocks_, 0ULL);
    }

private:
    [[nodiscard]] std::uint64_t valid_mask_for_block(std::size_t b) const noexcept {
        const std::size_t rem = n_ - (b << 6U);
        return (rem >= 64U) ? ~0ULL : ((1ULL << rem) - 1ULL);
    }

    std::size_t n_ = 0;
    std::size_t n_blocks_ = 0;
    std::vector<std::uint64_t> planes_;
};

// Convenience bundle exposing both BitWeaving/H and BitWeaving/V side-by-side.
template <unsigned K>
struct BitWeavingSwarScanner {
    BitWeavingH<K> horiz;
    BitWeavingV<K> vert;

    void pack(std::span<const std::uint32_t> vals) {
        horiz.pack(vals);
        vert.pack(vals);
    }
    void pack(const std::vector<std::uint32_t>& vals) {
        horiz.pack(vals);
        vert.pack(vals);
    }
};

}  // namespace w154d
}  // namespace nemochonk
}  // namespace hf
