#pragma once

// Wave-153-C ([Helium #36]) — Four ISO C++20 Zero-GPU Core v8 Data Structures
//
// Grounded in read-only audit constants:
//   - N113-H250B: Truncated-c2 Hybrid Roaring FSM-LUT (V=147,456, 2,048-state,
//                 4.22 MiB = 8.54x vs 36.00 MiB flat, 0.00% worst-case bloat <= 18,432 B).
//   - N113-H246B: SIEVE_GHOST KV/Prefix eviction (NSDI'24 roving hand + 0.1C Small
//                 probation + 1.0C key-only Ghost FIFO, 0% hit pointer mutation).
//   - N114-H274A: AnchorHash (a <= 256, <= 4 KiB L1D-resident) consistent shard router
//                 (Mendelson et al., IEEE/ACM ToN: 100% minimal disruption, O(1+log(A/W))).
//   - N114-H274C: uint64 Fenwick BIT (N=14,336 = 28x512 = 112.0 KiB) + SWMR acquire/release
//                 Seqlock (0 torn reads, 0 reader-caused cacheline invalidations).
//
// Strict constraints: pure ISO C++20, ZERO <regex>, ZERO __int128, ZERO CUDA/HIP includes.

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace hf {
namespace nemochonk {
namespace w153c {

// ============================================================================
// Shared deterministic RNG & mixing helper (SplitMix64)
// ============================================================================

inline constexpr uint64_t splitmix64_mix(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31U);
}

struct SplitMix64 {
    uint64_t state;
    explicit constexpr SplitMix64(uint64_t seed) noexcept : state(seed) {}
    constexpr uint64_t next() noexcept {
        state += 0x9E3779B97F4A7C15ULL;
        uint64_t z = state;
        z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31U);
    }
};

// Portable branchless/unrolled 0-indexed k-th set bit inside a 64-bit word.
// Precondition: k < std::popcount(word).
inline constexpr uint32_t select_bit64(uint64_t word, uint32_t k) noexcept {
    uint32_t pos = 0;
    const uint32_t c32 = static_cast<uint32_t>(std::popcount(word & 0xFFFFFFFFULL));
    if (k >= c32) {
        k -= c32;
        word >>= 32U;
        pos += 32U;
    }
    const uint32_t c16 = static_cast<uint32_t>(std::popcount(word & 0xFFFFULL));
    if (k >= c16) {
        k -= c16;
        word >>= 16U;
        pos += 16U;
    }
    const uint32_t c8 = static_cast<uint32_t>(std::popcount(word & 0xFFULL));
    if (k >= c8) {
        k -= c8;
        word >>= 8U;
        pos += 8U;
    }
    const uint32_t c4 = static_cast<uint32_t>(std::popcount(word & 0xFULL));
    if (k >= c4) {
        k -= c4;
        word >>= 4U;
        pos += 4U;
    }
    const uint32_t c2 = static_cast<uint32_t>(std::popcount(word & 0x3ULL));
    if (k >= c2) {
        k -= c2;
        word >>= 2U;
        pos += 2U;
    }
    const uint32_t c1 = static_cast<uint32_t>(word & 1ULL);
    if (k >= c1) {
        pos += 1U;
    }
    return pos;
}

// ============================================================================
// 1. TruncatedC2HybridRoaring (N113-H250B)
// ============================================================================
//
// Compresses 16-bit chunk posting lists (65,536 positions per chunk, scaling to
// 8M+ context tokens when vocab_size == 0 or large vocab_size) using:
//   - Array Container  (<= 4,096 sorted uint16_t entries)
//   - Run Container    (RLE (start, len_minus_1) disjoint non-adjacent intervals)
//   - Bitset Container (up to 1,024 uint64_t words = 8 KiB; truncated for the
//                       final chunk when vocab_size % 65536 != 0, e.g. c2 =
//                       16,384 positions = 2,048 B for V = 147,456)
//   - 2-bit-per-block FSM-LUT summary (256 blocks of 256 positions = 64 B) on
//     Bitset containers for instant skip/copy decisions in rank/select/AND/OR.
//   - Flat-fallback cap: when vocab_size > 0 and chunk-header-inclusive Roaring
//     size exceeds flat_bytes(), optimize() switches the serialized footprint to
//     flat_bytes() (18,432 B for V = 147,456 => 0.00% worst-case bloat).

namespace detail {

struct FsmByteLutEntry {
    uint8_t empty_mask;    // bit b set if block b is Empty (00)
    uint8_t full_mask;     // bit b set if block b is Full  (11)
    uint8_t nonempty_mask; // bit b set if block b != Empty
};

inline constexpr std::array<FsmByteLutEntry, 256> make_fsm_byte_lut() noexcept {
    std::array<FsmByteLutEntry, 256> lut{};
    for (std::size_t code = 0; code < 256u; ++code) {
        uint8_t em = 0;
        uint8_t fm = 0;
        uint8_t ne = 0;
        for (std::size_t b = 0; b < 4u; ++b) {
            const uint8_t st = static_cast<uint8_t>((code >> (b * 2u)) & 0x3u);
            if (st == 0u) {
                em |= static_cast<uint8_t>(1u << b);
            } else {
                ne |= static_cast<uint8_t>(1u << b);
                if (st == 3u) {
                    fm |= static_cast<uint8_t>(1u << b);
                }
            }
        }
        lut[code] = FsmByteLutEntry{em, fm, ne};
    }
    return lut;
}

}  // namespace detail

class TruncatedC2HybridRoaring {
public:
    static constexpr uint32_t kDefaultVocabSize = 147456u;
    static constexpr uint32_t kChunkPositions = 65536u;
    static constexpr std::size_t kArrayMaxCardinality = 4096u;
    static constexpr std::size_t kFullBitsetWords = 1024u;
    static constexpr std::size_t kChunkHeaderBytes = 4u;
    static constexpr std::size_t kRunCountBytes = 2u;
    static constexpr std::size_t kFsmBlockWords = 4u;      // 256 bits per block
    static constexpr std::size_t kFsmBlocksPerChunk = 256u;
    static constexpr std::size_t kFsmSummaryBytes = 64u;   // 256 blocks * 2 bits

    enum class ContainerKind : uint8_t {
        Array = 0,
        Run = 1,
        Bitset = 2,
    };

    // 2-bit state per 256-bit block inside a Bitset container.
    enum class FsmBlockState : uint8_t {
        Empty = 0,   // popcount == 0
        Sparse = 1,  // 1 <= popcount <= 16
        Dense = 2,   // 17 <= popcount <= 255
        Full = 3,    // popcount == 256
    };

    using FsmByteLutEntry = detail::FsmByteLutEntry;
    static constexpr std::array<FsmByteLutEntry, 256> kFsmByteLut = detail::make_fsm_byte_lut();

    // 4-bit intersect action code for two packed 2-bit state bytes:
    // For each block b in 0..3:
    //   0 = definitely empty (skip both)
    //   1 = copy from RHS    (LHS is Full)
    //   2 = copy from LHS    (RHS is Full)
    //   3 = bitwise AND      (both partial)
    static constexpr uint8_t fsm_pair_action(uint8_t lhs_st, uint8_t rhs_st) noexcept {
        if (lhs_st == 0u || rhs_st == 0u) return 0u;
        if (lhs_st == 3u) return 1u;
        if (rhs_st == 3u) return 2u;
        return 3u;
    }

    struct RunPair {
        uint16_t start = 0;
        uint16_t len_minus_1 = 0;

        constexpr uint32_t end_inclusive() const noexcept {
            return static_cast<uint32_t>(start) + static_cast<uint32_t>(len_minus_1);
        }
        constexpr uint32_t length() const noexcept {
            return static_cast<uint32_t>(len_minus_1) + 1u;
        }
        constexpr bool operator==(const RunPair& o) const noexcept {
            return start == o.start && len_minus_1 == o.len_minus_1;
        }
    };

    struct FsmStateCounts {
        uint32_t empty = 0;
        uint32_t sparse = 0;
        uint32_t dense = 0;
        uint32_t full = 0;
    };

    explicit TruncatedC2HybridRoaring(uint32_t vocab_size = kDefaultVocabSize)
        : vocab_size_(vocab_size) {}

    uint32_t vocab_size() const noexcept { return vocab_size_; }
    bool uses_flat_fallback() const noexcept { return flat_fallback_; }
    std::size_t chunk_count() const noexcept { return chunks_.size(); }

    uint32_t chunk_capacity(uint16_t key) const noexcept {
        if (vocab_size_ == 0u) return kChunkPositions;
        const uint32_t base = static_cast<uint32_t>(key) << 16U;
        if (base >= vocab_size_) return 0u;
        const uint32_t rem = vocab_size_ - base;
        return rem < kChunkPositions ? rem : kChunkPositions;
    }

    static constexpr std::size_t bitset_words_for_cap(uint32_t cap) noexcept {
        return (static_cast<std::size_t>(cap) + 63u) / 64u;
    }

    std::size_t flat_bytes() const noexcept {
        if (vocab_size_ == 0u) return 0u;
        return ((static_cast<std::size_t>(vocab_size_) + 63u) / 64u) * 8u;
    }

    void clear() noexcept {
        chunks_.clear();
        flat_fallback_ = false;
    }

    bool empty() const noexcept {
        for (const auto& c : chunks_) {
            if (c.card != 0u) return false;
        }
        return true;
    }

    uint64_t cardinality() const noexcept {
        uint64_t total = 0u;
        for (const auto& c : chunks_) {
            total += c.card;
        }
        return total;
    }

    bool insert(uint32_t pos) {
        if (vocab_size_ != 0u && pos >= vocab_size_) return false;
        const uint16_t key = static_cast<uint16_t>(pos >> 16U);
        const uint16_t low = static_cast<uint16_t>(pos & 0xFFFFu);
        Chunk& c = find_or_create_chunk(key);
        const bool added = chunk_insert(c, low);
        if (added) {
            flat_fallback_ = false;
        }
        return added;
    }

    // Fast contiguous inclusive range insert [lo, hi].
    void insert_range(uint32_t lo, uint32_t hi) {
        if (lo > hi) return;
        if (vocab_size_ != 0u) {
            if (lo >= vocab_size_) return;
            if (hi >= vocab_size_) hi = vocab_size_ - 1u;
        }
        uint32_t cur = lo;
        while (cur <= hi) {
            const uint16_t key = static_cast<uint16_t>(cur >> 16U);
            const uint32_t chunk_end = (static_cast<uint32_t>(key) << 16U) | 0xFFFFu;
            const uint16_t r_lo = static_cast<uint16_t>(cur & 0xFFFFu);
            const uint16_t r_hi = static_cast<uint16_t>((hi < chunk_end ? hi : chunk_end) & 0xFFFFu);
            Chunk& c = find_or_create_chunk(key);
            chunk_insert_range(c, r_lo, r_hi);
            if (chunk_end == std::numeric_limits<uint32_t>::max()) break;
            cur = chunk_end + 1u;
        }
        flat_fallback_ = false;
    }

    bool contains(uint32_t pos) const noexcept {
        if (vocab_size_ != 0u && pos >= vocab_size_) return false;
        const uint16_t key = static_cast<uint16_t>(pos >> 16U);
        const uint16_t low = static_cast<uint16_t>(pos & 0xFFFFu);
        const Chunk* c = find_chunk(key);
        if (c == nullptr) return false;
        return chunk_contains(*c, low);
    }

    // Inclusive rank: number of elements strictly <= pos.
    uint64_t rank(uint32_t pos) const noexcept {
        if (vocab_size_ != 0u && pos >= vocab_size_) {
            return cardinality();
        }
        const uint16_t key = static_cast<uint16_t>(pos >> 16U);
        const uint16_t low = static_cast<uint16_t>(pos & 0xFFFFu);
        uint64_t total = 0u;
        for (const auto& c : chunks_) {
            if (c.key < key) {
                total += c.card;
            } else if (c.key == key) {
                total += chunk_rank(c, low);
                break;
            } else {
                break;
            }
        }
        return total;
    }

    // 0-indexed select: returns false if idx >= cardinality().
    bool select(uint64_t idx, uint32_t& out) const noexcept {
        for (const auto& c : chunks_) {
            if (idx < c.card) {
                uint16_t low = 0;
                if (!chunk_select(c, static_cast<uint32_t>(idx), low)) return false;
                out = (static_cast<uint32_t>(c.key) << 16U) | static_cast<uint32_t>(low);
                return true;
            }
            idx -= c.card;
        }
        return false;
    }

    // Picks minimum-byte representation per chunk, rebuilds 2-bit FSM summary on
    // Bitset containers, drops empty chunks, and engages zero-bloat flat fallback
    // when vocab_size_ > 0 and serialized Roaring bytes exceed flat_bytes().
    void optimize() {
        std::size_t write_idx = 0;
        for (std::size_t i = 0; i < chunks_.size(); ++i) {
            Chunk& c = chunks_[i];
            if (c.card == 0u) continue;
            chunk_optimize(c);
            if (write_idx != i) {
                chunks_[write_idx] = std::move(c);
            }
            ++write_idx;
        }
        chunks_.resize(write_idx);

        const std::size_t fb = flat_bytes();
        if (fb > 0u && raw_roaring_bytes(true) > fb) {
            flat_fallback_ = true;
        } else {
            flat_fallback_ = false;
        }
    }

    std::size_t raw_roaring_bytes(bool truncated_last_chunk = true) const noexcept {
        std::size_t total = 0u;
        for (const auto& c : chunks_) {
            if (c.card == 0u) continue;
            total += chunk_serialized_bytes(c, truncated_last_chunk);
        }
        return total;
    }

    std::size_t serialized_bytes() const noexcept {
        const std::size_t raw = raw_roaring_bytes(true);
        const std::size_t fb = flat_bytes();
        if (flat_fallback_ || (fb > 0u && raw > fb)) {
            return fb;
        }
        return raw;
    }

    std::size_t untruncated_serialized_bytes() const noexcept {
        return raw_roaring_bytes(false);
    }

    bool chunk_kind(uint16_t key, ContainerKind& out) const noexcept {
        const Chunk* c = find_chunk(key);
        if (c == nullptr) return false;
        out = c->kind;
        return true;
    }

    // Diagnostic: count 2-bit FSM summary states for a Bitset chunk.
    bool fsm_state_counts(uint16_t key, FsmStateCounts& out) const noexcept {
        const Chunk* c = find_chunk(key);
        if (c == nullptr || c->kind != ContainerKind::Bitset) return false;
        out = FsmStateCounts{};
        const std::size_t cap = chunk_capacity(key);
        const std::size_t num_blocks = (cap + 255u) / 256u;
        for (std::size_t b = 0; b < num_blocks; ++b) {
            const uint8_t st = get_fsm_state(*c, b);
            switch (static_cast<FsmBlockState>(st)) {
                case FsmBlockState::Empty:  ++out.empty;  break;
                case FsmBlockState::Sparse: ++out.sparse; break;
                case FsmBlockState::Dense:  ++out.dense;  break;
                case FsmBlockState::Full:   ++out.full;   break;
            }
        }
        return true;
    }

    void intersect_into(const TruncatedC2HybridRoaring& other,
                        TruncatedC2HybridRoaring& out) const {
        if (&out == this || &out == &other) {
            TruncatedC2HybridRoaring tmp(vocab_size_);
            intersect_impl(other, tmp);
            out = std::move(tmp);
            return;
        }
        out.vocab_size_ = vocab_size_;
        out.clear();
        intersect_impl(other, out);
    }

    void union_into(const TruncatedC2HybridRoaring& other,
                    TruncatedC2HybridRoaring& out) const {
        if (&out == this || &out == &other) {
            TruncatedC2HybridRoaring tmp(vocab_size_);
            union_impl(other, tmp);
            out = std::move(tmp);
            return;
        }
        out.vocab_size_ = vocab_size_;
        out.clear();
        union_impl(other, out);
    }

    void andnot_into(const TruncatedC2HybridRoaring& other,
                     TruncatedC2HybridRoaring& out) const {
        if (&out == this || &out == &other) {
            TruncatedC2HybridRoaring tmp(vocab_size_);
            andnot_impl(other, tmp);
            out = std::move(tmp);
            return;
        }
        out.vocab_size_ = vocab_size_;
        out.clear();
        andnot_impl(other, out);
    }

    bool equals(const TruncatedC2HybridRoaring& other) const noexcept {
        if (cardinality() != other.cardinality()) return false;
        std::size_t i = 0;
        std::size_t j = 0;
        while (i < chunks_.size() && j < other.chunks_.size()) {
            while (i < chunks_.size() && chunks_[i].card == 0u) ++i;
            while (j < other.chunks_.size() && other.chunks_[j].card == 0u) ++j;
            if (i >= chunks_.size() || j >= other.chunks_.size()) break;
            if (chunks_[i].key != other.chunks_[j].key) return false;
            if (chunks_[i].card != other.chunks_[j].card) return false;
            if (!chunk_equals(chunks_[i], other.chunks_[j])) return false;
            ++i;
            ++j;
        }
        while (i < chunks_.size() && chunks_[i].card == 0u) ++i;
        while (j < other.chunks_.size() && other.chunks_[j].card == 0u) ++j;
        return i == chunks_.size() && j == other.chunks_.size();
    }

    // Apply allowed-token mask to logits[0..n-1], writing -inf to disallowed tokens.
    void apply_logit_mask(float* logits, uint32_t n) const noexcept {
        if (logits == nullptr || n == 0u) return;
        constexpr float kNegInf = -std::numeric_limits<float>::infinity();
        for (uint32_t p = 0; p < n; ++p) {
            if (!contains(p)) logits[p] = kNegInf;
        }
    }

    // Collect all elements in strictly ascending order.
    void to_vector(std::vector<uint32_t>& out) const {
        out.clear();
        out.reserve(static_cast<std::size_t>(cardinality()));
        for (const auto& c : chunks_) {
            const uint32_t base = static_cast<uint32_t>(c.key) << 16U;
            chunk_append_all(c, base, out);
        }
    }

private:
    struct Chunk {
        uint16_t key = 0;
        ContainerKind kind = ContainerKind::Array;
        uint32_t card = 0;
        std::vector<uint16_t> arr;
        std::vector<RunPair> runs;
        std::vector<uint64_t> bits;
        std::array<uint8_t, kFsmSummaryBytes> fsm{};
    };

    static uint8_t get_fsm_state(const Chunk& c, std::size_t block_idx) noexcept {
        const uint8_t byte = c.fsm[block_idx >> 2U];
        return static_cast<uint8_t>((byte >> ((block_idx & 3u) * 2u)) & 0x3u);
    }

    static void set_fsm_state(Chunk& c, std::size_t block_idx, uint8_t state) noexcept {
        const std::size_t byte_idx = block_idx >> 2U;
        const uint32_t shift = static_cast<uint32_t>((block_idx & 3u) * 2u);
        c.fsm[byte_idx] = static_cast<uint8_t>(
            (c.fsm[byte_idx] & ~(0x3u << shift)) | ((state & 0x3u) << shift));
    }

    static uint8_t classify_block_pop(uint32_t pop) noexcept {
        if (pop == 0u) return static_cast<uint8_t>(FsmBlockState::Empty);
        if (pop <= 16u) return static_cast<uint8_t>(FsmBlockState::Sparse);
        if (pop < 256u) return static_cast<uint8_t>(FsmBlockState::Dense);
        return static_cast<uint8_t>(FsmBlockState::Full);
    }

    static void rebuild_fsm_and_card(Chunk& c) noexcept {
        c.fsm.fill(0);
        uint32_t total = 0u;
        const std::size_t words = c.bits.size();
        const std::size_t num_blocks = (words + kFsmBlockWords - 1u) / kFsmBlockWords;
        for (std::size_t b = 0; b < num_blocks; ++b) {
            const std::size_t w0 = b * kFsmBlockWords;
            const std::size_t w1 = std::min(w0 + kFsmBlockWords, words);
            uint32_t bpop = 0u;
            for (std::size_t w = w0; w < w1; ++w) {
                bpop += static_cast<uint32_t>(std::popcount(c.bits[w]));
            }
            total += bpop;
            set_fsm_state(c, b, classify_block_pop(bpop));
        }
        c.card = total;
    }

    static void update_fsm_block(Chunk& c, std::size_t block_idx) noexcept {
        const std::size_t words = c.bits.size();
        const std::size_t w0 = block_idx * kFsmBlockWords;
        if (w0 >= words) return;
        const std::size_t w1 = std::min(w0 + kFsmBlockWords, words);
        uint32_t bpop = 0u;
        for (std::size_t w = w0; w < w1; ++w) {
            bpop += static_cast<uint32_t>(std::popcount(c.bits[w]));
        }
        set_fsm_state(c, block_idx, classify_block_pop(bpop));
    }

    std::size_t chunk_serialized_bytes(const Chunk& c, bool truncated) const noexcept {
        switch (c.kind) {
            case ContainerKind::Array:
                return kChunkHeaderBytes + c.arr.size() * sizeof(uint16_t);
            case ContainerKind::Run:
                return kChunkHeaderBytes + kRunCountBytes + c.runs.size() * 4u;
            case ContainerKind::Bitset: {
                if (truncated) {
                    return kChunkHeaderBytes + bitset_words_for_cap(chunk_capacity(c.key)) * 8u;
                }
                return kChunkHeaderBytes + kFullBitsetWords * 8u;
            }
        }
        return 0u;
    }

    const Chunk* find_chunk(uint16_t key) const noexcept {
        std::size_t lo = 0;
        std::size_t hi = chunks_.size();
        while (lo < hi) {
            const std::size_t mid = lo + ((hi - lo) >> 1U);
            if (chunks_[mid].key < key) {
                lo = mid + 1u;
            } else {
                hi = mid;
            }
        }
        if (lo < chunks_.size() && chunks_[lo].key == key) return &chunks_[lo];
        return nullptr;
    }

    Chunk& find_or_create_chunk(uint16_t key) {
        std::size_t lo = 0;
        std::size_t hi = chunks_.size();
        while (lo < hi) {
            const std::size_t mid = lo + ((hi - lo) >> 1U);
            if (chunks_[mid].key < key) {
                lo = mid + 1u;
            } else {
                hi = mid;
            }
        }
        if (lo < chunks_.size() && chunks_[lo].key == key) return chunks_[lo];
        Chunk c;
        c.key = key;
        c.kind = ContainerKind::Array;
        c.card = 0u;
        return *chunks_.insert(chunks_.begin() + static_cast<std::ptrdiff_t>(lo), std::move(c));
    }

    std::size_t chunk_bitset_words(uint16_t key) const noexcept {
        return bitset_words_for_cap(chunk_capacity(key));
    }

    void array_to_bitset(Chunk& c) const {
        c.bits.assign(chunk_bitset_words(c.key), 0ULL);
        for (uint16_t v : c.arr) {
            c.bits[v >> 6U] |= (1ULL << (v & 63u));
        }
        c.arr.clear();
        c.runs.clear();
        c.kind = ContainerKind::Bitset;
        rebuild_fsm_and_card(c);
    }

    void runs_to_bitset(Chunk& c) const {
        c.bits.assign(chunk_bitset_words(c.key), 0ULL);
        for (const auto& r : c.runs) {
            set_bits_range(c.bits, r.start, r.end_inclusive());
        }
        c.arr.clear();
        c.runs.clear();
        c.kind = ContainerKind::Bitset;
        rebuild_fsm_and_card(c);
    }

    void bitset_to_array(Chunk& c) const {
        c.arr.clear();
        c.arr.reserve(c.card);
        for (std::size_t w = 0; w < c.bits.size(); ++w) {
            uint64_t x = c.bits[w];
            while (x != 0ULL) {
                const uint32_t tz = static_cast<uint32_t>(std::countr_zero(x));
                c.arr.push_back(static_cast<uint16_t>((w << 6U) + tz));
                x &= (x - 1ULL);
            }
        }
        c.bits.clear();
        c.runs.clear();
        c.fsm.fill(0);
        c.kind = ContainerKind::Array;
    }

    void runs_to_array(Chunk& c) const {
        c.arr.clear();
        c.arr.reserve(c.card);
        for (const auto& r : c.runs) {
            const uint32_t end = r.end_inclusive();
            for (uint32_t v = r.start; v <= end; ++v) {
                c.arr.push_back(static_cast<uint16_t>(v));
            }
        }
        c.runs.clear();
        c.bits.clear();
        c.fsm.fill(0);
        c.kind = ContainerKind::Array;
    }

    static std::size_t count_runs_array(const std::vector<uint16_t>& arr) noexcept {
        if (arr.empty()) return 0u;
        std::size_t runs = 1u;
        for (std::size_t i = 1; i < arr.size(); ++i) {
            if (static_cast<uint32_t>(arr[i]) > static_cast<uint32_t>(arr[i - 1u]) + 1u) {
                ++runs;
            }
        }
        return runs;
    }

    static std::size_t count_runs_bitset(const std::vector<uint64_t>& bits) noexcept {
        std::size_t runs = 0u;
        uint64_t prev_msb = 0ULL;
        for (uint64_t w : bits) {
            // Count 0->1 transitions across word boundary and within word.
            const uint64_t shifted = (w << 1U) | prev_msb;
            runs += static_cast<std::size_t>(std::popcount(w & ~shifted));
            prev_msb = (w >> 63U) & 1ULL;
        }
        return runs;
    }

    static void array_to_runs(Chunk& c) {
        c.runs.clear();
        if (!c.arr.empty()) {
            uint16_t start = c.arr[0];
            uint16_t prev = c.arr[0];
            for (std::size_t i = 1; i < c.arr.size(); ++i) {
                const uint16_t v = c.arr[i];
                if (static_cast<uint32_t>(v) == static_cast<uint32_t>(prev) + 1u) {
                    prev = v;
                } else {
                    c.runs.push_back(RunPair{start, static_cast<uint16_t>(prev - start)});
                    start = v;
                    prev = v;
                }
            }
            c.runs.push_back(RunPair{start, static_cast<uint16_t>(prev - start)});
        }
        c.arr.clear();
        c.bits.clear();
        c.fsm.fill(0);
        c.kind = ContainerKind::Run;
    }

    static void bitset_to_runs(Chunk& c) {
        c.runs.clear();
        bool in_run = false;
        uint32_t start = 0u;
        const std::size_t nwords = c.bits.size();
        for (std::size_t w = 0; w < nwords; ++w) {
            const uint64_t x = c.bits[w];
            if (x == 0ULL) {
                if (in_run) {
                    const uint32_t end = static_cast<uint32_t>(w << 6U) - 1u;
                    c.runs.push_back(RunPair{
                        static_cast<uint16_t>(start),
                        static_cast<uint16_t>(end - start)});
                    in_run = false;
                }
                continue;
            }
            if (x == ~0ULL) {
                if (!in_run) {
                    start = static_cast<uint32_t>(w << 6U);
                    in_run = true;
                }
                continue;
            }
            for (uint32_t b = 0; b < 64u; ++b) {
                const bool set = ((x >> b) & 1ULL) != 0ULL;
                const uint32_t pos = static_cast<uint32_t>((w << 6U) + b);
                if (set && !in_run) {
                    start = pos;
                    in_run = true;
                } else if (!set && in_run) {
                    c.runs.push_back(RunPair{
                        static_cast<uint16_t>(start),
                        static_cast<uint16_t>((pos - 1u) - start)});
                    in_run = false;
                }
            }
        }
        if (in_run) {
            const uint32_t end = static_cast<uint32_t>(nwords << 6U) - 1u;
            c.runs.push_back(RunPair{
                static_cast<uint16_t>(start),
                static_cast<uint16_t>(end - start)});
        }
        c.bits.clear();
        c.arr.clear();
        c.fsm.fill(0);
        c.kind = ContainerKind::Run;
    }

    static void set_bits_range(std::vector<uint64_t>& bits, uint32_t lo, uint32_t hi) noexcept {
        if (lo > hi) return;
        const std::size_t w_lo = lo >> 6U;
        const std::size_t w_hi = hi >> 6U;
        const uint32_t b_lo = lo & 63u;
        const uint32_t b_hi = hi & 63u;
        if (w_lo == w_hi) {
            const uint64_t mask = (~0ULL << b_lo) & (~0ULL >> (63u - b_hi));
            bits[w_lo] |= mask;
            return;
        }
        bits[w_lo] |= (~0ULL << b_lo);
        for (std::size_t w = w_lo + 1u; w < w_hi; ++w) {
            bits[w] = ~0ULL;
        }
        bits[w_hi] |= (~0ULL >> (63u - b_hi));
    }

    bool chunk_insert(Chunk& c, uint16_t low) {
        if (c.kind == ContainerKind::Array) {
            auto it = std::lower_bound(c.arr.begin(), c.arr.end(), low);
            if (it != c.arr.end() && *it == low) return false;
            c.arr.insert(it, low);
            ++c.card;
            if (c.arr.size() > kArrayMaxCardinality) {
                array_to_bitset(c);
            }
            return true;
        }
        if (c.kind == ContainerKind::Bitset) {
            const std::size_t w = low >> 6U;
            const uint64_t mask = 1ULL << (low & 63u);
            if ((c.bits[w] & mask) != 0ULL) return false;
            c.bits[w] |= mask;
            ++c.card;
            update_fsm_block(c, w / kFsmBlockWords);
            return true;
        }
        // Run container: promote if already dense or insert/coalesce directly.
        if (chunk_contains(c, low)) return false;
        // Find insertion point among runs.
        std::size_t idx = 0;
        while (idx < c.runs.size() && c.runs[idx].end_inclusive() + 1u < low) {
            ++idx;
        }
        bool merged_prev = false;
        if (idx < c.runs.size() && c.runs[idx].end_inclusive() + 1u == low) {
            c.runs[idx].len_minus_1 = static_cast<uint16_t>(c.runs[idx].len_minus_1 + 1u);
            merged_prev = true;
            if (idx + 1u < c.runs.size() &&
                c.runs[idx].end_inclusive() + 1u == c.runs[idx + 1u].start) {
                const uint32_t new_end = c.runs[idx + 1u].end_inclusive();
                c.runs[idx].len_minus_1 = static_cast<uint16_t>(new_end - c.runs[idx].start);
                c.runs.erase(c.runs.begin() + static_cast<std::ptrdiff_t>(idx + 1u));
            }
        }
        if (!merged_prev) {
            if (idx < c.runs.size() && static_cast<uint32_t>(low) + 1u == c.runs[idx].start) {
                c.runs[idx].start = low;
                c.runs[idx].len_minus_1 = static_cast<uint16_t>(c.runs[idx].len_minus_1 + 1u);
            } else {
                c.runs.insert(c.runs.begin() + static_cast<std::ptrdiff_t>(idx),
                              RunPair{low, 0u});
            }
        }
        ++c.card;
        return true;
    }

    void chunk_insert_range(Chunk& c, uint16_t lo, uint16_t hi) {
        if (c.kind != ContainerKind::Bitset) {
            if (c.kind == ContainerKind::Array) {
                array_to_bitset(c);
            } else {
                runs_to_bitset(c);
            }
        }
        set_bits_range(c.bits, lo, hi);
        rebuild_fsm_and_card(c);
    }

    void chunk_optimize(Chunk& c) const {
        const std::size_t bitset_payload = bitset_words_for_cap(chunk_capacity(c.key)) * 8u;
        std::size_t num_runs = 0u;
        if (c.kind == ContainerKind::Array) {
            num_runs = count_runs_array(c.arr);
        } else if (c.kind == ContainerKind::Run) {
            num_runs = c.runs.size();
        } else {
            num_runs = count_runs_bitset(c.bits);
        }

        const std::size_t arr_cost = (c.card <= kArrayMaxCardinality)
            ? (kChunkHeaderBytes + static_cast<std::size_t>(c.card) * sizeof(uint16_t))
            : std::numeric_limits<std::size_t>::max();
        const std::size_t run_cost = kChunkHeaderBytes + kRunCountBytes + num_runs * 4u;
        const std::size_t bit_cost = kChunkHeaderBytes + bitset_payload;

        ContainerKind best = ContainerKind::Bitset;
        std::size_t best_cost = bit_cost;
        if (run_cost <= best_cost) {
            best = ContainerKind::Run;
            best_cost = run_cost;
        }
        if (arr_cost <= best_cost) {
            best = ContainerKind::Array;
        }

        if (best == c.kind) {
            if (c.kind == ContainerKind::Bitset) {
                rebuild_fsm_and_card(c);
            }
            return;
        }
        if (c.kind == ContainerKind::Array) {
            if (best == ContainerKind::Run) array_to_runs(c);
            else array_to_bitset(c);
        } else if (c.kind == ContainerKind::Run) {
            if (best == ContainerKind::Array) runs_to_array(c);
            else runs_to_bitset(c);
        } else {
            if (best == ContainerKind::Array) bitset_to_array(c);
            else bitset_to_runs(c);
        }
    }

    static bool chunk_contains(const Chunk& c, uint16_t low) noexcept {
        if (c.kind == ContainerKind::Array) {
            return std::binary_search(c.arr.begin(), c.arr.end(), low);
        }
        if (c.kind == ContainerKind::Bitset) {
            const std::size_t w = low >> 6U;
            if (w >= c.bits.size()) return false;
            const uint8_t st = get_fsm_state(c, w / kFsmBlockWords);
            if (st == static_cast<uint8_t>(FsmBlockState::Empty)) return false;
            if (st == static_cast<uint8_t>(FsmBlockState::Full)) return true;
            return ((c.bits[w] >> (low & 63u)) & 1ULL) != 0ULL;
        }
        // Binary search runs by end_inclusive.
        std::size_t lo = 0;
        std::size_t hi = c.runs.size();
        while (lo < hi) {
            const std::size_t mid = lo + ((hi - lo) >> 1U);
            if (c.runs[mid].end_inclusive() < low) {
                lo = mid + 1u;
            } else {
                hi = mid;
            }
        }
        if (lo < c.runs.size() && c.runs[lo].start <= low && low <= c.runs[lo].end_inclusive()) {
            return true;
        }
        return false;
    }

    static uint32_t chunk_rank(const Chunk& c, uint16_t low) noexcept {
        if (c.kind == ContainerKind::Array) {
            auto it = std::upper_bound(c.arr.begin(), c.arr.end(), low);
            return static_cast<uint32_t>(it - c.arr.begin());
        }
        if (c.kind == ContainerKind::Run) {
            uint32_t total = 0u;
            for (const auto& r : c.runs) {
                if (r.start > low) break;
                const uint32_t end = r.end_inclusive();
                if (end <= low) {
                    total += r.length();
                } else {
                    total += (static_cast<uint32_t>(low) - r.start) + 1u;
                    break;
                }
            }
            return total;
        }
        // Bitset with 2-bit FSM block skip/full fast-path.
        const std::size_t target_w = low >> 6U;
        if (target_w >= c.bits.size()) return c.card;
        const std::size_t target_blk = target_w / kFsmBlockWords;
        uint32_t total = 0u;
        for (std::size_t b = 0; b < target_blk; ++b) {
            const uint8_t st = get_fsm_state(c, b);
            if (st == static_cast<uint8_t>(FsmBlockState::Empty)) continue;
            if (st == static_cast<uint8_t>(FsmBlockState::Full)) {
                total += 256u;
                continue;
            }
            const std::size_t w0 = b * kFsmBlockWords;
            for (std::size_t w = w0; w < w0 + kFsmBlockWords; ++w) {
                total += static_cast<uint32_t>(std::popcount(c.bits[w]));
            }
        }
        const std::size_t w0 = target_blk * kFsmBlockWords;
        for (std::size_t w = w0; w < target_w; ++w) {
            total += static_cast<uint32_t>(std::popcount(c.bits[w]));
        }
        const uint32_t bit = low & 63u;
        const uint64_t mask = (bit == 63u) ? ~0ULL : ((1ULL << (bit + 1u)) - 1ULL);
        total += static_cast<uint32_t>(std::popcount(c.bits[target_w] & mask));
        return total;
    }

    static bool chunk_select(const Chunk& c, uint32_t idx, uint16_t& out) noexcept {
        if (idx >= c.card) return false;
        if (c.kind == ContainerKind::Array) {
            out = c.arr[idx];
            return true;
        }
        if (c.kind == ContainerKind::Run) {
            for (const auto& r : c.runs) {
                const uint32_t len = r.length();
                if (idx < len) {
                    out = static_cast<uint16_t>(r.start + idx);
                    return true;
                }
                idx -= len;
            }
            return false;
        }
        // Bitset with 2-bit FSM block skipping.
        const std::size_t nwords = c.bits.size();
        const std::size_t nblocks = (nwords + kFsmBlockWords - 1u) / kFsmBlockWords;
        for (std::size_t b = 0; b < nblocks; ++b) {
            const uint8_t st = get_fsm_state(c, b);
            if (st == static_cast<uint8_t>(FsmBlockState::Empty)) continue;
            if (st == static_cast<uint8_t>(FsmBlockState::Full)) {
                if (idx < 256u) {
                    out = static_cast<uint16_t>((b * 256u) + idx);
                    return true;
                }
                idx -= 256u;
                continue;
            }
            const std::size_t w0 = b * kFsmBlockWords;
            const std::size_t w1 = std::min(w0 + kFsmBlockWords, nwords);
            for (std::size_t w = w0; w < w1; ++w) {
                const uint32_t pop = static_cast<uint32_t>(std::popcount(c.bits[w]));
                if (idx < pop) {
                    out = static_cast<uint16_t>((w << 6U) + select_bit64(c.bits[w], idx));
                    return true;
                }
                idx -= pop;
            }
        }
        return false;
    }

    static void chunk_append_all(const Chunk& c, uint32_t base, std::vector<uint32_t>& out) {
        if (c.kind == ContainerKind::Array) {
            for (uint16_t v : c.arr) out.push_back(base | v);
        } else if (c.kind == ContainerKind::Run) {
            for (const auto& r : c.runs) {
                const uint32_t end = r.end_inclusive();
                for (uint32_t v = r.start; v <= end; ++v) out.push_back(base | v);
            }
        } else {
            for (std::size_t w = 0; w < c.bits.size(); ++w) {
                uint64_t x = c.bits[w];
                while (x != 0ULL) {
                    const uint32_t tz = static_cast<uint32_t>(std::countr_zero(x));
                    out.push_back(base | static_cast<uint32_t>((w << 6U) + tz));
                    x &= (x - 1ULL);
                }
            }
        }
    }

    Chunk intersect_chunks(const Chunk& a, const Chunk& b) const {
        Chunk out;
        out.key = a.key;
        if (a.kind == ContainerKind::Bitset && b.kind == ContainerKind::Bitset) {
            const std::size_t nwords = std::min(a.bits.size(), b.bits.size());
            out.kind = ContainerKind::Bitset;
            out.bits.assign(chunk_bitset_words(a.key), 0ULL);
            const std::size_t nbytes = ((nwords + kFsmBlockWords - 1u) / kFsmBlockWords + 3u) / 4u;
            for (std::size_t byte_idx = 0; byte_idx < nbytes; ++byte_idx) {
                const uint8_t la = a.fsm[byte_idx];
                const uint8_t rb = b.fsm[byte_idx];
                if (kFsmByteLut[la].nonempty_mask == 0u ||
                    kFsmByteLut[rb].nonempty_mask == 0u) {
                    continue;
                }
                const uint8_t active = static_cast<uint8_t>(
                    kFsmByteLut[la].nonempty_mask & kFsmByteLut[rb].nonempty_mask);
                if (active == 0u) continue;
                for (std::size_t sub = 0; sub < 4u; ++sub) {
                    if ((active & (1u << sub)) == 0u) continue;
                    const std::size_t blk = byte_idx * 4u + sub;
                    const std::size_t w0 = blk * kFsmBlockWords;
                    if (w0 >= nwords) break;
                    const std::size_t w1 = std::min(w0 + kFsmBlockWords, nwords);
                    const uint8_t act = fsm_pair_action(
                        static_cast<uint8_t>((la >> (sub * 2u)) & 0x3u),
                        static_cast<uint8_t>((rb >> (sub * 2u)) & 0x3u));
                    if (act == 1u) {
                        for (std::size_t w = w0; w < w1; ++w) out.bits[w] = b.bits[w];
                    } else if (act == 2u) {
                        for (std::size_t w = w0; w < w1; ++w) out.bits[w] = a.bits[w];
                    } else if (act == 3u) {
                        for (std::size_t w = w0; w < w1; ++w) out.bits[w] = a.bits[w] & b.bits[w];
                    }
                }
            }
            rebuild_fsm_and_card(out);
            return out;
        }
        if (a.kind == ContainerKind::Array && b.kind == ContainerKind::Array) {
            out.kind = ContainerKind::Array;
            std::size_t i = 0, j = 0;
            while (i < a.arr.size() && j < b.arr.size()) {
                if (a.arr[i] < b.arr[j]) ++i;
                else if (b.arr[j] < a.arr[i]) ++j;
                else {
                    out.arr.push_back(a.arr[i]);
                    ++i;
                    ++j;
                }
            }
            out.card = static_cast<uint32_t>(out.arr.size());
            return out;
        }
        // Mixed pairs: drive from the smaller-cardinality Array if present, else Run intersection.
        if (a.kind == ContainerKind::Array) {
            out.kind = ContainerKind::Array;
            for (uint16_t v : a.arr) {
                if (chunk_contains(b, v)) out.arr.push_back(v);
            }
            out.card = static_cast<uint32_t>(out.arr.size());
            return out;
        }
        if (b.kind == ContainerKind::Array) {
            out.kind = ContainerKind::Array;
            for (uint16_t v : b.arr) {
                if (chunk_contains(a, v)) out.arr.push_back(v);
            }
            out.card = static_cast<uint32_t>(out.arr.size());
            return out;
        }
        if (a.kind == ContainerKind::Run && b.kind == ContainerKind::Run) {
            out.kind = ContainerKind::Run;
            std::size_t i = 0, j = 0;
            while (i < a.runs.size() && j < b.runs.size()) {
                const uint32_t lo = std::max(a.runs[i].start, b.runs[j].start);
                const uint32_t ae = a.runs[i].end_inclusive();
                const uint32_t be = b.runs[j].end_inclusive();
                const uint32_t hi = std::min(ae, be);
                if (lo <= hi) {
                    out.runs.push_back(RunPair{
                        static_cast<uint16_t>(lo),
                        static_cast<uint16_t>(hi - lo)});
                    out.card += (hi - lo) + 1u;
                }
                if (ae < be) ++i;
                else ++j;
            }
            return out;
        }
        // One Run + one Bitset.
        const Chunk& run_c = (a.kind == ContainerKind::Run) ? a : b;
        const Chunk& bit_c = (a.kind == ContainerKind::Run) ? b : a;
        out.kind = ContainerKind::Bitset;
        out.bits.assign(chunk_bitset_words(a.key), 0ULL);
        for (const auto& r : run_c.runs) {
            const uint32_t lo = r.start;
            const uint32_t hi = r.end_inclusive();
            const std::size_t w_lo = lo >> 6U;
            const std::size_t w_hi = std::min<std::size_t>(hi >> 6U, bit_c.bits.size() - 1u);
            const uint32_t b_lo = lo & 63u;
            const uint32_t b_hi = hi & 63u;
            if (w_lo == w_hi) {
                const uint64_t mask = (~0ULL << b_lo) & (~0ULL >> (63u - b_hi));
                out.bits[w_lo] |= (bit_c.bits[w_lo] & mask);
            } else {
                out.bits[w_lo] |= (bit_c.bits[w_lo] & (~0ULL << b_lo));
                for (std::size_t w = w_lo + 1u; w < w_hi; ++w) {
                    out.bits[w] |= bit_c.bits[w];
                }
                out.bits[w_hi] |= (bit_c.bits[w_hi] & (~0ULL >> (63u - b_hi)));
            }
        }
        rebuild_fsm_and_card(out);
        return out;
    }

    Chunk union_chunks(const Chunk& a, const Chunk& b) const {
        Chunk out;
        out.key = a.key;
        if (a.kind == ContainerKind::Array && b.kind == ContainerKind::Array) {
            std::vector<uint16_t> merged;
            merged.reserve(std::min(a.arr.size() + b.arr.size(), kArrayMaxCardinality + 1u));
            std::size_t i = 0, j = 0;
            while (i < a.arr.size() && j < b.arr.size()) {
                if (a.arr[i] < b.arr[j]) merged.push_back(a.arr[i++]);
                else if (b.arr[j] < a.arr[i]) merged.push_back(b.arr[j++]);
                else {
                    merged.push_back(a.arr[i++]);
                    ++j;
                }
            }
            while (i < a.arr.size()) merged.push_back(a.arr[i++]);
            while (j < b.arr.size()) merged.push_back(b.arr[j++]);
            out.card = static_cast<uint32_t>(merged.size());
            out.arr = std::move(merged);
            out.kind = ContainerKind::Array;
            if (out.arr.size() > kArrayMaxCardinality) {
                array_to_bitset(out);
            }
            return out;
        }
        // Build via bitset and let optimize() pick minimum-byte form.
        out.kind = ContainerKind::Bitset;
        out.bits.assign(chunk_bitset_words(a.key), 0ULL);
        auto or_into = [&](const Chunk& src) {
            if (src.kind == ContainerKind::Bitset) {
                const std::size_t n = std::min(out.bits.size(), src.bits.size());
                for (std::size_t w = 0; w < n; ++w) out.bits[w] |= src.bits[w];
            } else if (src.kind == ContainerKind::Array) {
                for (uint16_t v : src.arr) out.bits[v >> 6U] |= (1ULL << (v & 63u));
            } else {
                for (const auto& r : src.runs) set_bits_range(out.bits, r.start, r.end_inclusive());
            }
        };
        or_into(a);
        or_into(b);
        rebuild_fsm_and_card(out);
        return out;
    }

    Chunk andnot_chunks(const Chunk& a, const Chunk& b) const {
        Chunk out;
        out.key = a.key;
        if (a.kind == ContainerKind::Array) {
            out.kind = ContainerKind::Array;
            for (uint16_t v : a.arr) {
                if (!chunk_contains(b, v)) out.arr.push_back(v);
            }
            out.card = static_cast<uint32_t>(out.arr.size());
            return out;
        }
        out.kind = ContainerKind::Bitset;
        out.bits.assign(chunk_bitset_words(a.key), 0ULL);
        if (a.kind == ContainerKind::Bitset) {
            const std::size_t n = std::min(out.bits.size(), a.bits.size());
            for (std::size_t w = 0; w < n; ++w) out.bits[w] = a.bits[w];
        } else {
            for (const auto& r : a.runs) set_bits_range(out.bits, r.start, r.end_inclusive());
        }
        if (b.kind == ContainerKind::Bitset) {
            const std::size_t n = std::min(out.bits.size(), b.bits.size());
            for (std::size_t w = 0; w < n; ++w) out.bits[w] &= ~b.bits[w];
        } else if (b.kind == ContainerKind::Array) {
            for (uint16_t v : b.arr) out.bits[v >> 6U] &= ~(1ULL << (v & 63u));
        } else {
            for (const auto& r : b.runs) {
                const uint32_t end = r.end_inclusive();
                for (uint32_t v = r.start; v <= end; ++v) {
                    out.bits[v >> 6U] &= ~(1ULL << (v & 63u));
                }
            }
        }
        rebuild_fsm_and_card(out);
        return out;
    }

    static bool chunk_equals(const Chunk& a, const Chunk& b) noexcept {
        if (a.card != b.card) return false;
        if (a.kind == ContainerKind::Bitset && b.kind == ContainerKind::Bitset) {
            const std::size_t n = std::min(a.bits.size(), b.bits.size());
            for (std::size_t w = 0; w < n; ++w) {
                if (a.bits[w] != b.bits[w]) return false;
            }
            for (std::size_t w = n; w < a.bits.size(); ++w) {
                if (a.bits[w] != 0ULL) return false;
            }
            for (std::size_t w = n; w < b.bits.size(); ++w) {
                if (b.bits[w] != 0ULL) return false;
            }
            return true;
        }
        if (a.kind == ContainerKind::Array && b.kind == ContainerKind::Array) {
            return a.arr == b.arr;
        }
        if (a.kind == ContainerKind::Run && b.kind == ContainerKind::Run) {
            return a.runs == b.runs;
        }
        // Cross-container exact elementwise check via select/contains.
        if (a.kind == ContainerKind::Array) {
            for (uint16_t v : a.arr) {
                if (!chunk_contains(b, v)) return false;
            }
            return true;
        }
        if (b.kind == ContainerKind::Array) {
            for (uint16_t v : b.arr) {
                if (!chunk_contains(a, v)) return false;
            }
            return true;
        }
        // Run vs Bitset
        const Chunk& run_c = (a.kind == ContainerKind::Run) ? a : b;
        const Chunk& bit_c = (a.kind == ContainerKind::Run) ? b : a;
        for (const auto& r : run_c.runs) {
            const uint32_t end = r.end_inclusive();
            for (uint32_t v = r.start; v <= end; ++v) {
                if (!chunk_contains(bit_c, static_cast<uint16_t>(v))) return false;
            }
        }
        return true;
    }

    void intersect_impl(const TruncatedC2HybridRoaring& other,
                        TruncatedC2HybridRoaring& out) const {
        std::size_t i = 0, j = 0;
        while (i < chunks_.size() && j < other.chunks_.size()) {
            if (chunks_[i].key < other.chunks_[j].key) {
                ++i;
            } else if (other.chunks_[j].key < chunks_[i].key) {
                ++j;
            } else {
                if (chunks_[i].card != 0u && other.chunks_[j].card != 0u) {
                    Chunk res = intersect_chunks(chunks_[i], other.chunks_[j]);
                    if (res.card != 0u) {
                        out.chunks_.push_back(std::move(res));
                    }
                }
                ++i;
                ++j;
            }
        }
        out.optimize();
    }

    void union_impl(const TruncatedC2HybridRoaring& other,
                    TruncatedC2HybridRoaring& out) const {
        std::size_t i = 0, j = 0;
        while (i < chunks_.size() && j < other.chunks_.size()) {
            if (chunks_[i].key < other.chunks_[j].key) {
                if (chunks_[i].card != 0u) out.chunks_.push_back(chunks_[i]);
                ++i;
            } else if (other.chunks_[j].key < chunks_[i].key) {
                if (other.chunks_[j].card != 0u) out.chunks_.push_back(other.chunks_[j]);
                ++j;
            } else {
                Chunk res = union_chunks(chunks_[i], other.chunks_[j]);
                if (res.card != 0u) out.chunks_.push_back(std::move(res));
                ++i;
                ++j;
            }
        }
        while (i < chunks_.size()) {
            if (chunks_[i].card != 0u) out.chunks_.push_back(chunks_[i]);
            ++i;
        }
        while (j < other.chunks_.size()) {
            if (other.chunks_[j].card != 0u) out.chunks_.push_back(other.chunks_[j]);
            ++j;
        }
        out.optimize();
    }

    void andnot_impl(const TruncatedC2HybridRoaring& other,
                     TruncatedC2HybridRoaring& out) const {
        std::size_t i = 0, j = 0;
        while (i < chunks_.size() && j < other.chunks_.size()) {
            if (chunks_[i].key < other.chunks_[j].key) {
                if (chunks_[i].card != 0u) out.chunks_.push_back(chunks_[i]);
                ++i;
            } else if (other.chunks_[j].key < chunks_[i].key) {
                ++j;
            } else {
                if (chunks_[i].card != 0u) {
                    Chunk res = andnot_chunks(chunks_[i], other.chunks_[j]);
                    if (res.card != 0u) out.chunks_.push_back(std::move(res));
                }
                ++i;
                ++j;
            }
        }
        while (i < chunks_.size()) {
            if (chunks_[i].card != 0u) out.chunks_.push_back(chunks_[i]);
            ++i;
        }
        out.optimize();
    }

    uint32_t vocab_size_ = kDefaultVocabSize;
    bool flat_fallback_ = false;
    std::vector<Chunk> chunks_;
};

// ============================================================================
// 2. SieveGhostCache (N113-H246B)
// ============================================================================
//
// O(1) amortized eviction cache combining:
//   - Main queue:  exact SIEVE (NSDI'24) FIFO + roving `hand_` + 1-bit `visited`
//                  (hit ONLY sets `visited = 1` — 0% hit pointer mutation!)
//   - Small queue: 0.1C probation FIFO (borrows idle Main slots during warmup)
//   - Ghost ring:  key-only FIFO admission filter (default 1.0C capacity)
//
// Pre-allocated node pool with free-list stack => 0 node heap allocs/frees
// during steady-state eviction and 0 dangling pointers.

template <typename Key = uint64_t, typename Value = uint64_t>
class SieveGhostCache {
public:
    static constexpr uint32_t kNull = std::numeric_limits<uint32_t>::max();

    explicit SieveGhostCache(std::size_t capacity,
                             std::size_t ghost_capacity = 0,
                             std::size_t small_target_override = 0)
        : capacity_(capacity),
          ghost_capacity_(ghost_capacity == 0 ? capacity : ghost_capacity),
          small_target_(small_target_override > 0
                            ? std::min(small_target_override, capacity)
                            : (capacity == 0 ? 0 : std::max<std::size_t>(1, capacity / 10))),
          nodes_(capacity),
          free_stack_(capacity),
          ghost_ring_(ghost_capacity_) {
        for (std::size_t i = 0; i < capacity; ++i) {
            free_stack_[i] = static_cast<uint32_t>(capacity - 1u - i);
        }
        if (capacity > 0) {
            index_.reserve(capacity * 2u);
        }
        if (ghost_capacity_ > 0) {
            ghost_map_.reserve(ghost_capacity_ * 2u);
        }
    }

    std::size_t capacity() const noexcept { return capacity_; }
    std::size_t size() const noexcept { return main_size_ + small_size_; }
    std::size_t main_size() const noexcept { return main_size_; }
    std::size_t small_size() const noexcept { return small_size_; }
    std::size_t ghost_size() const noexcept { return ghost_count_; }
    std::size_t ghost_capacity() const noexcept { return ghost_capacity_; }
    std::size_t small_target() const noexcept { return small_target_; }

    uint64_t hits() const noexcept { return hits_; }
    uint64_t misses() const noexcept { return misses_; }
    uint64_t ghost_hits() const noexcept { return ghost_hits_; }
    uint64_t evictions() const noexcept { return evictions_; }
    uint64_t promotions() const noexcept { return promotions_; }
    uint64_t hit_pointer_mutations() const noexcept { return hit_ptr_mutations_; }

    bool contains(const Key& key) const noexcept {
        return index_.find(key) != index_.end();
    }

    // Read-only lookup (marks visited=1 on hit; 0 pointer mutations!).
    const Value* get(const Key& key) noexcept {
        auto it = index_.find(key);
        if (it == index_.end()) {
            ++misses_;
            return nullptr;
        }
        Node& n = nodes_[it->second];
        n.visited = 1u;
        ++hits_;
        return &n.value;
    }

    // Access helper that tracks hit/miss and inserts on miss (returns true on hit).
    bool access(const Key& key, const Value& value_on_miss = Value{}) {
        auto it = index_.find(key);
        if (it != index_.end()) {
            nodes_[it->second].visited = 1u;
            ++hits_;
            return true;
        }
        ++misses_;
        insert_miss(key, value_on_miss);
        return false;
    }

    // Insert or update key. Existing key only sets visited=1 and updates value.
    void put(const Key& key, const Value& value) {
        auto it = index_.find(key);
        if (it != index_.end()) {
            Node& n = nodes_[it->second];
            n.value = value;
            n.visited = 1u;
            return;
        }
        insert_miss(key, value);
    }

    // Structural invariant check (intended for tests/debug).
    bool debug_check_invariants() const noexcept {
        if (size() > capacity_) return false;
        if (index_.size() != size()) return false;
        if (ghost_map_.size() != ghost_count_) return false;
        if (ghost_count_ > ghost_capacity_) return false;
        if (free_stack_.size() + size() != capacity_) return false;

        std::size_t mcount = 0;
        uint32_t prev = kNull;
        bool hand_seen = (hand_ == kNull);
        for (uint32_t cur = main_head_; cur != kNull; cur = nodes_[cur].next) {
            if (cur >= capacity_) return false;
            const Node& n = nodes_[cur];
            if (!n.in_use || !n.in_main || n.prev != prev) return false;
            if (cur == hand_) hand_seen = true;
            prev = cur;
            ++mcount;
            if (mcount > capacity_) return false;
        }
        if (prev != main_tail_ || mcount != main_size_ || !hand_seen) return false;

        std::size_t scount = 0;
        prev = kNull;
        for (uint32_t cur = small_head_; cur != kNull; cur = nodes_[cur].next) {
            if (cur >= capacity_) return false;
            const Node& n = nodes_[cur];
            if (!n.in_use || n.in_main || n.prev != prev) return false;
            prev = cur;
            ++scount;
            if (scount > capacity_) return false;
        }
        return prev == small_tail_ && scount == small_size_;
    }

private:
    struct Node {
        Key key{};
        Value value{};
        uint32_t prev = kNull;
        uint32_t next = kNull;
        uint8_t visited = 0;
        uint8_t in_main = 0;
        uint8_t in_use = 0;
    };

    void insert_miss(const Key& key, const Value& value) {
        if (capacity_ == 0u) return;
        const bool in_ghost = consume_ghost(key);
        if (in_ghost) {
            ++ghost_hits_;
        }
        if (size() >= capacity_) {
            evict_one();
        }
        const uint32_t idx = free_stack_.back();
        free_stack_.pop_back();
        Node& n = nodes_[idx];
        n.key = key;
        n.value = value;
        n.visited = 0u;
        n.in_use = 1u;
        n.prev = kNull;
        n.next = kNull;
        index_[key] = idx;
        if (in_ghost) {
            push_main_head(idx);
        } else {
            push_small_head(idx);
        }
    }

    bool consume_ghost(const Key& key) noexcept {
        if (ghost_capacity_ == 0u) return false;
        auto it = ghost_map_.find(key);
        if (it == ghost_map_.end()) return false;
        ghost_map_.erase(it);
        --ghost_count_;
        return true;
    }

    void push_ghost(const Key& key) {
        if (ghost_capacity_ == 0u) return;
        if (ghost_map_.find(key) != ghost_map_.end()) return;
        // Drop oldest live/tombstone entries until there is room in ring buffer.
        while (ghost_count_ >= ghost_capacity_ || ghost_ring_size_ >= ghost_capacity_) {
            const GhostSlot oldest = ghost_ring_[ghost_head_];
            ghost_head_ = (ghost_head_ + 1u) % ghost_capacity_;
            --ghost_ring_size_;
            auto it = ghost_map_.find(oldest.key);
            if (it != ghost_map_.end() && it->second == oldest.gen) {
                ghost_map_.erase(it);
                --ghost_count_;
            }
        }
        const uint64_t gen = ++ghost_gen_;
        const std::size_t slot = (ghost_head_ + ghost_ring_size_) % ghost_capacity_;
        ghost_ring_[slot] = GhostSlot{key, gen};
        ++ghost_ring_size_;
        ghost_map_[key] = gen;
        ++ghost_count_;
    }

    void push_main_head(uint32_t idx) noexcept {
        Node& n = nodes_[idx];
        n.in_main = 1u;
        n.prev = kNull;
        n.next = main_head_;
        if (main_head_ != kNull) {
            nodes_[main_head_].prev = idx;
        } else {
            main_tail_ = idx;
        }
        main_head_ = idx;
        ++main_size_;
    }

    void unlink_main(uint32_t idx) noexcept {
        Node& n = nodes_[idx];
        if (n.prev != kNull) {
            nodes_[n.prev].next = n.next;
        } else {
            main_head_ = n.next;
        }
        if (n.next != kNull) {
            nodes_[n.next].prev = n.prev;
        } else {
            main_tail_ = n.prev;
        }
        n.prev = kNull;
        n.next = kNull;
        --main_size_;
    }

    void push_small_head(uint32_t idx) noexcept {
        Node& n = nodes_[idx];
        n.in_main = 0u;
        n.prev = kNull;
        n.next = small_head_;
        if (small_head_ != kNull) {
            nodes_[small_head_].prev = idx;
        } else {
            small_tail_ = idx;
        }
        small_head_ = idx;
        ++small_size_;
    }

    uint32_t pop_small_tail() noexcept {
        const uint32_t idx = small_tail_;
        Node& n = nodes_[idx];
        small_tail_ = n.prev;
        if (small_tail_ != kNull) {
            nodes_[small_tail_].next = kNull;
        } else {
            small_head_ = kNull;
        }
        n.prev = kNull;
        n.next = kNull;
        --small_size_;
        return idx;
    }

    void evict_one() {
        while (true) {
            if (small_size_ > small_target_ || main_size_ == 0u) {
                const uint32_t idx = pop_small_tail();
                Node& n = nodes_[idx];
                if (n.visited != 0u) {
                    n.visited = 0u;
                    push_main_head(idx);
                    ++promotions_;
                    continue;
                }
                const Key evicted_key = n.key;
                index_.erase(evicted_key);
                n.in_use = 0u;
                n.in_main = 0u;
                n.visited = 0u;
                free_stack_.push_back(idx);
                push_ghost(evicted_key);
                ++evictions_;
                return;
            }
            // Exact SIEVE roving hand over Main queue.
            uint32_t o = (hand_ != kNull) ? hand_ : main_tail_;
            while (nodes_[o].visited != 0u) {
                nodes_[o].visited = 0u;
                o = (nodes_[o].prev != kNull) ? nodes_[o].prev : main_tail_;
            }
            const uint32_t next_hand = (nodes_[o].prev != kNull) ? nodes_[o].prev : kNull;
            unlink_main(o);
            hand_ = (main_size_ == 0u) ? kNull : next_hand;
            Node& n = nodes_[o];
            index_.erase(n.key);
            n.in_use = 0u;
            n.in_main = 0u;
            n.visited = 0u;
            free_stack_.push_back(o);
            ++evictions_;
            return;
        }
    }

    std::size_t capacity_ = 0;
    std::size_t ghost_capacity_ = 0;
    std::size_t small_target_ = 0;

    std::vector<Node> nodes_;
    std::vector<uint32_t> free_stack_;
    std::unordered_map<Key, uint32_t> index_;

    uint32_t main_head_ = kNull;
    uint32_t main_tail_ = kNull;
    uint32_t hand_ = kNull;
    std::size_t main_size_ = 0;

    uint32_t small_head_ = kNull;
    uint32_t small_tail_ = kNull;
    std::size_t small_size_ = 0;

    struct GhostSlot {
        Key key{};
        uint64_t gen = 0;
    };

    std::vector<GhostSlot> ghost_ring_;
    std::size_t ghost_head_ = 0;
    std::size_t ghost_ring_size_ = 0;
    std::size_t ghost_count_ = 0;
    uint64_t ghost_gen_ = 0;
    std::unordered_map<Key, uint64_t> ghost_map_;

    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
    uint64_t ghost_hits_ = 0;
    uint64_t evictions_ = 0;
    uint64_t promotions_ = 0;
    uint64_t hit_ptr_mutations_ = 0;
};

// ============================================================================
// 3. AnchorHashRouter (N114-H274A)
// ============================================================================
//
// Exact AnchorHash (Mendelson et al., IEEE/ACM ToN):
//   - Dynamic shard/slot/GPU-bank removal & LIFO restoration
//   - 100% minimal disruption (removing b moves ONLY keys mapped to b)
//   - O(1 + log(A/W)) expected lookup probe count
//   - Compact <= 4 KiB L1D-resident working set for MaxAnchors = 256
//     (sizeof(AnchorHashRouter<256>) == 2,568 B <= 4,096 B!)

template <std::size_t MaxAnchors = 256>
class AnchorHashRouter {
public:
    static_assert(MaxAnchors >= 2 && MaxAnchors <= 65535,
                  "MaxAnchors must be in [2, 65535]");

    explicit AnchorHashRouter(uint16_t working = static_cast<uint16_t>(MaxAnchors),
                              uint16_t anchor_cap = static_cast<uint16_t>(MaxAnchors)) noexcept {
        reset(working, anchor_cap);
    }

    bool reset(uint16_t working, uint16_t anchor_cap = static_cast<uint16_t>(MaxAnchors)) noexcept {
        if (anchor_cap == 0u || anchor_cap > MaxAnchors || working == 0u || working > anchor_cap) {
            return false;
        }
        a_cap_ = anchor_cap;
        n_working_ = anchor_cap;
        r_top_ = 0u;
        for (uint16_t i = 0; i < anchor_cap; ++i) {
            a_[i] = 0u;
            w_[i] = i;
            l_[i] = i;
            k_[i] = i;
            r_[i] = 0u;
        }
        for (uint16_t b = anchor_cap; b > working; --b) {
            remove_bucket(static_cast<uint16_t>(b - 1u));
        }
        return true;
    }

    uint16_t anchor_capacity() const noexcept { return a_cap_; }
    uint16_t working_count() const noexcept { return n_working_; }
    uint16_t removed_count() const noexcept { return r_top_; }

    bool is_working(uint16_t bucket) const noexcept {
        return bucket < a_cap_ && a_[bucket] == 0u;
    }

    static constexpr std::size_t state_bytes() noexcept {
        return sizeof(AnchorHashRouter<MaxAnchors>);
    }

    // Remove an active bucket b. Returns false if invalid or would leave 0 working shards.
    bool remove_bucket(uint16_t b) noexcept {
        if (b >= a_cap_ || a_[b] != 0u || n_working_ <= 1u) return false;
        r_[r_top_++] = b;
        --n_working_;
        a_[b] = n_working_;
        const uint16_t moved = w_[n_working_];
        w_[l_[b]] = moved;
        l_[moved] = l_[b];
        k_[b] = moved;
        return true;
    }

    // LIFO restore of the most recently removed bucket.
    // Returns true on success and stores restored bucket ID in *restored_out if non-null.
    bool add_bucket(uint16_t* restored_out = nullptr) noexcept {
        if (r_top_ == 0u) return false;
        const uint16_t b = r_[--r_top_];
        a_[b] = 0u;
        l_[w_[n_working_]] = n_working_;
        w_[l_[b]] = b;
        k_[b] = b;
        ++n_working_;
        if (restored_out != nullptr) *restored_out = b;
        return true;
    }

    // Consistent lookup mapping arbitrary 64-bit key to a working bucket ID in [0, a_cap_).
    uint16_t get_bucket(uint64_t key, uint32_t* probes_out = nullptr) const noexcept {
        uint32_t probes = 1u;
        uint16_t b = static_cast<uint16_t>(splitmix64_mix(key) % a_cap_);
        while (a_[b] > 0u) {
            ++probes;
            uint16_t h = static_cast<uint16_t>(
                splitmix64_mix(key ^ (static_cast<uint64_t>(b) * 0xD6E8FEB86659FD93ULL + 1ULL))
                % a_[b]);
            while (a_[h] >= a_[b]) {
                h = k_[h];
            }
            b = h;
        }
        if (probes_out != nullptr) *probes_out = probes;
        return b;
    }

private:
    std::array<uint16_t, MaxAnchors> a_{};
    std::array<uint16_t, MaxAnchors> w_{};
    std::array<uint16_t, MaxAnchors> l_{};
    std::array<uint16_t, MaxAnchors> k_{};
    std::array<uint16_t, MaxAnchors> r_{};
    uint16_t a_cap_ = static_cast<uint16_t>(MaxAnchors);
    uint16_t n_working_ = static_cast<uint16_t>(MaxAnchors);
    uint16_t r_top_ = 0u;
};

static_assert(sizeof(AnchorHashRouter<256>) <= 4096u,
              "AnchorHashRouter<256> must fit inside 4 KiB L1D budget");

// ============================================================================
// 4. SeqlockFenwickTree (N114-H274C)
// ============================================================================
//
// Fixed-size uint64_t Fenwick Binary Indexed Tree (default N = 14,336 = 28x512
// => 14,336 * 8 = 114,688 B = 112.0 KiB exact) paired with a single-writer /
// wait-free-reader acquire/release Seqlock.
//
// Uses std::atomic<uint64_t> with memory_order_relaxed inside Boehm-verified
// Seqlock acquire/release fences => strictly zero data races under C++20,
// zero torn reads, zero reader-caused MESI invalidations.

template <std::size_t N = 14336>
class SeqlockFenwickTree {
public:
    static_assert(N > 0, "Fenwick tree size must be positive");
    static_assert(sizeof(std::atomic<uint64_t>) == sizeof(uint64_t),
                  "std::atomic<uint64_t> must have zero size overhead");
    static_assert(std::atomic<uint64_t>::is_always_lock_free,
                  "std::atomic<uint64_t> must be lock-free");

    static constexpr std::size_t kSize = N;
    static constexpr std::size_t kTreeBytes = N * sizeof(uint64_t);

    struct Update {
        std::size_t index = 0;
        uint64_t delta = 0;
    };

    struct Snapshot {
        uint64_t prefix = 0;
        uint64_t total = 0;
        uint64_t seq = 0;
        uint64_t retries = 0;
    };

    SeqlockFenwickTree() noexcept {
        for (std::size_t i = 0; i < N; ++i) {
            bit_[i].store(0ULL, std::memory_order_relaxed);
        }
    }

    static constexpr std::size_t size() noexcept { return N; }
    static constexpr std::size_t tree_bytes() noexcept { return kTreeBytes; }

    uint64_t sequence() const noexcept {
        return seq_.load(std::memory_order_acquire);
    }

    // Single-writer O(log N) additive update at 0-based index `idx`.
    bool add(std::size_t idx, uint64_t delta) noexcept {
        if (idx >= N) return false;
        const uint64_t s0 = seq_.load(std::memory_order_relaxed);
        seq_.store(s0 + 1ULL, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_release);
        add_unlocked(idx, delta);
        seq_.store(s0 + 2ULL, std::memory_order_release);
        return true;
    }

    // Fail-closed signed wrapper rejecting negative deltas (monotone weights).
    bool add_checked(std::size_t idx, int64_t delta) noexcept {
        if (delta < 0) return false;
        return add(idx, static_cast<uint64_t>(delta));
    }

    // Single-writer batched update inside one Seqlock epoch.
    std::size_t batch_add(const Update* updates, std::size_t count) noexcept {
        if (updates == nullptr || count == 0u) return 0u;
        const uint64_t s0 = seq_.load(std::memory_order_relaxed);
        seq_.store(s0 + 1ULL, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_release);
        std::size_t applied = 0u;
        for (std::size_t i = 0; i < count; ++i) {
            if (updates[i].index < N) {
                add_unlocked(updates[i].index, updates[i].delta);
                ++applied;
            }
        }
        seq_.store(s0 + 2ULL, std::memory_order_release);
        return applied;
    }

    void reset() noexcept {
        const uint64_t s0 = seq_.load(std::memory_order_relaxed);
        seq_.store(s0 + 1ULL, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_release);
        for (std::size_t i = 0; i < N; ++i) {
            bit_[i].store(0ULL, std::memory_order_relaxed);
        }
        seq_.store(s0 + 2ULL, std::memory_order_release);
    }

    // Lock-free consistent inclusive prefix sum [0..idx].
    uint64_t prefix_sum(std::size_t idx, uint64_t* retries_out = nullptr) const noexcept {
        if (idx >= N) idx = N - 1u;
        uint64_t retries = 0u;
        while (true) {
            const uint64_t s1 = seq_.load(std::memory_order_acquire);
            if ((s1 & 1ULL) != 0ULL) {
                ++retries;
                continue;
            }
            const uint64_t res = prefix_sum_unlocked(idx);
            std::atomic_thread_fence(std::memory_order_acquire);
            const uint64_t s2 = seq_.load(std::memory_order_relaxed);
            if (s1 == s2) {
                if (retries_out != nullptr) *retries_out = retries;
                return res;
            }
            ++retries;
        }
    }

    uint64_t total_sum(uint64_t* retries_out = nullptr) const noexcept {
        return prefix_sum(N - 1u, retries_out);
    }

    // Lock-free consistent inclusive range sum [lo..hi] within ONE Seqlock epoch.
    uint64_t range_sum(std::size_t lo, std::size_t hi,
                       uint64_t* retries_out = nullptr) const noexcept {
        if (lo >= N || lo > hi) return 0ULL;
        if (hi >= N) hi = N - 1u;
        uint64_t retries = 0u;
        while (true) {
            const uint64_t s1 = seq_.load(std::memory_order_acquire);
            if ((s1 & 1ULL) != 0ULL) {
                ++retries;
                continue;
            }
            const uint64_t upper = prefix_sum_unlocked(hi);
            const uint64_t lower = (lo == 0u) ? 0ULL : prefix_sum_unlocked(lo - 1u);
            std::atomic_thread_fence(std::memory_order_acquire);
            const uint64_t s2 = seq_.load(std::memory_order_relaxed);
            if (s1 == s2) {
                if (retries_out != nullptr) *retries_out = retries;
                return upper - lower;
            }
            ++retries;
        }
    }

    // O(log N) binary lifting: smallest 0-based index `idx` such that
    // prefix_sum(idx) >= target, or N if total_sum() < target.
    std::size_t lower_bound(uint64_t target, uint64_t* retries_out = nullptr) const noexcept {
        uint64_t retries = 0u;
        while (true) {
            const uint64_t s1 = seq_.load(std::memory_order_acquire);
            if ((s1 & 1ULL) != 0ULL) {
                ++retries;
                continue;
            }
            const std::size_t idx = lower_bound_unlocked(target);
            std::atomic_thread_fence(std::memory_order_acquire);
            const uint64_t s2 = seq_.load(std::memory_order_relaxed);
            if (s1 == s2) {
                if (retries_out != nullptr) *retries_out = retries;
                return idx;
            }
            ++retries;
        }
    }

    // Atomic snapshot of (prefix_sum(idx), total_sum(), seq, retries).
    Snapshot read_snapshot(std::size_t idx) const noexcept {
        if (idx >= N) idx = N - 1u;
        uint64_t retries = 0u;
        while (true) {
            const uint64_t s1 = seq_.load(std::memory_order_acquire);
            if ((s1 & 1ULL) != 0ULL) {
                ++retries;
                continue;
            }
            const uint64_t p = prefix_sum_unlocked(idx);
            const uint64_t t = prefix_sum_unlocked(N - 1u);
            std::atomic_thread_fence(std::memory_order_acquire);
            const uint64_t s2 = seq_.load(std::memory_order_relaxed);
            if (s1 == s2) {
                return Snapshot{p, t, s1, retries};
            }
            ++retries;
        }
    }

private:
    void add_unlocked(std::size_t idx, uint64_t delta) noexcept {
        for (std::size_t i = idx + 1u; i <= N; i += (i & (~i + 1u))) {
            const uint64_t prev = bit_[i - 1u].load(std::memory_order_relaxed);
            bit_[i - 1u].store(prev + delta, std::memory_order_relaxed);
        }
    }

    uint64_t prefix_sum_unlocked(std::size_t idx) const noexcept {
        uint64_t sum = 0ULL;
        for (std::size_t i = idx + 1u; i > 0u; i -= (i & (~i + 1u))) {
            sum += bit_[i - 1u].load(std::memory_order_relaxed);
        }
        return sum;
    }

    std::size_t lower_bound_unlocked(uint64_t target) const noexcept {
        std::size_t pos = 0u;
        uint64_t acc = 0ULL;
        std::size_t step = 1u;
        while ((step << 1U) <= N) {
            step <<= 1U;
        }
        for (; step > 0u; step >>= 1U) {
            const std::size_t next = pos + step;
            if (next <= N) {
                const uint64_t v = bit_[next - 1u].load(std::memory_order_relaxed);
                if (acc < target && v < (target - acc)) {
                    acc += v;
                    pos = next;
                }
            }
        }
        return pos;
    }

    alignas(64) std::atomic<uint64_t> seq_{0ULL};
    alignas(64) std::array<std::atomic<uint64_t>, N> bit_{};
};

}  // namespace w153c
}  // namespace nemochonk
}  // namespace hf
