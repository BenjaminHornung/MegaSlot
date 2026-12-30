#pragma once

// ============================================================================
// Wave-96 T4: 16-Thread Parallel Chunked Flat-Table Tekken BPE Encoder
//
// Strictly gated by NEFON_TEKKEN_PARALLEL_ENCODE=1 (default "0") and input
// length >= 65,536 bytes. Produces 100.000% BIT-IDENTICAL token IDs to the
// single-threaded TekkenTokenizer::encode() by splitting strictly on proven
// pre-tokenizer regex-invariant ASCII boundaries (never inside UTF-8 sequences
// or pre-tokenized words/runs), and accelerating BPE pair lookups with a
// contiguous open-addressed FlatByteRankTable (0 per-merge std::string allocs!).
// ============================================================================

#ifndef PCRE2_CODE_UNIT_WIDTH
#define PCRE2_CODE_UNIT_WIDTH 8
#endif
#include <pcre2.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <queue>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace hf {
namespace nemochonk {
namespace tekken_parallel {

inline constexpr size_t kDefaultMinParallelBytes = 65536u;
inline constexpr size_t kDefaultMaxThreads       = 16u;

inline constexpr const char* kVerifiedTekkenPatternDefault =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+"
    "|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*"
    "|\\p{N}"
    "| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*"
    "|\\s*[\\r\\n]+"
    "|\\s+(?!\\S)"
    "|\\s+";

inline constexpr const char* kVerifiedTekkenPatternV15 =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+"
    "|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*"
    "|\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))"
    "|\\p{N}{1,2}"
    "| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*"
    "|\\s*[\\r\\n]+"
    "|\\s+(?!\\S)"
    "|\\s+";

inline bool is_verified_tekken_pattern(std::string_view pat) noexcept {
    return pat == kVerifiedTekkenPatternDefault || pat == kVerifiedTekkenPatternV15;
}

inline bool is_ascii_alpha(unsigned char c) noexcept {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

inline bool is_ascii_alnum(unsigned char c) noexcept {
    return is_ascii_alpha(c) || (c >= '0' && c <= '9');
}

inline uint64_t hash_bytes_fnv1a64(const char* data, size_t len) noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(static_cast<unsigned char>(data[i]));
        h *= 1099511628211ULL;
    }
    // Mix high/low bits for clean open-addressed power-of-2 probing.
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;
    return h;
}

inline size_t find_invalid_utf8_span_local(std::string_view s) noexcept {
    const auto* p = reinterpret_cast<const unsigned char*>(s.data());
    const size_t n = s.size();
    size_t i = 0;
    while (i < n) {
        const unsigned char b0 = p[i];
        if (b0 < 0x80u) {
            ++i;
            continue;
        }
        if (b0 >= 0xC2u && b0 <= 0xDFu) {
            if (i + 1 >= n || (p[i + 1] & 0xC0u) != 0x80u) return i;
            i += 2;
        } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
            if (i + 2 >= n) return i;
            const unsigned char b1 = p[i + 1], b2 = p[i + 2];
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) return i;
            if (b0 == 0xE0u && b1 < 0xA0u) return i;
            if (b0 == 0xEDu && b1 >= 0xA0u) return i;
            i += 3;
        } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
            if (i + 3 >= n) return i;
            const unsigned char b1 = p[i + 1], b2 = p[i + 2], b3 = p[i + 3];
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) return i;
            if (b0 == 0xF0u && b1 < 0x90u) return i;
            if (b0 == 0xF4u && b1 > 0x8Fu) return i;
            i += 4;
        } else {
            return i;
        }
    }
    return n;
}

// Contiguous open-addressed hash table mapping raw token byte slices -> token ID (rank).
// Eliminates per-pair std::string heap allocations inside BPE merge loops.
class FlatByteRankTable {
public:
    static constexpr int64_t kNotFound = -1;

    FlatByteRankTable() = default;

    template <typename MapT>
    void build_from_encoder_map(const MapT& encoder) {
        arena_.clear();
        slots_.clear();
        mask_ = 0u;
        size_ = 0u;
        if (encoder.empty()) return;

        size_t total_bytes = 0u;
        for (const auto& [k, v] : encoder) {
            (void)v;
            total_bytes += k.size();
        }
        arena_.reserve(total_bytes);

        size_t cap = 16u;
        while (cap < encoder.size() * 2u) {
            cap <<= 1;
        }
        slots_.assign(cap, Slot{});
        mask_ = cap - 1u;

        for (const auto& [k, v] : encoder) {
            if (k.size() > std::numeric_limits<uint32_t>::max()) continue;
            if (arena_.size() > std::numeric_limits<uint32_t>::max()) break;
            const uint32_t off = static_cast<uint32_t>(arena_.size());
            const uint32_t len = static_cast<uint32_t>(k.size());
            if (len > 0u) {
                arena_.insert(arena_.end(), k.data(), k.data() + len);
            }
            const uint64_t h = hash_bytes_fnv1a64(k.data(), k.size());
            size_t idx = static_cast<size_t>(h) & mask_;
            while (slots_[idx].rank != kNotFound) {
                idx = (idx + 1u) & mask_;
            }
            slots_[idx] = Slot{h, v, off, len};
            ++size_;
        }
    }

    bool empty() const noexcept { return size_ == 0u; }
    size_t size() const noexcept { return size_; }

    int64_t lookup(const char* ptr, size_t len) const noexcept {
        if (mask_ == 0u && slots_.empty()) return kNotFound;
        const uint64_t h = hash_bytes_fnv1a64(ptr, len);
        size_t idx = static_cast<size_t>(h) & mask_;
        while (true) {
            const Slot& s = slots_[idx];
            if (s.rank == kNotFound) return kNotFound;
            if (s.hash == h && s.len == len &&
                (len == 0u || std::memcmp(arena_.data() + s.off, ptr, len) == 0)) {
                return s.rank;
            }
            idx = (idx + 1u) & mask_;
        }
    }

private:
    struct Slot {
        uint64_t hash = 0ULL;
        int64_t  rank = kNotFound;
        uint32_t off  = 0u;
        uint32_t len  = 0u;
    };

    std::vector<char> arena_;
    std::vector<Slot> slots_;
    size_t mask_ = 0u;
    size_t size_ = 0u;
};

// Proven regex-invariant split predicate for both default and v15 Tekken patterns:
//   Rule A: s[p-1] == '\n' && is_ascii_alnum(s[p])
//     - Previous match (\s*[\r\n]+ or ?[^\s\p{L}\p{N}]+[\r\n/]*) ends at '\n' greedily.
//     - Next match starts at ASCII alnum; no leading [^\r\n\p{L}\p{N}]? can consume '\n'.
//   Rule B: is_ascii_alpha(s[p-1]) && s[p] < 0x80 && !is_ascii_alnum(s[p])
//     - Any word match ending at ASCII letter stops before an ASCII non-letter/non-digit
//       (and ASCII bytes are never Unicode combining marks \p{M}).
// Both rules strictly split between ASCII bytes (< 0x80), so they never cut inside a
// UTF-8 codepoint or alter find_invalid_utf8_span boundaries.
inline bool is_safe_tekken_boundary(std::string_view s, size_t p) noexcept {
    if (p == 0u || p >= s.size()) return false;
    const unsigned char prev = static_cast<unsigned char>(s[p - 1u]);
    const unsigned char curr = static_cast<unsigned char>(s[p]);
    if (prev == '\n' && is_ascii_alnum(curr)) return true;
    if (is_ascii_alpha(prev) && curr < 0x80u && !is_ascii_alnum(curr)) return true;
    return false;
}

// Find a safe split offset in (min_pos, max_pos), preferring Rule A (newline->alnum)
// closest to target, falling back to Rule B (alpha->non-alnum ASCII). Returns 0 if none.
inline size_t find_safe_tekken_split(
    std::string_view s,
    size_t target,
    size_t min_pos,
    size_t max_pos) noexcept
{
    const size_t lo = std::max<size_t>(1u, min_pos + 1u);
    const size_t hi = std::min(s.size(), max_pos);
    if (lo >= hi) return 0u;
    const size_t t = std::clamp(target, lo, hi - 1u);
    const size_t max_dist = std::max(t - lo, (hi - 1u) - t);

    // Pass 1: prefer clean newline -> ASCII alnum boundaries.
    for (size_t d = 0; d <= max_dist; ++d) {
        if (d <= t - lo) {
            const size_t p = t - d;
            if (static_cast<unsigned char>(s[p - 1u]) == '\n' &&
                is_ascii_alnum(static_cast<unsigned char>(s[p]))) {
                return p;
            }
        }
        if (d > 0u && d <= (hi - 1u) - t) {
            const size_t p = t + d;
            if (static_cast<unsigned char>(s[p - 1u]) == '\n' &&
                is_ascii_alnum(static_cast<unsigned char>(s[p]))) {
                return p;
            }
        }
    }
    // Pass 2: accept ASCII alpha -> non-alnum ASCII (covers minified JSON & single-line text).
    for (size_t d = 0; d <= max_dist; ++d) {
        if (d <= t - lo) {
            const size_t p = t - d;
            if (is_safe_tekken_boundary(s, p)) return p;
        }
        if (d > 0u && d <= (hi - 1u) - t) {
            const size_t p = t + d;
            if (is_safe_tekken_boundary(s, p)) return p;
        }
    }
    return 0u;
}

inline std::vector<std::pair<size_t, size_t>> plan_safe_chunks(
    std::string_view text,
    size_t max_threads,
    size_t min_bytes)
{
    std::vector<std::pair<size_t, size_t>> chunks;
    if (text.empty()) return chunks;
    const size_t n_thr = std::clamp<size_t>(max_threads, 1u, kDefaultMaxThreads);
    if (n_thr <= 1u || text.size() < min_bytes) {
        chunks.emplace_back(0u, text.size());
        return chunks;
    }
    const size_t desired = std::min(n_thr, std::max<size_t>(1u, text.size() / (min_bytes / 2u)));
    if (desired <= 1u) {
        chunks.emplace_back(0u, text.size());
        return chunks;
    }
    size_t prev = 0u;
    for (size_t i = 1u; i < desired; ++i) {
        const size_t target = (text.size() * i) / desired;
        const size_t next_bound = (text.size() * (i + 1u)) / desired;
        const size_t split = find_safe_tekken_split(text, target, prev, next_bound);
        if (split > prev && split < text.size()) {
            chunks.emplace_back(prev, split);
            prev = split;
        }
    }
    chunks.emplace_back(prev, text.size());
    return chunks;
}

// Flat-table BPE piece encoder with exact same merge order and tie-breaking as
// TekkenTokenizer::bpe_encode_piece(), zero std::string allocations.
inline void bpe_encode_piece_flat(
    const FlatByteRankTable& table,
    std::string_view piece,
    std::vector<int64_t>& out)
{
    if (piece.empty()) return;

    const int64_t full = table.lookup(piece.data(), piece.size());
    if (full != FlatByteRankTable::kNotFound) {
        out.push_back(full);
        return;
    }

    constexpr int64_t kInfRank = std::numeric_limits<int64_t>::max();
    const size_t n = piece.size();
    const char* base = piece.data();

    if (n > 128u) {
        struct Node {
            size_t  start;
            size_t  end;
            int32_t prev;
            int32_t next;
            int64_t rank;
            bool    alive;
        };
        std::vector<Node> nodes(n);
        for (size_t i = 0; i < n; ++i) {
            nodes[i] = {i, i + 1u, static_cast<int32_t>(i) - 1,
                        (i + 1u < n) ? static_cast<int32_t>(i + 1u) : -1, kInfRank, true};
        }
        auto pair_rank_idx = [&](int32_t idx) noexcept -> int64_t {
            if (idx < 0 || !nodes[static_cast<size_t>(idx)].alive) return kInfRank;
            const int32_t nx = nodes[static_cast<size_t>(idx)].next;
            if (nx < 0 || !nodes[static_cast<size_t>(nx)].alive) return kInfRank;
            const int64_t r = table.lookup(
                base + nodes[static_cast<size_t>(idx)].start,
                nodes[static_cast<size_t>(nx)].end - nodes[static_cast<size_t>(idx)].start);
            return (r != FlatByteRankTable::kNotFound) ? r : kInfRank;
        };
        struct HeapItem {
            int64_t rank;
            int32_t idx;
            bool operator>(const HeapItem& o) const noexcept {
                return (rank != o.rank) ? (rank > o.rank) : (idx > o.idx);
            }
        };
        std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> pq;
        for (size_t i = 0; i + 1u < n; ++i) {
            const int64_t r = pair_rank_idx(static_cast<int32_t>(i));
            nodes[i].rank = r;
            if (r != kInfRank) pq.push({r, static_cast<int32_t>(i)});
        }
        while (!pq.empty()) {
            const auto [r, idx] = pq.top();
            pq.pop();
            if (!nodes[static_cast<size_t>(idx)].alive || nodes[static_cast<size_t>(idx)].rank != r) continue;
            const int32_t nx = nodes[static_cast<size_t>(idx)].next;
            if (nx < 0 || !nodes[static_cast<size_t>(nx)].alive) continue;

            nodes[static_cast<size_t>(idx)].end = nodes[static_cast<size_t>(nx)].end;
            nodes[static_cast<size_t>(nx)].alive = false;
            const int32_t nnx = nodes[static_cast<size_t>(nx)].next;
            nodes[static_cast<size_t>(idx)].next = nnx;
            if (nnx >= 0) nodes[static_cast<size_t>(nnx)].prev = idx;

            const int32_t pv = nodes[static_cast<size_t>(idx)].prev;
            if (pv >= 0 && nodes[static_cast<size_t>(pv)].alive) {
                const int64_t pr = pair_rank_idx(pv);
                nodes[static_cast<size_t>(pv)].rank = pr;
                if (pr != kInfRank) pq.push({pr, pv});
            }
            const int64_t nr = pair_rank_idx(idx);
            nodes[static_cast<size_t>(idx)].rank = nr;
            if (nr != kInfRank) pq.push({nr, idx});
        }
        for (int32_t cur = 0; cur >= 0; cur = nodes[static_cast<size_t>(cur)].next) {
            const int64_t id = table.lookup(
                base + nodes[static_cast<size_t>(cur)].start,
                nodes[static_cast<size_t>(cur)].end - nodes[static_cast<size_t>(cur)].start);
            if (id != FlatByteRankTable::kNotFound) out.push_back(id);
        }
        return;
    }

    // Stack-allocated array for normal pieces (n <= 128 => n+1 <= 129): 0 heap allocations.
    struct Part { size_t start; int64_t rank; };
    std::array<Part, 129> parts{};
    size_t parts_sz = n + 1u;
    for (size_t i = 0; i <= n; ++i) {
        parts[i] = {i, kInfRank};
    }

    auto pair_rank = [&](size_t idx) noexcept -> int64_t {
        if (idx + 2u >= parts_sz) return kInfRank;
        const int64_t r = table.lookup(base + parts[idx].start, parts[idx + 2u].start - parts[idx].start);
        return (r != FlatByteRankTable::kNotFound) ? r : kInfRank;
    };

    for (size_t i = 0; i + 2u < parts_sz; ++i) {
        parts[i].rank = pair_rank(i);
    }

    while (parts_sz > 2u) {
        int64_t best_rank = kInfRank;
        size_t best_idx = 0u;
        for (size_t i = 0; i + 2u < parts_sz; ++i) {
            if (parts[i].rank < best_rank) {
                best_rank = parts[i].rank;
                best_idx = i;
            }
        }
        if (best_rank == kInfRank) break;

        for (size_t i = best_idx + 1u; i + 1u < parts_sz; ++i) {
            parts[i] = parts[i + 1u];
        }
        --parts_sz;
        if (best_idx > 0u) parts[best_idx - 1u].rank = pair_rank(best_idx - 1u);
        parts[best_idx].rank = pair_rank(best_idx);
    }

    for (size_t i = 0; i + 1u < parts_sz; ++i) {
        const int64_t id = table.lookup(base + parts[i].start, parts[i + 1u].start - parts[i].start);
        if (id != FlatByteRankTable::kNotFound) out.push_back(id);
    }
}

inline void encode_ordinary_flat_single(
    const FlatByteRankTable& table,
    pcre2_code_8* regex,
    bool regex_jit,
    std::string_view text,
    std::vector<int64_t>& out)
{
    if (text.empty()) return;
    out.reserve(out.size() + text.size() / 3u + 16u);
    pcre2_match_data_8* md = pcre2_match_data_create_from_pattern_8(regex, nullptr);
    size_t span_pos = 0u;
    while (span_pos < text.size()) {
        const std::string_view rem = text.substr(span_pos);
        const size_t valid_len = find_invalid_utf8_span_local(rem);
        if (valid_len > 0u) {
            const std::string_view span = rem.substr(0u, valid_len);
            const PCRE2_SPTR8 subj = reinterpret_cast<PCRE2_SPTR8>(span.data());
            const PCRE2_SIZE len = span.size();
            PCRE2_SIZE offset = 0u;
            while (offset < len) {
                const int rc = regex_jit
                    ? pcre2_jit_match_8(regex, subj, len, offset, PCRE2_NO_UTF_CHECK, md, nullptr)
                    : pcre2_match_8(regex, subj, len, offset, PCRE2_NO_UTF_CHECK, md, nullptr);
                if (rc < 0) {
                    bpe_encode_piece_flat(table, span.substr(offset, 1u), out);
                    ++offset;
                    continue;
                }
                PCRE2_SIZE* ov = pcre2_get_ovector_pointer_8(md);
                const PCRE2_SIZE m0 = ov[0], m1 = ov[1];
                if (m0 > offset) {
                    bpe_encode_piece_flat(table, span.substr(offset, m0 - offset), out);
                }
                if (m1 > m0) {
                    bpe_encode_piece_flat(table, span.substr(m0, m1 - m0), out);
                    offset = m1;
                } else {
                    ++offset;
                }
            }
            span_pos += valid_len;
        }
        if (span_pos < text.size()) {
            bpe_encode_piece_flat(table, text.substr(span_pos, 1u), out);
            ++span_pos;
        }
    }
    pcre2_match_data_free_8(md);
}

inline void encode_ordinary_parallel(
    const FlatByteRankTable& table,
    pcre2_code_8* regex,
    bool regex_jit,
    bool pattern_verified,
    std::string_view text,
    std::vector<int64_t>& out,
    size_t max_threads = kDefaultMaxThreads,
    size_t min_bytes = kDefaultMinParallelBytes)
{
    if (text.empty()) return;
    if (!pattern_verified || text.size() < min_bytes || max_threads <= 1u) {
        encode_ordinary_flat_single(table, regex, regex_jit, text, out);
        return;
    }
    const auto chunks = plan_safe_chunks(text, max_threads, min_bytes);
    if (chunks.size() <= 1u) {
        encode_ordinary_flat_single(table, regex, regex_jit, text, out);
        return;
    }

    const size_t nc = chunks.size();
    std::vector<std::vector<int64_t>> chunk_outs(nc);
    std::vector<std::thread> workers;
    workers.reserve(nc - 1u);
    try {
        for (size_t c = 0u; c + 1u < nc; ++c) {
            const auto [beg, end] = chunks[c];
            workers.emplace_back([&, c, beg, end]() {
                encode_ordinary_flat_single(
                    table, regex, regex_jit, text.substr(beg, end - beg), chunk_outs[c]);
            });
        }
    } catch (...) {
        // Thread creation failure: wait for spawned workers, finish remaining chunks on caller thread.
        const size_t spawned = workers.size();
        for (auto& w : workers) {
            if (w.joinable()) w.join();
        }
        for (size_t c = spawned; c < nc; ++c) {
            const auto [beg, end] = chunks[c];
            encode_ordinary_flat_single(
                table, regex, regex_jit, text.substr(beg, end - beg), chunk_outs[c]);
        }
        size_t total = out.size();
        for (const auto& v : chunk_outs) total += v.size();
        out.reserve(total);
        for (const auto& v : chunk_outs) out.insert(out.end(), v.begin(), v.end());
        return;
    }
    // Caller thread executes final chunk to avoid wasting a worker slot.
    const auto [last_beg, last_end] = chunks[nc - 1u];
    encode_ordinary_flat_single(
        table, regex, regex_jit, text.substr(last_beg, last_end - last_beg), chunk_outs[nc - 1u]);
    for (auto& w : workers) {
        if (w.joinable()) w.join();
    }

    size_t total = out.size();
    for (const auto& v : chunk_outs) total += v.size();
    out.reserve(total);
    for (const auto& v : chunk_outs) {
        out.insert(out.end(), v.begin(), v.end());
    }
}

} // namespace tekken_parallel
} // namespace nemochonk
} // namespace hf
