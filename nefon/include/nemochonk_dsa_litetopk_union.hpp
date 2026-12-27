#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace hf::nemochonk::dsa {

inline constexpr int query_block = 16;
inline constexpr int topk_limit = 2048;

struct ScoredKey {
    float score;
    int32_t key;
};

// Absolute zero-based positions, inclusive of the current token. Never cross a sequence boundary.
struct QueryBlock {
    int32_t first;
    int32_t count;
};

// Structure of arrays: no padding between masks, 6 bytes per distinct key.
// Supply at least count * k entries for an unconditional worst-case bound.
struct UnionView {
    const int32_t* keys;
    const uint16_t* masks;
    int32_t size;
};
static_assert(sizeof(ScoredKey) == 8 && sizeof(uint16_t) * 8 == query_block);
static_assert(std::is_trivial_v<UnionView> && std::is_standard_layout_v<UnionView>);
static_assert(std::is_trivial_v<QueryBlock> && std::is_standard_layout_v<QueryBlock>);

struct KVUnion {
    std::vector<int32_t> keys;
    std::vector<uint16_t> masks;

    UnionView view() const {
        if (keys.size() != masks.size() || keys.size() > query_block * topk_limit)
            throw std::invalid_argument("invalid KV union extent");
        return {keys.data(), masks.data(), static_cast<int32_t>(keys.size())};
    }
};

// A single left-to-right scan guarantees uniqueness. The heap root is the worst
// retained candidate. Once full, a later key cannot win an equal-score tie.
class LiteTopK {
    int32_t query_;
    int32_t last_ = -1;
    size_t k_;
    std::vector<ScoredKey> heap_;

    static bool better(ScoredKey a, ScoredKey b) {
        return a.score > b.score || (a.score == b.score && a.key < b.key);
    }

public:
    explicit LiteTopK(int32_t query, int k = topk_limit) : query_(query), k_(k) {
        if (query < 0 || k < 1 || k > topk_limit) throw std::invalid_argument("invalid top-k extent");
        heap_.reserve(k_);
    }

    float threshold() const {
        return heap_.size() == k_ ? heap_.front().score : -std::numeric_limits<float>::infinity();
    }

    void offer(int32_t key, float score) {
        if (key <= last_) throw std::invalid_argument("expected increasing nonnegative keys");
        last_ = key;
        if (key > query_) return;
        if (!std::isfinite(score)) throw std::invalid_argument("nonfinite causal score");
        if (score <= threshold()) return;
        if (heap_.size() == k_) {
            std::pop_heap(heap_.begin(), heap_.end(), better);
            heap_.pop_back();
        }
        heap_.push_back({score, key});
        std::push_heap(heap_.begin(), heap_.end(), better);
    }

    std::vector<int32_t> ranked_keys() const {
        auto sorted = heap_;
        std::sort_heap(sorted.begin(), sorted.end(), better);
        std::vector<int32_t> result;
        result.reserve(sorted.size());
        for (auto item : sorted) result.push_back(item.key);
        return result;
    }
};

// score(key) may compute a score on demand. No future key is even evaluated.
template<class Score>
std::vector<int32_t> causal_topk(int32_t query, int32_t key_count, Score score, int k = topk_limit) {
    if (key_count < 0) throw std::invalid_argument("negative key count");
    LiteTopK top(query, k);
    for (int32_t key = 0; key < key_count && key <= query; ++key) top.offer(key, score(key));
    return top.ranked_keys();
}

using KeyRows = std::span<const std::span<const int32_t>>;

inline bool valid_block(QueryBlock block, KeyRows rows) {
    return block.first >= 0 && block.count >= 1 && block.count <= query_block &&
           block.first <= INT32_MAX - (block.count - 1) && rows.size() == size_t(block.count);
}

// OR of the one-hot query labels for key k has bit q iff k is in row q.
// Keep every distinct key. Never truncate the union to a block-level quota.
inline KVUnion build_union(QueryBlock block, KeyRows rows) {
    if (!valid_block(block, rows)) throw std::invalid_argument("invalid query block");
    struct Entry { int32_t key; uint16_t bit; };
    std::vector<Entry> pairs;
    for (int q = 0; q < block.count; ++q) {
        if (rows[q].size() > topk_limit) throw std::invalid_argument("oversized top-k row");
        for (int32_t key : rows[q]) {
            if (key < 0 || key > block.first + q) throw std::invalid_argument("noncausal top-k key");
            pairs.push_back({key, uint16_t(1u << q)});
        }
    }
    std::sort(pairs.begin(), pairs.end(), [](Entry a, Entry b) { return a.key < b.key; });
    KVUnion out;
    for (auto [key, bit] : pairs) {
        if (out.keys.empty() || out.keys.back() != key) {
            out.keys.push_back(key);
            out.masks.push_back(0);
        }
        if (out.masks.back() & bit) throw std::invalid_argument("duplicate key within a query");
        out.masks.back() |= bit;
    }
    return out;
}

// Independent verifier. Project each mask column and compare its entire sorted
// set with the supplied reference. Also reject dead keys, padding bits and duplicates.
inline bool union_with_mask_is_exact(QueryBlock block, KeyRows reference, UnionView u) {
    if (!valid_block(block, reference) || u.size < 0 || u.size > block.count * topk_limit ||
        (u.size && (!u.keys || !u.masks))) return false;
    for (int i = 0; i < u.size; ++i) {
        if (u.keys[i] < 0 || (i && u.keys[i-1] >= u.keys[i]) ||
            !u.masks[i] || (uint32_t(u.masks[i]) >> block.count)) return false;
    }
    for (int q = 0; q < block.count; ++q) {
        if (reference[q].size() > topk_limit) return false;
        std::vector<int32_t> expected(reference[q].begin(), reference[q].end());
        std::sort(expected.begin(), expected.end());
        size_t n = 0;
        for (int i = 0; i < u.size; ++i) {
            if (!(u.masks[i] & (1u << q))) continue;
            if (u.keys[i] > block.first + q || n == expected.size() || expected[n++] != u.keys[i])
                return false;
        }
        if (n != expected.size()) return false;
    }
    return true;
}

} // namespace hf::nemochonk::dsa
