#pragma once

// ============================================================================
// W30B-CLS2: Pure-Neural Intrinsic Salience + 128B Bloom SPILL Hippocampus
// ============================================================================
// Header-only C++20, hipcc-host-safe, zero-heap hot path.
//
// Core v7 Ground-Truth DSA KV Geometry:
//   * 8 DSA layers x 240 B/tok/layer = 1,920 B/tok
//   * Default VRAM budget = 14,850 tokens x 1,920 B = 28,512,000 B (27.19 MiB)
//
// Components (0 regexes, 0 AST parsers, 100% signal-theoretic):
//   1. IntrinsicSalienceScorer
//      - Channel 1: multi-scale cold-start-safe excess surprisal (t >= 8)
//      - Channel 2: bimodal / oligomodal decision-fork geometry (p1/p0 + H4/log4)
//      - Channel 3: violated-expectation ratio log(p0 / p_actual)
//      - Span expansion [-span_pre, +span_post] (default [-4, +12]) around peaks
//   2. WholeSymbolBloomSpill (exact 128 B = 1,024-bit deterministic Bloom filter)
//      - SplitMix64 double-hashed k=5 probes, guaranteed 0 false negatives
//      - Fails closed (SpillDecision::SpillFailClosed) on evicted symbols
//   3. ClsV2HippocampusRegister
//      - Constant-memory O(1) register capped strictly at max_tokens (14,850)
//      - Protects sink tokens [0..sink_tokens-1] and recency tail
//      - Indexed binary min-heap eviction: O(log max_tokens), zero hot-path allocs
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace hf::nemochonk::cls_v2 {

// ============================================================================
// Core v7 DSA KV Budget Constants
// ============================================================================

inline constexpr std::size_t kCoreV7DsaLayers = 8u;
inline constexpr std::size_t kKvBytesPerTokenPerLayer = 240u;
inline constexpr std::size_t kKvBytesPerTokenAllLayers =
    kCoreV7DsaLayers * kKvBytesPerTokenPerLayer;  // 1,920 B/tok
inline constexpr std::size_t kDefaultMaxTokens = 14850u;
inline constexpr std::size_t kDefaultBudgetBytes =
    kDefaultMaxTokens * kKvBytesPerTokenAllLayers;  // 28,512,000 B (27.191 MiB)
inline constexpr std::size_t kDefaultSinkTokens = 4u;
inline constexpr std::size_t kDefaultRecencyWindow = 256u;

static_assert(kKvBytesPerTokenAllLayers == 1920u, "Core v7 DSA KV = 1,920 B/tok across 8 layers");
static_assert(kDefaultBudgetBytes == 28512000u, "14,850 tokens x 1,920 B = 28,512,000 B (27.19 MiB)");

// ============================================================================
// Deterministic 64-bit Hashing (SplitMix64)
// ============================================================================

constexpr uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

constexpr uint64_t hash_ngram4(int32_t t0, int32_t t1, int32_t t2, int32_t t3) noexcept {
    const uint64_t p01 = static_cast<uint64_t>(static_cast<uint32_t>(t0)) |
                         (static_cast<uint64_t>(static_cast<uint32_t>(t1)) << 32);
    const uint64_t p23 = static_cast<uint64_t>(static_cast<uint32_t>(t2)) |
                         (static_cast<uint64_t>(static_cast<uint32_t>(t3)) << 32);
    const uint64_t h1 = splitmix64(p01);
    const uint64_t h2 = splitmix64(p23 ^ 0xD6E8FEB86659FD93ull);
    return splitmix64(h1 ^ (h2 + 0x9E3779B97F4A7C15ull + (h1 << 6) + (h1 >> 2)));
}

// ============================================================================
// WholeSymbolBloomSpill: Exact 128-Byte Deterministic Bloom Spill Boundary
// ============================================================================

enum class SpillDecision : uint8_t {
    InRegister = 0,       // Definitely NOT evicted (safe in register)
    SpillFailClosed = 1,  // Possibly evicted -> fail closed (0 false negatives)
};

class alignas(8) WholeSymbolBloomSpill {
public:
    static constexpr std::size_t kBytes = 128u;
    static constexpr std::size_t kWords = 16u;
    static constexpr std::size_t kBits = kWords * 64u;  // 1,024 bits
    static constexpr std::size_t kBitMask = kBits - 1u;
    static constexpr std::size_t kNumHashes = 5u;

    constexpr WholeSymbolBloomSpill() noexcept = default;

    void clear() noexcept { bits_.fill(0ull); }

    void insert(uint64_t symbol_hash) noexcept {
        const uint64_t h1 = splitmix64(symbol_hash);
        const uint64_t h2 = splitmix64(h1 ^ 0xA24BAED4963EE407ull) | 1ull;
        for (std::size_t k = 0u; k < kNumHashes; ++k) {
            const std::size_t bit = static_cast<std::size_t>((h1 + k * h2) & kBitMask);
            bits_[bit >> 6] |= (1ull << (bit & 63u));
        }
    }

    void insert_ngram4(int32_t t0, int32_t t1, int32_t t2, int32_t t3) noexcept {
        insert(hash_ngram4(t0, t1, t2, t3));
    }

    bool contains(uint64_t symbol_hash) const noexcept {
        const uint64_t h1 = splitmix64(symbol_hash);
        const uint64_t h2 = splitmix64(h1 ^ 0xA24BAED4963EE407ull) | 1ull;
        for (std::size_t k = 0u; k < kNumHashes; ++k) {
            const std::size_t bit = static_cast<std::size_t>((h1 + k * h2) & kBitMask);
            if ((bits_[bit >> 6] & (1ull << (bit & 63u))) == 0ull) {
                return false;
            }
        }
        return true;
    }

    SpillDecision query_spill(uint64_t symbol_hash) const noexcept {
        return contains(symbol_hash) ? SpillDecision::SpillFailClosed
                                     : SpillDecision::InRegister;
    }

    SpillDecision query_ngram4(int32_t t0, int32_t t1, int32_t t2, int32_t t3) const noexcept {
        return query_spill(hash_ngram4(t0, t1, t2, t3));
    }

    std::size_t popcount() const noexcept {
        std::size_t total = 0u;
        for (uint64_t w : bits_) {
            total += static_cast<std::size_t>(__builtin_popcountll(w));
        }
        return total;
    }

    const std::array<uint64_t, kWords>& words() const noexcept { return bits_; }

private:
    std::array<uint64_t, kWords> bits_{};
};

static_assert(sizeof(WholeSymbolBloomSpill) == 128u,
              "WholeSymbolBloomSpill must be exactly 128 bytes (1,024 bits)");

// ============================================================================
// Pure-Neural IntrinsicSalienceScorer (0 Regexes, 0 AST, Top-4 Probs Only)
// ============================================================================

struct SalienceConfig {
    float ema_short_alpha = 0.15f;
    float ema_long_alpha = 0.015f;
    uint32_t warmup_tokens = 8u;      // cold-start guard for Channel 1
    float w_surprisal = 1.0f;         // Channel 1 weight
    float w_fork = 0.85f;             // Channel 2 weight
    float w_violated = 0.75f;         // Channel 3 weight
    float peak_threshold = 1.35f;     // salience peak triggers span expansion
    int32_t span_pre = 4;             // tokens before peak to boost (inclusive)
    int32_t span_post = 12;           // tokens after peak to boost
    float span_boost_ratio = 0.90f;   // fraction of peak salience applied to span
    float floor_prob = 1e-7f;
};

struct SalienceOutput {
    float surprisal = 0.0f;
    float excess_surprisal = 0.0f;
    float fork_score = 0.0f;
    float violated_expectation = 0.0f;
    float total_score = 0.0f;
    bool is_peak = false;
};

class IntrinsicSalienceScorer {
public:
    explicit IntrinsicSalienceScorer(const SalienceConfig& cfg = SalienceConfig{}) noexcept
        : cfg_(cfg) {}

    void reset() noexcept {
        ema_short_ = 0.0f;
        ema_long_ = 0.0f;
        seen_tokens_ = 0u;
    }

    const SalienceConfig& config() const noexcept { return cfg_; }
    float ema_short() const noexcept { return ema_short_; }
    float ema_long() const noexcept { return ema_long_; }
    uint64_t seen_tokens() const noexcept { return seen_tokens_; }

    // Pure-neural score from top-4 next-token probabilities p[4] and actual token prob p_actual.
    // Assumes p[0] >= p[1] >= p[2] >= p[3] >= 0 (tolerates slightly unnormalized mass).
    SalienceOutput score(const float top4_probs[4], float p_actual) noexcept {
        constexpr float kInvLog4 = 0.7213475204444817f;  // 1 / ln(4)
        const float eps = cfg_.floor_prob;

        const float pa = std::max(p_actual, eps);
        const float p0 = std::max(top4_probs[0], eps);
        const float p1 = std::max(top4_probs[1], 0.0f);

        // Channel 1: multi-scale cold-start-safe excess surprisal
        const float s_t = -std::log(pa);
        float excess = 0.0f;
        if (seen_tokens_ == 0u) {
            ema_short_ = s_t;
            ema_long_ = s_t;
        } else {
            if (seen_tokens_ >= cfg_.warmup_tokens) {
                const float baseline = std::max(ema_short_, ema_long_);
                excess = std::max(0.0f, s_t - baseline);
            }
            ema_short_ = ema_short_ + cfg_.ema_short_alpha * (s_t - ema_short_);
            ema_long_ = ema_long_ + cfg_.ema_long_alpha * (s_t - ema_long_);
        }
        ++seen_tokens_;

        // Channel 2: bimodal / oligomodal decision-fork geometry
        const float ratio_10 = std::clamp(p1 / (p0 + eps), 0.0f, 1.0f);
        float sum4 = 0.0f;
        for (int i = 0; i < 4; ++i) {
            sum4 += std::max(top4_probs[i], 0.0f);
        }
        float h4 = 0.0f;
        if (sum4 > eps) {
            const float inv_s = 1.0f / sum4;
            for (int i = 0; i < 4; ++i) {
                const float pi = std::max(top4_probs[i], 0.0f) * inv_s;
                if (pi > eps) {
                    h4 -= pi * std::log(pi);
                }
            }
        }
        const float h4_norm = std::clamp(h4 * kInvLog4, 0.0f, 1.0f);
        const float fork = 0.5f * (ratio_10 + h4_norm);

        // Channel 3: violated-expectation ratio log(p0 / p_actual)
        const float violated = std::max(0.0f, std::log(p0 / pa));

        const float total = cfg_.w_surprisal * excess +
                            cfg_.w_fork * fork +
                            cfg_.w_violated * violated;

        SalienceOutput out{};
        out.surprisal = s_t;
        out.excess_surprisal = excess;
        out.fork_score = fork;
        out.violated_expectation = violated;
        out.total_score = total;
        out.is_peak = (seen_tokens_ > cfg_.warmup_tokens) && (total >= cfg_.peak_threshold);
        return out;
    }

private:
    SalienceConfig cfg_{};
    float ema_short_ = 0.0f;
    float ema_long_ = 0.0f;
    uint64_t seen_tokens_ = 0u;
};

// ============================================================================
// Constant-Memory O(1) CLS-v2 Hippocampus Register (Zero-Heap Hot Path)
// ============================================================================

struct HippocampusConfig {
    std::size_t max_tokens = kDefaultMaxTokens;       // 14,850 => 27.19 MiB Core v7 KV
    std::size_t sink_tokens = kDefaultSinkTokens;     // [0..3] never evicted
    std::size_t recency_window = kDefaultRecencyWindow;
    SalienceConfig salience{};
};

struct AdmitResult {
    bool admitted = false;
    bool evicted_something = false;
    bool is_peak = false;
    float effective_salience = 0.0f;
    uint32_t evicted_pos = 0u;
    SalienceOutput score{};
};

class ClsV2HippocampusRegister {
public:
    explicit ClsV2HippocampusRegister(const HippocampusConfig& cfg = HippocampusConfig{})
        : cfg_(cfg),
          scorer_(cfg.salience),
          max_tokens_(std::max<std::size_t>(1u, cfg.max_tokens)),
          sink_cap_(std::min(cfg.sink_tokens, max_tokens_)),
          recency_cap_(std::min(cfg.recency_window, max_tokens_ - sink_cap_)),
          heap_cap_(max_tokens_ - sink_cap_ - recency_cap_),
          sinks_(sink_cap_),
          recent_ring_(std::max<std::size_t>(1u, recency_cap_)),
          entries_(heap_cap_),
          heap_(heap_cap_) {}

    void reset() noexcept {
        scorer_.reset();
        bloom_.clear();
        tok_hist_.fill(0);
        tok_hist_count_ = 0u;
        sink_count_ = 0u;
        recent_head_ = 0u;
        recent_count_ = 0u;
        heap_size_ = 0u;
        post_expand_rem_ = 0;
        post_expand_sal_ = 0.0f;
        total_admitted_ = 0ull;
        total_evicted_ = 0ull;
        peak_count_ = 0ull;
    }

    // Zero-heap O(log max_tokens) token admission with pure-neural salience scoring,
    // [-span_pre, +span_post] span expansion, and fail-closed Bloom spill recording.
    AdmitResult admit_token(uint32_t pos,
                            int32_t tok_id,
                            const float top4_probs[4],
                            float p_actual) noexcept {
        AdmitResult res{};
        const SalienceOutput sc = scorer_.score(top4_probs, p_actual);
        res.score = sc;
        res.is_peak = sc.is_peak;
        ++total_admitted_;

        // Update 4-gram token history and compute exact 4-gram symbol hash.
        bool has_ngram = false;
        uint64_t ng_hash = 0ull;
        if (tok_hist_count_ < 3u) {
            tok_hist_[tok_hist_count_++] = tok_id;
        } else {
            ng_hash = hash_ngram4(tok_hist_[0], tok_hist_[1], tok_hist_[2], tok_id);
            has_ngram = true;
            tok_hist_[0] = tok_hist_[1];
            tok_hist_[1] = tok_hist_[2];
            tok_hist_[2] = tok_id;
        }

        // Apply active post-peak span expansion or start a new peak span.
        float eff_sal = sc.total_score;
        if (sc.is_peak) {
            ++peak_count_;
            const float span_sal = sc.total_score * cfg_.salience.span_boost_ratio;
            boost_recent_pre_span(span_sal);
            if (cfg_.salience.span_post > 0) {
                if (post_expand_rem_ <= 0 || span_sal >= post_expand_sal_) {
                    post_expand_sal_ = span_sal;
                }
                post_expand_rem_ = cfg_.salience.span_post;
            }
        } else if (post_expand_rem_ > 0) {
            eff_sal = std::max(eff_sal, post_expand_sal_);
            --post_expand_rem_;
        }
        res.effective_salience = eff_sal;

        Entry incoming{};
        incoming.pos = pos;
        incoming.tok_id = tok_id;
        incoming.salience = eff_sal;
        incoming.ngram4_hash = ng_hash;
        incoming.has_ngram = has_ngram ? 1u : 0u;
        incoming.heap_idx = kNoHeap;

        // 1) Sink tokens [0..sink_cap_-1] are permanently protected.
        if (sink_count_ < sink_cap_) {
            sinks_[sink_count_++] = incoming;
            res.admitted = true;
            return res;
        }

        // 2) If recency window is disabled (tiny test caps), insert directly into min-heap.
        if (recency_cap_ == 0u) {
            res.admitted = insert_or_evict_heap(incoming, res.evicted_something, res.evicted_pos);
            return res;
        }

        // 3) If recency tail is full, graduate oldest recent token into the min-heap
        //    (or evict it directly to the 128B Bloom spill filter).
        if (recent_count_ == recency_cap_) {
            const Entry oldest = recent_ring_[recent_head_];
            (void)insert_or_evict_heap(oldest, res.evicted_something, res.evicted_pos);
            recent_ring_[recent_head_] = incoming;
            recent_head_ = (recent_head_ + 1u) % recency_cap_;
        } else {
            const std::size_t idx = (recent_head_ + recent_count_) % recency_cap_;
            recent_ring_[idx] = incoming;
            ++recent_count_;
        }
        res.admitted = true;
        return res;
    }

    // Export all currently pinned positions into caller buffer (zero internal alloc).
    std::size_t export_pinned_positions(uint32_t* out_pos,
                                        std::size_t cap,
                                        bool sorted = true) const noexcept {
        if (out_pos == nullptr || cap == 0u) return 0u;
        std::size_t n = 0u;
        for (std::size_t i = 0u; i < sink_count_ && n < cap; ++i) {
            out_pos[n++] = sinks_[i].pos;
        }
        for (std::size_t i = 0u; i < heap_size_ && n < cap; ++i) {
            out_pos[n++] = entries_[heap_[i]].pos;
        }
        for (std::size_t i = 0u; i < recent_count_ && n < cap; ++i) {
            const std::size_t idx = (recent_head_ + i) % recency_cap_;
            out_pos[n++] = recent_ring_[idx].pos;
        }
        if (sorted && n > 1u) {
            std::sort(out_pos, out_pos + n);
        }
        return n;
    }

    SpillDecision check_query_spill(int32_t t0, int32_t t1, int32_t t2, int32_t t3) const noexcept {
        return bloom_.query_ngram4(t0, t1, t2, t3);
    }

    SpillDecision check_query_hash(uint64_t symbol_hash) const noexcept {
        return bloom_.query_spill(symbol_hash);
    }

    const WholeSymbolBloomSpill& bloom_spill() const noexcept { return bloom_; }
    const IntrinsicSalienceScorer& scorer() const noexcept { return scorer_; }

    std::size_t max_tokens() const noexcept { return max_tokens_; }
    std::size_t pinned_count() const noexcept { return sink_count_ + heap_size_ + recent_count_; }
    std::size_t register_kv_bytes() const noexcept {
        return pinned_count() * kKvBytesPerTokenAllLayers;
    }
    std::size_t max_kv_bytes() const noexcept {
        return max_tokens_ * kKvBytesPerTokenAllLayers;
    }
    uint64_t total_admitted() const noexcept { return total_admitted_; }
    uint64_t total_evicted() const noexcept { return total_evicted_; }
    uint64_t peak_count() const noexcept { return peak_count_; }

private:
    static constexpr uint32_t kNoHeap = std::numeric_limits<uint32_t>::max();

    struct Entry {
        uint64_t ngram4_hash = 0ull;
        uint32_t pos = 0u;
        int32_t tok_id = 0;
        float salience = 0.0f;
        uint32_t has_ngram = 0u;
        uint32_t heap_idx = kNoHeap;
    };

    void boost_recent_pre_span(float span_sal) noexcept {
        if (recency_cap_ == 0u || cfg_.salience.span_pre <= 0) return;
        const std::size_t n_boost =
            std::min(recent_count_, static_cast<std::size_t>(cfg_.salience.span_pre));
        const std::size_t tail_end = (recent_head_ + recent_count_) % recency_cap_;
        for (std::size_t k = 1u; k <= n_boost; ++k) {
            const std::size_t idx = (tail_end + recency_cap_ - k) % recency_cap_;
            if (span_sal > recent_ring_[idx].salience) {
                recent_ring_[idx].salience = span_sal;
            }
        }
    }

    bool heap_less(uint32_t a_slot, uint32_t b_slot) const noexcept {
        const Entry& a = entries_[a_slot];
        const Entry& b = entries_[b_slot];
        if (a.salience != b.salience) return a.salience < b.salience;
        return a.pos < b.pos;  // deterministic tie-break: evict older equal-salience token
    }

    void sift_up(std::size_t i) noexcept {
        while (i > 0u) {
            const std::size_t p = (i - 1u) >> 1;
            if (!heap_less(heap_[i], heap_[p])) break;
            std::swap(heap_[i], heap_[p]);
            entries_[heap_[i]].heap_idx = static_cast<uint32_t>(i);
            entries_[heap_[p]].heap_idx = static_cast<uint32_t>(p);
            i = p;
        }
    }

    void sift_down(std::size_t i) noexcept {
        while (true) {
            const std::size_t l = (i << 1) + 1u;
            const std::size_t r = l + 1u;
            std::size_t sm = i;
            if (l < heap_size_ && heap_less(heap_[l], heap_[sm])) sm = l;
            if (r < heap_size_ && heap_less(heap_[r], heap_[sm])) sm = r;
            if (sm == i) break;
            std::swap(heap_[i], heap_[sm]);
            entries_[heap_[i]].heap_idx = static_cast<uint32_t>(i);
            entries_[heap_[sm]].heap_idx = static_cast<uint32_t>(sm);
            i = sm;
        }
    }

    void record_eviction(const Entry& e) noexcept {
        if (e.has_ngram != 0u) {
            bloom_.insert(e.ngram4_hash);
        }
        ++total_evicted_;
    }

    bool insert_or_evict_heap(const Entry& e, bool& evicted, uint32_t& evicted_pos) noexcept {
        if (heap_cap_ == 0u) {
            record_eviction(e);
            evicted = true;
            evicted_pos = e.pos;
            return false;
        }
        if (heap_size_ < heap_cap_) {
            const uint32_t slot = static_cast<uint32_t>(heap_size_);
            entries_[slot] = e;
            entries_[slot].heap_idx = slot;
            heap_[heap_size_] = slot;
            sift_up(heap_size_);
            ++heap_size_;
            evicted = false;
            return true;
        }
        const uint32_t min_slot = heap_[0];
        if (e.salience >= entries_[min_slot].salience) {
            const Entry ev = entries_[min_slot];
            record_eviction(ev);
            evicted = true;
            evicted_pos = ev.pos;
            entries_[min_slot] = e;
            entries_[min_slot].heap_idx = 0u;
            sift_down(0u);
            return true;
        }
        record_eviction(e);
        evicted = true;
        evicted_pos = e.pos;
        return false;
    }

    HippocampusConfig cfg_{};
    IntrinsicSalienceScorer scorer_;
    WholeSymbolBloomSpill bloom_{};
    std::array<int32_t, 3> tok_hist_{};
    std::size_t tok_hist_count_ = 0u;

    std::size_t max_tokens_ = kDefaultMaxTokens;
    std::size_t sink_cap_ = kDefaultSinkTokens;
    std::size_t recency_cap_ = kDefaultRecencyWindow;
    std::size_t heap_cap_ = kDefaultMaxTokens - kDefaultSinkTokens - kDefaultRecencyWindow;

    std::vector<Entry> sinks_;
    std::size_t sink_count_ = 0u;

    std::vector<Entry> recent_ring_;
    std::size_t recent_head_ = 0u;
    std::size_t recent_count_ = 0u;

    std::vector<Entry> entries_;
    std::vector<uint32_t> heap_;
    std::size_t heap_size_ = 0u;

    int32_t post_expand_rem_ = 0;
    float post_expand_sal_ = 0.0f;

    uint64_t total_admitted_ = 0ull;
    uint64_t total_evicted_ = 0ull;
    uint64_t peak_count_ = 0ull;
};

}  // namespace hf::nemochonk::cls_v2
