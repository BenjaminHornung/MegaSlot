#pragma once

// Wave-154-B ([Helium #42]):
//   1. Non-persistent ToolTextUnescape helper & bounded normalized-tail cache
//      (fixes live Watchdog #9 b4_tool_text_blocks_scanned == 0 root cause).
//   2. Cross-corpus MtpCopyFollowChainer helper (chain_follow_cross_corpus)
//      enabling follow() to match recent committed/draft tokens directly against
//      normalized unescaped/line-number-stripped tool-text tokens (0 B GPU VRAM,
//      strict k <= k_max <= 4, strict phase-barrier clamping, zero extra graph keys).
//   3. Opt-in LiveSieveGhostTracker wrapping w153c::SieveGhostCache behind
//      NEFON_KV_SIEVE_GHOST_EVICT=1 (default OFF, 0% impact when disabled,
//      lock-free atomic snapshot for /api/stats "kv_sieve_ghost").
//
// Pure ISO C++20 flat header. ZERO <regex>, ZERO __int128, ZERO CUDA/HIP includes.

#include "nemochonk_w153_c_roaring_sieve_anchorhash_fenwick.hpp"
#include "nemochonk_w153_e_block_verify_tool_copy_follow.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <utility>
#include <vector>

namespace hf {
namespace nemochonk {
namespace w154b {

// ============================================================================
// Constants & Environment Helpers (strict default OFF)
// ============================================================================

inline constexpr size_t kMaxToolTextTailBlocks = 2u;      // <= 2 tail blocks per admission
inline constexpr size_t kMaxNormTailTokens = 16384u;      // <= 16K tokens per slot (<= 128 KiB)
inline constexpr size_t kRecentTailCap = 64u;             // fixed stack/inline ring (0 heap allocs)
inline constexpr size_t kDefaultSieveGhostCap = 256u;     // default resident prefix capacity
inline constexpr size_t kDefaultSieveGhostRingCap = 256u; // 1.0C key-only Ghost admission ring

inline bool parse_bool_default_false(const char* raw) noexcept {
    if (!raw || raw[0] == '\0') return false;
    auto eq_ci = [](const char* a, const char* b) noexcept {
        while (*a && *b) {
            if (std::tolower(static_cast<unsigned char>(*a)) !=
                std::tolower(static_cast<unsigned char>(*b))) {
                return false;
            }
            ++a;
            ++b;
        }
        return *a == '\0' && *b == '\0';
    };
    return eq_ci(raw, "1") || eq_ci(raw, "true") || eq_ci(raw, "on") || eq_ci(raw, "yes");
}

inline bool tool_text_unescape_enabled(const char* raw = nullptr) noexcept {
    const char* v = raw ? raw : std::getenv("NEFON_B4_TOOL_TEXT_UNESCAPE_COPY");
    return parse_bool_default_false(v);
}

inline bool mtp_copy_follow_enabled(const char* raw = nullptr) noexcept {
    const char* v = raw ? raw : std::getenv("NEFON_B4_MTP_COPY_FOLLOW");
    return parse_bool_default_false(v);
}

inline bool kv_sieve_ghost_enabled(const char* raw = nullptr) noexcept {
    const char* v = raw ? raw : std::getenv("NEFON_KV_SIEVE_GHOST_EVICT");
    return parse_bool_default_false(v);
}

inline bool should_populate_tokenizer_callbacks(
    bool persistent_enabled,
    bool tool_text_enabled) noexcept {
    return persistent_enabled || tool_text_enabled;
}

// ============================================================================
// Fixed-size RecentTokenTail & Per-Slot Normalized Tool-Text Follow Cache
// ============================================================================

class RecentTokenTail {
public:
    void clear() noexcept {
        head_ = 0u;
        count_ = 0u;
    }

    void push(int64_t tok) noexcept {
        buf_[head_] = tok;
        head_ = (head_ + 1u) % kRecentTailCap;
        if (count_ < kRecentTailCap) ++count_;
    }

    void seed(const int64_t* toks, size_t n) noexcept {
        clear();
        if (!toks || n == 0u) return;
        const size_t start = (n > kRecentTailCap) ? (n - kRecentTailCap) : 0u;
        for (size_t i = start; i < n; ++i) {
            push(toks[i]);
        }
    }

    bool empty() const noexcept { return count_ == 0u; }
    size_t size() const noexcept { return count_; }

    // Writes chronological tail tokens into `out` (up to `max_out`, keeping most recent).
    size_t linearize(int64_t* out, size_t max_out) const noexcept {
        if (!out || max_out == 0u || count_ == 0u) return 0u;
        const size_t take = std::min(count_, max_out);
        const size_t start = (head_ + kRecentTailCap - take) % kRecentTailCap;
        for (size_t i = 0u; i < take; ++i) {
            out[i] = buf_[(start + i) % kRecentTailCap];
        }
        return take;
    }

private:
    std::array<int64_t, kRecentTailCap> buf_{};
    size_t head_ = 0u;
    size_t count_ = 0u;
};

struct ToolTextFollowCache {
    // Clean unescaped/line-number-stripped tokens from up to 2 tail blocks (<= 16K tokens),
    // ordered chronologically across block boundaries.
    std::vector<int64_t> norm_tokens;
    RecentTokenTail recent_tail;

    bool has_normalized() const noexcept { return !norm_tokens.empty(); }

    void set_norm_blocks_chronological(std::vector<std::vector<int64_t>>& tail_first_blocks) {
        norm_tokens.clear();
        if (tail_first_blocks.empty()) return;
        size_t total = 0u;
        for (const auto& blk : tail_first_blocks) total += blk.size();
        norm_tokens.reserve(std::min(total, kMaxNormTailTokens));
        // Append in reverse (oldest -> newest) so cross-block token order is chronological.
        for (size_t i = tail_first_blocks.size(); i > 0u; --i) {
            const auto& blk = tail_first_blocks[i - 1u];
            for (int64_t tok : blk) {
                if (norm_tokens.size() >= kMaxNormTailTokens) return;
                norm_tokens.push_back(tok);
            }
        }
    }
};

// ============================================================================
// Cross-Corpus MtpCopyFollowChainer (normalized tool-text + recent tail + MTP)
// ============================================================================

// Searches `corpus[0..corpus_len-1]` backward for the longest suffix match of
// `query = query_tail[tail..] + mtp_drafts[0..k0-1]`, using the exact
// w153e::MtpCopyFollowChainer thresholds ((16,10), (8,5), (4,3)).
// Preserves `mtp_drafts[0..k0-1]` verbatim, enforces `total_k <= k_max`, and stops
// strictly before any token for which `is_barrier(tok)` returns true.
template <typename IsBarrierFn>
inline w153e::MtpCopyFollowChainer::FollowResult chain_follow_cross_corpus(
    const int64_t* corpus,
    size_t corpus_len,
    const int64_t* query_tail,
    size_t query_tail_len,
    const int32_t* mtp_drafts,
    int k0,
    int k_max,
    IsBarrierFn&& is_barrier,
    int32_t* out_ids,
    const std::function<int(int32_t*, int, int)>& rcu_extend_fn = {}) noexcept {
    using Chainer = w153e::MtpCopyFollowChainer;
    Chainer::FollowResult res{};
    if (!out_ids || k_max <= 0) return res;
    const int base_k = std::clamp(k0, 0, k_max);
    for (int i = 0; i < base_k; ++i) {
        out_ids[i] = mtp_drafts ? mtp_drafts[i] : 0;
    }
    res.total_k = base_k;
    const int rem = k_max - base_k;
    if (rem <= 0) return res;

    // Build bounded stack query = query_tail suffix + mtp_drafts[0..base_k-1].
    std::array<int64_t, Chainer::kMaxQueryContext> query{};
    size_t q_len = 0u;
    const size_t max_tail_q = (base_k < static_cast<int>(Chainer::kMaxQueryContext))
        ? (Chainer::kMaxQueryContext - static_cast<size_t>(base_k))
        : 0u;
    if (query_tail && query_tail_len > 0u && max_tail_q > 0u) {
        const size_t take = std::min(query_tail_len, max_tail_q);
        const size_t off = query_tail_len - take;
        for (size_t i = 0u; i < take; ++i) query[q_len++] = query_tail[off + i];
    }
    for (int i = 0; i < base_k && q_len < Chainer::kMaxQueryContext; ++i) {
        query[q_len++] = static_cast<int64_t>(out_ids[i]);
    }

    int best_anchor = 0;
    size_t best_end_pos = 0u;
    bool found = false;

    if (corpus && corpus_len >= static_cast<size_t>(Chainer::kMinAnchorLen) &&
        q_len >= static_cast<size_t>(Chainer::kMinAnchorLen)) {
        const size_t search_end = corpus_len - 1u; // require at least 1 token after match
        const size_t search_start = (corpus_len > Chainer::kMaxBackwardWindow)
            ? (corpus_len - Chainer::kMaxBackwardWindow)
            : static_cast<size_t>(Chainer::kMinAnchorLen - 1);
        const int64_t last_q = query[q_len - 1u];

        for (size_t p = search_end; p > 0u; --p) {
            const size_t pos = p - 1u;
            if (pos < search_start) break;
            if (corpus[pos] != last_q) continue;

            const size_t max_m = std::min(q_len, pos + 1u);
            size_t m = 1u;
            while (m < max_m && corpus[pos - m] == query[q_len - 1u - m]) {
                ++m;
            }
            const int mi = static_cast<int>(m);
            if (mi >= Chainer::kMinAnchorLen && mi > best_anchor) {
                best_anchor = mi;
                best_end_pos = pos;
                found = true;
                if (best_anchor >= 16) break;
            }
        }
    }

    if (found) {
        const int cap_follow = std::min(rem, Chainer::max_follow_for_anchor(best_anchor));
        int added = 0;
        size_t src = best_end_pos + 1u;
        while (added < cap_follow && src < corpus_len) {
            const int64_t tok = corpus[src++];
            if (tok < 0 || tok > 0x7fffffff || is_barrier(tok)) break;
            out_ids[base_k + added] = static_cast<int32_t>(tok);
            ++added;
        }
        if (added > 0) {
            res.follow_k = added;
            res.total_k = base_k + added;
            res.anchor_len = best_anchor;
            return res;
        }
    }

    if (rcu_extend_fn) {
        const int rcu_cap = std::min(rem, Chainer::max_follow_for_anchor(Chainer::kMinAnchorLen));
        const int k1 = rcu_extend_fn(out_ids, base_k, base_k + rcu_cap);
        int added = 0;
        for (int i = base_k; i < std::min(k1, base_k + rcu_cap); ++i) {
            const int64_t tok = static_cast<int64_t>(out_ids[i]);
            if (tok < 0 || is_barrier(tok)) break;
            ++added;
        }
        if (added > 0) {
            res.follow_k = added;
            res.total_k = base_k + added;
            res.used_rcu = true;
        }
    }
    return res;
}

// ============================================================================
// Opt-In LiveSieveGhostTracker (w153c::SieveGhostCache, lock-free /api/stats)
// ============================================================================

inline uint64_t hash_prefix_key(const int64_t* tokens, size_t len) noexcept {
    uint64_t h = 0xcbf29ce484222325ull;
    if (!tokens || len == 0u) return h;
    for (size_t i = 0u; i < len; ++i) {
        h ^= static_cast<uint64_t>(tokens[i]);
        h *= 0x100000001b3ull;
    }
    return w153c::splitmix64_mix(h ^ static_cast<uint64_t>(len));
}

struct SieveGhostSnapshot {
    bool enabled = false;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t ghost_hits = 0;
    uint64_t promotions = 0;
    uint64_t evictions = 0;
    uint64_t size = 0;
    uint64_t capacity = 0;
    uint64_t ghost_size = 0;
    uint64_t hit_pointer_mutations = 0;
};

class LiveSieveGhostTracker {
public:
    explicit LiveSieveGhostTracker(
        bool enabled = false,
        size_t capacity = kDefaultSieveGhostCap,
        size_t ghost_capacity = kDefaultSieveGhostRingCap)
        : enabled_(enabled),
          capacity_(enabled ? std::max<size_t>(1u, capacity) : 0u) {
        if (enabled_) {
            const size_t gcap = (ghost_capacity == 0u) ? capacity_ : ghost_capacity;
            cache_ = std::make_unique<w153c::SieveGhostCache<uint64_t, uint64_t>>(capacity_, gcap);
        }
    }

    bool enabled() const noexcept { return enabled_; }

    // Runner-thread-only update; returns true on cache hit (or true when disabled).
    bool on_prefix_access(uint64_t key, uint64_t tok_len) {
        if (!enabled_ || !cache_) return true;
        const bool hit = cache_->access(key, tok_len);
        sync_atomics_();
        return hit;
    }

    // Read-only membership probe (does not mutate counters or cache state).
    bool contains(uint64_t key) const noexcept {
        if (!enabled_ || !cache_) return false;
        return cache_->contains(key);
    }

    // Lock-free snapshot safe to read concurrently from /api/stats HTTP threads.
    SieveGhostSnapshot snapshot() const noexcept {
        SieveGhostSnapshot s{};
        s.enabled = enabled_;
        if (!enabled_) return s;
        s.hits = hits_.load(std::memory_order_relaxed);
        s.misses = misses_.load(std::memory_order_relaxed);
        s.ghost_hits = ghost_hits_.load(std::memory_order_relaxed);
        s.promotions = promotions_.load(std::memory_order_relaxed);
        s.evictions = evictions_.load(std::memory_order_relaxed);
        s.size = size_.load(std::memory_order_relaxed);
        s.capacity = static_cast<uint64_t>(capacity_);
        s.ghost_size = ghost_size_.load(std::memory_order_relaxed);
        s.hit_pointer_mutations = hit_ptr_mutations_.load(std::memory_order_relaxed);
        return s;
    }

private:
    void sync_atomics_() noexcept {
        hits_.store(cache_->hits(), std::memory_order_relaxed);
        misses_.store(cache_->misses(), std::memory_order_relaxed);
        ghost_hits_.store(cache_->ghost_hits(), std::memory_order_relaxed);
        promotions_.store(cache_->promotions(), std::memory_order_relaxed);
        evictions_.store(cache_->evictions(), std::memory_order_relaxed);
        size_.store(static_cast<uint64_t>(cache_->size()), std::memory_order_relaxed);
        ghost_size_.store(static_cast<uint64_t>(cache_->ghost_size()), std::memory_order_relaxed);
        hit_ptr_mutations_.store(cache_->hit_pointer_mutations(), std::memory_order_relaxed);
    }

    bool enabled_ = false;
    size_t capacity_ = 0u;
    std::unique_ptr<w153c::SieveGhostCache<uint64_t, uint64_t>> cache_;
    std::atomic<uint64_t> hits_{0};
    std::atomic<uint64_t> misses_{0};
    std::atomic<uint64_t> ghost_hits_{0};
    std::atomic<uint64_t> promotions_{0};
    std::atomic<uint64_t> evictions_{0};
    std::atomic<uint64_t> size_{0};
    std::atomic<uint64_t> ghost_size_{0};
    std::atomic<uint64_t> hit_ptr_mutations_{0};
};

}  // namespace w154b
}  // namespace nemochonk
}  // namespace hf
