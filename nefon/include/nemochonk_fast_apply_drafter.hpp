#pragma once

// W14-1: Fast-Apply File-Buffer Drafter + Unified Lossless Multi-Source
// Speculative Scheduler (FSM Singleton |A_t|=1 + File-Buffer + CLM + FastMTP).
//
// Zero-dependency, zero-VRAM, pure C++20 CPU-only module.
//
// Mathematical guarantees:
//   1. Strict F_{t-1}-measurability: draft chain selection depends ONLY on
//      accepted token history, indexed open file buffers, grammar singleton
//      state (|A_t| == 1), and online censored Beta-posterior estimates.
//      It NEVER inspects target logits, target hidden states, or verify RNG.
//      For sampled (non-deterministic) drafts (!is_deterministic), p_hat fed
//      into optimal_k_* MUST depend only on pre-sampling F_{t-1} state (the
//      source BetaPosterior mean), NEVER on q(sampled_tok) or token identity.
//   2. GaaD multi-tokenization safety (arXiv:2611.28349): Stage A hard-forces
//      ONLY single-token deterministic grammar masks (|A_t| == 1, p_hat = 1.0,
//      lm_head_skip = true, state_prefill_required = true). Any constraint with
//      |A_t| != 1 (including multi-tokenization forced strings where |A_t| > 1)
//      MUST NOT be hard-forced; it stops Stage A immediately and must go
//      through standard speculative verification to preserve exact sampling
//      distribution.
//   3. Exact marginal-return / Dinkelbach stopping rule for verify cost model
//      T_v(k) = T_0 + s * (f + k) + sum_{i<=k} c_{d,i} and survival curve
//      S_j = prod_{i<=j} p_hat_i: extends k-1 -> k iff
//        S_k > (s + c_{d,k}) * E(k-1) / T(k-1)
//      (proven globally optimal for all non-decreasing c_{d,k}; exact O(m)
//      Dinkelbach scan fallback handles arbitrary non-monotonic c_{d,k}).
//   4. 100% lossless mixed-source verification for both greedy (temp <= 0) and
//      sampling (temp > 0):
//        - FsmSingleton (|A_t| == 1): constrained target p = delta_d, accept 1
//        - FileBuffer or any draft with is_deterministic=true (or empty q):
//          q = delta_d => accept w.p. p_M(d), residual
//          p_M(v) / (1 - p_M(d)) for v != d (NEVER min(1, p_M(d) / q(d)))
//        - Sampled Clm / FastMtp (!is_deterministic, non-empty q):
//          accept w.p. min(1, p_M(d) / q(d)),
//          residual (p_M(v) - q(v))_+ / sum_u (p_M(u) - q(u))_+

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace hf {
namespace nemochonk {

// ---------------------------------------------------------------------------
// Rolling 4-gram hash utilities (exact modulo 2^64, zero UB)
// ---------------------------------------------------------------------------

inline constexpr uint64_t kFastApplyRollBase = 0xD6E8FEB86659FD93ULL; // odd
inline constexpr uint64_t kFastApplyRollBase2 = kFastApplyRollBase * kFastApplyRollBase;
inline constexpr uint64_t kFastApplyRollBase3 = kFastApplyRollBase2 * kFastApplyRollBase;
inline constexpr uint64_t kFastApplyRollBase4 = kFastApplyRollBase3 * kFastApplyRollBase;

inline uint64_t fast_apply_mix_token(uint32_t tok) noexcept {
    uint64_t x = static_cast<uint64_t>(tok) + 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

inline uint64_t fast_apply_finalize_hash(uint64_t h) noexcept {
    h ^= h >> 32;
    h *= 0x9E3779B97F4A7C15ULL;
    h ^= h >> 29;
    return h;
}

inline uint64_t fast_apply_hash4(uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3) noexcept {
    return fast_apply_mix_token(t0) * kFastApplyRollBase3 +
           fast_apply_mix_token(t1) * kFastApplyRollBase2 +
           fast_apply_mix_token(t2) * kFastApplyRollBase +
           fast_apply_mix_token(t3);
}

// O(1) sliding 4-gram rolling hash state.
struct RollingHash4 {
    uint64_t hash = 0;

    void init(uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3) noexcept {
        hash = fast_apply_hash4(t0, t1, t2, t3);
    }

    uint64_t roll(uint32_t evicted, uint32_t entered) noexcept {
        hash = hash * kFastApplyRollBase -
               fast_apply_mix_token(evicted) * kFastApplyRollBase4 +
               fast_apply_mix_token(entered);
        return hash;
    }
};

// ---------------------------------------------------------------------------
// Zero-VRAM File-Buffer Drafter (4-gram rolling hash + Sticky Cursor +
// Forward-Window Resync FSM)
// ---------------------------------------------------------------------------

enum class FileBufMatchMode : uint8_t {
    None = 0,
    StickyCursor = 1,
    ForwardWindow = 2,
    HashFallback = 3,
};

struct FileBufConfig {
    static constexpr size_t kNgramLen = 4;
    size_t max_match_len = 8;              // longest suffix match (4..8 hash, 2..8 window)
    size_t forward_window = 256;           // [cursor, cursor + forward_window]
    size_t min_window_match_len = 2;       // avoid spurious 1-tok punctuation jumps
    size_t max_candidates_per_bucket = 16; // strict O(1) probe bound (< 5 us/step)
    size_t max_total_postings = (1u << 20);
    size_t max_hash_buckets = (1u << 21);  // power-of-2 ceiling
    size_t initial_hash_buckets = 1024;    // power-of-2 floor
};

struct FileBufProposal {
    std::vector<uint32_t> tokens;
    FileBufMatchMode mode = FileBufMatchMode::None;
    uint32_t buf_id = 0;
    size_t cursor_pos = 0; // start index in buffer of tokens[0]
    size_t match_len = 0;  // suffix match length (capped at max_match_len for bucket)
};

struct FileBufStats {
    uint64_t sticky_hits = 0;
    uint64_t forward_window_hits = 0;
    uint64_t hash_fallback_hits = 0;
    uint64_t misses = 0;
    uint64_t tokens_drafted = 0;
    uint64_t tokens_accepted = 0;
    uint64_t stale_compactions = 0;
    uint64_t dropped_postings = 0;
};

class FileBufferDrafter {
public:
    static constexpr uint32_t kEmpty = std::numeric_limits<uint32_t>::max();

    explicit FileBufferDrafter(FileBufConfig cfg = {}) : cfg_(sanitize_config(cfg)) {
        const size_t init_cap = next_pow2(std::max<size_t>(cfg_.initial_hash_buckets, 64));
        bucket_head_.assign(std::min(init_cap, next_pow2(cfg_.max_hash_buckets)), kEmpty);
        bucket_mask_ = bucket_head_.size() - 1;
    }

    const FileBufConfig& config() const noexcept { return cfg_; }
    const FileBufStats& stats() const noexcept { return stats_; }
    void reset_stats() noexcept { stats_ = {}; }

    bool has_active_cursor() const noexcept { return has_cursor_ && is_slot_live(cursor_slot_, cursor_gen_); }
    bool is_sticky_valid() const noexcept { return has_active_cursor() && sticky_valid_; }
    uint32_t active_buf_id() const noexcept {
        return has_active_cursor() ? buffers_[cursor_slot_].buf_id : 0;
    }
    size_t active_cursor_pos() const noexcept { return has_active_cursor() ? cursor_pos_ : 0; }
    size_t live_buffer_count() const noexcept { return live_buffers_; }
    size_t indexed_posting_count() const noexcept { return live_postings_; }
    size_t posting_storage_count() const noexcept { return postings_.size(); }
    size_t hash_bucket_count() const noexcept { return bucket_head_.size(); }

    void clear() {
        buffers_.clear();
        postings_.clear();
        std::fill(bucket_head_.begin(), bucket_head_.end(), kEmpty);
        live_buffers_ = 0;
        live_postings_ = 0;
        clear_cursor();
    }

    // Add or replace an indexed open file token buffer.
    // Bounded RAM: drops excess postings if max_total_postings is reached.
    void add_buffer(uint32_t buf_id, std::span<const uint32_t> tokens) {
        size_t slot = find_slot_by_id(buf_id);
        if (slot == buffers_.size()) {
            // Reuse a dead slot if one exists.
            for (size_t i = 0; i < buffers_.size(); ++i) {
                if (!buffers_[i].alive) {
                    slot = i;
                    break;
                }
            }
            if (slot == buffers_.size()) {
                buffers_.emplace_back();
            }
        } else {
            // Replacing existing buffer invalidates its old postings.
            invalidate_slot_unlocked(slot);
        }

        BufferSlot& b = buffers_[slot];
        b.buf_id = buf_id;
        b.alive = true;
        b.gen += 1;
        if (b.gen == 0) b.gen = 1; // keep gen non-zero
        b.tokens.assign(tokens.begin(), tokens.end());
        b.inserted_postings = 0;
        live_buffers_ += 1;

        if (cursor_slot_ == slot) {
            clear_cursor();
        }

        if (b.tokens.size() >= FileBufConfig::kNgramLen) {
            const size_t num_ngrams = b.tokens.size() - FileBufConfig::kNgramLen;
            // Only index positions `pos` that have at least one draftable next token (pos < size).
            // So `pos` runs from 4 .. tokens.size() - 1 (count = size - 4).
            if (num_ngrams > 0) {
                maybe_compact_or_grow(live_postings_ + num_ngrams);

                RollingHash4 rh;
                rh.init(b.tokens[0], b.tokens[1], b.tokens[2], b.tokens[3]);
                for (size_t pos = FileBufConfig::kNgramLen; pos < b.tokens.size(); ++pos) {
                    if (live_postings_ >= cfg_.max_total_postings) {
                        stats_.dropped_postings += (b.tokens.size() - pos);
                        break;
                    }
                    insert_posting(rh.hash, static_cast<uint32_t>(slot), b.gen,
                                   static_cast<uint32_t>(pos));
                    b.inserted_postings += 1;
                    if (pos + 1 < b.tokens.size()) {
                        rh.roll(b.tokens[pos - FileBufConfig::kNgramLen], b.tokens[pos]);
                    }
                }
            }
        }
    }

    void add_buffer(uint32_t buf_id, const std::vector<uint32_t>& tokens) {
        add_buffer(buf_id, std::span<const uint32_t>(tokens.data(), tokens.size()));
    }

    bool remove_buffer(uint32_t buf_id) {
        const size_t slot = find_slot_by_id(buf_id);
        if (slot == buffers_.size()) return false;
        invalidate_slot_unlocked(slot);
        if (cursor_slot_ == slot) clear_cursor();
        maybe_compact_or_grow(live_postings_);
        return true;
    }

    void reset_cursor() noexcept { clear_cursor(); }

    // Propose up to `max_draft` deterministic continuation tokens from open
    // file buffers using F_{t-1}-measurable accepted history `context`.
    // Writes directly into `out` (cleared first) and returns match metadata.
    // Hot path (StickyCursor): zero hash lookup, zero heap allocation if `out`
    // has sufficient capacity.
    FileBufMatchMode propose_into(std::span<const uint32_t> context,
                                  size_t max_draft,
                                  std::vector<uint32_t>& out,
                                  uint32_t* out_buf_id = nullptr,
                                  size_t* out_cursor_pos = nullptr,
                                  size_t* out_match_len = nullptr) {
        out.clear();
        last_proposed_len_ = 0;
        last_draft_committed_ = false;
        if (out_buf_id) *out_buf_id = 0;
        if (out_cursor_pos) *out_cursor_pos = 0;
        if (out_match_len) *out_match_len = 0;

        if (max_draft == 0 || live_buffers_ == 0 || context.empty()) {
            stats_.misses += 1;
            return FileBufMatchMode::None;
        }

        // 1. Sticky Cursor Fast Path (O(1), ZERO hash lookup!)
        if (has_active_cursor() && sticky_valid_) {
            const BufferSlot& b = buffers_[cursor_slot_];
            const bool prev_matches =
                (cursor_pos_ > 0 && cursor_pos_ <= b.tokens.size() &&
                 b.tokens[cursor_pos_ - 1] == context.back());
            if (prev_matches && cursor_pos_ < b.tokens.size()) {
                const size_t avail = std::min(max_draft, b.tokens.size() - cursor_pos_);
                out.assign(b.tokens.begin() + static_cast<std::ptrdiff_t>(cursor_pos_),
                           b.tokens.begin() + static_cast<std::ptrdiff_t>(cursor_pos_ + avail));
                // Update contiguous match run length up to max_match_len.
                const size_t ml = std::min(cursor_match_len_, cfg_.max_match_len);
                last_draft_cursor_ = cursor_pos_;
                last_proposed_len_ = out.size();
                last_draft_committed_ = true;
                stats_.sticky_hits += 1;
                stats_.tokens_drafted += out.size();
                if (out_buf_id) *out_buf_id = b.buf_id;
                if (out_cursor_pos) *out_cursor_pos = cursor_pos_;
                if (out_match_len) *out_match_len = ml;
                return FileBufMatchMode::StickyCursor;
            }
            // Context diverged from sticky cursor -> drop into forward-window resync.
            sticky_valid_ = false;
        }

        // 2. Forward-Window Resync across [cursor_pos_, cursor_pos_ + forward_window]
        if (has_active_cursor() && context.size() >= cfg_.min_window_match_len) {
            const BufferSlot& b = buffers_[cursor_slot_];
            size_t best_pos = 0;
            size_t best_len = 0;
            if (find_forward_window_match(b, cursor_pos_, context, best_pos, best_len)) {
                cursor_pos_ = best_pos;
                cursor_match_len_ = std::min(best_len, cfg_.max_match_len);
                sticky_valid_ = true;
                const size_t avail = std::min(max_draft, b.tokens.size() - cursor_pos_);
                out.assign(b.tokens.begin() + static_cast<std::ptrdiff_t>(cursor_pos_),
                           b.tokens.begin() + static_cast<std::ptrdiff_t>(cursor_pos_ + avail));
                last_draft_cursor_ = cursor_pos_;
                last_proposed_len_ = out.size();
                last_draft_committed_ = true;
                stats_.forward_window_hits += 1;
                stats_.tokens_drafted += out.size();
                if (out_buf_id) *out_buf_id = b.buf_id;
                if (out_cursor_pos) *out_cursor_pos = cursor_pos_;
                if (out_match_len) *out_match_len = cursor_match_len_;
                return FileBufMatchMode::ForwardWindow;
            }
        }

        // 3. 4-gram Rolling Hash Table Fallback (longest suffix match up to max_match_len)
        if (context.size() >= FileBufConfig::kNgramLen) {
            size_t best_slot = 0;
            size_t best_pos = 0;
            size_t best_len = 0;
            if (find_hash_match(context, best_slot, best_pos, best_len)) {
                const BufferSlot& b = buffers_[best_slot];
                has_cursor_ = true;
                cursor_slot_ = best_slot;
                cursor_gen_ = b.gen;
                cursor_pos_ = best_pos;
                cursor_match_len_ = std::min(best_len, cfg_.max_match_len);
                sticky_valid_ = true;
                const size_t avail = std::min(max_draft, b.tokens.size() - cursor_pos_);
                out.assign(b.tokens.begin() + static_cast<std::ptrdiff_t>(cursor_pos_),
                           b.tokens.begin() + static_cast<std::ptrdiff_t>(cursor_pos_ + avail));
                last_draft_cursor_ = cursor_pos_;
                last_proposed_len_ = out.size();
                last_draft_committed_ = true;
                stats_.hash_fallback_hits += 1;
                stats_.tokens_drafted += out.size();
                if (out_buf_id) *out_buf_id = b.buf_id;
                if (out_cursor_pos) *out_cursor_pos = cursor_pos_;
                if (out_match_len) *out_match_len = cursor_match_len_;
                return FileBufMatchMode::HashFallback;
            }
        }

        stats_.misses += 1;
        return FileBufMatchMode::None;
    }

    FileBufProposal propose(std::span<const uint32_t> context, size_t max_draft) {
        FileBufProposal prop;
        prop.mode = propose_into(context, max_draft, prop.tokens,
                                 &prop.buf_id, &prop.cursor_pos, &prop.match_len);
        return prop;
    }

    FileBufProposal propose(const std::vector<uint32_t>& context, size_t max_draft) {
        return propose(std::span<const uint32_t>(context.data(), context.size()), max_draft);
    }

    // Update sticky cursor & match run length after speculative verification.
    //   n_drafted:       number of FileBuffer tokens actually submitted to verify
    //                    (<= last_proposed_len_, handles scheduler truncation).
    //   n_accepted:      number of those FileBuffer tokens accepted (<= n_drafted).
    //   following_token: optional token emitted immediately AFTER the last
    //                    accepted FileBuffer token (bonus token if all FileBuffer
    //                    drafts accepted, first accepted tail token, or
    //                    correction token on rejection).
    void on_verify_result(size_t n_drafted,
                          size_t n_accepted,
                          std::optional<uint32_t> following_token = std::nullopt) noexcept {
        if (!last_draft_committed_ || !has_active_cursor()) {
            last_draft_committed_ = false;
            last_proposed_len_ = 0;
            return;
        }
        const size_t clamped_drafted = std::min(n_drafted, last_proposed_len_);
        const size_t clamped_accepted = std::min(n_accepted, clamped_drafted);
        stats_.tokens_accepted += clamped_accepted;

        const BufferSlot& b = buffers_[cursor_slot_];
        cursor_pos_ = std::min(last_draft_cursor_ + clamped_accepted, b.tokens.size());
        cursor_match_len_ = std::min(cursor_match_len_ + clamped_accepted, cfg_.max_match_len);

        if (clamped_accepted < clamped_drafted) {
            // Rejection inside FileBuffer continuation: keep cursor_pos_ right at
            // the mismatch site so the next propose triggers ForwardWindow resync.
            sticky_valid_ = false;
        } else if (clamped_drafted == 0) {
            // Nothing from FileBuffer was verified this step; leave cursor unchanged
            // except do not claim acceptance.
            sticky_valid_ = false;
        } else if (following_token.has_value()) {
            if (cursor_pos_ < b.tokens.size() && b.tokens[cursor_pos_] == *following_token) {
                cursor_pos_ += 1;
                cursor_match_len_ = std::min(cursor_match_len_ + 1, cfg_.max_match_len);
                sticky_valid_ = true;
            } else {
                // Bonus / tail token diverged from buffer: resync forward on next step.
                sticky_valid_ = false;
            }
        } else {
            // Caller omitted following_token: keep sticky_valid_ = true; the next
            // propose_into will check b.tokens[cursor_pos_ - 1] == context.back().
            // Note: if a bonus token was appended without passing following_token,
            // that O(1) check catches divergence cleanly.
            sticky_valid_ = true;
        }

        last_draft_committed_ = false;
        last_proposed_len_ = 0;
    }

    // Reconstruct expected match_len at offset `j` inside the last proposal.
    size_t projected_match_len(size_t base_match_len, size_t offset) const noexcept {
        return std::min(std::max<size_t>(base_match_len, 1) + offset, cfg_.max_match_len);
    }

private:
    struct BufferSlot {
        uint32_t buf_id = 0;
        uint32_t gen = 0;
        bool alive = false;
        size_t inserted_postings = 0;
        std::vector<uint32_t> tokens;
    };

    struct Posting {
        uint32_t next = kEmpty;
        uint32_t buf_slot = 0;
        uint32_t buf_gen = 0;
        uint32_t pos = 0; // index of next draft token; 4-gram is [pos-4 .. pos-1]
    };

    static FileBufConfig sanitize_config(FileBufConfig cfg) noexcept {
        if (cfg.max_match_len < FileBufConfig::kNgramLen) {
            cfg.max_match_len = FileBufConfig::kNgramLen;
        }
        if (cfg.max_match_len > 16) cfg.max_match_len = 16;
        if (cfg.min_window_match_len < 1) cfg.min_window_match_len = 1;
        if (cfg.min_window_match_len > cfg.max_match_len) {
            cfg.min_window_match_len = cfg.max_match_len;
        }
        if (cfg.max_candidates_per_bucket < 1) cfg.max_candidates_per_bucket = 1;
        if (cfg.max_hash_buckets < 64) cfg.max_hash_buckets = 64;
        if (cfg.initial_hash_buckets < 64) cfg.initial_hash_buckets = 64;
        if (cfg.initial_hash_buckets > cfg.max_hash_buckets) {
            cfg.initial_hash_buckets = cfg.max_hash_buckets;
        }
        return cfg;
    }

    static size_t next_pow2(size_t v) noexcept {
        if (v <= 1) return 1;
        size_t p = 1;
        while (p < v && p < (size_t(1) << 62)) p <<= 1;
        return p;
    }

    bool is_slot_live(size_t slot, uint32_t gen) const noexcept {
        return slot < buffers_.size() && buffers_[slot].alive && buffers_[slot].gen == gen;
    }

    size_t find_slot_by_id(uint32_t buf_id) const noexcept {
        for (size_t i = 0; i < buffers_.size(); ++i) {
            if (buffers_[i].alive && buffers_[i].buf_id == buf_id) return i;
        }
        return buffers_.size();
    }

    void invalidate_slot_unlocked(size_t slot) noexcept {
        BufferSlot& b = buffers_[slot];
        if (!b.alive) return;
        live_postings_ = (live_postings_ > b.inserted_postings)
                             ? (live_postings_ - b.inserted_postings)
                             : 0;
        b.inserted_postings = 0;
        b.alive = false;
        b.tokens.clear();
        b.gen += 1;
        if (b.gen == 0) b.gen = 1;
        if (live_buffers_ > 0) live_buffers_ -= 1;
    }

    void clear_cursor() noexcept {
        has_cursor_ = false;
        sticky_valid_ = false;
        cursor_slot_ = 0;
        cursor_gen_ = 0;
        cursor_pos_ = 0;
        cursor_match_len_ = 0;
        last_draft_cursor_ = 0;
        last_proposed_len_ = 0;
        last_draft_committed_ = false;
    }

    void insert_posting(uint64_t roll_hash, uint32_t buf_slot, uint32_t buf_gen, uint32_t pos) {
        const size_t bucket = static_cast<size_t>(fast_apply_finalize_hash(roll_hash)) & bucket_mask_;
        const uint32_t idx = static_cast<uint32_t>(postings_.size());
        postings_.push_back(Posting{bucket_head_[bucket], buf_slot, buf_gen, pos});
        bucket_head_[bucket] = idx;
        live_postings_ += 1;
    }

    void maybe_compact_or_grow(size_t expected_live) {
        const size_t compact_floor = std::min<size_t>(1024, std::max<size_t>(cfg_.max_total_postings, 64));
        const bool too_many_stale =
            (postings_.size() > compact_floor && postings_.size() > live_postings_ * 2 + 64);
        const size_t target_buckets =
            std::min(next_pow2(std::max<size_t>(expected_live * 2, cfg_.initial_hash_buckets)),
                     next_pow2(cfg_.max_hash_buckets));
        const bool need_grow = (target_buckets > bucket_head_.size());
        if (!too_many_stale && !need_grow) return;

        const size_t new_cap = need_grow ? target_buckets : bucket_head_.size();
        std::vector<uint32_t> new_heads(new_cap, kEmpty);
        const size_t new_mask = new_cap - 1;
        std::vector<Posting> new_postings;
        new_postings.reserve(std::min(live_postings_, cfg_.max_total_postings));
        for (auto& slot : buffers_) slot.inserted_postings = 0;

        // Walk forward (oldest -> newest) so head-insertion preserves recency
        // ordering (newest postings remain at bucket heads) and chronological order.
        for (const Posting& p : postings_) {
            if (!is_slot_live(p.buf_slot, p.buf_gen)) continue;
            const auto& toks = buffers_[p.buf_slot].tokens;
            if (p.pos < FileBufConfig::kNgramLen || p.pos >= toks.size()) continue;
            const uint64_t h = fast_apply_hash4(toks[p.pos - 4], toks[p.pos - 3],
                                                toks[p.pos - 2], toks[p.pos - 1]);
            const size_t b = static_cast<size_t>(fast_apply_finalize_hash(h)) & new_mask;
            const uint32_t new_idx = static_cast<uint32_t>(new_postings.size());
            new_postings.push_back(Posting{new_heads[b], p.buf_slot, p.buf_gen, p.pos});
            new_heads[b] = new_idx;
            buffers_[p.buf_slot].inserted_postings += 1;
        }
        bucket_head_.swap(new_heads);
        bucket_mask_ = new_mask;
        postings_.swap(new_postings);
        live_postings_ = postings_.size();
        stats_.stale_compactions += 1;
    }

    size_t suffix_match_len(const std::vector<uint32_t>& buf,
                            size_t pos,
                            std::span<const uint32_t> ctx,
                            size_t max_len) const noexcept {
        const size_t limit = std::min({max_len, pos, ctx.size()});
        size_t m = 0;
        while (m < limit && buf[pos - 1 - m] == ctx[ctx.size() - 1 - m]) {
            m += 1;
        }
        return m;
    }

    bool find_forward_window_match(const BufferSlot& b,
                                   size_t cursor,
                                   std::span<const uint32_t> ctx,
                                   size_t& out_pos,
                                   size_t& out_len) const noexcept {
        const size_t n = b.tokens.size();
        if (cursor >= n) return false;
        const size_t end_pos = std::min(n, cursor + cfg_.forward_window + 1);
        const size_t start_pos = std::max(cursor, cfg_.min_window_match_len);
        const uint32_t last_tok = ctx.back();

        size_t best_pos = 0;
        size_t best_len = 0;
        for (size_t pos = start_pos; pos < end_pos; ++pos) {
            if (b.tokens[pos - 1] != last_tok) continue;
            const size_t m = suffix_match_len(b.tokens, pos, ctx, cfg_.max_match_len);
            if (m < cfg_.min_window_match_len) continue;
            if (m > best_len) {
                best_len = m;
                best_pos = pos;
                if (best_len == cfg_.max_match_len) break; // closest maximal match
            }
        }
        if (best_len == 0) return false;
        out_pos = best_pos;
        out_len = best_len;
        return true;
    }

    bool find_hash_match(std::span<const uint32_t> ctx,
                         size_t& out_slot,
                         size_t& out_pos,
                         size_t& out_len) const noexcept {
        const size_t cn = ctx.size();
        const uint32_t t0 = ctx[cn - 4];
        const uint32_t t1 = ctx[cn - 3];
        const uint32_t t2 = ctx[cn - 2];
        const uint32_t t3 = ctx[cn - 1];
        const uint64_t h = fast_apply_hash4(t0, t1, t2, t3);
        const size_t bucket = static_cast<size_t>(fast_apply_finalize_hash(h)) & bucket_mask_;

        const bool active_ok = has_active_cursor();
        uint32_t idx = bucket_head_[bucket];
        size_t checked = 0;

        size_t best_slot = 0;
        size_t best_pos = 0;
        size_t best_len = 0;
        bool best_is_active = false;
        size_t best_dist = std::numeric_limits<size_t>::max();

        while (idx != kEmpty && checked < cfg_.max_candidates_per_bucket) {
            const Posting& p = postings_[idx];
            idx = p.next;
            // Count EVERY visited posting (including stale entries) for strict O(1) worst-case.
            checked += 1;
            if (!is_slot_live(p.buf_slot, p.buf_gen)) continue;
            const auto& toks = buffers_[p.buf_slot].tokens;
            if (p.pos < FileBufConfig::kNgramLen || p.pos >= toks.size()) continue;

            // Exact 4-gram collision guard.
            if (toks[p.pos - 4] != t0 || toks[p.pos - 3] != t1 ||
                toks[p.pos - 2] != t2 || toks[p.pos - 1] != t3) {
                continue;
            }

            const size_t extra = suffix_match_len(toks, p.pos, ctx, cfg_.max_match_len);
            const bool is_active = active_ok && (p.buf_slot == cursor_slot_);
            const size_t dist = is_active
                                    ? ((p.pos >= cursor_pos_) ? (p.pos - cursor_pos_)
                                                              : (cursor_pos_ - p.pos + toks.size()))
                                    : std::numeric_limits<size_t>::max();

            bool better = false;
            if (extra > best_len) {
                better = true;
            } else if (extra == best_len && is_active && !best_is_active) {
                better = true;
            } else if (extra == best_len && is_active && best_is_active && dist < best_dist) {
                better = true;
            }
            if (better) {
                best_len = extra;
                best_slot = p.buf_slot;
                best_pos = p.pos;
                best_is_active = is_active;
                best_dist = dist;
            }
        }
        if (best_len == 0) return false;
        out_slot = best_slot;
        out_pos = best_pos;
        out_len = best_len;
        return true;
    }

    FileBufConfig cfg_{};
    std::vector<BufferSlot> buffers_;
    std::vector<Posting> postings_;
    std::vector<uint32_t> bucket_head_;
    size_t bucket_mask_ = 0;
    size_t live_buffers_ = 0;
    size_t live_postings_ = 0;

    bool has_cursor_ = false;
    bool sticky_valid_ = false;
    size_t cursor_slot_ = 0;
    uint32_t cursor_gen_ = 0;
    size_t cursor_pos_ = 0;
    size_t cursor_match_len_ = 0;

    size_t last_draft_cursor_ = 0;
    size_t last_proposed_len_ = 0;
    bool last_draft_committed_ = false;

    FileBufStats stats_{};
};

// ---------------------------------------------------------------------------
// Censored Beta-Posterior Acceptance Estimator
// ---------------------------------------------------------------------------

struct BetaPosterior {
    double alpha = 1.0;
    double beta = 1.0;

    double mean() const noexcept {
        const double denom = alpha + beta;
        return (denom > 0.0) ? std::clamp(alpha / denom, 0.0, 1.0) : 0.5;
    }

    void observe_accept(double decay = 1.0, double min_mass = 0.0) noexcept {
        apply_decay(decay, min_mass);
        alpha += 1.0;
    }

    void observe_reject(double decay = 1.0, double min_mass = 0.0) noexcept {
        apply_decay(decay, min_mass);
        beta += 1.0;
    }

private:
    void apply_decay(double decay, double min_mass) noexcept {
        if (decay < 1.0 && decay > 0.0) {
            alpha = std::max(alpha * decay, min_mass);
            beta = std::max(beta * decay, min_mass);
        }
    }
};

// ---------------------------------------------------------------------------
// Exact Marginal-Return / Dinkelbach Optimal k* Stopping Rule
// ---------------------------------------------------------------------------

struct VerifyCostModel {
    double t0_ms = 7.98;       // fixed verify step overhead T_0 (ms)
    double slope_ms = 1.10;    // marginal verify slope s (ms/tok)
    double prefill_extra = 0.0; // extra already-queued tokens f >= 0

    double base_cost() const noexcept { return t0_ms + slope_ms * prefill_extra; }

    double total_cost(std::span<const double> draft_costs_ms, size_t k) const noexcept {
        double sum_cd = 0.0;
        for (size_t i = 0; i < k; ++i) sum_cd += draft_costs_ms[i];
        return t0_ms + slope_ms * (prefill_extra + static_cast<double>(k)) + sum_cd;
    }

    double expected_tokens(std::span<const double> p_hat, size_t k) const noexcept {
        double surv = 1.0;
        double e = 1.0;
        for (size_t i = 0; i < k; ++i) {
            surv *= std::clamp(p_hat[i], 0.0, 1.0);
            e += surv;
        }
        return e;
    }

    double throughput_tok_per_ms(std::span<const double> p_hat,
                                 std::span<const double> draft_costs_ms,
                                 size_t k) const noexcept {
        const double t = total_cost(draft_costs_ms, k);
        if (t <= 0.0) return 0.0;
        return expected_tokens(p_hat, k) / t;
    }
};

// Proven exact discrete stopping rule for non-decreasing marginal costs c_{d,k}:
// extends draft from k-1 to k iff:
//   S_k > (s + c_{d,k}) * E(k-1) / T(k-1)
// where S_k = prod_{i<=k} p_hat_i.
inline size_t optimal_k_marginal_stopping(const VerifyCostModel& cost,
                                          std::span<const double> p_hat,
                                          std::span<const double> draft_costs_ms) noexcept {
    const size_t n = std::min(p_hat.size(), draft_costs_ms.size());
    double surv = 1.0;
    double e_prev = 1.0;
    double t_prev = cost.base_cost();
    size_t k = 0;

    for (size_t i = 0; i < n; ++i) {
        const double p = std::clamp(p_hat[i], 0.0, 1.0);
        const double cd = std::max(0.0, draft_costs_ms[i]);
        const double s_k = surv * p;
        const double dt = cost.slope_ms + cd;
        if (t_prev <= 0.0) break;
        const double lhs = s_k;
        const double rhs = dt * e_prev / t_prev;
        if (lhs > rhs) {
            surv = s_k;
            e_prev += s_k;
            t_prev += dt;
            k = i + 1;
        } else {
            break;
        }
    }
    return k;
}

// Fast exact global optimizer: uses optimal_k_marginal_stopping whenever
// c_{d,k} is non-decreasing (proven exact), and falls back to an O(n) exact
// Dinkelbach ratio scan if a caller supplies non-monotonic c_{d,k}.
inline size_t optimal_k_dinkelbach_exact(const VerifyCostModel& cost,
                                         std::span<const double> p_hat,
                                         std::span<const double> draft_costs_ms) noexcept {
    const size_t n = std::min(p_hat.size(), draft_costs_ms.size());
    bool monotone_cd = true;
    for (size_t i = 1; i < n; ++i) {
        if (draft_costs_ms[i] < draft_costs_ms[i - 1]) {
            monotone_cd = false;
            break;
        }
    }
    if (monotone_cd) {
        return optimal_k_marginal_stopping(cost, p_hat, draft_costs_ms);
    }

    double surv = 1.0;
    double e = 1.0;
    double t = cost.base_cost();
    double best_r = (t > 0.0) ? (e / t) : 0.0;
    size_t best_k = 0;
    for (size_t i = 0; i < n; ++i) {
        surv *= std::clamp(p_hat[i], 0.0, 1.0);
        e += surv;
        t += cost.slope_ms + std::max(0.0, draft_costs_ms[i]);
        if (t > 0.0) {
            const double r = e / t;
            if (r > best_r) {
                best_r = r;
                best_k = i + 1;
            }
        }
    }
    return best_k;
}

// ---------------------------------------------------------------------------
// Unified Lossless Multi-Source Speculative Scheduler
// ---------------------------------------------------------------------------

enum class DraftSource : uint8_t {
    FsmSingleton = 0, // |A_t| == 1 ONLY (p_hat=1, lm_head_skip=true)
    FileBuffer = 1,   // deterministic delta_d, c_d = 0.0 ms
    Clm = 2,          // causal language model / suffix memory tail
    FastMtp = 3,      // FastMTP head tail (default c_d = 0.20 ms/tok)
};

// Strictly F_{t-1}-measurable grammar constraint hint for Stage A.
// GaaD multi-tokenization safety rule (arXiv:2611.28349):
//   ONLY allowed_set_size == 1 may be hard-forced. Any entry with
//   allowed_set_size != 1 (e.g., multi-tokenization forced strings where
//   |A_t| > 1) stops Stage A immediately and MUST go through standard verify.
struct FsmCandidate {
    uint32_t token_id = 0;
    size_t allowed_set_size = 0; // |A_t|
};

struct TailDraftCandidate {
    uint32_t token_id = 0;
    // For deterministic candidates (is_deterministic=true): < 0 uses scheduler Beta posterior.
    // For sampled candidates (is_deterministic=false): ALWAYS ignored in favor of the
    // pre-sampling F_{t-1}-measurable Beta posterior so k* cannot depend on sampled_tok or q(sampled_tok).
    double p_hat = -1.0;
    double draft_cost_ms = -1.0; // must be pre-sampling F_{t-1}-measurable; < 0 uses source default
    bool is_deterministic = true; // true -> q = delta_d
};

struct DraftToken {
    uint32_t token_id = 0;
    DraftSource source = DraftSource::FileBuffer;
    double p_hat = 0.0;
    double draft_cost_ms = 0.0;
    bool lm_head_skip = false;
    bool state_prefill_required = false;
    uint8_t bucket_id = 0; // FileBuffer match_len bucket 0..7; 8=CLM; 9=FastMTP; 10=FSM
    // Always true for FsmSingleton and FileBuffer; copied from TailDraftCandidate::is_deterministic
    // for Clm/FastMtp. When true, verification MUST use the deterministic delta rule even if a
    // non-empty q vector is attached. Trailing default=false preserves 7-arg sampled initializers.
    bool is_deterministic = false;
};

struct UnifiedSpecPlan {
    std::vector<DraftToken> tokens;
    size_t fsm_count = 0;
    size_t file_buf_count = 0;
    size_t clm_count = 0;
    size_t fast_mtp_count = 0;
    size_t candidate_count_before_cut = 0;
    size_t non_singleton_fsm_rejected = 0;
    FileBufMatchMode file_buf_mode = FileBufMatchMode::None;
    uint32_t file_buf_id = 0;
    size_t file_buf_match_len = 0;
    double expected_tokens = 1.0;
    double estimated_cost_ms = 0.0;
    double estimated_tok_per_ms = 0.0;
};

struct SchedulerConfig {
    size_t k_max = 32;
    VerifyCostModel cost_model{};
    double fsm_cost_ms = 0.0;
    double file_buf_cost_ms = 0.0;
    double clm_default_cost_ms = 0.05;
    double fast_mtp_default_cost_ms = 0.20;
    double posterior_decay = 1.0;      // 1.0 = exact stationary Beta-Binomial
    double posterior_min_mass = 0.25;  // floor when decay < 1.0
    static constexpr size_t kFileBufBuckets = 8; // match_len 1..8

    std::array<BetaPosterior, kFileBufBuckets> file_buf_priors{{
        {2.0, 4.0},   // match_len = 1 (0.33)
        {4.0, 4.0},   // match_len = 2 (0.50)
        {6.0, 3.0},   // match_len = 3 (0.67)
        {8.0, 2.0},   // match_len = 4 (0.80)
        {9.0, 2.0},   // match_len = 5 (0.82)
        {10.0, 2.0},  // match_len = 6 (0.83)
        {11.0, 2.0},  // match_len = 7 (0.85)
        {12.0, 2.0},  // match_len = 8 (0.86)
    }};
    BetaPosterior clm_prior{6.0, 4.0};      // 0.60
    BetaPosterior fast_mtp_prior{7.0, 3.0}; // 0.70
};

struct SchedulerStats {
    uint64_t steps_planned = 0;
    uint64_t steps_feedback = 0;
    uint64_t non_singleton_fsm_rejected = 0;
    uint64_t fsm_drafted = 0;
    uint64_t fsm_accepted = 0;
    uint64_t file_buf_drafted = 0;
    uint64_t file_buf_accepted = 0;
    uint64_t clm_drafted = 0;
    uint64_t clm_accepted = 0;
    uint64_t fast_mtp_drafted = 0;
    uint64_t fast_mtp_accepted = 0;
};

class UnifiedSpecScheduler {
public:
    static constexpr uint8_t kBucketClm = static_cast<uint8_t>(SchedulerConfig::kFileBufBuckets);
    static constexpr uint8_t kBucketFastMtp = static_cast<uint8_t>(SchedulerConfig::kFileBufBuckets + 1);
    static constexpr uint8_t kBucketFsm = static_cast<uint8_t>(SchedulerConfig::kFileBufBuckets + 2);

    explicit UnifiedSpecScheduler(SchedulerConfig cfg = {})
        : cfg_(cfg),
          file_buf_posteriors_(cfg.file_buf_priors),
          clm_posterior_(cfg.clm_prior),
          fast_mtp_posterior_(cfg.fast_mtp_prior) {}

    const SchedulerConfig& config() const noexcept { return cfg_; }
    VerifyCostModel& mutable_cost_model() noexcept { return cfg_.cost_model; }
    const VerifyCostModel& cost_model() const noexcept { return cfg_.cost_model; }
    const SchedulerStats& stats() const noexcept { return stats_; }

    BetaPosterior file_buf_posterior(size_t match_len) const noexcept {
        const size_t idx = file_buf_bucket(match_len);
        return file_buf_posteriors_[idx];
    }

    BetaPosterior clm_posterior() const noexcept { return clm_posterior_; }
    BetaPosterior fast_mtp_posterior() const noexcept { return fast_mtp_posterior_; }

    // Assemble optimal heterogeneous F_{t-1}-measurable draft chain:
    //   Stage A: FSM Singleton prefix (|A_t| == 1 ONLY!)
    //   Stage B: File-Buffer continuation (c_d = 0.0 ms, Beta-posterior p_hat)
    //   Stage C: CLM tail + FastMTP tail (c_d > 0)
    // Then cut at optimal k* via exact marginal-return / Dinkelbach rule.
    // For sampled drafts (!is_deterministic), p_hat passed to optimal_k_* is
    // strictly forced to the pre-sampling BetaPosterior mean (never q(sampled_tok)
    // or token identity), keeping k* strictly F_{t-1}-measurable.
    UnifiedSpecPlan plan_step(std::span<const uint32_t> context,
                              FileBufferDrafter* file_drafter,
                              std::span<const FsmCandidate> fsm_prefix = {},
                              std::span<const TailDraftCandidate> clm_tail = {},
                              std::span<const TailDraftCandidate> fast_mtp_tail = {}) {
        UnifiedSpecPlan plan;
        plan.tokens.reserve(cfg_.k_max);
        p_scratch_.clear();
        cd_scratch_.clear();
        p_scratch_.reserve(cfg_.k_max);
        cd_scratch_.reserve(cfg_.k_max);
        fb_scratch_.clear();

        // Stage A: FSM Singleton Forced Prefix (|A_t| == 1 ONLY!).
        // Never force |A_t| > 1 (preserves exact distribution per GaaD arXiv:2611.28349).
        for (const FsmCandidate& fc : fsm_prefix) {
            if (plan.tokens.size() >= cfg_.k_max) break;
            if (fc.allowed_set_size != 1) {
                plan.non_singleton_fsm_rejected += 1;
                stats_.non_singleton_fsm_rejected += 1;
                break; // cannot determine later masks without verifying this position
            }
            DraftToken dt;
            dt.token_id = fc.token_id;
            dt.source = DraftSource::FsmSingleton;
            dt.p_hat = 1.0;
            dt.draft_cost_ms = std::max(0.0, cfg_.fsm_cost_ms);
            dt.lm_head_skip = true;
            dt.state_prefill_required = true;
            dt.bucket_id = kBucketFsm;
            dt.is_deterministic = true;
            plan.tokens.push_back(dt);
            p_scratch_.push_back(dt.p_hat);
            cd_scratch_.push_back(dt.draft_cost_ms);
        }
        const size_t fsm_cand_count = plan.tokens.size();

        // Stage B: File-Buffer continuation (c_d = 0.0 ms).
        if (file_drafter && plan.tokens.size() < cfg_.k_max) {
            const size_t remaining = cfg_.k_max - plan.tokens.size();
            std::span<const uint32_t> fb_ctx = context;
            if (fsm_cand_count > 0) {
                // Build compact tail view [context suffix .. Stage A forced tokens]
                // without copying the entire prompt history.
                const size_t keep = std::min(context.size(), file_drafter->config().max_match_len);
                ctx_scratch_.clear();
                ctx_scratch_.reserve(keep + fsm_cand_count);
                ctx_scratch_.insert(ctx_scratch_.end(),
                                    context.end() - static_cast<std::ptrdiff_t>(keep),
                                    context.end());
                for (size_t i = 0; i < fsm_cand_count; ++i) {
                    ctx_scratch_.push_back(plan.tokens[i].token_id);
                }
                fb_ctx = std::span<const uint32_t>(ctx_scratch_.data(), ctx_scratch_.size());
            }

            uint32_t buf_id = 0;
            size_t match_len = 0;
            const FileBufMatchMode mode =
                file_drafter->propose_into(fb_ctx, remaining, fb_scratch_,
                                           &buf_id, nullptr, &match_len);
            plan.file_buf_mode = mode;
            plan.file_buf_id = buf_id;
            plan.file_buf_match_len = match_len;

            for (size_t j = 0; j < fb_scratch_.size() && plan.tokens.size() < cfg_.k_max; ++j) {
                const size_t proj_ml = file_drafter->projected_match_len(match_len, j);
                const uint8_t bucket = static_cast<uint8_t>(file_buf_bucket(proj_ml));
                DraftToken dt;
                dt.token_id = fb_scratch_[j];
                dt.source = DraftSource::FileBuffer;
                dt.p_hat = file_buf_posteriors_[bucket].mean();
                dt.draft_cost_ms = std::max(0.0, cfg_.file_buf_cost_ms);
                dt.lm_head_skip = false;
                dt.state_prefill_required = false;
                dt.bucket_id = bucket;
                dt.is_deterministic = true;
                plan.tokens.push_back(dt);
                p_scratch_.push_back(dt.p_hat);
                cd_scratch_.push_back(dt.draft_cost_ms);
            }
        }

        // Stage C: CLM tail then FastMTP tail (c_d > 0).
        append_tail(clm_tail, DraftSource::Clm, cfg_.clm_default_cost_ms,
                    clm_posterior_.mean(), kBucketClm, plan);
        append_tail(fast_mtp_tail, DraftSource::FastMtp, cfg_.fast_mtp_default_cost_ms,
                    fast_mtp_posterior_.mean(), kBucketFastMtp, plan);

        plan.candidate_count_before_cut = plan.tokens.size();

        // Optimal k* truncation via exact marginal-return / Dinkelbach rule.
        const size_t k_star = optimal_k_dinkelbach_exact(
            cfg_.cost_model,
            std::span<const double>(p_scratch_.data(), p_scratch_.size()),
            std::span<const double>(cd_scratch_.data(), cd_scratch_.size()));
        plan.tokens.resize(k_star);

        for (const DraftToken& dt : plan.tokens) {
            switch (dt.source) {
                case DraftSource::FsmSingleton: plan.fsm_count += 1; break;
                case DraftSource::FileBuffer:   plan.file_buf_count += 1; break;
                case DraftSource::Clm:          plan.clm_count += 1; break;
                case DraftSource::FastMtp:      plan.fast_mtp_count += 1; break;
            }
        }

        const auto p_span = std::span<const double>(p_scratch_.data(), k_star);
        const auto cd_span = std::span<const double>(cd_scratch_.data(), k_star);
        plan.expected_tokens = cfg_.cost_model.expected_tokens(p_span, k_star);
        plan.estimated_cost_ms = cfg_.cost_model.total_cost(cd_span, k_star);
        plan.estimated_tok_per_ms = (plan.estimated_cost_ms > 0.0)
                                        ? (plan.expected_tokens / plan.estimated_cost_ms)
                                        : 0.0;

        stats_.steps_planned += 1;
        stats_.fsm_drafted += plan.fsm_count;
        stats_.file_buf_drafted += plan.file_buf_count;
        stats_.clm_drafted += plan.clm_count;
        stats_.fast_mtp_drafted += plan.fast_mtp_count;
        return plan;
    }

    // Censored Beta-posterior & sticky-cursor feedback update after verify.
    //   n_accepted:               number of drafted tokens accepted in [0..plan.tokens.size()]
    //   emitted_after:            optional token emitted immediately after the accepted prefix
    //                             (correction token if n_accepted < k, bonus token if n_accepted == k)
    //   stopped_by_eos_or_budget: if true, generation ended via EOS or token budget at
    //                             position n_accepted; position n_accepted is right-censored
    //                             too and MUST NOT record a false rejection.
    // Right-censoring: positions strictly AFTER the first rejection (i > n_accepted)
    // — and position n_accepted itself when stopped_by_eos_or_budget is true —
    // are NEVER observed and MUST NOT update alpha or beta.
    void record_feedback(const UnifiedSpecPlan& plan,
                         size_t n_accepted,
                         FileBufferDrafter* file_drafter,
                         std::optional<uint32_t> emitted_after = std::nullopt,
                         bool stopped_by_eos_or_budget = false) noexcept {
        const size_t k = plan.tokens.size();
        const size_t acc = std::min(n_accepted, k);
        stats_.steps_feedback += 1;

        size_t fb_drafted = 0;
        size_t fb_accepted = 0;
        bool fb_following_known = false;
        uint32_t fb_following_tok = 0;

        for (size_t i = 0; i < k; ++i) {
            const DraftToken& dt = plan.tokens[i];
            if (dt.source == DraftSource::FileBuffer) {
                fb_drafted += 1;
            }
            if (i < acc) {
                switch (dt.source) {
                    case DraftSource::FsmSingleton:
                        stats_.fsm_accepted += 1;
                        break;
                    case DraftSource::FileBuffer:
                        stats_.file_buf_accepted += 1;
                        fb_accepted += 1;
                        file_buf_posteriors_[dt.bucket_id].observe_accept(
                            cfg_.posterior_decay, cfg_.posterior_min_mass);
                        break;
                    case DraftSource::Clm:
                        stats_.clm_accepted += 1;
                        clm_posterior_.observe_accept(
                            cfg_.posterior_decay, cfg_.posterior_min_mass);
                        break;
                    case DraftSource::FastMtp:
                        stats_.fast_mtp_accepted += 1;
                        fast_mtp_posterior_.observe_accept(
                            cfg_.posterior_decay, cfg_.posterior_min_mass);
                        break;
                }
            } else if (i == acc) {
                if (!stopped_by_eos_or_budget) {
                    // First rejected token: exact uncensored failure observation.
                    switch (dt.source) {
                        case DraftSource::FsmSingleton:
                            break; // |A_t| == 1 never rejects in valid constrained verify
                        case DraftSource::FileBuffer:
                            file_buf_posteriors_[dt.bucket_id].observe_reject(
                                cfg_.posterior_decay, cfg_.posterior_min_mass);
                            break;
                        case DraftSource::Clm:
                            clm_posterior_.observe_reject(
                                cfg_.posterior_decay, cfg_.posterior_min_mass);
                            break;
                        case DraftSource::FastMtp:
                            fast_mtp_posterior_.observe_reject(
                                cfg_.posterior_decay, cfg_.posterior_min_mass);
                            break;
                    }
                }
                // Stop updating immediately: positions i > acc (and i == acc when
                // stopped_by_eos_or_budget is true) are right-censored!
                break;
            }
        }

        // Determine the exact token following the last accepted FileBuffer token.
        if (fb_drafted > 0) {
            const size_t fb_end = plan.fsm_count + fb_drafted;
            if (fb_accepted == fb_drafted) {
                if (acc > fb_end && fb_end < k) {
                    // At least one tail token after FileBuffer was accepted.
                    fb_following_known = true;
                    fb_following_tok = plan.tokens[fb_end].token_id;
                } else if (acc == fb_end && emitted_after.has_value()) {
                    // Next token after FileBuffer is the bonus/correction token.
                    fb_following_known = true;
                    fb_following_tok = *emitted_after;
                }
            }
            if (file_drafter) {
                file_drafter->on_verify_result(
                    fb_drafted,
                    fb_accepted,
                    fb_following_known ? std::optional<uint32_t>(fb_following_tok)
                                       : std::nullopt);
            }
        }
    }

private:
    static size_t file_buf_bucket(size_t match_len) noexcept {
        if (match_len <= 1) return 0;
        if (match_len >= SchedulerConfig::kFileBufBuckets) {
            return SchedulerConfig::kFileBufBuckets - 1;
        }
        return match_len - 1;
    }

    void append_tail(std::span<const TailDraftCandidate> tail,
                     DraftSource src,
                     double default_cost_ms,
                     double default_p_hat,
                     uint8_t bucket_id,
                     UnifiedSpecPlan& plan) {
        for (const TailDraftCandidate& tc : tail) {
            if (plan.tokens.size() >= cfg_.k_max) break;
            DraftToken dt;
            dt.token_id = tc.token_id;
            dt.source = src;
            // Enforce strict F_{t-1}-measurability for sampled drafts (!is_deterministic):
            // p_hat fed to optimal_k_* MUST come solely from the pre-sampling source
            // BetaPosterior mean, NEVER from tc.p_hat (which could encode q(sampled_tok)
            // or the sampled token ID and bias the stopping decision).
            dt.p_hat = tc.is_deterministic
                           ? ((tc.p_hat >= 0.0) ? std::clamp(tc.p_hat, 0.0, 1.0) : default_p_hat)
                           : default_p_hat;
            dt.draft_cost_ms = (tc.draft_cost_ms >= 0.0) ? tc.draft_cost_ms : std::max(0.0, default_cost_ms);
            dt.lm_head_skip = false;
            dt.state_prefill_required = false;
            dt.bucket_id = bucket_id;
            dt.is_deterministic = tc.is_deterministic;
            plan.tokens.push_back(dt);
            p_scratch_.push_back(dt.p_hat);
            cd_scratch_.push_back(dt.draft_cost_ms);
        }
    }

    SchedulerConfig cfg_{};
    std::array<BetaPosterior, SchedulerConfig::kFileBufBuckets> file_buf_posteriors_{};
    BetaPosterior clm_posterior_{};
    BetaPosterior fast_mtp_posterior_{};
    SchedulerStats stats_{};

    // Reusable scratch vectors (zero steady-state heap allocations).
    std::vector<double> p_scratch_;
    std::vector<double> cd_scratch_;
    std::vector<uint32_t> fb_scratch_;
    std::vector<uint32_t> ctx_scratch_;
};

// ---------------------------------------------------------------------------
// Lossless Verification Helpers (greedy & temp > 0 across mixed sources)
// ---------------------------------------------------------------------------

// Numerically stable softmax with temperature.
// For temp <= 0, returns deterministic one-hot argmax (smallest index on tie).
inline void softmax_with_temperature(std::span<const double> logits,
                                     double temperature,
                                     std::vector<double>& out_probs) {
    out_probs.assign(logits.size(), 0.0);
    if (logits.empty()) return;
    if (temperature <= 0.0) {
        size_t best_idx = 0;
        double best_val = logits[0];
        for (size_t i = 1; i < logits.size(); ++i) {
            if (logits[i] > best_val) {
                best_val = logits[i];
                best_idx = i;
            }
        }
        out_probs[best_idx] = 1.0;
        return;
    }
    const double inv_t = 1.0 / temperature;
    double max_v = logits[0] * inv_t;
    for (size_t i = 1; i < logits.size(); ++i) {
        const double z = logits[i] * inv_t;
        if (z > max_v) max_v = z;
    }
    double sum = 0.0;
    for (size_t i = 0; i < logits.size(); ++i) {
        const double e = std::exp(logits[i] * inv_t - max_v);
        out_probs[i] = e;
        sum += e;
    }
    if (sum > 0.0) {
        const double inv_sum = 1.0 / sum;
        for (double& p : out_probs) p *= inv_sum;
    }
}

inline uint32_t argmax_index(std::span<const double> v) noexcept {
    if (v.empty()) return 0;
    size_t best = 0;
    double best_val = v[0];
    for (size_t i = 1; i < v.size(); ++i) {
        if (v[i] > best_val) {
            best_val = v[i];
            best = i;
        }
    }
    return static_cast<uint32_t>(best);
}

// Sample index from discrete distribution `probs` given uniform u in [0, 1).
inline uint32_t sample_categorical(std::span<const double> probs, double u) noexcept {
    if (probs.empty()) return 0;
    const double target = std::clamp(u, 0.0, std::nextafter(1.0, 0.0));
    double cdf = 0.0;
    uint32_t last_pos = 0;
    for (size_t i = 0; i < probs.size(); ++i) {
        if (probs[i] > 0.0) {
            last_pos = static_cast<uint32_t>(i);
            cdf += probs[i];
            if (target < cdf) return static_cast<uint32_t>(i);
        }
    }
    return last_pos;
}

// Exact acceptance probability for a single drafted token given its source,
// target distribution `target_probs`, proposal distribution `draft_q_probs`,
// and `is_deterministic`.
// Whenever `is_deterministic` is true, `source` is FsmSingleton/FileBuffer, or
// `draft_q_probs` is empty, the exact deterministic delta rule is used
// (1.0 for FsmSingleton, p_M(d) otherwise), NEVER min(1, p_M(d) / q(d)).
inline double verify_accept_prob(DraftSource source,
                                 uint32_t draft_token,
                                 std::span<const double> target_probs,
                                 std::span<const double> draft_q_probs = {},
                                 bool is_deterministic = false) noexcept {
    if (source == DraftSource::FsmSingleton) {
        // |A_t| == 1 constrained target distribution is delta_{draft_token}.
        return 1.0;
    }
    if (draft_token >= target_probs.size()) return 0.0;
    const double pm = std::max(0.0, target_probs[draft_token]);

    if (is_deterministic || source == DraftSource::FileBuffer || draft_q_probs.empty()) {
        // Deterministic proposal q = delta_d => alpha = min(1, p_M(d) / 1) = p_M(d).
        return std::clamp(pm, 0.0, 1.0);
    }
    if (draft_token >= draft_q_probs.size()) return 0.0;
    const double qd = std::max(0.0, draft_q_probs[draft_token]);
    if (qd <= 0.0) return 0.0;
    return std::min(1.0, pm / qd);
}

// Exact residual distribution upon rejection:
//   - is_deterministic / FileBuffer / delta_d:
//       r(v) = p_M(v) / (1 - p_M(d)) for v != d, 0 for v == d
//   - Sampled general q (!is_deterministic, non-empty q):
//       r(v) = (p_M(v) - q(v))_+ / sum_u (p_M(u) - q(u))_+
// Returns false iff residual mass is identically zero (e.g. p_M == q everywhere).
inline bool verify_residual_dist(DraftSource source,
                                 uint32_t draft_token,
                                 std::span<const double> target_probs,
                                 std::span<const double> draft_q_probs,
                                 std::vector<double>& out_residual,
                                 bool is_deterministic = false) {
    const size_t V = target_probs.size();
    out_residual.assign(V, 0.0);
    if (source == DraftSource::FsmSingleton) {
        return false; // |A_t| == 1 never rejects
    }

    const bool is_delta =
        (is_deterministic || source == DraftSource::FileBuffer || draft_q_probs.empty());
    double sum = 0.0;
    if (is_delta) {
        for (size_t v = 0; v < V; ++v) {
            if (v == draft_token) continue;
            const double val = std::max(0.0, target_probs[v]);
            out_residual[v] = val;
            sum += val;
        }
    } else {
        for (size_t v = 0; v < V; ++v) {
            const double qv = (v < draft_q_probs.size()) ? std::max(0.0, draft_q_probs[v]) : 0.0;
            const double val = std::max(0.0, target_probs[v] - qv);
            out_residual[v] = val;
            sum += val;
        }
    }
    if (sum <= 0.0) return false;
    const double inv_sum = 1.0 / sum;
    for (double& x : out_residual) x *= inv_sum;
    return true;
}

struct VerifyStepData {
    // Normalized target probability distribution p_M(. | prefix, accepted_drafts_before_i).
    // Note: for temperature <= 0, raw probabilities or logits work identically via argmax.
    std::span<const double> target_probs;
    // Proposal distribution q_i for Clm/FastMtp; empty => Dirac delta_{d_i}.
    std::span<const double> draft_q_probs{};
};

struct UnifiedVerifyResult {
    std::vector<uint32_t> emitted_tokens; // length = accepted_drafts + 1
    size_t accepted_drafts = 0;           // in [0 .. plan.tokens.size()]
    bool all_accepted = false;
    size_t lm_head_skips = 0;
    size_t state_prefills = 0;
};

// Lossless verification across a mixed FsmSingleton + FileBuffer + Clm + FastMtp chain.
//   temperature <= 0.0: exact greedy argmax verification.
//   temperature >  0.0: exact speculative sampling using caller RNG returning u in [0, 1).
//
// `verify_steps` must have length == plan.tokens.size() + 1 (last entry is the
// bonus token distribution after all k drafts are accepted). Note that for
// FsmSingleton positions, `verify_steps[i].target_probs` is ignored because
// |A_t| == 1 uniquely constrains the target distribution to delta_{d_i}.
template <typename UniformRngFn>
inline UnifiedVerifyResult verify_unified_chain(const UnifiedSpecPlan& plan,
                                                std::span<const VerifyStepData> verify_steps,
                                                double temperature,
                                                UniformRngFn&& next_u01) {
    UnifiedVerifyResult res;
    const size_t k = plan.tokens.size();
    res.emitted_tokens.reserve(k + 1);
    if (verify_steps.size() < k + 1) {
        return res;
    }

    std::vector<double> residual;
    for (size_t i = 0; i < k; ++i) {
        const DraftToken& dt = plan.tokens[i];
        const VerifyStepData& step = verify_steps[i];

        if (dt.source == DraftSource::FsmSingleton) {
            if (dt.lm_head_skip) res.lm_head_skips += 1;
            if (dt.state_prefill_required) res.state_prefills += 1;
            res.emitted_tokens.push_back(dt.token_id);
            res.accepted_drafts += 1;
            continue;
        }

        if (temperature <= 0.0) {
            // Greedy mode: accept iff draft matches exact target argmax.
            const uint32_t greedy_tok = argmax_index(step.target_probs);
            if (dt.token_id == greedy_tok) {
                res.emitted_tokens.push_back(dt.token_id);
                res.accepted_drafts += 1;
            } else {
                res.emitted_tokens.push_back(greedy_tok);
                res.all_accepted = false;
                return res;
            }
            continue;
        }

        // Exact sampling mode (temp > 0): target_probs are assumed already temp-scaled.
        // Deterministic drafts (is_deterministic=true or FileBuffer) MUST ignore any
        // attached draft_q_probs and use the exact Dirac delta rule (never min(1, p/q)).
        const bool effective_det =
            dt.is_deterministic || dt.source == DraftSource::FileBuffer;
        const std::span<const double> effective_q =
            effective_det ? std::span<const double>{} : step.draft_q_probs;
        const double alpha = verify_accept_prob(
            dt.source, dt.token_id, step.target_probs, effective_q, effective_det);
        const double u = std::clamp(static_cast<double>(next_u01()), 0.0, std::nextafter(1.0, 0.0));
        if (u < alpha) {
            res.emitted_tokens.push_back(dt.token_id);
            res.accepted_drafts += 1;
        } else {
            if (verify_residual_dist(dt.source, dt.token_id, step.target_probs,
                                     effective_q, residual, effective_det)) {
                const double u_res = static_cast<double>(next_u01());
                res.emitted_tokens.push_back(sample_categorical(residual, u_res));
            } else {
                res.emitted_tokens.push_back(sample_categorical(step.target_probs, next_u01()));
            }
            res.all_accepted = false;
            return res;
        }
    }

    // All k drafts accepted -> emit bonus token from p_M(. | prefix, d_1..d_k).
    res.all_accepted = true;
    const VerifyStepData& bonus = verify_steps[k];
    if (temperature <= 0.0) {
        res.emitted_tokens.push_back(argmax_index(bonus.target_probs));
    } else {
        res.emitted_tokens.push_back(sample_categorical(bonus.target_probs, next_u01()));
    }
    return res;
}

} // namespace nemochonk
} // namespace hf
