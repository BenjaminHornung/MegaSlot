#pragma once

// Wave-86 T4: Agentic Multi-Turn Warm-Prefix TTFT & Medium-Chunk Prefill Turbo.
//
// Pure C++20 header (ZERO CUDA/HIP dependency) so CPU unit tests compile cleanly
// under ASan/UBSan/LSan and NemoChonkEngine includes it directly.
//
// Gated behind default-off NEFON_AGENTIC_TTFT_TURBO=0 (0 B RAM, 0 B VRAM, 0 extra
// GPU launches when disabled).
//
// Addresses the 4 verified TTFT bottlenecks in real Studio & Pi tool loops on 8c29626:
//   1. Mid-turn synchronous snapshot + chunk split before Token 0:
//      `eval_prefill_impl` splits incremental turns crossing a 256-token boundary into
//      two passes and runs synchronous `save_prefix_boundaries` + state D2H + manifest
//      I/O before Token 0's LM-head / SSE emission. For medium incremental turns
//      (rem <= NEFON_AGENTIC_SINGLE_PASS_TAIL_MAX, default 512) without explicit client
//      cache_control breakpoints, run one unsplit pass (preserving superbatch at m=512)
//      and persist KV blocks asynchronously / after Token 0 is already on the wire.
//   2. Sub-block tail loss (avg 127.5 tokens wasted per tool turn on [THINK] strip):
//      `HotTailSnapshotRing` caches up to N (default 8, <= 384 MiB DDR5, 0 B VRAM)
//      exact unaligned prompt-end snapshots (GDP + conv + optional V4 wire + MTP
//      trunk hidden + <= 255 tail KV/idx rows), keyed strictly by:
//        - `prefix_seed_hash` (includes model_fp_hash_ / NEFON_PREFIX_FP_OVERRIDE,
//          opdiag, DIG-MTP, V4 class/seed, runtime LoRA, atomic tool pins),
//        - `decensor_hash` (belt-and-suspenders against XOR cancellation),
//        - `v4_class_id` (plus optional wire validation callback before restore),
//        - full-block chain hashes + exact token `memcmp` over [0, full_pos),
//        - exact OpticPak/Omni multimodal block digests (incl. tail block) and
//          clipped media spans (P0-5 screenshot collision immunity).
//      Also works when `hot_vram_tier_tokens_ > 0` disables `session_parking_enabled_`.
//   3. Multi-tab A <-> B fast-lookup hash thrashing:
//      `MultiChainFastHashCache` keeps up to 8 recent prefix hash chains in DDR5
//      so alternating Studio tabs avoid re-running BLAKE3-128 across 200-2,000 blocks.
//   4. State-ring LRU inversion (Audit2b B):
//      `touch_chain_root_last_locked` in `nemochonk_engine.cu` splits KV (root-newest)
//      vs state (deepest-newest) when turbo is active so multi-tab eviction preserves
//      each tab's deepest state checkpoint in RAM.

#include "prefix_hash.hpp"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace hf {
namespace nemochonk {
namespace agentic_ttft {

inline constexpr int kBlockTokens = 256;
inline constexpr int kDefaultHotRingSlots = 8;
inline constexpr int kMaxHotRingSlots = 32;
inline constexpr size_t kDefaultHotRingMaxMiB = 384u;
inline constexpr size_t kMaxHotRingMaxMiB = 4096u;
inline constexpr int kDefaultSinglePassTailMax = 512;
inline constexpr int kMaxSinglePassTailMax = 2048;
inline constexpr int kDefaultFastHashSlots = 8;
inline constexpr size_t kDefaultFastHashMaxBlocks = 8192u; // 2M tokens (~16 MiB)

// ============================================================================
// Pure env / policy helpers
// ============================================================================

inline bool parse_bool_str(const char* s, bool default_val) noexcept {
    if (!s || !s[0]) return default_val;
    while (*s && std::isspace(static_cast<unsigned char>(*s))) ++s;
    if (!*s) return default_val;
    std::string low;
    for (const char* p = s; *p && !std::isspace(static_cast<unsigned char>(*p)); ++p) {
        low.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*p))));
    }
    if (low == "0" || low == "off" || low == "false" || low == "no") return false;
    if (low == "1" || low == "on" || low == "true" || low == "yes") return true;
    return std::atoi(low.c_str()) != 0;
}

inline int parse_int_clamped(const char* s, int default_val, int lo, int hi) noexcept {
    if (!s || !s[0]) return default_val;
    while (*s && std::isspace(static_cast<unsigned char>(*s))) ++s;
    if (!*s) return default_val;
    char* end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (end == s) return default_val;
    if (v < static_cast<long>(lo)) return lo;
    if (v > static_cast<long>(hi)) return hi;
    return static_cast<int>(v);
}

inline bool resolve_agentic_ttft_turbo(const char* env_val) noexcept {
    return parse_bool_str(env_val, false);
}

inline int resolve_hot_snapshot_ring_slots(bool turbo_on, const char* env_val) noexcept {
    if (!turbo_on) return 0;
    return parse_int_clamped(env_val, kDefaultHotRingSlots, 0, kMaxHotRingSlots);
}

inline size_t resolve_hot_snapshot_budget_bytes(bool turbo_on, const char* env_val) noexcept {
    if (!turbo_on) return 0u;
    const int mib = parse_int_clamped(
        env_val, static_cast<int>(kDefaultHotRingMaxMiB), 0, static_cast<int>(kMaxHotRingMaxMiB));
    return static_cast<size_t>(mib) << 20;
}

inline int resolve_single_pass_tail_max_tokens(bool turbo_on, const char* env_val) noexcept {
    if (!turbo_on) return 0;
    return parse_int_clamped(env_val, kDefaultSinglePassTailMax, 0, kMaxSinglePassTailMax);
}

// Skip splitting a warm-prefix medium incremental turn at `final_aligned_pos` purely to
// run synchronous save_prefix_boundaries() before Token 0.
// Preserves explicit client cache_control breakpoints verbatim.
inline constexpr bool should_skip_mid_turn_prefix_split(
    bool turbo_on,
    int prefill_start_pos,
    int rem_tokens,
    bool has_explicit_breakpoints,
    int max_single_pass_tokens) noexcept
{
    return turbo_on &&
           prefill_start_pos > 0 &&
           rem_tokens > 0 &&
           max_single_pass_tokens > 0 &&
           rem_tokens <= max_single_pass_tokens &&
           !has_explicit_breakpoints;
}

// Wave-108: defer end-of-prefill prompt boundary sync on short/medium fresh prompts
// (prefill_start_pos == 0, rem_tokens in (256, max_short_tokens]) until after Token-0
// logits return so Pass 1 does not stall mid-prompt on cudaStreamSynchronize + D2H state copy.
// Explicit cache_control breakpoints are always preserved verbatim.
inline constexpr bool should_skip_short_prompt_prefix_split(
    bool async_short_on,
    int prefill_start_pos,
    int rem_tokens,
    bool has_explicit_breakpoints,
    int max_short_tokens) noexcept
{
    return async_short_on &&
           prefill_start_pos == 0 &&
           rem_tokens > kBlockTokens &&
           max_short_tokens > 0 &&
           rem_tokens <= max_short_tokens &&
           !has_explicit_breakpoints;
}

// Domain-separated tail hash mixing (when caller supplies a chain_block_fn or fallback).
constexpr uint64_t tail_splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

inline Hash128 compute_tail_hash_pure(
    const Hash128& base_hash,
    const int64_t* tail_tokens,
    int tail_len,
    const Hash128& tail_omni_digest = {}) noexcept
{
    if (tail_len <= 0 && tail_omni_digest.is_zero()) return base_hash;
    uint64_t h1 = base_hash.hi ^ 0x5441494C48415348ULL; // "TAILHASH"
    uint64_t h2 = base_hash.lo ^ tail_splitmix64(static_cast<uint64_t>(std::max(0, tail_len)));
    for (int i = 0; i < tail_len; ++i) {
        const uint64_t t = static_cast<uint64_t>(tail_tokens[i]);
        h1 = tail_splitmix64(h1 ^ (t + static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ULL));
        h2 = tail_splitmix64(h2 ^ (t ^ (h1 >> 17)));
    }
    if (!tail_omni_digest.is_zero()) {
        h1 = tail_splitmix64(h1 ^ tail_omni_digest.hi ^ 0x4F4D4E495441494CULL); // "OMNITAIL"
        h2 = tail_splitmix64(h2 ^ tail_omni_digest.lo ^ 0xD1B54A32D192ED03ULL);
    }
    return Hash128{h1, h2};
}

// ============================================================================
// Multimodal isolation (P0-5: OpticPak / Omni media spans + block digests)
// ============================================================================

struct HotMediaSpan {
    int32_t seq_start = 0;
    int32_t seq_len = 0;
    Hash128 content_hash{};
    Hash128 projector_hash{};

    bool operator==(const HotMediaSpan& o) const noexcept {
        return seq_start == o.seq_start && seq_len == o.seq_len &&
               content_hash == o.content_hash && projector_hash == o.projector_hash;
    }
};

// Strict multimodal match across [0, prefix_len), covering ALL full blocks AND
// any partial tail block overlapping [n_full * 256, prefix_len) plus clipped spans.
inline bool hot_media_prefix_matches(
    const std::vector<Hash128>* cached_omni,
    const std::vector<HotMediaSpan>* cached_spans,
    int prefix_len,
    const std::vector<Hash128>* req_omni,
    const std::vector<HotMediaSpan>* req_spans) noexcept
{
    if (prefix_len <= 0) return true;
    const int n_blks_cover = (prefix_len + kBlockTokens - 1) / kBlockTokens;

    auto has_media_before = [&](const std::vector<Hash128>* omni,
                                const std::vector<HotMediaSpan>* spans) noexcept -> bool {
        if (spans) {
            for (const auto& s : *spans) {
                if (s.seq_start < prefix_len && s.seq_len > 0) return true;
            }
        }
        if (omni) {
            for (int b = 0; b < n_blks_cover && static_cast<size_t>(b) < omni->size(); ++b) {
                if (!(*omni)[static_cast<size_t>(b)].is_zero()) return true;
            }
        }
        return false;
    };

    const bool c_has = has_media_before(cached_omni, cached_spans);
    const bool r_has = has_media_before(req_omni, req_spans);
    if (!c_has && !r_has) return true;
    if (c_has != r_has) return false;

    // 1. Compare every 256-tok block digest overlapping [0, prefix_len) — including partial tail block!
    for (int b = 0; b < n_blks_cover; ++b) {
        const Hash128 cm = (cached_omni && static_cast<size_t>(b) < cached_omni->size())
            ? (*cached_omni)[static_cast<size_t>(b)] : Hash128{};
        const Hash128 rm = (req_omni && static_cast<size_t>(b) < req_omni->size())
            ? (*req_omni)[static_cast<size_t>(b)] : Hash128{};
        if (!(cm == rm)) return false;
    }

    // 2. Compare exact clipped media spans inside [0, prefix_len).
    auto count_spans = [&](const std::vector<HotMediaSpan>* spans) noexcept -> size_t {
        if (!spans) return 0u;
        size_t n = 0u;
        for (const auto& s : *spans) {
            if (s.seq_start < prefix_len && s.seq_len > 0) ++n;
        }
        return n;
    };
    const size_t c_cnt = count_spans(cached_spans);
    const size_t r_cnt = count_spans(req_spans);
    if (c_cnt != r_cnt) return false;
    if (c_cnt == 0u) return true;

    size_t ri = 0u;
    for (const auto& cs : *cached_spans) {
        if (cs.seq_start >= prefix_len || cs.seq_len <= 0) continue;
        while (ri < req_spans->size() &&
               ((*req_spans)[ri].seq_start >= prefix_len || (*req_spans)[ri].seq_len <= 0)) {
            ++ri;
        }
        if (ri >= req_spans->size()) return false;
        const auto& rs = (*req_spans)[ri++];
        const int c_end = std::min(cs.seq_start + cs.seq_len, prefix_len);
        const int r_end = std::min(rs.seq_start + rs.seq_len, prefix_len);
        if (cs.seq_start != rs.seq_start || c_end != r_end ||
            !(cs.content_hash == rs.content_hash) ||
            !(cs.projector_hash == rs.projector_hash)) {
            return false;
        }
    }
    return true;
}

// ============================================================================
// HotTailSnapshotRing (in-RAM DDR5 multi-branch unaligned snapshot ring)
// ============================================================================

struct HotTailKey {
    Hash128 prefix_seed_hash{}; // model_fp_hash_ (incl. NEFON_PREFIX_FP_OVERRIDE) ^ adapter ^ pins ^ v4_hash
    Hash128 decensor_hash{};    // explicit belt-and-suspenders isolation
    uint64_t v4_class_id = 0;   // active V4 prefix class ID (0 when non-V4)
    int32_t full_pos = 0;
    int32_t n_full_blocks = 0;
    int32_t tail_tokens = 0;
    Hash128 tail_hash{};

    bool operator==(const HotTailKey& o) const noexcept {
        return prefix_seed_hash == o.prefix_seed_hash &&
               decensor_hash == o.decensor_hash &&
               v4_class_id == o.v4_class_id &&
               full_pos == o.full_pos &&
               n_full_blocks == o.n_full_blocks &&
               tail_tokens == o.tail_tokens &&
               tail_hash == o.tail_hash;
    }
};

struct HotTailEntry {
    HotTailKey key{};
    std::vector<Hash128> chain_hashes;
    std::vector<int64_t> history;
    std::vector<Hash128> omni_digests;
    std::vector<HotMediaSpan> media_spans;
    std::shared_ptr<std::vector<uint8_t>> state_bytes;
    std::vector<uint8_t> tail_rows;
    size_t tail_kv_bytes = 0;
    size_t tail_idx_bytes = 0;
    size_t tail_mtp_kv_bytes = 0;
    size_t tail_mtp_idx_bytes = 0;
    bool tail_mtp_kv_present = false;
    bool tail_mtp_idx_present = false;
    int32_t mtp_kv_pos = 0;
    uint8_t lora_phase = 0;
    bool decensor_think = false;
    uint64_t last_use = 0;
    uint64_t hits = 0;

    size_t accounted_bytes() const noexcept {
        size_t total = 0u;
        if (state_bytes) total += state_bytes->size();
        total += tail_rows.size();
        total += chain_hashes.size() * sizeof(Hash128);
        total += history.size() * sizeof(int64_t);
        total += omni_digests.size() * sizeof(Hash128);
        total += media_spans.size() * sizeof(HotMediaSpan);
        return total;
    }
};

struct HotTailRingStats {
    bool enabled = false;
    int max_slots = 0;
    int live_slots = 0;
    size_t max_bytes = 0;
    size_t used_bytes = 0;
    uint64_t saves = 0;
    uint64_t updates = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t evictions = 0;
    uint64_t rejected_oversize = 0;
    uint64_t rejected_media = 0;
    uint64_t rejected_seed = 0;
    uint64_t rejected_v4 = 0;
    uint64_t saved_tail_tokens = 0;
};

class HotTailSnapshotRing {
public:
    HotTailSnapshotRing() = default;

    void configure(int max_slots, size_t max_bytes) {
        clear();
        max_slots_ = std::clamp(max_slots, 0, kMaxHotRingSlots);
        max_bytes_ = (max_slots_ > 0) ? max_bytes : 0u;
    }

    bool enabled() const noexcept { return max_slots_ > 0 && max_bytes_ > 0u; }
    int max_slots() const noexcept { return max_slots_; }
    size_t max_bytes() const noexcept { return max_bytes_; }
    size_t live_slots() const noexcept { return entries_.size(); }
    size_t used_bytes() const noexcept { return used_bytes_; }

    void clear() noexcept {
        entries_.clear();
        used_bytes_ = 0u;
        clock_ = 0u;
        saves_ = 0u;
        updates_ = 0u;
        hits_ = 0u;
        misses_ = 0u;
        evictions_ = 0u;
        rejected_oversize_ = 0u;
        rejected_media_ = 0u;
        rejected_seed_ = 0u;
        rejected_v4_ = 0u;
        saved_tail_tokens_ = 0u;
    }

    HotTailRingStats stats() const noexcept {
        HotTailRingStats s;
        s.enabled = enabled();
        s.max_slots = max_slots_;
        s.live_slots = static_cast<int>(entries_.size());
        s.max_bytes = max_bytes_;
        s.used_bytes = used_bytes_;
        s.saves = saves_;
        s.updates = updates_;
        s.hits = hits_;
        s.misses = misses_;
        s.evictions = evictions_;
        s.rejected_oversize = rejected_oversize_;
        s.rejected_media = rejected_media_;
        s.rejected_seed = rejected_seed_;
        s.rejected_v4 = rejected_v4_;
        s.saved_tail_tokens = saved_tail_tokens_;
        return s;
    }

    // Insert or refresh a snapshot entry. Returns false if disabled, invalid, or
    // larger than max_bytes_ (leaving existing entries untouched).
    bool put(HotTailEntry entry) {
        if (!enabled()) return false;
        if (entry.key.full_pos <= 0 ||
            entry.key.n_full_blocks != entry.key.full_pos / kBlockTokens ||
            entry.key.tail_tokens != entry.key.full_pos % kBlockTokens ||
            entry.history.size() != static_cast<size_t>(entry.key.full_pos) ||
            entry.chain_hashes.size() != static_cast<size_t>(entry.key.n_full_blocks) ||
            !entry.state_bytes || entry.state_bytes->empty()) {
            return false;
        }
        const size_t new_bytes = entry.accounted_bytes();
        if (new_bytes == 0u || new_bytes > max_bytes_) {
            ++rejected_oversize_;
            return false;
        }

        // Exact-identity replacement (updates in place, zero duplicate slot).
        for (size_t i = 0; i < entries_.size(); ++i) {
            const auto& cur = entries_[i];
            if (!(cur.key == entry.key)) continue;
            if (std::memcmp(cur.history.data(), entry.history.data(),
                            cur.history.size() * sizeof(int64_t)) != 0) {
                continue;
            }
            if (!hot_media_prefix_matches(
                    cur.omni_digests.empty() ? nullptr : &cur.omni_digests,
                    cur.media_spans.empty() ? nullptr : &cur.media_spans,
                    cur.key.full_pos,
                    entry.omni_digests.empty() ? nullptr : &entry.omni_digests,
                    entry.media_spans.empty() ? nullptr : &entry.media_spans)) {
                continue;
            }
            const size_t old_bytes = cur.accounted_bytes();
            used_bytes_ -= old_bytes;
            entries_.erase(entries_.begin() + static_cast<std::ptrdiff_t>(i));
            evict_until_fits(new_bytes, /*reserve_slot=*/true);
            entry.last_use = ++clock_;
            used_bytes_ += new_bytes;
            entries_.push_back(std::move(entry));
            ++updates_;
            return true;
        }

        evict_until_fits(new_bytes, /*reserve_slot=*/true);
        if (entries_.size() >= static_cast<size_t>(max_slots_) ||
            used_bytes_ > max_bytes_ - new_bytes) {
            return false;
        }
        entry.last_use = ++clock_;
        used_bytes_ += new_bytes;
        entries_.push_back(std::move(entry));
        ++saves_;
        return true;
    }

    // Returns index of best matching snapshot >= min_hit_tokens and <= max_restore_tokens, or -1.
    // `blocks_ok(entry)` verifies full KV blocks [0..n_full_blocks) exist in RAM/disk/resident.
    // `state_ok(entry)` validates V4 wire envelope / shape before accepting a match.
    template <typename BlocksOkFn, typename StateOkFn>
    int find_best_match_idx(
        const Hash128& prefix_seed_hash,
        const Hash128& decensor_hash,
        uint64_t v4_class_id,
        const int64_t* tokens,
        int max_restore_tokens,
        int min_hit_tokens,
        const std::vector<Hash128>* req_omni,
        const std::vector<HotMediaSpan>* req_spans,
        BlocksOkFn&& blocks_ok,
        StateOkFn&& state_ok,
        bool record_stats = true) const
    {
        if (!enabled() || !tokens || max_restore_tokens <= 0) {
            return -1;
        }
        const int req_min = std::max(1, min_hit_tokens);
        int best_idx = -1;
        int best_pos = 0;
        uint64_t best_use = 0;
        bool saw_seed_rej = false;
        bool saw_media_rej = false;
        bool saw_v4_rej = false;

        for (size_t i = 0; i < entries_.size(); ++i) {
            const auto& e = entries_[i];
            if (e.key.full_pos < req_min || e.key.full_pos > max_restore_tokens) continue;
            if (!(e.key.prefix_seed_hash == prefix_seed_hash) ||
                !(e.key.decensor_hash == decensor_hash)) {
                saw_seed_rej = true;
                continue;
            }
            if (e.key.v4_class_id != v4_class_id) {
                saw_v4_rej = true;
                continue;
            }
            const size_t nbytes = static_cast<size_t>(e.key.full_pos) * sizeof(int64_t);
            if (std::memcmp(e.history.data(), tokens, nbytes) != 0) continue;
            if (!hot_media_prefix_matches(
                    e.omni_digests.empty() ? nullptr : &e.omni_digests,
                    e.media_spans.empty() ? nullptr : &e.media_spans,
                    e.key.full_pos,
                    req_omni,
                    req_spans)) {
                saw_media_rej = true;
                continue;
            }
            if (!state_ok(e)) {
                saw_v4_rej = true;
                continue;
            }
            if (!blocks_ok(e)) continue;

            if (e.key.full_pos > best_pos ||
                (e.key.full_pos == best_pos && e.last_use > best_use)) {
                best_idx = static_cast<int>(i);
                best_pos = e.key.full_pos;
                best_use = e.last_use;
            }
        }

        if (record_stats) {
            if (best_idx >= 0) {
                auto& e = entries_[static_cast<size_t>(best_idx)];
                e.last_use = ++clock_;
                ++e.hits;
                ++hits_;
                saved_tail_tokens_ += static_cast<uint64_t>(e.key.tail_tokens);
            } else {
                ++misses_;
                if (saw_seed_rej) ++rejected_seed_;
                if (saw_media_rej) ++rejected_media_;
                if (saw_v4_rej) ++rejected_v4_;
            }
        }
        return best_idx;
    }

    const HotTailEntry* at(int idx) const noexcept {
        if (idx < 0 || static_cast<size_t>(idx) >= entries_.size()) return nullptr;
        return &entries_[static_cast<size_t>(idx)];
    }

    // Convenience check for probe/match_len queries (does not mutate LRU or hit stats).
    template <typename BlocksOkFn, typename StateOkFn>
    int probe_longest_match_tokens(
        const Hash128& prefix_seed_hash,
        const Hash128& decensor_hash,
        uint64_t v4_class_id,
        const int64_t* tokens,
        int max_restore_tokens,
        int min_hit_tokens,
        const std::vector<Hash128>* req_omni,
        const std::vector<HotMediaSpan>* req_spans,
        BlocksOkFn&& blocks_ok,
        StateOkFn&& state_ok) const
    {
        const int idx = find_best_match_idx(
            prefix_seed_hash, decensor_hash, v4_class_id,
            tokens, max_restore_tokens, min_hit_tokens,
            req_omni, req_spans,
            std::forward<BlocksOkFn>(blocks_ok),
            std::forward<StateOkFn>(state_ok),
            /*record_stats=*/false);
        return (idx >= 0) ? entries_[static_cast<size_t>(idx)].key.full_pos : 0;
    }

private:
    void evict_until_fits(size_t incoming_bytes, bool reserve_slot) noexcept {
        const size_t slot_cap = reserve_slot
            ? static_cast<size_t>(std::max(0, max_slots_ - 1))
            : static_cast<size_t>(max_slots_);
        while (!entries_.empty() &&
               (entries_.size() > slot_cap || used_bytes_ > max_bytes_ - std::min(max_bytes_, incoming_bytes))) {
            size_t victim = 0u;
            uint64_t oldest = entries_[0].last_use;
            for (size_t i = 1u; i < entries_.size(); ++i) {
                if (entries_[i].last_use < oldest) {
                    oldest = entries_[i].last_use;
                    victim = i;
                }
            }
            used_bytes_ -= entries_[victim].accounted_bytes();
            entries_.erase(entries_.begin() + static_cast<std::ptrdiff_t>(victim));
            ++evictions_;
        }
    }

    int max_slots_ = 0;
    size_t max_bytes_ = 0u;
    size_t used_bytes_ = 0u;
    mutable uint64_t clock_ = 0u;
    mutable uint64_t saves_ = 0u;
    mutable uint64_t updates_ = 0u;
    mutable uint64_t hits_ = 0u;
    mutable uint64_t misses_ = 0u;
    mutable uint64_t evictions_ = 0u;
    mutable uint64_t rejected_oversize_ = 0u;
    mutable uint64_t rejected_media_ = 0u;
    mutable uint64_t rejected_seed_ = 0u;
    mutable uint64_t rejected_v4_ = 0u;
    mutable uint64_t saved_tail_tokens_ = 0u;
    mutable std::vector<HotTailEntry> entries_;
};

// ============================================================================
// MultiChainFastHashCache (prevents A <-> B BLAKE3-128 thrashing across tabs)
// ============================================================================

class MultiChainFastHashCache {
public:
    MultiChainFastHashCache() = default;

    void configure(int max_slots, size_t max_total_blocks = kDefaultFastHashMaxBlocks) {
        clear();
        max_slots_ = std::clamp(max_slots, 0, 32);
        max_total_blocks_ = (max_slots_ > 0) ? max_total_blocks : 0u;
    }

    bool enabled() const noexcept { return max_slots_ > 0 && max_total_blocks_ > 0u; }
    size_t live_slots() const noexcept { return chains_.size(); }
    size_t total_blocks() const noexcept { return total_blocks_; }
    uint64_t reused_blocks() const noexcept { return reused_blocks_; }
    uint64_t hashed_blocks() const noexcept { return hashed_blocks_; }

    void clear() noexcept {
        chains_.clear();
        total_blocks_ = 0u;
        clock_ = 0u;
        reused_blocks_ = 0u;
        hashed_blocks_ = 0u;
    }

    // Resolves block hashes [0..max_blocks), reusing the longest matching cached chain
    // for `(state_hash, model_fp_hash)` via exact token + omni_digest memcmp.
    template <typename ChainBlockFn>
    void resolve(
        const Hash128& state_hash,
        const Hash128& model_fp_hash,
        const Hash128& seed_hash,
        const int64_t* tokens,
        int max_blocks,
        const std::vector<Hash128>* omni_digests,
        std::vector<Hash128>& out_hashes,
        ChainBlockFn&& chain_block) const
    {
        out_hashes.resize(static_cast<size_t>(std::max(0, max_blocks)));
        if (max_blocks <= 0 || !tokens) return;

        const size_t blk_bytes = static_cast<size_t>(kBlockTokens) * sizeof(int64_t);
        int best_idx = -1;
        int best_matched = 0;

        if (enabled()) {
            for (size_t i = 0; i < chains_.size(); ++i) {
                const auto& c = chains_[i];
                if (!(c.state_hash == state_hash) || !(c.model_fp_hash == model_fp_hash)) continue;
                int matched = 0;
                const int lim = std::min(max_blocks, static_cast<int>(c.hashes.size()));
                for (int b = 0; b < lim; ++b) {
                    const size_t tok_off = static_cast<size_t>(b) * static_cast<size_t>(kBlockTokens);
                    const Hash128 md = (omni_digests && static_cast<size_t>(b) < omni_digests->size())
                        ? (*omni_digests)[static_cast<size_t>(b)] : Hash128{};
                    const Hash128 prev_md = (static_cast<size_t>(b) < c.omni_digests.size())
                        ? c.omni_digests[static_cast<size_t>(b)] : Hash128{};
                    if (!(md == prev_md)) break;
                    if (c.tokens.size() < tok_off + static_cast<size_t>(kBlockTokens)) break;
                    if (std::memcmp(tokens + tok_off, c.tokens.data() + tok_off, blk_bytes) != 0) break;
                    matched = b + 1;
                }
                if (matched > best_matched) {
                    best_matched = matched;
                    best_idx = static_cast<int>(i);
                }
            }
        }

        Hash128 h = seed_hash;
        if (best_idx >= 0 && best_matched > 0) {
            auto& c = chains_[static_cast<size_t>(best_idx)];
            c.last_use = ++clock_;
            for (int b = 0; b < best_matched; ++b) {
                out_hashes[static_cast<size_t>(b)] = c.hashes[static_cast<size_t>(b)];
            }
            h = out_hashes[static_cast<size_t>(best_matched - 1)];
            reused_blocks_ += static_cast<uint64_t>(best_matched);
        }
        for (int b = best_matched; b < max_blocks; ++b) {
            const size_t tok_off = static_cast<size_t>(b) * static_cast<size_t>(kBlockTokens);
            const Hash128 md = (omni_digests && static_cast<size_t>(b) < omni_digests->size())
                ? (*omni_digests)[static_cast<size_t>(b)] : Hash128{};
            h = chain_block(h, tokens + tok_off, kBlockTokens, md);
            out_hashes[static_cast<size_t>(b)] = h;
            ++hashed_blocks_;
        }
    }

    // Store or extend a validated chain snapshot [0..total_blocks).
    void record_chain(
        const Hash128& state_hash,
        const Hash128& model_fp_hash,
        const int64_t* tokens,
        const std::vector<Hash128>& hashes,
        const std::vector<Hash128>* omni_digests)
    {
        if (!enabled() || !tokens || hashes.empty()) return;
        const size_t n_blks = hashes.size();
        if (n_blks > max_total_blocks_) return;

        // Extend matching chain in place when prefix matches.
        for (size_t i = 0; i < chains_.size(); ++i) {
            auto& c = chains_[i];
            if (!(c.state_hash == state_hash) || !(c.model_fp_hash == model_fp_hash)) continue;
            const size_t cmp = std::min(c.hashes.size(), n_blks);
            bool prefix_same = (cmp > 0u) && (c.hashes[cmp - 1u] == hashes[cmp - 1u]);
            if (!prefix_same) continue;
            // Verify block 0 matches too (guard against any caller misuse).
            if (c.hashes[0] != hashes[0]) continue;
            if (n_blks <= c.hashes.size()) {
                c.last_use = ++clock_;
                return;
            }
            const size_t add_blks = n_blks - c.hashes.size();
            evict_until_fits(add_blks, /*keep_idx=*/static_cast<int>(i));
            // Re-find after eviction in case indices shifted (keep_idx was protected, so search by hash).
            for (auto& cc : chains_) {
                if (cc.state_hash == state_hash && cc.model_fp_hash == model_fp_hash &&
                    !cc.hashes.empty() && cc.hashes[0] == hashes[0] &&
                    cc.hashes.size() < n_blks &&
                    cc.hashes.back() == hashes[cc.hashes.size() - 1u]) {
                    const size_t old_blks = cc.hashes.size();
                    const size_t grow_blks = n_blks - old_blks;
                    if (total_blocks_ > max_total_blocks_ || grow_blks > max_total_blocks_ - total_blocks_) {
                        return;
                    }
                    cc.hashes = hashes;
                    cc.tokens.resize(n_blks * static_cast<size_t>(kBlockTokens));
                    std::memcpy(
                        cc.tokens.data() + old_blks * static_cast<size_t>(kBlockTokens),
                        tokens + old_blks * static_cast<size_t>(kBlockTokens),
                        grow_blks * static_cast<size_t>(kBlockTokens) * sizeof(int64_t));
                    cc.omni_digests.assign(n_blks, Hash128{});
                    if (omni_digests) {
                        const size_t copy_n = std::min(n_blks, omni_digests->size());
                        for (size_t b = 0; b < copy_n; ++b) cc.omni_digests[b] = (*omni_digests)[b];
                    }
                    total_blocks_ += grow_blks;
                    cc.last_use = ++clock_;
                    return;
                }
            }
        }

        evict_until_fits(n_blks, /*keep_idx=*/-1, /*reserve_slot=*/true);
        if (chains_.size() >= static_cast<size_t>(max_slots_) ||
            total_blocks_ + n_blks > max_total_blocks_) {
            return;
        }
        CachedChain nc;
        nc.state_hash = state_hash;
        nc.model_fp_hash = model_fp_hash;
        nc.hashes = hashes;
        nc.tokens.assign(tokens, tokens + n_blks * static_cast<size_t>(kBlockTokens));
        nc.omni_digests.assign(n_blks, Hash128{});
        if (omni_digests) {
            const size_t copy_n = std::min(n_blks, omni_digests->size());
            for (size_t b = 0; b < copy_n; ++b) nc.omni_digests[b] = (*omni_digests)[b];
        }
        nc.last_use = ++clock_;
        total_blocks_ += n_blks;
        chains_.push_back(std::move(nc));
    }

private:
    struct CachedChain {
        Hash128 state_hash{};
        Hash128 model_fp_hash{};
        std::vector<Hash128> hashes;
        std::vector<int64_t> tokens;
        std::vector<Hash128> omni_digests;
        uint64_t last_use = 0u;
    };

    void evict_until_fits(size_t add_blks, int keep_idx, bool reserve_slot = false) noexcept {
        const size_t slot_cap = reserve_slot
            ? static_cast<size_t>(std::max(0, max_slots_ - 1))
            : static_cast<size_t>(max_slots_);
        while (!chains_.empty() &&
               (chains_.size() > slot_cap || total_blocks_ + add_blks > max_total_blocks_)) {
            size_t victim = chains_.size();
            uint64_t oldest = std::numeric_limits<uint64_t>::max();
            for (size_t i = 0u; i < chains_.size(); ++i) {
                if (static_cast<int>(i) == keep_idx) continue;
                if (chains_[i].last_use < oldest) {
                    oldest = chains_[i].last_use;
                    victim = i;
                }
            }
            if (victim >= chains_.size()) break;
            total_blocks_ -= chains_[victim].hashes.size();
            chains_.erase(chains_.begin() + static_cast<std::ptrdiff_t>(victim));
            if (keep_idx > static_cast<int>(victim)) --keep_idx;
        }
    }

    int max_slots_ = 0;
    size_t max_total_blocks_ = 0u;
    size_t total_blocks_ = 0u;
    mutable uint64_t clock_ = 0u;
    mutable uint64_t reused_blocks_ = 0u;
    mutable uint64_t hashed_blocks_ = 0u;
    mutable std::vector<CachedChain> chains_;
};

} // namespace agentic_ttft
} // namespace nemochonk
} // namespace hf
