#pragma once

// Wave-134-E: CONTRACT_10 + CONTRACT_11 live Engine wiring (Core v8 production module).
//
//   (A) CpuSymbolSchemaTrieDrafter          - deterministic flat-array CPU token trie,
//                                              0 B XTX VRAM, bounded node cap (fail-closed),
//                                              0 heap thrashing in the hot path.
//   (B) ThreeWayDraftFusionController       - SpecSplice -> CPU SymbolTrie -> FastMTP cascade,
//                                              HARD occupancy cliff M = B*K <= 12, exact shape
//                                              preservation (0 extra HIP graph keys), TVD = 0.
//   (C) DSADeadSpanMaskManager              - CONTRACT_10 section 2 (256 B/slot @ 512K, 1 KiB for
//                                              B=4): dead spans [start,end) project ONLY onto
//                                              fully-dead 256-token blocks; system-pin + recent
//                                              window strictly protected; 0 prefix-cache invalidation.
//       CalibratedDSAAdaptiveKController    - CONTRACT_11 (b): adaptive-K only for calibrated
//                                              indexers with ece <= 0.05, else fail-closed K=64;
//                                              512K tau kill; mandatory Sink(2) + Recency(4) +
//                                              Top-2 needle guards; 72 B/tok IdxK floor <= 4.5556x.
//
// Pure C++20 header: zero external dependencies (no CUDA/HIP/torch/engine headers).
// Every drafted token is verified by the exact target model in forward_batch_verify and is
// truncated by the speculative phase barrier, so TVD = 0 is an Engine invariant.
// All runtime flags default to "0" (OFF) -> bit-identical legacy behaviour.

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace hf::nemochonk::w134e {

// ---------------------------------------------------------------------------------------
// Runtime flags (all default OFF)
// ---------------------------------------------------------------------------------------

// Strict opt-in bool parser: true iff 1/on/true/yes (case-insensitive).
[[nodiscard]] inline bool parse_bool_env(const char* raw) noexcept {
    if (!raw || raw[0] == '\0') return false;
    char buf[8];
    int n = 0;
    for (const char* p = raw; *p != '\0' && n < 7; ++p) {
        buf[n++] = static_cast<char>(std::tolower(static_cast<unsigned char>(*p)));
    }
    buf[n] = '\0';
    auto eq = [&](const char* lit) noexcept -> bool {
        int i = 0;
        while (i < n && lit[i] != '\0' && buf[i] == lit[i]) ++i;
        return i == n && lit[i] == '\0';
    };
    return eq("1") || eq("on") || eq("true") || eq("yes");
}

[[nodiscard]] inline bool threeway_fusion_enabled() noexcept {
    static const bool on = parse_bool_env(std::getenv("NEFON_B4_THREEWAY_DRAFT_FUSION"));
    return on;
}

// Wave-137-E (default OFF): skip draft_mtp_batch when all active B=4 slots are already fully covered
// by SpecSplice or a high-confidence W135-D SymbolTrie candidate (100% TVD=0; verify unchanged).
[[nodiscard]] inline bool threeway_full_cover_skip_mtp_enabled() noexcept {
    static const bool on = parse_bool_env(std::getenv("NEFON_B4_THREEWAY_FULL_COVER_SKIP_MTP"));
    return on;
}

[[nodiscard]] inline bool dsa_deadspan_mask_enabled() noexcept {
    static const bool on = parse_bool_env(std::getenv("NEFON_DSA_DEADSPAN_MASK"));
    return on;
}

[[nodiscard]] inline bool dsa_adaptive_k_calibrated_enabled() noexcept {
    static const bool on = parse_bool_env(std::getenv("NEFON_DSA_ADAPTIVE_K_CALIBRATED"));
    return on;
}

// W135-D: precision gates for the live B4 three-way fusion (defaults are stricter than W134-E).
[[nodiscard]] inline int parse_int_env_w135d(const char* raw, int def, int lo, int hi) noexcept {
    if (!raw || raw[0] == '\0') return def;
    char* end = nullptr;
    errno = 0;
    const long v = std::strtol(raw, &end, 10);
    if (end == raw || (end && *end != '\0') || errno == ERANGE) return def;
    if (v < static_cast<long>(lo)) return lo;
    if (v > static_cast<long>(hi)) return hi;
    return static_cast<int>(v);
}
[[nodiscard]] inline double parse_double_env_w135d(const char* raw, double def, double lo, double hi) noexcept {
    if (!raw || raw[0] == '\0') return def;
    char* end = nullptr;
    errno = 0;
    const double v = std::strtod(raw, &end);
    if (end == raw || (end && *end != '\0') || errno == ERANGE || !std::isfinite(v)) return def;
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

[[nodiscard]] inline int threeway_min_depth() noexcept {
    static const int v = parse_int_env_w135d(std::getenv("NEFON_B4_THREEWAY_MIN_DEPTH"), 2, 1, 8);
    return v;
}
[[nodiscard]] inline int32_t threeway_min_count() noexcept {
    static const int32_t v = static_cast<int32_t>(parse_int_env_w135d(std::getenv("NEFON_B4_THREEWAY_MIN_COUNT"), 2, 1, 1000));
    return v;
}
[[nodiscard]] inline double threeway_min_conf() noexcept {
    static const double v = parse_double_env_w135d(std::getenv("NEFON_B4_THREEWAY_MIN_CONF"), 0.85, 0.50, 1.00);
    return v;
}
[[nodiscard]] inline double threeway_mtp_prob_max() noexcept {
    static const double v = parse_double_env_w135d(std::getenv("NEFON_B4_THREEWAY_MTP_PROB_MAX"), 0.75, 0.0, 1.0);
    return v;
}
[[nodiscard]] inline double threeway_ema_floor() noexcept {
    static const double v = parse_double_env_w135d(std::getenv("NEFON_B4_THREEWAY_EMA_FLOOR"), 0.60, 0.0, 0.99);
    return v;
}

// Speculative phase barrier (identical semantics to apply_speculative_phase_barrier in
// nemochonk_http_server.hpp): truncate a draft chain immediately before its first phase-changing
// token ([THINK], [/THINK], [EOS] or an extra stop token). Returns the safe length in [0, draft_k].
template <class IsStopFn>
[[nodiscard]] inline int phase_barrier(const int32_t* draft_ids, int draft_k, int64_t think_open_id,
                                       int64_t think_close_id, int64_t eos_id,
                                       IsStopFn&& is_stop) noexcept {
    if (!draft_ids || draft_k <= 0) return 0;
    for (int i = 0; i < draft_k; ++i) {
        const int64_t tid = static_cast<int64_t>(draft_ids[i]);
        if ((think_open_id >= 0 && tid == think_open_id) || (think_close_id >= 0 && tid == think_close_id) ||
            (eos_id >= 0 && tid == eos_id) || is_stop(tid)) {
            return i;
        }
    }
    return draft_k;
}

[[nodiscard]] inline int phase_barrier(const int32_t* draft_ids, int draft_k, int64_t think_open_id,
                                       int64_t think_close_id, int64_t eos_id) noexcept {
    return phase_barrier(draft_ids, draft_k, think_open_id, think_close_id, eos_id,
                         [](int64_t) noexcept { return false; });
}

// ---------------------------------------------------------------------------------------
// (A) CpuSymbolSchemaTrieDrafter
// ---------------------------------------------------------------------------------------

inline constexpr int32_t kTrieDefaultNodeCap = 1 << 16;  // 65,536 context nodes (2.00 MiB)
inline constexpr int32_t kTrieDefaultOutCap = 1 << 16;   // 65,536 (context, token) edges (2.00 MiB table)
inline constexpr int kTrieMaxDepth = 8;                  // context depth 1..8 (bigram .. 9-gram chains)
inline constexpr int kTrieGatedDepth = 4;                // contexts at depth >= 4 need a recurring parent
inline constexpr int32_t kTrieRecurrenceMin = 2;         // "recurring" == observed >= 2 times as a context
inline constexpr int kTrieMaxDraft = 4;                  // K_verify <= 4 (matches BatchMtpDraftResult)
inline constexpr double kTrieDefaultMinConfidence = 0.5; // best/total mass of the winning context

// Flat context node of the REVERSED context trie: the path root -> t[-1] -> t[-2] -> ... encodes the
// context "last d tokens"; depth-1 = bigram, depth-2 = trigram, depth-3 = 4-gram, depth >= 4 = symbol
// chains (only grown under contexts that already recurred, which bounds the node count).
struct alignas(32) TrieNode {
    int64_t tok = 0;            // edge label (token at distance `depth` before the current position)
    int64_t best_out_tok = -1;  // highest-count continuation (ties -> smaller token id)
    int32_t parent = 0;         // 0 = root
    int32_t depth = 0;          // context length (root = 0)
    int32_t ctx_total = 0;      // sum of out counts observed after this context (saturating)
    int32_t best_out_count = 0;
};
static_assert(sizeof(TrieNode) == 32);

struct alignas(16) TrieOut {  // open-addressing slot: (ctx, tok) -> count ; ctx < 0 == empty
    int32_t ctx = -1;
    int32_t count = 0;
    int64_t tok = -1;
};
static_assert(sizeof(TrieOut) == 16);

[[nodiscard]] inline uint64_t mix64(uint64_t z) noexcept {
    z += 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

[[nodiscard]] inline uint64_t edge_hash(int32_t ctx, int64_t tok) noexcept {
    return mix64((static_cast<uint64_t>(static_cast<uint32_t>(ctx)) << 1) ^
                 mix64(static_cast<uint64_t>(tok) + 0x9e3779b97f4a7c15ULL));
}

struct TrieConfig {
    int32_t node_cap = kTrieDefaultNodeCap;
    int32_t out_cap = kTrieDefaultOutCap;
    int max_depth = kTrieMaxDepth;      // clamped to [1, kTrieMaxDepth]
    int gated_depth = kTrieGatedDepth;  // clamped to [1, max_depth + 1]
    int32_t recurrence_min = kTrieRecurrenceMin;
    int min_depth = 1;                   // W135-D: reject noisy shallow matches (live default 2)
    int32_t min_count = 1;               // W135-D: reject one-off accidental counts (live default 2)
};

// Deterministic CPU token trie over the slot's prompt tail and committed tokens. All storage is
// reserved once at construction; insertion and lookup never allocate (0 heap thrashing). When the
// node/edge cap is reached the drafter FREEZES (fail-closed): new statistics are dropped, the
// frozen trie keeps answering deterministically, and every answer is still target-verified (TVD=0).
class CpuSymbolSchemaTrieDrafter {
public:
    using Config = TrieConfig;
    explicit CpuSymbolSchemaTrieDrafter(const Config& cfg = Config()) { init(cfg); }

    // Index the bigram/trigram/4-gram statistics and recurring symbol chains of a token sequence
    // (prompt tail). O(n * max_depth) hash probes, no allocations. Negative tokens are skipped.
    void insert_sequence(const int64_t* seq, size_t n) {
        if (!seq) return;
        for (size_t i = 0; i < n; ++i) append(seq[i]);
    }

    // API parity with CONTRACT_10 (insert_symbol): register a symbol's token chain `weight` times.
    void insert_symbol(const int64_t* ids, size_t n, int weight = 1) {
        const int w = std::max(1, weight);
        for (int r = 0; r < w; ++r) insert_sequence(ids, n);
    }

    // Commit one generated token: update the statistics for the (tail, tok) window, then push tok
    // onto the internal tail ring. Called on EVERY committed token (cheap: <= 2*max_depth probes).
    void append(int64_t tok) {
        if (tok < 0 || overflowed_nodes_) { push_tail(tok); return; }
        // Walk the reversed context with the recurrence gate BEFORE adding this step's outputs.
        int32_t visited[kTrieMaxDepth + 1];
        int depth = 0;
        int32_t node = 0;
        const int n_ctx = tail_count_;
        const int max_d = std::min({cfg_.max_depth, n_ctx, kTrieMaxDepth});
        visited[0] = 0;
        for (int d = 1; d <= max_d; ++d) {
            const int64_t ctx_tok = tail_[(tail_head_ - (d - 1) + 2 * kTrieMaxDepth) % kTrieMaxDepth];
            const bool allow_create = d < cfg_.gated_depth ||
                                      nodes_[static_cast<size_t>(node)].ctx_total >= cfg_.recurrence_min;
            int32_t child = find_node(node, ctx_tok);
            if (child < 0) {
                if (!allow_create) break;
                if (node_count_ >= node_cap_) { overflowed_nodes_ = true; break; }
                child = new_node(ctx_tok, node, d);
            }
            node = child;
            depth = d;
            visited[d] = node;
        }
        for (int d = 1; d <= depth; ++d) add_out(visited[d], tok);
        push_tail(tok);
        ++tokens_seen_;
    }

    // Deepest confident suffix match over the context (min_confidence = best/total out mass).
    // Returns the node index or -1. Deterministic: deepest wins, no iteration over hash order.
    // W135-D: min_depth/min_count reject noisy shallow/one-off matches (defaults keep legacy behavior).
    [[nodiscard]] int find_best_suffix(const int64_t* ctx, int n_ctx, double min_confidence,
                                       int min_depth = 1, int32_t min_count = 1) const noexcept {
        if (!ctx || n_ctx <= 0) return -1;
        int32_t node = 0;
        int best = -1;
        const int min_d = std::max(1, min_depth);
        const int32_t min_c = std::max<int32_t>(1, min_count);
        const int max_d = std::min({cfg_.max_depth, n_ctx, kTrieMaxDepth});
        for (int d = 1; d <= max_d; ++d) {
            node = find_node(node, ctx[n_ctx - d]);
            if (node < 0) break;
            const TrieNode& nd = nodes_[static_cast<size_t>(node)];
            if (d >= min_d && nd.best_out_count >= min_c && nd.ctx_total > 0) {
                const double conf = static_cast<double>(nd.best_out_count) / static_cast<double>(nd.ctx_total);
                if (conf + 1e-15 >= min_confidence) best = node;
            }
        }
        return best;
    }

    // API parity with CONTRACT_10 (lookup_node): best matching node or -1 (min_confidence = 0).
    [[nodiscard]] int lookup_node(const int64_t* ctx, int n_ctx) const noexcept {
        return find_best_suffix(ctx, n_ctx, 0.0);
    }

    // Draft up to k_max tokens for the explicit context `ctx` (newest token last). Greedy: every
    // drafted token is the highest-count continuation of the deepest confident suffix of the
    // context extended with the tokens drafted so far. No barrier applied (raw draft).
    [[nodiscard]] int draft_continuation(const int64_t* ctx, int n_ctx, int64_t* out, int k_max,
                                         double min_confidence = kTrieDefaultMinConfidence) const noexcept {
        return draft_continuation_gated(ctx, n_ctx, out, k_max, min_confidence, 1, 1);
    }
    // W135-D: gated variant (min_depth/min_count) with a distinct name to avoid overload collision
    // with the barrier overloads (which also take 7 positional args).
    [[nodiscard]] int draft_continuation_gated(const int64_t* ctx, int n_ctx, int64_t* out, int k_max,
                                               double min_confidence, int min_depth, int32_t min_count) const noexcept {
        if (!ctx || n_ctx <= 0 || !out || k_max <= 0) return 0;
        const int k_lim = std::min(k_max, kTrieMaxDraft);
        int64_t walk[kTrieMaxDraft + kTrieMaxDepth];  // newest-last walk buffer
        const int n_rev = std::min(n_ctx, kTrieMaxDepth);
        for (int i = 0; i < n_rev; ++i) walk[i] = ctx[n_ctx - n_rev + i];
        int k = 0;
        while (k < k_lim) {
            // walk[0..n_rev) = context (newest last), walk[n_rev..n_rev+k) = drafted tokens so far.
            const int32_t node = find_best_suffix(walk, k + n_rev, min_confidence, min_depth, min_count);
            if (node < 0) break;
            const int64_t t = nodes_[static_cast<size_t>(node)].best_out_tok;
            out[k] = t;
            walk[n_rev + k] = t;
            ++k;
        }
        return k;
    }

    // Same, using the drafter's internal tail (live wiring path) and the phase barrier.
    template <class IsStopFn>
    [[nodiscard]] int draft_continuation(int64_t* out, int k_max, int64_t think_open_id, int64_t think_close_id,
                                         int64_t eos_id, IsStopFn&& is_stop,
                                         double min_confidence = kTrieDefaultMinConfidence,
                                         int min_depth = 1, int32_t min_count = 1) const noexcept {
        int64_t ctx[kTrieMaxDepth];
        const int n = tail(ctx, kTrieMaxDepth);
        return draft_continuation(ctx, n, out, k_max, think_open_id, think_close_id, eos_id,
                                  std::forward<IsStopFn>(is_stop), min_confidence, min_depth, min_count);
    }
    [[nodiscard]] int draft_continuation(int64_t* out, int k_max, int64_t think_open_id, int64_t think_close_id,
                                         int64_t eos_id,
                                         double min_confidence = kTrieDefaultMinConfidence,
                                         int min_depth = 1, int32_t min_count = 1) const noexcept {
        return draft_continuation(out, k_max, think_open_id, think_close_id, eos_id,
                                  [](int64_t) noexcept { return false; }, min_confidence, min_depth, min_count);
    }

    // Explicit context + phase barrier (same semantics; ctx newest-last).
    template <class IsStopFn>
    [[nodiscard]] int draft_continuation(const int64_t* ctx, int n_ctx, int64_t* out, int k_max, int64_t think_open_id,
                                         int64_t think_close_id, int64_t eos_id, IsStopFn&& is_stop,
                                         double min_confidence = kTrieDefaultMinConfidence,
                                         int min_depth = 1, int32_t min_count = 1) const noexcept {
        const int k_raw = draft_continuation_gated(ctx, n_ctx, out, k_max, min_confidence, min_depth, min_count);
        int32_t ids[kTrieMaxDraft];
        for (int i = 0; i < k_raw; ++i) ids[i] = static_cast<int32_t>(out[i]);
        return phase_barrier(ids, k_raw, think_open_id, think_close_id, eos_id, std::forward<IsStopFn>(is_stop));
    }
    [[nodiscard]] int draft_continuation(const int64_t* ctx, int n_ctx, int64_t* out, int k_max, int64_t think_open_id,
                                         int64_t think_close_id, int64_t eos_id,
                                         double min_confidence = kTrieDefaultMinConfidence,
                                         int min_depth = 1, int32_t min_count = 1) const noexcept {
        return draft_continuation(ctx, n_ctx, out, k_max, think_open_id, think_close_id, eos_id,
                                  [](int64_t) noexcept { return false; }, min_confidence, min_depth, min_count);
    }

    // Raw (no barrier) draft from the internal tail into int32_t (what the live wiring feeds into
    // apply_speculative_phase_barrier + fuse_step).
    [[nodiscard]] int draft_continuation_raw(int32_t* out, int k_max,
                                             double min_confidence = kTrieDefaultMinConfidence,
                                             int min_depth = 1, int32_t min_count = 1) const noexcept {
        int64_t raw[kTrieMaxDraft];
        const int k = draft_continuation_tail(raw, k_max, min_confidence, min_depth, min_count);
        for (int i = 0; i < k; ++i) out[i] = static_cast<int32_t>(raw[i]);
        return k;
    }

    // Snapshot of the internal tail, newest last (n <= max_depth). Returns the count written.
    [[nodiscard]] int tail(int64_t* out, int n) const noexcept {
        if (!out) return 0;
        const int m = std::min({n, tail_count_, kTrieMaxDepth});
        for (int i = 0; i < m; ++i) {
            const int back = m - 1 - i;  // i == 0 -> oldest of the window
            out[i] = tail_[(tail_head_ - back + 2 * kTrieMaxDepth) % kTrieMaxDepth];
        }
        return m;
    }

    [[nodiscard]] int32_t node_count() const noexcept { return node_count_; }
    [[nodiscard]] int32_t out_count() const noexcept { return out_count_; }
    [[nodiscard]] int max_depth_seen() const noexcept { return max_depth_seen_; }
    [[nodiscard]] bool overflowed() const noexcept { return overflowed_nodes_ || overflowed_outs_; }
    [[nodiscard]] uint64_t tokens_seen() const noexcept { return tokens_seen_; }
    [[nodiscard]] size_t memory_bytes() const noexcept {
        return nodes_.capacity() * sizeof(TrieNode) + node_hash_.capacity() * sizeof(int32_t) +
               outs_.capacity() * sizeof(TrieOut) + sizeof(tail_);
    }
    [[nodiscard]] const Config& config() const noexcept { return cfg_; }

    void reset() noexcept {
        std::fill(node_hash_.begin(), node_hash_.end(), int32_t{-1});
        std::fill(outs_.begin(), outs_.end(), TrieOut{});
        nodes_[0] = TrieNode{};
        node_count_ = 1;
        out_count_ = 0;
        max_depth_seen_ = 0;
        overflowed_nodes_ = overflowed_outs_ = false;
        tail_head_ = 0;
        tail_count_ = 0;
        tokens_seen_ = 0;
        std::fill(std::begin(tail_), std::end(tail_), int64_t{-1});
    }

private:
    [[nodiscard]] int draft_continuation_tail(int64_t* out, int k_max, double min_confidence,
                                                int min_depth = 1, int32_t min_count = 1) const noexcept {
        int64_t ctx[kTrieMaxDepth];
        const int n = tail(ctx, kTrieMaxDepth);
        return draft_continuation_gated(ctx, n, out, k_max, min_confidence, min_depth, min_count);
    }

    void init(const Config& in) {
        cfg_ = in;
        cfg_.node_cap = std::max<int32_t>(2, in.node_cap);
        cfg_.out_cap = std::max<int32_t>(2, in.out_cap);
        cfg_.max_depth = std::clamp(in.max_depth, 1, kTrieMaxDepth);
        cfg_.gated_depth = std::clamp(in.gated_depth, 1, cfg_.max_depth + 1);
        cfg_.recurrence_min = std::max<int32_t>(1, in.recurrence_min);
        node_cap_ = cfg_.node_cap;
        out_cap_ = cfg_.out_cap;
        nodes_.assign(static_cast<size_t>(node_cap_) + 1, TrieNode{});
        // Open addressing at load <= 0.5: table = smallest power of two >= 2 * cap.
        node_hash_.assign(hash_size_for(node_cap_), int32_t{-1});
        outs_.assign(hash_size_for(out_cap_), TrieOut{});
        node_mask_ = node_hash_.size() - 1;
        out_mask_ = outs_.size() - 1;
        reset();
    }

    [[nodiscard]] static size_t hash_size_for(int32_t cap) noexcept {
        size_t s = 2;
        while (s < static_cast<size_t>(std::max<int32_t>(1, cap)) * 2u) s <<= 1;
        return s;
    }

    [[nodiscard]] int32_t find_node(int32_t parent, int64_t tok) const noexcept {
        size_t h = static_cast<size_t>(edge_hash(parent, tok)) & node_mask_;
        while (true) {
            const int32_t idx = node_hash_[h];
            if (idx < 0) return -1;
            const TrieNode& nd = nodes_[static_cast<size_t>(idx)];
            if (nd.parent == parent && nd.tok == tok) return idx;
            h = (h + 1) & node_mask_;
        }
    }

    [[nodiscard]] int32_t new_node(int64_t tok, int32_t parent, int depth) noexcept {
        const int32_t idx = node_count_;
        TrieNode& nd = nodes_[static_cast<size_t>(idx)];
        nd = TrieNode{};
        nd.tok = tok;
        nd.parent = parent;
        nd.depth = depth;
        ++node_count_;
        max_depth_seen_ = std::max(max_depth_seen_, depth);
        size_t h = static_cast<size_t>(edge_hash(parent, tok)) & node_mask_;
        while (node_hash_[h] >= 0) h = (h + 1) & node_mask_;
        node_hash_[h] = idx;
        return idx;
    }

    void add_out(int32_t ctx, int64_t tok) noexcept {
        size_t h = static_cast<size_t>(edge_hash(ctx, tok)) & out_mask_;
        while (true) {
            TrieOut& o = outs_[h];
            if (o.ctx < 0) {
                if (out_count_ >= out_cap_) { overflowed_outs_ = true; return; }
                o.ctx = ctx;
                o.tok = tok;
                o.count = 1;
                ++out_count_;
                break;
            }
            if (o.ctx == ctx && o.tok == tok) {
                if (o.count < std::numeric_limits<int32_t>::max()) ++o.count;
                break;
            }
            h = (h + 1) & out_mask_;
        }
        const int32_t count = outs_[h].count;
        TrieNode& nd = nodes_[static_cast<size_t>(ctx)];
        if (nd.ctx_total < std::numeric_limits<int32_t>::max()) ++nd.ctx_total;
        // Deterministic best: higher count wins, ties -> smaller token id.
        if (count > nd.best_out_count || (count == nd.best_out_count && tok < nd.best_out_tok)) {
            nd.best_out_count = count;
            nd.best_out_tok = tok;
        }
    }

    void push_tail(int64_t tok) noexcept {
        tail_head_ = (tail_head_ + 1) % kTrieMaxDepth;
        tail_[static_cast<size_t>(tail_head_)] = tok;
        if (tail_count_ < kTrieMaxDepth) ++tail_count_;
    }

    Config cfg_{};
    int32_t node_cap_ = 0;
    int32_t out_cap_ = 0;
    size_t node_mask_ = 0;
    size_t out_mask_ = 0;
    std::vector<TrieNode> nodes_;
    std::vector<int32_t> node_hash_;
    std::vector<TrieOut> outs_;
    int32_t node_count_ = 1;
    int32_t out_count_ = 0;
    int max_depth_seen_ = 0;
    int tail_head_ = 0;  // index of the newest tail token
    int tail_count_ = 0;
    bool overflowed_nodes_ = false;
    bool overflowed_outs_ = false;
    uint64_t tokens_seen_ = 0;
    int64_t tail_[kTrieMaxDepth] = {};
};

// ---------------------------------------------------------------------------------------
// W135-D: live precision/backoff helpers (pure, testable; used by server wiring).
// ---------------------------------------------------------------------------------------

// Per-slot online acceptance EMA state for the SymbolTrie drafter (W135-D self-protection).
struct TrieEmaBackoffState {
    double ema = 0.75;          // alpha=0.15, initialized to 0.75
    uint32_t drafted_tokens = 0;
    int backoff_remaining = 0;  // steps remaining in cooldown

    void reset() noexcept { ema = 0.75; drafted_tokens = 0; backoff_remaining = 0; }
};

[[nodiscard]] inline bool trie_backoff_should_skip(TrieEmaBackoffState& st) noexcept {
    if (st.backoff_remaining > 0) {
        --st.backoff_remaining;
        return true;
    }
    return false;
}

// Record one trie draft outcome. Call only for Trie/TriePlusMtp slots after exact verification.
// On trigger (>=12 drafted tokens, ema < ema_floor): enters 32-step cooldown and resets the
// window (drafted_tokens=0, ema=0.75) so cooldown expiry recovers cleanly.
inline void trie_backoff_record(TrieEmaBackoffState& st, int drafted, int accepted, double ema_floor,
                                double alpha = 0.15, uint32_t min_drafted = 12, int cooldown_steps = 32) noexcept {
    const int d = std::max(0, drafted);
    const int a = std::clamp(accepted, 0, d);
    const double sample = (d > 0) ? (static_cast<double>(a) / static_cast<double>(d)) : 0.0;
    st.ema = alpha * sample + (1.0 - alpha) * st.ema;
    st.drafted_tokens += static_cast<uint32_t>(d);
    if (st.backoff_remaining == 0 && st.drafted_tokens >= min_drafted && st.ema < ema_floor) {
        st.backoff_remaining = std::max(0, cooldown_steps);
        st.drafted_tokens = 0;
        st.ema = 0.75; // clean recovery window after cooldown expiry
    }
}

[[nodiscard]] inline bool mtp_prob_blocks_trie(bool prob_valid, double prob, double mtp_prob_max) noexcept {
    return prob_valid && std::isfinite(prob) && static_cast<double>(prob) >= mtp_prob_max;
}

// ---------------------------------------------------------------------------------------
// (B) ThreeWayDraftFusionController
// ---------------------------------------------------------------------------------------

inline constexpr int kThreewayMCap = 12;   // HARD occupancy cliff: M = sum_b draft_k[b] <= 12
inline constexpr int kThreewayMaxB = 4;    // B = 4
inline constexpr int kThreewayMaxK = 4;    // max drafts per slot (BatchMtpDraftResult layout)

enum class DraftSource : uint8_t { None = 0, Splice = 1, Trie = 2, TriePlusMtp = 3, Mtp = 4 };

[[nodiscard]] inline constexpr const char* draft_source_name(DraftSource s) noexcept {
    switch (s) {
        case DraftSource::None: return "none";
        case DraftSource::Splice: return "specsplice";
        case DraftSource::Trie: return "symbol_trie";
        case DraftSource::TriePlusMtp: return "trie_plus_mtp";
        case DraftSource::Mtp: return "fastmtp";
    }
    return "unknown";
}

// B*K <= 12: K=3/M=12 is the B=4 ceiling; K=4/M=16 is a KILL (CONTRACT_11 (a), N58 #7).
[[nodiscard]] inline constexpr bool m_cap_ok(int B, int K) noexcept {
    return B >= 0 && K >= 0 && B * K <= kThreewayMCap;
}

// Sum of per-slot draft counts (clamped to [0, kThreewayMaxK]) = the packed verify rows M.
template <class Draft>
[[nodiscard]] inline int draft_rows(const Draft& d, int B) noexcept {
    int rows = 0;
    for (int b = 0; b < B; ++b) rows += std::clamp(d.draft_k[b], 0, kThreewayMaxK);
    return rows;
}

[[nodiscard]] inline constexpr bool rows_within_cap(int rows, int m_cap = kThreewayMCap) noexcept {
    return rows >= 0 && rows <= std::min(m_cap, kThreewayMCap);
}

struct FusionDecision {
    DraftSource source = DraftSource::None;
    int trie_k = 0;  // trie tokens written at [0..trie_k-1]
};

struct FusionStep {
    std::array<FusionDecision, kThreewayMaxB> slot{};
    int rows_before = 0;
    int rows_after = 0;
    bool rows_ok = false;  // false => HARD cliff tripped: nothing fused (fail-closed)
};

// The 5 b4_threeway_* /api/stats keys (batch_unlock) + W135-D precision-skip counters.
struct FusionTelemetry {
    std::atomic<uint32_t> fusion_enabled{0};
    std::atomic<uint64_t> trie_slots{0};
    std::atomic<uint64_t> trie_drafted{0};
    std::atomic<uint64_t> trie_accepted{0};
    std::atomic<uint64_t> trie_plus_mtp_slots{0};
    // W135-D: live A/B fix counters (default-OFF path never increments).
    std::atomic<uint64_t> mtp_highconf_skips{0};   // FastMTP prob >= NEFON_B4_THREEWAY_MTP_PROB_MAX
    std::atomic<uint64_t> trie_backoff_skips{0};   // per-slot EMA < NEFON_B4_THREEWAY_EMA_FLOOR
    // Wave-137-E: full-cover MTP skip (opt-in, default OFF).
    std::atomic<uint64_t> full_cover_mtp_skipped_steps{0};

    void reset() noexcept {
        trie_slots.store(0);
        trie_drafted.store(0);
        trie_accepted.store(0);
        trie_plus_mtp_slots.store(0);
        mtp_highconf_skips.store(0);
        trie_backoff_skips.store(0);
        full_cover_mtp_skipped_steps.store(0);
    }
};

[[nodiscard]] inline FusionTelemetry& threeway_telemetry() noexcept {
    static FusionTelemetry t;
    return t;
}

namespace detail {
struct FusionFlagMirror {
    FusionFlagMirror() noexcept {
        if (threeway_fusion_enabled()) threeway_telemetry().fusion_enabled.store(1);
    }
};
}  // namespace detail

// Snapshot accessor: mirrors the flag into fusion_enabled on first use.
[[nodiscard]] inline const FusionTelemetry& threeway_stats() noexcept {
    static const detail::FusionFlagMirror mirror;
    (void)mirror;
    return threeway_telemetry();
}

// Per-slot priority cascade (pure). NEVER changes d.draft_k[b] (exact shape => 0 extra graph keys).
//   1. splice_k >= 1            -> keep SpecSplice (source = Splice), draft untouched.
//   2. k_trie >= 1 (<= old)     -> trie tokens at the FRONT [0..k_trie-1]; FastMTP pads [k_trie..old-1]
//                                  (source = Trie if k_trie == old, else TriePlusMtp).
//   3. otherwise                -> keep FastMTP (source = Mtp). draft_k == 0 -> None.
template <class Draft>
[[nodiscard]] inline FusionDecision fuse_slot(Draft& d, int b, int splice_k, int k_trie,
                                              const int32_t* trie_ids) noexcept {
    FusionDecision dec;
    const int old = d.draft_k[b];
    if (splice_k >= 1) {
        dec.source = DraftSource::Splice;
        return dec;
    }
    if (old < 1) return dec;
    if (k_trie <= 0 || !trie_ids) {
        dec.source = DraftSource::Mtp;
        return dec;
    }
    const int k = std::min({k_trie, old, kThreewayMaxK});
    for (int j = 0; j < k; ++j) d.draft_ids[b][j] = static_cast<int64_t>(trie_ids[j]);
    dec.trie_k = k;
    dec.source = (k >= old) ? DraftSource::Trie : DraftSource::TriePlusMtp;
    return dec;
}

// Batch-level fusion for one B<=4 verify step. `trie_lookup(b, old_k, out32)` is invoked ONLY for
// slots where SpecSplice did not fire (splice_k[b] == 0) and FastMTP produced >= 1 draft; it must
// return k_trie in [0, old_k] (already phase-barrier truncated by the caller). HARD cliff: if the
// step's packed rows already exceed min(m_cap, 12) nothing is fused (fail-closed). Otherwise the
// per-slot draft counts are preserved exactly, so M never grows (0 extra HIP graph captures).
template <class Draft, class TrieLookup>
[[nodiscard]] inline FusionStep fuse_step(Draft& d, int B, const int* splice_k, TrieLookup&& trie_lookup,
                                          FusionTelemetry& tel = threeway_telemetry(), int m_cap = kThreewayMCap) {
    FusionStep st;
    if (B < 0 || B > kThreewayMaxB || splice_k == nullptr) return st;  // malformed batch: nothing touched
    st.rows_before = draft_rows(d, B);
    st.rows_after = st.rows_before;
    bool shape_ok = true;
    for (int b = 0; b < B; ++b) shape_ok = shape_ok && d.draft_k[b] >= 0 && d.draft_k[b] <= kThreewayMaxK;
    st.rows_ok = rows_within_cap(st.rows_before, m_cap) && shape_ok;
    if (!st.rows_ok) {
        for (int b = 0; b < B; ++b) {
            const int old = d.draft_k[b];
            st.slot[static_cast<size_t>(b)].source = (splice_k[b] >= 1) ? DraftSource::Splice
                                                     : (old >= 1)      ? DraftSource::Mtp
                                                                       : DraftSource::None;
        }
        return st;
    }
    for (int b = 0; b < B; ++b) {
        const int old = d.draft_k[b];
        int32_t buf[kThreewayMaxK] = {};
        int k_trie = 0;
        if (splice_k[b] == 0 && old >= 1) k_trie = std::clamp(trie_lookup(b, old, buf), 0, old);
        const FusionDecision dec = fuse_slot(d, b, splice_k[b], k_trie, buf);
        st.slot[static_cast<size_t>(b)] = dec;
        if (dec.source == DraftSource::Trie || dec.source == DraftSource::TriePlusMtp) {
            tel.trie_slots.fetch_add(1, std::memory_order_relaxed);
            tel.trie_drafted.fetch_add(static_cast<uint64_t>(dec.trie_k), std::memory_order_relaxed);
            if (dec.source == DraftSource::TriePlusMtp)
                tel.trie_plus_mtp_slots.fetch_add(1, std::memory_order_relaxed);
        }
    }
    st.rows_after = draft_rows(d, B);
    return st;
}

// After forward_batch_verify: the trie tokens sit at the front, so accepted <= trie_k.
inline void record_acceptance(const FusionStep& st, int b, int n_accepted,
                              FusionTelemetry& tel = threeway_telemetry()) noexcept {
    const FusionDecision& dec = st.slot[static_cast<size_t>(b)];
    if (dec.source != DraftSource::Trie && dec.source != DraftSource::TriePlusMtp) return;
    tel.trie_accepted.fetch_add(static_cast<uint64_t>(std::clamp(n_accepted, 0, dec.trie_k)),
                                std::memory_order_relaxed);
}

// ---------------------------------------------------------------------------------------
// (C1) DSADeadSpanMaskManager (CONTRACT_10 section 2)
// ---------------------------------------------------------------------------------------

inline constexpr int64_t kDsaBlockTokens = 256;
inline constexpr int64_t kDsa512KTokens = 524288;
inline constexpr int64_t kDsaMaxTotalTokens = 6200000;  // 6,20M tokens
inline constexpr int64_t kNeedleGuardSinkBlocks = 2;
inline constexpr int64_t kNeedleGuardRecentBlocks = 4;
inline constexpr int64_t kNeedleGuardTopSuspects = 2;

enum class DeadSpanStatus : uint8_t {
    Ok = 0,
    BadArgument,
    InvalidSpan,        // negative bound
    ReversedSpan,       // start >= end
    OutOfBounds,        // end > total_tokens
    Overlap,
    EmptySpans,
    CapacityOverflow,   // total_tokens > max_total_tokens
    ScoreLengthMismatch,
    NonFiniteScore,
};

[[nodiscard]] inline constexpr const char* deadspan_status_name(DeadSpanStatus s) noexcept {
    switch (s) {
        case DeadSpanStatus::Ok: return "ok";
        case DeadSpanStatus::BadArgument: return "bad_argument";
        case DeadSpanStatus::InvalidSpan: return "invalid_span";
        case DeadSpanStatus::ReversedSpan: return "reversed_span";
        case DeadSpanStatus::OutOfBounds: return "out_of_bounds";
        case DeadSpanStatus::Overlap: return "overlap";
        case DeadSpanStatus::EmptySpans: return "empty_spans";
        case DeadSpanStatus::CapacityOverflow: return "capacity_overflow";
        case DeadSpanStatus::ScoreLengthMismatch: return "score_length_mismatch";
        case DeadSpanStatus::NonFiniteScore: return "non_finite_score";
    }
    return "unknown";
}

struct DeadSpan {
    int64_t start = 0;  // [start, end) token positions
    int64_t end = 0;
};

[[nodiscard]] inline constexpr int64_t deadspan_blocks_for_tokens(int64_t tokens, int64_t block) noexcept {
    return (tokens + block - 1) / block;
}
[[nodiscard]] inline constexpr size_t deadspan_bytes_for_blocks(int64_t n_blocks) noexcept {
    return static_cast<size_t>((n_blocks + 7) / 8);
}
[[nodiscard]] inline constexpr size_t deadspan_bytes_for_tokens(int64_t tokens,
                                                                int64_t block = kDsaBlockTokens) noexcept {
    return deadspan_bytes_for_blocks(deadspan_blocks_for_tokens(tokens, block));
}
// Bitmask footprint: 256 B/slot @ 512K tokens (2048 blocks / 8); 1 KiB for B=4 slots.
[[nodiscard]] inline constexpr size_t deadspan_bytes_for_slots(int slots, int64_t tokens = kDsa512KTokens,
                                                               int64_t block = kDsaBlockTokens) noexcept {
    return static_cast<size_t>(slots) * deadspan_bytes_for_tokens(tokens, block);
}

// Projects dead token spans [start,end) onto FULLY dead 256-token blocks. Partial blocks stay
// unmasked. System-pin [0, system_pin_blocks) and the recent window
// [n_blocks-recent_keep_blocks, n_blocks) (plus pinned needle-guard blocks) are always protected.
// The manager never touches KV or prefix state: 0 prefix-cache invalidation / 100 % prefix hit.
class DSADeadSpanMaskManager {
public:
    [[nodiscard]] static constexpr int64_t blocks_for_tokens(int64_t tokens, int64_t block) noexcept {
        return deadspan_blocks_for_tokens(tokens, block);
    }
    [[nodiscard]] static constexpr size_t bytes_for_blocks(int64_t n_blocks) noexcept {
        return deadspan_bytes_for_blocks(n_blocks);
    }
    [[nodiscard]] static constexpr size_t bytes_for_tokens(int64_t tokens, int64_t block = kDsaBlockTokens) noexcept {
        return deadspan_bytes_for_tokens(tokens, block);
    }
    // 256 B/slot @ 512K (2048 blocks / 8); 1 KiB for B=4 slots.
    [[nodiscard]] static constexpr size_t bytes_for_slots(int slots, int64_t tokens = kDsa512KTokens,
                                                          int64_t block = kDsaBlockTokens) noexcept {
        return deadspan_bytes_for_slots(slots, tokens, block);
    }
    static_assert(deadspan_bytes_for_tokens(kDsa512KTokens, kDsaBlockTokens) == 256, "256 B/slot @ 512K");
    static_assert(deadspan_bytes_for_slots(4, kDsa512KTokens, kDsaBlockTokens) == 1024, "1 KiB for B=4 slots");

    explicit DSADeadSpanMaskManager(int64_t total_tokens = kDsa512KTokens, int64_t block_size = kDsaBlockTokens,
                                    int64_t system_pin_blocks = 0, int64_t recent_keep_blocks = 1,
                                    int64_t max_total_tokens = kDsaMaxTotalTokens, int slots = 1)
        : block_size_(std::max<int64_t>(1, block_size)),
          max_total_tokens_(std::max<int64_t>(1, max_total_tokens)),
          slots_(std::max(1, slots)),
          capacity_ok_(total_tokens >= 0 && total_tokens <= std::max<int64_t>(1, max_total_tokens)),
          total_tokens_(capacity_ok_ ? total_tokens : 0) {
        n_blocks_ = blocks_for_tokens(total_tokens_, block_size_);
        system_pin_blocks_ = std::clamp(system_pin_blocks, int64_t{0}, n_blocks_);
        recent_keep_blocks_ = std::clamp(recent_keep_blocks, int64_t{0}, n_blocks_);
        mask_.assign(bytes_for_blocks(n_blocks_), uint8_t{0});
    }

    [[nodiscard]] bool capacity_ok() const noexcept { return capacity_ok_; }
    [[nodiscard]] DeadSpanStatus validate_spans(const DeadSpan* spans, size_t n, bool combined_with_existing) const noexcept {
        if (combined_with_existing && (spans == nullptr || n == 0) && dead_spans_.empty()) return DeadSpanStatus::EmptySpans;
        if (!combined_with_existing && (spans == nullptr || n == 0)) return DeadSpanStatus::EmptySpans;
        std::vector<DeadSpan> all;
        all.reserve(dead_spans_.size() + n);
        if (combined_with_existing) all.insert(all.end(), dead_spans_.begin(), dead_spans_.end());
        for (size_t i = 0; i < n; ++i) {
            const DeadSpan s = spans[i];
            if (s.start < 0 || s.end < 0) return DeadSpanStatus::InvalidSpan;
            if (s.start >= s.end) return DeadSpanStatus::ReversedSpan;
            if (s.end > total_tokens_) return DeadSpanStatus::OutOfBounds;
            all.push_back(s);
        }
        std::sort(all.begin(), all.end(), [](const DeadSpan& a, const DeadSpan& b) {
            return a.start != b.start ? a.start < b.start : a.end < b.end;
        });
        for (size_t i = 1; i < all.size(); ++i) {
            if (all[i].start < all[i - 1].end) return DeadSpanStatus::Overlap;
        }
        return DeadSpanStatus::Ok;
    }

    // Replace the span set (n == 0 clears). Status of the validation; on failure nothing changes.
    DeadSpanStatus set_dead_spans(const DeadSpan* spans, size_t n) {
        if (!capacity_ok_) return DeadSpanStatus::CapacityOverflow;
        if (spans == nullptr || n == 0) {
            dead_spans_.clear();
            rebuild();
            return DeadSpanStatus::Ok;
        }
        const DeadSpanStatus st = validate_spans(spans, n, false);
        if (st != DeadSpanStatus::Ok) return st;
        dead_spans_.assign(spans, spans + n);
        std::sort(dead_spans_.begin(), dead_spans_.end(), [](const DeadSpan& a, const DeadSpan& b) {
            return a.start != b.start ? a.start < b.start : a.end < b.end;
        });
        rebuild();
        return DeadSpanStatus::Ok;
    }

    DeadSpanStatus add_dead_spans(const DeadSpan* spans, size_t n) {
        if (!capacity_ok_) return DeadSpanStatus::CapacityOverflow;
        if (spans == nullptr || n == 0) return DeadSpanStatus::EmptySpans;
        const DeadSpanStatus st = validate_spans(spans, n, true);  // includes overlaps with existing spans
        if (st != DeadSpanStatus::Ok) return st;
        dead_spans_.insert(dead_spans_.end(), spans, spans + n);
        std::sort(dead_spans_.begin(), dead_spans_.end(), [](const DeadSpan& a, const DeadSpan& b) {
            return a.start != b.start ? a.start < b.start : a.end < b.end;
        });
        rebuild();
        return DeadSpanStatus::Ok;
    }

    DeadSpanStatus add_dead_span(int64_t start, int64_t end) {
        const DeadSpan s{start, end};
        return add_dead_spans(&s, 1);
    }

    // Replace the span set by a single span [start, end).
    DeadSpanStatus set_dead_span(int64_t start, int64_t end) {
        const DeadSpan s{start, end};
        return set_dead_spans(&s, 1);
    }

    void clear_dead_spans() noexcept {
        dead_spans_.clear();
        rebuild();
    }

    // Pin needle-guard blocks (top-2 needle suspects from an independent signal). Never dropped.
    DeadSpanStatus pin_needle_guard_blocks(const int64_t* blocks, size_t n) {
        if (!blocks) return DeadSpanStatus::BadArgument;
        for (size_t i = 0; i < n; ++i) {
            if (blocks[i] < 0 || blocks[i] >= n_blocks_) return DeadSpanStatus::OutOfBounds;
            if (std::find(needle_guard_.begin(), needle_guard_.end(), blocks[i]) == needle_guard_.end())
                needle_guard_.push_back(blocks[i]);
        }
        std::sort(needle_guard_.begin(), needle_guard_.end());
        return DeadSpanStatus::Ok;
    }

    // Mandatory needle guard derived from an independent query-margin signal: Sink(2) + Recency(4)
    // + Top-2 suspects (highest margin, ties -> lower block) among the non-pinned blocks.
    DeadSpanStatus pin_needle_guard_from_margins(const double* margins, size_t n) {
        if (!margins || static_cast<int64_t>(n) != n_blocks_) return DeadSpanStatus::BadArgument;
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(margins[i])) return DeadSpanStatus::NonFiniteScore;
        }
        ensure_mandatory_pins();
        std::vector<int64_t> cands;
        for (int64_t blk = 0; blk < n_blocks_; ++blk) {
            if (base_protected(blk)) continue;
            cands.push_back(blk);
        }
        std::sort(cands.begin(), cands.end(), [&](int64_t a, int64_t b) {
            if (margins[static_cast<size_t>(a)] != margins[static_cast<size_t>(b)])
                return margins[static_cast<size_t>(a)] > margins[static_cast<size_t>(b)];
            return a < b;
        });
        for (size_t i = 0; i < std::min<size_t>(kNeedleGuardTopSuspects, cands.size()); ++i) {
            const int64_t blk = cands[i];
            if (std::find(needle_guard_.begin(), needle_guard_.end(), blk) == needle_guard_.end())
                needle_guard_.push_back(blk);
        }
        std::sort(needle_guard_.begin(), needle_guard_.end());
        return DeadSpanStatus::Ok;
    }

    [[nodiscard]] int64_t total_tokens() const noexcept { return total_tokens_; }
    [[nodiscard]] int64_t block_size() const noexcept { return block_size_; }
    [[nodiscard]] int64_t n_blocks() const noexcept { return n_blocks_; }
    [[nodiscard]] int64_t system_pin_blocks() const noexcept { return system_pin_blocks_; }
    [[nodiscard]] int64_t recent_keep_blocks() const noexcept { return recent_keep_blocks_; }
    [[nodiscard]] size_t bytes_per_slot() const noexcept { return mask_.size(); }
    [[nodiscard]] size_t total_bytes() const noexcept { return mask_.size() * static_cast<size_t>(slots_); }
    [[nodiscard]] int slots() const noexcept { return slots_; }
    [[nodiscard]] double prefix_cache_hit_pct() const noexcept { return 100.0; }
    [[nodiscard]] bool prefix_cache_invalidated() const noexcept { return false; }
    [[nodiscard]] const std::vector<DeadSpan>& dead_spans() const noexcept { return dead_spans_; }
    [[nodiscard]] const std::vector<int64_t>& needle_guard_blocks() const noexcept { return needle_guard_; }

    [[nodiscard]] bool is_dead_block(int64_t block) const noexcept {
        return block >= 0 && block < n_blocks_ && (mask_[static_cast<size_t>(block) >> 3] >> (block & 7)) & 1u;
    }
    [[nodiscard]] bool is_protected_block(int64_t block) const noexcept {
        if (block < 0 || block >= n_blocks_) return false;
        if (base_protected(block)) return true;
        return std::find(needle_guard_.begin(), needle_guard_.end(), block) != needle_guard_.end();
    }
    [[nodiscard]] bool is_effectively_masked(int64_t block) const noexcept {
        return is_dead_block(block) && !is_protected_block(block);
    }
    [[nodiscard]] int64_t dead_block_count() const noexcept {
        int64_t c = 0;
        for (int64_t b = 0; b < n_blocks_; ++b) c += is_dead_block(b) ? 1 : 0;
        return c;
    }
    [[nodiscard]] std::vector<int64_t> dead_blocks() const {
        std::vector<int64_t> v;
        for (int64_t b = 0; b < n_blocks_; ++b) {
            if (is_dead_block(b)) v.push_back(b);
        }
        return v;
    }
    [[nodiscard]] std::vector<int64_t> protected_block_indices() const {
        std::vector<int64_t> v;
        for (int64_t b = 0; b < n_blocks_; ++b) {
            if (is_protected_block(b)) v.push_back(b);
        }
        return v;
    }
    // Little-endian bit order (Python int.to_bytes parity): block b <-> byte b/8, bit b%8.
    void export_bitmask(uint8_t* out, size_t bytes) const noexcept {
        if (!out) return;
        const size_t n = std::min(bytes, mask_.size());
        std::memcpy(out, mask_.data(), n);
        for (size_t i = n; i < bytes; ++i) out[i] = 0;
    }

    // Write -inf into every dead, unprotected score entry (block mode: scores.size() == n_blocks,
    // token mode: scores.size() == total_tokens). Inputs must be finite. `masked` receives the
    // number of entries written.
    template <class FloatContainer,
              class = std::enable_if_t<std::is_floating_point_v<typename FloatContainer::value_type>>>
    DeadSpanStatus mask_indexer_scores(FloatContainer& scores, const int64_t* extra_protected, size_t n_extra,
                                       int64_t* masked = nullptr) const {
        using F = typename FloatContainer::value_type;
        if (extra_protected == nullptr && n_extra != 0) return DeadSpanStatus::BadArgument;
        for (size_t i = 0; i < n_extra; ++i) {
            if (extra_protected[i] < 0 || extra_protected[i] >= n_blocks_) return DeadSpanStatus::OutOfBounds;
        }
        for (size_t i = 0; i < scores.size(); ++i) {
            if (!std::isfinite(static_cast<double>(scores[i]))) return DeadSpanStatus::NonFiniteScore;
        }
        const bool block_mode = static_cast<int64_t>(scores.size()) == n_blocks_;
        const bool token_mode = static_cast<int64_t>(scores.size()) == total_tokens_;
        if (!block_mode && !token_mode) return DeadSpanStatus::ScoreLengthMismatch;
        int64_t count = 0;
        const auto protected_now = [&](int64_t blk) noexcept {
            if (is_protected_block(blk)) return true;
            for (size_t i = 0; i < n_extra; ++i) {
                if (extra_protected[i] == blk) return true;
            }
            return false;
        };
        for (size_t i = 0; i < scores.size(); ++i) {
            const int64_t blk = block_mode ? static_cast<int64_t>(i) : static_cast<int64_t>(i) / block_size_;
            if (is_dead_block(blk) && !protected_now(blk)) {
                scores[i] = -std::numeric_limits<F>::infinity();
                ++count;
            }
        }
        if (masked) *masked = count;
        return DeadSpanStatus::Ok;
    }

    // Active-needle simulation: the needle's block is protected, every masked block is dead AND
    // unprotected, prefix state is untouched (100 % hit, never invalidated).
    struct NeedleSim {
        bool active_needle_preserved = false;
        double masked_noise_fraction = 0.0;
        int64_t masked_blocks = 0;
        double needle_score = 0.0;
        double prefix_cache_hit_pct = 100.0;
        bool prefix_cache_invalidated = false;
    };
    [[nodiscard]] NeedleSim simulate_active_needle(const std::vector<double>& scores, int64_t active_needle_token) const {
        NeedleSim sim;
        if (active_needle_token < 0 || active_needle_token >= total_tokens_) {
            sim.active_needle_preserved = false;
            return sim;
        }
        const int64_t needle_block = active_needle_token / block_size_;
        std::vector<double> masked = scores;
        if (masked.empty() || static_cast<int64_t>(masked.size()) != n_blocks_) {
            sim.active_needle_preserved = false;
            return sim;
        }
        const DeadSpanStatus st = mask_indexer_scores(masked, &needle_block, 1, &sim.masked_blocks);
        if (st != DeadSpanStatus::Ok) {
            sim.active_needle_preserved = false;
            return sim;
        }
        sim.needle_score = masked[static_cast<size_t>(needle_block)];
        sim.active_needle_preserved = std::isfinite(sim.needle_score);
        const int64_t protected_total = static_cast<int64_t>(protected_block_indices().size());
        const int64_t unprotected = n_blocks_ - protected_total - (is_protected_block(needle_block) ? 0 : 1);
        sim.masked_noise_fraction = unprotected > 0 ? static_cast<double>(sim.masked_blocks) / static_cast<double>(unprotected) : 0.0;
        sim.prefix_cache_hit_pct = 100.0;
        sim.prefix_cache_invalidated = false;
        return sim;
    }

private:
    [[nodiscard]] bool base_protected(int64_t block) const noexcept {
        return block < system_pin_blocks_ || block >= n_blocks_ - recent_keep_blocks_;
    }
    void ensure_mandatory_pins() {
        // Recency floor of kNeedleGuardRecentBlocks and sink floor of kNeedleGuardSinkBlocks.
        recent_keep_blocks_ = std::max(recent_keep_blocks_, std::min(kNeedleGuardRecentBlocks, n_blocks_));
        system_pin_blocks_ = std::max(system_pin_blocks_, std::min(kNeedleGuardSinkBlocks, n_blocks_));
    }
    void rebuild() noexcept {
        std::fill(mask_.begin(), mask_.end(), uint8_t{0});
        // Merge adjacent/overlapping spans: their union can fully cover a block even when no
        // individual span does. Partial blocks are never marked.
        std::vector<DeadSpan> merged;
        for (const DeadSpan& s : dead_spans_) {  // dead_spans_ is kept sorted by (start, end)
            if (!merged.empty() && s.start <= merged.back().end)
                merged.back().end = std::max(merged.back().end, s.end);
            else
                merged.push_back(s);
        }
        for (const DeadSpan& s : merged) {
            const int64_t first_full = (s.start + block_size_ - 1) / block_size_;
            const int64_t last_full = s.end / block_size_ - 1;
            for (int64_t blk = first_full; blk <= last_full; ++blk) {
                if (blk < 0 || blk >= n_blocks_) continue;
                mask_[static_cast<size_t>(blk) >> 3] |= static_cast<uint8_t>(1u << (blk & 7));
            }
        }
    }

    int64_t block_size_ = kDsaBlockTokens;
    int64_t max_total_tokens_ = kDsaMaxTotalTokens;
    int slots_ = 1;
    bool capacity_ok_ = true;
    int64_t total_tokens_ = 0;
    int64_t n_blocks_ = 0;
    int64_t system_pin_blocks_ = 0;
    int64_t recent_keep_blocks_ = 0;
    std::vector<uint8_t> mask_;        // bytes_for_blocks(n_blocks) bytes (bit b%8 of byte b/8)
    std::vector<DeadSpan> dead_spans_;
    std::vector<int64_t> needle_guard_;
};

// ---------------------------------------------------------------------------------------
// (C2) CalibratedDSAAdaptiveKController (CONTRACT_11 (b))
// ---------------------------------------------------------------------------------------

inline constexpr int64_t kK4V2BytesPerTokLayer = 256;  // K4V2 bytes per token per DSA layer [C]
inline constexpr int64_t kIdxKBytesPerTokLayer = 72;   // IdxK bytes per token per DSA layer [C]
inline constexpr int64_t kNumDsaLayers = 8;            // NoPE-DSA global attention layers [C]
inline constexpr int64_t kDsaBytesPerTokLayer = kK4V2BytesPerTokLayer + kIdxKBytesPerTokLayer;  // 328
inline constexpr double kIdxKMaxReductionRatio =
    static_cast<double>(kDsaBytesPerTokLayer) / static_cast<double>(kIdxKBytesPerTokLayer);  // 4.5555...
static_assert(kIdxKMaxReductionRatio > 4.5555 && kIdxKMaxReductionRatio <= 4.5556,
              "72 B/tok IdxK floor: (256+72)/72 = 4.5556x");
inline constexpr int64_t kCtx512K = 512 * 1024;
inline constexpr int64_t kDsaMaxCtxTokens = 1 << 22;

enum class IndexerType : uint8_t { margin_raw = 0, ce, hybrid_ce_margin, margin_platt_recalibrated };

[[nodiscard]] inline constexpr bool indexer_is_calibrated(IndexerType t) noexcept {
    return t == IndexerType::ce || t == IndexerType::hybrid_ce_margin || t == IndexerType::margin_platt_recalibrated;
}

[[nodiscard]] inline bool parse_indexer_type(const char* s, IndexerType& out) noexcept {
    if (!s) return false;
    const std::string v(s);
    if (v == "margin_raw") { out = IndexerType::margin_raw; return true; }
    if (v == "ce") { out = IndexerType::ce; return true; }
    if (v == "hybrid_ce_margin") { out = IndexerType::hybrid_ce_margin; return true; }
    if (v == "margin_platt_recalibrated") { out = IndexerType::margin_platt_recalibrated; return true; }
    return false;
}

struct DSAAdaptiveKConfig {
    std::array<int, 5> allowed_k{16, 24, 32, 48, 64};
    double max_ece_for_adaptive = 0.05;
    double max_tau_512k = 0.10;
    int sink_blocks = 2;
    int recency_blocks = 4;
    int min_needle_guard_blocks = 2;

    [[nodiscard]] bool valid() const noexcept {
        if (!std::isfinite(max_ece_for_adaptive) || max_ece_for_adaptive < 0.0 || max_ece_for_adaptive > 1.0) return false;
        if (!std::isfinite(max_tau_512k) || max_tau_512k < 1e-12 || max_tau_512k > 1.0) return false;
        if (sink_blocks < 1 || sink_blocks > 4096 || recency_blocks < 1 || recency_blocks > 4096) return false;
        if (min_needle_guard_blocks < 1 || min_needle_guard_blocks > 4096) return false;
        for (size_t i = 0; i < allowed_k.size(); ++i) {
            if (allowed_k[i] < 1 || allowed_k[i] > 4096) return false;
            if (i > 0 && allowed_k[i] <= allowed_k[i - 1]) return false;
        }
        return true;
    }
    [[nodiscard]] int max_k() const noexcept { return *std::max_element(allowed_k.begin(), allowed_k.end()); }
};

enum class GateReason : uint8_t {
    Calibrated = 0,
    UncalibratedIndexer,
    EceAboveMax,
    CalibrationGate512K,
    InvalidInput,
};

[[nodiscard]] inline constexpr const char* gate_reason_name(GateReason r) noexcept {
    switch (r) {
        case GateReason::Calibrated: return "calibrated";
        case GateReason::UncalibratedIndexer: return "uncalibrated_indexer";
        case GateReason::EceAboveMax: return "ece_above_max";
        case GateReason::CalibrationGate512K: return "calibration_gate_512k";
        case GateReason::InvalidInput: return "invalid_input";
    }
    return "unknown";
}

class InvalidParameterError : public std::runtime_error {
public:
    explicit InvalidParameterError(const std::string& what) : std::runtime_error("InvalidParameterError: " + what) {}
};

// Aggressive tau at >= 512K context, or another calibration hard kill (CONTRACT_11 (b)).
class CalibrationGateError : public std::runtime_error {
public:
    explicit CalibrationGateError(const std::string& what) : std::runtime_error("CalibrationGateError: " + what) {}
};

struct CalibrationVerdict {
    bool adaptive_enabled = false;
    int forced_k = 64;
    GateReason reason = GateReason::InvalidInput;
    IndexerType indexer_type = IndexerType::margin_raw;
    double calibration_ece = 0.0;
    int64_t ctx_tokens = 0;
    double tau = 0.0;
};

struct DSABlockSelection {
    bool ok = false;
    int k_adaptive = 0;
    int k_effective = 0;
    int64_t n_blocks = 0;
    int64_t ctx_tokens = 0;
    double tau = 0.0;
    bool adaptive_enabled = false;
    std::vector<int64_t> selected_blocks;
    std::vector<int64_t> pinned_blocks;
    std::vector<int64_t> sink_block_ids;
    std::vector<int64_t> recency_block_ids;
    std::vector<int64_t> needle_guard_block_ids;
    double tail_mass_at_k = 0.0;
    double kv_read_reduction = 0.0;
    double idxk_max_reduction_ratio = kIdxKMaxReductionRatio;
    int64_t full_read_bytes = 0;
    int64_t actual_read_bytes = 0;
    int64_t saved_bytes_per_step = 0;
    int batch_size = 4;
};

[[nodiscard]] inline int64_t kv_full_read_bytes(int64_t ctx_tokens, int batch_size = 4) {
    return static_cast<int64_t>(batch_size) * kNumDsaLayers * kDsaBytesPerTokLayer * ctx_tokens;
}

[[nodiscard]] inline int64_t kv_actual_read_bytes(int64_t ctx_tokens, int k_blocks, int batch_size = 4) {
    const int64_t per_layer = kIdxKBytesPerTokLayer * ctx_tokens +
                              kK4V2BytesPerTokLayer * kDsaBlockTokens * k_blocks;
    return static_cast<int64_t>(batch_size) * kNumDsaLayers * per_layer;
}

// Exact KV-read reduction full/actual; always <= kIdxKMaxReductionRatio (72 B/tok IdxK floor).
[[nodiscard]] inline double kv_read_reduction_ratio(int64_t ctx_tokens, int k_blocks) {
    const double full = static_cast<double>(kv_full_read_bytes(ctx_tokens));
    const double actual = static_cast<double>(kv_actual_read_bytes(ctx_tokens, k_blocks));
    return full / actual;
}

class CalibratedDSAAdaptiveKController {
public:
    explicit CalibratedDSAAdaptiveKController(const DSAAdaptiveKConfig& cfg = {}) : cfg_(cfg) {
        if (!cfg_.valid()) throw InvalidParameterError("DSAAdaptiveKConfig is invalid");
    }

    [[nodiscard]] const DSAAdaptiveKConfig& config() const noexcept { return cfg_; }

    // Fail-closed verdict: never throws. margin_raw / ece > 0.05 / 512K tau kill / invalid input all
    // resolve to adaptive_enabled=false with forced_k = max(allowed_k) (= 64).
    [[nodiscard]] CalibrationVerdict evaluate_calibration(IndexerType indexer_type, double calibration_ece,
                                                          int64_t ctx_tokens, double tau) const noexcept {
        CalibrationVerdict v;
        v.indexer_type = indexer_type;
        v.forced_k = cfg_.max_k();
        if (!std::isfinite(calibration_ece) || !std::isfinite(tau) || calibration_ece < 0.0 ||
            calibration_ece > 1e6 || tau < 1e-12 || tau > 1.0 || ctx_tokens < 1 || ctx_tokens > kDsaMaxCtxTokens) {
            v.reason = GateReason::InvalidInput;
            v.calibration_ece = std::isfinite(calibration_ece) ? calibration_ece : 0.0;
            v.ctx_tokens = ctx_tokens;
            v.tau = std::isfinite(tau) ? tau : 0.0;
            return v;
        }
        v.calibration_ece = calibration_ece;
        v.ctx_tokens = ctx_tokens;
        v.tau = tau;
        if (ctx_tokens >= kCtx512K && tau > cfg_.max_tau_512k) {
            v.reason = GateReason::CalibrationGate512K;  // N58-Inv2 KILL: tau=0.20 @512K cap 0.634 vs Oracle 0.761
            return v;
        }
        const bool calibrated = indexer_is_calibrated(indexer_type);
        const bool ece_ok = calibration_ece <= cfg_.max_ece_for_adaptive;
        v.adaptive_enabled = calibrated && ece_ok;
        v.reason = v.adaptive_enabled ? GateReason::Calibrated
                                      : (!calibrated ? GateReason::UncalibratedIndexer : GateReason::EceAboveMax);
        return v;
    }

    // CONTRACT_11 parity: throws CalibrationGateError on the 512K tau kill, InvalidParameterError on
    // bad inputs.
    [[nodiscard]] CalibrationVerdict evaluate_calibration_strict(IndexerType indexer_type, double calibration_ece,
                                                                 int64_t ctx_tokens, double tau) const {
        const CalibrationVerdict v = evaluate_calibration(indexer_type, calibration_ece, ctx_tokens, tau);
        if (v.reason == GateReason::InvalidInput) throw InvalidParameterError("calibration inputs are invalid");
        if (v.reason == GateReason::CalibrationGate512K) {
            throw CalibrationGateError("aggressive tau=" + std::to_string(tau) + " at ctx_tokens=" +
                                       std::to_string(ctx_tokens) + " >= 512K exceeds max_tau_512k=" +
                                       std::to_string(cfg_.max_tau_512k) +
                                       " (N58-Inv2 KILL: cap 0.634 vs Oracle 0.761, needle p01/min=0.000 [SIM])");
        }
        return v;
    }

    // Deterministic block selection with mandatory sink/recency/needle pins + exact read model.
    // Strict: throws InvalidParameterError / CalibrationGateError exactly like the Core v8 module.
    [[nodiscard]] DSABlockSelection select_adaptive_blocks(const double* block_scores, size_t n_scores,
                                                           const double* needle_margins, size_t n_margins,
                                                           int64_t ctx_tokens, double tau, IndexerType indexer_type,
                                                           double calibration_ece, int batch_size = 4) const {
        if (!block_scores || !needle_margins) throw InvalidParameterError("scores/margins must not be null");
        const int64_t n_blocks = require_ctx_tokens(ctx_tokens);
        if (batch_size < 1 || batch_size > 64) throw InvalidParameterError("batch_size must be in [1, 64]");
        if (static_cast<int64_t>(n_scores) != n_blocks || static_cast<int64_t>(n_margins) != n_blocks)
            throw InvalidParameterError("scores/margins length must equal n_blocks");
        require_score_seq(block_scores, n_blocks);
        require_score_seq(needle_margins, n_blocks);
        const int guard_total = cfg_.sink_blocks + cfg_.recency_blocks + cfg_.min_needle_guard_blocks;
        if (n_blocks < guard_total)
            throw InvalidParameterError("n_blocks < sink+recency+needle_guard: mandatory needle-guard cannot be satisfied");
        const CalibrationVerdict verdict = evaluate_calibration_strict(indexer_type, calibration_ece, ctx_tokens, tau);
        return build_selection(block_scores, needle_margins, ctx_tokens, tau, verdict, batch_size);
    }

    // Engine-safe wrapper: never throws. Any invalid input fails closed to the forced K = 64 with the
    // mandatory pins still applied (needle guard is never optional); malformed buffers return ok=false.
    [[nodiscard]] DSABlockSelection select_adaptive_blocks_or_forced(const double* block_scores, size_t n_scores,
                                                                    const double* needle_margins, size_t n_margins,
                                                                    int64_t ctx_tokens, double tau,
                                                                    IndexerType indexer_type, double calibration_ece,
                                                                    int batch_size = 4) const noexcept {
        DSABlockSelection empty;
        if (!block_scores || !needle_margins) return empty;
        if (ctx_tokens < kDsaBlockTokens || ctx_tokens > kDsaMaxCtxTokens || ctx_tokens % kDsaBlockTokens != 0) return empty;
        if (batch_size < 1 || batch_size > 64) return empty;
        const int64_t n_blocks = ctx_tokens / kDsaBlockTokens;
        if (static_cast<int64_t>(n_scores) != n_blocks || static_cast<int64_t>(n_margins) != n_blocks) return empty;
        const int guard_total = cfg_.sink_blocks + cfg_.recency_blocks + cfg_.min_needle_guard_blocks;
        if (n_blocks < guard_total) return empty;
        for (int64_t i = 0; i < n_blocks; ++i) {
            if (!std::isfinite(block_scores[i]) || !std::isfinite(needle_margins[i])) return empty;
        }
        const CalibrationVerdict verdict = evaluate_calibration(indexer_type, calibration_ece, ctx_tokens, tau);
        try {
            DSABlockSelection sel = build_selection(block_scores, needle_margins, ctx_tokens,
                                                    std::isfinite(verdict.tau) ? verdict.tau : tau, verdict, batch_size);
            sel.ok = true;
            return sel;
        } catch (...) {
            return empty;
        }
    }

    [[nodiscard]] static int64_t require_ctx_tokens(int64_t ctx_tokens) {
        if (ctx_tokens < kDsaBlockTokens || ctx_tokens > kDsaMaxCtxTokens || ctx_tokens % kDsaBlockTokens != 0)
            throw InvalidParameterError("ctx_tokens must be a multiple of 256 in [256, 2^22]");
        return ctx_tokens / kDsaBlockTokens;
    }

private:
    static void require_score_seq(const double* v, int64_t n) {
        for (int64_t i = 0; i < n; ++i) {
            if (!std::isfinite(v[i])) throw InvalidParameterError("scores/margins must be finite");
        }
    }

    [[nodiscard]] DSABlockSelection build_selection(const double* block_scores, const double* needle_margins,
                                                    int64_t ctx_tokens, double tau, const CalibrationVerdict& verdict,
                                                    int batch_size) const {
        const int64_t n_blocks = ctx_tokens / kDsaBlockTokens;
        // Ranking: deterministic sort by (-score, index).
        std::vector<int64_t> order(static_cast<size_t>(n_blocks));
        for (int64_t i = 0; i < n_blocks; ++i) order[static_cast<size_t>(i)] = i;
        std::sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
            if (block_scores[static_cast<size_t>(a)] != block_scores[static_cast<size_t>(b)])
                return block_scores[static_cast<size_t>(a)] > block_scores[static_cast<size_t>(b)];
            return a < b;
        });
        double max_s = block_scores[0];
        for (int64_t i = 1; i < n_blocks; ++i) max_s = std::max(max_s, block_scores[static_cast<size_t>(i)]);
        std::vector<double> mass(static_cast<size_t>(n_blocks));
        double sum = 0.0;
        for (int64_t i = 0; i < n_blocks; ++i) {
            mass[static_cast<size_t>(i)] = std::exp(block_scores[static_cast<size_t>(i)] - max_s);
            sum += mass[static_cast<size_t>(i)];
        }
        for (int64_t i = 0; i < n_blocks; ++i) mass[static_cast<size_t>(i)] /= sum;
        std::vector<double> cum(static_cast<size_t>(n_blocks));
        double c = 0.0;
        for (int64_t r = 0; r < n_blocks; ++r) {
            c += mass[static_cast<size_t>(order[static_cast<size_t>(r)])];
            cum[static_cast<size_t>(r)] = c;
        }
        int k_adaptive = 0;
        double tail_at_k = 0.0;
        if (verdict.adaptive_enabled) {
            k_adaptive = std::min(cfg_.max_k(), static_cast<int>(n_blocks));
            tail_at_k = 1.0 - cum[static_cast<size_t>(k_adaptive - 1)];
            for (int k_cand : cfg_.allowed_k) {
                if (static_cast<int64_t>(k_cand) > n_blocks) break;
                const double tail = 1.0 - cum[static_cast<size_t>(k_cand - 1)];
                if (tail <= tau) {
                    k_adaptive = k_cand;
                    tail_at_k = tail;
                    break;
                }
            }
        } else {
            k_adaptive = std::min(verdict.forced_k, static_cast<int>(n_blocks));
            tail_at_k = 1.0 - cum[static_cast<size_t>(k_adaptive - 1)];
        }
        std::vector<char> top_k(static_cast<size_t>(n_blocks), 0);
        for (int r = 0; r < k_adaptive; ++r) top_k[static_cast<size_t>(order[static_cast<size_t>(r)])] = 1;
        std::vector<char> pinned(static_cast<size_t>(n_blocks), 0);
        DSABlockSelection sel;
        for (int s = 0; s < cfg_.sink_blocks; ++s) {
            pinned[static_cast<size_t>(s)] = 1;
            sel.sink_block_ids.push_back(s);
        }
        for (int64_t r = n_blocks - cfg_.recency_blocks; r < n_blocks; ++r) {
            pinned[static_cast<size_t>(r)] = 1;
            sel.recency_block_ids.push_back(r);
        }
        // Needle suspects: highest query-margin/score-spike among non-pinned blocks (ties -> lower index).
        std::vector<int64_t> needle_order;
        for (int64_t i = 0; i < n_blocks; ++i) {
            if (!pinned[static_cast<size_t>(i)]) needle_order.push_back(i);
        }
        std::sort(needle_order.begin(), needle_order.end(), [&](int64_t a, int64_t b) {
            if (needle_margins[static_cast<size_t>(a)] != needle_margins[static_cast<size_t>(b)])
                return needle_margins[static_cast<size_t>(a)] > needle_margins[static_cast<size_t>(b)];
            return a < b;
        });
        for (int i = 0; i < cfg_.min_needle_guard_blocks && i < static_cast<int>(needle_order.size()); ++i) {
            const int64_t blk = needle_order[static_cast<size_t>(i)];
            pinned[static_cast<size_t>(blk)] = 1;
            sel.needle_guard_block_ids.push_back(blk);
        }
        for (int64_t i = 0; i < n_blocks; ++i) {
            if (top_k[static_cast<size_t>(i)] || pinned[static_cast<size_t>(i)]) sel.selected_blocks.push_back(i);
        }
        sel.k_adaptive = k_adaptive;
        sel.k_effective = static_cast<int>(sel.selected_blocks.size());
        sel.n_blocks = n_blocks;
        sel.ctx_tokens = ctx_tokens;
        sel.tau = tau;
        sel.adaptive_enabled = verdict.adaptive_enabled;
        sel.tail_mass_at_k = tail_at_k;
        sel.kv_read_reduction = kv_read_reduction_ratio(ctx_tokens, sel.k_effective);
        sel.idxk_max_reduction_ratio = kIdxKMaxReductionRatio;
        if (sel.kv_read_reduction > kIdxKMaxReductionRatio + 1e-9)
            throw InvalidParameterError("IdxK floor invariant broken");
        sel.full_read_bytes = kv_full_read_bytes(ctx_tokens, batch_size);
        sel.actual_read_bytes = kv_actual_read_bytes(ctx_tokens, sel.k_effective, batch_size);
        sel.saved_bytes_per_step = sel.full_read_bytes - sel.actual_read_bytes;
        sel.batch_size = batch_size;
        return sel;
    }

    DSAAdaptiveKConfig cfg_;
};

// True when the adaptive-K controller may drive the live DSA top-K (flag default OFF).
[[nodiscard]] inline bool dsa_adaptive_k_live() noexcept {
    return dsa_adaptive_k_calibrated_enabled();
}

}  // namespace hf::nemochonk::w134e
