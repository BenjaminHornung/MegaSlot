#pragma once

// AGSPEC: emission-form live D-SAM + SpecSplice O(M) prefix-trie dedup + TLAR gate.
//
// 100% header-only C++20, CPU-only (0 CUs, 0 B VRAM, zero CUDA/HIP dependencies,
// no dependency on any other nemochonk header). Namespace: hf::nemochonk::agspec.
//
//   - CompactTokenSAM    Flat-array online suffix automaton over int32_t token ids.
//                        <= 2N-1 states, <= 3N-4 transitions, expected O(1) append and
//                        lookup. Transitions live in ONE shared pool as per-state
//                        power-of-two blocks (dense scan for <= 8 edges, open-addressed
//                        for larger blocks). No per-state heap object, never an
//                        unordered_map. State = 24 B, transition = 8 B, token = 4 B.
//   - DraftLengthScale   Online per-session draft-length scale alpha in [0.05, 12].
//   - AgspecCorpus       3 tiers: Session (trailing window), Workspace (raw file tokens
//                        + emission-form shadow views: unified-diff ' ' / '-' prefixed
//                        views and a JSON-escaped string view), Global.
//   - TlarController     Causal retrieval gate (half-life H = 32) with dynamic width k_t.
//   - SpecSpliceBuilder  Merges neural draft-tree nodes (M <= 16) with CPU-SAM
//                        continuations at the root and at any neural splice point via a
//                        hash-keyed (parent, token) prefix trie. Dedup is O(M) expected;
//                        best-first (priority-queue) selection keeps the output strictly
//                        ancestor-closed and duplicate-free, with the prefix-aware
//                        survival bound S_hat(v) <= lambda * S_hat(g) for CPU nodes.
//
// Runtime opt-in (read by the Phase-B wiring, NOT by this header): NEFON_AGSPEC=1.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace hf {
namespace nemochonk {
namespace agspec {

// Document / file boundary marker inside a corpus. Real token ids are >= 0.
inline constexpr int32_t kSeparatorToken = -2;

// ---------------------------------------------------------------------------
// CompactTokenSAM
// ---------------------------------------------------------------------------

class CompactTokenSAM {
public:
    static constexpr int      kMaxOnlinePropHops = 64;
    static constexpr size_t   kMaxTokens         = size_t{1} << 26;  // 67M tokens
    static constexpr uint32_t kNoBlk             = 0xFFFFFFFFu;

    struct Match {
        int32_t state = 0;
        int32_t len   = 0;
    };

    CompactTokenSAM() { reset(); }

    void reset() {
        corpus_.clear();
        st_.clear();
        edges_.clear();
        for (auto& f : freelist_) f = kNoBlk;
        transitions_ = 0;
        occ_exact_   = true;
        State root{};
        root.len     = 0;
        root.link    = -1;
        root.min_end = -1;
        root.occ     = 0;
        root.blk     = kNoBlk;
        root.meta    = 0;
        st_.push_back(root);
        last_ = 0;
    }

    size_t size() const noexcept { return corpus_.size(); }
    bool   empty() const noexcept { return corpus_.empty(); }
    size_t state_count() const noexcept { return st_.size(); }
    size_t transition_count() const noexcept { return transitions_; }
    const int32_t* data() const noexcept { return corpus_.data(); }
    bool   occ_is_exact() const noexcept { return occ_exact_; }

    // Capacity-based footprint (what the allocator actually holds).
    size_t memory_bytes() const noexcept {
        return sizeof(*this) + corpus_.capacity() * sizeof(int32_t) +
               st_.capacity() * sizeof(State) + edges_.capacity() * sizeof(Edge);
    }
    // Size-based footprint (live data only).
    size_t live_bytes() const noexcept {
        return sizeof(*this) + corpus_.size() * sizeof(int32_t) + st_.size() * sizeof(State) +
               edges_.size() * sizeof(Edge);
    }

    void shrink_to_fit() {
        corpus_.shrink_to_fit();
        st_.shrink_to_fit();
        edges_.shrink_to_fit();
    }

    int32_t len(int32_t s) const noexcept { return st_[static_cast<size_t>(s)].len; }
    int32_t link(int32_t s) const noexcept { return st_[static_cast<size_t>(s)].link; }
    int32_t min_endpos(int32_t s) const noexcept { return st_[static_cast<size_t>(s)].min_end; }
    uint32_t occ_count(int32_t s) const noexcept { return st_[static_cast<size_t>(s)].occ; }

    // Amortized expected O(1). Returns false (fail-closed) when the corpus is full.
    bool append(int32_t tok) {
        if (corpus_.size() >= kMaxTokens) return false;
        const int32_t i = static_cast<int32_t>(corpus_.size());
        grow_to(corpus_, corpus_.size() + 1);
        corpus_.push_back(tok);

        const int32_t cur = new_state(st_[static_cast<size_t>(last_)].len + 1, 0, i, 1u);
        int32_t p = last_;
        while (p != -1) {
            if (find_slot(p, tok) >= 0) break;
            insert_edge(p, tok, cur);
            p = st_[static_cast<size_t>(p)].link;
        }
        if (p == -1) {
            st_[static_cast<size_t>(cur)].link = 0;
        } else {
            const int64_t sl = find_slot(p, tok);
            const int32_t q  = edges_[static_cast<size_t>(sl)].to;
            if (st_[static_cast<size_t>(p)].len + 1 == st_[static_cast<size_t>(q)].len) {
                st_[static_cast<size_t>(cur)].link = q;
            } else {
                const State qs = st_[static_cast<size_t>(q)];
                const int32_t cl =
                    new_state(st_[static_cast<size_t>(p)].len + 1, qs.link, qs.min_end, qs.occ);
                clone_edges(q, cl);
                while (p != -1) {
                    const int64_t s2 = find_slot(p, tok);
                    if (s2 < 0 || edges_[static_cast<size_t>(s2)].to != q) break;
                    edges_[static_cast<size_t>(s2)].to = cl;
                    p = st_[static_cast<size_t>(p)].link;
                }
                st_[static_cast<size_t>(q)].link   = cl;
                st_[static_cast<size_t>(cur)].link = cl;
            }
        }
        last_ = cur;

        // Online occurrence propagation, capped (exact whenever link-chain depth <= 64).
        int hops = 0;
        for (int32_t s = st_[static_cast<size_t>(cur)].link; s > 0;
             s = st_[static_cast<size_t>(s)].link) {
            if (hops++ >= kMaxOnlinePropHops) {
                occ_exact_ = false;
                break;
            }
            ++st_[static_cast<size_t>(s)].occ;
        }
        return true;
    }

    bool append_batch(const int32_t* toks, size_t n) {
        if (!toks) return n == 0;
        for (size_t i = 0; i < n; ++i) {
            if (!append(toks[i])) return false;
        }
        return true;
    }

    // Recompute exact occurrence counts over the suffix-link tree (O(states), cold path).
    void refresh_exact_occ() {
        const size_t n = st_.size();
        int32_t max_len = 0;
        for (size_t s = 0; s < n; ++s) max_len = std::max(max_len, st_[s].len);
        std::vector<uint32_t> bucket(static_cast<size_t>(max_len) + 2, 0);
        for (size_t s = 0; s < n; ++s) ++bucket[static_cast<size_t>(st_[s].len)];
        for (size_t l = 1; l < bucket.size(); ++l) bucket[l] += bucket[l - 1];
        std::vector<int32_t> order(n);
        for (size_t s = n; s-- > 0;) {
            order[--bucket[static_cast<size_t>(st_[s].len)]] = static_cast<int32_t>(s);
        }
        for (size_t s = 0; s < n; ++s) {
            // Non-clone (prefix) states are exactly those with len == min_end + 1.
            st_[s].occ = (s != 0 && st_[s].len == st_[s].min_end + 1) ? 1u : 0u;
        }
        for (size_t k = n; k-- > 1;) {
            const int32_t s = order[k];
            const int32_t l = st_[static_cast<size_t>(s)].link;
            if (l > 0) st_[static_cast<size_t>(l)].occ += st_[static_cast<size_t>(s)].occ;
        }
        occ_exact_ = true;
    }

    // Keep only the trailing `keep` tokens and rebuild (used by the session window).
    void trim_to_tail(size_t keep) {
        if (corpus_.size() <= keep) return;
        std::vector<int32_t> tail(corpus_.end() - static_cast<std::ptrdiff_t>(keep), corpus_.end());
        reset();
        for (int32_t t : tail) append(t);
    }

    // One transition. Returns -1 when absent.
    int32_t step(int32_t s, int32_t tok) const noexcept {
        if (s < 0 || static_cast<size_t>(s) >= st_.size()) return -1;
        const int64_t sl = find_slot(s, tok);
        return sl < 0 ? -1 : edges_[static_cast<size_t>(sl)].to;
    }

    // Walk a pattern from the root. Returns the state or -1 if it is not a substring.
    int32_t find(const int32_t* pat, size_t n) const noexcept {
        int32_t s = 0;
        for (size_t i = 0; i < n; ++i) {
            s = step(s, pat[i]);
            if (s < 0) return -1;
        }
        return s;
    }

    // Matching statistics over the trailing `max_tail` tokens of `ctx`: the longest
    // suffix of ctx that is a substring of the corpus, and the state holding it.
    Match longest_suffix_match(const int32_t* ctx, size_t n, size_t max_tail = 64) const noexcept {
        Match m;
        if (!ctx || n == 0) return m;
        const size_t b = n > max_tail ? n - max_tail : 0;
        int32_t s = 0, l = 0;
        for (size_t i = b; i < n; ++i) {
            const int32_t t = ctx[i];
            for (;;) {
                const int64_t sl = find_slot(s, t);
                if (sl >= 0) {
                    s = edges_[static_cast<size_t>(sl)].to;
                    ++l;
                    break;
                }
                if (s == 0) {
                    l = 0;
                    break;
                }
                s = st_[static_cast<size_t>(s)].link;
                l = st_[static_cast<size_t>(s)].len;
            }
        }
        m.state = s;
        m.len   = l;
        return m;
    }

    // Tokens that followed the first occurrence of state `s` (stops at a separator).
    size_t continuation(int32_t s, int32_t* out, size_t max_len) const noexcept {
        if (s <= 0 || static_cast<size_t>(s) >= st_.size() || !out) return 0;
        size_t p = static_cast<size_t>(st_[static_cast<size_t>(s)].min_end) + 1;
        size_t k = 0;
        while (p < corpus_.size() && k < max_len) {
            const int32_t t = corpus_[p];
            if (t == kSeparatorToken) break;
            out[k++] = t;
            ++p;
        }
        return k;
    }

private:
    struct State {
        int32_t  len;
        int32_t  link;
        int32_t  min_end;
        uint32_t occ;
        uint32_t blk;   // offset of the transition block in edges_ (or kNoBlk)
        uint32_t meta;  // [31:27] log2(block capacity), [26:0] edge count
    };
    struct Edge {
        int32_t tok;
        int32_t to;  // -1 = empty slot (hashed blocks)
    };
    static_assert(sizeof(State) == 24, "State must stay 24 B");
    static_assert(sizeof(Edge) == 8, "Edge must stay 8 B");

    static constexpr uint32_t kDenseMaxLog2 = 3;  // blocks of <= 8 edges are scanned linearly
    static constexpr uint32_t kCntMask      = (1u << 27) - 1u;

    template <class V>
    static void grow_to(V& v, size_t need) {
        if (need > v.capacity()) {
            const size_t c = v.capacity();
            v.reserve(std::max(need, c + c / 4 + 256));
        }
    }

    static uint32_t hash_tok(int32_t t) noexcept {
        return static_cast<uint32_t>((static_cast<uint64_t>(static_cast<uint32_t>(t)) *
                                      0x9E3779B97F4A7C15ull) >>
                                     32);
    }

    int32_t new_state(int32_t len, int32_t link, int32_t min_end, uint32_t occ) {
        grow_to(st_, st_.size() + 1);
        State s{};
        s.len     = len;
        s.link    = link;
        s.min_end = min_end;
        s.occ     = occ;
        s.blk     = kNoBlk;
        s.meta    = 0;
        st_.push_back(s);
        return static_cast<int32_t>(st_.size() - 1);
    }

    int64_t find_slot(int32_t s, int32_t tok) const noexcept {
        const State& st = st_[static_cast<size_t>(s)];
        if (st.blk == kNoBlk) return -1;
        const uint32_t lg  = st.meta >> 27;
        const Edge*    e   = edges_.data() + st.blk;
        if (lg <= kDenseMaxLog2) {
            const uint32_t cnt = st.meta & kCntMask;
            for (uint32_t i = 0; i < cnt; ++i) {
                if (e[i].tok == tok) return static_cast<int64_t>(st.blk) + i;
            }
            return -1;
        }
        const uint32_t mask = (1u << lg) - 1u;
        uint32_t i          = hash_tok(tok) & mask;
        for (;;) {
            if (e[i].to < 0) return -1;
            if (e[i].tok == tok) return static_cast<int64_t>(st.blk) + i;
            i = (i + 1) & mask;
        }
    }

    uint32_t alloc_block(uint32_t lg) {
        const size_t cap = size_t{1} << lg;
        uint32_t off;
        if (freelist_[lg] != kNoBlk) {
            off            = freelist_[lg];
            freelist_[lg]  = static_cast<uint32_t>(edges_[off].tok);
        } else {
            off = static_cast<uint32_t>(edges_.size());
            grow_to(edges_, edges_.size() + cap);
            edges_.resize(edges_.size() + cap);
        }
        if (lg > kDenseMaxLog2) {
            for (size_t i = 0; i < cap; ++i) {
                edges_[off + i].tok = 0;
                edges_[off + i].to  = -1;
            }
        }
        return off;
    }

    void free_block(uint32_t off, uint32_t lg) {
        edges_[off].tok = static_cast<int32_t>(freelist_[lg]);
        freelist_[lg]   = off;
    }

    // Place an edge into a block that is known to have room.
    void place(uint32_t off, uint32_t lg, uint32_t cnt, int32_t tok, int32_t to) {
        if (lg <= kDenseMaxLog2) {
            edges_[off + cnt] = Edge{tok, to};
            return;
        }
        const uint32_t mask = (1u << lg) - 1u;
        uint32_t i          = hash_tok(tok) & mask;
        while (edges_[off + i].to >= 0) i = (i + 1) & mask;
        edges_[off + i] = Edge{tok, to};
    }

    // Insert a transition that is known to be absent.
    void insert_edge(int32_t s, int32_t tok, int32_t to) {
        ++transitions_;
        State st = st_[static_cast<size_t>(s)];
        if (st.blk == kNoBlk) {
            st.blk  = alloc_block(0);
            st.meta = 0;
        }
        uint32_t lg  = st.meta >> 27;
        uint32_t cnt = st.meta & kCntMask;
        const uint32_t cap = 1u << lg;
        const bool full = (lg <= kDenseMaxLog2) ? (cnt >= cap) : ((cnt + 1) * 4u > cap * 3u);
        if (full) {
            const uint32_t nlg  = lg + 1;
            const uint32_t noff = alloc_block(nlg);
            if (lg <= kDenseMaxLog2) {
                uint32_t k = 0;
                for (uint32_t i = 0; i < cnt; ++i) {
                    const Edge e = edges_[st.blk + i];
                    place(noff, nlg, k++, e.tok, e.to);
                }
            } else {
                uint32_t k = 0;
                for (uint32_t i = 0; i < cap; ++i) {
                    const Edge e = edges_[st.blk + i];
                    if (e.to >= 0) place(noff, nlg, k++, e.tok, e.to);
                }
            }
            free_block(st.blk, lg);
            st.blk = noff;
            lg     = nlg;
        }
        place(st.blk, lg, cnt, tok, to);
        st.meta                      = (lg << 27) | (cnt + 1);
        st_[static_cast<size_t>(s)] = st;
    }

    void clone_edges(int32_t q, int32_t c) {
        State qs = st_[static_cast<size_t>(q)];
        if (qs.blk == kNoBlk) return;
        const uint32_t lg  = qs.meta >> 27;
        const uint32_t cnt = qs.meta & kCntMask;
        const uint32_t cap = 1u << lg;
        const uint32_t off = alloc_block(lg);
        const size_t   n   = (lg <= kDenseMaxLog2) ? cnt : cap;
        std::memcpy(&edges_[off], &edges_[qs.blk], n * sizeof(Edge));
        State& cs = st_[static_cast<size_t>(c)];
        cs.blk    = off;
        cs.meta   = qs.meta;
        transitions_ += cnt;
    }

    std::vector<int32_t> corpus_;
    std::vector<State>   st_;
    std::vector<Edge>    edges_;
    std::array<uint32_t, 32> freelist_{};
    size_t   transitions_ = 0;
    int32_t  last_        = 0;
    bool     occ_exact_   = true;
};

// ---------------------------------------------------------------------------
// DraftLengthScale: online per-session draft-length scale alpha
// ---------------------------------------------------------------------------

class DraftLengthScale {
public:
    static constexpr double kAlphaMin = 0.05;
    static constexpr double kAlphaMax = 12.0;
    static constexpr double kEta      = 0.5;
    static constexpr double kAlpha0   = 1.0;
    static constexpr size_t kCapB1    = 64;
    static constexpr size_t kCapB16   = 24;

    void   reset() noexcept { alpha_ = kAlpha0; }
    double alpha() const noexcept { return alpha_; }

    // Multiplicative update: neutral at 50 % acceptance, x e^{+eta} at 100 %, x e^{-eta} at 0 %.
    void observe(uint32_t accepted, uint32_t drafted) noexcept {
        if (drafted == 0) return;
        const double f = std::min(1.0, static_cast<double>(accepted) / static_cast<double>(drafted));
        alpha_ = std::clamp(alpha_ * std::exp(kEta * (2.0 * f - 1.0)), kAlphaMin, kAlphaMax);
    }

    // 64 at batch <= 1, 24 at batch >= 16, linear in between.
    static size_t cap_for_batch(uint32_t b) noexcept {
        if (b <= 1) return kCapB1;
        if (b >= 16) return kCapB16;
        const double t = static_cast<double>(b - 1) / 15.0;
        return static_cast<size_t>(std::llround(static_cast<double>(kCapB1) -
                                                t * static_cast<double>(kCapB1 - kCapB16)));
    }

    size_t draft_len(size_t base_len, uint32_t batch) const noexcept {
        const size_t cap = cap_for_batch(batch);
        const double v   = alpha_ * static_cast<double>(std::max<size_t>(base_len, 1));
        const size_t r   = static_cast<size_t>(std::llround(std::min(v, static_cast<double>(cap))));
        return std::clamp<size_t>(r, 1, cap);
    }

private:
    double alpha_ = kAlpha0;
};

// ---------------------------------------------------------------------------
// TlarController: causal retrieval gate + dynamic width
// ---------------------------------------------------------------------------

struct TlarConfig {
    uint32_t half_life    = 32;
    uint32_t k_min        = 1;
    uint32_t k_max        = 4;
    double   rho0         = 0.5;
    double   tau_on       = 0.15;  // gate opens at rho_hat >= tau_on
    double   tau_off      = 0.08;  // gate closes at rho_hat <  tau_off (hysteresis)
    uint32_t probe_period = 16;    // while closed, 1 width-k_min probe every N steps
};

class TlarController {
public:
    using Config = TlarConfig;
    struct Decision {
        bool     gate  = false;  // g_t: perform retrieval this step
        bool     probe = false;  // retrieval is a suppressed-state probe
        uint32_t k     = 0;      // k_t = clip(ceil(k_max * rho_hat), k_min, k_max)
    };

    explicit TlarController(Config c = Config{}) : cfg_(c) { reset(); }

    void reset() noexcept {
        cfg_.half_life    = std::max<uint32_t>(cfg_.half_life, 1);
        cfg_.k_min        = std::max<uint32_t>(cfg_.k_min, 1);
        cfg_.k_max        = std::max(cfg_.k_max, cfg_.k_min);
        cfg_.probe_period = std::max<uint32_t>(cfg_.probe_period, 1);
        a_    = 1.0 - std::exp2(-1.0 / static_cast<double>(cfg_.half_life));
        rho_  = std::clamp(cfg_.rho0, 0.0, 1.0);
        gate_ = rho_ >= cfg_.tau_off;
        since_probe_ = 0;
    }

    double rho_hat() const noexcept { return rho_; }
    double ema_alpha() const noexcept { return a_; }
    bool   gate_open() const noexcept { return gate_; }

    uint32_t width() const noexcept {
        const double v = std::ceil(static_cast<double>(cfg_.k_max) * rho_);
        const double c = std::clamp(v, static_cast<double>(cfg_.k_min), static_cast<double>(cfg_.k_max));
        return static_cast<uint32_t>(c);
    }

    // Call once per decoding step BEFORE retrieval.
    Decision decide() noexcept {
        Decision d;
        if (gate_) {
            d.gate = true;
            d.k    = width();
            return d;
        }
        if (++since_probe_ >= cfg_.probe_period) {
            since_probe_ = 0;
            d.gate       = true;
            d.probe      = true;
            d.k          = cfg_.k_min;
        }
        return d;
    }

    // Report the verified outcome (accepted fraction in [0,1]) of a step that retrieved.
    void observe(double success) noexcept {
        if (!(success >= 0.0)) success = 0.0;  // NaN / negative -> miss
        if (success > 1.0) success = 1.0;
        rho_ = (1.0 - a_) * rho_ + a_ * success;
        if (gate_ && rho_ < cfg_.tau_off) {
            gate_        = false;
            since_probe_ = 0;
        } else if (!gate_ && rho_ >= cfg_.tau_on) {
            gate_ = true;
        }
    }

private:
    Config   cfg_;
    double   a_           = 0.0;
    double   rho_         = 0.5;
    bool     gate_        = true;
    uint32_t since_probe_ = 0;
};

// ---------------------------------------------------------------------------
// MissBackoffController: ArcFlash 0067 exponential miss backoff (2..256 steps)
// ---------------------------------------------------------------------------

struct BackoffConfig {
    uint32_t min_steps = 2;    // first verified miss skips 2 decode steps
    uint32_t max_steps = 256;  // ceiling: 2 -> 4 -> 8 -> 16 -> 32 -> 64 -> 128 -> 256
};

class MissBackoffController {
public:
    using Config = BackoffConfig;

    explicit MissBackoffController(Config c = Config{}) noexcept : cfg_(c) {
        cfg_.min_steps = std::max<uint32_t>(cfg_.min_steps, 1u);
        cfg_.max_steps = std::max<uint32_t>(cfg_.max_steps, cfg_.min_steps);
        reset();
    }

    void reset() noexcept {
        current_backoff_    = 0;
        cooldown_remaining_ = 0;
        consecutive_misses_ = 0;
    }

    // Call once per decoding step BEFORE attempting SAM retrieval.
    // Returns true iff SAM is allowed to draft on this step.
    bool should_attempt() noexcept {
        if (cooldown_remaining_ > 0) {
            --cooldown_remaining_;
            ++suppressed_steps_;
            return false;
        }
        return true;
    }

    // Verified SAM miss (0 accepted draft tokens): arms/doubles backoff in [min_steps, max_steps].
    void on_miss() noexcept {
        ++consecutive_misses_;
        if (current_backoff_ == 0) {
            current_backoff_ = cfg_.min_steps;
        } else if (current_backoff_ < cfg_.max_steps) {
            const uint32_t doubled = (current_backoff_ <= cfg_.max_steps / 2u)
                                         ? (current_backoff_ * 2u)
                                         : cfg_.max_steps;
            current_backoff_ = std::min(cfg_.max_steps, doubled);
        }
        cooldown_remaining_ = current_backoff_;
    }

    // Verified SAM hit (>= 1 accepted draft token): resets immediately.
    void on_hit() noexcept { reset(); }

    // New tool output or file block ingested: resets backoff immediately.
    void on_block_ingested() noexcept { reset(); }

    // Convenience hook matching verify outcome (accepted, drafted).
    void observe(uint32_t accepted, uint32_t drafted) noexcept {
        if (drafted == 0) return;
        if (accepted > 0) on_hit();
        else on_miss();
    }

    bool     is_backing_off() const noexcept { return cooldown_remaining_ > 0; }
    uint32_t remaining() const noexcept { return cooldown_remaining_; }
    uint32_t current_interval() const noexcept { return current_backoff_; }
    uint32_t consecutive_misses() const noexcept { return consecutive_misses_; }
    uint64_t suppressed_steps() const noexcept { return suppressed_steps_; }
    const Config& config() const noexcept { return cfg_; }

private:
    Config   cfg_;
    uint32_t current_backoff_    = 0;
    uint32_t cooldown_remaining_ = 0;
    uint32_t consecutive_misses_ = 0;
    uint64_t suppressed_steps_   = 0;
};

// ---------------------------------------------------------------------------
// Emission-form shadow views (text level, tokenizer agnostic)
// ---------------------------------------------------------------------------

namespace detail {

inline std::string prefix_lines(std::string_view text, char prefix) {
    std::string out;
    out.reserve(text.size() + text.size() / 16 + 2);
    bool at_start = true;
    for (char c : text) {
        if (at_start) {
            out.push_back(prefix);
            at_start = false;
        }
        out.push_back(c);
        if (c == '\n') at_start = true;
    }
    return out;
}

}  // namespace detail

// Unified-diff context view: every line prefixed with ' '.
inline std::string make_keep_view(std::string_view text) { return detail::prefix_lines(text, ' '); }
// Unified-diff deleted-line view: every line prefixed with '-'.
inline std::string make_delete_view(std::string_view text) { return detail::prefix_lines(text, '-'); }
// JSON string-content view (no surrounding quotes).
inline std::string make_json_escaped_view(std::string_view text) {
    static const char* hex = "0123456789abcdef";
    std::string out;
    out.reserve(text.size() + text.size() / 8 + 2);
    for (char ch : text) {
        const unsigned char c = static_cast<unsigned char>(ch);
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            default:
                if (c < 0x20) {
                    out += "\\u00";
                    out.push_back(hex[(c >> 4) & 0xF]);
                    out.push_back(hex[c & 0xF]);
                } else {
                    out.push_back(ch);
                }
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// AgspecCorpus: Session / Workspace / Global tiers
// ---------------------------------------------------------------------------

enum class Tier : uint8_t { Session = 0, Workspace = 1, Global = 2 };

inline constexpr size_t kMaxDraft = 64;
inline constexpr size_t kMaxRetrieveK = 8;

struct Candidate {
    Tier     tier      = Tier::Session;
    int32_t  match_len = 0;
    uint32_t len       = 0;
    double   conf      = 0.0;
    std::array<int32_t, kMaxDraft> tok{};
    uint32_t occ       = 0;  // corroborating occurrence count in the matching SAM tier
};

struct AgspecConfig {
    static constexpr size_t kDefaultSessionWindow = 8192;
    static constexpr size_t kMinSessionWindow     = 256;
    static constexpr size_t kMaxSessionWindow     = 65536;

    size_t session_window = kDefaultSessionWindow;  // trailing tokens kept for S_s (Wave-64: 2048 -> 8192, 0 B VRAM)
    size_t session_slack  = 1024;     // amortized rebuild slack (coverage in [window, window+slack))
    size_t workspace_cap  = size_t{1} << 20;
    size_t global_cap     = size_t{1} << 20;
    int32_t min_match     = 2;
    size_t ctx_tail       = 64;
    bool shadow_keep      = true;     // ' ' prefixed unified-diff view
    bool shadow_delete    = true;     // '-' prefixed unified-diff view
    bool shadow_json      = true;     // JSON-escaped string view
    // Wave-64 ArcFlash 0067 corroboration & exponential backoff (trailing defaulted fields preserve
    // 9-argument positional aggregate initialization in nemochonk_engine.cu).
    bool     require_corroboration = true;  // require occ >= corroboration_min_occ OR match_len >= single_occ_min_match
    uint32_t corroboration_min_occ = 2;     // distinct occurrences needed for short (< single_occ_min_match) hits
    int32_t  single_occ_min_match  = 4;     // minimum match length to allow a 1-occurrence hit
    uint32_t backoff_min_steps     = 2;     // exponential miss backoff floor
    uint32_t backoff_max_steps     = 256;   // exponential miss backoff ceiling

    static AgspecConfig with_session_window(size_t window) noexcept {
        AgspecConfig c;
        c.session_window = std::clamp(window, kMinSessionWindow, kMaxSessionWindow);
        c.session_slack  = std::max<size_t>(256, c.session_window / 8);
        return c;
    }
};

class AgspecCorpus {
public:
    using Config = AgspecConfig;

    explicit AgspecCorpus(Config c = Config{})
        : cfg_(c),
          backoff_(BackoffConfig{c.backoff_min_steps, c.backoff_max_steps}) {}

    const Config& config() const noexcept { return cfg_; }
    const CompactTokenSAM& session() const noexcept { return session_; }
    const CompactTokenSAM& workspace() const noexcept { return workspace_; }
    const CompactTokenSAM& global() const noexcept { return global_; }
    DraftLengthScale& scale() noexcept { return scale_; }
    const DraftLengthScale& scale() const noexcept { return scale_; }
    MissBackoffController& backoff() noexcept { return backoff_; }
    const MissBackoffController& backoff() const noexcept { return backoff_; }

    // --- Session tier -----------------------------------------------------
    void session_append(int32_t tok) {
        session_.append(tok);
        if (session_.size() >= cfg_.session_window + cfg_.session_slack) {
            session_.trim_to_tail(cfg_.session_window);
        }
    }
    void session_append(const int32_t* toks, size_t n) {
        if (!toks) return;
        for (size_t i = 0; i < n; ++i) session_append(toks[i]);
    }
    // Ingest a new tool/file block into the session ring and immediately clear miss backoff.
    void ingest_tool_block(const int32_t* toks, size_t n) {
        if (!toks || n == 0) return;
        session_append(toks, n);
        backoff_.on_block_ingested();
    }
    void notify_block_ingested() noexcept { backoff_.on_block_ingested(); }
    void observe_draft_outcome(uint32_t accepted, uint32_t drafted) noexcept {
        scale_.observe(accepted, drafted);
        backoff_.observe(accepted, drafted);
    }
    void session_reset() {
        session_.reset();
        backoff_.reset();
    }

    // --- Workspace tier ---------------------------------------------------
    bool add_workspace_tokens(const int32_t* toks, size_t n) {
        const bool ok = add_doc(workspace_, cfg_.workspace_cap, toks, n);
        if (ok && n > 0) backoff_.on_block_ingested();
        return ok;
    }

    // `tokenize(std::string_view, std::vector<int32_t>&)` appends token ids for a text.
    // Indexes the raw file plus the enabled emission-form shadow views.
    template <class TokenizeFn>
    bool add_workspace_file(std::string_view text, TokenizeFn&& tokenize) {
        std::vector<int32_t> tmp;
        bool ok = true;
        auto index_view = [&](const std::string& view) {
            tmp.clear();
            tokenize(std::string_view(view), tmp);
            ok = add_doc(workspace_, cfg_.workspace_cap, tmp.data(), tmp.size()) && ok;
        };
        index_view(std::string(text));
        if (cfg_.shadow_keep) index_view(make_keep_view(text));
        if (cfg_.shadow_delete) index_view(make_delete_view(text));
        if (cfg_.shadow_json) index_view(make_json_escaped_view(text));
        if (ok && !text.empty()) backoff_.on_block_ingested();
        return ok;
    }

    // --- Global tier ------------------------------------------------------
    bool add_global_tokens(const int32_t* toks, size_t n) {
        const bool ok = add_doc(global_, cfg_.global_cap, toks, n);
        if (ok && n > 0) backoff_.on_block_ingested();
        return ok;
    }

    // Backoff-gated retrieval: consumes one backoff step and returns 0 while backing off.
    size_t retrieve_gated(const int32_t* ctx, size_t n, size_t k, size_t max_len, Candidate* out) {
        if (!backoff_.should_attempt()) return 0;
        return retrieve(ctx, n, k, max_len, out);
    }

    // --- Retrieval --------------------------------------------------------
    // Returns up to k (<= 8) candidates sorted by descending confidence. Candidates that are
    // equal to, or a prefix of, an already selected candidate are dropped.
    size_t retrieve(const int32_t* ctx, size_t n, size_t k, size_t max_len, Candidate* out) const {
        if (!ctx || !out || n == 0 || k == 0) return 0;
        k       = std::min(k, kMaxRetrieveK);
        max_len = std::min(max_len, kMaxDraft);
        if (max_len == 0) return 0;

        std::array<Candidate, kMaxRetrieveK * 3> pool;
        size_t np = 0;
        collect(session_, Tier::Session, ctx, n, k, max_len, pool, np);
        collect(workspace_, Tier::Workspace, ctx, n, k, max_len, pool, np);
        collect(global_, Tier::Global, ctx, n, k, max_len, pool, np);

        // Stable insertion sort by (conf desc, tier asc).
        for (size_t i = 1; i < np; ++i) {
            size_t j = i;
            while (j > 0 && better(pool[j], pool[j - 1])) {
                std::swap(pool[j], pool[j - 1]);
                --j;
            }
        }
        const size_t take = std::min(np, k);
        for (size_t i = 0; i < take; ++i) out[i] = pool[i];
        return take;
    }

private:
    static bool better(const Candidate& a, const Candidate& b) noexcept {
        if (a.conf != b.conf) return a.conf > b.conf;
        return static_cast<uint8_t>(a.tier) < static_cast<uint8_t>(b.tier);
    }

    static double tier_weight(Tier t) noexcept {
        switch (t) {
            case Tier::Session:   return 1.0;
            case Tier::Workspace: return 0.9;
            default:              return 0.7;
        }
    }

    static bool add_doc(CompactTokenSAM& sam, size_t cap, const int32_t* toks, size_t n) {
        if (n == 0) return true;
        if (!toks) return false;
        if (sam.size() + n + 1 > cap) return false;
        if (!sam.append_batch(toks, n)) return false;
        return sam.append(kSeparatorToken);
    }

    static bool dominated(const std::array<Candidate, kMaxRetrieveK * 3>& pool, size_t np,
                          const Candidate& c) noexcept {
        for (size_t i = 0; i < np; ++i) {
            if (pool[i].len >= c.len &&
                std::equal(c.tok.begin(), c.tok.begin() + c.len, pool[i].tok.begin())) {
                return true;
            }
        }
        return false;
    }

    void collect(const CompactTokenSAM& sam, Tier tier, const int32_t* ctx, size_t n, size_t k,
                 size_t max_len, std::array<Candidate, kMaxRetrieveK * 3>& pool,
                 size_t& np) const {
        if (sam.empty()) return;
        const CompactTokenSAM::Match m = sam.longest_suffix_match(ctx, n, cfg_.ctx_tail);
        int32_t s  = m.state;
        int32_t ml = m.len;
        size_t got = 0;
        while (s > 0 && got < k && ml >= cfg_.min_match && np < pool.size()) {
            const uint32_t occ = sam.occ_count(s);
            const bool corroborated = !cfg_.require_corroboration ||
                                      occ >= cfg_.corroboration_min_occ ||
                                      ml >= cfg_.single_occ_min_match;
            if (corroborated) {
                Candidate c;
                c.tier      = tier;
                c.match_len = ml;
                c.len       = static_cast<uint32_t>(sam.continuation(s, c.tok.data(), max_len));
                c.conf      = tier_weight(tier) * static_cast<double>(ml) / (static_cast<double>(ml) + 4.0);
                c.occ       = occ;
                if (c.len > 0 && !dominated(pool, np, c)) {
                    pool[np++] = c;
                    ++got;
                }
            }
            s  = sam.link(s);
            ml = s > 0 ? sam.len(s) : 0;
        }
    }

    Config                cfg_;
    CompactTokenSAM       session_;
    CompactTokenSAM       workspace_;
    CompactTokenSAM       global_;
    DraftLengthScale      scale_;
    MissBackoffController backoff_;
};

// ---------------------------------------------------------------------------
// SpecSplice: O(M) prefix-trie dedup + priority-queue hybrid tree builder
// ---------------------------------------------------------------------------

struct NeuralNode {
    int32_t parent  = -1;   // -1 = child of the verified root; else index < own index
    int32_t token   = 0;
    float   s_hat   = 0.f;  // cumulative survival estimate in [0, 1]
};

inline constexpr uint8_t kSrcNeural = 1;
inline constexpr uint8_t kSrcCpu    = 2;

struct HybridTree {
    static constexpr size_t kMaxNodes = 64;
    uint32_t n = 0;
    std::array<int32_t, kMaxNodes> parent{};   // -1 = root; always < own index
    std::array<int32_t, kMaxNodes> token{};
    std::array<float, kMaxNodes>   s_hat{};
    std::array<uint8_t, kMaxNodes> source{};   // kSrcNeural | kSrcCpu bit mask
    uint32_t dup_edges_merged = 0;
    bool     overflow         = false;
};

// Independent structural verifier. True iff the tree is strictly ancestor-closed
// (parent index in [-1, i-1]), has no duplicate (parent, token) edge and survival is
// monotone non-increasing along every edge.
inline bool verify_tree(const HybridTree& t) noexcept {
    if (t.n > HybridTree::kMaxNodes) return false;
    std::array<uint64_t, HybridTree::kMaxNodes> keys{};
    for (uint32_t i = 0; i < t.n; ++i) {
        const int32_t p = t.parent[i];
        if (p < -1 || p >= static_cast<int32_t>(i)) return false;
        if (!std::isfinite(t.s_hat[i]) || t.s_hat[i] < 0.f || t.s_hat[i] > 1.f) return false;
        if (p >= 0 && t.s_hat[i] > t.s_hat[static_cast<size_t>(p)] + 1e-6f) return false;
        keys[i] = (static_cast<uint64_t>(static_cast<uint32_t>(p + 1)) << 32) |
                  static_cast<uint32_t>(t.token[i]);
    }
    std::sort(keys.begin(), keys.begin() + t.n);
    for (uint32_t i = 1; i < t.n; ++i) {
        if (keys[i] == keys[i - 1]) return false;
    }
    return true;
}

struct SpliceConfig {
    float  lambda      = 0.20f;  // S_hat(v) <= lambda * S_hat(g) for a CPU edge off a non-CPU node g
    float  chain_decay = 0.85f;  // per-token survival decay inside a CPU chain
    size_t budget      = 32;     // verify slots (<= HybridTree::kMaxNodes)
};

class SpecSpliceBuilder {
public:
    static constexpr size_t kMaxNeural = 16;
    static constexpr size_t kMaxUnion  = 128;
    static constexpr size_t kHashSize  = 256;  // power of two, >= 2 * kMaxUnion

    using Config = SpliceConfig;
    enum class Status : uint8_t { Ok = 0, BadNeuralInput };

    explicit SpecSpliceBuilder(Config c = Config{}) : cfg_(c) { begin(); }

    void begin() noexcept {
        if (++gen_ == 0) {
            for (auto& s : tab_) s.gen = 0;
            gen_ = 1;
        }
        n_ = 0;
        neural_n_ = 0;
        first_child_[0] = -1;
        dup_merged_ = 0;
        lookups_ = 0;
        probes_ = 0;
        overflow_ = false;
    }

    size_t union_size() const noexcept { return n_; }
    uint32_t dup_edges_merged() const noexcept { return dup_merged_; }
    uint64_t lookups() const noexcept { return lookups_; }
    uint64_t probes() const noexcept { return probes_; }

    // Token path from the root to neural node `neural_index` (the SAM retrieval context
    // suffix for a splice at that node). Returns path length, written root-first.
    size_t neural_path(int32_t neural_index, int32_t* out, size_t cap) const noexcept {
        if (neural_index < 0 || static_cast<size_t>(neural_index) >= neural_n_) return 0;
        int32_t u = neural_map_[static_cast<size_t>(neural_index)];
        size_t depth = 0;
        for (int32_t v = u; v >= 0; v = parent_[static_cast<size_t>(v)]) ++depth;
        if (depth > cap) return 0;
        size_t k = depth;
        for (int32_t v = u; v >= 0; v = parent_[static_cast<size_t>(v)]) {
            out[--k] = token_[static_cast<size_t>(v)];
        }
        return depth;
    }

    // Must be called once, right after begin(), before any CPU continuation.
    Status set_neural(const NeuralNode* nodes, size_t m) noexcept {
        if (n_ != 0 || neural_n_ != 0) return Status::BadNeuralInput;
        if (m == 0) return Status::Ok;
        if (!nodes || m > kMaxNeural) return Status::BadNeuralInput;
        for (size_t i = 0; i < m; ++i) {
            const NeuralNode& nd = nodes[i];
            if (nd.parent < -1 || nd.parent >= static_cast<int32_t>(i)) return Status::BadNeuralInput;
            if (nd.token < 0 || !std::isfinite(nd.s_hat)) return Status::BadNeuralInput;
        }
        for (size_t i = 0; i < m; ++i) {
            const NeuralNode& nd = nodes[i];
            const int32_t pu = nd.parent < 0 ? -1 : neural_map_[static_cast<size_t>(nd.parent)];
            const float sp   = pu < 0 ? 1.0f : s_[static_cast<size_t>(pu)];
            const float s    = std::min(std::clamp(nd.s_hat, 0.0f, 1.0f), sp);
            bool inserted    = false;
            const int32_t id = find_or_add(pu, nd.token, inserted);
            if (id < 0) return Status::BadNeuralInput;  // cannot happen (16 <= kMaxUnion)
            if (inserted) {
                s_[static_cast<size_t>(id)]   = s;
                src_[static_cast<size_t>(id)] = kSrcNeural;
            } else {
                src_[static_cast<size_t>(id)] |= kSrcNeural;
                ++dup_merged_;
            }
            neural_map_[i] = id;
        }
        neural_n_ = m;
        return Status::Ok;
    }

    // Splice a CPU-SAM continuation at the root (splice = -1) or at neural node `splice`.
    // Returns the number of NEW trie nodes created (0 when fully deduplicated).
    size_t add_cpu_continuation(int32_t splice, const int32_t* toks, size_t n, float conf) noexcept {
        if (!toks || n == 0 || !std::isfinite(conf) || conf <= 0.0f) return 0;
        conf = std::min(conf, 1.0f);
        int32_t cur = -1;
        if (splice >= 0) {
            if (static_cast<size_t>(splice) >= neural_n_) return 0;
            cur = neural_map_[static_cast<size_t>(splice)];
        } else if (splice < -1) {
            return 0;
        }
        size_t added = 0;
        for (size_t j = 0; j < n; ++j) {
            if (toks[j] < 0) break;
            bool inserted    = false;
            const int32_t id = find_or_add(cur, toks[j], inserted);
            if (id < 0) {
                overflow_ = true;
                break;
            }
            if (inserted) {
                const float sp = cur < 0 ? 1.0f : s_[static_cast<size_t>(cur)];
                const bool cpu_parent = cur >= 0 && src_[static_cast<size_t>(cur)] == kSrcCpu;
                s_[static_cast<size_t>(id)]   = cpu_parent ? sp * cfg_.chain_decay
                                                           : sp * cfg_.lambda * conf;
                src_[static_cast<size_t>(id)] = kSrcCpu;
                ++added;
            } else {
                src_[static_cast<size_t>(id)] |= kSrcCpu;
                ++dup_merged_;
            }
            cur = id;
        }
        return added;
    }

    // Best-first selection of up to `budget` nodes. Parents are always popped before their
    // children, so the output is ancestor-closed by construction.
    void build(HybridTree& out) const noexcept {
        build_with_budget(out, cfg_.budget);
    }

    // Wave-64 MTP Auto-Splice helper: when SAM produces 1..2 high-confidence tokens (< target_k),
    // merge them with MTP-4b neural nodes in O(M) dedup and pad up to target_k=3 (M=4 verify rows)
    // so we never waste the dominated M=3 (K=2) slot. Lossless (TVD=0): all output tokens are
    // verified against the exact target model, strictly ancestor-closed and duplicate-free.
    size_t build_sam_mtp_m4_tree(
        const int32_t* sam_toks,
        size_t sam_k,
        float sam_conf,
        const NeuralNode* mtp_nodes,
        size_t mtp_n,
        HybridTree& out,
        size_t target_k = 3) noexcept
    {
        begin();
        if (mtp_nodes && mtp_n > 0) {
            const size_t use_mtp = std::min(mtp_n, kMaxNeural);
            if (set_neural(mtp_nodes, use_mtp) != Status::Ok) {
                begin();
            }
        }
        const float clamped_conf = std::isfinite(sam_conf) ? std::clamp(sam_conf, 0.0f, 1.0f) : 0.0f;
        const size_t cap = std::min(target_k, HybridTree::kMaxNodes);
        if (sam_toks && sam_k > 0 && clamped_conf > 0.0f) {
            const size_t use_sam = std::min(sam_k, cap);
            (void)add_cpu_continuation(-1, sam_toks, use_sam, clamped_conf);
            // Elevate the high-confidence SAM prefix so best-first selection retains it ahead of
            // fallback MTP slots while preserving strict parent-child survival monotonicity.
            int32_t cur = -1;
            float floor_s = std::max(clamped_conf, 0.90f);
            for (size_t j = 0; j < use_sam; ++j) {
                if (sam_toks[j] < 0) break;
                bool inserted = false;
                const int32_t id = find_or_add(cur, sam_toks[j], inserted);
                if (id < 0) break;
                const float sp = (cur < 0) ? 1.0f : s_[static_cast<size_t>(cur)];
                const float promoted = std::min(sp, floor_s);
                if (s_[static_cast<size_t>(id)] < promoted) {
                    s_[static_cast<size_t>(id)] = promoted;
                }
                floor_s *= cfg_.chain_decay;
                cur = id;
            }
        }
        build_with_budget(out, cap);
        return static_cast<size_t>(out.n);
    }

private:
    void build_with_budget(HybridTree& out, size_t max_budget) const noexcept {
        out = HybridTree{};
        out.dup_edges_merged = dup_merged_;
        out.overflow         = overflow_;
        const size_t budget  = std::min(max_budget, HybridTree::kMaxNodes);

        std::array<int32_t, kMaxUnion> heap{};
        std::array<int32_t, kMaxUnion> out_id{};
        size_t hn = 0;
        auto worse = [this](int32_t a, int32_t b) noexcept {
            const float sa = s_[static_cast<size_t>(a)], sb = s_[static_cast<size_t>(b)];
            if (sa != sb) return sa < sb;
            return a > b;
        };
        auto push_children = [&](int32_t parent) noexcept {
            for (int32_t c = first_child_[static_cast<size_t>(parent + 1)]; c >= 0;
                 c = next_sib_[static_cast<size_t>(c)]) {
                heap[hn++] = c;
                std::push_heap(heap.begin(), heap.begin() + static_cast<std::ptrdiff_t>(hn), worse);
            }
        };
        push_children(-1);
        while (hn > 0 && out.n < budget) {
            std::pop_heap(heap.begin(), heap.begin() + static_cast<std::ptrdiff_t>(hn), worse);
            const int32_t u = heap[--hn];
            const uint32_t k = out.n++;
            const int32_t pu = parent_[static_cast<size_t>(u)];
            out_id[static_cast<size_t>(u)] = static_cast<int32_t>(k);
            out.parent[k] = pu < 0 ? -1 : out_id[static_cast<size_t>(pu)];
            out.token[k]  = token_[static_cast<size_t>(u)];
            out.s_hat[k]  = s_[static_cast<size_t>(u)];
            out.source[k] = src_[static_cast<size_t>(u)];
            push_children(u);
        }
    }
    struct Slot {
        uint64_t key = 0;
        int32_t  id  = 0;
        uint32_t gen = 0;
    };

    int32_t find_or_add(int32_t parent, int32_t token, bool& inserted) noexcept {
        inserted = false;
        ++lookups_;
        const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(parent + 1)) << 32) |
                             static_cast<uint32_t>(token);
        size_t h = static_cast<size_t>((key * 0x9E3779B97F4A7C15ull) >> 56);  // 8 bits
        for (;;) {
            ++probes_;
            Slot& sl = tab_[h];
            if (sl.gen != gen_) {
                if (n_ >= kMaxUnion) return -1;
                const int32_t id = static_cast<int32_t>(n_++);
                sl.key = key;
                sl.id  = id;
                sl.gen = gen_;
                parent_[static_cast<size_t>(id)] = parent;
                token_[static_cast<size_t>(id)]  = token;
                s_[static_cast<size_t>(id)]      = 0.f;
                src_[static_cast<size_t>(id)]    = 0;
                first_child_[static_cast<size_t>(id + 1)] = -1;
                next_sib_[static_cast<size_t>(id)]        = first_child_[static_cast<size_t>(parent + 1)];
                first_child_[static_cast<size_t>(parent + 1)] = id;
                inserted = true;
                return id;
            }
            if (sl.key == key) return sl.id;
            h = (h + 1) & (kHashSize - 1);
        }
    }

    Config   cfg_;
    uint32_t gen_ = 0;
    size_t   n_ = 0;
    size_t   neural_n_ = 0;
    uint32_t dup_merged_ = 0;
    uint64_t lookups_ = 0;
    uint64_t probes_ = 0;
    bool     overflow_ = false;
    std::array<Slot, kHashSize>        tab_{};
    std::array<int32_t, kMaxUnion>     parent_{};
    std::array<int32_t, kMaxUnion>     token_{};
    std::array<float, kMaxUnion>       s_{};
    std::array<uint8_t, kMaxUnion>     src_{};
    std::array<int32_t, kMaxUnion + 1> first_child_{};
    std::array<int32_t, kMaxUnion>     next_sib_{};
    std::array<int32_t, kMaxNeural>    neural_map_{};
};

// ---------------------------------------------------------------------------
// Wave-64 MTP Auto-Splice Helpers (fill 1..2 SAM tokens up to K=3 / M=4)
// ---------------------------------------------------------------------------

inline constexpr size_t kM4TargetDraftK = 3;  // K=3 -> M=4 verify rows (strictly dominates M=3)

struct MtpSplicePlan {
    size_t sam_tokens     = 0;      // SAM draft prefix length kept
    size_t mtp_pad_needed = 0;      // remaining MTP-4b continuation slots needed to reach target_k
    size_t target_k       = 0;      // total planned draft length K (verify rows M = K + 1)
    bool   needs_mtp_fill = false;  // true iff 0 < sam_k < min(target_k, max_k)
};

// Signals how many MTP-4b continuation tokens are needed to pad a short (1..2 token) SAM draft
// up to K=3 (M=4) so we never waste the dominated M=3 (K=2) verify slot.
inline MtpSplicePlan plan_mtp_splice_fill(
    size_t sam_k,
    size_t max_k,
    size_t target_k = kM4TargetDraftK) noexcept
{
    MtpSplicePlan plan;
    if (sam_k == 0 || max_k == 0) return plan;
    const size_t floor_k = std::min(target_k, max_k);
    if (sam_k < floor_k) {
        plan.sam_tokens     = sam_k;
        plan.mtp_pad_needed = floor_k - sam_k;
        plan.target_k       = floor_k;
        plan.needs_mtp_fill = true;
    } else {
        plan.sam_tokens     = std::min(sam_k, max_k);
        plan.mtp_pad_needed = 0;
        plan.target_k       = plan.sam_tokens;
        plan.needs_mtp_fill = false;
    }
    return plan;
}

struct SplicedDraftChain {
    static constexpr size_t kMaxLen = 16;
    size_t total_k          = 0;
    size_t sam_k            = 0;
    size_t mtp_k            = 0;
    bool   padded_to_target = false;
    std::array<int32_t, kMaxLen> tokens{};
    std::array<float,   kMaxLen> s_hat{};
    std::array<uint8_t, kMaxLen> source{};  // kSrcCpu for SAM prefix, kSrcNeural for MTP-4b tail
};

// Builds a single lossless (TVD=0) linear draft chain by taking the high-confidence SAM prefix
// (`sam_toks[0..sam_k-1]`) and padding remaining slots up to `min(target_k, max_k)` (default K=3 / M=4)
// from `mtp_toks` (MTP-4b continuation starting after SAM's last token).
inline SplicedDraftChain splice_sam_pad_mtp_chain(
    const int32_t* sam_toks,
    size_t sam_k,
    float sam_conf,
    const int32_t* mtp_toks,
    size_t mtp_k,
    const float* mtp_probs,
    size_t max_k,
    size_t target_k = kM4TargetDraftK,
    float sam_chain_decay = 0.85f) noexcept
{
    SplicedDraftChain out;
    const size_t cap = std::min(max_k, SplicedDraftChain::kMaxLen);
    if (cap == 0 || !sam_toks || sam_k == 0) return out;
    const float base_conf = std::isfinite(sam_conf) ? std::clamp(sam_conf, 0.0f, 1.0f) : 0.0f;
    const float decay = (std::isfinite(sam_chain_decay) && sam_chain_decay > 0.0f && sam_chain_decay <= 1.0f)
                            ? sam_chain_decay
                            : 0.85f;

    float prev_s = 1.0f;
    float cur_sam_s = base_conf;
    const size_t use_sam = std::min(sam_k, cap);
    for (size_t i = 0; i < use_sam; ++i) {
        if (sam_toks[i] < 0) break;
        const float s = std::min(prev_s, cur_sam_s);
        out.tokens[out.total_k] = sam_toks[i];
        out.s_hat[out.total_k]  = s;
        out.source[out.total_k] = kSrcCpu;
        ++out.total_k;
        ++out.sam_k;
        prev_s = s;
        cur_sam_s *= decay;
    }

    const MtpSplicePlan plan = plan_mtp_splice_fill(out.sam_k, cap, target_k);
    if (plan.needs_mtp_fill && mtp_toks && mtp_k > 0) {
        const size_t want = std::min(plan.mtp_pad_needed, mtp_k);
        for (size_t j = 0; j < want && out.total_k < cap; ++j) {
            if (mtp_toks[j] < 0) break;
            float p = 0.5f;
            if (mtp_probs && std::isfinite(mtp_probs[j])) {
                p = std::clamp(mtp_probs[j], 0.0f, 1.0f);
            }
            const float s = std::min(prev_s, prev_s * p);
            out.tokens[out.total_k] = mtp_toks[j];
            out.s_hat[out.total_k]  = s;
            out.source[out.total_k] = kSrcNeural;
            ++out.total_k;
            ++out.mtp_k;
            prev_s = s;
        }
        out.padded_to_target = (out.mtp_k > 0 && out.total_k == plan.target_k);
    }
    return out;
}

}  // namespace agspec
}  // namespace nemochonk
}  // namespace hf
