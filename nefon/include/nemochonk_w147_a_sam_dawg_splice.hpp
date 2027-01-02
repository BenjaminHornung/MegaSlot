#pragma once

// ============================================================================
// WAVE-147-A: ZOOM24-2 Exact Linear-Time Suffix Automaton (SAM / DAWG)
//             Substring-Splice KV Reuse Engine with Mandatory GDP-H3
//             Boundary-Heal Safety Gate (L_min* = k_b + 32 tokens)
//
// Pure C++20 header (flat layout under nefon/include/, zero CUDA/HIP deps,
// zero <regex>, Clang-strict -Wall -Wextra -Werror -Wpedantic clean).
//
// Properties verified by tests (test_w147_a_sam_dawg_and_whittle_live_cpu):
//   - Exact Myhill-Nerode online O(N) construction:
//       |V| <= 2N - 1   (N >= 1)
//       |E| <= 3N - 4   (N >= 3)
//   - Compact CSR representation (compact()):
//       uint32_t token SAM worst case = 56N - 44 bytes:
//         N =   4,096 -> 0.2187 MiB (0.228% of 96 MiB CCD0 L3)
//         N = 131,072 -> 6.99996 MiB <= 7.000 MiB (7.292% of 96 MiB CCD0 L3)
//   - Exact longest_common_substring(query) matching O(|S||T|) DP with 0 mismatches.
//   - Greedy multi-span splice planner (plan_splices) with mandatory GDP-H3
//     boundary-heal gate: hard-rejects spans shorter than L_min* = k_b + 32 tok
//     (counts short_splices_killed, 0 corrupted short splices when gate is ON).
//
// Opt-in flag (default "0" in settings_registry.hpp):
//   - NEFON_B4_SAM_DAWG_SUBSTRING_SPLICE
//
// Namespace rule: all symbols live strictly under hf::nemochonk::w147a.
// ============================================================================

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

namespace hf {
namespace nemochonk {
namespace w147a {

// ---- Constants matching ZOOM24-2 audit ----
inline constexpr uint32_t kDefaultBlockTokens = 32u;
inline constexpr uint32_t kDefaultKbHealTokens = 256u;
inline constexpr uint32_t kGdpH3BreakEvenMarginTokens = 32u;
inline constexpr double   kGdpH3TauSlowTokens = 256.0;
inline constexpr double   kGdpH3TauFastTokens = 16.0;
inline constexpr size_t   kCcd0L3Bytes = 96ULL * 1024ULL * 1024ULL;
inline constexpr size_t   kL3CapBytes128kRaw = 7ULL * 1024ULL * 1024ULL;
inline constexpr size_t   kL3CapBytes4kBlk = 256ULL * 1024ULL;

// Exact GDP-H3 break-even minimum splice span: L_min* = k_b + 32 tokens.
constexpr uint32_t gdph3_l_min_tokens(uint32_t k_b_heal_tokens) noexcept {
    return k_b_heal_tokens + kGdpH3BreakEvenMarginTokens;
}

// Allowed canonical k_b heal budgets {0, 64, 128, 256, 512}.
constexpr bool is_canonical_kb_heal(uint32_t k_b_heal_tokens) noexcept {
    return k_b_heal_tokens == 0u ||
           k_b_heal_tokens == 64u ||
           k_b_heal_tokens == 128u ||
           k_b_heal_tokens == 256u ||
           k_b_heal_tokens == 512u;
}

struct GdpH3Decay {
    double slow_79_retention = 0.0; // exp(-k_b / 256)
    double fast_689_retention = 0.0; // exp(-k_b / 16)
    uint32_t l_min_tokens = 32u;
};

inline GdpH3Decay compute_gdph3_decay(uint32_t k_b_heal_tokens) noexcept {
    GdpH3Decay d{};
    const double kb = static_cast<double>(k_b_heal_tokens);
    d.slow_79_retention = std::exp(-kb / kGdpH3TauSlowTokens);
    d.fast_689_retention = std::exp(-kb / kGdpH3TauFastTokens);
    d.l_min_tokens = gdph3_l_min_tokens(k_b_heal_tokens);
    return d;
}

// ---- Exact LCS & Splice Planner Types ----

struct LcsResult {
    size_t src_start = 0;   // 0-based start offset in indexed source
    size_t query_start = 0; // 0-based start offset in query
    size_t length = 0;      // match length in symbols (tokens or blocks)
};

struct SpliceConfig {
    uint32_t unit_tokens = 1u;                  // 1 for raw token SAM, 32 for block SAM
    uint32_t k_b_heal_tokens = kDefaultKbHealTokens; // {0, 64, 128, 256, 512}
    uint32_t min_span_tokens = 0u;              // 0 => auto L_min* = k_b + 32 tokens
    bool     strict_gdph3_gate = true;          // true => hard-reject span < L_min*
};

struct SpliceSpan {
    size_t   src_start = 0;     // 0-based symbol offset in indexed source
    size_t   query_start = 0;   // 0-based symbol offset in query
    size_t   length = 0;        // span length in symbols
    uint64_t gross_tokens = 0;  // length * unit_tokens
    uint64_t heal_tokens = 0;   // GDP-H3 boundary-heal tokens paid on this splice
    uint64_t net_tokens = 0;    // gross_tokens - heal_tokens (clamped >= 0)
    bool     is_prefix_anchor = false;
    bool     boundary_corrupt_risk = false; // only possible if strict_gdph3_gate == false
};

struct SplicePlan {
    uint64_t query_tokens = 0;
    uint64_t gross_matched_tokens = 0;
    uint64_t heal_tokens_spent = 0;
    uint64_t net_saved_tokens = 0;
    uint64_t short_splices_killed = 0;
    uint64_t short_splice_tokens_killed = 0;
    uint64_t boundary_corrupt_admitted = 0;
    uint32_t effective_l_min_tokens = 0;
    double   gross_reuse_ratio = 0.0;
    double   net_reuse_ratio = 0.0;
    std::vector<SpliceSpan> spans;
};

struct SamBoundsCheck {
    size_t   source_len = 0;
    size_t   num_states = 0;
    size_t   num_edges = 0;
    size_t   max_states_bound = 0;
    size_t   max_edges_bound = 0;
    size_t   bytes_used = 0;
    bool     compacted = false;
    bool     ok = false;
    bool     state_bound_ok = false;
    bool     edge_bound_ok = false;
    bool     link_dag_ok = false;
    bool     edge_targets_ok = false;
};

// ---- Exact Online O(N) Suffix Automaton (SAM / DAWG) ----
//
// Template parameter Symbol is uint32_t (raw token IDs) or uint64_t (32-tok block hashes).
// State array uses 16 B/state (4 x 32-bit SoA vectors).
// In online build mode, transitions use a flat linked edge pool (edge_sym_, edge_to_, edge_next_).
// After compact(), transitions are packed into sorted CSR arrays (edge_sym_, edge_to_)
// freeing edge_head_ and edge_next_. For Symbol=uint32_t, worst-case CSR footprint is
// strictly 56N - 44 bytes (0.2187 MiB @ N=4,096; 6.99996 MiB @ N=131,072).
template <typename Symbol = uint32_t>
class SuffixAutomaton {
    static_assert(std::is_same_v<Symbol, uint32_t> || std::is_same_v<Symbol, uint64_t>,
                  "SuffixAutomaton Symbol must be uint32_t or uint64_t");

public:
    using symbol_type = Symbol;

    SuffixAutomaton() { clear(); }

    void clear() {
        source_len_ = 0;
        last_ = 0;
        compacted_ = false;
        state_len_.assign(1, 0u);
        state_link_.assign(1, -1);
        state_first_pos_.assign(1, 0u);
        state_edge_head_.assign(1, -1);
        state_edge_off_.clear();
        edge_sym_.clear();
        edge_to_.clear();
        edge_next_.clear();
    }

    // Optional pre-reservation matching theoretical upper bounds (|V| <= 2N, |E| <= 3N).
    void reserve_for_length(size_t n) {
        const size_t max_v = (n == 0) ? 1u : (2u * n);
        const size_t max_e = (n < 3) ? 4u : (3u * n);
        state_len_.reserve(max_v);
        state_link_.reserve(max_v);
        state_first_pos_.reserve(max_v);
        if (compacted_) {
            state_edge_off_.reserve(max_v + 1u);
        } else {
            state_edge_head_.reserve(max_v);
            edge_next_.reserve(max_e);
        }
        edge_sym_.reserve(max_e);
        edge_to_.reserve(max_e);
    }

    void build(const Symbol* data, size_t n, bool do_compact = false) {
        clear();
        if (n == 0 || !data) return;
        reserve_for_length(n);
        for (size_t i = 0; i < n; ++i) {
            extend(data[i]);
        }
        if (do_compact) {
            compact();
        }
    }

    void build(const std::vector<Symbol>& data, bool do_compact = false) {
        build(data.empty() ? nullptr : data.data(), data.size(), do_compact);
    }

    // Online O(1) amortized transition insertion (Blumer / Myhill-Nerode SAM).
    void extend(Symbol sym) {
        if (compacted_) {
            uncompact_();
        }
        const uint32_t pos = static_cast<uint32_t>(source_len_);
        ++source_len_;

        const int32_t cur = new_state_(state_len_[static_cast<size_t>(last_)] + 1u,
                                       -1,
                                       pos + 1u);
        int32_t p = last_;
        while (p != -1 && find_edge_idx_online_(p, sym) == -1) {
            add_edge_online_(p, sym, cur);
            p = state_link_[static_cast<size_t>(p)];
        }

        if (p == -1) {
            state_link_[static_cast<size_t>(cur)] = 0;
        } else {
            const int32_t e_idx = find_edge_idx_online_(p, sym);
            const int32_t q = edge_to_[static_cast<size_t>(e_idx)];
            if (state_len_[static_cast<size_t>(p)] + 1u ==
                state_len_[static_cast<size_t>(q)]) {
                state_link_[static_cast<size_t>(cur)] = q;
            } else {
                const int32_t clone = new_state_(
                    state_len_[static_cast<size_t>(p)] + 1u,
                    state_link_[static_cast<size_t>(q)],
                    state_first_pos_[static_cast<size_t>(q)]);

                // Copy outgoing edges of q to clone using integer indices only
                // (safe against vector reallocation during push_back).
                int32_t e = state_edge_head_[static_cast<size_t>(q)];
                while (e != -1) {
                    const Symbol esym = edge_sym_[static_cast<size_t>(e)];
                    const int32_t eto = edge_to_[static_cast<size_t>(e)];
                    const int32_t enext = edge_next_[static_cast<size_t>(e)];
                    add_edge_online_(clone, esym, eto);
                    e = enext;
                }

                // Redirect all p -> q transitions on sym in-place (preserves |E| <= 3N - 4).
                while (p != -1) {
                    const int32_t pe = find_edge_idx_online_(p, sym);
                    if (pe == -1 || edge_to_[static_cast<size_t>(pe)] != q) break;
                    edge_to_[static_cast<size_t>(pe)] = clone;
                    p = state_link_[static_cast<size_t>(p)];
                }

                state_link_[static_cast<size_t>(q)] = clone;
                state_link_[static_cast<size_t>(cur)] = clone;
            }
        }
        last_ = cur;
    }

    // Pack dynamic linked edge pool into sorted CSR arrays and shrink allocations.
    // Guarantees exact <= 56N - 44 B footprint for Symbol=uint32_t even at worst case.
    void compact() {
        if (compacted_) return;
        const size_t nv = state_len_.size();
        const size_t ne = edge_sym_.size();

        std::vector<uint32_t> off(nv + 1u, 0u);
        for (size_t v = 0; v < nv; ++v) {
            uint32_t deg = 0u;
            int32_t e = state_edge_head_[v];
            while (e != -1) {
                ++deg;
                e = edge_next_[static_cast<size_t>(e)];
            }
            off[v + 1u] = off[v] + deg;
        }

        std::vector<Symbol> new_sym(ne);
        std::vector<int32_t> new_to(ne);
        std::vector<std::pair<Symbol, int32_t>> scratch;

        for (size_t v = 0; v < nv; ++v) {
            const uint32_t begin = off[v];
            const uint32_t end = off[v + 1u];
            const uint32_t deg = end - begin;
            if (deg == 0u) continue;
            if (deg == 1u) {
                const int32_t e = state_edge_head_[v];
                new_sym[begin] = edge_sym_[static_cast<size_t>(e)];
                new_to[begin] = edge_to_[static_cast<size_t>(e)];
                continue;
            }
            scratch.clear();
            scratch.reserve(deg);
            int32_t e = state_edge_head_[v];
            while (e != -1) {
                scratch.emplace_back(edge_sym_[static_cast<size_t>(e)],
                                     edge_to_[static_cast<size_t>(e)]);
                e = edge_next_[static_cast<size_t>(e)];
            }
            std::sort(scratch.begin(), scratch.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
            for (uint32_t i = 0; i < deg; ++i) {
                new_sym[begin + i] = scratch[i].first;
                new_to[begin + i] = scratch[i].second;
            }
        }

        state_edge_off_.swap(off);
        edge_sym_.swap(new_sym);
        edge_to_.swap(new_to);

        // Release online-only link metadata and trim exact capacity.
        std::vector<int32_t>().swap(state_edge_head_);
        std::vector<int32_t>().swap(edge_next_);
        state_len_.shrink_to_fit();
        state_link_.shrink_to_fit();
        state_first_pos_.shrink_to_fit();
        state_edge_off_.shrink_to_fit();
        edge_sym_.shrink_to_fit();
        edge_to_.shrink_to_fit();
        compacted_ = true;
    }

    size_t source_length() const noexcept { return source_len_; }
    size_t num_states() const noexcept { return state_len_.size(); }
    size_t num_edges() const noexcept { return edge_sym_.size(); }
    bool   is_compacted() const noexcept { return compacted_; }

    // Exact live payload bytes used by the automaton arrays.
    size_t bytes_used() const noexcept {
        size_t total = state_len_.size() * sizeof(uint32_t) +
                       state_link_.size() * sizeof(int32_t) +
                       state_first_pos_.size() * sizeof(uint32_t) +
                       edge_sym_.size() * sizeof(Symbol) +
                       edge_to_.size() * sizeof(int32_t);
        if (compacted_) {
            total += state_edge_off_.size() * sizeof(uint32_t);
        } else {
            total += state_edge_head_.size() * sizeof(int32_t) +
                     edge_next_.size() * sizeof(int32_t);
        }
        return total;
    }

    // Exact Myhill-Nerode structural invariant checker.
    SamBoundsCheck verify_structural_bounds() const noexcept {
        SamBoundsCheck chk{};
        chk.source_len = source_len_;
        chk.num_states = num_states();
        chk.num_edges = num_edges();
        chk.compacted = compacted_;
        chk.bytes_used = bytes_used();
        chk.max_states_bound = (source_len_ == 0u) ? 1u :
                               (source_len_ == 1u) ? 2u :
                               (2u * source_len_ - 1u);
        chk.max_edges_bound = (source_len_ == 0u) ? 0u :
                              (source_len_ == 1u) ? 1u :
                              (source_len_ == 2u) ? 3u :
                              (3u * source_len_ - 4u);

        chk.state_bound_ok = (chk.num_states <= chk.max_states_bound);
        chk.edge_bound_ok = (chk.num_edges <= chk.max_edges_bound);

        chk.link_dag_ok = (chk.num_states >= 1u &&
                           state_len_[0] == 0u &&
                           state_link_[0] == -1);
        if (chk.link_dag_ok) {
            for (size_t v = 1; v < chk.num_states; ++v) {
                const int32_t l = state_link_[v];
                if (l < 0 || static_cast<size_t>(l) >= chk.num_states ||
                    state_len_[static_cast<size_t>(l)] >= state_len_[v]) {
                    chk.link_dag_ok = false;
                    break;
                }
            }
        }

        chk.edge_targets_ok = true;
        if (compacted_) {
            if (state_edge_off_.size() != chk.num_states + 1u ||
                state_edge_off_[0] != 0u ||
                state_edge_off_[chk.num_states] != chk.num_edges) {
                chk.edge_targets_ok = false;
            } else {
                for (size_t v = 0; v < chk.num_states && chk.edge_targets_ok; ++v) {
                    const uint32_t beg = state_edge_off_[v];
                    const uint32_t end = state_edge_off_[v + 1u];
                    if (end < beg) {
                        chk.edge_targets_ok = false;
                        break;
                    }
                    for (uint32_t i = beg; i < end; ++i) {
                        const int32_t to = edge_to_[i];
                        if (to <= 0 || static_cast<size_t>(to) >= chk.num_states ||
                            state_len_[static_cast<size_t>(to)] <= state_len_[v]) {
                            chk.edge_targets_ok = false;
                            break;
                        }
                        if (i > beg && !(edge_sym_[i - 1u] < edge_sym_[i])) {
                            chk.edge_targets_ok = false;
                            break;
                        }
                    }
                }
            }
        } else {
            size_t counted = 0u;
            for (size_t v = 0; v < chk.num_states && chk.edge_targets_ok; ++v) {
                int32_t e = state_edge_head_[v];
                while (e != -1) {
                    if (e < 0 || static_cast<size_t>(e) >= chk.num_edges) {
                        chk.edge_targets_ok = false;
                        break;
                    }
                    const int32_t to = edge_to_[static_cast<size_t>(e)];
                    if (to <= 0 || static_cast<size_t>(to) >= chk.num_states ||
                        state_len_[static_cast<size_t>(to)] <= state_len_[v]) {
                        chk.edge_targets_ok = false;
                        break;
                    }
                    ++counted;
                    if (counted > chk.num_edges) {
                        chk.edge_targets_ok = false;
                        break;
                    }
                    e = edge_next_[static_cast<size_t>(e)];
                }
            }
            if (counted != chk.num_edges) {
                chk.edge_targets_ok = false;
            }
        }

        chk.ok = chk.state_bound_ok && chk.edge_bound_ok &&
                 chk.link_dag_ok && chk.edge_targets_ok;
        return chk;
    }

    // Exact count of distinct non-empty substrings in the indexed source:
    //   sum_{v=1}^{|V|-1} (len[v] - len[link[v]]).
    uint64_t distinct_substrings() const noexcept {
        uint64_t total = 0u;
        for (size_t v = 1; v < state_len_.size(); ++v) {
            const int32_t l = state_link_[v];
            if (l >= 0) {
                total += static_cast<uint64_t>(state_len_[v] -
                                               state_len_[static_cast<size_t>(l)]);
            }
        }
        return total;
    }

    // Exact O(|query|) longest common substring (matches O(|S||T|) DP with 0 mismatches).
    LcsResult longest_common_substring(const Symbol* query, size_t qlen) const noexcept {
        LcsResult best{};
        if (!query || qlen == 0u || source_len_ == 0u) return best;

        int32_t v = 0;
        size_t l = 0u;
        size_t best_q_end = 0u;
        int32_t best_v = 0;

        for (size_t i = 0; i < qlen; ++i) {
            const Symbol c = query[i];
            while (v != 0 && next_state(v, c) == -1) {
                v = state_link_[static_cast<size_t>(v)];
                l = state_len_[static_cast<size_t>(v)];
            }
            const int32_t nxt = next_state(v, c);
            if (nxt != -1) {
                v = nxt;
                ++l;
            } else {
                v = 0;
                l = 0u;
            }
            if (l > best.length) {
                best.length = l;
                best_q_end = i + 1u;
                best_v = v;
            }
        }

        if (best.length > 0u) {
            best.query_start = best_q_end - best.length;
            const size_t src_end = static_cast<size_t>(
                state_first_pos_[static_cast<size_t>(best_v)]);
            best.src_start = src_end - best.length;
        }
        return best;
    }

    LcsResult longest_common_substring(const std::vector<Symbol>& query) const noexcept {
        return longest_common_substring(query.empty() ? nullptr : query.data(),
                                        query.size());
    }

    // Exact greedy multi-span substring splice planner with mandatory GDP-H3
    // boundary-heal safety gate (L_min* = k_b + 32 tokens).
    SplicePlan plan_splices(
        const Symbol* query,
        size_t qlen,
        const SpliceConfig& cfg = SpliceConfig{}) const
    {
        SplicePlan plan{};
        const uint64_t unit = static_cast<uint64_t>(std::max<uint32_t>(cfg.unit_tokens, 1u));
        plan.query_tokens = static_cast<uint64_t>(qlen) * unit;

        const uint32_t l_min_star = gdph3_l_min_tokens(cfg.k_b_heal_tokens);
        plan.effective_l_min_tokens = cfg.strict_gdph3_gate
            ? std::max(cfg.min_span_tokens, l_min_star)
            : ((cfg.min_span_tokens > 0u) ? cfg.min_span_tokens : 1u);

        if (!query || qlen == 0u || source_len_ == 0u) {
            return plan;
        }

        size_t q = 0u;
        while (q < qlen) {
            // Walk SAM from root to find exact longest match starting at query[q].
            int32_t v = 0;
            size_t match_len = 0u;
            while (q + match_len < qlen) {
                const int32_t nxt = next_state(v, query[q + match_len]);
                if (nxt == -1) break;
                v = nxt;
                ++match_len;
            }

            if (match_len == 0u) {
                ++q;
                continue;
            }

            const size_t src_end = static_cast<size_t>(
                state_first_pos_[static_cast<size_t>(v)]);
            const size_t src_start = src_end - match_len;
            const uint64_t gross_tok = static_cast<uint64_t>(match_len) * unit;
            const bool is_prefix_anchor = (q == 0u && src_start == 0u);

            // Mandatory GDP-H3 boundary-heal safety gate on splices shorter than L_min*.
            if (cfg.strict_gdph3_gate && !is_prefix_anchor &&
                gross_tok < static_cast<uint64_t>(plan.effective_l_min_tokens)) {
                ++plan.short_splices_killed;
                plan.short_splice_tokens_killed += gross_tok;
                q += match_len;
                continue;
            }

            // When gate is OFF, still enforce explicit min_span_tokens floor if requested.
            if (!cfg.strict_gdph3_gate &&
                gross_tok < static_cast<uint64_t>(plan.effective_l_min_tokens)) {
                ++plan.short_splices_killed;
                plan.short_splice_tokens_killed += gross_tok;
                q += match_len;
                continue;
            }

            const uint64_t heal_tok = is_prefix_anchor
                ? 0u
                : std::min<uint64_t>(gross_tok, static_cast<uint64_t>(cfg.k_b_heal_tokens));
            const uint64_t net_tok = gross_tok - heal_tok;
            const bool corrupt_risk = !is_prefix_anchor &&
                                      gross_tok < static_cast<uint64_t>(l_min_star);

            SpliceSpan sp{};
            sp.src_start = src_start;
            sp.query_start = q;
            sp.length = match_len;
            sp.gross_tokens = gross_tok;
            sp.heal_tokens = heal_tok;
            sp.net_tokens = net_tok;
            sp.is_prefix_anchor = is_prefix_anchor;
            sp.boundary_corrupt_risk = corrupt_risk;
            plan.spans.push_back(sp);

            plan.gross_matched_tokens += gross_tok;
            plan.heal_tokens_spent += heal_tok;
            plan.net_saved_tokens += net_tok;
            if (corrupt_risk) {
                ++plan.boundary_corrupt_admitted;
            }

            q += match_len;
        }

        if (plan.query_tokens > 0u) {
            plan.gross_reuse_ratio = static_cast<double>(plan.gross_matched_tokens) /
                                     static_cast<double>(plan.query_tokens);
            plan.net_reuse_ratio = static_cast<double>(plan.net_saved_tokens) /
                                   static_cast<double>(plan.query_tokens);
        }
        return plan;
    }

    SplicePlan plan_splices(
        const std::vector<Symbol>& query,
        const SpliceConfig& cfg = SpliceConfig{}) const
    {
        return plan_splices(query.empty() ? nullptr : query.data(), query.size(), cfg);
    }

    int32_t next_state(int32_t v, Symbol sym) const noexcept {
        if (v < 0 || static_cast<size_t>(v) >= state_len_.size()) return -1;
        if (compacted_) {
            const uint32_t beg = state_edge_off_[static_cast<size_t>(v)];
            const uint32_t end = state_edge_off_[static_cast<size_t>(v) + 1u];
            const uint32_t deg = end - beg;
            if (deg == 0u) return -1;
            if (deg <= 8u) {
                for (uint32_t i = beg; i < end; ++i) {
                    const Symbol s = edge_sym_[i];
                    if (s == sym) return edge_to_[i];
                    if (s > sym) return -1;
                }
                return -1;
            }
            uint32_t lo = beg;
            uint32_t hi = end;
            while (lo < hi) {
                const uint32_t mid = lo + ((hi - lo) >> 1);
                const Symbol s = edge_sym_[mid];
                if (s == sym) return edge_to_[mid];
                if (s < sym) lo = mid + 1u;
                else hi = mid;
            }
            return -1;
        }
        const int32_t e = find_edge_idx_online_(v, sym);
        return (e == -1) ? -1 : edge_to_[static_cast<size_t>(e)];
    }

private:
    int32_t new_state_(uint32_t len, int32_t link, uint32_t first_pos) {
        const int32_t id = static_cast<int32_t>(state_len_.size());
        state_len_.push_back(len);
        state_link_.push_back(link);
        state_first_pos_.push_back(first_pos);
        state_edge_head_.push_back(-1);
        return id;
    }

    int32_t find_edge_idx_online_(int32_t v, Symbol sym) const noexcept {
        int32_t e = state_edge_head_[static_cast<size_t>(v)];
        while (e != -1) {
            if (edge_sym_[static_cast<size_t>(e)] == sym) return e;
            e = edge_next_[static_cast<size_t>(e)];
        }
        return -1;
    }

    void add_edge_online_(int32_t v, Symbol sym, int32_t to) {
        const int32_t e = static_cast<int32_t>(edge_sym_.size());
        edge_sym_.push_back(sym);
        edge_to_.push_back(to);
        edge_next_.push_back(state_edge_head_[static_cast<size_t>(v)]);
        state_edge_head_[static_cast<size_t>(v)] = e;
    }

    void uncompact_() {
        const size_t nv = state_len_.size();
        const size_t ne = edge_sym_.size();
        state_edge_head_.assign(nv, -1);
        edge_next_.assign(ne, -1);
        for (size_t v = 0; v < nv; ++v) {
            const uint32_t beg = state_edge_off_[v];
            const uint32_t end = state_edge_off_[v + 1u];
            for (uint32_t i = end; i > beg; --i) {
                const uint32_t idx = i - 1u;
                edge_next_[idx] = state_edge_head_[v];
                state_edge_head_[v] = static_cast<int32_t>(idx);
            }
        }
        std::vector<uint32_t>().swap(state_edge_off_);
        compacted_ = false;
    }

    size_t   source_len_ = 0u;
    int32_t  last_ = 0;
    bool     compacted_ = false;

    // 16 B per state in compacted CSR (32N - 12 B worst case).
    std::vector<uint32_t> state_len_;
    std::vector<int32_t>  state_link_;
    std::vector<uint32_t> state_first_pos_;
    std::vector<uint32_t> state_edge_off_;   // CSR only (|V| + 1)
    std::vector<int32_t>  state_edge_head_;  // online build only (|V|)

    // 8 B per edge in compacted CSR for uint32_t (24N - 32 B worst case).
    std::vector<Symbol>   edge_sym_;
    std::vector<int32_t>  edge_to_;
    std::vector<int32_t>  edge_next_;        // online build only (|E|)
};

using TokenSam = SuffixAutomaton<uint32_t>;
using BlockSam = SuffixAutomaton<uint64_t>;

// ---- Deterministic 32-token block hash (SplitMix64-mixed FNV/stream hash) ----
inline uint64_t hash_token_block(const uint32_t* tokens, size_t count) noexcept {
    uint64_t h = 0xCBF29CE484222325ULL;
    for (size_t i = 0; i < count; ++i) {
        h ^= static_cast<uint64_t>(tokens[i]) + 0x9E3779B97F4A7C15ULL;
        h *= 0x100000001B3ULL;
    }
    h ^= h >> 30;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27;
    h *= 0x94D049BB133111EBULL;
    h ^= h >> 31;
    return h;
}

inline std::vector<uint64_t> chunk_tokens_to_blocks(
    const uint32_t* tokens,
    size_t n_tokens,
    size_t block_size = kDefaultBlockTokens)
{
    std::vector<uint64_t> blocks;
    if (!tokens || n_tokens == 0u || block_size == 0u) return blocks;
    const size_t n_blocks = n_tokens / block_size;
    blocks.reserve(n_blocks);
    for (size_t b = 0; b < n_blocks; ++b) {
        blocks.push_back(hash_token_block(tokens + b * block_size, block_size));
    }
    return blocks;
}

// ---- Exact Baseline Comparators for Shift-Cliff & Multi-Turn Audits ----

// Strict PREFIX_RADIX_ONLY: longest common prefix starting at offset 0.
template <typename Symbol>
inline size_t count_prefix_radix_reuse(
    const std::vector<Symbol>& src,
    const std::vector<Symbol>& query) noexcept
{
    const size_t lim = std::min(src.size(), query.size());
    size_t k = 0u;
    while (k < lim && src[k] == query[k]) {
        ++k;
    }
    return k;
}

// Strict FIXED_BLOCK_HASH_32: matches aligned block-size chunks present in src.
inline size_t count_fixed_block_hash_reuse(
    const std::vector<uint32_t>& src,
    const std::vector<uint32_t>& query,
    size_t block_size = kDefaultBlockTokens)
{
    if (block_size == 0u) return 0u;
    const auto src_blocks = chunk_tokens_to_blocks(src.data(), src.size(), block_size);
    const auto qry_blocks = chunk_tokens_to_blocks(query.data(), query.size(), block_size);
    std::vector<uint64_t> sorted = src_blocks;
    std::sort(sorted.begin(), sorted.end());
    sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
    size_t hit_blocks = 0u;
    for (uint64_t h : qry_blocks) {
        if (std::binary_search(sorted.begin(), sorted.end(), h)) {
            ++hit_blocks;
        }
    }
    return hit_blocks * block_size;
}

// Reference O(|S|*|T|) DP longest common substring (used in verification tests).
template <typename Symbol>
inline size_t lcs_bruteforce_dp(
    const std::vector<Symbol>& s,
    const std::vector<Symbol>& t)
{
    if (s.empty() || t.empty()) return 0u;
    std::vector<size_t> prev(t.size() + 1u, 0u);
    std::vector<size_t> cur(t.size() + 1u, 0u);
    size_t best = 0u;
    for (size_t i = 0; i < s.size(); ++i) {
        cur[0] = 0u;
        for (size_t j = 0; j < t.size(); ++j) {
            if (s[i] == t[j]) {
                const size_t val = prev[j] + 1u;
                cur[j + 1u] = val;
                if (val > best) best = val;
            } else {
                cur[j + 1u] = 0u;
            }
        }
        prev.swap(cur);
    }
    return best;
}

}  // namespace w147a
}  // namespace nemochonk
}  // namespace hf
