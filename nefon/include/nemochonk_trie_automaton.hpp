#pragma once

// Stateless workspace / tool / symbol trie automaton for constrained decoding
// (COLM 2026, arXiv:2608.12574 style): a finite set of valid strings (workspace relative
// file paths, AST function / class names, MCP tool names) is compiled, against a BPE
// vocabulary, into a character trie whose every node carries an IMMUTABLE sparse allowed
// token list plus the exact (token -> next node) transitions.
//
// 100% header-only C++20, CPU-only (0 CUs, 0 B VRAM, zero CUDA/HIP dependencies, no
// dependency on any other nemochonk header). Namespace: hf::nemochonk::trie.
//
//   - TrieAutomaton::compile(vocab, strings, cfg)
//         joint DFS over (vocabulary byte-trie x character trie): cost is proportional to
//         the number of (node, token) pairs actually allowed, never to V x nodes.
//   - step(node, token)       O(log deg), no mutable state: a speculative tree is walked by
//                             pushing / popping one int32_t node id (ZERO rollback state).
//   - is_singleton_forced()   |A_t| == 1  =>  exact TVD = 0 skip rule (FactorSpec).
//   - fill_m8_allowed_ids()   writes the [M][256] allowed-id matrix + counts consumed by
//                             launch_ch_dsg_sparse_verify_m8(allowed_ids, allowed_counts,
//                             allowed_stride = 256, ...).
//
// Semantics (the oracle the tests check against):
//   A token t is allowed at the node reached by prefix p iff bytes(t) is non-empty and
//   p + bytes(t) is a prefix of some valid string (+ terminator bytes, if configured); a
//   token never overshoots the end of a string. At a terminal node the configured end
//   tokens are additionally allowed and lead to kFreeNode (constraint satisfied). Any
//   tokenisation of a valid string is accepted (BPE is not canonical).
//
// Runtime opt-in (read by the Phase-B wiring, NOT by this header): NEFON_TRIE_AUTOMATON=1.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace hf {
namespace nemochonk {
namespace trie {

inline constexpr int32_t kInvalidNode = -1;  // token not allowed / malformed branch
inline constexpr int32_t kFreeNode    = -2;  // constraint satisfied: row is unconstrained
inline constexpr size_t  kMaxAllowedPerRow = 256;  // ch_dsg_sparse_verify_m8 row capacity
inline constexpr int     kMaxTreeRowsM8    = 8;

struct TrieConfig {
    std::string terminator;               // bytes appended to every valid string (e.g. "\"")
    std::vector<int32_t> end_tokens;      // ids allowed at a terminal node -> kFreeNode
    size_t max_nodes   = size_t{8} << 20;
    size_t max_entries = size_t{1} << 26;
};

struct TreeFill {
    uint32_t sparse_mask   = 0;  // rows written to the sparse allowed-id matrix
    uint32_t overflow_mask = 0;  // |A| > 256: needs the dense / full-vocab mask path
    uint32_t free_mask     = 0;  // constraint finished (kFreeNode): row is unconstrained
    uint32_t dead_mask     = 0;  // branch is invalid under the automaton (count = 0)
    uint32_t forced_mask   = 0;  // |A| == 1: forced token, verification needs no logits
    // True when the whole tree can go through the sparse kernel (dead rows are unreachable).
    bool all_sparse() const noexcept { return (overflow_mask | free_mask) == 0; }
};

class TrieAutomaton {
public:
    enum class Error : uint8_t { None = 0, EmptyStringSet, TooManyNodes, TooManyEntries };

    // `vocab[t]` = bytes of token t (empty = special token, never allowed through bytes).
    static TrieAutomaton compile(const std::vector<std::string_view>& vocab,
                                 const std::vector<std::string_view>& strings,
                                 const TrieConfig& cfg = TrieConfig{}) {
        TrieAutomaton a;
        a.build(vocab, strings, cfg);
        return a;
    }

    bool  ok() const noexcept { return error_ == Error::None; }
    Error error() const noexcept { return error_; }
    size_t node_count() const noexcept { return terminal_.size(); }
    size_t entry_count() const noexcept { return tok_.size(); }
    size_t string_count() const noexcept { return string_count_; }
    size_t skipped_strings() const noexcept { return skipped_; }
    size_t max_allowed() const noexcept { return max_allowed_; }
    size_t overflow_nodes() const noexcept { return overflow_nodes_; }
    int32_t root() const noexcept { return 0; }

    size_t memory_bytes() const noexcept {
        return off_.capacity() * sizeof(uint32_t) + tok_.capacity() * sizeof(int32_t) +
               next_.capacity() * sizeof(int32_t) + terminal_.capacity() +
               cfirst_.capacity() * sizeof(int32_t) + cnext_.capacity() * sizeof(int32_t) +
               cbyte_.capacity();
    }

    bool valid_node(int32_t n) const noexcept { return n >= 0 && static_cast<size_t>(n) < terminal_.size(); }

    // --- immutable per-node data ------------------------------------------------------
    uint32_t allowed_count(int32_t n) const noexcept {
        return valid_node(n) ? off_[static_cast<size_t>(n) + 1] - off_[static_cast<size_t>(n)] : 0u;
    }
    const int32_t* allowed_ids(int32_t n) const noexcept {
        return valid_node(n) ? tok_.data() + off_[static_cast<size_t>(n)] : nullptr;
    }
    const int32_t* allowed_next(int32_t n) const noexcept {
        return valid_node(n) ? next_.data() + off_[static_cast<size_t>(n)] : nullptr;
    }
    bool is_terminal(int32_t n) const noexcept { return valid_node(n) && terminal_[static_cast<size_t>(n)] != 0; }
    bool has_children(int32_t n) const noexcept { return valid_node(n) && cfirst_[static_cast<size_t>(n)] >= 0; }
    // Terminal node that offers no continuation at all: decoding of the constrained span is done.
    bool is_complete_leaf(int32_t n) const noexcept {
        return is_terminal(n) && !has_children(n) && allowed_count(n) == 0;
    }
    bool overflows_row(int32_t n) const noexcept { return allowed_count(n) > kMaxAllowedPerRow; }

    // |A_t| == 1: the next token is forced (exact TVD = 0 skip, no logits needed).
    bool is_singleton_forced(int32_t n) const noexcept { return allowed_count(n) == 1; }
    int32_t forced_token(int32_t n) const noexcept { return is_singleton_forced(n) ? allowed_ids(n)[0] : -1; }

    // --- stateless stepping -----------------------------------------------------------
    // (node, token) -> next node. O(log deg), const, lock-free, no rollback state.
    int32_t step(int32_t n, int32_t tok) const noexcept {
        if (n == kFreeNode) return kFreeNode;
        if (!valid_node(n)) return kInvalidNode;
        const int32_t* b = tok_.data() + off_[static_cast<size_t>(n)];
        const int32_t* e = tok_.data() + off_[static_cast<size_t>(n) + 1];
        const int32_t* it = std::lower_bound(b, e, tok);
        if (it == e || *it != tok) return kInvalidNode;
        return next_[static_cast<size_t>(it - tok_.data())];
    }
    bool allows(int32_t n, int32_t tok) const noexcept { return step(n, tok) != kInvalidNode; }

    int32_t step_path(int32_t n, const int32_t* toks, size_t count) const noexcept {
        for (size_t i = 0; i < count && n != kInvalidNode; ++i) n = step(n, toks[i]);
        return n;
    }

    // Character-trie node reached by a byte prefix (introspection / oracle; terminator bytes
    // are part of the trie). kInvalidNode when no valid string has this prefix.
    int32_t node_for_prefix(std::string_view p) const noexcept {
        int32_t n = 0;
        for (char ch : p) {
            const uint8_t b = static_cast<uint8_t>(ch);
            int32_t c = cfirst_[static_cast<size_t>(n)];
            while (c >= 0 && cbyte_[static_cast<size_t>(c)] != b) c = cnext_[static_cast<size_t>(c)];
            if (c < 0) return kInvalidNode;
            n = c;
        }
        return n;
    }

    // --- speculative tree DFS ---------------------------------------------------------
    // Row nodes for a tree in the CH-DSG verify layout: parent[0] = -1, parent[c] < c,
    // draft_toks[c] = token on the edge parent[c] -> c. out_nodes[c] is the automaton node
    // whose allowed set constrains the logits of row c. Pure function of its inputs.
    void tree_row_nodes(int32_t base_node, const int32_t* parent, const int32_t* draft_toks, int M,
                        int32_t* out_nodes) const noexcept {
        for (int c = 0; c < M; ++c) {
            if (c == 0) {
                out_nodes[0] = base_node;
                continue;
            }
            const int32_t p = parent[c];
            if (p < 0 || p >= c) {
                out_nodes[c] = kInvalidNode;  // malformed topology: fail closed
                continue;
            }
            out_nodes[c] = step(out_nodes[p], draft_toks[c]);
        }
    }

    // Generic sparse-row export: out_ids is [M][stride], out_cnt is [M]. stride must be
    // >= 256 for a row to be exportable.
    TreeFill fill_allowed_ids(const int32_t* row_nodes, int M, int32_t* out_ids, int stride,
                              int32_t* out_cnt) const noexcept {
        TreeFill r;
        for (int m = 0; m < M && m < 32; ++m) {
            const uint32_t bit = 1u << m;
            const int32_t n = row_nodes[m];
            out_cnt[m] = 0;
            if (n == kFreeNode) {
                r.free_mask |= bit;
                continue;
            }
            if (!valid_node(n)) {
                r.dead_mask |= bit;
                continue;
            }
            const uint32_t cnt = allowed_count(n);
            if (cnt > kMaxAllowedPerRow || static_cast<int>(cnt) > stride) {
                r.overflow_mask |= bit;
                continue;
            }
            if (cnt > 0) {
                std::memcpy(out_ids + static_cast<size_t>(m) * static_cast<size_t>(stride), allowed_ids(n),
                            cnt * sizeof(int32_t));
            }
            out_cnt[m] = static_cast<int32_t>(cnt);
            r.sparse_mask |= bit;
            if (cnt == 1) r.forced_mask |= bit;
        }
        return r;
    }

    // Ready for launch_ch_dsg_sparse_verify_m8(allowed_ids = &out[0][0], allowed_counts = out_cnt,
    // allowed_stride = 256, ...). M <= 8; a larger M fails closed (all rows overflow).
    TreeFill fill_m8_allowed_ids(const int32_t* tree_nodes, int M, int32_t (*out_allowed_ids)[256],
                                 int32_t* out_allowed_cnt) const noexcept {
        if (M < 0 || M > kMaxTreeRowsM8) {
            TreeFill r;
            r.overflow_mask = (M > 0 && M < 32) ? ((1u << M) - 1u) : 0xFFFFFFFFu;
            return r;
        }
        return fill_allowed_ids(tree_nodes, M, &out_allowed_ids[0][0], 256, out_allowed_cnt);
    }

private:
    struct VNode {
        int32_t first_child = -1;
        int32_t next_sib    = -1;
        int32_t last_child  = -1;
        int32_t tok_head    = -1;
        uint8_t byte        = 0;
    };

    void build(const std::vector<std::string_view>& vocab, const std::vector<std::string_view>& strings_in,
               const TrieConfig& cfg) {
        // ---- 1. normalised, sorted, unique valid strings --------------------------------
        std::vector<std::string> strs;
        strs.reserve(strings_in.size());
        for (std::string_view s : strings_in) {
            if (s.empty()) { ++skipped_; continue; }
            if (!cfg.terminator.empty() && s.find(cfg.terminator) != std::string_view::npos) {
                ++skipped_;
                continue;
            }
            strs.emplace_back(s);
            strs.back() += cfg.terminator;
        }
        std::sort(strs.begin(), strs.end());
        strs.erase(std::unique(strs.begin(), strs.end()), strs.end());
        string_count_ = strs.size();
        if (strs.empty()) {
            error_ = Error::EmptyStringSet;
            return;
        }

        // ---- 2. character trie (sorted insertion, LCP stack) ----------------------------
        cfirst_.assign(1, -1);
        cnext_.assign(1, -1);
        cbyte_.assign(1, 0);
        terminal_.assign(1, 0);
        std::vector<int32_t> clast(1, -1);
        std::vector<int32_t> path(1, 0);
        const std::string* prev = nullptr;
        for (const std::string& s : strs) {
            size_t lcp = 0;
            if (prev) {
                const size_t lim = std::min(prev->size(), s.size());
                while (lcp < lim && (*prev)[lcp] == s[lcp]) ++lcp;
            }
            path.resize(lcp + 1);
            for (size_t i = lcp; i < s.size(); ++i) {
                if (cfirst_.size() >= cfg.max_nodes) {
                    error_ = Error::TooManyNodes;
                    return;
                }
                const int32_t id = static_cast<int32_t>(cfirst_.size());
                const int32_t par = path.back();
                cfirst_.push_back(-1);
                cnext_.push_back(-1);
                cbyte_.push_back(static_cast<uint8_t>(s[i]));
                terminal_.push_back(0);
                clast.push_back(-1);
                if (clast[static_cast<size_t>(par)] < 0) cfirst_[static_cast<size_t>(par)] = id;
                else cnext_[static_cast<size_t>(clast[static_cast<size_t>(par)])] = id;
                clast[static_cast<size_t>(par)] = id;
                path.push_back(id);
            }
            terminal_[static_cast<size_t>(path.back())] = 1;
            prev = &s;
        }
        const size_t n_nodes = terminal_.size();

        // ---- 3. vocabulary byte-trie ------------------------------------------------------
        std::vector<uint8_t> is_end;
        for (int32_t e : cfg.end_tokens) {
            if (e >= 0) {
                if (static_cast<size_t>(e) >= is_end.size()) is_end.resize(static_cast<size_t>(e) + 1, 0);
                is_end[static_cast<size_t>(e)] = 1;
            }
        }
        std::vector<int32_t> order;
        order.reserve(vocab.size());
        for (size_t t = 0; t < vocab.size(); ++t) {
            if (vocab[t].empty()) continue;
            if (t < is_end.size() && is_end[t]) continue;
            order.push_back(static_cast<int32_t>(t));
        }
        std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
            const int c = vocab[static_cast<size_t>(a)].compare(vocab[static_cast<size_t>(b)]);
            return c != 0 ? c < 0 : a < b;
        });
        std::vector<VNode> vt(1);
        std::vector<int32_t> vtok_next(vocab.size(), -1);
        {
            std::vector<int32_t> vpath(1, 0);
            std::string_view pv;
            for (int32_t t : order) {
                const std::string_view s = vocab[static_cast<size_t>(t)];
                size_t lcp = 0;
                const size_t lim = std::min(pv.size(), s.size());
                while (lcp < lim && pv[lcp] == s[lcp]) ++lcp;
                vpath.resize(lcp + 1);
                for (size_t i = lcp; i < s.size(); ++i) {
                    const int32_t id = static_cast<int32_t>(vt.size());
                    const int32_t par = vpath.back();
                    VNode nd;
                    nd.byte = static_cast<uint8_t>(s[i]);
                    vt.push_back(nd);
                    VNode& p = vt[static_cast<size_t>(par)];
                    if (p.last_child < 0) p.first_child = id;
                    else vt[static_cast<size_t>(p.last_child)].next_sib = id;
                    vt[static_cast<size_t>(par)].last_child = id;
                    vpath.push_back(id);
                }
                VNode& leaf = vt[static_cast<size_t>(vpath.back())];
                vtok_next[static_cast<size_t>(t)] = leaf.tok_head;
                leaf.tok_head = t;
                pv = s;
            }
        }
        std::array<int32_t, 256> root_tab;
        root_tab.fill(-1);
        for (int32_t c = vt[0].first_child; c >= 0; c = vt[static_cast<size_t>(c)].next_sib) {
            root_tab[vt[static_cast<size_t>(c)].byte] = c;
        }
        auto vchild = [&](int32_t v, uint8_t b) noexcept -> int32_t {
            if (v == 0) return root_tab[b];
            for (int32_t c = vt[static_cast<size_t>(v)].first_child; c >= 0; c = vt[static_cast<size_t>(c)].next_sib) {
                if (vt[static_cast<size_t>(c)].byte == b) return c;
            }
            return -1;
        };

        // ---- 4. per-node immutable allowed lists (joint DFS) ------------------------------
        off_.assign(n_nodes + 1, 0);
        std::vector<std::pair<int32_t, int32_t>> ents;
        std::vector<std::pair<int32_t, int32_t>> stack;
        for (size_t n = 0; n < n_nodes; ++n) {
            ents.clear();
            stack.clear();
            stack.emplace_back(0, static_cast<int32_t>(n));
            while (!stack.empty()) {
                const auto [v, c] = stack.back();
                stack.pop_back();
                for (int32_t cc = cfirst_[static_cast<size_t>(c)]; cc >= 0; cc = cnext_[static_cast<size_t>(cc)]) {
                    const int32_t v2 = vchild(v, cbyte_[static_cast<size_t>(cc)]);
                    if (v2 < 0) continue;
                    for (int32_t t = vt[static_cast<size_t>(v2)].tok_head; t >= 0; t = vtok_next[static_cast<size_t>(t)]) {
                        ents.emplace_back(t, cc);
                    }
                    stack.emplace_back(v2, cc);
                }
            }
            if (terminal_[n]) {
                for (int32_t e : cfg.end_tokens) {
                    if (e >= 0) ents.emplace_back(e, kFreeNode);
                }
            }
            std::sort(ents.begin(), ents.end());
            ents.erase(std::unique(ents.begin(), ents.end(),
                                   [](const auto& a, const auto& b) { return a.first == b.first; }),
                       ents.end());
            if (tok_.size() + ents.size() > cfg.max_entries) {
                error_ = Error::TooManyEntries;
                return;
            }
            for (const auto& e : ents) {
                tok_.push_back(e.first);
                next_.push_back(e.second);
            }
            off_[n + 1] = static_cast<uint32_t>(tok_.size());
            const size_t cnt = ents.size();
            max_allowed_ = std::max(max_allowed_, cnt);
            if (cnt > kMaxAllowedPerRow) ++overflow_nodes_;
        }
        off_.shrink_to_fit();
        tok_.shrink_to_fit();
        next_.shrink_to_fit();
        cfirst_.shrink_to_fit();
        cnext_.shrink_to_fit();
        cbyte_.shrink_to_fit();
        terminal_.shrink_to_fit();
    }

    // character trie (kept for introspection)
    std::vector<int32_t> cfirst_;
    std::vector<int32_t> cnext_;
    std::vector<uint8_t> cbyte_;
    std::vector<uint8_t> terminal_;
    // CSR allowed lists, token ids ascending per node
    std::vector<uint32_t> off_;
    std::vector<int32_t>  tok_;
    std::vector<int32_t>  next_;
    size_t string_count_   = 0;
    size_t skipped_        = 0;
    size_t max_allowed_    = 0;
    size_t overflow_nodes_ = 0;
    Error  error_          = Error::None;
};

}  // namespace trie
}  // namespace nemochonk
}  // namespace hf
