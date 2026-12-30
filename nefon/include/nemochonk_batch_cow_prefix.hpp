#pragma once

// ============================================================================
// B=4 Shared Copy-on-Write (CoW) Prefix Tree & Batch Prefill Planner
//
// Pure C++20 header (zero CUDA/HIP dependencies) shared by:
//   - nefon/include/nemochonk_http_server.hpp
//   - nefon/csrc/nemochonk/nemochonk_http_server.cpp
//   - nefon/tests/test_w97_ag_transport_b4_cow_cpu.cpp
//
// Strictly gated by NEFON_BATCH_SHARED_COW_PREFIX=1 (default "0").
// When disabled, callers observe 0 B overhead and 100% legacy behavior.
//
// Key properties:
//   1. Exact block-aligned (default 256 tok) radix/trie over B in [2..4] queued
//      requests sharing a system prompt + codebase root and optional pairwise
//      sub-branches (verified by exact token equality — 0 hash-collision risk!).
//   2. Topological DFS execution schedule:
//        - Prefill shared root [0 .. shared_root_len) EXACTLY ONCE
//        - Fan out ForkSlotAlias(rep -> siblings) AT EACH branch point BEFORE
//          rep advances deeper (preserving exact ancestor GDP/KV state!)
//        - Prefill pairwise shared sub-branches EXACTLY ONCE
//        - Prefill each slot's diverging suffix in strict per-slot isolation
//   3. Strict Copy-on-Write (CoW) isolation: every shared block carries
//      refcount > 1 and read_only = true; first write via ensure_writable_block
//      or write_block_bytes splits cleanly onto an exclusive refcount=1 block
//      so slot A can NEVER mutate slot B's KV or payload.
//   4. Refcount-safe out-of-order release_slot() guarantees 0 leaked blocks.
// ============================================================================

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace hf {
namespace nemochonk {
namespace batch_cow {

inline constexpr size_t   kDefaultBlockSize = 256u;
inline constexpr size_t   kMinBatchSlots    = 2u;
inline constexpr size_t   kMaxBatchSlots    = 4u;
inline constexpr uint32_t kInvalidBlockId   = std::numeric_limits<uint32_t>::max();
inline constexpr uint32_t kRootNodeId       = 0u;

struct BlockHash128 {
    uint64_t lo = 0;
    uint64_t hi = 0;

    bool operator==(const BlockHash128& o) const noexcept {
        return lo == o.lo && hi == o.hi;
    }
};

struct BlockHash128Hasher {
    size_t operator()(const BlockHash128& h) const noexcept {
        uint64_t x = h.lo ^ (h.hi * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL);
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        return static_cast<size_t>(x ^ (x >> 31));
    }
};

inline uint64_t splitmix64_mix(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

inline BlockHash128 hash_token_block(
    const BlockHash128& parent_hash,
    const int64_t* tokens,
    size_t count) noexcept
{
    uint64_t h1 = splitmix64_mix(parent_hash.lo ^ (count * 0xD6E8FEB86659FD93ULL));
    uint64_t h2 = splitmix64_mix(parent_hash.hi ^ (parent_hash.lo + 0xA0761D6478BD642FULL));
    for (size_t i = 0; i < count; ++i) {
        const uint64_t v = static_cast<uint64_t>(tokens[i]);
        h1 = splitmix64_mix(h1 ^ v);
        h2 = splitmix64_mix(h2 + (v ^ 0x9E3779B97F4A7C15ULL) + (i * 0x100000001B3ULL));
    }
    return BlockHash128{h1, h2};
}

struct CowBlock {
    uint32_t block_id        = kInvalidBlockId;
    uint32_t parent_block_id = kInvalidBlockId;
    uint32_t logical_blk_idx = 0;
    uint32_t token_count     = 0;
    BlockHash128 hash{};
    uint32_t refcount        = 0;
    uint32_t generation      = 0;
    bool     read_only       = false;
    int32_t  owner_slot      = -1;
    bool     alive           = false;
    std::vector<uint8_t> payload; // optional backing bytes (0 B if unused)
};

struct SlotPageTable {
    int slot_id                 = -1;
    std::vector<uint32_t> block_ids;
    size_t prompt_len           = 0;
    size_t shared_root_tokens   = 0;
    size_t shared_branch_tokens = 0;
    size_t total_shared_tokens  = 0;
    size_t unique_suffix_tokens = 0;
    int32_t fork_from_slot      = -1;
    size_t  fork_from_tokens    = 0;
};

struct BatchCowPrefixStep {
    enum class Kind : uint8_t {
        PrefillSharedRoot   = 0,
        PrefillSharedBranch = 1,
        ForkSlotAlias       = 2,
        PrefillUniqueSuffix = 3,
    };

    Kind     kind           = Kind::PrefillUniqueSuffix;
    int32_t  slot_id        = -1;
    int32_t  src_slot_id    = -1; // valid for ForkSlotAlias
    size_t   start_tok      = 0;
    size_t   end_tok        = 0;
    uint32_t first_block_id = kInvalidBlockId;
    uint32_t block_count    = 0;
    std::vector<int32_t> fanout_slots;
};

struct BatchCowPrefixPlan {
    bool   active                  = false;
    size_t block_size              = kDefaultBlockSize;
    size_t batch_size              = 0;
    size_t shared_root_len         = 0; // largest root cluster LCP (block-aligned)
    size_t all_slots_lcp_len       = 0; // LCP across all B slots (block-aligned)
    size_t total_prompt_tokens     = 0;
    size_t unique_prefill_tokens   = 0;
    size_t shared_tokens_saved     = 0;
    double prefill_reduction_ratio = 1.0;
    size_t total_physical_blocks   = 0;
    size_t total_logical_blocks    = 0;
    size_t duplicate_kv_bytes_saved = 0;
    std::vector<BatchCowPrefixStep> steps;
    std::vector<SlotPageTable>      slot_tables;
};

struct BatchCowPrefixStats {
    bool     enabled                 = false;
    uint64_t plans_built             = 0;
    uint64_t shared_tokens_saved     = 0;
    uint64_t prefill_tokens_executed = 0;
    uint64_t cow_splits              = 0;
    size_t   live_blocks             = 0;
    size_t   total_refcount          = 0;
    size_t   active_slots            = 0;
    uint64_t blocks_allocated        = 0;
    uint64_t blocks_freed            = 0;
};

class BatchCowPrefixTree {
public:
    explicit BatchCowPrefixTree(size_t block_size = kDefaultBlockSize)
        : block_size_(std::max<size_t>(1u, block_size)) {}

    // Reset all state cleanly (releases any remaining slots).
    void clear() noexcept {
        active_slots_.clear();
        blocks_.clear();
        free_block_ids_.clear();
        nodes_.clear();
        live_blocks_ = 0;
    }

    size_t block_size() const noexcept { return block_size_; }
    size_t live_blocks() const noexcept { return live_blocks_; }
    size_t live_slots() const noexcept { return active_slots_.size(); }
    uint64_t cow_splits() const noexcept { return cow_splits_; }
    uint64_t plans_built() const noexcept { return plans_built_; }
    uint64_t shared_tokens_saved() const noexcept { return shared_tokens_saved_; }
    uint64_t prefill_tokens_executed() const noexcept { return prefill_tokens_executed_; }
    uint64_t blocks_allocated() const noexcept { return blocks_allocated_; }
    uint64_t blocks_freed() const noexcept { return blocks_freed_; }

    size_t total_refcount() const noexcept {
        size_t total = 0;
        for (const auto& b : blocks_) {
            if (b.alive) total += b.refcount;
        }
        return total;
    }

    const CowBlock* get_block(uint32_t block_id) const noexcept {
        if (block_id >= blocks_.size() || !blocks_[block_id].alive) return nullptr;
        return &blocks_[block_id];
    }

    const std::vector<uint32_t>* slot_block_ids(int slot_id) const noexcept {
        auto it = active_slots_.find(slot_id);
        return (it == active_slots_.end()) ? nullptr : &it->second.block_ids;
    }

    BatchCowPrefixStats stats(bool enabled = true) const noexcept {
        BatchCowPrefixStats st{};
        st.enabled                 = enabled;
        st.plans_built             = plans_built_;
        st.shared_tokens_saved     = shared_tokens_saved_;
        st.prefill_tokens_executed = prefill_tokens_executed_;
        st.cow_splits              = cow_splits_;
        st.live_blocks             = live_blocks_;
        st.total_refcount          = total_refcount();
        st.active_slots            = active_slots_.size();
        st.blocks_allocated        = blocks_allocated_;
        st.blocks_freed            = blocks_freed_;
        return st;
    }

    // Build exact block-aligned CoW prefix tree and topological DFS execution plan
    // for B in [2..4] queued agent requests. Any prior mappings for those slot IDs
    // are released first so slot reuse is always leak-free.
    BatchCowPrefixPlan build_and_plan(
        const std::vector<int>& slot_ids,
        const std::vector<std::vector<int64_t>>& prompts,
        size_t bytes_per_block = 0u)
    {
        std::vector<const int64_t*> ptrs;
        std::vector<size_t> lens;
        ptrs.reserve(prompts.size());
        lens.reserve(prompts.size());
        for (const auto& p : prompts) {
            ptrs.push_back(p.empty() ? nullptr : p.data());
            lens.push_back(p.size());
        }
        return build_and_plan(slot_ids.data(), ptrs.data(), lens.data(), slot_ids.size(), bytes_per_block);
    }

    BatchCowPrefixPlan build_and_plan(
        const int* slot_ids,
        const int64_t* const* prompt_ptrs,
        const size_t* prompt_lens,
        size_t B,
        size_t bytes_per_block = 0u)
    {
        BatchCowPrefixPlan plan{};
        plan.block_size = block_size_;
        plan.batch_size = B;

        if (!slot_ids || !prompt_ptrs || !prompt_lens || B < kMinBatchSlots || B > kMaxBatchSlots) {
            return plan;
        }
        for (size_t i = 0; i < B; ++i) {
            if (slot_ids[i] < 0) return plan;
            for (size_t j = i + 1u; j < B; ++j) {
                if (slot_ids[i] == slot_ids[j]) return plan; // duplicate slot IDs forbidden
            }
            if (prompt_lens[i] > 0u && !prompt_ptrs[i]) return plan;
        }

        // Release any stale entries for these slots, then start from a clean batch trie
        // (preserving any unrelated still-live slots if present).
        for (size_t i = 0; i < B; ++i) {
            release_slot(slot_ids[i]);
        }
        if (nodes_.empty()) {
            nodes_.emplace_back(); // root node 0
        }

        // Build per-slot block chains in the trie. Every matching full block (aligned to
        // block_size_) shares the exact same physical CowBlock handle with refcount++.
        std::vector<std::vector<uint32_t>> slot_nodes(B);
        std::vector<std::vector<uint32_t>> slot_blks(B);
        std::vector<size_t> slot_full_blks(B, 0);

        for (size_t i = 0; i < B; ++i) {
            const int sid = slot_ids[i];
            const size_t len = prompt_lens[i];
            const int64_t* toks = prompt_ptrs[i];
            const size_t n_full = len / block_size_;
            const size_t tail = len % block_size_;
            slot_full_blks[i] = n_full;
            plan.total_prompt_tokens += len;
            plan.total_logical_blocks += n_full + (tail > 0u ? 1u : 0u);

            uint32_t cur_node = kRootNodeId;
            uint32_t parent_blk = kInvalidBlockId;
            BlockHash128 cur_hash{};
            slot_blks[i].reserve(n_full + (tail > 0u ? 1u : 0u));
            slot_nodes[i].reserve(n_full);

            for (size_t b = 0; b < n_full; ++b) {
                const int64_t* chunk = toks + b * block_size_;
                cur_hash = hash_token_block(cur_hash, chunk, block_size_);
                const uint32_t next_node = find_or_create_child(
                    cur_node, parent_blk, static_cast<uint32_t>(b), cur_hash, chunk, block_size_, sid);
                TrieNode& nd = nodes_[next_node];
                CowBlock& blk = blocks_[nd.block_id];
                blk.refcount += 1u;
                if (blk.refcount > 1u) blk.read_only = true;
                nd.batch_members.push_back(i);

                slot_nodes[i].push_back(next_node);
                slot_blks[i].push_back(nd.block_id);
                parent_blk = nd.block_id;
                cur_node = next_node;
            }

            // Optional trailing partial block (< block_size_ tokens): always slot-exclusive.
            if (tail > 0u) {
                const int64_t* chunk = toks + n_full * block_size_;
                const BlockHash128 th = hash_token_block(cur_hash, chunk, tail);
                const uint32_t blk_id = alloc_block(
                    parent_blk, static_cast<uint32_t>(n_full), static_cast<uint32_t>(tail), th, sid);
                blocks_[blk_id].refcount = 1u;
                blocks_[blk_id].read_only = false;
                slot_blks[i].push_back(blk_id);
            }

            ActiveSlotEntry entry{};
            entry.slot_id = sid;
            entry.block_ids = slot_blks[i];
            entry.node_ids = slot_nodes[i];
            active_slots_.emplace(sid, std::move(entry));
        }

        // Compute all-slots LCP (in block_size_ chunks).
        size_t min_full = slot_full_blks[0];
        for (size_t i = 1; i < B; ++i) min_full = std::min(min_full, slot_full_blks[i]);
        size_t all_lcp_blks = 0;
        for (size_t b = 0; b < min_full; ++b) {
            const uint32_t ref_blk = slot_blks[0][b];
            bool same = true;
            for (size_t i = 1; i < B; ++i) {
                if (slot_blks[i][b] != ref_blk) {
                    same = false;
                    break;
                }
            }
            if (!same) break;
            ++all_lcp_blks;
        }
        plan.all_slots_lcp_len = all_lcp_blks * block_size_;

        // Initialize per-slot page tables.
        plan.slot_tables.resize(B);
        for (size_t i = 0; i < B; ++i) {
            SlotPageTable& pt = plan.slot_tables[i];
            pt.slot_id = slot_ids[i];
            pt.block_ids = slot_blks[i];
            pt.prompt_len = prompt_lens[i];
        }

        // Topological DFS walk over the batch's active trie edges!
        // Guarantee: every ForkSlotAlias(rep -> sibling) runs AT the exact chain end_tok
        // BEFORE rep advances into any deeper sub-branch or unique suffix!
        std::vector<bool> member_prefilled(B, false);
        std::vector<size_t> member_pos_toks(B, 0);
        size_t unique_phys_blocks = 0;
        size_t shared_root_max_toks = 0;

        // Collect direct children of root that belong to this batch.
        std::vector<uint32_t> root_children = active_batch_children(kRootNodeId);
        // Deterministic order: larger clusters first, then smallest member index.
        std::sort(root_children.begin(), root_children.end(), [&](uint32_t a, uint32_t b) {
            if (nodes_[a].batch_members.size() != nodes_[b].batch_members.size()) {
                return nodes_[a].batch_members.size() > nodes_[b].batch_members.size();
            }
            return nodes_[a].batch_members.front() < nodes_[b].batch_members.front();
        });

        // Recursive lambda via explicit DFS over active trie chains.
        auto emit_chain = [&](auto&& self, uint32_t start_node, size_t start_depth_blks,
                              bool is_root_chain) -> void {
            const auto members = nodes_[start_node].batch_members;
            const size_t n_mem = members.size();
            if (n_mem == 0u) return;

            // Walk down maximal unbranched chain where the exact member set is unchanged.
            uint32_t cur = start_node;
            size_t depth = start_depth_blks;
            uint32_t first_blk = nodes_[start_node].block_id;
            while (true) {
                ++depth;
                const auto ch = active_batch_children(cur);
                if (ch.size() == 1u && nodes_[ch[0]].batch_members.size() == n_mem) {
                    cur = ch[0];
                } else {
                    break;
                }
            }
            const size_t chain_blks = depth - start_depth_blks;
            const size_t start_tok = start_depth_blks * block_size_;
            const size_t end_tok   = depth * block_size_;
            const int32_t rep_idx  = static_cast<int32_t>(members.front());
            const int32_t rep_slot = slot_ids[static_cast<size_t>(rep_idx)];

            if (n_mem >= 2u) {
                // Shared root or pairwise sub-branch: prefill ONCE on rep_idx, then fork all
                // siblings AT end_tok BEFORE recursing into any deeper child branch!
                if (is_root_chain) {
                    shared_root_max_toks = std::max(shared_root_max_toks, end_tok);
                }
                BatchCowPrefixStep pf{};
                pf.kind = is_root_chain
                    ? BatchCowPrefixStep::Kind::PrefillSharedRoot
                    : BatchCowPrefixStep::Kind::PrefillSharedBranch;
                pf.slot_id        = rep_slot;
                pf.src_slot_id    = -1;
                pf.start_tok      = start_tok;
                pf.end_tok        = end_tok;
                pf.first_block_id = first_blk;
                pf.block_count    = static_cast<uint32_t>(chain_blks);
                pf.fanout_slots.reserve(n_mem);
                for (size_t mi : members) pf.fanout_slots.push_back(slot_ids[mi]);
                plan.steps.push_back(std::move(pf));

                unique_phys_blocks += chain_blks;
                plan.unique_prefill_tokens += (end_tok - start_tok);

                for (size_t mi : members) {
                    SlotPageTable& pt = plan.slot_tables[mi];
                    if (is_root_chain) pt.shared_root_tokens += (end_tok - start_tok);
                    else               pt.shared_branch_tokens += (end_tok - start_tok);
                    pt.total_shared_tokens = pt.shared_root_tokens + pt.shared_branch_tokens;
                    member_pos_toks[mi] = end_tok;
                    if (static_cast<int32_t>(mi) != rep_idx) {
                        pt.fork_from_slot = rep_slot;
                        pt.fork_from_tokens = end_tok;
                        BatchCowPrefixStep fk{};
                        fk.kind           = BatchCowPrefixStep::Kind::ForkSlotAlias;
                        fk.slot_id        = slot_ids[mi];
                        fk.src_slot_id    = rep_slot;
                        fk.start_tok      = 0u;
                        fk.end_tok        = end_tok;
                        fk.first_block_id = first_blk;
                        fk.block_count    = static_cast<uint32_t>(chain_blks);
                        plan.steps.push_back(std::move(fk));
                    }
                }

                // Recurse into child shared sub-branches first (forking at end_tok is already done!).
                auto children = active_batch_children(cur);
                std::sort(children.begin(), children.end(), [&](uint32_t a, uint32_t b) {
                    if (nodes_[a].batch_members.size() != nodes_[b].batch_members.size()) {
                        return nodes_[a].batch_members.size() > nodes_[b].batch_members.size();
                    }
                    return nodes_[a].batch_members.front() < nodes_[b].batch_members.front();
                });
                // Run non-rep child branches first so rep_slot's own KV/GDP stays intact until
                // its own turn (not strictly needed since forks already copied, but cleaner!).
                for (uint32_t c : children) {
                    if (nodes_[c].batch_members.size() >= 2u) {
                        self(self, c, depth, /*is_root_chain=*/false);
                    }
                }
                for (uint32_t c : children) {
                    if (nodes_[c].batch_members.size() == 1u) {
                        const size_t solo = nodes_[c].batch_members.front();
                        if (!member_prefilled[solo]) {
                            const size_t plen = prompt_lens[solo];
                            if (plen > member_pos_toks[solo]) {
                                const size_t rem_full = (plen / block_size_) - depth;
                                const size_t rem_tail = (plen % block_size_) > 0u ? 1u : 0u;
                                unique_phys_blocks += rem_full + rem_tail;
                                plan.unique_prefill_tokens += (plen - member_pos_toks[solo]);
                                BatchCowPrefixStep sf{};
                                sf.kind           = BatchCowPrefixStep::Kind::PrefillUniqueSuffix;
                                sf.slot_id        = slot_ids[solo];
                                sf.start_tok      = member_pos_toks[solo];
                                sf.end_tok        = plen;
                                sf.first_block_id = nodes_[c].block_id;
                                sf.block_count    = static_cast<uint32_t>(rem_full + rem_tail);
                                plan.steps.push_back(std::move(sf));
                            }
                            member_prefilled[solo] = true;
                        }
                    }
                }
                // Any member whose prompt ends right at end_tok (or only has a partial tail).
                for (size_t mi : members) {
                    if (!member_prefilled[mi]) {
                        const size_t plen = prompt_lens[mi];
                        if (plen > member_pos_toks[mi]) {
                            const size_t rem_tail = (plen % block_size_) > 0u ? 1u : 0u;
                            unique_phys_blocks += rem_tail;
                            plan.unique_prefill_tokens += (plen - member_pos_toks[mi]);
                            BatchCowPrefixStep sf{};
                            sf.kind      = BatchCowPrefixStep::Kind::PrefillUniqueSuffix;
                            sf.slot_id   = slot_ids[mi];
                            sf.start_tok = member_pos_toks[mi];
                            sf.end_tok   = plen;
                            sf.first_block_id = (rem_tail > 0u && !slot_blks[mi].empty())
                                ? slot_blks[mi].back() : kInvalidBlockId;
                            sf.block_count = static_cast<uint32_t>(rem_tail);
                            plan.steps.push_back(std::move(sf));
                        }
                        member_prefilled[mi] = true;
                    }
                }
            } else {
                // Singleton root branch (no sharing with any sibling).
                const size_t solo = members.front();
                if (!member_prefilled[solo]) {
                    const size_t plen = prompt_lens[solo];
                    const size_t rem_full = plen / block_size_;
                    const size_t rem_tail = (plen % block_size_) > 0u ? 1u : 0u;
                    unique_phys_blocks += rem_full + rem_tail;
                    plan.unique_prefill_tokens += plen;
                    if (plen > 0u) {
                        BatchCowPrefixStep sf{};
                        sf.kind           = BatchCowPrefixStep::Kind::PrefillUniqueSuffix;
                        sf.slot_id        = slot_ids[solo];
                        sf.start_tok      = 0u;
                        sf.end_tok        = plen;
                        sf.first_block_id = first_blk;
                        sf.block_count    = static_cast<uint32_t>(rem_full + rem_tail);
                        plan.steps.push_back(std::move(sf));
                    }
                    member_prefilled[solo] = true;
                }
            }
        };

        for (uint32_t rc : root_children) {
            emit_chain(emit_chain, rc, 0u, /*is_root_chain=*/true);
        }
        // Any prompt shorter than block_size_ has no trie node yet; handle cleanly.
        for (size_t i = 0; i < B; ++i) {
            if (!member_prefilled[i]) {
                const size_t plen = prompt_lens[i];
                if (plen > 0u) {
                    unique_phys_blocks += 1u;
                    plan.unique_prefill_tokens += plen;
                    BatchCowPrefixStep sf{};
                    sf.kind           = BatchCowPrefixStep::Kind::PrefillUniqueSuffix;
                    sf.slot_id        = slot_ids[i];
                    sf.start_tok      = 0u;
                    sf.end_tok        = plen;
                    sf.first_block_id = slot_blks[i].empty() ? kInvalidBlockId : slot_blks[i].front();
                    sf.block_count    = 1u;
                    plan.steps.push_back(std::move(sf));
                }
                member_prefilled[i] = true;
            }
            SlotPageTable& pt = plan.slot_tables[i];
            pt.unique_suffix_tokens = pt.prompt_len - pt.total_shared_tokens;
        }

        // Clear transient batch_members vectors so subsequent plans start fresh.
        for (auto& nd : nodes_) nd.batch_members.clear();

        plan.shared_root_len        = shared_root_max_toks;
        plan.total_physical_blocks  = unique_phys_blocks;
        plan.shared_tokens_saved    = (plan.total_prompt_tokens > plan.unique_prefill_tokens)
            ? (plan.total_prompt_tokens - plan.unique_prefill_tokens) : 0u;
        plan.prefill_reduction_ratio = (plan.unique_prefill_tokens > 0u)
            ? (static_cast<double>(plan.total_prompt_tokens) / static_cast<double>(plan.unique_prefill_tokens))
            : 1.0;
        plan.duplicate_kv_bytes_saved = (plan.total_logical_blocks > plan.total_physical_blocks)
            ? (plan.total_logical_blocks - plan.total_physical_blocks) * bytes_per_block : 0u;
        plan.active = (plan.shared_tokens_saved > 0u);

        ++plans_built_;
        shared_tokens_saved_ += plan.shared_tokens_saved;
        prefill_tokens_executed_ += plan.unique_prefill_tokens;
        return plan;
    }

    // Copy-on-Write split check before mutating block at (slot_id, logical_blk_idx).
    // If refcount > 1 or read_only == true, allocates an exclusive copy (refcount=1,
    // read_only=false), copies payload bytes, decrements old block refcount, and updates
    // the slot's page table. Returns false if slot_id or logical_blk_idx is invalid.
    bool ensure_writable_block(
        int slot_id,
        size_t logical_blk_idx,
        uint32_t& out_block_id,
        bool& out_did_cow)
    {
        out_block_id = kInvalidBlockId;
        out_did_cow = false;
        auto it = active_slots_.find(slot_id);
        if (it == active_slots_.end() || logical_blk_idx >= it->second.block_ids.size()) {
            return false;
        }
        const uint32_t cur_id = it->second.block_ids[logical_blk_idx];
        if (cur_id >= blocks_.size() || !blocks_[cur_id].alive) {
            return false;
        }
        if (blocks_[cur_id].refcount <= 1u && !blocks_[cur_id].read_only) {
            out_block_id = cur_id;
            return true;
        }

        // Snapshot metadata & payload BEFORE alloc_block() potentially reallocates blocks_!
        const uint32_t parent_id = blocks_[cur_id].parent_block_id;
        const uint32_t lidx      = blocks_[cur_id].logical_blk_idx;
        const uint32_t tcnt      = blocks_[cur_id].token_count;
        const BlockHash128 h     = blocks_[cur_id].hash;
        std::vector<uint8_t> payload_copy = blocks_[cur_id].payload;

        const uint32_t new_id = alloc_block(parent_id, lidx, tcnt, h, slot_id);
        blocks_[new_id].refcount  = 1u;
        blocks_[new_id].read_only = false;
        blocks_[new_id].payload   = std::move(payload_copy);

        // Detach slot from the shared trie node so future lookups never alias mutated bytes.
        if (logical_blk_idx < it->second.node_ids.size()) {
            const uint32_t nd_id = it->second.node_ids[logical_blk_idx];
            if (nd_id != kInvalidBlockId && nd_id < nodes_.size() && nodes_[nd_id].block_id == cur_id) {
                // Erase trie ownership from this slot onward (tail blocks split on demand too).
                for (size_t k = logical_blk_idx; k < it->second.node_ids.size(); ++k) {
                    it->second.node_ids[k] = kInvalidBlockId;
                }
            }
        }
        it->second.block_ids[logical_blk_idx] = new_id;
        decrement_block_ref(cur_id);
        ++cow_splits_;
        out_block_id = new_id;
        out_did_cow = true;
        return true;
    }

    // Read-only view of block payload bytes (shared blocks stay read-only across all slots).
    const std::vector<uint8_t>* read_block_payload(int slot_id, size_t logical_blk_idx) const noexcept {
        auto it = active_slots_.find(slot_id);
        if (it == active_slots_.end() || logical_blk_idx >= it->second.block_ids.size()) return nullptr;
        const uint32_t bid = it->second.block_ids[logical_blk_idx];
        if (bid >= blocks_.size() || !blocks_[bid].alive) return nullptr;
        return &blocks_[bid].payload;
    }

    // Populate initial payload bytes on a freshly computed block (even if shared with
    // siblings during initial root prefill, before diverging writes begin).
    bool seed_block_payload(uint32_t block_id, const void* data, size_t bytes) {
        if (block_id >= blocks_.size() || !blocks_[block_id].alive) return false;
        blocks_[block_id].payload.resize(bytes);
        if (bytes > 0u && data) {
            std::memcpy(blocks_[block_id].payload.data(), data, bytes);
        }
        return true;
    }

    // CoW-safe write into a slot's logical block: automatically splits if shared!
    bool write_block_bytes(
        int slot_id,
        size_t logical_blk_idx,
        size_t offset,
        const void* data,
        size_t len,
        bool* out_did_cow = nullptr)
    {
        if (len > 0u && !data) return false;
        uint32_t bid = kInvalidBlockId;
        bool did_cow = false;
        if (!ensure_writable_block(slot_id, logical_blk_idx, bid, did_cow)) return false;
        if (out_did_cow) *out_did_cow = did_cow;
        auto& buf = blocks_[bid].payload;
        if (offset + len > buf.size()) buf.resize(offset + len, 0u);
        if (len > 0u) std::memcpy(buf.data() + offset, data, len);
        return true;
    }

    // Refcount-safe idempotent slot release (supports out-of-order completion/cancel).
    void release_slot(int slot_id) noexcept {
        auto it = active_slots_.find(slot_id);
        if (it == active_slots_.end()) return;
        for (uint32_t bid : it->second.block_ids) {
            decrement_block_ref(bid);
        }
        active_slots_.erase(it);
        if (active_slots_.empty()) {
            // Reclaim trie metadata cleanly once all slots are released (0 leaks!).
            nodes_.clear();
            blocks_.clear();
            free_block_ids_.clear();
            live_blocks_ = 0;
        }
    }

    // Structural invariant checker (used in tests/debug audits).
    bool check_invariants() const noexcept {
        std::unordered_map<uint32_t, uint32_t> expected_refs;
        for (const auto& kv : active_slots_) {
            for (uint32_t bid : kv.second.block_ids) {
                if (bid >= blocks_.size() || !blocks_[bid].alive) return false;
                expected_refs[bid] += 1u;
            }
        }
        size_t counted_live = 0;
        for (uint32_t i = 0; i < blocks_.size(); ++i) {
            const auto& b = blocks_[i];
            if (!b.alive) continue;
            ++counted_live;
            if (b.refcount == 0u) return false;
            auto it = expected_refs.find(i);
            if (it == expected_refs.end() || it->second != b.refcount) return false;
        }
        if (counted_live != live_blocks_) return false;
        return true;
    }

private:
    struct TrieNode {
        uint32_t block_id  = kInvalidBlockId;
        uint32_t block_gen = 0;
        std::vector<int64_t> tokens; // exact block tokens for collision-free verification
        std::unordered_map<BlockHash128, std::vector<uint32_t>, BlockHash128Hasher> children;
        std::vector<size_t> batch_members; // transient per build_and_plan()
    };

    struct ActiveSlotEntry {
        int slot_id = -1;
        std::vector<uint32_t> block_ids;
        std::vector<uint32_t> node_ids;
    };

    size_t block_size_ = kDefaultBlockSize;
    std::vector<CowBlock> blocks_;
    std::vector<uint32_t> free_block_ids_;
    std::vector<TrieNode> nodes_;
    std::unordered_map<int, ActiveSlotEntry> active_slots_;
    size_t live_blocks_ = 0;

    uint64_t plans_built_             = 0;
    uint64_t shared_tokens_saved_     = 0;
    uint64_t prefill_tokens_executed_ = 0;
    uint64_t cow_splits_              = 0;
    uint64_t blocks_allocated_        = 0;
    uint64_t blocks_freed_            = 0;

    uint32_t alloc_block(
        uint32_t parent_id,
        uint32_t logical_blk_idx,
        uint32_t token_count,
        const BlockHash128& hash,
        int32_t owner_slot)
    {
        uint32_t bid = kInvalidBlockId;
        if (!free_block_ids_.empty()) {
            bid = free_block_ids_.back();
            free_block_ids_.pop_back();
        } else {
            bid = static_cast<uint32_t>(blocks_.size());
            blocks_.emplace_back();
        }
        CowBlock& b = blocks_[bid];
        b.block_id        = bid;
        b.parent_block_id = parent_id;
        b.logical_blk_idx = logical_blk_idx;
        b.token_count     = token_count;
        b.hash            = hash;
        b.refcount        = 0u;
        b.generation      += 1u;
        b.read_only       = false;
        b.owner_slot      = owner_slot;
        b.alive           = true;
        b.payload.clear();
        ++live_blocks_;
        ++blocks_allocated_;
        return bid;
    }

    void decrement_block_ref(uint32_t bid) noexcept {
        if (bid >= blocks_.size() || !blocks_[bid].alive) return;
        CowBlock& b = blocks_[bid];
        if (b.refcount > 0u) --b.refcount;
        if (b.refcount == 0u) {
            b.alive = false;
            b.owner_slot = -1;
            b.read_only = false;
            b.payload.clear();
            b.payload.shrink_to_fit();
            --live_blocks_;
            ++blocks_freed_;
            free_block_ids_.push_back(bid);
        }
    }

    uint32_t find_or_create_child(
        uint32_t parent_node,
        uint32_t parent_blk,
        uint32_t logical_blk_idx,
        const BlockHash128& hash,
        const int64_t* toks,
        size_t count,
        int32_t owner_slot)
    {
        auto& ch_map = nodes_[parent_node].children;
        auto it = ch_map.find(hash);
        if (it != ch_map.end()) {
            auto& cvec = it->second;
            size_t write = 0;
            uint32_t matched = kInvalidBlockId;
            for (size_t i = 0; i < cvec.size(); ++i) {
                const uint32_t cand = cvec[i];
                const TrieNode& cnd = nodes_[cand];
                const bool still_valid =
                    (cnd.block_id < blocks_.size()) &&
                    blocks_[cnd.block_id].alive &&
                    (blocks_[cnd.block_id].generation == cnd.block_gen);
                if (!still_valid) continue;
                cvec[write++] = cand;
                if (matched == kInvalidBlockId &&
                    cnd.tokens.size() == count &&
                    std::memcmp(cnd.tokens.data(), toks, count * sizeof(int64_t)) == 0) {
                    matched = cand;
                }
            }
            cvec.resize(write);
            if (matched != kInvalidBlockId) return matched;
        }
        const uint32_t bid = alloc_block(
            parent_blk, logical_blk_idx, static_cast<uint32_t>(count), hash, owner_slot);
        const uint32_t new_node = static_cast<uint32_t>(nodes_.size());
        TrieNode nd{};
        nd.block_id  = bid;
        nd.block_gen = blocks_[bid].generation;
        nd.tokens.assign(toks, toks + count);
        nodes_.push_back(std::move(nd));
        nodes_[parent_node].children[hash].push_back(new_node);
        return new_node;
    }

    std::vector<uint32_t> active_batch_children(uint32_t node_id) const {
        std::vector<uint32_t> out;
        for (const auto& kv : nodes_[node_id].children) {
            for (uint32_t cid : kv.second) {
                if (!nodes_[cid].batch_members.empty()) {
                    out.push_back(cid);
                }
            }
        }
        return out;
    }
};

} // namespace batch_cow
} // namespace nemochonk
} // namespace hf
