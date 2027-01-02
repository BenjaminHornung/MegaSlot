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
#include <array>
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

// ============================================================================
// WAVE-145-B / N96-H41A: Guarded CoW-under-Interleave 4-State FSM (256-tok blocks)
//
// WHY: the static B=2..4 planner above (process_prefill_batch_cow) is vetoed whenever
// NEFON_B4_PREFILL_INTERLEAVE / SUPERBATCH is on -- a plan owns whole ranges and cannot
// resume a partially filled slot -- so interleaved cohorts never shared one block
// (Watchdog #56: live_blocks = 0 despite 59.13M reused prefix tokens). Deleting that veto
// naively is NOT an option: the fork would copy from a representative whose live GDP-H3
// recurrent state sits at a different position than the fork point (RAW / UAF / TVD != 0).
//
// The FSM keeps the EXACT 256-token physical block granularity (a global 64-tok decode
// page table is KILL: -0.496 MiB but +2..40% gather indirection) and only lets a follower
// attach to a block that is SEALED_RO / SHARED, from a source slot that is STILL
// PREFILLING and whose prefill cursor sits EXACTLY on the attach boundary: the live
// GDP-H3 state of a slot is at its cursor and NemoChonkEngine::copy_slot_prefix_from
// copies that live state, so an exact-cursor fork is bit-identical to an independent
// prefill (0 TVD). Everything else falls back cleanly to independent prefill.
//
// States (per physical 256-tok prefix block):
//   OWNER_PREFILLING -> SEALED_RO -> SHARED -> COW_SPLIT -> FREED
//   OWNER_PREFILLING -> FREED                          (owner cancelled mid-block)
//   SEALED_RO / SHARED / COW_SPLIT -> FREED            (last ref AND no in-flight reader)
//
// Invariants (every transition; checked by check_invariants() and the W145-B CPU test):
//   I1 a follower attaches ONLY to SEALED_RO / SHARED blocks, NEVER to OWNER_PREFILLING
//      (0 RAW). A hash-matching block that is still being prefilled is counted as raw_blocked
//      and the follower either waits for the sealed boundary (next tick) or prefills the
//      unsealed tail independently.
//   I2 OWNER_PREFILLING -> SEALED_RO only once the owner's cursor covers the FULL block and
//      the block lies below seal_limit (the W124 aligned() boundary that excludes the V4 tail),
//      after the contiguous chain hash + exact token compare + LoRA/effort compat key match.
//   I3 any mutation by a sharer (refcount > 1) forks: SHARED -> COW_SPLIT, old refcount--,
//      and the old block is freed only at refcount == 0 AND readers == 0 (0 UAF / 0 leak).
//   I4 owner cancellation releases its OWNER_PREFILLING blocks only; sealed shared ancestors
//      and every other sharer are untouched.
//   I5 strictly CONTIGUOUS prefix: the chain hash starts at position 0, so a block whose tokens
//      recur at a non-prefix position can never match (no 0-RoPE non-prefix dedup: the 4
//      preceding GDP-H3 layers drift).
//
// Runner-thread only (owned by HeteroStreamBatchRunner exactly like BatchCowPrefixTree).
// ============================================================================

inline constexpr int kMaxFsmSlots = 16; // slot ids must lie in [0, kMaxFsmSlots)

enum class GuardedState : uint8_t {
    FREED            = 0,
    OWNER_PREFILLING = 1,
    SEALED_RO        = 2,
    SHARED           = 3,
    COW_SPLIT        = 4,
};

inline constexpr const char* guarded_state_name(GuardedState s) noexcept {
    switch (s) {
        case GuardedState::FREED:            return "FREED";
        case GuardedState::OWNER_PREFILLING: return "OWNER_PREFILLING";
        case GuardedState::SEALED_RO:        return "SEALED_RO";
        case GuardedState::SHARED:           return "SHARED";
        case GuardedState::COW_SPLIT:        return "COW_SPLIT";
    }
    return "?";
}

struct GuardedBlock {
    uint32_t    id          = kInvalidBlockId;
    uint32_t    generation  = 0;                // bumped on every (re)allocation: ABA guard
    GuardedState state      = GuardedState::FREED;
    uint32_t    refcount    = 0;                // registered slots holding this block
    uint32_t    readers     = 0;                // in-flight copy_slot_prefix_from readers
    int32_t     owner_slot  = -1;
    uint32_t    parent      = kInvalidBlockId;  // hint only (never dereferenced for liveness)
    uint32_t    depth       = 0;                // logical 256-tok block index from position 0
    BlockHash128 hash{};                        // CONTIGUOUS chain hash from position 0
    uint64_t    compat_key  = 0;                // LoRA / effort / V4-skip compatibility class
    std::vector<uint8_t> payload;               // optional test backing (0 B in the live server)
};

struct AttachCandidate {
    bool     ok                = false;
    int      src_slot          = -1;
    size_t   blocks            = 0;
    size_t   tokens            = 0;    // == blocks * block_size (always 256-aligned)
    uint64_t src_chain_version = 0;    // ABA guard for attach() / begin_read()
};

struct GuardedFsmStats {
    bool     enabled                = false;
    uint64_t blocks_sealed          = 0;
    uint64_t blocks_shared           = 0;
    uint64_t cow_splits              = 0;
    uint64_t raw_blocked             = 0;
    uint64_t tokens_saved            = 0;
    uint64_t attaches                = 0;
    uint64_t uaf_blocked             = 0;
    uint64_t cancelled_unsealed      = 0;
    uint64_t blocks_allocated        = 0;
    uint64_t blocks_freed            = 0;
    size_t   live_blocks             = 0;
    size_t   live_slots              = 0;
    size_t   total_refcount          = 0;
};

class GuardedCowInterleaveFsm {
public:
    explicit GuardedCowInterleaveFsm(size_t block_size = kDefaultBlockSize) noexcept
        : block_size_(std::max<size_t>(1u, block_size)) {}

    // Drop every slot/block (server stop / gate preempt). Cumulative counters persist.
    void clear() noexcept {
        for (auto& s : slots_) s = SlotState{};
        blocks_.clear();
        free_ids_.clear();
        live_blocks_ = 0;
    }

    size_t block_size() const noexcept { return block_size_; }
    bool   registered(int slot) const noexcept {
        return slot >= 0 && slot < kMaxFsmSlots && slots_[static_cast<size_t>(slot)].registered;
    }
    size_t slot_cursor(int slot) const noexcept {
        return registered(slot) ? slots_[static_cast<size_t>(slot)].cursor : 0u;
    }
    const std::vector<uint32_t>* slot_chain(int slot) const noexcept {
        return registered(slot) ? &slots_[static_cast<size_t>(slot)].chain : nullptr;
    }
    // Generation-checked access: nullptr whenever (id, gen) is stale (0 UAF by construction).
    const GuardedBlock* block(uint32_t id, uint32_t gen) const noexcept {
        return alive(id, gen) ? &blocks_[id] : nullptr;
    }
    const GuardedBlock* chain_block(int slot, size_t idx) const noexcept {
        if (!registered(slot)) return nullptr;
        const SlotState& s = slots_[static_cast<size_t>(slot)];
        if (idx >= s.chain.size()) return nullptr;
        return block(s.chain[idx], s.chain_gen[idx]);
    }

    // ---- (1) registration: once per slot lifetime, BEFORE its first prefill slice ----------
    // `n` prompt tokens; `seal_limit` = max position that may ever be sealed (W124 aligned()).
    // Re-registering a live slot releases the previous chain first (slot reuse is leak-free).
    bool register_slot(int slot, const int64_t* toks, size_t n, uint64_t compat_key, size_t seal_limit) {
        if (slot < 0 || slot >= kMaxFsmSlots || (!toks && n > 0u)) return false;
        SlotState& s = slots_[static_cast<size_t>(slot)];
        if (s.registered) release_slot(slot);
        const size_t n_full = std::min(n, seal_limit) / block_size_;
        s.tokens.assign(toks, toks + n);
        s.hashes.assign(n_full, BlockHash128{});
        BlockHash128 h{};
        for (size_t k = 0; k < n_full; ++k) {
            h = hash_token_block(h, toks + k * block_size_, block_size_);
            s.hashes[k] = h;
        }
        s.registered    = true;
        s.decoding      = false;
        s.compat_key    = compat_key;
        s.total         = n;
        s.seal_limit    = seal_limit;
        s.cursor        = 0u;
        s.sealed        = 0u;
        s.chain_version = ++version_counter_;
        return true;
    }

    // ---- (2) owner progress hooks, wrapped around EVERY backend prefill slice ---------------
    // [start, end) is the slice the backend is about to run for this slot.
    void on_slice_begin(int slot, size_t start, size_t end) noexcept {
        if (!registered(slot)) return;
        SlotState& s = slots_[static_cast<size_t>(slot)];
        const size_t lim  = std::min(end, s.seal_limit);
        const size_t last = (lim + block_size_ - 1u) / block_size_; // exclusive block index
        for (size_t k = s.chain.size(); k < last && k < s.hashes.size(); ++k) {
            const uint32_t parent = (k > 0u) ? s.chain[k - 1u] : kInvalidBlockId;
            const uint32_t id = alloc_block(parent, static_cast<uint32_t>(k), s.hashes[k],
                                            s.compat_key, slot);
            blocks_[id].state    = GuardedState::OWNER_PREFILLING;
            blocks_[id].refcount = 1u;
            s.chain.push_back(id);
            s.chain_gen.push_back(blocks_[id].generation);
        }
        (void)start;
    }

    // The backend finished [.., cursor) for this slot: seal every FULLY covered block.
    // Returns the number of blocks that transitioned OWNER_PREFILLING -> SEALED_RO.
    size_t on_slice_end(int slot, size_t cursor) noexcept {
        if (!registered(slot)) return 0u;
        SlotState& s = slots_[static_cast<size_t>(slot)];
        s.cursor = std::min(cursor, s.total);
        const size_t upto = std::min(std::min(s.cursor, s.seal_limit) / block_size_, s.chain.size());
        size_t newly = 0u;
        for (size_t k = s.sealed; k < upto; ++k) {
            GuardedBlock& b = blocks_[s.chain[k]];
            if (b.state == GuardedState::OWNER_PREFILLING) {
                if (b.hash != s.hashes[k]) break; // impossible: chain integrity
                b.state = GuardedState::SEALED_RO; // I2
                ++blocks_sealed_;
                ++newly;
            }
            s.sealed = k + 1u;
        }
        return newly;
    }

    // The slice was cancelled / threw mid-way: drop every unsealed block of this slot (I4).
    // Sealed ancestors (and every other sharer) are untouched.
    void on_slice_abort(int slot) noexcept {
        if (!registered(slot)) return;
        SlotState& s = slots_[static_cast<size_t>(slot)];
        for (size_t k = s.chain.size(); k-- > s.sealed;) {
            const uint32_t id = s.chain[k];
            if (alive(id, s.chain_gen[k]) && blocks_[id].state == GuardedState::OWNER_PREFILLING &&
                blocks_[id].owner_slot == slot) {
                blocks_[id].refcount = 0u;
                ++cancelled_unsealed_;
                free_block(id); // OWNER_PREFILLING blocks can never have readers (I1)
            }
        }
        s.chain.resize(s.sealed);
        s.chain_gen.resize(s.sealed);
        s.chain_version = ++version_counter_;
    }

    // Prefill finished: the slot's live GDP-H3 state starts advancing with decode, so it is
    // no longer an attach SOURCE (its blocks stay alive as shared ancestors until release).
    void on_prefill_complete(int slot) noexcept {
        if (registered(slot)) slots_[static_cast<size_t>(slot)].decoding = true;
    }

    // ---- (3) follower query: longest sealed chain from another STILL-PREFILLING slot ---------
    // that (a) matches this slot's contiguous prefix (hash + exact tokens + compat key),
    // (b) ends EXACTLY at the source's prefill cursor (live GDP-H3 state consistency), and
    // (c) lies within [min_tokens, max_tokens] (max = this slot's aligned() boundary).
    AttachCandidate find_attachable_prefix(int slot, size_t min_tokens, size_t max_tokens) noexcept {
        AttachCandidate best{};
        if (!registered(slot)) return best;
        const SlotState& s = slots_[static_cast<size_t>(slot)];
        bool blocked_seen = false;
        for (int t = 0; t < kMaxFsmSlots; ++t) {
            if (t == slot) continue;
            const SlotState& o = slots_[static_cast<size_t>(t)];
            if (!o.registered || o.decoding || o.compat_key != s.compat_key) continue;
            size_t L = 0u;
            while (L < o.sealed && L < s.hashes.size() &&
                   block_matches(o.chain[L], o.chain_gen[L], s.hashes[L], s.compat_key) &&
                   tokens_equal(o.tokens, s.tokens, L)) {
                ++L;
            }
            // I1: a hash/token-matching block that is still OWNER_PREFILLING is the RAW hazard.
            if (L < o.chain.size() && L < s.hashes.size() && L >= o.sealed) {
                const GuardedBlock* b = block(o.chain[L], o.chain_gen[L]);
                if (b && b->state == GuardedState::OWNER_PREFILLING &&
                    block_matches(o.chain[L], o.chain_gen[L], s.hashes[L], s.compat_key) &&
                    tokens_equal(o.tokens, s.tokens, L)) {
                    blocked_seen = true;
                }
            }
            if (L >= 1u && L * block_size_ == o.cursor && L * block_size_ >= min_tokens &&
                L * block_size_ <= max_tokens && L > best.blocks) {
                best = AttachCandidate{true, t, L, L * block_size_, o.chain_version};
            }
        }
        if (blocked_seen) ++raw_blocked_;
        return best;
    }

    // ---- (4) attach: re-validates the candidate (TOCTOU / ABA safe), refcount++ on every
    // chain block, SEALED_RO -> SHARED, and installs the chain as the follower's sealed prefix.
    // `already_restored` = tokens the follower already has from the slot cache (not counted as saved).
    bool attach(int slot, const AttachCandidate& c, size_t already_restored = 0u) noexcept {
        if (!registered(slot) || !c.ok || c.src_slot < 0 || c.src_slot >= kMaxFsmSlots ||
            c.src_slot == slot || c.blocks == 0u) {
            return false;
        }
        SlotState& s = slots_[static_cast<size_t>(slot)];
        const SlotState& o = slots_[static_cast<size_t>(c.src_slot)];
        if (!s.chain.empty() || !o.registered || o.decoding ||
            o.chain_version != c.src_chain_version || c.blocks > o.sealed ||
            c.blocks * block_size_ != o.cursor || o.compat_key != s.compat_key) {
            ++uaf_blocked_;
            return false;
        }
        for (size_t k = 0u; k < c.blocks; ++k) {
            if (!block_matches(o.chain[k], o.chain_gen[k], s.hashes[k], s.compat_key) ||
                !tokens_equal(o.tokens, s.tokens, k)) {
                ++uaf_blocked_;
                return false;
            }
        }
        for (size_t k = 0u; k < c.blocks; ++k) {
            GuardedBlock& b = blocks_[o.chain[k]];
            if (b.state == GuardedState::SEALED_RO) {
                b.state = GuardedState::SHARED;
                ++blocks_shared_;
            }
            ++b.refcount;
        }
        s.chain.assign(o.chain.begin(), o.chain.begin() + static_cast<std::ptrdiff_t>(c.blocks));
        s.chain_gen.assign(o.chain_gen.begin(), o.chain_gen.begin() + static_cast<std::ptrdiff_t>(c.blocks));
        s.sealed = c.blocks;
        s.cursor = c.tokens;
        s.chain_version = ++version_counter_;
        ++attaches_;
        tokens_saved_ += c.tokens - std::min(already_restored, c.tokens);
        return true;
    }

    // ---- in-flight interleave reader guard (UAF protection across a mid-copy cancel) ---------
    // begin_read() re-validates exactly like attach() and pins every chain block with readers++.
    // end_read() un-pins; a block whose last reference was released meanwhile is freed HERE,
    // never while a reader is in flight (I3).
    bool begin_read(int slot, const AttachCandidate& c) noexcept {
        if (!registered(slot) || !c.ok || c.src_slot < 0 || c.src_slot >= kMaxFsmSlots ||
            c.src_slot == slot || c.blocks == 0u) {
            return false;
        }
        const SlotState& s = slots_[static_cast<size_t>(slot)];
        const SlotState& o = slots_[static_cast<size_t>(c.src_slot)];
        if (!s.chain.empty() || s.read_src >= 0 || !o.registered || o.decoding ||
            o.chain_version != c.src_chain_version || c.blocks > o.sealed ||
            c.blocks * block_size_ != o.cursor || o.compat_key != s.compat_key) {
            ++uaf_blocked_;
            return false;
        }
        for (size_t k = 0u; k < c.blocks; ++k) {
            if (!block_matches(o.chain[k], o.chain_gen[k], s.hashes[k], s.compat_key) ||
                !tokens_equal(o.tokens, s.tokens, k)) {
                ++uaf_blocked_;
                return false;
            }
        }
        SlotState& w = slots_[static_cast<size_t>(slot)];
        w.read_blocks.assign(o.chain.begin(), o.chain.begin() + static_cast<std::ptrdiff_t>(c.blocks));
        w.read_gens.assign(o.chain_gen.begin(), o.chain_gen.begin() + static_cast<std::ptrdiff_t>(c.blocks));
        w.read_src = c.src_slot;
        w.read_len = c.blocks;
        for (uint32_t id : w.read_blocks) ++blocks_[id].readers;
        return true;
    }

    void end_read(int slot) noexcept {
        if (!registered(slot)) return;
        SlotState& s = slots_[static_cast<size_t>(slot)];
        if (s.read_src < 0) return;
        for (size_t k = 0u; k < s.read_blocks.size(); ++k) {
            const uint32_t id = s.read_blocks[k];
            if (!alive(id, s.read_gens[k])) continue; // impossible while pinned
            GuardedBlock& b = blocks_[id];
            if (b.readers > 0u) --b.readers;
            if (b.refcount == 0u && b.readers == 0u) free_block(id); // deferred free (I3)
        }
        s.read_blocks.clear();
        s.read_blocks.shrink_to_fit();
        s.read_gens.clear();
        s.read_gens.shrink_to_fit();
        s.read_src = -1;
        s.read_len = 0u;
    }

    // ---- (5) CoW: a sharer mutates its logical block k ---------------------------------------
    // SHARED -> COW_SPLIT on the old block (refcount--, freed iff refcount == 0 && readers == 0);
    // the sharer receives an exclusive SEALED_RO copy. Exclusive / unsealed blocks are returned
    // as-is (nothing to split). Returns false when the request is invalid.
    bool cow_split(int slot, size_t logical_blk_idx, uint32_t* out_new_id = nullptr) {
        if (!registered(slot)) return false;
        SlotState& s = slots_[static_cast<size_t>(slot)];
        if (logical_blk_idx >= s.chain.size()) return false;
        const uint32_t cur = s.chain[logical_blk_idx];
        if (!alive(cur, s.chain_gen[logical_blk_idx])) return false;
        GuardedBlock& b = blocks_[cur];
        if (b.state == GuardedState::OWNER_PREFILLING) return false;
        if (b.refcount <= 1u) {
            if (out_new_id) *out_new_id = cur;
            return true; // already exclusive
        }
        // Snapshot BEFORE alloc_block() may reallocate blocks_.
        const uint32_t parent = b.parent;
        const uint32_t depth  = b.depth;
        const BlockHash128 h  = b.hash;
        const uint64_t compat = b.compat_key;
        std::vector<uint8_t> payload = b.payload;
        const uint32_t nid = alloc_block(parent, depth, h, compat, slot);
        GuardedBlock& nb = blocks_[nid];
        nb.state    = GuardedState::SEALED_RO;
        nb.refcount = 1u;
        nb.payload  = std::move(payload);
        blocks_[cur].state = GuardedState::COW_SPLIT;
        dec_ref_and_maybe_free(cur);
        s.chain[logical_blk_idx]     = nid;
        s.chain_gen[logical_blk_idx] = blocks_[nid].generation;
        s.chain_version = ++version_counter_;
        ++cow_splits_;
        if (out_new_id) *out_new_id = nid;
        return true;
    }

    // CoW-safe payload write (test / audit backing bytes; the live server keeps payloads empty).
    bool write_block_payload(int slot, size_t logical_blk_idx, const void* data, size_t len) {
        uint32_t id = kInvalidBlockId;
        if (!cow_split(slot, logical_blk_idx, &id)) return false;
        if (!alive_id(id)) return false;
        auto& buf = blocks_[id].payload;
        if (len > 0u && !data) return false;
        buf.resize(len);
        if (len > 0u) std::memcpy(buf.data(), data, len);
        return true;
    }
    const std::vector<uint8_t>* block_payload(int slot, size_t logical_blk_idx) const noexcept {
        const GuardedBlock* b = chain_block(slot, logical_blk_idx);
        return b ? &b->payload : nullptr;
    }

    // ---- (6) release / cancel (idempotent, supports out-of-order completion) -----------------
    void release_slot(int slot) noexcept {
        if (slot < 0 || slot >= kMaxFsmSlots) return;
        SlotState& s = slots_[static_cast<size_t>(slot)];
        if (s.read_src >= 0) end_read(slot); // a finalized slot can never be mid-copy
        if (!s.registered) return;
        for (size_t k = 0u; k < s.chain.size(); ++k) {
            const uint32_t id = s.chain[k];
            if (!alive(id, s.chain_gen[k])) continue;
            GuardedBlock& b = blocks_[id];
            if (b.state == GuardedState::OWNER_PREFILLING && b.owner_slot == slot) {
                b.refcount = 0u;
                ++cancelled_unsealed_;
                free_block(id); // I4: unsealed only
                continue;
            }
            dec_ref_and_maybe_free(id);
        }
        s = SlotState{};
        ++version_counter_;
    }

    // ---- structural invariant checker (tests / debug audits) -----------------------------------
    bool check_invariants() const noexcept {
        std::vector<uint32_t> expect(blocks_.size(), 0u);
        for (int slot = 0; slot < kMaxFsmSlots; ++slot) {
            const SlotState& s = slots_[static_cast<size_t>(slot)];
            if (!s.registered) {
                if (!s.chain.empty() || s.sealed != 0u || s.read_src >= 0) return false;
                continue;
            }
            if (s.sealed > s.chain.size() || s.cursor > s.total) return false;
            if (s.chain.size() != s.chain_gen.size()) return false;
            for (size_t k = 0u; k < s.chain.size(); ++k) {
                const uint32_t id = s.chain[k];
                if (!alive(id, s.chain_gen[k])) return false;
                ++expect[id];
                const GuardedState st = blocks_[id].state;
                if (k < s.sealed) {
                    if (st != GuardedState::SEALED_RO && st != GuardedState::SHARED &&
                        st != GuardedState::COW_SPLIT) return false;
                    if (k < s.hashes.size() && blocks_[id].hash != s.hashes[k]) return false;
                } else {
                    if (st != GuardedState::OWNER_PREFILLING || blocks_[id].owner_slot != slot) return false;
                }
            }
            for (uint32_t id : s.read_blocks) {
                if (id < expect.size()) ++expect[id]; // a pinned block must stay alive
            }
        }
        size_t live = 0u;
        for (uint32_t id = 0u; id < blocks_.size(); ++id) {
            const GuardedBlock& b = blocks_[id];
            if (b.state == GuardedState::FREED) {
                if (b.refcount != 0u || b.readers != 0u) return false;
                continue;
            }
            ++live;
            if (b.refcount == 0u && b.readers == 0u) return false; // leaked dead block
            if (b.refcount + b.readers < expect[id]) return false;  // under-counted references
            // A dying-pinned block (last ref released while a reader is in flight) keeps its sealed
            // state with refcount 0 until end_read() frees it (I3 deferred free).
            if (b.refcount == 0u && b.state != GuardedState::SEALED_RO && b.state != GuardedState::COW_SPLIT) return false;
            if (b.state == GuardedState::SHARED && b.refcount < 2u) return false;
            if (b.state == GuardedState::SEALED_RO && b.refcount > 1u) return false;
            if (b.state == GuardedState::OWNER_PREFILLING &&
                (b.refcount != 1u || b.readers != 0u || b.owner_slot < 0 ||
                 !slots_[static_cast<size_t>(b.owner_slot)].registered)) return false;
        }
        return live == live_blocks_;
    }

    GuardedFsmStats stats(bool enabled = true) const noexcept {
        GuardedFsmStats st{};
        st.enabled                = enabled;
        st.blocks_sealed          = blocks_sealed_;
        st.blocks_shared          = blocks_shared_;
        st.cow_splits             = cow_splits_;
        st.raw_blocked            = raw_blocked_;
        st.tokens_saved           = tokens_saved_;
        st.attaches               = attaches_;
        st.uaf_blocked            = uaf_blocked_;
        st.cancelled_unsealed     = cancelled_unsealed_;
        st.blocks_allocated       = blocks_allocated_;
        st.blocks_freed           = blocks_freed_;
        st.live_blocks            = live_blocks_;
        st.live_slots             = live_slots();
        st.total_refcount         = total_refcount();
        return st;
    }

    size_t live_blocks() const noexcept { return live_blocks_; }
    size_t live_slots() const noexcept {
        size_t n = 0u;
        for (const auto& s : slots_) n += s.registered ? 1u : 0u;
        return n;
    }
    size_t total_refcount() const noexcept {
        size_t total = 0u;
        for (const auto& b : blocks_) total += (b.state != GuardedState::FREED) ? b.refcount : 0u;
        return total;
    }

private:
    struct SlotState {
        bool     registered    = false;
        bool     decoding      = false;   // prefill complete: excluded as an attach SOURCE
        uint64_t compat_key    = 0;
        uint64_t chain_version = 0;       // global monotonic version of this slot's chain
        size_t   total         = 0;
        size_t   seal_limit    = 0;
        size_t   cursor        = 0;
        size_t   sealed        = 0;       // chain[:sealed] are SEALED_RO / SHARED / COW_SPLIT
        std::vector<int64_t>      tokens;     // exact prompt copy (collision-free verification)
        std::vector<BlockHash128> hashes;     // contiguous chain hash per full block
        std::vector<uint32_t>     chain;      // block ids by logical block index
        std::vector<uint32_t>     chain_gen;  // generation at attach / creation (ABA guard)
        // in-flight read region owned by this (follower) slot
        int                  read_src = -1;
        size_t               read_len = 0;
        std::vector<uint32_t> read_blocks;
        std::vector<uint32_t> read_gens;
    };

    size_t block_size_ = kDefaultBlockSize;
    std::vector<GuardedBlock> blocks_;
    std::vector<uint32_t>     free_ids_;
    std::array<SlotState, kMaxFsmSlots> slots_{};
    size_t   live_blocks_ = 0;
    uint64_t version_counter_ = 0;

    uint64_t blocks_sealed_      = 0;
    uint64_t blocks_shared_      = 0;
    uint64_t cow_splits_         = 0;
    uint64_t raw_blocked_        = 0;
    uint64_t tokens_saved_       = 0;
    uint64_t attaches_           = 0;
    uint64_t uaf_blocked_        = 0;
    uint64_t cancelled_unsealed_ = 0;
    uint64_t blocks_allocated_   = 0;
    uint64_t blocks_freed_       = 0;

    bool alive_id(uint32_t id) const noexcept {
        return id < blocks_.size() && blocks_[id].state != GuardedState::FREED;
    }
    bool alive(uint32_t id, uint32_t gen) const noexcept {
        return id < blocks_.size() && blocks_[id].state != GuardedState::FREED &&
               blocks_[id].generation == gen;
    }
    bool block_matches(uint32_t id, uint32_t gen, const BlockHash128& h, uint64_t compat) const noexcept {
        return alive(id, gen) && blocks_[id].hash == h && blocks_[id].compat_key == compat;
    }
    bool tokens_equal(const std::vector<int64_t>& a, const std::vector<int64_t>& b, size_t k) const noexcept {
        const size_t off = k * block_size_;
        if (off + block_size_ > a.size() || off + block_size_ > b.size()) return false;
        return std::memcmp(a.data() + off, b.data() + off, block_size_ * sizeof(int64_t)) == 0;
    }

    uint32_t alloc_block(uint32_t parent, uint32_t depth, const BlockHash128& h, uint64_t compat,
                         int32_t owner) {
        uint32_t bid = kInvalidBlockId;
        if (!free_ids_.empty()) {
            bid = free_ids_.back();
            free_ids_.pop_back();
        } else {
            bid = static_cast<uint32_t>(blocks_.size());
            blocks_.emplace_back();
        }
        GuardedBlock& b = blocks_[bid];
        b.id           = bid;
        b.generation  += 1u;
        b.state        = GuardedState::FREED;
        b.refcount     = 0u;
        b.readers      = 0u;
        b.owner_slot   = owner;
        b.parent       = parent;
        b.depth        = depth;
        b.hash         = h;
        b.compat_key   = compat;
        b.payload.clear();
        b.payload.shrink_to_fit();
        ++live_blocks_;
        ++blocks_allocated_;
        return bid;
    }

    void free_block(uint32_t id) noexcept {
        GuardedBlock& b = blocks_[id];
        b.state      = GuardedState::FREED;
        b.refcount   = 0u;
        b.readers    = 0u;
        b.owner_slot = -1;
        b.payload.clear();
        b.payload.shrink_to_fit();
        --live_blocks_;
        ++blocks_freed_;
        free_ids_.push_back(id);
    }

    void dec_ref_and_maybe_free(uint32_t id) noexcept {
        GuardedBlock& b = blocks_[id];
        if (b.refcount > 0u) --b.refcount;
        if (b.state == GuardedState::SHARED && b.refcount == 1u) b.state = GuardedState::SEALED_RO;
        if (b.refcount == 0u && b.readers == 0u) free_block(id);
    }
};

} // namespace batch_cow
} // namespace nemochonk
} // namespace hf
