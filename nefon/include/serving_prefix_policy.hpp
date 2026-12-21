#pragma once

#include "env_compat.hpp"

// Serving-side prefix-cache policy: pure, dependency-free decisions shared by
// `http_server.cpp` and `PrefixRingCache` (and unit-tested on CPU without a GPU).
//
// Three concerns live here:
//
//  1. Message-Boundary Checkpoints (`NEFON_CACHE_MESSAGE_BOUNDARY`, default 1).
//     For a long prompt (>= 8,192 tokens) whose final user turn is short (<= 2,048
//     tokens) the ring checkpoints the token boundary in front of that final user
//     message. Editing or retrying the last user message is the single most common
//     coding-agent action, and it then restores that boundary instead of re-prefilling
//     the whole history. The ring stores whole 2,048-token chunks, so the checkpoint
//     lands on the 2,048-aligned chunk boundary at or below the message boundary; when
//     the boundary is already on the periodic grid no extra checkpoint is needed.
//
//  2. Anthropic `cache_control: {"type": "ephemeral"}` breakpoints. The client marks
//     content blocks whose prefix it wants cached; the encoder reports the token offset
//     at the end of each such message, and those offsets become explicit
//     PrefixRingCache checkpoint/pin hints.
//
//  3. Non-evicting ephemeral warm-up. A warm-up prefill is admitted only when storing
//     it cannot evict a protected long session (>= 8,192 tokens); otherwise the server
//     fails fast with `{"status": "would_evict", "evicted": false}` and leaves the
//     protected entries untouched.

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <string>
#include <vector>

namespace hf {

// ---------------------------------------------------------------------------
// Env switches
// ---------------------------------------------------------------------------
inline bool serving_env_flag(const char* name, bool default_value) {
    const char* s = hf::env::get(name);
    if (s == nullptr || s[0] == '\0') return default_value;
    return std::atoi(s) != 0;
}

// NEFON_CACHE_MESSAGE_BOUNDARY: message-boundary checkpoints (default on).
inline bool message_boundary_checkpoints_enabled() {
    static const bool on = serving_env_flag("NEFON_CACHE_MESSAGE_BOUNDARY", true);
    return on;
}

// ---------------------------------------------------------------------------
// 1. Message-boundary checkpoints
// ---------------------------------------------------------------------------
struct MessageBoundaryPlan {
    bool record = false;        // save an extra checkpoint for this request
    bool already_on_grid = false; // the boundary already sits on the periodic grid
    int exact_offset = 0;       // tokens in front of the final user message
    int aligned_offset = 0;     // chunk-aligned checkpoint offset (0 = none)
    int tail_tokens = 0;        // prompt_tokens - exact_offset
};

// `message_end_tokens[i]` is the token offset in the rendered prompt right after source
// message `i` (the encoder reports these; see Qwen4ChatEncoder::render_tokens_with_boundaries).
inline MessageBoundaryPlan plan_message_boundary_checkpoint(
    int prompt_tokens,
    const std::vector<int>& message_end_tokens,
    int final_user_index,
    int block_tokens = 2048,
    int min_prompt_tokens = 8192,
    int max_tail_tokens = 2048
) {
    MessageBoundaryPlan plan;
    if (prompt_tokens < min_prompt_tokens) return plan;
    if (block_tokens <= 0) return plan;
    if (final_user_index <= 0) return plan; // nothing in front of the final user turn
    const int prev = final_user_index - 1;
    if (prev < 0 || prev >= static_cast<int>(message_end_tokens.size())) return plan;
    const int exact = message_end_tokens[static_cast<size_t>(prev)];
    if (exact <= 0 || exact >= prompt_tokens) return plan;
    const int tail = prompt_tokens - exact;
    if (tail > max_tail_tokens) return plan;
    const int aligned = (exact / block_tokens) * block_tokens;
    if (aligned <= 0) return plan;
    plan.exact_offset = exact;
    plan.aligned_offset = aligned;
    plan.tail_tokens = tail;
    plan.already_on_grid = (aligned == exact);
    plan.record = !plan.already_on_grid;
    return plan;
}

// ---------------------------------------------------------------------------
// 2. Anthropic cache_control breakpoints
// ---------------------------------------------------------------------------
// Exact token offsets of the marked messages (ascending, de-duplicated).
inline std::vector<int> cache_breakpoint_offsets(
    const std::vector<int>& message_end_tokens,
    const std::vector<int>& breakpoint_messages,
    int prompt_tokens
) {
    std::vector<int> exact;
    for (int mi : breakpoint_messages) {
        if (mi < 0 || mi >= static_cast<int>(message_end_tokens.size())) continue;
        const int off = message_end_tokens[static_cast<size_t>(mi)];
        if (off <= 0) continue;
        if (prompt_tokens > 0 && off > prompt_tokens) continue;
        exact.push_back(off);
    }
    std::sort(exact.begin(), exact.end());
    exact.erase(std::unique(exact.begin(), exact.end()), exact.end());
    return exact;
}

// The same breakpoints snapped to the ring's 2,048-token chunk grid: the checkpoint/pin
// hints handed to PrefixRingCache.
inline std::vector<int> align_cache_breakpoints(
    const std::vector<int>& message_end_tokens,
    const std::vector<int>& breakpoint_messages,
    int prompt_tokens,
    int block_tokens = 2048
) {
    std::vector<int> out;
    if (block_tokens <= 0) return out;
    for (int off : cache_breakpoint_offsets(message_end_tokens, breakpoint_messages, prompt_tokens)) {
        const int aligned = (off / block_tokens) * block_tokens;
        if (aligned <= 0) continue;
        if (out.empty() || out.back() != aligned) out.push_back(aligned);
    }
    return out;
}

// ---------------------------------------------------------------------------
// 3. Non-evicting ephemeral warm-up admission
// ---------------------------------------------------------------------------
// One live ring slot (KV chunk or recurrent-state imprint) as the guard sees it.
struct CacheSlotView {
    int prefix_len = 0;            // tokens covered by the owning boundary
    bool pinned = false;           // pinned against routine eviction
    bool message_boundary = false; // checkpoint taken at a message boundary
    bool in_capture = false;       // written by the in-flight capture session
};

struct WarmupAdmission {
    bool admit = true;
    const char* reason = "ok";
    int need_kv = 0;
    int need_state = 0;
    int free_kv = 0;
    int free_state = 0;
    int evictable_kv = 0;
    int evictable_state = 0;
    int protected_kv = 0;
    int protected_state = 0;
};

// A warm-up of `incoming_tokens` needs one KV chunk per 2,048-token boundary it captures
// plus a single state-bearing leaf slot. It is admitted only when free + evictable slots
// cover that demand, i.e. when no entry covering >= `protect_tokens` tokens has to go.
inline WarmupAdmission plan_non_evicting_warmup(
    int free_kv_slots,
    const std::vector<CacheSlotView>& kv_used,
    int free_state_slots,
    const std::vector<CacheSlotView>& state_used,
    int incoming_tokens,
    int block_tokens = 2048,
    int protect_tokens = 8192
) {
    WarmupAdmission adm;
    if (block_tokens <= 0) block_tokens = 2048;
    adm.free_kv = std::max(0, free_kv_slots);
    adm.free_state = std::max(0, free_state_slots);
    adm.need_kv = std::max(1, (incoming_tokens + block_tokens - 1) / block_tokens);
    adm.need_state = incoming_tokens >= block_tokens ? 1 : 0;

    auto tally = [&](const std::vector<CacheSlotView>& used, int& evictable, int& protected_n) {
        for (const auto& s : used) {
            if (s.prefix_len <= 0) continue; // free slot, counted separately
            const bool may_evict = !s.pinned && !s.in_capture &&
                                   (protect_tokens <= 0 || s.prefix_len < protect_tokens);
            if (may_evict) ++evictable;
            else ++protected_n;
        }
    };
    tally(kv_used, adm.evictable_kv, adm.protected_kv);
    tally(state_used, adm.evictable_state, adm.protected_state);

    if (adm.free_kv + adm.evictable_kv < adm.need_kv) {
        adm.admit = false;
        adm.reason = adm.protected_kv > 0 ? "would_evict_protected_kv" : "kv_exhausted";
        return adm;
    }
    if (adm.free_state + adm.evictable_state < adm.need_state) {
        adm.admit = false;
        adm.reason = adm.protected_state > 0 ? "would_evict_protected_state" : "state_exhausted";
        return adm;
    }
    return adm;
}

// Reclaim order inside PrefixRingCache::alloc_*_slot_locked(): a message-boundary
// checkpoint is cheap to lose and cheap to rebuild, so it is the first victim when the
// pool is full; periodic checkpoints keep the tuned 2Q scan-resistant LRU behaviour.
inline bool prefers_message_boundary_victim(const CacheSlotView& s) {
    return s.message_boundary && !s.pinned && !s.in_capture;
}

} // namespace hf
