#pragma once

#include "env_compat.hpp"

// Multi-slot batch-MTP speculative scheduling (Strata/PolyStrata `poly.16`
// lane). Opt-in: NEFON_BATCH_MTP=1 / --batch-mtp. With the flag off every
// decision below is skipped and the engine's existing B=1..8 continuous
// batching graph and solo --mtp path stay bit-identical.
//
// Idea: with `c` concurrent slots the verify batch grows as c * (1 + k), so a
// fixed draft width k is only worth it while the verify batch still maps onto a
// compute-efficient graph bucket. PolyStrata therefore drafts a *ladder*: fewer
// tokens per slot as concurrency rises (default {3, 3, 2, 2, 1, 1, 0, 0}), and
// rounds batch sizes onto the fixed graph buckets {1, 2, 4, 6, 8} so every
// verify launch reuses an already captured graph instead of capturing a new
// shape. At c >= 7 the ladder reaches 0: those slots ride the plain batched
// decode graph, which is exactly the upstream path for that shape.
//
// Strict per-slot isolation is the contract that makes this lossless: every
// slot owns its KV position, its GDN/QSA rollback/commit offset and its
// accepted-token counter. `isolated()` is the runtime assertion the engine runs
// before every batch-MTP step; a violation aborts the step instead of letting
// one slot's rollback bleed into another.
//
// Header-only, CUDA-free: shared verbatim by the engine and by the CPU unit test
// tests/test_poly_batch_spec_moe.cpp.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace hf::batchspec {

// Mirrors HyperFoldEngine::MAX_BATCH_SLOTS and DualSlotRecurrentState::MAX_VERIFY_TOK.
inline constexpr int MAX_SLOTS     = 8;
inline constexpr int MAX_VERIFY_M  = 16;
inline constexpr int BUCKET_COUNT  = 5;
inline constexpr int FIXED_BUCKETS[BUCKET_COUNT] = {1, 2, 4, 6, 8};

// poly.16 adaptive draft-width ladder: index = active_slots - 1.
inline constexpr int DEFAULT_LADDER[MAX_SLOTS] = {3, 3, 2, 2, 1, 1, 0, 0};

struct Config {
    bool enabled       = false;  // NEFON_BATCH_MTP
    bool fixed_buckets = false;  // NEFON_BATCH_FIXED_BUCKETS
    int  max_slots     = MAX_SLOTS;
    int  max_draft_k   = 3;      // NEFON_BATCH_MTP_MAX_K (hard cap on ladder entries)
    int  ladder_len    = MAX_SLOTS;
    int  ladder[MAX_SLOTS] = {3, 3, 2, 2, 1, 1, 0, 0};

    // Replaces ladder[i] for the comma-separated prefixes that parse cleanly;
    // later entries keep the poly.16 default. Returns the number of entries read
    // (0 for a null/empty/invalid string, which leaves the default ladder).
    int set_ladder_csv(const char* csv) {
        if (csv == nullptr || *csv == '\0') return 0;
        int n = 0;
        const char* p = csv;
        while (*p != '\0' && n < MAX_SLOTS) {
            while (*p == ' ' || *p == ',' || *p == '\t') ++p;
            if (*p == '\0') break;
            char* end = nullptr;
            const long v = std::strtol(p, &end, 10);
            if (end == p) break;                 // not a number: stop at the last good entry
            if (v < 0 || v > MAX_VERIFY_M - 1) break;
            ladder[n++] = static_cast<int>(v);
            p = end;
        }
        if (n == 0) return 0;
        ladder_len = MAX_SLOTS;                  // unparsed tails stay at the default
        return n;
    }
};

inline bool parse_flag(const char* value) noexcept {
    if (value == nullptr || *value == '\0') return false;
    const char c = *value;
    return !(c == '0' || c == 'n' || c == 'N' || c == 'f' || c == 'F');
}

inline int parse_int(const char* value, int fallback) noexcept {
    if (value == nullptr || *value == '\0') return fallback;
    char* end = nullptr;
    const long v = std::strtol(value, &end, 10);
    if (end == value) return fallback;
    return static_cast<int>(v);
}

inline Config from_env() {
    Config c;
    c.enabled       = parse_flag(hf::env::get("NEFON_BATCH_MTP"));
    c.fixed_buckets = parse_flag(hf::env::get("NEFON_BATCH_FIXED_BUCKETS"));
    c.max_draft_k   = std::clamp(parse_int(hf::env::get("NEFON_BATCH_MTP_MAX_K"), 3), 0, MAX_VERIFY_M - 1);
    if (const char* l = hf::env::get("NEFON_BATCH_SPEC_LADDER")) c.set_ladder_csv(l);
    return c;
}

// Draft width for `active_slots` concurrent requests: ladder lookup, capped by
// the caller's max draft depth and by the target-verify token budget.
inline int draft_width(const Config& cfg, int active_slots) noexcept {
    if (active_slots <= 0) return 0;
    const int idx = std::min(active_slots, cfg.ladder_len) - 1;
    int k = (idx >= 0) ? cfg.ladder[idx] : 0;
    k = std::min(k, std::max(0, cfg.max_draft_k));
    return std::max(0, std::min(k, MAX_VERIFY_M - 1));
}

// Smallest fixed bucket >= n. Above the largest bucket the request is served at
// its own size (the fixed set cannot cover it), which the caller treats as a
// non-captured shape.
inline int bucket_for(int n) noexcept {
    if (n <= 0) return 0;
    for (int i = 0; i < BUCKET_COUNT; ++i) {
        if (FIXED_BUCKETS[i] >= n) return FIXED_BUCKETS[i];
    }
    return n;
}

// Splits `n` batched slots into graph groups. Fixed buckets are consumed
// largest-first so every group size is one of {1, 2, 4, 6, 8}; without the flag
// the caller keeps one group of exactly `n` (upstream behaviour).
inline int split_groups(int n, bool fixed, int* out_sizes, int cap) noexcept {
    if (n <= 0 || out_sizes == nullptr || cap <= 0) return 0;
    if (!fixed) {
        out_sizes[0] = n;
        return 1;
    }
    int groups = 0;
    int remaining = n;
    while (remaining > 0 && groups < cap) {
        int take = 1;
        for (int i = BUCKET_COUNT - 1; i >= 0; --i) {
            if (FIXED_BUCKETS[i] <= remaining) { take = FIXED_BUCKETS[i]; break; }
        }
        take = std::min(take, remaining);
        out_sizes[groups++] = take;
        remaining -= take;
    }
    return groups;
}

// Per-slot schedule produced by make_plan().
struct SlotPlan {
    int  slot        = -1;
    int  kv_base     = 0;   // absolute KV page offset owned by this slot
    int  kv_pos      = 0;   // KV length of this slot at step start
    int  draft_k     = 0;
    int  verify_m    = 1;   // tokens the target verifies for this slot
    bool drafting     = false;
    bool verify_capable = false; // slot owns a dual-slot verify/commit state
};

struct Plan {
    int active_slots  = 0;
    int bucket        = 1;   // graph bucket this step maps onto
    int drafting_slots = 0;
    int batched_slots  = 0;
    int verify_tokens = 0;   // sum over slots of (1 + draft_k)
    int group_count   = 0;
    int group_size[MAX_SLOTS] = {};
    SlotPlan slots[MAX_SLOTS];
};

// Builds the step plan. `verify_capable[i]` says whether slot `slot_ids[i]` can
// run a speculative verify/commit window (in this engine only the owner slot does
// today); incapable slots are pinned to draft_k = 0 and ride the batch graph, so
// the plan never promises work the executor cannot do losslessly.
inline Plan make_plan(const Config& cfg,
                      const int* slot_ids,
                      const int* slot_kv_pos,
                      const int* slot_kv_base,
                      const bool* verify_capable,
                      int active_slots) {
    Plan p{};
    if (slot_ids == nullptr || active_slots <= 0) return p;
    const int c = std::min(active_slots, std::min(cfg.max_slots, MAX_SLOTS));
    p.active_slots = c;
    p.bucket = cfg.fixed_buckets ? bucket_for(c) : c;

    const int ladder_k = draft_width(cfg, c);
    for (int i = 0; i < c; ++i) {
        SlotPlan& s = p.slots[i];
        s.slot           = slot_ids[i];
        s.kv_pos         = (slot_kv_pos != nullptr) ? slot_kv_pos[i] : 0;
        s.kv_base        = (slot_kv_base != nullptr) ? slot_kv_base[i] : 0;
        s.verify_capable = (verify_capable != nullptr) ? verify_capable[i] : false;
        s.draft_k        = s.verify_capable ? ladder_k : 0;
        s.verify_m       = s.draft_k + 1;
        s.drafting       = s.draft_k > 0;
        if (s.drafting) ++p.drafting_slots;
        else            ++p.batched_slots;
        p.verify_tokens += s.verify_m;
    }
    p.group_count = split_groups(p.batched_slots, cfg.fixed_buckets, p.group_size, MAX_SLOTS);
    return p;
}

// Live per-slot state: the isolation contract the engine keeps across steps.
struct SlotState {
    int slot             = -1;
    int kv_base          = 0;
    int kv_pos           = 0;  // KV length before the current step
    int step_start_kv    = 0;  // kv_pos captured by begin_step()
    int draft_k          = 0;
    int verify_m         = 0;
    int accepted_drafts  = 0;
    int num_emitted      = 0;
    int accepted_total   = 0;
    int rolled_back_total = 0;
    // GDN/QSA rollback/commit offsets travel with the slot: commit_speculative()
    // advances them by num_emitted, a partial accept rolls the rest back.
    int gdn_commit_off   = 0;
    int qsa_commit_off   = 0;

    void reset(int slot_id, int kv_page_base) {
        *this = SlotState{};
        slot = slot_id;
        kv_base = kv_page_base;
    }

    // Absolute KV window [begin, end) this step writes for this slot.
    int window_begin() const { return kv_base + step_start_kv; }
    int window_end() const { return window_begin() + verify_m; }
};

// Opens a verify window on one slot. Returns false when the requested width does
// not fit the class-wide verify budget (caller falls back to a batched step).
inline bool begin_step(SlotState& s, int draft_k) noexcept {
    if (draft_k < 0 || draft_k > MAX_VERIFY_M - 1) return false;
    s.draft_k         = draft_k;
    s.verify_m        = draft_k + 1;
    s.step_start_kv   = s.kv_pos;
    s.accepted_drafts = 0;
    s.num_emitted     = 0;
    return true;
}

// Applies the verified outcome: `accepted_drafts` in [0, draft_k] draft positions
// survived. Emits accepted_drafts + 1 tokens and advances KV / commit offsets.
// Returns the number of emitted tokens, or -1 when the outcome is impossible
// (which the caller treats as an internal error rather than committing it).
inline int apply_step(SlotState& s, int accepted_drafts) noexcept {
    if (accepted_drafts < 0 || accepted_drafts > s.draft_k) return -1;
    const int emitted = accepted_drafts + 1;
    s.accepted_drafts  = accepted_drafts;
    s.num_emitted      = emitted;
    s.kv_pos          += emitted;
    s.gdn_commit_off  += emitted;
    s.qsa_commit_off  += emitted;
    s.accepted_total  += emitted;
    s.rolled_back_total += (s.draft_k - accepted_drafts);
    return emitted;
}

// Rolls a slot back to the state it had before the current step (used when a
// step is abandoned before verification, e.g. a cancelled request).
inline void rollback_step(SlotState& s) noexcept {
    s.kv_pos          = s.step_start_kv;
    s.gdn_commit_off -= s.num_emitted;
    s.qsa_commit_off -= s.num_emitted;
    s.accepted_total -= s.num_emitted;
    s.rolled_back_total += s.num_emitted;
    s.accepted_drafts = 0;
    s.num_emitted = 0;
}

// Isolation assertion: distinct slot ids, and pairwise disjoint absolute KV
// windows for the current step. A false return must abort the step.
inline bool isolated(const SlotState* states, int n) noexcept {
    if (states == nullptr || n <= 0 || n > MAX_SLOTS) return false;
    for (int i = 0; i < n; ++i) {
        if (states[i].slot < 0) return false;
        for (int j = i + 1; j < n; ++j) {
            if (states[i].slot == states[j].slot) return false;
            const int a0 = states[i].window_begin(), a1 = states[i].window_end();
            const int b0 = states[j].window_begin(), b1 = states[j].window_end();
            if (a0 < b1 && b0 < a1) return false;
        }
    }
    return true;
}

// Non-increasing ladder is the property that makes the plan monotone in cost:
// more concurrency never drafts more tokens per slot.
inline bool ladder_monotonic(const int* ladder, int n) noexcept {
    if (ladder == nullptr || n <= 0) return false;
    for (int i = 1; i < n; ++i) {
        if (ladder[i] > ladder[i - 1]) return false;
    }
    return true;
}

// "3,3,2,2,1,1,0,0" for logging. Returns the characters written (excluding NUL).
inline int format_ladder(const Config& cfg, char* buf, int cap) noexcept {
    if (buf == nullptr || cap <= 0) return 0;
    int written = 0;
    buf[0] = '\0';
    for (int i = 0; i < cfg.ladder_len && written < cap - 1; ++i) {
        const int n = std::snprintf(buf + written, static_cast<size_t>(cap - written),
                                    (i == 0) ? "%d" : ",%d", cfg.ladder[i]);
        if (n <= 0 || written + n >= cap) break;
        written += n;
    }
    return written;
}

} // namespace hf::batchspec
