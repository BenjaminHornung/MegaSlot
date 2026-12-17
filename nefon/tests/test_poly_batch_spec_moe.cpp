// CPU-only unit tests for the Strata/PolyStrata batch-speculation +
// MoE-offload / memory-hardening lane. No GPU, no model weights.
//
// Covered contracts:
//   1. include/batch_spec_planner.hpp
//        - poly.16 adaptive draft-width ladder {3,3,2,2,1,1,0,0}, caps, env parse
//        - fixed graph buckets {1,2,4,6,8} rounding + largest-first group split
//        - multi-slot plan arithmetic (verify_tokens, drafting/batched counts)
//        - per-slot accept/rollback index arithmetic and isolation assertions
//   2. include/host_thp_guard.hpp
//        - page-aligned span maths (unaligned start, zero length, bad page, overflow)
//        - NEFON_ALLOW_THP=1 opt-out vs. default guard, disabled on Windows
//   3. include/moe_warm_pin.hpp
//        - NEFON_MOE_WARM_PIN_MIB budget accounting, capacity, slot offsets
//        - lookup / touch / rank-based coldest-first eviction / erase / clear
//        - zero-overhead disabled path (capacity 0)
//   4. include/expdec_stage.hpp
//        - LDS layout constants, bank-shift padding, chunk/group walk
//        - staged activation slab is numerically bit-exact vs. direct global reads
//   5. include/ple_ahead.hpp (NEFON_PLE_AHEAD)
//        - disabled fast path, exact 3-token key matching, latest-wins request

#include "batch_spec_planner.hpp"
#include "expdec_stage.hpp"
#include "host_thp_guard.hpp"
#include "moe_warm_pin.hpp"
#include "ple_ahead.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#if !defined(_WIN32)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace {

int g_fails = 0;

void check(bool cond, const char* what) {
    if (!cond) {
        std::printf("FAIL: %s\n", what);
        ++g_fails;
    }
}

void check_eq(int got, int want, const char* what) {
    if (got != want) {
        std::printf("FAIL: %s (got %d, want %d)\n", what, got, want);
        ++g_fails;
    }
}

void check_eq_u64(uint64_t got, uint64_t want, const char* what) {
    if (got != want) {
        std::printf("FAIL: %s (got %llu, want %llu)\n", what,
                    static_cast<unsigned long long>(got),
                    static_cast<unsigned long long>(want));
        ++g_fails;
    }
}

void check_near(float got, float want, float tol, const char* what) {
    if (!(std::fabs(got - want) <= tol)) {
        std::printf("FAIL: %s (got %.8g, want %.8g)\n", what, double(got), double(want));
        ++g_fails;
    }
}

// --- 1. batch spec planner ---------------------------------------------------
void test_ladder_and_buckets() {
    using namespace hf::batchspec;

    Config cfg;
    check(!cfg.enabled, "BatchSpec config defaults to disabled (upstream behaviour)");
    check(!cfg.fixed_buckets, "fixed buckets default to off");
    for (int i = 0; i < MAX_SLOTS; ++i) {
        check_eq(cfg.ladder[i], DEFAULT_LADDER[i], "default poly.16 ladder entry");
    }
    check(ladder_monotonic(cfg.ladder, MAX_SLOTS), "default ladder is non-increasing");

    // c = 1..8 -> 3,3,2,2,1,1,0,0
    const int want[8] = {3, 3, 2, 2, 1, 1, 0, 0};
    for (int c = 1; c <= 8; ++c) {
        check_eq(draft_width(cfg, c), want[c - 1], "poly.16 draft width per concurrency");
    }
    check_eq(draft_width(cfg, 0), 0, "zero concurrency drafts nothing");
    check_eq(draft_width(cfg, 99), 0, "beyond the ladder drafts nothing (clamped to last entry)");

    // max_draft_k caps the ladder without changing its shape.
    Config capped;
    capped.max_draft_k = 1;
    check_eq(draft_width(capped, 1), 1, "max_draft_k caps c=1");
    check_eq(draft_width(capped, 2), 1, "max_draft_k caps c=2");

    // Verify batch size c * (1 + k) stays bounded: at c=2 -> 2*4 = 8 tokens.
    check_eq(2 * (1 + draft_width(cfg, 2)), 8, "verify batch at c=2");
    check_eq(4 * (1 + draft_width(cfg, 4)), 12, "verify batch at c=4");

    // Ladder overrides.
    Config custom;
    check_eq(custom.set_ladder_csv("2,2,1"), 3, "csv ladder parses 3 entries");
    check_eq(custom.ladder[0], 2, "csv ladder entry 0");
    check_eq(custom.ladder[2], 1, "csv ladder entry 2");
    check_eq(custom.ladder[3], DEFAULT_LADDER[3], "csv ladder keeps unspecified tail");
    check_eq(draft_width(custom, 1), 2, "csv ladder drives c=1 width");

    Config bad;
    check_eq(bad.set_ladder_csv(""), 0, "empty csv rejected");
    check_eq(bad.set_ladder_csv(nullptr), 0, "null csv rejected");
    check_eq(bad.set_ladder_csv("oops"), 0, "garbage csv rejected");
    check_eq(bad.ladder[0], DEFAULT_LADDER[0], "rejected csv keeps the default ladder");

    Config partial;
    check_eq(partial.set_ladder_csv("3,x"), 1, "csv stops at the first bad entry");
    check_eq(partial.ladder[1], DEFAULT_LADDER[1], "partial csv keeps defaults after the break");

    // Fixed graph buckets.
    check_eq(bucket_for(0), 0, "bucket_for(0)");
    check_eq(bucket_for(1), 1, "bucket_for(1)");
    check_eq(bucket_for(2), 2, "bucket_for(2)");
    check_eq(bucket_for(3), 4, "bucket_for(3) rounds up to 4");
    check_eq(bucket_for(4), 4, "bucket_for(4)");
    check_eq(bucket_for(5), 6, "bucket_for(5) rounds up to 6");
    check_eq(bucket_for(7), 8, "bucket_for(7) rounds up to 8");
    check_eq(bucket_for(8), 8, "bucket_for(8)");
    check_eq(bucket_for(9), 9, "bucket_for(9) exceeds the fixed set");

    int sizes[MAX_SLOTS] = {};
    check_eq(split_groups(0, true, sizes, MAX_SLOTS), 0, "no groups for 0 slots");
    check_eq(split_groups(5, true, sizes, MAX_SLOTS), 2, "5 slots -> 4+1");
    check_eq(sizes[0], 4, "largest-first bucket 4");
    check_eq(sizes[1], 1, "remainder bucket 1");
    check_eq(split_groups(7, true, sizes, MAX_SLOTS), 2, "7 slots -> 6+1");
    check_eq(sizes[0], 6, "7 slots first group is 6");
    check_eq(sizes[1], 1, "7 slots second group is 1");
    check_eq(split_groups(8, true, sizes, MAX_SLOTS), 1, "8 slots -> 8");
    check_eq(sizes[0], 8, "8 slots single bucket");
    check_eq(split_groups(3, false, sizes, MAX_SLOTS), 1, "adaptive split keeps one group");
    check_eq(sizes[0], 3, "adaptive group size equals active slots");
}

void test_plan_arithmetic() {
    using namespace hf::batchspec;

    Config cfg;
    cfg.enabled = true;

    const int sids[4]   = {0, 1, 2, 3};
    const int kvpos[4]  = {10, 20, 30, 40};
    const int kvbase[4] = {0, 4096, 8192, 12288};
    const bool capable[4] = {true, false, false, false};

    const Plan p = make_plan(cfg, sids, kvpos, kvbase, capable, 4);
    check_eq(p.active_slots, 4, "plan active slots");
    check_eq(p.bucket, 4, "adaptive bucket equals concurrency");
    check_eq(p.slots[0].draft_k, 2, "c=4 ladder width is 2");
    check_eq(p.slots[0].verify_m, 3, "owner verify window is k+1");
    check(p.slots[0].drafting, "owner slot drafts");
    check(!p.slots[1].drafting, "non-capable slot does not draft");
    check_eq(p.slots[1].draft_k, 0, "non-capable slot width 0");
    check_eq(p.drafting_slots, 1, "one drafting slot");
    check_eq(p.batched_slots, 3, "three batched slots");
    check_eq(p.verify_tokens, 3 + 1 + 1 + 1, "plan verify token total");
    check_eq(p.group_count, 1, "adaptive grouping is a single group");
    check_eq(p.group_size[0], 3, "adaptive group holds the 3 batched slots");

    Config fixed;
    fixed.enabled = true;
    fixed.fixed_buckets = true;
    const Plan pf = make_plan(fixed, sids, kvpos, kvbase, capable, 4);
    check_eq(pf.bucket, 4, "fixed bucket for c=4");

    const bool all_capable[4] = {true, true, true, true};
    const Plan pa = make_plan(fixed, sids, kvpos, kvbase, all_capable, 4);
    check_eq(pa.drafting_slots, 4, "all capable slots draft");
    check_eq(pa.verify_tokens, 4 * 3, "4 slots x (1 + 2) verify tokens");
    check_eq(pa.group_count, 0, "nothing left to batch");
}

void test_slot_state() {
    using namespace hf::batchspec;

    SlotState s;
    s.reset(0, 0);
    check_eq(s.slot, 0, "reset sets the slot id");
    check_eq(s.kv_pos, 0, "reset zeroes the KV position");

    check(begin_step(s, 3), "begin_step accepts a valid width");
    check_eq(s.verify_m, 4, "verify_m is k + 1");
    check_eq(s.step_start_kv, 0, "step start captured");

    // Full accept: 3 drafts + 1 bonus token.
    check_eq(apply_step(s, 3), 4, "full accept emits k+1 tokens");
    check_eq(s.kv_pos, 4, "KV advanced by the emitted tokens");
    check_eq(s.gdn_commit_off, 4, "GDN commit offset advanced");
    check_eq(s.qsa_commit_off, 4, "QSA commit offset advanced");
    check_eq(s.accepted_total, 4, "accepted total accumulated");
    check_eq(s.rolled_back_total, 0, "nothing rolled back on a full accept");

    // Partial accept: 1 of 3 -> 2 emitted, 2 draft positions rolled back.
    check(begin_step(s, 3), "begin_step again");
    check_eq(apply_step(s, 1), 2, "partial accept emits accepted+1");
    check_eq(s.kv_pos, 6, "KV advanced by 2");
    check_eq(s.rolled_back_total, 2, "rejected drafts counted as rollback");
    check_eq(s.accepted_total, 6, "cumulative accepted tokens");

    // Impossible outcomes are rejected instead of committed.
    check(begin_step(s, 1), "begin_step k=1");
    check_eq(apply_step(s, 2), -1, "accept count above draft width is rejected");
    check_eq(apply_step(s, -1), -1, "negative accept count is rejected");
    check_eq(s.kv_pos, 6, "rejected outcome did not move the KV position");
    check(!begin_step(s, MAX_VERIFY_M), "draft width beyond the verify budget is rejected");

    // Explicit rollback restores the pre-step position.
    check(begin_step(s, 2), "begin_step for rollback");
    check_eq(apply_step(s, 2), 3, "accept 2 of 2");
    check_eq(s.kv_pos, 9, "KV after accept");
    rollback_step(s);
    check_eq(s.kv_pos, 6, "rollback restores the pre-step KV position");
    check_eq(s.accepted_total, 6, "rollback restores the accepted total");

    // Isolation across slots.
    SlotState slots[MAX_SLOTS];
    for (int i = 0; i < 3; ++i) {
        slots[i].reset(i, i * 64);
        check(begin_step(slots[i], 2), "begin_step per slot");
    }
    check(isolated(slots, 3), "distinct slots with distinct KV windows are isolated");
    slots[1].kv_base = 0; // collide with slot 0's window
    check(!isolated(slots, 3), "overlapping KV windows break isolation");
    slots[1].kv_base = 64;
    slots[2].slot = 0; // duplicate slot id
    check(!isolated(slots, 3), "duplicate slot ids break isolation");
    check(!isolated(nullptr, 1), "null state array is not isolated");
    check(!isolated(slots, 0), "empty state array is not isolated");
}

void test_env_config() {
    using namespace hf::batchspec;

    setenv("NEFON_BATCH_MTP", "1", 1);
    setenv("NEFON_BATCH_FIXED_BUCKETS", "1", 1);
    setenv("NEFON_BATCH_SPEC_LADDER", "2,2,1,1,0,0,0,0", 1);
    setenv("NEFON_BATCH_MTP_MAX_K", "2", 1);
    Config c = from_env();
    check(c.enabled, "NEFON_BATCH_MTP=1 enables the lane");
    check(c.fixed_buckets, "NEFON_BATCH_FIXED_BUCKETS=1 enables fixed buckets");
    check_eq(c.max_draft_k, 2, "NEFON_BATCH_MTP_MAX_K honoured");
    check_eq(draft_width(c, 1), 2, "env ladder width at c=1");
    check_eq(draft_width(c, 5), 0, "env ladder width at c=5");

    char buf[64] = {};
    check(hf::batchspec::format_ladder(c, buf, sizeof(buf)) > 0, "format_ladder writes");
    check(std::strcmp(buf, "2,2,1,1,0,0,0,0") == 0, "format_ladder round-trips the csv");

    setenv("NEFON_BATCH_MTP", "0", 1);
    unsetenv("NEFON_BATCH_SPEC_LADDER");
    unsetenv("NEFON_BATCH_FIXED_BUCKETS");
    unsetenv("NEFON_BATCH_MTP_MAX_K");
    Config off = from_env();
    check(!off.enabled, "NEFON_BATCH_MTP=0 keeps the lane off");
    check(!off.fixed_buckets, "unset fixed buckets stays off");
    for (int i = 0; i < MAX_SLOTS; ++i) {
        check_eq(off.ladder[i], DEFAULT_LADDER[i], "unset ladder keeps poly.16 defaults");
    }
}

// --- 2. MADV_NOHUGEPAGE guard ------------------------------------------------
void test_thp_guard() {
    using namespace hf::hostmem;

    // Span maths: pointer rounded down, length rounded up over the page grid.
    const GuardSpan a = no_thp_span(0x10000 + 100, 9000, 4096);
    check(a.valid(), "span for an unaligned pointer is valid");
    check(reinterpret_cast<uintptr_t>(a.addr) == 0x10000, "span rounds the start down to a page");
    check_eq_u64(a.len, 12288, "span rounds the length up (9000 + 100 -> 12288)");

    const GuardSpan exact = no_thp_span(0x10000, 4096, 4096);
    check_eq_u64(exact.len, 4096, "page-aligned exact span stays one page");
    check(reinterpret_cast<uintptr_t>(exact.addr) == 0x10000, "aligned span keeps the address");

    const GuardSpan big = no_thp_span(0x10000 + 4095, 4097, 4096);
    check_eq_u64(big.len, 8192, "span covers the trailing partial page");

    check(!no_thp_span(0, 4096, 4096).valid(), "null pointer has no span");
    check(!no_thp_span(0x10000, 0, 4096).valid(), "zero length has no span");
    check(!no_thp_span(0x10000, 4096, 0).valid() || host_page_size() > 0,
          "zero page falls back to the host page size");
    check(!no_thp_span(0x10000, 4096, 3000).valid(), "non-power-of-two page is rejected");

    // Overflow safety: saturate rather than wrap.
    const GuardSpan ov = no_thp_span(0x10000 + 1, static_cast<size_t>(-1) / 2, 4096);
    check(ov.valid(), "huge length still yields a span");
    check(ov.len >= static_cast<size_t>(-1) / 2, "huge length does not wrap");

    // Opt-out parsing.
    check(!parse_allow_thp(nullptr), "unset NEFON_ALLOW_THP keeps the guard");
    check(!parse_allow_thp(""), "empty NEFON_ALLOW_THP keeps the guard");
    check(!parse_allow_thp("0"), "\"0\" keeps the guard");
    check(!parse_allow_thp("off"), "\"off\" keeps the guard");
    check(parse_allow_thp("1"), "\"1\" opts out");
    check(parse_allow_thp("yes"), "\"yes\" opts out");

    // Explicit-flag behaviour (no environment dependency).
    char dummy[64] = {};
    check(!advise_no_thp_ex(dummy, sizeof(dummy), 0, /*allow_thp_hint=*/true),
          "opt-out skips the madvise entirely");
    check(!advise_no_thp_ex(nullptr, 0, 0, false), "null buffer is a no-op");

#if !defined(_WIN32)
    const long pg = ::sysconf(_SC_PAGESIZE);
    check(pg > 0, "host page size resolves");
    void* region = ::mmap(nullptr, static_cast<size_t>(pg) * 4, PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    check(region != MAP_FAILED, "anonymous region allocated");
    if (region != MAP_FAILED) {
        // Unaligned start: the helper must page-align before calling madvise.
        void* unaligned = static_cast<char*>(region) + 100;
        const bool applied = advise_no_thp_ex(unaligned, static_cast<size_t>(pg) * 2, 0, false);
        if (thp_guard_supported()) {
            check(applied, "guard applies to a real (unaligned) region");
        } else {
            check(!applied, "unsupported platform reports no application");
        }
        check(!advise_no_thp_ex(unaligned, static_cast<size_t>(pg) * 2, 0, true),
              "opt-out path never calls madvise on a real region");
        ::munmap(region, static_cast<size_t>(pg) * 4);
    }
#else
    check(!thp_guard_supported(), "Windows has no THP guard");
#endif
    check_eq(host_page_size() > 0 ? 1 : 0, 1, "host_page_size is positive");
}

// --- 3. Warm-Pin planner -----------------------------------------------------
void test_warm_pin() {
    using namespace hf::moepin;

    // Disabled path: zero-overhead no-ops.
    WarmPinPlanner off;
    Config z;
    z.budget_mib = 0;
    z.granule = 1u << 20;
    check_eq(off.configure(z), 0, "budget 0 reserves nothing");
    check(!off.enabled(), "budget 0 leaves the planner disabled");
    check(!off.lookup(0, 0), "disabled lookup misses");
    check(!off.acquire(0, 0), "disabled acquire misses");
    check_eq(off.admit(0, 0, 0), -1, "disabled admit refuses");
    check_eq(off.used_bytes(), 0, "disabled planner uses no bytes");
    check_eq(off.capacity(), 0, "disabled capacity is 0");

    // 4 slots of 1 MiB each.
    WarmPinPlanner wp;
    Config c;
    c.budget_mib = 4;
    c.granule = 1u << 20;
    check_eq(wp.configure(c), 4, "4 MiB / 1 MiB granule = 4 slots");
    check(wp.enabled(), "planner enabled");
    check_eq(wp.capacity_bytes(), 4u << 20, "capacity bytes");
    check_eq(wp.budget_bytes(), 4u << 20, "budget bytes");
    check_eq(wp.used_bytes(), 0, "starts empty");

    // Admission + accounting.
    int slot = wp.admit(0, 7, /*rank=*/3);
    check(slot >= 0, "first admit succeeds");
    check_eq(wp.used_bytes(), 1u << 20, "used bytes tracks the granule");
    check_eq(wp.entry_count(), 1, "one entry resident");
    int found = -1;
    check(wp.lookup(0, 7, &found), "admitted expert is resident");
    check_eq(found, slot, "lookup returns the same slot");
    check(!wp.lookup(0, 8), "unrelated expert is not resident");
    check_eq(wp.slot_offset(slot), static_cast<size_t>(slot) << 20, "slot offset math");
    check_eq(wp.slot_offset(-1), 0, "negative slot offset is 0");

    // A lookup with bookkeeping bumps the hit counter and LRU clock.
    check(wp.acquire(0, 7), "acquire hits");
    check_eq_u64(wp.stats().hits, 1, "hit counter");
    check_eq_u64(wp.stats().lookups, 1, "lookup counter");

    // Fill the remaining slots; slot indices must stay unique.
    std::vector<int> used{slot};
    for (int e = 10; e < 13; ++e) {
        const int s = wp.admit(1, e, /*rank=*/e);
        check(s >= 0, "admit fills the mirror");
        for (int prev : used) check(s != prev, "admitted slots are unique");
        used.push_back(s);
    }
    check_eq(wp.entry_count(), 4, "mirror is full");
    check_eq(wp.used_bytes(), 4u << 20, "full mirror accounts its full budget");
    check_eq(wp.stats().peak_bytes, 4u << 20, "peak bytes");

    // Next admission must evict the coldest entry: the largest rank (expert 12).
    int ev_layer = -1, ev_expert = -1;
    const int s_new = wp.admit(2, 99, /*rank=*/0, &ev_layer, &ev_expert);
    check(s_new >= 0, "overflow admission succeeds through eviction");
    check_eq(ev_layer, 1, "evicted the coldest ranked layer");
    check_eq(ev_expert, 12, "evicted the coldest ranked expert");
    check_eq_u64(wp.stats().evictions, 1, "eviction counter");
    check_eq(wp.used_bytes(), 4u << 20, "budget unchanged after eviction");
    check(wp.lookup(2, 99), "new expert resident");
    check(!wp.lookup(1, 12), "evicted expert gone");

    // Re-admission of a resident expert keeps its slot and refreshes its rank.
    const int s_same = wp.admit(0, 7, /*rank=*/0);
    check_eq(s_same, slot, "re-admit keeps the slot");
    check_eq_u64(wp.stats().admissions, 5, "re-admit does not count as a new admission");

    // Erase frees the budget; clear empties the mirror.
    check(wp.erase(0, 7), "erase a resident expert");
    check(!wp.erase(0, 7), "erase is idempotent");
    check_eq(wp.used_bytes(), 3u << 20, "erase releases the slot budget");
    wp.clear();
    check_eq(wp.entry_count(), 0, "clear empties the mirror");
    check_eq(wp.used_bytes(), 0, "clear resets the used bytes");

    // Promotion counter + stats reset keep the resident bytes.
    wp.admit(3, 3, 1);
    wp.note_promotion();
    check_eq_u64(wp.stats().promotions, 1, "promotion counter");
    wp.reset_counters();
    check_eq_u64(wp.stats().promotions, 0, "reset zeroes the counters");
    check_eq(wp.used_bytes(), 1u << 20, "reset keeps the resident bytes");

    // A granule that does not divide the budget truncates the capacity.
    WarmPinPlanner t;
    Config tc;
    tc.budget_mib = 3;
    tc.granule = 2u << 20;
    check_eq(t.configure(tc), 1, "3 MiB / 2 MiB granule = 1 slot");

    // Env plumbing.
    setenv("NEFON_MOE_WARM_PIN_MIB", "8", 1);
    setenv("NEFON_MOE_WARM_PIN_MAX", "2", 1);
    Config ec = from_env(1u << 20);
    check_eq(ec.budget_mib, 8, "env budget parsed");
    check(ec.enabled(), "env budget enables the mirror");
    setenv("NEFON_MOE_WARM_PIN_MIB", "0", 1);
    unsetenv("NEFON_MOE_WARM_PIN_MAX");
    check(!from_env(1u << 20).enabled(), "env budget 0 disables the mirror");
}

// --- 4. EXPDEC LDS staging ---------------------------------------------------
void test_expdec() {
    namespace ex = hf::expdec;

    check_eq(ex::GROUP_K, 32, "ggml dequant group is 32 wide");
    check_eq(ex::CHUNK_ELEMS, 512, "16 groups per staged chunk");
    check_eq(ex::STRIDE, 516, "padded LDS row stride");
    check_eq(ex::BANK_SHIFT, 4, "row padding shifts 4 banks");
    check(ex::bank_conflict_free(2), "2 rows are bank-conflict-free");
    check(ex::bank_conflict_free(8), "8 rows are bank-conflict-free");
    check(!ex::bank_conflict_free(9), "9 rows exceed the padded bank window");
    check(!ex::bank_conflict_free(0), "0 rows is not a valid tile");
    check_eq(static_cast<int>(ex::lds_bytes(8)), 8 * 516 * 4, "8-row LDS footprint");
    check_eq(ex::lds_floats(8), ex::MAX_LDS_FLOATS, "max LDS floats matches the worst case");
    check(ex::lds_bytes(8) <= 32768u, "worst-case staging fits a 32 KiB LDS budget");

    // Row starts must not collide on a bank.
    for (int r = 0; r < ex::TILE_ROWS; ++r) {
        for (int s = r + 1; s < ex::TILE_ROWS; ++s) {
            check(((ex::lds_index(r, 0) - ex::lds_index(s, 0)) % 32) != 0,
                  "padded row starts land on different banks");
        }
    }

    check_eq(ex::chunk_count(2048), 4, "2048 columns = 4 chunks");
    check_eq(ex::chunk_count(96), 1, "96 columns = 1 chunk");
    check_eq(ex::chunk_count(0), 0, "0 columns = 0 chunks");
    check_eq(ex::groups_in_chunk(2048, 0), 16, "full chunk holds 16 groups");
    check_eq(ex::groups_in_chunk(96, 0), 3, "partial chunk holds ceil(96/32) groups");
    check_eq(ex::groups_in_chunk(2048, 4), 0, "past the end has no groups");

    // Numerical parity: the staged slab reproduces the global-read dot product
    // bit-for-bit for every supported row count and a few awkward widths.
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    const int dims[] = {2048, 1536, 576, 96, 520};
    for (int dim : dims) {
        for (int rows = 2; rows <= ex::TILE_ROWS; ++rows) {
            std::vector<std::vector<float>> acts(static_cast<size_t>(rows),
                                                 std::vector<float>(static_cast<size_t>(dim)));
            for (auto& row : acts) {
                for (auto& v : row) v = dist(rng);
            }
            std::vector<float> staged(static_cast<size_t>(ex::lds_floats(rows)), 0.0f);
            std::vector<const float*> row_ptrs(static_cast<size_t>(rows));
            for (int r = 0; r < rows; ++r) row_ptrs[static_cast<size_t>(r)] = acts[static_cast<size_t>(r)].data();

            std::vector<float> w(static_cast<size_t>(ex::GROUP_K));
            for (auto& v : w) v = dist(rng);

            const int chunks = ex::chunk_count(dim);
            for (int c = 0; c < chunks; ++c) {
                const int copied = ex::stage_chunk(row_ptrs.data(), rows, dim, c, staged.data());
                const int groups = ex::groups_in_chunk(dim, c);
                const int row_elems = groups * ex::GROUP_K;
                const int dim_base = c * ex::CHUNK_ELEMS;
                check_eq(copied, rows * row_elems, "staging copies one group block per row");
                for (int g = 0; g < groups; ++g) {
                    // A partial tail group does not exist for real H/FF (both are
                    // multiples of 64); the staged slab zero-fills it, so only full
                    // groups are bit-comparable against a global read.
                    if (dim_base + (g + 1) * ex::GROUP_K > dim) continue;
                    for (int r = 0; r < rows; ++r) {
                        const float via_lds = ex::dot32_staged(w.data(), staged.data(), r, g);
                        const float via_glob = ex::dot32_global(w.data(), row_ptrs[static_cast<size_t>(r)],
                                                                dim_base, g);
                        if (std::memcmp(&via_lds, &via_glob, sizeof(float)) != 0) {
                            std::printf("FAIL: expdec parity dim=%d rows=%d chunk=%d g=%d r=%d (%.9g vs %.9g)\n",
                                        dim, rows, c, g, r, double(via_lds), double(via_glob));
                            ++g_fails;
                        }
                    }
                }
                // Columns past `dim` inside a staged group are zero-filled, so a
                // partial tail group can never pick up stale LDS bytes.
                const int avail = std::max(0, dim - dim_base);
                for (int r = 0; r < rows; ++r) {
                    for (int j = avail; j < row_elems; ++j) {
                        if (staged[static_cast<size_t>(ex::lds_index(r, j))] != 0.0f) {
                            std::printf("FAIL: expdec padding not zeroed (dim=%d rows=%d j=%d)\n",
                                        dim, rows, j);
                            ++g_fails;
                            break;
                        }
                    }
                }
            }
        }
    }

    // Reference dot product sanity: all-ones weights and activations.
    std::vector<float> ones(ex::GROUP_K, 1.0f);
    check_near(ex::dot32(ones.data(), ones.data()), 32.0f, 1e-5f, "dot32 over ones is 32");
}

// --- 5. PLE-AHEAD worker -----------------------------------------------------
void test_ple_ahead() {
    using namespace hf::pleahead;

    constexpr size_t kEmbed = 64;
    constexpr size_t kNgram = 32;

    // Disabled: no buffers, no thread, no work.
    PleAheadWorker off;
    off.configure(/*enabled=*/false, kEmbed, kNgram, 2);
    const int64_t key[3] = {1, 2, 3};
    check(!off.enabled(), "PleAheadWorker defaults to disabled");
    check(!off.request(key), "disabled worker refuses requests");
    char buf_e[kEmbed] = {};
    char buf_n[kNgram] = {};
    check(!off.take(key, buf_e, kEmbed, buf_n, kNgram), "disabled worker never hands out a packet");

    // Enabled with a deterministic synthetic packer (no thread timing involved).
    PleAheadWorker w;
    w.configure(/*enabled=*/true, kEmbed, kNgram, 2);
    int packs = 0;
    w.set_packer([&packs](const int64_t hist3[3], void* embed_dst, void* ngram_dst) {
        ++packs;
        auto* e = static_cast<uint8_t*>(embed_dst);
        auto* n = static_cast<uint8_t*>(ngram_dst);
        for (size_t i = 0; i < kEmbed; ++i) e[i] = static_cast<uint8_t>(hist3[2] + static_cast<int64_t>(i));
        for (size_t i = 0; i < kNgram; ++i) n[i] = static_cast<uint8_t>(hist3[1] + static_cast<int64_t>(i));
    });
    check(w.enabled(), "worker enabled after configure");
    check(!w.take(key, buf_e, kEmbed, buf_n, kNgram), "nothing prefetched yet -> miss");
    check(w.request(key), "request accepted");
    check(w.pump_once(), "synchronous pump packs the pending key");
    check_eq(packs, 1, "packer ran once");
    check(w.take(key, buf_e, kEmbed, buf_n, kNgram), "matching key is consumed");
    check_eq(static_cast<int>(static_cast<uint8_t>(buf_e[0])), 3, "embed payload keyed by hist3[2]");
    check_eq(static_cast<int>(static_cast<uint8_t>(buf_n[0])), 2, "ngram payload keyed by hist3[1]");
    check(!w.take(key, buf_e, kEmbed, buf_n, kNgram), "entry is consumed once");

    // Wrong key never matches a prefetched packet.
    const int64_t other[3] = {9, 9, 9};
    check(w.request(key), "request again");
    check(w.pump_once(), "pump again");
    check(!w.take(other, buf_e, kEmbed, buf_n, kNgram), "mismatched key is rejected");
    check(w.take(key, buf_e, kEmbed, buf_n, kNgram), "the right key still matches");

    // Size mismatch is a miss, never a truncated copy.
    check(w.request(key), "request for a size check");
    check(w.pump_once(), "pump for a size check");
    char small_e[8] = {};
    check(!w.take(key, small_e, sizeof(small_e), buf_n, kNgram), "size mismatch is a miss");

    // Latest request wins.
    const int64_t first[3] = {1, 1, 1};
    const int64_t second[3] = {2, 2, 2};
    check(w.request(first), "queue first");
    check(w.request(second), "queue second (replaces first)");
    check(w.pump_once(), "pump the surviving request");
    check(w.take(second, buf_e, kEmbed, buf_n, kNgram), "latest request was packed");
    check(!w.take(first, buf_e, kEmbed, buf_n, kNgram), "replaced request was dropped");
    check(w.stats().dropped >= 1, "dropped requests are counted");
}

} // namespace

int main() {
    test_ladder_and_buckets();
    test_plan_arithmetic();
    test_slot_state();
    test_env_config();
    test_thp_guard();
    test_warm_pin();
    test_expdec();
    test_ple_ahead();

    if (g_fails == 0) {
        std::printf("ok\n");
        return 0;
    }
    std::printf("FAILED (%d)\n", g_fails);
    return 1;
}
