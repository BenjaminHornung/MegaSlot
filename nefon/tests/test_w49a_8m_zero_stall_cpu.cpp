// Standalone pure-CPU unit test for Wave-49A (0% GPU, no CUDA required).
// Build & run:
//   g++ -O2 -std=c++20 -Wall -Wextra -pthread -Inefon/include nefon/tests/test_w49a_8m_zero_stall_cpu.cpp -o /tmp/test_w49a

#include "nemochonk_engine.hpp"
#include "nemochonk_mflashkv.hpp"

#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <vector>

namespace mf = hf::nemochonk::mflashkv;

static int g_pass = 0;
static int g_fail = 0;

static void expect(bool ok, const char* msg) {
    if (ok) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s\n", msg);
    }
}

static void test_two_tier_state_machine() {
    constexpr int k8M = 8388608;
    constexpr int k1M = 1048576;
    constexpr size_t kIdxRow = 72u;
    constexpr size_t kKvRow = 256u;
    constexpr size_t kReserve = 920ULL << 20;
    constexpr size_t kPinnedCap = 6ULL << 30;
    constexpr size_t kPinnedBase = 224ULL << 20; // 96 MiB bounces + 128 MiB slack

    // 1. Default opt-in OFF (req=0) keeps pure pageable mode.
    {
        mf::TwoTierHotStateMachine sm;
        const int got = sm.arm(k8M, 0, 2048ULL << 20, kReserve, kIdxRow, kKvRow, 8, 8,
                               kPinnedBase, kPinnedCap, /*slab_mode=*/false);
        expect(got == 0 && !sm.armed && !sm.active && sm.pageable_runtime_active(true),
               "2-tier req=0 stays pure pageable");
        expect(sm.active_row_cap(k8M) == k8M, "2-tier req=0 active_row_cap == max_seq");
    }

    // 2. Full 262,144 Hot-VRAM -> Spill at 262,145 -> Rollback hysteresis -> Reset -> Hot-VRAM.
    {
        mf::TwoTierHotStateMachine sm;
        const int got = sm.arm(k8M, 262144, 1400ULL << 20, kReserve, kIdxRow, kKvRow, 8, 8,
                               kPinnedBase, kPinnedCap, /*slab_mode=*/false);
        expect(got == 262144 && sm.armed && sm.active && !sm.spilled, "2-tier arms 262144");
        expect(!sm.pageable_runtime_active(true), "2-tier Hot hides pageable runtime");
        expect(sm.active_row_cap(k8M) == 262144, "2-tier Hot row cap == 262144");
        expect(!sm.needs_spill(262144), "2-tier does not spill at exact 262144 boundary");
        expect(sm.needs_spill(262145), "2-tier spills at 262145");

        sm.mark_spilled();
        expect(!sm.active && sm.spilled && sm.spill_count == 1u, "2-tier spilled state");
        expect(sm.pageable_runtime_active(true), "2-tier spilled enables pageable runtime");
        expect(sm.active_row_cap(k8M) == k8M, "2-tier spilled row cap == 8M");

        // Rollback hysteresis: never un-spills mid-sequence.
        sm.on_rollback(1024);
        expect(!sm.active && sm.spilled, "2-tier rollback stays spilled (hysteresis)");

        // Session reset returns cleanly to Hot-VRAM.
        const bool restored = sm.on_reset();
        expect(restored && sm.active && !sm.spilled && sm.active_row_cap(k8M) == 262144,
               "2-tier reset restores Hot-VRAM");
        expect(!sm.pageable_runtime_active(true), "2-tier post-reset hides pageable runtime");

        // Second spill increments spill_count cleanly.
        sm.mark_spilled();
        expect(sm.spill_count == 2u && sm.spilled, "2-tier second spill increments count");
    }

    // 3. Auto-step-down when VRAM arena headroom is tight (never OOMs).
    {
        mf::TwoTierHotStateMachine sm;
        // 262144 idx = 144 MiB; 131072 idx = 72 MiB; 65536 idx = 36 MiB.
        const size_t free_for_128k = kReserve + (100ULL << 20);
        const int got128 = sm.arm(k8M, 262144, free_for_128k, kReserve, kIdxRow, kKvRow, 8, 8,
                                  kPinnedBase, kPinnedCap, false);
        expect(got128 == 131072, "2-tier steps down 262144 -> 131072 on tight VRAM");

        const size_t free_for_64k = kReserve + (40ULL << 20);
        const int got64 = sm.arm(k8M, 262144, free_for_64k, kReserve, kIdxRow, kKvRow, 8, 8,
                                 kPinnedBase, kPinnedCap, false);
        expect(got64 == 65536, "2-tier steps down 262144 -> 65536 on tighter VRAM");

        const size_t free_too_small = kReserve + (16ULL << 20);
        const int got0 = sm.arm(k8M, 262144, free_too_small, kReserve, kIdxRow, kKvRow, 8, 8,
                                kPinnedBase, kPinnedCap, false);
        expect(got0 == 0 && !sm.armed && sm.pageable_runtime_active(true),
               "2-tier falls back to pure pageable when <64K fits");
    }

    // At each exact budget the rung fits, one byte less must step down.
    {
        mf::TwoTierHotStateMachine sm;
        const int rows[] = {524288, 393216, 262144, 131072, 65536, 0};
        for (int i = 0; rows[i]; ++i) {
            const size_t arena = kReserve + 8 * kIdxRow * rows[i];
            const size_t pinned = kPinnedCap - 8 * kKvRow * rows[i];
            auto choose = [&](size_t free, size_t used) {
                return sm.arm(k8M, 524288, free, kReserve, kIdxRow, kKvRow, 8, 8, used, kPinnedCap, false);
            };
            expect(choose(arena, pinned) == rows[i], "exact arena and pinned budgets fit");
            expect(choose(arena - 1, pinned) == rows[i + 1], "one byte short in arena");
            expect(choose(arena, pinned + 1) == rows[i + 1], "one byte short in pinned budget");
        }
        expect(sm.arm(k8M, 327680, 2ULL << 30, kReserve, kIdxRow, kKvRow, 8, 8,
                      kPinnedBase, kPinnedCap, false) == 327680, "honor intermediate opt-in");
        expect(sm.arm(k8M, 524288, 2ULL << 30, kReserve, kIdxRow, kKvRow, 8, 8,
                      SIZE_MAX, kPinnedCap, false) == 0, "pinned budget cannot wrap");
    }

    // 4. Pinned-host cap step-down.
    {
        mf::TwoTierHotStateMachine sm;
        // 262144 kv = 512 MiB; 131072 kv = 256 MiB.
        const int got = sm.arm(k8M, 262144, 2048ULL << 20, kReserve, kIdxRow, kKvRow, 8, 8,
                               kPinnedCap - (300ULL << 20), kPinnedCap, false);
        expect(got == 131072, "2-tier steps down on pinned host cap");
    }

    // 5. Disabled on batch_slab_mode and max_seq <= 1M.
    {
        mf::TwoTierHotStateMachine sm;
        expect(sm.arm(k8M, 262144, 2048ULL << 20, kReserve, kIdxRow, kKvRow, 8, 8,
                      kPinnedBase, kPinnedCap, /*slab_mode=*/true) == 0,
               "2-tier disabled in batch_slab_mode");
        expect(sm.arm(k1M, 262144, 2048ULL << 20, kReserve, kIdxRow, kKvRow, 8, 8,
                      kPinnedBase, kPinnedCap, /*slab_mode=*/false) == 0,
               "2-tier disabled for max_seq <= 1M");
    }

    // 6. Hot-tier data copy integrity simulation (Hot KV/idx -> spill -> reset -> reuse).
    {
        constexpr int n_l = 2;
        constexpr int hot_rows = 512;
        constexpr int spill_rows = 1024;
        std::vector<uint8_t> hot_kv(size_t(n_l) * hot_rows * kKvRow);
        std::vector<uint8_t> pg_kv(size_t(n_l) * spill_rows * kKvRow, 0u);
        for (size_t i = 0; i < hot_kv.size(); ++i) hot_kv[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xFFu);
        const int valid = 384;
        mf::PersistentSpinWorkerPool pool(4u, 50u);
        struct CopyCtx {
            const uint8_t* src;
            uint8_t* dst;
            size_t src_lb, dst_lb, rb;
            int rows;
        } ctx{hot_kv.data(), pg_kv.data(), size_t(hot_rows) * kKvRow, size_t(spill_rows) * kKvRow, kKvRow, valid};
        pool.dispatch_range(size_t(n_l), [](void* raw, size_t /*wid*/, size_t beg, size_t end) {
            const auto& c = *static_cast<const CopyCtx*>(raw);
            for (size_t l = beg; l < end; ++l) {
                std::memcpy(c.dst + l * c.dst_lb, c.src + l * c.src_lb, size_t(c.rows) * c.rb);
            }
        }, &ctx);
        bool ok = true;
        for (int l = 0; l < n_l && ok; ++l) {
            ok = (std::memcmp(
                pg_kv.data() + size_t(l) * spill_rows * kKvRow,
                hot_kv.data() + size_t(l) * hot_rows * kKvRow,
                size_t(valid) * kKvRow) == 0);
        }
        expect(ok, "2-tier spill KV copy is bit-exact across layers");
    }
}

static void test_shorter_second_spill() {
    mf::TwoTierHotStateMachine sm;
    const int limit = sm.arm(8388608, 262144, 2ULL << 30, 920ULL << 20, 72, 256,
                             8, 8, 0, 6ULL << 30, false);
    expect(limit == 262144, "rearm fixture has a hot tier");
    expect(sm.prefill_step(limit, limit - 8191, 8192) == 8191, "clip before alignment");
    expect(sm.prefill_step(limit, limit - 1, 8192) == 1, "last hot row uses forward_chunk");
    expect(sm.prefill_step(limit, limit - 512, 128) == 128, "respect earlier snapshot");
    expect(sm.prefill_step(limit, limit, 8192) == 8192, "make progress at the spill boundary");

    mf::MFlashClockPageCache cache(4);
    mf::MFlashLookaheadPredictor predictor;
    mf::MFlashPageIndex index(4);
    std::vector<int32_t> built{4};
    std::vector<uint8_t> has_query{1};
    const auto reused = mf::make_slot_page_key(0, 0, 0);
    const auto tail = mf::make_slot_page_key(0, 0, 3);
    float q[4 * mf::kIndexDim] = {1.0f}, w[4] = {1.0f};
    float high[mf::kIndexDim] = {10.0f};
    sm.mark_spilled();
    index.set_from_f32(3, high);
    cache.reserve_slot(reused, false);
    cache.reserve_slot(tail, false);
    predictor.record_actual_query(0, high);
    mf::reset_sequence_pages(cache, predictor, built, has_query);
    expect(sm.on_reset() && !sm.needs_spill(limit) && sm.needs_spill(limit + 1), "reset rearms boundary");
    float blended[mf::kIndexDim]{};
    predictor.blend_query(0, q, blended);
    expect(!built[0] && !has_query[0] && blended[0] == 1.0f, "reset clears page and query history");
    expect(cache.lookup_and_pin(tail) == mf::kInvalidSlot, "reset evicts old tail");
    sm.mark_spilled();
    bool hit = true;
    const auto slot = cache.reserve_slot(reused, false, &hit);
    expect(sm.spill_count == 2 && slot != mf::kInvalidSlot && !hit, "reused page requires fresh data");
    index.set_from_f32(0, q);
    built[0] = 1;
    // A speculative tail can still be resident after rollback. It scores 10x
    // higher, so filtering after top-1 would leave no valid page at all.
    cache.reserve_slot(tail, false);
    uint32_t winner = mf::kInvalidPageId;
    const auto n = cache.reselect_in_cache_relu_4head(
        0, 0, q, w, &index, 1, &winner, nullptr, 0.0f, nullptr, 0, nullptr, built[0]);
    expect(n == 1 && winner == 0, "stale tail cannot displace live page in shorter second spill");
}

static void test_persistent_spin_pool() {
    const size_t thread_counts[] = {1u, 2u, 4u, 8u, 16u};
    const uint32_t spins[] = {0u, 50u, 200u};
    const size_t sizes[] = {0u, 1u, 7u, 16u, 127u, 2048u};

    for (size_t nt : thread_counts) {
        for (uint32_t sp : spins) {
            mf::PersistentSpinWorkerPool pool(nt, sp);
            bool all_range_ok = true;
            bool all_atomic_ok = true;
            for (size_t n : sizes) {
                std::vector<uint64_t> out(n, 0u);
                std::vector<uint32_t> hits(n, 0u);
                struct Ctx {
                    uint64_t* out;
                    uint32_t* hits;
                } ctx{out.data(), hits.data()};

                pool.dispatch_range(n, [](void* raw, size_t /*wid*/, size_t beg, size_t end) {
                    auto& c = *static_cast<Ctx*>(raw);
                    for (size_t i = beg; i < end; ++i) {
                        c.out[i] = uint64_t(i) * 2654435761ULL + 17ULL;
                        c.hits[i] += 1u;
                    }
                }, &ctx);
                for (size_t i = 0; i < n; ++i) {
                    if (out[i] != uint64_t(i) * 2654435761ULL + 17ULL || hits[i] != 1u) {
                        all_range_ok = false;
                    }
                }

                std::fill(out.begin(), out.end(), 0u);
                std::fill(hits.begin(), hits.end(), 0u);
                pool.dispatch_atomic(n, [](void* raw, size_t /*wid*/, size_t i) {
                    auto& c = *static_cast<Ctx*>(raw);
                    c.out[i] = uint64_t(i) * 40503ULL + 99ULL;
                    c.hits[i] += 1u;
                }, &ctx);
                for (size_t i = 0; i < n; ++i) {
                    if (out[i] != uint64_t(i) * 40503ULL + 99ULL || hits[i] != 1u) {
                        all_atomic_ok = false;
                    }
                }
            }
            expect(all_range_ok, "spin pool dispatch_range parity & single-hit");
            expect(all_atomic_ok, "spin pool dispatch_atomic parity & single-hit");
        }
    }

    // Rapid back-to-back stress (1000 dispatches x 8 items = 8M/MQA decode cadence).
    mf::PersistentSpinWorkerPool stress(8u, 200u);
    std::atomic<uint64_t> total{0u};
    for (int step = 0; step < 1000; ++step) {
        std::atomic<uint64_t>* tp = &total;
        stress.dispatch_atomic(8u, [](void* raw, size_t /*wid*/, size_t i) {
            static_cast<std::atomic<uint64_t>*>(raw)->fetch_add(i + 1u, std::memory_order_relaxed);
        }, tp);
    }
    expect(total.load() == 1000ULL * 36ULL, "spin pool 1000x8 stress sum exact (36000)");
    expect(stress.total_dispatches() == 1000u, "spin pool dispatch counter exact");
}

static void test_append_ring_order() {
    // Verify 4-slot ring wraps FIFO without dropping or reordering rows.
    constexpr int kSlots = 4;
    constexpr int kRowBytes = 16;
    struct Slot { bool active = false; int dst_past = 0; int M = 0; uint8_t data[kRowBytes * 4]{}; };
    Slot ring[kSlots];
    std::vector<uint8_t> backing(kRowBytes * 128, 0u);
    uint32_t cursor = 0u;
    auto flush_slot = [&](int s) {
        if (!ring[s].active) return;
        std::memcpy(backing.data() + size_t(ring[s].dst_past) * kRowBytes,
                    ring[s].data, size_t(ring[s].M) * kRowBytes);
        ring[s].active = false;
    };
    int pos = 0;
    for (int step = 0; step < 30; ++step) {
        const int M = (step % 3) + 1;
        const int s = int(cursor & (kSlots - 1));
        cursor = (cursor + 1u) & (kSlots - 1);
        flush_slot(s);
        ring[s].active = true;
        ring[s].dst_past = pos;
        ring[s].M = M;
        for (int m = 0; m < M; ++m) {
            std::memset(ring[s].data + size_t(m) * kRowBytes, (pos + m) & 0xFF, kRowBytes);
        }
        pos += M;
    }
    for (int i = 0; i < kSlots; ++i) flush_slot(int((cursor + i) & (kSlots - 1)));
    bool ok = true;
    for (int p = 0; p < pos && ok; ++p) {
        for (int b = 0; b < kRowBytes; ++b) {
            if (backing[size_t(p) * kRowBytes + b] != static_cast<uint8_t>(p & 0xFF)) {
                ok = false;
                break;
            }
        }
    }
    expect(ok, "4-slot append ring wraps FIFO with zero lost/corrupted rows");
}

// ---------------------------------------------------------------------------
// W51: pure policy helpers from nemochonk_engine.hpp (0% GPU)
//   - bounded turn leases for pinned prefix blocks (NEFON_PREFIX_PIN_LEASE_TURNS)
//   - boilerplate prefix-hit gate (NEFON_PREFIX_MIN_HIT_TOKENS)
//   - bulk DSA-MQA VRAM stage eligibility (NEFON_DSA_MQA_VRAM_STAGE)
//   - MFlashKV cache auto-size (NEFON_MFLASHKV_CACHE_MIB)
// ---------------------------------------------------------------------------
static void test_w51_prefix_pin_lease_and_min_hit() {
    using Eng = hf::nemochonk::NemoChonkEngine;
    // Lease 16: a pin stamped at turn 1 survives 15 later pin calls and is released at turn 17.
    expect(!Eng::prefix_pin_lease_expired(1, 16, 16), "lease: pin from turn 1 still held at turn 16");
    expect(Eng::prefix_pin_lease_expired(1, 17, 16), "lease: pin from turn 1 released at turn 17");
    expect(Eng::prefix_pin_lease_expired(5, 21, 16), "lease: pin from turn 5 released at turn 21");
    expect(!Eng::prefix_pin_lease_expired(21, 21, 16), "lease: a pin stamped this turn is never released");
    expect(!Eng::prefix_pin_lease_expired(0, 1ull << 40, 0), "lease 0 = legacy permanent pins");
    expect(!Eng::prefix_pin_lease_expired(0, 1ull << 40, -3), "negative lease behaves as legacy");
    expect(Eng::resolve_prefix_pin_lease_turns(nullptr) == 16, "lease default 16");
    expect(Eng::resolve_prefix_pin_lease_turns("") == 16, "lease empty -> default");
    expect(Eng::resolve_prefix_pin_lease_turns("0") == 0, "lease 0 = legacy");
    expect(Eng::resolve_prefix_pin_lease_turns("-7") == 0, "negative lease clamps to 0 (legacy)");
    expect(Eng::resolve_prefix_pin_lease_turns(" 64 ") == 64, "lease parses with whitespace");
    expect(Eng::resolve_prefix_pin_lease_turns("abc") == 16, "lease garbage -> default");
    expect(Eng::resolve_prefix_pin_lease_turns("99999999") == 1000000, "lease clamps to 1e6");

    // Min-hit gate (nefon v0.6.6 7cb1dd5 port): default 128, 0 = legacy.
    expect(Eng::apply_prefix_min_hit_tokens(127, 128) == 0, "min-hit: 127-token boilerplate hit ignored");
    expect(Eng::apply_prefix_min_hit_tokens(128, 128) == 128, "min-hit: 128-token hit kept");
    expect(Eng::apply_prefix_min_hit_tokens(0, 128) == 0, "min-hit: zero stays zero");
    expect(Eng::apply_prefix_min_hit_tokens(31, 0) == 31, "min-hit 0 = legacy (31-token hit kept)");
    expect(Eng::resolve_prefix_min_hit_tokens(nullptr) == 128, "min-hit default 128");
    expect(Eng::resolve_prefix_min_hit_tokens("0") == 0, "min-hit 0 = legacy");
    expect(Eng::resolve_prefix_min_hit_tokens("512") == 512, "min-hit parses 512");
    expect(Eng::resolve_prefix_min_hit_tokens("-4") == 0, "min-hit negative clamps to 0");
    expect(Eng::resolve_prefix_min_hit_tokens("x") == 128, "min-hit garbage -> default");
}

static void test_w51_mqa_vram_stage_and_mflashkv_autosize() {
    using Eng = hf::nemochonk::NemoChonkEngine;
    constexpr size_t kRow = 256;
    constexpr size_t kCap116MiB = 116ull << 20;  // d_scratch_bf16_ pool on the champion build
    constexpr size_t kRows138K = 138240;         // 138K prompt: 34.0 MB
    constexpr size_t kRows524K = 524288;         // 524K prompt: 134.2 MB
    auto elig = [&](int env, bool host, bool pg, int m, bool sparse, bool have, bool pf, bool cap,
                    size_t rows, size_t cap_bytes) {
        return Eng::mqa_vram_stage_eligible(env, host, pg, m, sparse, have, pf, cap, rows, kRow, cap_bytes);
    };
    expect(elig(-1, true, false, 2048, true, true, false, false, kRows138K, kCap116MiB),
           "stage: auto-on for zero-copy host KV, 138K fits the 116 MiB pool");
    expect(!elig(-1, true, false, 2048, true, true, false, false, kRows524K, kCap116MiB),
           "stage: 524K visible rows exceed d_scratch_bf16_ -> clean fallback");
    expect(elig(-1, true, false, 2048, true, true, false, false, kRows524K, 292ull << 20),
           "stage: 524K fits only a 292.5 MiB pool");
    expect(!elig(0, true, false, 2048, true, true, false, false, kRows138K, kCap116MiB),
           "stage: NEFON_DSA_MQA_VRAM_STAGE=0 opts out");
    expect(elig(1, true, false, 2048, true, true, false, false, kRows138K, kCap116MiB),
           "stage: =1 forces on under the same guards");
    expect(!elig(-1, false, false, 2048, true, true, false, false, kRows138K, kCap116MiB),
           "stage: VRAM-resident KV never stages");
    expect(!elig(-1, true, true, 2048, true, true, false, false, kRows138K, kCap116MiB),
           "stage: pageable 8M path keeps its own staging");
    expect(!elig(-1, true, false, 15, true, true, false, false, kRows138K, kCap116MiB),
           "stage: M<16 skipped");
    expect(elig(-1, true, false, 16, true, true, false, false, kRows138K, kCap116MiB),
           "stage: M=16 allowed");
    expect(!elig(-1, true, false, 2048, false, true, false, false, kRows138K, kCap116MiB),
           "stage: dense (non-sparse) MQA skipped");
    expect(!elig(-1, true, false, 2048, true, false, false, false, kRows138K, kCap116MiB),
           "stage: no scratch -> fallback");
    expect(!elig(-1, true, false, 2048, true, true, true, false, kRows138K, kCap116MiB),
           "stage: KV prefetch active -> never overwrite");
    expect(!elig(-1, true, false, 2048, true, true, false, true, kRows138K, kCap116MiB),
           "stage: graph capture -> no memcpy");
    expect(!Eng::mqa_vram_stage_eligible(-1, true, false, 2048, true, true, false, false, 16, 0, kCap116MiB),
           "stage: row_bytes 0 rejected (no division)");
    expect(elig(-1, true, false, 2048, true, true, false, false, kCap116MiB / kRow, kCap116MiB),
           "stage: exact-fit row count allowed");
    expect(!elig(-1, true, false, 2048, true, true, false, false, kCap116MiB / kRow + 1, kCap116MiB),
           "stage: one row over the cap rejected");

    // MFlashKV cache auto-size: unset => 128 on >= 32 GiB, else 64; explicit wins; clamp [8, 512].
    expect(Eng::mflashkv_cache_mib_from_env(nullptr, 47ull << 30) == 128, "mflashkv: unset on 47 GiB -> 128");
    expect(Eng::mflashkv_cache_mib_from_env("", 32ull << 30) == 128, "mflashkv: unset on exactly 32 GiB -> 128");
    expect(Eng::mflashkv_cache_mib_from_env(nullptr, (32ull << 30) - 1) == 64, "mflashkv: unset below 32 GiB -> 64");
    expect(Eng::mflashkv_cache_mib_from_env(nullptr, 0) == 64, "mflashkv: unknown host RAM -> 64");
    expect(Eng::mflashkv_cache_mib_from_env("256", 47ull << 30) == 256, "mflashkv: explicit 256 wins");
    expect(Eng::mflashkv_cache_mib_from_env("2", 47ull << 30) == 8, "mflashkv: clamps to 8");
    expect(Eng::mflashkv_cache_mib_from_env("9999", 0) == 512, "mflashkv: clamps to 512");
    expect(Eng::mflashkv_cache_mib_from_env("abc", 47ull << 30) == 64, "mflashkv: garbage -> legacy default 64");
}

int main() {
    test_two_tier_state_machine();
    test_shorter_second_spill();
    test_persistent_spin_pool();
    test_append_ring_order();
    test_w51_prefix_pin_lease_and_min_hit();
    test_w51_mqa_vram_stage_and_mflashkv_autosize();
    std::printf("== test_w49a_8m_zero_stall_cpu: %d passed, %d failed ==\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
