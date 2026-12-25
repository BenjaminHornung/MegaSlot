/*
 * test_pageable_tiled_gather.cpp
 * ==============================
 * 0% GPU unit test suite & real Ryzen 9 7950X3D DDR5 gather benchmark for
 * nefon/include/nemochonk_pageable_gather.hpp (Breakthrough B).
 *
 * Build & run in WSL2 (0% GPU):
 *   HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" \
 *     g++ -O3 -std=c++20 -march=native -pthread -Wall -Wextra -Werror \
 *       -Inefon/include nefon/tests/test_pageable_tiled_gather.cpp \
 *       -o /tmp/w23_b_test && /tmp/w23_b_test
 */

#include "nemochonk_pageable_gather.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#endif

// ============================================================================
// Global Allocation Counter (proves ZERO heap allocations on hot path)
// ============================================================================

namespace {

std::atomic<bool>        g_track_allocs{false};
std::atomic<std::size_t> g_alloc_count{0};

} // namespace

#if defined(__GNUC__) || defined(__clang__)
#define TEST_NOINLINE __attribute__((noinline))
#else
#define TEST_NOINLINE
#endif

TEST_NOINLINE void* operator new(std::size_t size) {
    if (g_track_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    }
    void* p = std::malloc(size == 0 ? 1 : size);
    if (!p) throw std::bad_alloc{};
    return p;
}

TEST_NOINLINE void* operator new[](std::size_t size) {
    if (g_track_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    }
    void* p = std::malloc(size == 0 ? 1 : size);
    if (!p) throw std::bad_alloc{};
    return p;
}

TEST_NOINLINE void operator delete(void* p) noexcept { std::free(p); }
TEST_NOINLINE void operator delete[](void* p) noexcept { std::free(p); }
TEST_NOINLINE void operator delete(void* p, std::size_t) noexcept { std::free(p); }
TEST_NOINLINE void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

// ============================================================================
// Helpers
// ============================================================================

namespace pg = hf::nemochonk::pageable_gather;

static void require_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
        std::exit(1);
    }
}
#define REQUIRE(x) require_impl((x), #x, __LINE__)

// Deterministic, fast, collision-resistant 240 B (or generic) row filler.
static void fill_synthetic_kv_rows(
    std::vector<uint8_t>& buf,
    std::size_t num_rows,
    std::size_t row_bytes,
    uint64_t seed)
{
    buf.resize(num_rows * row_bytes);
    const std::size_t n_u64 = row_bytes / 8u;
    const std::size_t tail = row_bytes % 8u;
    for (std::size_t r = 0; r < num_rows; ++r) {
        uint8_t* dst = buf.data() + r * row_bytes;
        uint64_t h = seed ^ (static_cast<uint64_t>(r) * 0x9E3779B97F4A7C15ULL);
        for (std::size_t w = 0; w < n_u64; ++w) {
            h += 0xD1B54A32D192ED03ULL;
            uint64_t z = h;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            z ^= (z >> 31);
            std::memcpy(dst + w * 8u, &z, 8u);
        }
        for (std::size_t b = 0; b < tail; ++b) {
            dst[n_u64 * 8u + b] = static_cast<uint8_t>((r * 37u + b * 13u + seed) & 0xFFu);
        }
    }
}

// Fast parallel fill for large benchmark buffers (1.92 GiB).
static void fill_synthetic_kv_rows_parallel(
    uint8_t* buf,
    std::size_t num_rows,
    std::size_t row_bytes,
    uint64_t seed,
    pg::GatherThreadPool& pool)
{
    pool.parallel_for(num_rows, 4096u, [&](std::size_t, std::size_t begin, std::size_t end) {
        for (std::size_t r = begin; r < end; ++r) {
            uint8_t* dst = buf + r * row_bytes;
            uint64_t x = seed ^ (static_cast<uint64_t>(r) * 0x9E3779B97F4A7C15ULL);
            // Stamp row index across every 64 B cache line + unique values.
            for (std::size_t off = 0; off < row_bytes; off += 8u) {
                x = (x ^ (x >> 12)) ^ ((x << 25) & 0xFFFFFFFFFFFFFFFFULL);
                const std::size_t rem = std::min<std::size_t>(8u, row_bytes - off);
                if (rem == 8u) {
                    std::memcpy(dst + off, &x, 8u);
                } else {
                    std::memcpy(dst + off, &x, rem);
                }
            }
        }
    });
}

// Generates realistic causal-locality DSA Top-K indices:
// - 32 sink tokens at [0..32)
// - 1,024-token sliding local window ending at row_pos (heavy overlap across queries)
// - Remaining ~992 tokens sampled from a Zipf-like shared hot anchor set + sparse long-range
static void generate_causal_zipf_topk(
    std::vector<int32_t>& out_idx,
    std::vector<int32_t>& out_counts,
    int M,
    int topk,
    int past_len,
    uint64_t seed)
{
    out_idx.assign(static_cast<std::size_t>(M) * static_cast<std::size_t>(topk), -1);
    out_counts.assign(static_cast<std::size_t>(M), topk);
    std::mt19937_64 rng(seed);

    // Precompute a shared pool of 8,192 Zipf-weighted global anchors in [32, max(64, past_len)).
    const int anchor_hi = std::max(64, past_len);
    std::vector<int32_t> anchors(8192);
    for (std::size_t i = 0; i < anchors.size(); ++i) {
        anchors[i] = static_cast<int32_t>(32 + (rng() % static_cast<uint64_t>(anchor_hi - 32)));
    }
    // Power-law skew over anchor indices so queries heavily share top anchors.
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    for (int m = 0; m < M; ++m) {
        const int row_pos = past_len + m + 1;
        int32_t* row = out_idx.data() + static_cast<std::size_t>(m) * static_cast<std::size_t>(topk);
        if (row_pos <= topk) {
            for (int j = 0; j < row_pos; ++j) row[j] = j;
            out_counts[static_cast<std::size_t>(m)] = row_pos;
            continue;
        }
        int j = 0;
        const int n_sink = std::min(32, topk);
        for (int s = 0; s < n_sink && j < topk; ++s) {
            row[j++] = s;
        }
        const int win = std::min({1024, row_pos - n_sink, topk - j});
        const int win_start = row_pos - win;
        for (int t = 0; t < win && j < topk; ++t) {
            row[j++] = win_start + t;
        }
        while (j < topk) {
            const double r = u01(rng);
            if (r < 0.98) {
                // Zipf-like pick skewed strongly toward early anchors.
                const double z = std::pow(u01(rng), 3.0);
                const std::size_t a_idx = std::min<std::size_t>(
                    anchors.size() - 1u, static_cast<std::size_t>(z * static_cast<double>(anchors.size())));
                const int32_t cand = anchors[a_idx];
                row[j++] = (cand < row_pos) ? cand : static_cast<int32_t>(rng() % static_cast<uint64_t>(row_pos));
            } else {
                row[j++] = static_cast<int32_t>(rng() % static_cast<uint64_t>(row_pos));
            }
        }
        out_counts[static_cast<std::size_t>(m)] = topk;
    }
}

static void generate_disjoint_random_topk(
    std::vector<int32_t>& out_idx,
    int M,
    int topk,
    int total_rows,
    uint64_t seed)
{
    REQUIRE(static_cast<std::size_t>(M) * static_cast<std::size_t>(topk) <= static_cast<std::size_t>(total_rows));
    std::vector<int32_t> perm(static_cast<std::size_t>(total_rows));
    for (int i = 0; i < total_rows; ++i) perm[static_cast<std::size_t>(i)] = i;
    std::mt19937_64 rng(seed);
    std::shuffle(perm.begin(), perm.end(), rng);
    out_idx.assign(perm.begin(), perm.begin() + static_cast<std::ptrdiff_t>(M) * static_cast<std::ptrdiff_t>(topk));
}

// Verifies 100% bit-exact gathered payloads for every valid (m, j) in tile.
static void verify_tile_bit_exact(
    const pg::PageableTiledGatherPlanner& planner,
    const pg::TilePlan& plan,
    const int32_t* orig_topk,
    const int32_t* orig_counts,
    int topk_stride,
    int topk_cap,
    int max_total_pos,
    const uint8_t* src_kv,
    const uint8_t* bounce_half,
    std::size_t row_bytes)
{
    const auto touched = planner.touched_rows();
    const auto remap = planner.remap_topk();
    const auto counts = planner.tile_counts();
    REQUIRE(static_cast<int>(touched.size()) == plan.unique_cnt);
    REQUIRE(static_cast<int>(counts.size()) == plan.tile_m);
    REQUIRE(remap.size() == static_cast<std::size_t>(plan.tile_m) * static_cast<std::size_t>(topk_stride));

    for (int lm = 0; lm < plan.tile_m; ++lm) {
        const int gm = plan.start_m + lm;
        int row_k = (orig_counts != nullptr) ? orig_counts[gm] : topk_cap;
        if (row_k < 0) row_k = 0;
        if (row_k > topk_cap) row_k = topk_cap;

        const int32_t* src_ids = orig_topk + static_cast<std::size_t>(gm) * static_cast<std::size_t>(topk_stride);
        const int32_t* rem_ids = remap.data() + static_cast<std::size_t>(lm) * static_cast<std::size_t>(topk_stride);

        int expected_out_k = 0;
        for (int j = 0; j < row_k; ++j) {
            const int32_t g_id = src_ids[j];
            if (g_id < 0 || g_id >= max_total_pos) continue;

            const int32_t loc_id = rem_ids[expected_out_k];
            REQUIRE(loc_id >= 0 && loc_id < plan.unique_cnt);
            REQUIRE(touched[static_cast<std::size_t>(loc_id)] == static_cast<uint32_t>(g_id));

            const uint8_t* direct_ptr = src_kv + static_cast<std::size_t>(g_id) * row_bytes;
            const uint8_t* gather_ptr = bounce_half + static_cast<std::size_t>(loc_id) * row_bytes;
            REQUIRE(std::memcmp(direct_ptr, gather_ptr, row_bytes) == 0);
            ++expected_out_k;
        }
        REQUIRE(counts[static_cast<std::size_t>(lm)] == expected_out_k);
    }
}

static double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

// ============================================================================
// Unit Tests
// ============================================================================

static void test_basics_and_zero_hot_allocs() {
    REQUIRE(pg::compute_bounce_half_rows(16ULL * 1024ULL * 1024ULL, 240u) == 34952);
    REQUIRE(pg::compute_bounce_half_rows(0u, 240u) == 0);
    REQUIRE(pg::compute_bounce_half_rows(16ULL * 1024ULL * 1024ULL, 0u) == 0);

    pg::PageableTiledGatherPlanner planner;
    REQUIRE(planner.host_bytes_allocated() == 0u);
    REQUIRE(planner.row_to_local_capacity() == 0u);

    constexpr int kSeq = 131072;
    constexpr int kM = 512;
    constexpr int kTopK = 2048;
    constexpr int kBounceRows = 34952;

    planner.ensure_capacity(kSeq, kM, kTopK);
    REQUIRE(planner.host_bytes_allocated() > 0u);
    const std::size_t bytes_after_init = planner.host_bytes_allocated();

    // Calling ensure_capacity with smaller values must not shrink or reallocate.
    planner.ensure_capacity(65536, 128, 1024);
    REQUIRE(planner.host_bytes_allocated() == bytes_after_init);

    pg::GatherThreadPool pool(8);
    std::vector<uint8_t> src_kv;
    fill_synthetic_kv_rows(src_kv, kSeq, pg::kDefaultK4V2RowBytes, 0x1234ULL);
    std::vector<uint8_t> bounce(static_cast<std::size_t>(kBounceRows) * pg::kDefaultK4V2RowBytes, 0);

    std::vector<int32_t> topk_idx, topk_cnt;
    generate_causal_zipf_topk(topk_idx, topk_cnt, kM, kTopK, kSeq - kM, 0xABCDULL);

    // Warm up once (including optional parallel planner scratch), then verify ZERO heap allocs.
    planner.ensure_parallel_scratch(static_cast<int>(pool.num_threads()), kBounceRows);
    auto p0 = planner.plan_next_tile(topk_idx.data(), topk_cnt.data(), kM, 0, kTopK, kTopK, kSeq, kBounceRows, &pool);
    pg::gather_planned_tile(planner, bounce.data(), src_kv.data(), pg::kDefaultK4V2RowBytes, pool);
    planner.reset_tile(&pool);
    REQUIRE(p0.tile_m > 0);

    std::atomic<int> qsum{0};
    g_alloc_count.store(0, std::memory_order_relaxed);
    g_track_allocs.store(true, std::memory_order_release);

    for (int iter = 0; iter < 4; ++iter) {
        int start = 0;
        while (start < kM) {
            auto plan = planner.plan_next_tile(
                topk_idx.data(), topk_cnt.data(), kM, start, kTopK, kTopK, kSeq, kBounceRows, &pool);
            pg::gather_rows_parallel(
                bounce.data(), src_kv.data(), planner.touched_rows_data(),
                plan.unique_cnt, pg::kDefaultK4V2RowBytes, pool);
            planner.reset_tile(&pool);
            start += plan.tile_m;
        }
        pg::ParallelIdxQueryHelper::run_parallel_queries(pool, kM, [&](int m) {
            qsum.fetch_add(m, std::memory_order_relaxed);
        });
    }

    g_track_allocs.store(false, std::memory_order_release);
    const std::size_t hot_allocs = g_alloc_count.load(std::memory_order_relaxed);
    REQUIRE(hot_allocs == 0u);
    REQUIRE(qsum.load() == 4 * (kM * (kM - 1) / 2));

    std::printf("[PASS] test_basics_and_zero_hot_allocs (hot_allocs=%zu, planner=%.2f MiB)\n",
                hot_allocs, static_cast<double>(bytes_after_init) / (1024.0 * 1024.0));
}

static void test_disjoint_random_worst_case(pg::GatherThreadPool& pool) {
    constexpr int kM = 100;
    constexpr int kTopK = 2048;
    constexpr int kBounceRows = 34952;
    constexpr int kTotalRows = 262144; // > 100 * 2048 = 204,800

    std::vector<uint8_t> src_kv;
    fill_synthetic_kv_rows(src_kv, kTotalRows, pg::kDefaultK4V2RowBytes, 0xBEEFULL);
    std::vector<uint8_t> bounce(2ULL * static_cast<std::size_t>(kBounceRows) * pg::kDefaultK4V2RowBytes, 0);

    std::vector<int32_t> topk_idx;
    generate_disjoint_random_topk(topk_idx, kM, kTopK, kTotalRows, 0xCAFEBABEULL);

    pg::PageableTiledGatherPlanner planner;
    planner.ensure_capacity(kTotalRows, kM, kTopK);

    // Verify both sequential and parallel planner paths (parallel rolls back cleanly on overflow!).
    for (int mode = 0; mode < 2; ++mode) {
        pg::GatherThreadPool* pp = (mode == 1) ? &pool : nullptr;
        int start = 0;
        int tile_idx = 0;
        while (start < kM) {
            auto plan = planner.plan_next_tile(
                topk_idx.data(), nullptr, kM, start, kTopK, kTopK, kTotalRows, kBounceRows, pp);
            const int expected_tile_m = std::min(kBounceRows / kTopK, kM - start);
            REQUIRE(expected_tile_m == 17 || start + expected_tile_m == kM);
            REQUIRE(plan.tile_m == expected_tile_m);
            REQUIRE(plan.unique_cnt == expected_tile_m * kTopK);

            uint8_t* half = bounce.data() + static_cast<std::size_t>(tile_idx & 1)
                          * static_cast<std::size_t>(kBounceRows) * pg::kDefaultK4V2RowBytes;
            pg::gather_rows_parallel(
                half, src_kv.data(), planner.touched_rows_data(),
                plan.unique_cnt, pg::kDefaultK4V2RowBytes, pool);

            verify_tile_bit_exact(
                planner, plan, topk_idx.data(), nullptr, kTopK, kTopK, kTotalRows,
                src_kv.data(), half, pg::kDefaultK4V2RowBytes);

            planner.reset_tile(pp);
            start += plan.tile_m;
            ++tile_idx;
        }
        REQUIRE(tile_idx == 6); // 5 * 17 + 15 = 100
    }
    std::printf("[PASS] test_disjoint_random_worst_case (seq+par fallback, tiles=6, full_tile_m=%d, exact)\n",
                kBounceRows / kTopK);
}

static void test_causal_locality(int total_rows, const char* label, pg::GatherThreadPool& pool) {
    constexpr int kM = 512;
    constexpr int kTopK = 2048;
    constexpr int kBounceRows = 34952;

    std::vector<uint8_t> src_kv;
    fill_synthetic_kv_rows(src_kv, static_cast<std::size_t>(total_rows), pg::kDefaultK4V2RowBytes,
                           0x55AA0000ULL ^ static_cast<uint64_t>(total_rows));
    std::vector<uint8_t> bounce(2ULL * static_cast<std::size_t>(kBounceRows) * pg::kDefaultK4V2RowBytes, 0);

    std::vector<int32_t> topk_idx, topk_cnt;
    generate_causal_zipf_topk(topk_idx, topk_cnt, kM, kTopK, total_rows - kM,
                              0x7777ULL ^ static_cast<uint64_t>(total_rows));

    pg::PageableTiledGatherPlanner planner;
    planner.ensure_capacity(total_rows, kM, kTopK);

    int tiles = 0;
    int max_u = 0;
    int total_u = 0;
    for (int mode = 0; mode < 2; ++mode) {
        pg::GatherThreadPool* pp = (mode == 1) ? &pool : nullptr;
        int start = 0;
        tiles = 0;
        max_u = 0;
        total_u = 0;
        while (start < kM) {
            auto plan = planner.plan_next_tile(
                topk_idx.data(), topk_cnt.data(), kM, start, kTopK, kTopK, total_rows, kBounceRows, pp);
            REQUIRE(plan.tile_m >= 17 || start + plan.tile_m == kM);
            REQUIRE(plan.unique_cnt <= kBounceRows);

            uint8_t* half = bounce.data() + static_cast<std::size_t>(tiles & 1)
                          * static_cast<std::size_t>(kBounceRows) * pg::kDefaultK4V2RowBytes;
            pg::gather_rows_parallel(
                half, src_kv.data(), planner.touched_rows_data(),
                plan.unique_cnt, pg::kDefaultK4V2RowBytes, pool);

            verify_tile_bit_exact(
                planner, plan, topk_idx.data(), topk_cnt.data(), kTopK, kTopK, total_rows,
                src_kv.data(), half, pg::kDefaultK4V2RowBytes);

            max_u = std::max(max_u, plan.unique_cnt);
            total_u += plan.unique_cnt;
            planner.reset_tile(pp);
            start += plan.tile_m;
            ++tiles;
        }
        REQUIRE(tiles <= 2);
    }
    std::printf("[PASS] test_causal_locality_%s (seq+par, M=%d, tiles=%d, total_unique=%d, max_tile_unique=%d, exact)\n",
                label, kM, tiles, total_u, max_u);
}

static void test_edge_cases_and_stale_reset(pg::GatherThreadPool& pool) {
    constexpr int kTotal = 4096;
    constexpr int kTopKCap = 128;
    constexpr int kStride = 160; // intentionally > topk_cap
    constexpr int kBounce = 512;

    std::vector<uint8_t> src_kv;
    fill_synthetic_kv_rows(src_kv, kTotal, pg::kDefaultK4V2RowBytes, 0xFACE1234ULL);
    std::vector<uint8_t> bounce(static_cast<std::size_t>(kBounce) * pg::kDefaultK4V2RowBytes, 0xAA);

    pg::PageableTiledGatherPlanner planner;
    planner.ensure_capacity(kTotal, 64, kTopKCap, kStride);

    // 1. Duplicates, negative sentinels, out-of-range, row_k==0, negative count, clamped > cap count.
    constexpr int kM = 6;
    std::vector<int32_t> idx(kM * kStride, -999);
    std::vector<int32_t> cnt = {8, 0, -5, 140, 5, 4};

    // Row 0: duplicates + negatives + out-of-range
    idx[0 * kStride + 0] = 10;
    idx[0 * kStride + 1] = -1;
    idx[0 * kStride + 2] = 42;
    idx[0 * kStride + 3] = 10; // duplicate
    idx[0 * kStride + 4] = kTotal; // OOR
    idx[0 * kStride + 5] = std::numeric_limits<int32_t>::min();
    idx[0 * kStride + 6] = std::numeric_limits<int32_t>::max();
    idx[0 * kStride + 7] = 42; // duplicate

    // Row 1: row_k == 0
    // Row 2: negative count (clamped to 0)
    // Row 3: count=140 clamped to kTopKCap=128 (mix of valid duplicates + invalid)
    for (int j = 0; j < kTopKCap; ++j) {
        idx[3 * kStride + j] = (j % 3 == 0) ? -7 : ((j % 5 == 0) ? 10 : (200 + (j % 16)));
    }
    for (int j = kTopKCap; j < 140; ++j) {
        idx[3 * kStride + j] = 999; // must be ignored because count clamps to kTopKCap
    }
    // Row 4: all invalid
    idx[4 * kStride + 0] = -1;
    idx[4 * kStride + 1] = kTotal + 1;
    idx[4 * kStride + 2] = kTotal + 2;
    idx[4 * kStride + 3] = -2;
    idx[4 * kStride + 4] = kTotal;
    // Row 5: single valid + duplicates
    idx[5 * kStride + 0] = 0;
    idx[5 * kStride + 1] = kTotal - 1;
    idx[5 * kStride + 2] = 0;
    idx[5 * kStride + 3] = 10;

    auto plan = planner.plan_next_tile(
        idx.data(), cnt.data(), kM, 0, kStride, kTopKCap, kTotal, kBounce);
    REQUIRE(plan.tile_m == kM);
    REQUIRE(planner.tile_counts()[0] == 4); // [10, 42, 10, 42]
    REQUIRE(planner.tile_counts()[1] == 0);
    REQUIRE(planner.tile_counts()[2] == 0);
    REQUIRE(planner.tile_counts()[4] == 0);
    REQUIRE(planner.tile_counts()[5] == 4); // [0, 4095, 0, 10]

    // Test custom ParallelDispatchHook path!
    int hook_calls = 0;
    pg::ParallelDispatchHook custom_hook{
        [](void* ctx, std::size_t count, std::size_t, pg::ParallelTaskFn task, void* task_ctx) {
            ++(*static_cast<int*>(ctx));
            task(task_ctx, 0, 0, count);
        },
        &hook_calls
    };
    pg::gather_rows_parallel(
        bounce.data(), src_kv.data(), planner.touched_rows_data(),
        plan.unique_cnt, pg::kDefaultK4V2RowBytes, custom_hook);
    REQUIRE(hook_calls == 1);

    verify_tile_bit_exact(
        planner, plan, idx.data(), cnt.data(), kStride, kTopKCap, kTotal,
        src_kv.data(), bounce.data(), pg::kDefaultK4V2RowBytes);

    // 2. Test forgetting reset_tile() -> auto-reset on next plan_next_tile()
    std::vector<int32_t> idx2(kStride, -1);
    idx2[0] = 77;
    idx2[1] = 88;
    int32_t cnt2 = 2;
    auto p_auto = planner.plan_next_tile(idx2.data(), &cnt2, 1, 0, kStride, kTopKCap, kTotal, kBounce);
    REQUIRE(p_auto.tile_m == 1 && p_auto.unique_cnt == 2);
    REQUIRE(planner.touched_rows()[0] == 77u && planner.touched_rows()[1] == 88u);
    planner.reset_tile();

    // 3. Test repeated tiles (20 disjoint tiles) and assert ZERO stale entries.
    for (int t = 0; t < 20; ++t) {
        std::vector<int32_t> ridx(4 * kStride, 0);
        std::vector<int32_t> rcnt(4, 32);
        for (int m = 0; m < 4; ++m) {
            for (int j = 0; j < 32; ++j) {
                ridx[m * kStride + j] = (t * 131 + m * 32 + j) % kTotal;
            }
        }
        auto pt = planner.plan_next_tile(ridx.data(), rcnt.data(), 4, 0, kStride, kTopKCap, kTotal, kBounce);
        REQUIRE(pt.tile_m == 4 && pt.unique_cnt == 128);
        // Verify null pool single-threaded overload too.
        pg::gather_rows_parallel(
            bounce.data(), src_kv.data(), planner.touched_rows_data(),
            pt.unique_cnt, pg::kDefaultK4V2RowBytes, static_cast<pg::GatherThreadPool*>(nullptr));
        verify_tile_bit_exact(
            planner, pt, ridx.data(), rcnt.data(), kStride, kTopKCap, kTotal,
            src_kv.data(), bounce.data(), pg::kDefaultK4V2RowBytes);
        planner.reset_tile();
        // Check a subsequent tile re-inserting 10 and 42 gets local IDs 0 and 1.
        std::vector<int32_t> probe = {10, 42};
        int32_t pcnt = 2;
        auto pp = planner.plan_next_tile(probe.data(), &pcnt, 1, 0, 2, 2, kTotal, kBounce);
        REQUIRE(pp.unique_cnt == 2);
        REQUIRE(planner.remap_topk()[0] == 0 && planner.remap_topk()[1] == 1);
        planner.reset_tile();
    }

    // 4. Test all-empty tile (unique_cnt == 0).
    std::vector<int32_t> empty_idx(3 * kStride, -1);
    std::vector<int32_t> empty_cnt = {5, 0, 10};
    auto p_empty = planner.plan_next_tile(
        empty_idx.data(), empty_cnt.data(), 3, 0, kStride, kTopKCap, kTotal, kBounce);
    REQUIRE(p_empty.tile_m == 3 && p_empty.unique_cnt == 0);
    std::fill(bounce.begin(), bounce.end(), uint8_t(0xCC));
    pg::gather_rows_parallel(bounce.data(), src_kv.data(), planner.touched_rows_data(),
                             p_empty.unique_cnt, pg::kDefaultK4V2RowBytes, pool);
    REQUIRE(bounce[0] == 0xCC);
    planner.reset_tile();

    // 5. Test M = 1, M = 0, start_m >= M, and M = 2048 tiled over max_m = 512 planner.
    {
        auto pz = planner.plan_next_tile(nullptr, nullptr, 0, 0, 0, 0, kTotal, kBounce);
        REQUIRE(pz.tile_m == 0 && pz.unique_cnt == 0);
        auto pge = planner.plan_next_tile(idx2.data(), &cnt2, 1, 1, kStride, kTopKCap, kTotal, kBounce);
        REQUIRE(pge.tile_m == 0 && pge.unique_cnt == 0);

        constexpr int kBigM = 2048;
        constexpr int kBigTopK = 32;
        std::vector<int32_t> big_idx(static_cast<std::size_t>(kBigM) * kBigTopK);
        std::mt19937 rng(42);
        for (auto& v : big_idx) v = static_cast<int32_t>(rng() % kTotal);

        std::vector<uint8_t> bounce2048(2048ULL * pg::kDefaultK4V2RowBytes, 0);
        pg::PageableTiledGatherPlanner planner512;
        planner512.ensure_capacity(kTotal, 512, kBigTopK);
        int s = 0;
        int n_tiles = 0;
        while (s < kBigM) {
            auto pt = planner512.plan_next_tile(
                big_idx.data(), nullptr, kBigM, s, kBigTopK, kBigTopK, kTotal, 2048);
            REQUIRE(pt.tile_m >= 1 && pt.tile_m <= 512);
            pg::gather_planned_tile(planner512, bounce2048.data(), src_kv.data(), pg::kDefaultK4V2RowBytes, pool);
            verify_tile_bit_exact(
                planner512, pt, big_idx.data(), nullptr, kBigTopK, kBigTopK, kTotal,
                src_kv.data(), bounce2048.data(), pg::kDefaultK4V2RowBytes);
            planner512.reset_tile();
            s += pt.tile_m;
            ++n_tiles;
        }
        REQUIRE(s == kBigM && n_tiles >= 4);
    }

    // 6. Test generic non-240 row_bytes (72 B INT4 indexer & 300 B) + src_row_count bounds zero-fill.
    for (std::size_t rb : {std::size_t(72), std::size_t(300)}) {
        std::vector<uint8_t> gsrc;
        fill_synthetic_kv_rows(gsrc, 128, rb, 0x9999ULL + rb);
        std::vector<uint8_t> gdst(4 * rb, 0xFF);
        std::vector<uint32_t> gids = {3, 127, 200, 0}; // 200 >= 128 -> zero-filled
        pg::gather_rows_parallel(gdst.data(), gsrc.data(), gids.data(), 4, rb, pool, 4, 1, 128);
        REQUIRE(std::memcmp(gdst.data() + 0 * rb, gsrc.data() + 3 * rb, rb) == 0);
        REQUIRE(std::memcmp(gdst.data() + 1 * rb, gsrc.data() + 127 * rb, rb) == 0);
        for (std::size_t b = 0; b < rb; ++b) REQUIRE(gdst[2 * rb + b] == 0u);
        REQUIRE(std::memcmp(gdst.data() + 3 * rb, gsrc.data() + 0 * rb, rb) == 0);
    }

    // 7. Test ParallelIdxQueryHelper (both (int) and (size_t, int) callbacks) & exception propagation.
    {
        constexpr int kQM = 512;
        std::vector<int> hits(kQM, 0);
        std::vector<std::size_t> seen_tids(8, 0);
        pg::ParallelIdxQueryHelper helper(pool);
        helper.run_parallel_queries(kQM, [&](std::size_t tid, int m) {
            hits[static_cast<std::size_t>(m)] += 1;
            if (tid < seen_tids.size()) {
                seen_tids[tid] += 1;
            }
        });
        for (int h : hits) REQUIRE(h == 1);

        pg::run_parallel_queries(pool, kQM, [&](int m) {
            hits[static_cast<std::size_t>(m)] += 10;
        });
        for (int h : hits) REQUIRE(h == 11);

        bool caught = false;
        try {
            pool.parallel_for(64, 1, [](std::size_t tid, std::size_t, std::size_t) {
                if (tid == 3) throw std::runtime_error("boom");
            });
        } catch (const std::runtime_error& e) {
            caught = (std::string(e.what()) == "boom");
        }
        REQUIRE(caught);

        // Pool remains healthy after exception.
        int after = 0;
        std::atomic<int> after_sum{0};
        pool.parallel_for(32, 1, [&](std::size_t, std::size_t b, std::size_t e) {
            for (std::size_t i = b; i < e; ++i) after_sum.fetch_add(1, std::memory_order_relaxed);
        });
        after = after_sum.load();
        REQUIRE(after == 32);
    }

    // 8. Test invalid-arg guard throws cleanly.
    bool bad_arg = false;
    try {
        planner.plan_next_tile(idx.data(), cnt.data(), 1, 0, kStride, kBounce + 1, kTotal, kBounce);
    } catch (const std::invalid_argument&) {
        bad_arg = true;
    }
    REQUIRE(bad_arg);

    std::printf("[PASS] test_edge_cases_and_stale_reset (dups, sentinels, M=0/1/2048, stride>cap, hook, 72B/300B, exc)\n");
}

// ============================================================================
// Real Ryzen 9 7950X3D DDR5 Gather Benchmark (8 DSA layers, L3-defeating!)
// ============================================================================

struct ThpBuffer {
    uint8_t* ptr = nullptr;
    std::size_t mapped_bytes = 0u;

    ThpBuffer() = default;
    explicit ThpBuffer(std::size_t bytes) { allocate(bytes); }
    ~ThpBuffer() { release(); }
    ThpBuffer(const ThpBuffer&) = delete;
    ThpBuffer& operator=(const ThpBuffer&) = delete;
    ThpBuffer(ThpBuffer&& o) noexcept : ptr(o.ptr), mapped_bytes(o.mapped_bytes) { o.ptr = nullptr; o.mapped_bytes = 0u; }

    void allocate(std::size_t bytes) {
        release();
#if defined(__linux__)
        constexpr std::size_t kHuge = 2ULL * 1024ULL * 1024ULL;
        mapped_bytes = (bytes + kHuge - 1ULL) & ~(kHuge - 1ULL);
        void* p = mmap(nullptr, mapped_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        REQUIRE(p != MAP_FAILED);
        (void)madvise(p, mapped_bytes, MADV_HUGEPAGE);
        ptr = static_cast<uint8_t*>(p);
#else
        mapped_bytes = bytes;
        ptr = static_cast<uint8_t*>(std::malloc(bytes));
        REQUIRE(ptr != nullptr);
#endif
    }

    void release() noexcept {
        if (!ptr) return;
#if defined(__linux__)
        (void)munmap(ptr, mapped_bytes);
#else
        std::free(ptr);
#endif
        ptr = nullptr;
        mapped_bytes = 0u;
    }
};

struct BenchResult {
    double plan_ms = 0.0;
    double gather_ms = 0.0;
    double reset_ms = 0.0;
    double total_ms = 0.0;
    double gather_gbs = 0.0;
    double avg_unique = 0.0;
    double avg_tiles = 0.0;
};

static BenchResult run_8layer_bench(
    int total_rows,
    bool causal_mode,
    bool parallel_plan,
    int num_layers,
    int iters,
    pg::GatherThreadPool& pool,
    const std::vector<ThpBuffer>& layer_kvs,
    uint8_t* bounce_base,
    pg::PageableTiledGatherPlanner& planner)
{
    constexpr int kM = 512;
    constexpr int kTopK = 2048;
    constexpr int kBounceHalfRows = 34952;
    constexpr std::size_t kRb = pg::kDefaultK4V2RowBytes;
    pg::GatherThreadPool* plan_pool = parallel_plan ? &pool : nullptr;

    // Distinct Top-K per layer so cache behavior mirrors real 8-layer DSA prefill.
    std::vector<std::vector<int32_t>> layer_idx(static_cast<std::size_t>(num_layers));
    std::vector<std::vector<int32_t>> layer_cnt(static_cast<std::size_t>(num_layers));
    std::mt19937_64 rng(0x10000ULL + static_cast<uint64_t>(total_rows) + (causal_mode ? 1ULL : 2ULL));
    for (int l = 0; l < num_layers; ++l) {
        if (causal_mode) {
            generate_causal_zipf_topk(
                layer_idx[static_cast<std::size_t>(l)],
                layer_cnt[static_cast<std::size_t>(l)],
                kM, kTopK, total_rows - kM,
                0xA000ULL + static_cast<uint64_t>(l) * 97ULL + static_cast<uint64_t>(total_rows));
        } else {
            layer_idx[static_cast<std::size_t>(l)].resize(static_cast<std::size_t>(kM) * kTopK);
            layer_cnt[static_cast<std::size_t>(l)].assign(static_cast<std::size_t>(kM), kTopK);
            for (auto& v : layer_idx[static_cast<std::size_t>(l)]) {
                v = static_cast<int32_t>(rng() % static_cast<uint64_t>(total_rows));
            }
        }
    }

    if (parallel_plan) {
        planner.ensure_parallel_scratch(static_cast<int>(pool.num_threads()), kBounceHalfRows);
    }

    // Warmup 1 full 8-layer chunk.
    for (int l = 0; l < num_layers; ++l) {
        int s = 0, t = 0;
        while (s < kM) {
            auto p = planner.plan_next_tile(
                layer_idx[static_cast<std::size_t>(l)].data(),
                layer_cnt[static_cast<std::size_t>(l)].data(),
                kM, s, kTopK, kTopK, total_rows, kBounceHalfRows, plan_pool);
            uint8_t* half = bounce_base + static_cast<std::size_t>(t & 1) * static_cast<std::size_t>(kBounceHalfRows) * kRb;
            pg::gather_rows_parallel(half, layer_kvs[static_cast<std::size_t>(l)].ptr,
                                     planner.touched_rows_data(), p.unique_cnt, kRb, pool);
            planner.reset_tile(plan_pool);
            s += p.tile_m;
            ++t;
        }
    }

    double sum_plan = 0.0, sum_gather = 0.0, sum_reset = 0.0;
    uint64_t sum_bytes = 0u, sum_unique = 0u, sum_tiles = 0u;
    volatile uint8_t sink = 0;

    for (int it = 0; it < iters; ++it) {
        for (int l = 0; l < num_layers; ++l) {
            int s = 0, t = 0;
            const auto& lidx = layer_idx[static_cast<std::size_t>(l)];
            const auto& lcnt = layer_cnt[static_cast<std::size_t>(l)];
            const uint8_t* src = layer_kvs[static_cast<std::size_t>(l)].ptr;
            while (s < kM) {
                const double t0 = now_ms();
                auto p = planner.plan_next_tile(
                    lidx.data(), lcnt.data(), kM, s, kTopK, kTopK, total_rows, kBounceHalfRows, plan_pool);
                const double t1 = now_ms();
                uint8_t* half = bounce_base + static_cast<std::size_t>(t & 1) * static_cast<std::size_t>(kBounceHalfRows) * kRb;
                pg::gather_rows_parallel(half, src, planner.touched_rows_data(), p.unique_cnt, kRb, pool);
                const double t2 = now_ms();
                if (p.unique_cnt > 0) {
                    sink = static_cast<uint8_t>(sink ^ half[(p.unique_cnt - 1) * kRb]);
                }
                planner.reset_tile(plan_pool);
                const double t3 = now_ms();

                sum_plan += (t1 - t0);
                sum_gather += (t2 - t1);
                sum_reset += (t3 - t2);
                sum_bytes += static_cast<uint64_t>(p.unique_cnt) * kRb;
                sum_unique += static_cast<uint64_t>(p.unique_cnt);
                ++sum_tiles;
                s += p.tile_m;
                ++t;
            }
        }
    }
    (void)sink;

    BenchResult res;
    res.plan_ms = sum_plan / static_cast<double>(iters);
    res.gather_ms = sum_gather / static_cast<double>(iters);
    res.reset_ms = sum_reset / static_cast<double>(iters);
    res.total_ms = res.plan_ms + res.gather_ms + res.reset_ms;
    res.gather_gbs = (static_cast<double>(sum_bytes) / 1e9) / (sum_gather / 1000.0);
    res.avg_unique = static_cast<double>(sum_unique) / static_cast<double>(iters * num_layers);
    res.avg_tiles = static_cast<double>(sum_tiles) / static_cast<double>(iters * num_layers);
    return res;
}

static void print_bench(const char* name, const BenchResult& r) {
    std::printf(
        "  %-30s tiles=%.1f uniq=%7.0f/lyr | plan=%5.2f ms  gather=%5.2f ms (%5.1f GB/s)  reset=%4.2f ms | total=%5.2f ms/512 (%5.2f ms/1K)\n",
        name, r.avg_tiles, r.avg_unique,
        r.plan_ms, r.gather_ms, r.gather_gbs, r.reset_ms,
        r.total_ms, r.total_ms * 2.0);
}

static void run_benchmarks() {
    constexpr int kLayers = 8;
    constexpr int kM = 512;
    constexpr int kTopK = 2048;
    constexpr std::size_t kBounceTotalBytes = 16ULL * 1024ULL * 1024ULL;
    ThpBuffer bounce(kBounceTotalBytes);
    std::memset(bounce.ptr, 0, kBounceTotalBytes);

    std::printf("\n=== Ryzen 9 7950X3D DDR5 Tiled Gather Benchmark (THP 2MiB, hybrid spin-CV, M=512, topk=2048, 8 DSA layers) ===\n");

    // 1. 128K context (8 x 30.0 MiB = 240 MiB total > 96 MiB L3!)
    {
        constexpr int kSeq = 131072;
        pg::GatherThreadPool init_pool(16);
        std::vector<ThpBuffer> kvs;
        kvs.reserve(kLayers);
        for (int l = 0; l < kLayers; ++l) {
            kvs.emplace_back(static_cast<std::size_t>(kSeq) * pg::kDefaultK4V2RowBytes);
            fill_synthetic_kv_rows_parallel(
                kvs.back().ptr, kSeq, pg::kDefaultK4V2RowBytes,
                0x128000ULL + static_cast<uint64_t>(l), init_pool);
        }
        pg::PageableTiledGatherPlanner planner;
        planner.ensure_capacity(kSeq, kM, kTopK);

        std::printf("\n[128K context: 8 x 30.0 MiB = 240.0 MiB live KV, THP 2 MiB]\n");
        for (std::size_t thr : {std::size_t(8), std::size_t(16)}) {
            pg::GatherThreadPool pool(thr, true, false);
            char tag_cs[64], tag_cp[64], tag_r[64];
            std::snprintf(tag_cs, sizeof(tag_cs), "128K causal seq-plan (%zuT)", thr);
            std::snprintf(tag_cp, sizeof(tag_cp), "128K causal par-plan (%zuT)", thr);
            std::snprintf(tag_r, sizeof(tag_r), "128K random fallback (%zuT)", thr);
            print_bench(tag_cs, run_8layer_bench(kSeq, true, false, kLayers, 20, pool, kvs, bounce.ptr, planner));
            print_bench(tag_cp, run_8layer_bench(kSeq, true, true,  kLayers, 20, pool, kvs, bounce.ptr, planner));
            print_bench(tag_r,  run_8layer_bench(kSeq, false, false, kLayers, 3, pool, kvs, bounce.ptr, planner));
        }
    }

    // 2. 1M context (8 x 240.0 MiB = 1.92 GiB total >> 96 MiB L3!)
    {
        constexpr int kSeq = 1048576;
        pg::GatherThreadPool init_pool(16);
        std::vector<ThpBuffer> kvs;
        kvs.reserve(kLayers);
        for (int l = 0; l < kLayers; ++l) {
            kvs.emplace_back(static_cast<std::size_t>(kSeq) * pg::kDefaultK4V2RowBytes);
            fill_synthetic_kv_rows_parallel(
                kvs.back().ptr, kSeq, pg::kDefaultK4V2RowBytes,
                0x1000000ULL + static_cast<uint64_t>(l), init_pool);
        }
        pg::PageableTiledGatherPlanner planner;
        planner.ensure_capacity(kSeq, kM, kTopK);

        std::printf("\n[1M context: 8 x 240.0 MiB = 1.92 GiB live KV, THP 2 MiB]\n");
        for (std::size_t thr : {std::size_t(1), std::size_t(4), std::size_t(8), std::size_t(12), std::size_t(16)}) {
            pg::GatherThreadPool pool(thr, true, false);
            char tag_c[64];
            std::snprintf(tag_c, sizeof(tag_c), "1M causal par-plan (%zuT)", thr);
            print_bench(tag_c, run_8layer_bench(kSeq, true, thr > 1, kLayers, 15, pool, kvs, bounce.ptr, planner));
        }
        {
            pg::GatherThreadPool pool_spread(8, true, true);
            print_bench("1M causal par-plan (8T 2CCD)",
                        run_8layer_bench(kSeq, true, true, kLayers, 15, pool_spread, kvs, bounce.ptr, planner));
            pg::GatherThreadPool pool_cv(8, true, false, /*spin_iters=*/0u);
            print_bench("1M causal pure-CV  (8T)",
                        run_8layer_bench(kSeq, true, true, kLayers, 10, pool_cv, kvs, bounce.ptr, planner));
            pg::GatherThreadPool pool8(8, true, false);
            pg::GatherThreadPool pool16(16, true, false);
            print_bench("1M random seq-plan (8T)",
                        run_8layer_bench(kSeq, false, false, kLayers, 2, pool8, kvs, bounce.ptr, planner));
            print_bench("1M random seq-plan (16T)",
                        run_8layer_bench(kSeq, false, false, kLayers, 2, pool16, kvs, bounce.ptr, planner));
        }
    }
}

int main() {
    test_basics_and_zero_hot_allocs();
    {
        pg::GatherThreadPool pool(8);
        test_disjoint_random_worst_case(pool);
        test_causal_locality(131072, "128K", pool);
        test_causal_locality(1048576, "1M", pool);
        test_edge_cases_and_stale_reset(pool);
    }
    run_benchmarks();
    std::printf("\nALL TESTS PASSED.\n");
    return 0;
}
