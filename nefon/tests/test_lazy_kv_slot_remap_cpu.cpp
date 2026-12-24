// ============================================================================
// W6-6 Standalone CPU Test Suite (ASan/UBSan-safe, 0% GPU)
// Tests LazyKvSlotRemapper + LazyKv8mFootprint bridging LazyKvBridge directly
// to WHT K4V2 240 B slot-indirection for 4M-8M zero-kernel-rewrite execution.
//
// Compile & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Wpedantic -fsanitize=address,undefined -I nefon/include nefon/tests/test_lazy_kv_slot_remap_cpu.cpp -o /tmp/test_lazy_kv_slot_remap_cpu && /tmp/test_lazy_kv_slot_remap_cpu
// ============================================================================

#include "nemochonk_lazy_kv_slot_remap.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

using namespace hf::nemochonk;
using Row240 = std::array<uint8_t, kLazyKvBridgeK4V2RowBytes>;

static int g_tests_passed = 0;

static void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
        std::abort();
    }
}
#define CHECK(expr) check((expr), #expr, __LINE__)

// Deterministic 240 B WHT K4V2 row payload tagged by (layer, tok, version).
static Row240 make_k4v2_row(int layer, uint32_t tok, uint32_t version = 1u) {
    Row240 row{};
    uint64_t h = (static_cast<uint64_t>(layer + 1) * 0x9E3779B97F4A7C15ULL) ^
                 (static_cast<uint64_t>(tok) * 0xBF58476D1CE4E5B9ULL) ^
                 (static_cast<uint64_t>(version) * 0x94D049BB133111EBULL);
    for (size_t i = 0; i < row.size(); ++i) {
        h ^= (h >> 12);
        h ^= (h << 25);
        h ^= (h >> 27);
        const uint64_t z = h * 0x2545F4914F6CDD1DULL;
        row[i] = static_cast<uint8_t>((z >> ((i & 7u) * 8u)) & 0xFFu);
    }
    // Stamp explicit header bytes for easy debugging if mismatch ever occurs.
    row[0] = static_cast<uint8_t>(layer & 0xFF);
    row[1] = static_cast<uint8_t>(version & 0xFF);
    std::memcpy(row.data() + 2, &tok, sizeof(tok));
    return row;
}

struct SimGpuVram {
    int num_layers = 0;
    size_t slots_per_layer = 0;
    size_t row_bytes = kLazyKvBridgeK4V2RowBytes;
    std::vector<uint8_t> data;
    size_t dma_callbacks = 0;
    size_t dma_rows_copied = 0;
    size_t dma_bytes_copied = 0;

    void init(int L, size_t S, size_t rb = kLazyKvBridgeK4V2RowBytes) {
        num_layers = L;
        slots_per_layer = S;
        row_bytes = rb;
        data.assign(static_cast<size_t>(L) * S * rb, 0xCCu);
        reset_counters();
    }

    void reset_counters() {
        dma_callbacks = 0;
        dma_rows_copied = 0;
        dma_bytes_copied = 0;
    }

    uint8_t* slot_ptr(int layer, int32_t slot) {
        return data.data() +
               (static_cast<size_t>(layer) * slots_per_layer + static_cast<size_t>(slot)) * row_bytes;
    }

    const uint8_t* slot_ptr(int layer, int32_t slot) const {
        return data.data() +
               (static_cast<size_t>(layer) * slots_per_layer + static_cast<size_t>(slot)) * row_bytes;
    }

    void upload_slab(const StagingSlabDesc& slab,
                     const uint8_t* staging_ptr,
                     const StagingCopyDesc* descs,
                     size_t n_descs) {
        CHECK(staging_ptr != nullptr);
        CHECK(descs != nullptr);
        CHECK(n_descs == slab.desc_count);
        ++dma_callbacks;
        for (size_t i = 0; i < n_descs; ++i) {
            const auto& d = descs[i];
            CHECK(d.layer >= 0 && d.layer < num_layers);
            CHECK(d.vram_slot >= 0 && static_cast<size_t>(d.vram_slot) < slots_per_layer);
            CHECK(d.row_bytes == row_bytes);
            CHECK(d.staging_off + d.row_bytes <= slab.byte_len);
            std::memcpy(slot_ptr(d.layer, d.vram_slot),
                        staging_ptr + d.staging_off,
                        d.row_bytes);
            ++dma_rows_copied;
            dma_bytes_copied += d.row_bytes;
        }
    }
};

struct TestEnv {
    LazyChunkedKvPool pool;
    HotKvLruTracker tracker;
    LazyKvBridge bridge;
    LazyKvSlotRemapper remapper;
    SimGpuVram vram;

    bool init(int L,
              size_t max_M,
              size_t max_K,
              size_t hot_slots,
              size_t max_pinned,
              size_t max_seq_tokens,
              size_t chunk_tokens = 4096ULL,
              size_t half_buf_bytes = kLazyKvBridgeDefaultHalfBytes) {
        LazyChunkedKvPoolConfig pcfg{};
        pcfg.num_layers = L;
        pcfg.chunk_tokens = chunk_tokens;
        pcfg.row_bytes = kLazyKvBridgeK4V2RowBytes;
        pcfg.row_stride_bytes = kLazyKvBridgeK4V2RowBytes;
        pcfg.cacheline_align_rows = false;
        pcfg.max_seq_tokens = max_seq_tokens;
        pcfg.max_total_bytes = 512ULL * kLazyKvMiB;
        pcfg.use_thp_hint = false;
        if (!pool.init(pcfg)) return false;

        HotKvLruConfig tcfg{};
        tcfg.num_layers = L;
        tcfg.slots_per_layer = hot_slots;
        tcfg.max_pinned_per_layer = max_pinned;
        tcfg.row_bytes = kLazyKvBridgeK4V2RowBytes;
        if (!tracker.init(tcfg)) return false;

        LazyKvBridgeConfig bcfg{};
        bcfg.num_dsa_layers = L;
        bcfg.row_bytes = kLazyKvBridgeK4V2RowBytes;
        bcfg.row_stride_bytes = kLazyKvBridgeK4V2RowBytes;
        bcfg.max_seq_tokens = kLazyKvSeqTier8M;
        bcfg.half_buffer_bytes = half_buf_bytes;
        bcfg.hot_slots_per_layer = hot_slots;
        bcfg.max_verify_rows = max_M;
        bcfg.max_topk_per_row = max_K;
        if (!bridge.init(bcfg)) return false;

        LazyKvSlotRemapConfig rcfg{};
        rcfg.num_dsa_layers = L;
        rcfg.max_verify_rows = max_M;
        rcfg.max_topk_per_row = max_K;
        rcfg.hot_slots_per_layer = hot_slots;
        rcfg.max_pinned_per_layer = max_pinned;
        rcfg.row_bytes = kLazyKvBridgeK4V2RowBytes;
        rcfg.half_buffer_bytes = half_buf_bytes;
        if (!remapper.init(rcfg)) return false;

        vram.init(L, hot_slots, kLazyKvBridgeK4V2RowBytes);
        return true;
    }

    void populate_range(size_t begin_tok, size_t end_tok, uint32_t version = 1u) {
        for (int l = 0; l < pool.num_layers(); ++l) {
            for (size_t tok = begin_tok; tok < end_tok; ++tok) {
                const Row240 r = make_k4v2_row(l, static_cast<uint32_t>(tok), version);
                CHECK(pool.write_row(l, tok, r.data(), r.size()));
            }
        }
    }
};

// ----------------------------------------------------------------------------
// Test 1: Exact 1M / 4M / 8M Footprint Math
// ----------------------------------------------------------------------------
static void test_8m_footprint_math() {
    const LazyKv8mFootprint fp = compute_lazy_kv_8m_footprint(
        /*num_dsa_layers=*/8,
        /*hot_slots_per_layer=*/16384ULL,
        /*row_bytes=*/240ULL,
        /*row_stride_bytes=*/240ULL,
        /*half_buffer_bytes=*/16ULL * kLazyKvMiB);

    CHECK(fp.valid);
    CHECK(fp.hot_vram_bytes == 8ULL * 16384ULL * 240ULL);
    CHECK(fp.hot_vram_bytes == 31457280ULL);
    CHECK(std::fabs(fp.hot_vram_mib() - 30.0) < 1e-12);

    CHECK(fp.pinned_staging_bytes == 32ULL * kLazyKvMiB);
    CHECK(std::fabs(fp.pinned_staging_mib() - 32.0) < 1e-12);

    CHECK(fp.total_extra_bytes == 62ULL * kLazyKvMiB);
    CHECK(std::fabs(fp.total_extra_mib() - 62.0) < 1e-12);
    CHECK(fp.fits_pinned_32mib_cap);
    CHECK(fp.fits_total_extra_62mib_cap);

    CHECK(fp.pageable_ddr5_bytes_1m == 8ULL * 1048576ULL * 240ULL);
    CHECK(fp.pageable_ddr5_bytes_4m == 8ULL * 4194304ULL * 240ULL);
    CHECK(fp.pageable_ddr5_bytes_8m == 8ULL * 8388608ULL * 240ULL);
    CHECK(std::fabs(fp.ddr5_gib_1m() - 1.875) < 1e-12);
    CHECK(std::fabs(fp.ddr5_gib_4m() - 7.500) < 1e-12);
    CHECK(std::fabs(fp.ddr5_gib_8m() - 15.000) < 1e-12);

    CHECK(fp.tombstone_bitmap_bytes_8m == 1048576ULL);
    CHECK(std::fabs(fp.tombstone_mib_8m() - 1.0) < 1e-12);

    // Over-budget check
    const LazyKv8mFootprint fp_big = compute_lazy_kv_8m_footprint(
        8, 32768ULL, 240ULL, 240ULL, 16ULL * kLazyKvMiB);
    CHECK(fp_big.valid);
    CHECK(!fp_big.fits_total_extra_62mib_cap);

    std::printf("[PASS] test_8m_footprint_math (VRAM=%.2f MiB, Pinned=%.2f MiB, Extra=%.2f MiB, DDR5 1M/4M/8M=%.3f/%.3f/%.3f GiB)\n",
                fp.hot_vram_mib(), fp.pinned_staging_mib(), fp.total_extra_mib(),
                fp.ddr5_gib_1m(), fp.ddr5_gib_4m(), fp.ddr5_gib_8m());
    ++g_tests_passed;
}

// ----------------------------------------------------------------------------
// Test 2: Full 8-Layer M=7 K=2048 Verify Wave -> Bit-Exact 0-ULP Roundtrip
// ----------------------------------------------------------------------------
static void test_8layer_m7_bit_exact_roundtrip() {
    constexpr int    L = 8;
    constexpr size_t M = 7;
    constexpr size_t K = 2048;
    constexpr size_t S = 16384; // 30.00 MiB VRAM @ 8L x 240 B
    constexpr size_t N_TOK = 24576;

    TestEnv env;
    CHECK(env.init(L, M, K, S, /*max_pinned=*/64, N_TOK, /*chunk_tokens=*/4096));
    env.populate_range(0, N_TOK, 1u);

    // Build [L][M][K] topk_idx with heavy cross-row overlap (realistic verify wave).
    std::vector<int32_t> topk_idx(static_cast<size_t>(L) * M * K, -1);
    for (int l = 0; l < L; ++l) {
        for (size_t m = 0; m < M; ++m) {
            for (size_t k = 0; k < K; ++k) {
                const uint32_t tok = static_cast<uint32_t>((l * 137 + m * 256 + k * 7) % N_TOK);
                topk_idx[(static_cast<size_t>(l) * M + m) * K + k] = static_cast<int32_t>(tok);
            }
        }
    }

    LazyKvSlotRemapStats st1{};
    env.vram.reset_counters();
    const bool ok1 = env.remapper.remap_wave(
        topk_idx.data(), M, K, nullptr,
        env.bridge, env.pool, env.tracker,
        [&](const StagingSlabDesc& slab, const uint8_t* ptr, const StagingCopyDesc* descs, size_t n) {
            env.vram.upload_slab(slab, ptr, descs, n);
        },
        &st1);
    CHECK(ok1);
    CHECK(st1.ok);
    CHECK(st1.kept_entries == static_cast<size_t>(L) * M * K);
    CHECK(st1.miss_count == st1.union_count);
    CHECK(env.vram.dma_rows_copied == st1.miss_count);
    CHECK(env.vram.dma_bytes_copied == st1.bytes_staged);
    CHECK(st1.scatter_count == st1.miss_count);

    // Bit-exact 0-ULP verification for every single (l, m, k) entry!
    for (int l = 0; l < L; ++l) {
        std::vector<int32_t> packed(M * K, -999);
        CHECK(env.remapper.copy_remapped_packed(l, M, K, packed.data()));
        for (size_t m = 0; m < M; ++m) {
            for (size_t k = 0; k < K; ++k) {
                const int32_t orig_tok = topk_idx[(static_cast<size_t>(l) * M + m) * K + k];
                const int32_t slot = env.remapper.get_remapped_slot(l, m, k);
                CHECK(slot >= 0 && static_cast<size_t>(slot) < S);
                CHECK(packed[m * K + k] == slot);
                const uint8_t* got = env.vram.slot_ptr(l, slot);
                const uint8_t* ref = env.pool.row_ptr(l, static_cast<size_t>(orig_tok));
                CHECK(ref != nullptr);
                CHECK(std::memcmp(got, ref, kLazyKvBridgeK4V2RowBytes) == 0);
            }
        }
        CHECK(env.tracker.validate_invariants(l));
    }

    // Second identical wave -> 100% cache hit, 0 DMA bytes, still bit-exact 0-ULP!
    LazyKvSlotRemapStats st2{};
    env.vram.reset_counters();
    const bool ok2 = env.remapper.remap_wave(
        topk_idx.data(), M, K, nullptr,
        env.bridge, env.pool, env.tracker,
        [&](const StagingSlabDesc& slab, const uint8_t* ptr, const StagingCopyDesc* descs, size_t n) {
            env.vram.upload_slab(slab, ptr, descs, n);
        },
        &st2);
    CHECK(ok2);
    CHECK(st2.hit_count == st2.union_count);
    CHECK(st2.miss_count == 0ULL);
    CHECK(st2.bytes_staged == 0ULL);
    CHECK(std::fabs(st2.hit_rate - 1.0) < 1e-12);
    CHECK(env.vram.dma_callbacks == 0ULL);
    CHECK(env.vram.dma_bytes_copied == 0ULL);

    std::printf("[PASS] test_8layer_m7_bit_exact_roundtrip (kept=%zu, wave1_miss=%zu, wave2_hit=%.1f%%)\n",
                st1.kept_entries, st1.miss_count, st2.hit_rate * 100.0);
    ++g_tests_passed;
}

// ----------------------------------------------------------------------------
// Test 3: W6-1 Dynamic topk_counts (K_eff(q)) + -1 Sentinels -> 0 Wasted DMA
// ----------------------------------------------------------------------------
static void test_dynamic_w61_topk_counts_and_sentinels() {
    constexpr int    L = 4;
    constexpr size_t M = 7;
    constexpr size_t K = 2048;
    constexpr size_t S = 16384;
    constexpr size_t N_TOK = 4096;

    TestEnv env;
    CHECK(env.init(L, M, K, S, 0, N_TOK, 4096));
    env.populate_range(0, N_TOK, 7u);

    const int32_t topk_counts[M] = {256, 512, 1024, 2048, 0, 128, 300};
    std::vector<int32_t> topk_idx(static_cast<size_t>(L) * M * K, -1);

    size_t expected_sentinels = 0;
    size_t expected_truncated = 0;
    size_t expected_kept = 0;

    for (int l = 0; l < L; ++l) {
        for (size_t m = 0; m < M; ++m) {
            const size_t eff = static_cast<size_t>(topk_counts[m]);
            for (size_t k = 0; k < K; ++k) {
                const size_t idx = (static_cast<size_t>(l) * M + m) * K + k;
                if (k >= eff) {
                    // Put intentionally invalid OOB token IDs past K_eff(q);
                    // adapter must ignore them completely without lookup or DMA!
                    topk_idx[idx] = static_cast<int32_t>(N_TOK + 99999);
                    ++expected_truncated;
                } else if (k % 17 == 5) {
                    topk_idx[idx] = -1;
                    ++expected_sentinels;
                } else {
                    topk_idx[idx] = static_cast<int32_t>((l * 13 + m * 31 + k) % N_TOK);
                    ++expected_kept;
                }
            }
        }
    }

    LazyKvSlotRemapStats st{};
    env.vram.reset_counters();
    const bool ok = env.remapper.remap_wave(
        topk_idx.data(), M, K, topk_counts,
        env.bridge, env.pool, env.tracker,
        [&](const StagingSlabDesc& slab, const uint8_t* ptr, const StagingCopyDesc* descs, size_t n) {
            env.vram.upload_slab(slab, ptr, descs, n);
        },
        &st);
    CHECK(ok);
    CHECK(st.truncated_skipped == expected_truncated);
    CHECK(st.sentinel_skipped == expected_sentinels);
    CHECK(st.kept_entries == expected_kept);
    CHECK(env.vram.dma_bytes_copied == st.miss_count * kLazyKvBridgeK4V2RowBytes);

    for (int l = 0; l < L; ++l) {
        for (size_t m = 0; m < M; ++m) {
            const size_t eff = static_cast<size_t>(topk_counts[m]);
            for (size_t k = 0; k < K; ++k) {
                const size_t idx = (static_cast<size_t>(l) * M + m) * K + k;
                const int32_t slot = env.remapper.get_remapped_slot(l, m, k);
                if (k >= eff || topk_idx[idx] < 0) {
                    CHECK(slot == -1);
                } else {
                    CHECK(slot >= 0);
                    const uint8_t* got = env.vram.slot_ptr(l, slot);
                    const uint8_t* ref = env.pool.row_ptr(l, static_cast<size_t>(topk_idx[idx]));
                    CHECK(std::memcmp(got, ref, kLazyKvBridgeK4V2RowBytes) == 0);
                }
            }
        }
    }

    std::printf("[PASS] test_dynamic_w61_topk_counts_and_sentinels (kept=%zu, truncated=%zu, sentinels=%zu)\n",
                st.kept_entries, st.truncated_skipped, st.sentinel_skipped);
    ++g_tests_passed;
}

// ----------------------------------------------------------------------------
// Test 4: TombstoneBitmap Dead Tokens -> Remapped to -1, 0 DMA Bytes
// ----------------------------------------------------------------------------
static void test_tombstone_bitmap_zero_dma() {
    constexpr int    L = 4;
    constexpr size_t M = 3;
    constexpr size_t K = 64;
    constexpr size_t S = 512;
    constexpr size_t N_TOK = 512;

    TestEnv env;
    CHECK(env.init(L, M, K, S, 0, N_TOK, 512));
    env.populate_range(0, N_TOK, 3u);

    tombstone_journal::TombstoneBitmap tb(N_TOK);
    for (size_t tok = 100; tok < 150; ++tok) {
        tb.mark_dead(tok);
    }

    std::vector<int32_t> topk_idx(static_cast<size_t>(L) * M * K, -1);
    size_t expected_dead = 0;
    size_t expected_live = 0;
    for (int l = 0; l < L; ++l) {
        for (size_t m = 0; m < M; ++m) {
            for (size_t k = 0; k < K; ++k) {
                const int32_t tok = static_cast<int32_t>((80 + m * 16 + k) % N_TOK);
                topk_idx[(static_cast<size_t>(l) * M + m) * K + k] = tok;
                if (tb.is_dead(static_cast<size_t>(tok))) {
                    ++expected_dead;
                } else {
                    ++expected_live;
                }
            }
        }
    }

    LazyKvSlotRemapStats st{};
    env.vram.reset_counters();
    const bool ok = env.remapper.remap_wave(
        topk_idx.data(), M, K, nullptr,
        env.bridge, env.pool, env.tracker,
        [&](const StagingSlabDesc& slab, const uint8_t* ptr, const StagingCopyDesc* descs, size_t n) {
            env.vram.upload_slab(slab, ptr, descs, n);
        },
        &st, &tb);
    CHECK(ok);
    CHECK(st.tombstoned_skipped == expected_dead);
    CHECK(st.kept_entries == expected_live);

    // Ensure zero dead tokens appear in scatter list or remapped slots.
    for (int l = 0; l < L; ++l) {
        for (size_t m = 0; m < M; ++m) {
            for (size_t k = 0; k < K; ++k) {
                const int32_t tok = topk_idx[(static_cast<size_t>(l) * M + m) * K + k];
                const int32_t slot = env.remapper.get_remapped_slot(l, m, k);
                if (tb.is_dead(static_cast<size_t>(tok))) {
                    CHECK(slot == -1);
                } else {
                    CHECK(slot >= 0);
                    CHECK(std::memcmp(env.vram.slot_ptr(l, slot),
                                      env.pool.row_ptr(l, static_cast<size_t>(tok)),
                                      kLazyKvBridgeK4V2RowBytes) == 0);
                }
            }
        }
    }
    for (const auto& d : env.bridge.copy_descs()) {
        CHECK(!tb.is_dead(static_cast<size_t>(d.host_src_tok)));
    }

    std::printf("[PASS] test_tombstone_bitmap_zero_dma (live=%zu, tombstoned=%zu, dma_rows=%zu)\n",
                st.kept_entries, st.tombstoned_skipped, env.vram.dma_rows_copied);
    ++g_tests_passed;
}

// ----------------------------------------------------------------------------
// Test 5: Intra-Wave Eviction Safety + 200 Sequential Waves with LRU Churn
// ----------------------------------------------------------------------------
static void test_intra_wave_eviction_safety_and_200_wave_churn() {
    // Part A: init() must fail closed when S < max_M * max_K + max_pinned.
    {
        LazyKvSlotRemapper r;
        LazyKvSlotRemapConfig bad{};
        bad.num_dsa_layers = 4;
        bad.max_verify_rows = 4;
        bad.max_topk_per_row = 32; // M * K = 128
        bad.max_pinned_per_layer = 16;
        bad.hot_slots_per_layer = 143; // 143 < 128 + 16
        CHECK(!r.init(bad));

        bad.hot_slots_per_layer = 144; // exact boundary: 144 == 128 + 16
        CHECK(r.init(bad));
    }

    // Part B: runtime remap_wave() fails closed when tracker.pinned_count leaves < M*K.
    {
        constexpr int L = 2;
        constexpr size_t M = 4;
        constexpr size_t K = 32; // M * K = 128
        constexpr size_t S = 144;
        TestEnv env;
        // Note: init with max_pinned=16 succeeds, tracker allows max_pinned=17 to simulate
        // unexpected external pins violating the wave headroom invariant at runtime.
        CHECK(env.init(L, M, K, S, /*max_pinned=*/16, 512, 512));
        env.populate_range(0, 512, 1u);

        HotKvLruTracker tight_tracker;
        HotKvLruConfig tcfg{};
        tcfg.num_layers = L;
        tcfg.slots_per_layer = S;
        tcfg.max_pinned_per_layer = 17;
        tcfg.row_bytes = kLazyKvBridgeK4V2RowBytes;
        CHECK(tight_tracker.init(tcfg));
        for (uint32_t tok = 0; tok < 17; ++tok) {
            CHECK(tight_tracker.pin_token(0, tok));
        }

        std::vector<int32_t> topk_idx(static_cast<size_t>(L) * M * K, 100);
        LazyKvSlotRemapStats st{};
        const bool ok = env.remapper.remap_wave(
            topk_idx.data(), M, K, nullptr,
            env.bridge, env.pool, tight_tracker, nullptr, &st);
        CHECK(!ok);
        CHECK(!st.ok);
    }

    // Part C: 200 sequential waves with heavy LRU churn -> 0 collisions, 0-ULP bit-exact!
    {
        constexpr int    L = 4;
        constexpr size_t M = 4;
        constexpr size_t K = 32;   // M * K = 128
        constexpr size_t S = 160;  // 160 >= 128 + 8 pinned (tight LRU churn!)
        constexpr size_t PINNED = 8;
        constexpr size_t N_TOK = S * 8; // 1,280 tokens cycling through 160 slots

        TestEnv env;
        CHECK(env.init(L, M, K, S, PINNED, N_TOK, 512));
        env.populate_range(0, N_TOK, 11u);
        CHECK(env.bridge.pin_sink_tokens(env.tracker, static_cast<uint32_t>(PINNED)) ==
              static_cast<size_t>(L) * PINNED);

        std::vector<int32_t> topk_idx(static_cast<size_t>(L) * M * K, -1);
        uint64_t rng = 0x123456789ABCDEF0ULL;
        auto next_u32 = [&]() -> uint32_t {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            return static_cast<uint32_t>(rng);
        };

        for (size_t wave = 0; wave < 200; ++wave) {
            // Mix pinned sink tokens, drifting window tokens, and random multi-hop jumps.
            for (int l = 0; l < L; ++l) {
                for (size_t m = 0; m < M; ++m) {
                    for (size_t k = 0; k < K; ++k) {
                        uint32_t tok = 0;
                        if (k < 4) {
                            tok = static_cast<uint32_t>(k); // pinned sink tokens
                        } else if (k < 20) {
                            tok = static_cast<uint32_t>((wave * 17 + m * 5 + k) % N_TOK);
                        } else {
                            tok = next_u32() % static_cast<uint32_t>(N_TOK);
                        }
                        topk_idx[(static_cast<size_t>(l) * M + m) * K + k] = static_cast<int32_t>(tok);
                    }
                }
            }

            LazyKvSlotRemapStats st{};
            const bool ok = env.remapper.remap_wave(
                topk_idx.data(), M, K, nullptr,
                env.bridge, env.pool, env.tracker,
                [&](const StagingSlabDesc& slab, const uint8_t* ptr, const StagingCopyDesc* descs, size_t n) {
                    env.vram.upload_slab(slab, ptr, descs, n);
                },
                &st);
            CHECK(ok);
            CHECK(st.kept_entries == static_cast<size_t>(L) * M * K);

            for (int l = 0; l < L; ++l) {
                // Verify 0 slot collisions (bijection between unique tokens and slots).
                std::unordered_map<int32_t, int32_t> slot_to_tok;
                for (size_t m = 0; m < M; ++m) {
                    for (size_t k = 0; k < K; ++k) {
                        const int32_t tok = topk_idx[(static_cast<size_t>(l) * M + m) * K + k];
                        const int32_t slot = env.remapper.get_remapped_slot(l, m, k);
                        CHECK(slot >= 0 && static_cast<size_t>(slot) < S);
                        const auto it = slot_to_tok.find(slot);
                        if (it != slot_to_tok.end()) {
                            CHECK(it->second == tok);
                        } else {
                            slot_to_tok.emplace(slot, tok);
                        }
                        CHECK(std::memcmp(env.vram.slot_ptr(l, slot),
                                          env.pool.row_ptr(l, static_cast<size_t>(tok)),
                                          kLazyKvBridgeK4V2RowBytes) == 0);
                    }
                }
                CHECK(env.tracker.validate_invariants(l));
            }
        }
    }

    std::printf("[PASS] test_intra_wave_eviction_safety_and_200_wave_churn (0 collisions, 0-ULP)\n");
    ++g_tests_passed;
}

// ----------------------------------------------------------------------------
// Test 6: on_spec_reject + Rewrite at Same Logical Position -> New Bytes 0-ULP
// ----------------------------------------------------------------------------
static void test_spec_reject_and_rewrite_bit_exact() {
    constexpr int    L = 4;
    constexpr size_t M = 2;
    constexpr size_t K = 64;
    constexpr size_t S = 256;

    TestEnv env;
    CHECK(env.init(L, M, K, S, 8, 512, 512));
    env.populate_range(0, 128, /*version=*/1u);

    std::vector<int32_t> topk_idx(static_cast<size_t>(L) * M * K, -1);
    for (int l = 0; l < L; ++l) {
        for (size_t m = 0; m < M; ++m) {
            for (size_t k = 0; k < K; ++k) {
                topk_idx[(static_cast<size_t>(l) * M + m) * K + k] = static_cast<int32_t>(m * 64 + k);
            }
        }
    }

    // Wave 1: serves version 1 for [0, 128)
    LazyKvSlotRemapStats st1{};
    CHECK(env.remapper.remap_wave(
        topk_idx.data(), M, K, nullptr,
        env.bridge, env.pool, env.tracker,
        [&](const StagingSlabDesc& slab, const uint8_t* ptr, const StagingCopyDesc* descs, size_t n) {
            env.vram.upload_slab(slab, ptr, descs, n);
        },
        &st1));
    for (int l = 0; l < L; ++l) {
        for (size_t k = 0; k < K; ++k) {
            const Row240 ref1 = make_k4v2_row(l, static_cast<uint32_t>(64 + k), 1u);
            const int32_t slot = env.remapper.get_remapped_slot(l, 1, k);
            CHECK(std::memcmp(env.vram.slot_ptr(l, slot), ref1.data(), ref1.size()) == 0);
        }
    }

    // Speculative reject back to committed_len = 64!
    (void)env.remapper.on_spec_reject(env.bridge, env.pool, env.tracker, 64);
    CHECK(env.remapper.get_remapped_slot(0, 0, 0) == -1);
    CHECK(env.remapper.get_remapped_slot(0, 1, 0) == -1);
    CHECK(env.remapper.scatter_entries().empty());

    // Rewrite [64, 128) with version 2 payloads!
    env.populate_range(64, 128, /*version=*/2u);

    // Wave 2: [0, 64) must remain version 1 (cache hits), [64, 128) must be NEW version 2!
    LazyKvSlotRemapStats st2{};
    env.vram.reset_counters();
    CHECK(env.remapper.remap_wave(
        topk_idx.data(), M, K, nullptr,
        env.bridge, env.pool, env.tracker,
        [&](const StagingSlabDesc& slab, const uint8_t* ptr, const StagingCopyDesc* descs, size_t n) {
            env.vram.upload_slab(slab, ptr, descs, n);
        },
        &st2));
    CHECK(st2.hit_count == static_cast<size_t>(L) * 64);
    CHECK(st2.miss_count == static_cast<size_t>(L) * 64);

    for (int l = 0; l < L; ++l) {
        for (size_t k = 0; k < K; ++k) {
            const Row240 ref_old = make_k4v2_row(l, static_cast<uint32_t>(k), 1u);
            const Row240 ref_new = make_k4v2_row(l, static_cast<uint32_t>(64 + k), 2u);
            const int32_t slot0 = env.remapper.get_remapped_slot(l, 0, k);
            const int32_t slot1 = env.remapper.get_remapped_slot(l, 1, k);
            CHECK(slot0 >= 0 && slot1 >= 0);
            CHECK(std::memcmp(env.vram.slot_ptr(l, slot0), ref_old.data(), ref_old.size()) == 0);
            CHECK(std::memcmp(env.vram.slot_ptr(l, slot1), ref_new.data(), ref_new.size()) == 0);
        }
        CHECK(env.tracker.validate_invariants(l));
    }

    std::printf("[PASS] test_spec_reject_and_rewrite_bit_exact (hits=%zu, refetched_v2=%zu)\n",
                st2.hit_count, st2.miss_count);
    ++g_tests_passed;
}

} // namespace

int main() {
    test_8m_footprint_math();
    test_8layer_m7_bit_exact_roundtrip();
    test_dynamic_w61_topk_counts_and_sentinels();
    test_tombstone_bitmap_zero_dma();
    test_intra_wave_eviction_safety_and_200_wave_churn();
    test_spec_reject_and_rewrite_bit_exact();
    std::printf("\nALL %d/6 W6-6 LAZY KV SLOT REMAP TESTS PASSED (ASan/UBSan clean).\n", g_tests_passed);
    return 0;
}
