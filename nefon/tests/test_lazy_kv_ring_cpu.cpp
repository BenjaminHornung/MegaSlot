#include "nemochonk_lazy_kv_ring.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <unordered_set>
#include <vector>

using namespace hf::nemochonk;

namespace {

int g_checks_passed = 0;
int g_checks_failed = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (cond) {
        ++g_checks_passed;
    } else {
        ++g_checks_failed;
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

std::vector<uint8_t> make_row_pattern(int layer, uint32_t pos, size_t nbytes) {
    std::vector<uint8_t> row(nbytes, 0);
    uint64_t x = (static_cast<uint64_t>(layer + 1) * 0x9E3779B97F4A7C15ULL) ^
                 (static_cast<uint64_t>(pos) * 0xBF58476D1CE4E5B9ULL);
    for (size_t i = 0; i < nbytes; ++i) {
        x ^= x >> 30;
        x *= 0xBF58476D1CE4E5B9ULL;
        x ^= x >> 27;
        x *= 0x94D049BB133111EBULL;
        x ^= x >> 31;
        row[i] = static_cast<uint8_t>(x & 0xFFu);
    }
    return row;
}

// ----------------------------------------------------------------------------
// Test 1: Lazy chunk allocation, workstation safety cap, & OS release on shrink
// ----------------------------------------------------------------------------
void test_lazy_chunk_lifecycle_and_cap() {
    std::printf("== Test 1: LazyChunkedKvPool Lifecycle, Cap & Shrink ==\n");
    constexpr size_t kChunkToks = 4096;
    constexpr int    kLayers    = 3;
    constexpr size_t kRowBytes  = kLazyKvRowBytesK4V2;        // 240 B
    constexpr size_t kStride    = kLazyKvRowBytesK4V2Aligned; // 256 B
    constexpr size_t kSlabBytes = kChunkToks * kStride;       // 1 MiB / slab

    LazyChunkedKvPoolConfig cfg{};
    cfg.num_layers           = kLayers;
    cfg.chunk_tokens         = kChunkToks;
    cfg.row_bytes            = kRowBytes;
    cfg.cacheline_align_rows = true;
    cfg.max_seq_tokens       = 8 * kChunkToks;       // 8 chunks max
    cfg.max_total_bytes      = 2 * kLayers * kSlabBytes; // Hard cap: ONLY 2 full logical chunks (6 MiB)
    cfg.use_thp_hint         = false;

    LazyChunkedKvPool pool(cfg);
    CHECK(pool.is_initialized());
    CHECK(pool.row_bytes() == 240ULL);
    CHECK(pool.row_stride_bytes() == 256ULL);
    CHECK(pool.chunk_bytes_per_layer() == kSlabBytes);
    CHECK(pool.allocated_chunks() == 0ULL);
    CHECK(pool.allocated_logical_chunks() == 0ULL);
    CHECK(pool.allocated_bytes() == 0ULL);
    CHECK(pool.mapped_bytes() == 0ULL);

    // Write pos=0 across all layers -> allocates chunk 0 only.
    for (int l = 0; l < kLayers; ++l) {
        auto row = make_row_pattern(l, 0, kRowBytes);
        CHECK(pool.write_row(l, 0, row.data()));
    }
    CHECK(pool.allocated_chunks() == kLayers);
    CHECK(pool.allocated_logical_chunks() == 1ULL);
    CHECK(pool.allocated_bytes() == kLayers * kSlabBytes);
    CHECK(pool.active_seq_len() == 1ULL);

    // Last token in chunk 0 MUST NOT trigger chunk 1.
    for (int l = 0; l < kLayers; ++l) {
        auto row = make_row_pattern(l, kChunkToks - 1, kRowBytes);
        CHECK(pool.write_row(l, kChunkToks - 1, row.data()));
    }
    CHECK(pool.allocated_chunks() == kLayers);
    CHECK(pool.allocated_logical_chunks() == 1ULL);

    // First token in chunk 1 allocates chunk 1 (now at exact cap: 2 * 3 * 1 MiB = 6 MiB).
    for (int l = 0; l < kLayers; ++l) {
        auto row = make_row_pattern(l, kChunkToks, kRowBytes);
        CHECK(pool.write_row(l, kChunkToks, row.data()));
    }
    CHECK(pool.allocated_chunks() == 2 * kLayers);
    CHECK(pool.allocated_logical_chunks() == 2ULL);
    CHECK(pool.allocated_bytes() == cfg.max_total_bytes);

    // Chunk 2 MUST be rejected cleanly by workstation safety cap (zero partial alloc, zero UB).
    CHECK(!pool.ensure_capacity_for_pos(2 * kChunkToks));
    CHECK(pool.cap_rejections() == 1ULL);
    CHECK(pool.allocated_bytes() == cfg.max_total_bytes);
    auto row2 = make_row_pattern(0, 2 * kChunkToks, kRowBytes);
    CHECK(!pool.write_row(0, 2 * kChunkToks, row2.data()));
    CHECK(pool.cap_rejections() == 2ULL);
    CHECK(!pool.has_chunk(0, 2));
    CHECK(pool.allocated_bytes() == cfg.max_total_bytes);
    CHECK(pool.active_seq_len() == kChunkToks + 1);

    // Truncate to chunk 0 boundary -> releases chunk 1 slabs immediately!
    const size_t rel1 = pool.truncate_and_shrink(kChunkToks);
    CHECK(rel1 == kLayers);
    CHECK(pool.allocated_chunks() == kLayers);
    CHECK(pool.allocated_logical_chunks() == 1ULL);
    CHECK(pool.allocated_bytes() == kLayers * kSlabBytes);
    CHECK(pool.active_seq_len() == kChunkToks);
    CHECK(!pool.has_chunk(0, 1));
    CHECK(pool.has_chunk(0, 0));

    // After shrink, chunk 2 can now be allocated (reusing reclaimed budget!).
    CHECK(pool.ensure_capacity_for_pos(2 * kChunkToks));
    CHECK(pool.allocated_bytes() == 2 * kLayers * kSlabBytes);
    CHECK(pool.has_chunk(2, 2));
    // release_unused_chunks() drops chunk 2 because active_seq_len_ is still kChunkToks.
    CHECK(pool.release_unused_chunks() == kLayers);
    CHECK(pool.allocated_bytes() == kLayers * kSlabBytes);

    // Truncate to 0 releases EVERYTHING back to OS -> 0 bytes allocated!
    CHECK(pool.truncate_and_shrink(0) == kLayers);
    CHECK(pool.allocated_chunks() == 0ULL);
    CHECK(pool.allocated_logical_chunks() == 0ULL);
    CHECK(pool.allocated_bytes() == 0ULL);
    CHECK(pool.mapped_bytes() == 0ULL);
    CHECK(pool.active_seq_len() == 0ULL);
    CHECK(pool.peak_allocated_bytes() == cfg.max_total_bytes);

    // Invalid configs fail cleanly.
    LazyChunkedKvPoolConfig bad{};
    bad.num_layers = 0;
    CHECK(!LazyChunkedKvPool(bad).is_initialized());
    bad = cfg;
    bad.row_stride_bytes = 128; // smaller than row_bytes=240
    CHECK(!LazyChunkedKvPool(bad).is_initialized());

    // Move semantics preserve ownership with zero leak.
    CHECK(pool.ensure_chunk(1, 0));
    LazyChunkedKvPool moved(std::move(pool));
    CHECK(!pool.is_initialized());
    CHECK(moved.allocated_chunks() == 1ULL);
    CHECK(moved.release_all_chunks() == 1ULL);
    CHECK(moved.allocated_bytes() == 0ULL);
}

// ----------------------------------------------------------------------------
// Test 2: 2 MiB THP-aligned 256K chunk path (allocated & immediately released)
// ----------------------------------------------------------------------------
void test_real_256k_thp_chunk() {
    std::printf("== Test 2: 256K Chunk 2 MiB THP Alignment & Release ==\n");
    LazyChunkedKvPoolConfig cfg{};
    cfg.num_layers           = kLazyKvDefaultTotalDsaLayers; // 9
    cfg.chunk_tokens         = kLazyKvDefaultChunkTokens;    // 262,144
    cfg.row_bytes            = kLazyKvRowBytesK4V2;          // 240 B
    cfg.cacheline_align_rows = true;                         // 256 B stride -> 64 MiB/layer/chunk
    cfg.max_seq_tokens       = kLazyKvSeqTier8M;             // 8M (32 chunks)
    cfg.max_total_bytes      = 19ULL * kLazyKvGiB;           // workstation-safe cap
    cfg.use_thp_hint         = true;
    cfg.thp_min_chunk_bytes  = kLazyKvThpAlignBytes;         // 2 MiB

    LazyChunkedKvPool pool(cfg);
    CHECK(pool.is_initialized());
    // 0 GiB DDR5 on init / short chats <= 256K bypassed to VRAM.
    CHECK(pool.allocated_bytes() == 0ULL);
    CHECK(pool.max_chunks() == 32ULL);
    CHECK(pool.chunk_bytes_per_layer() == 64ULL * kLazyKvMiB);

    // Allocate ONLY layer 0, chunk 0 (64 MiB virtual, demand-paged: touch 2 rows only).
    auto r0 = make_row_pattern(0, 0, kLazyKvRowBytesK4V2);
    auto r1 = make_row_pattern(0, static_cast<uint32_t>(kLazyKvDefaultChunkTokens - 1), kLazyKvRowBytesK4V2);
    CHECK(pool.write_row(0, 0, r0.data()));
    CHECK(pool.write_row(0, kLazyKvDefaultChunkTokens - 1, r1.data()));
    CHECK(pool.allocated_chunks() == 1ULL);
    CHECK(pool.allocated_bytes() == 64ULL * kLazyKvMiB);

    const uint8_t* base = pool.chunk_data(0, 0);
    CHECK(base != nullptr);
#if !defined(_WIN32)
    CHECK((reinterpret_cast<uintptr_t>(base) % kLazyKvThpAlignBytes) == 0ULL);
    std::printf("  [info] 256K chunk base=%p (2 MiB aligned), thp_advised=%s\n",
                static_cast<const void*>(base),
                pool.chunk_thp_advised(0, 0) ? "true" : "false");
#endif

    std::vector<uint8_t> got(kLazyKvRowBytesK4V2, 0);
    CHECK(pool.read_row(0, 0, got.data()) && got == r0);
    CHECK(pool.read_row(0, kLazyKvDefaultChunkTokens - 1, got.data()) && got == r1);

    // Padding bytes [240..255] in 256 B cacheline-aligned row must be exact zeroes.
    const uint8_t* full_row0 = pool.row_ptr(0, 0);
    for (size_t b = kLazyKvRowBytesK4V2; b < kLazyKvRowBytesK4V2Aligned; ++b) {
        CHECK(full_row0[b] == 0u);
    }

    CHECK(pool.truncate_and_shrink(0) == 1ULL);
    CHECK(pool.allocated_bytes() == 0ULL);
}

// ----------------------------------------------------------------------------
// Test 3: 240 B vs 256 B round-trip + C=4 chunked layer-by-layer gather parity
// ----------------------------------------------------------------------------
void test_row_modes_and_c4_gather_parity() {
    std::printf("== Test 3: 240 B vs 256 B Parity & C=4 Layer-by-Layer Gather ==\n");
    constexpr size_t kChunkToks = 4096;
    constexpr int    kLayers    = 3;
    constexpr size_t kSeqLen    = 10000; // crosses 2 chunk boundaries (0..4095, 4096..8191, 8192..9999)

    for (bool aligned : {false, true}) {
        const size_t expected_stride = aligned ? 256ULL : 240ULL;
        LazyChunkedKvPoolConfig cfg{};
        cfg.num_layers           = kLayers;
        cfg.chunk_tokens         = kChunkToks;
        cfg.row_bytes            = 240ULL;
        cfg.cacheline_align_rows = aligned;
        cfg.max_seq_tokens       = 16384ULL;
        cfg.max_total_bytes      = 64ULL * kLazyKvMiB;
        cfg.use_thp_hint         = false;

        LazyChunkedKvPool pool(cfg);
        CHECK(pool.is_initialized());
        CHECK(pool.row_stride_bytes() == expected_stride);

        // Populate every 4th token plus chunk boundaries across all layers.
        std::vector<uint32_t> populated;
        for (uint32_t p = 0; p < kSeqLen; ++p) {
            if ((p % 4u) == 0u || p == 4095u || p == 4096u || p == 8191u || p == 8192u || p == kSeqLen - 1) {
                populated.push_back(p);
                for (int l = 0; l < kLayers; ++l) {
                    auto row = make_row_pattern(l, p, 240ULL);
                    CHECK(pool.write_row(l, p, row.data()));
                }
            }
        }

        // Build unsorted query containing duplicates, chunk crossings, and OOB indices.
        std::mt19937 rng(aligned ? 0x256BEEFu : 0x240BEEFu);
        std::vector<uint32_t> query;
        for (size_t i = 0; i < 137; ++i) {
            query.push_back(populated[rng() % populated.size()]);
        }
        // Explicitly force chunk boundaries + duplicates + OOB.
        query.push_back(4095u);
        query.push_back(4096u);
        query.push_back(4096u);
        query.push_back(8191u);
        query.push_back(8192u);
        query.push_back(0u);
        query.push_back(static_cast<uint32_t>(kSeqLen - 1));
        query.push_back(static_cast<uint32_t>(kSeqLen));      // OOB (>= active_seq_len_)
        query.push_back(static_cast<uint32_t>(kSeqLen + 500)); // OOB
        query.push_back(999999u);                              // OOB (> max_seq_tokens)
        std::shuffle(query.begin(), query.end(), rng);

        // Gather strictly layer-by-layer with C=4 micro-chunks.
        for (int l = 0; l < kLayers; ++l) {
            std::vector<uint8_t> staging(query.size() * expected_stride, 0xAA);
            std::vector<uint32_t> unique_idx;
            GatherChunkStats stats{};
            size_t cb_calls = 0;
            size_t cb_rows  = 0;
            size_t cb_bytes = 0;

            const bool ok = pool.gather_layer_chunked(
                l, query, staging.data(), query.size(), unique_idx, &stats,
                kLazyKvDefaultStagingChunks, /*copy_aligned_stride=*/aligned,
                [&](size_t c_idx, uint8_t* ptr, size_t rcnt, size_t bcnt) {
                    CHECK(c_idx == cb_calls);
                    CHECK(ptr != nullptr);
                    CHECK(bcnt == rcnt * expected_stride);
                    ++cb_calls;
                    cb_rows += rcnt;
                    cb_bytes += bcnt;
                });
            CHECK(ok);
            CHECK(stats.requested_count == query.size());
            CHECK(stats.oob_or_missing_count == 3ULL);
            CHECK(stats.unique_valid_count + stats.duplicate_count + stats.oob_or_missing_count == query.size());
            CHECK(stats.unique_valid_count == unique_idx.size());
            CHECK(cb_calls == stats.micro_chunks_used);
            CHECK(cb_calls >= 1ULL && cb_calls <= 4ULL);
            CHECK(cb_rows == unique_idx.size());
            CHECK(cb_bytes == stats.bytes_gathered);
            CHECK(std::is_sorted(unique_idx.begin(), unique_idx.end()));
            CHECK(std::adjacent_find(unique_idx.begin(), unique_idx.end()) == unique_idx.end());

            // Bit-exact verification of every gathered row + zero padding for 256 B mode!
            for (size_t i = 0; i < unique_idx.size(); ++i) {
                const auto expect = make_row_pattern(l, unique_idx[i], 240ULL);
                const uint8_t* got = staging.data() + i * expected_stride;
                CHECK(std::memcmp(got, expect.data(), 240ULL) == 0);
                if (aligned) {
                    for (size_t b = 240ULL; b < 256ULL; ++b) {
                        CHECK(got[b] == 0u);
                    }
                }
            }
        }

        // Also test compact 240 B extraction from a 256 B aligned pool.
        if (aligned) {
            std::vector<uint8_t> compact(query.size() * 240ULL, 0xCC);
            std::vector<uint32_t> unique_idx;
            GatherChunkStats stats{};
            CHECK(pool.gather_layer_chunked(
                0, query, compact.data(), query.size(), unique_idx, &stats, 4, false));
            CHECK(stats.copy_stride_bytes == 240ULL);
            for (size_t i = 0; i < unique_idx.size(); ++i) {
                const auto expect = make_row_pattern(0, unique_idx[i], 240ULL);
                CHECK(std::memcmp(compact.data() + i * 240ULL, expect.data(), 240ULL) == 0);
            }
            // Reject undersized staging buffer cleanly.
            CHECK(!pool.gather_layer_chunked(0, query, compact.data(), 1, unique_idx, &stats, 4, false));
            // Empty and all-OOB gathers succeed with 0 rows gathered.
            std::vector<uint32_t> empty_q;
            CHECK(pool.gather_layer_chunked(0, empty_q, nullptr, 0, unique_idx, &stats, 4, true));
            CHECK(stats.unique_valid_count == 0ULL && stats.micro_chunks_used == 0ULL);
            std::vector<uint32_t> all_oob = {999999u, 888888u};
            CHECK(pool.gather_layer_chunked(0, all_oob, nullptr, 0, unique_idx, &stats, 4, true));
            CHECK(stats.unique_valid_count == 0ULL && stats.oob_or_missing_count == 2ULL);
        }

        CHECK(pool.release_all_chunks() == static_cast<size_t>(kLayers * 3));
        CHECK(pool.allocated_bytes() == 0ULL);
    }
}

// ----------------------------------------------------------------------------
// Test 4: HotKvLruTracker deterministic LRU ordering & pinned immunity (10x churn)
// ----------------------------------------------------------------------------
void test_hot_kv_lru_determinism_and_pins() {
    std::printf("== Test 4: HotKvLruTracker Deterministic LRU & Pinned Immunity ==\n");
    HotKvLruConfig cfg{};
    cfg.num_layers           = 2;
    cfg.slots_per_layer      = 8;
    cfg.max_pinned_per_layer = 4; // cap so LRU never starves!
    cfg.row_bytes            = kLazyKvRowBytesK4V2;

    HotKvLruTracker tr(cfg);
    CHECK(tr.is_initialized());
    CHECK(tr.validate_invariants(0));
    CHECK(tr.validate_invariants(1));

    // Pin 4 sink/needle tokens -> 5th pin MUST be rejected!
    for (uint32_t s = 0; s < 4; ++s) {
        CHECK(tr.pin_token(0, s));
    }
    CHECK(tr.pinned_count(0) == 4ULL);
    CHECK(!tr.pin_token(0, 999u)); // hits max_pinned_per_layer cap!
    CHECK(tr.pin_token(0, 0u));    // idempotent re-pin allowed
    CHECK(tr.validate_invariants(0));

    // Fill remaining 4 unpinned slots with {10, 20, 30, 40}.
    std::vector<uint32_t> u, miss;
    std::vector<int32_t> slots;
    std::vector<uint64_t> masks;
    CHECK(tr.plan_wave_union_delta(0, {{10, 20, 30, 40}}, u, miss, slots, masks));
    // Ascending insertion => MRU -> LRU = [40, 30, 20, 10]
    CHECK((tr.lru_order_mru_to_lru(0) == std::vector<uint32_t>{40, 30, 20, 10}));
    CHECK(tr.validate_invariants(0));

    // Touch 10 -> moves 10 to MRU => [10, 40, 30, 20] (20 is now LRU!).
    CHECK(tr.plan_wave_union_delta(0, {{10}}, u, miss, slots, masks));
    CHECK(miss.empty());
    CHECK((tr.lru_order_mru_to_lru(0) == std::vector<uint32_t>{10, 40, 30, 20}));

    // Insert 50 -> MUST evict 20 deterministically!
    CHECK(tr.plan_wave_union_delta(0, {{50}}, u, miss, slots, masks));
    CHECK((miss == std::vector<uint32_t>{50}));
    CHECK(!tr.is_cached(0, 20));
    CHECK((tr.lru_order_mru_to_lru(0) == std::vector<uint32_t>{50, 10, 40, 30}));

    // 10x capacity churn on unpinned tokens (80+ unique tokens through 8-slot cache):
    // pinned tokens 0..3 MUST survive 100% untouched!
    for (uint32_t step = 0; step < 80; ++step) {
        const uint32_t a = 1000u + step * 2u;
        const uint32_t b = 1001u + step * 2u;
        CHECK(tr.plan_wave_union_delta(0, {{0, 1, a}, {2, 3, b}}, u, miss, slots, masks));
        CHECK((miss == std::vector<uint32_t>{a, b}));
        for (uint32_t s = 0; s < 4; ++s) {
            CHECK(tr.is_cached(0, s) && tr.is_pinned(0, s));
        }
        CHECK(tr.validate_invariants(0));
    }

    // Layer 1 is completely isolated from layer 0.
    CHECK(tr.cached_count(1) == 0ULL);
    CHECK(tr.pinned_count(1) == 0ULL);

    // Oversubscription check (6 unique unpinned tokens when only 4 unpinned slots exist)
    // MUST fail cleanly WITHOUT mutating cache state!
    const auto before_lru = tr.lru_order_mru_to_lru(0);
    CHECK(!tr.plan_wave_union_delta(0, {{9001, 9002, 9003, 9004, 9005, 9006}}, u, miss, slots, masks));
    CHECK(tr.lru_order_mru_to_lru(0) == before_lru);
    CHECK(tr.validate_invariants(0));

    // Unpin needle 3 -> moves to MRU, allows pinning new needle 777!
    CHECK(tr.unpin_token(0, 3u));
    CHECK(!tr.is_pinned(0, 3u));
    CHECK(tr.is_cached(0, 3u));
    CHECK(tr.pin_token(0, 777u));
    CHECK(tr.is_pinned(0, 777u));
    CHECK(tr.pinned_count(0) == 4ULL);
    CHECK(tr.validate_invariants(0));
}

// ----------------------------------------------------------------------------
// Test 5: Exact 1-bit per-slot membership bitmasks (0 cross-slot leakage!)
// ----------------------------------------------------------------------------
void test_wave_bitmask_zero_leakage() {
    std::printf("== Test 5: Exact Per-Slot Bitmasks (0 Cross-Slot Leakage, M=7 & M=32) ==\n");
    for (size_t M : {size_t{7}, size_t{32}}) {
        HotKvLruConfig cfg{};
        cfg.num_layers           = 1;
        cfg.slots_per_layer      = 4096;
        cfg.max_pinned_per_layer = 128;
        cfg.row_bytes            = kLazyKvRowBytesK4V2;

        HotKvLruTracker tr(cfg);
        CHECK(tr.is_initialized());

        std::vector<std::vector<uint32_t>> lists(M);
        std::vector<std::unordered_set<uint32_t>> truth(M);
        const size_t ghost_slot = M - 1;

        for (size_t m = 0; m < ghost_slot; ++m) {
            // Shared sink tokens 0..3 across normal slots.
            for (uint32_t s = 0; s < 4; ++s) {
                lists[m].push_back(s);
                truth[m].insert(s);
            }
            // Private normal-slot tokens (must NOT leak to any other slot or Ghost!).
            for (uint32_t k = 0; k < 5; ++k) {
                const uint32_t tok = static_cast<uint32_t>(10000 + m * 100 + k);
                lists[m].push_back(tok);
                truth[m].insert(tok);
                // Duplicate inside same slot is idempotent.
                if (k == 0) lists[m].push_back(tok);
            }
            // Pairwise overlap with neighbor slot (m + 1) % ghost_slot.
            const uint32_t pair_tok = static_cast<uint32_t>(50000 + m);
            const size_t nxt = (m + 1) % ghost_slot;
            lists[m].push_back(pair_tok);
            truth[m].insert(pair_tok);
            lists[nxt].push_back(pair_tok);
            truth[nxt].insert(pair_tok);
        }

        // Ghost slot gets EXCLUSIVE multi-hop needle tokens (MUST have 0 bits in normal slots!).
        for (uint32_t g = 0; g < 8; ++g) {
            const uint32_t needle = 900000u + g;
            lists[ghost_slot].push_back(needle);
            truth[ghost_slot].insert(needle);
        }
        // Plus one shared token with slot 0 only.
        lists[0].push_back(777777u);
        truth[0].insert(777777u);
        lists[ghost_slot].push_back(777777u);
        truth[ghost_slot].insert(777777u);

        std::vector<uint32_t> u, miss;
        std::vector<int32_t> slots;
        std::vector<uint64_t> masks;
        WaveDeltaStats stats{};
        CHECK(tr.plan_wave_union_delta(0, lists, u, miss, slots, masks, &stats));
        CHECK(u.size() == slots.size() && u.size() == masks.size());
        CHECK(std::is_sorted(u.begin(), u.end()));
        CHECK(std::adjacent_find(u.begin(), u.end()) == u.end());

        // Verify EVERY single bit for EVERY slot and EVERY token!
        for (size_t i = 0; i < u.size(); ++i) {
            uint64_t expected_mask = 0ULL;
            for (size_t m = 0; m < M; ++m) {
                if (truth[m].count(u[i]) != 0) {
                    expected_mask |= (uint64_t{1} << m);
                }
            }
            CHECK(masks[i] == expected_mask);
            // Slot IDs must be unique inside a single wave (no aliasing!).
        }
        std::unordered_set<int32_t> seen_slots(slots.begin(), slots.end());
        CHECK(seen_slots.size() == u.size());
        CHECK(tr.validate_invariants(0));
    }

    // M=64 boundary (bit 63 exact), M=65 reject, kLazyKvInvalidToken reject, empty wave.
    {
        HotKvLruConfig cfg{};
        cfg.num_layers           = 1;
        cfg.slots_per_layer      = 128;
        cfg.max_pinned_per_layer = 16;
        HotKvLruTracker tr(cfg);
        CHECK(tr.is_initialized());

        std::vector<std::vector<uint32_t>> lists64(64);
        lists64[0].push_back(42u);
        lists64[63].push_back(42u);
        lists64[63].push_back(99u);
        std::vector<uint32_t> u, miss;
        std::vector<int32_t> slots;
        std::vector<uint64_t> masks;
        CHECK(tr.plan_wave_union_delta(0, lists64, u, miss, slots, masks));
        CHECK(u.size() == 2ULL);
        CHECK(u[0] == 42u && masks[0] == ((uint64_t{1} << 0) | (uint64_t{1} << 63)));
        CHECK(u[1] == 99u && masks[1] == (uint64_t{1} << 63));

        std::vector<std::vector<uint32_t>> lists65(65);
        CHECK(!tr.plan_wave_union_delta(0, lists65, u, miss, slots, masks));
        CHECK(!tr.plan_wave_union_delta(0, {{kLazyKvInvalidToken}}, u, miss, slots, masks));
        CHECK(!tr.plan_wave_union_delta(0, {}, u, miss, slots, masks));
        CHECK(tr.plan_wave_union_delta(0, {{}, {}}, u, miss, slots, masks));
        CHECK(u.empty() && miss.empty());

        HotKvLruConfig bad{};
        bad.slots_per_layer = 0;
        CHECK(!HotKvLruTracker(bad).is_initialized());
        bad.slots_per_layer = 8;
        bad.max_pinned_per_layer = 9;
        CHECK(!HotKvLruTracker(bad).is_initialized());
        CHECK(tr.validate_invariants(0));
    }
}

// ----------------------------------------------------------------------------
// Test 6: Simulated M=7 and M=32 waves with 80% step-to-step overlap
// ----------------------------------------------------------------------------
void test_wave_overlap_miss_elimination() {
    std::printf("== Test 6: Simulated M=7 & M=32 Waves (80%% Step Overlap, Steady Eviction) ==\n");
    struct Scenario {
        const char* name;
        size_t      M;
        size_t      K;
        size_t      hot_slots;
        size_t      target_union;
        int         waves;
        uint32_t    seed;
    };

    const Scenario scenarios[] = {
        {"M=7  K=512  S=8192 (15 MiB)",   7,  512,  8192, 1000, 60, 0x1007u},
        {"M=32 K=512  S=8192 (15 MiB)",  32,  512,  8192, 2000, 40, 0x1032u},
        {"M=32 K=1024 S=32768 (60 MiB)", 32, 1024, 32768, 4000, 60, 0x2032u},
    };

    for (const auto& sc : scenarios) {
        HotKvLruConfig cfg{};
        cfg.num_layers           = kLazyKvDefaultTrunkDsaLayers;
        cfg.slots_per_layer      = sc.hot_slots;
        cfg.max_pinned_per_layer = 256;
        cfg.row_bytes            = kLazyKvRowBytesK4V2;

        HotKvLruTracker tr(cfg);
        CHECK(tr.is_initialized());
        for (uint32_t sink = 0; sink < 4; ++sink) {
            CHECK(tr.pin_token(0, sink));
        }
        // Also pin one Ghost-Looper multi-hop needle outside normal churn range.
        const uint32_t ghost_needle = 500000u;
        CHECK(tr.pin_token(0, ghost_needle));

        std::mt19937 rng(sc.seed);
        // Active working set of size `target_union`.
        std::vector<uint32_t> active(sc.target_union);
        uint32_t next_fresh = 100u;
        for (size_t i = 0; i < 4; ++i) active[i] = static_cast<uint32_t>(i); // sinks
        for (size_t i = 4; i < sc.target_union; ++i) active[i] = next_fresh++;

        double sum_hit_rate    = 0.0;
        double sum_raw_elim    = 0.0;
        int    steady_waves    = 0;

        std::vector<uint32_t> u, miss;
        std::vector<int32_t> slots;
        std::vector<uint64_t> masks;

        for (int w = 0; w < sc.waves; ++w) {
            if (w > 0) {
                // Keep 80% of tokens from previous wave, replace 20% with fresh tokens.
                const size_t replace_cnt = (sc.target_union - 4) / 5; // exact 20% of unpinned
                for (size_t r = 0; r < replace_cnt; ++r) {
                    const size_t idx = 4 + ((static_cast<size_t>(w) * replace_cnt + r) % (sc.target_union - 4));
                    active[idx] = next_fresh++;
                }
            }

            // Build M verify slots sampling K tokens each from `active` (heavy shared overlap).
            std::vector<std::vector<uint32_t>> lists(sc.M);
            for (size_t m = 0; m < sc.M; ++m) {
                lists[m].reserve(sc.K);
                // First 4 tokens are always sinks 0..3; remaining cover active set in striped windows.
                for (uint32_t s = 0; s < 4; ++s) lists[m].push_back(s);
                const size_t step = std::max<size_t>(1, sc.target_union / sc.M);
                const size_t base = (m * step) % sc.target_union;
                for (size_t k = 4; k < sc.K; ++k) {
                    const size_t idx = (base + k + (rng() % 3)) % sc.target_union;
                    lists[m].push_back(active[idx]);
                }
            }

            WaveDeltaStats stats{};
            CHECK(tr.plan_wave_union_delta(0, lists, u, miss, slots, masks, &stats));
            CHECK(stats.pinned_hit_count == 4ULL);
            CHECK(tr.is_cached(0, ghost_needle) && tr.is_pinned(0, ghost_needle));
            if (w >= 2) {
                sum_hit_rate += stats.miss_elimination_vs_union;
                sum_raw_elim += stats.miss_elimination_vs_raw;
                ++steady_waves;
            }
        }

        const double avg_union_elim = (sum_hit_rate / static_cast<double>(steady_waves)) * 100.0;
        const double avg_raw_elim   = (sum_raw_elim / static_cast<double>(steady_waves)) * 100.0;
        std::printf("  [%s] steady-state union_hit=%.2f%%  raw_pcie_elim=%.2f%%  evictions=%llu\n",
                    sc.name, avg_union_elim, avg_raw_elim,
                    static_cast<unsigned long long>(tr.total_evictions(0)));
        CHECK(tr.total_evictions(0) > 0ULL);
        CHECK(avg_union_elim >= 75.0 && avg_union_elim <= 95.0);
        CHECK(avg_raw_elim >= 85.0);
        CHECK(tr.validate_invariants(0));
    }
}

// ----------------------------------------------------------------------------
// Test 7: Exact workstation DDR5 / VRAM / Staging-Ring budget verification
// ----------------------------------------------------------------------------
void test_workstation_budgets() {
    std::printf("== Test 7: Exact Workstation DDR5 / Hot-KV VRAM / Staging-Ring Budgets ==\n");

    const auto b_8m_240 = compute_workstation_kv_budget(
        kLazyKvSeqTier8M, kLazyKvDefaultTotalDsaLayers, kLazyKvRowBytesK4V2, false,
        kLazyKvDefaultTrunkDsaLayers, kLazyKvHotSlots8K, kLazyKvRowBytesK4V2);
    const auto b_8m_256 = compute_workstation_kv_budget(
        kLazyKvSeqTier8M, kLazyKvDefaultTotalDsaLayers, kLazyKvRowBytesK4V2, true,
        kLazyKvDefaultTrunkDsaLayers, kLazyKvHotSlots32K, kLazyKvRowBytesK4V2);
    const auto b_10m_k3v2_208 = compute_workstation_kv_budget(
        kLazyKvSeqTier10M, kLazyKvDefaultTotalDsaLayers, kLazyKvRowBytesK3V2, false,
        kLazyKvDefaultTrunkDsaLayers, kLazyKvHotSlots32K, kLazyKvRowBytesK4V2);
    const auto b_10m_k3v2_192 = compute_workstation_kv_budget(
        kLazyKvSeqTier10M, kLazyKvDefaultTotalDsaLayers, kLazyKvRowBytesK3V2Aligned192, true,
        kLazyKvDefaultTrunkDsaLayers, kLazyKvHotSlots32K, kLazyKvRowBytesK4V2);

    const auto ring_256 = compute_staging_ring_layout(
        kLazyKvStagingRingHalfBytes, kLazyKvDefaultStagingChunks, kLazyKvRowBytesK4V2Aligned);
    const auto ring_240 = compute_staging_ring_layout(
        kLazyKvStagingRingHalfBytes, kLazyKvDefaultStagingChunks, kLazyKvRowBytesK4V2);

    std::printf("  8M K4V2 240B (9L):     %.3f GiB DDR5 | avg CL=%.2f | 8x8K Hot-KV=%.2f MiB VRAM | 2x32MiB ring=%.0f MiB\n",
                b_8m_240.total_ddr5_gib(), b_8m_240.avg_cachelines_per_row,
                b_8m_240.hot_kv_vram_mib(), b_8m_240.staging_ring_mib());
    std::printf("  8M K4V2 256B (9L):     %.3f GiB DDR5 | avg CL=%.2f | 8x32K Hot-KV=%.2f MiB VRAM | 2x32MiB ring=%.0f MiB\n",
                b_8m_256.total_ddr5_gib(), b_8m_256.avg_cachelines_per_row,
                b_8m_256.hot_kv_vram_mib(), b_8m_256.staging_ring_mib());
    std::printf("  10M K3V2 208B (9L):    %.3f GiB DDR5 | avg CL=%.2f | 8x32K Hot-KV=%.2f MiB VRAM\n",
                b_10m_k3v2_208.total_ddr5_gib(), b_10m_k3v2_208.avg_cachelines_per_row,
                b_10m_k3v2_208.hot_kv_vram_mib());
    std::printf("  10M K3V2 192B (9L):    %.3f GiB DDR5 | avg CL=%.2f | 8x32K Hot-KV=%.2f MiB VRAM\n",
                b_10m_k3v2_192.total_ddr5_gib(), b_10m_k3v2_192.avg_cachelines_per_row,
                b_10m_k3v2_192.hot_kv_vram_mib());
    std::printf("  C=4 Staging-Ring (256B): %zu B/uChunk x %zu = %zu rows/uChunk (%zu rows/half-ring)\n",
                ring_256.bytes_per_microchunk, ring_256.micro_chunks,
                ring_256.rows_per_microchunk, ring_256.rows_per_half_ring);
    std::printf("  C=4 Staging-Ring (240B): %zu B/uChunk x %zu = %zu rows/uChunk (%zu rows/half-ring)\n",
                ring_240.bytes_per_microchunk, ring_240.micro_chunks,
                ring_240.rows_per_microchunk, ring_240.rows_per_half_ring);

    CHECK(b_8m_240.valid && b_8m_240.num_chunks == 32ULL);
    CHECK(b_8m_240.total_ddr5_bytes == 18119393280ULL); // exact 16.875 GiB
    CHECK(b_8m_240.hot_kv_vram_bytes == 15ULL * kLazyKvMiB);
    CHECK(b_8m_240.fits_ddr5_cap && b_8m_240.fits_hot_vram_cap);
    CHECK(std::fabs(b_8m_240.avg_cachelines_per_row - 4.50) < 1e-9);

    CHECK(b_8m_256.valid && b_8m_256.num_chunks == 32ULL);
    CHECK(b_8m_256.total_ddr5_bytes == 18ULL * kLazyKvGiB); // exact 18.000 GiB
    CHECK(b_8m_256.hot_kv_vram_bytes == 60ULL * kLazyKvMiB);
    CHECK(b_8m_256.fits_ddr5_cap && b_8m_256.fits_hot_vram_cap);
    CHECK(std::fabs(b_8m_256.avg_cachelines_per_row - 4.00) < 1e-9);

    CHECK(b_10m_k3v2_208.valid && b_10m_k3v2_208.num_chunks == 40ULL);
    CHECK(b_10m_k3v2_208.total_ddr5_bytes == 19629342720ULL); // exact 18.28125 GiB
    CHECK(b_10m_k3v2_208.fits_ddr5_cap && b_10m_k3v2_208.fits_hot_vram_cap);

    CHECK(b_10m_k3v2_192.valid && b_10m_k3v2_192.num_chunks == 40ULL);
    CHECK(b_10m_k3v2_192.total_ddr5_bytes == 18119393280ULL); // exact 16.875 GiB
    CHECK(std::fabs(b_10m_k3v2_192.avg_cachelines_per_row - 3.00) < 1e-9);
    CHECK(b_10m_k3v2_192.fits_ddr5_cap && b_10m_k3v2_192.fits_hot_vram_cap);

    CHECK(ring_256.valid && ring_256.bytes_per_microchunk == 8ULL * kLazyKvMiB);
    CHECK(ring_256.rows_per_microchunk == 32768ULL && ring_256.rows_per_half_ring == 131072ULL);
    CHECK(ring_240.valid && ring_240.rows_per_microchunk == 34952ULL && ring_240.rows_per_half_ring == 139808ULL);

    // Overflow safety check.
    const auto overflow = compute_workstation_kv_budget(
        SIZE_MAX, 9, 256, true);
    CHECK(!overflow.valid);
}

} // namespace

int main() {
    test_lazy_chunk_lifecycle_and_cap();
    test_real_256k_thp_chunk();
    test_row_modes_and_c4_gather_parity();
    test_hot_kv_lru_determinism_and_pins();
    test_wave_bitmask_zero_leakage();
    test_wave_overlap_miss_elimination();
    test_workstation_budgets();

    std::printf("\nSUMMARY: passed=%d failed=%d\n", g_checks_passed, g_checks_failed);
    return (g_checks_failed == 0) ? 0 : 1;
}
