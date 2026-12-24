// ============================================================================
// W6-4 CPU Integration Test Suite:
//   8M Workstation Pageable-DDR5 WHT K4V2 + 32 MiB Pinned-Staging Bridge
// ----------------------------------------------------------------------------
// Compile & run (strictly CPU, 0% GPU, ASan + UBSan):
//   g++ -std=c++20 -O2 -Wall -Wextra -Wpedantic \
//       -fsanitize=address,undefined -fno-omit-frame-pointer \
//       -I nefon/include \
//       nefon/tests/test_lazy_kv_bridge_cpu.cpp \
//       -o /tmp/test_lazy_kv_bridge_cpu && /tmp/test_lazy_kv_bridge_cpu
// ============================================================================

#include "nemochonk_lazy_kv_bridge.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace hf::nemochonk;

namespace {

int g_checks = 0;
int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

bool approx_eq(double a, double b, double eps = 1e-6) {
    return std::fabs(a - b) <= eps;
}

// Deterministic 240 B WHT K4V2 row pattern keyed by (layer, pos, gen).
std::array<uint8_t, kLazyKvBridgeK4V2RowBytes> make_k4v2_row(int layer, uint32_t pos, uint32_t gen) {
    std::array<uint8_t, kLazyKvBridgeK4V2RowBytes> row{};
    uint64_t state = (uint64_t(uint32_t(layer)) << 48) ^
                     (uint64_t(pos) << 16) ^
                     (uint64_t(gen) * 0x9E3779B97F4A7C15ULL) ^
                     0xD1B54A32D192ED03ULL;
    for (size_t i = 0; i < row.size(); ++i) {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        const uint64_t v = state * 0x2545F4914F6CDD1DULL;
        row[i] = static_cast<uint8_t>((v >> 56) & 0xFFu);
    }
    // Stamp exact header bytes for easy debugging if mismatch ever occurs.
    row[0] = static_cast<uint8_t>(layer & 0xFF);
    row[1] = static_cast<uint8_t>(gen & 0xFF);
    std::memcpy(row.data() + 2, &pos, sizeof(pos));
    return row;
}

// Simulated VRAM Hot-KV cache: [L][S][240 B].
struct SimVramCache {
    int num_layers = 0;
    size_t slots_per_layer = 0;
    size_t row_bytes = 240;
    std::vector<uint8_t> data;

    void init(int L, size_t S, size_t rb = 240) {
        num_layers = L;
        slots_per_layer = S;
        row_bytes = rb;
        data.assign(static_cast<size_t>(L) * S * rb, 0xAAu);
    }

    uint8_t* slot_ptr(int layer, int32_t slot) {
        return data.data() + ((static_cast<size_t>(layer) * slots_per_layer) + static_cast<size_t>(slot)) * row_bytes;
    }

    void apply_slab(const StagingSlabDesc& slab, const uint8_t* slab_ptr, const StagingCopyDesc* descs) {
        for (uint32_t i = 0; i < slab.desc_count; ++i) {
            const StagingCopyDesc& d = descs[i];
            std::memcpy(slot_ptr(d.layer, d.vram_slot), slab_ptr + d.staging_off, d.row_bytes);
        }
    }

    void apply_bridge(const LazyKvBridge& bridge) {
        for (const auto& slab : bridge.slab_descs()) {
            const uint8_t* buf = bridge.staging_buffer(slab.buf_idx);
            const StagingCopyDesc* descs = bridge.copy_descs().data() + slab.desc_begin;
            apply_slab(slab, buf, descs);
        }
    }
};

void test_budget_arithmetic_and_guards() {
    std::printf("  [1] 8M byte-budget arithmetic & guards...\n");

    // 8 DSA layers @ 8M * 240 B = exact 15.000 GiB pageable + 32 MiB pinned
    const auto b8 = compute_lazy_kv_bridge_budget(
        kLazyKvSeqTier8M, 8, 240, 240, kLazyKvBridgeDefaultHalfBytes,
        kLazyKvHotSlots32K, kLazyKvBridgeMaxPinnedBytes, kLazyKvBridgeDefaultMaxHostGiB);
    CHECK(b8.valid);
    CHECK(b8.pageable_pool_bytes == 8ULL * 8388608ULL * 240ULL);
    CHECK(approx_eq(b8.pageable_pool_gib(), 15.000, 1e-9));
    CHECK(b8.pinned_staging_bytes == 32ULL * kLazyKvMiB);
    CHECK(approx_eq(b8.pinned_staging_mib(), 32.0, 1e-9));
    CHECK(b8.fits_pinned_cap);
    CHECK(b8.fits_host_cap);

    // 9 KV layers (8 trunk + 1 MTP) @ 8M * 240 B = exact 16.875 GiB pageable + 32 MiB pinned
    const auto b9 = compute_lazy_kv_bridge_budget(
        kLazyKvSeqTier8M, 9, 240, 240, kLazyKvBridgeDefaultHalfBytes,
        kLazyKvHotSlots32K, kLazyKvBridgeMaxPinnedBytes, kLazyKvBridgeDefaultMaxHostGiB);
    CHECK(b9.valid);
    CHECK(b9.pageable_pool_bytes == 9ULL * 8388608ULL * 240ULL);
    CHECK(approx_eq(b9.pageable_pool_gib(), 16.875, 1e-9));
    CHECK(b9.fits_pinned_cap);
    CHECK(b9.fits_host_cap);

    // Pinned staging > 32 MiB MUST be rejected.
    LazyKvBridgeConfig bad_pin{};
    bad_pin.half_buffer_bytes = 24ULL * kLazyKvMiB; // 48 MiB total > 32 MiB cap
    LazyKvBridge bridge;
    CHECK(!bridge.init(bad_pin));

    // Pageable pool > max_host_gib MUST be rejected.
    LazyKvBridgeConfig bad_host{};
    bad_host.num_dsa_layers = 9;
    bad_host.max_seq_tokens = kLazyKvSeqTier8M;
    bad_host.max_host_gib = 16.0; // 16.875 GiB > 16.0 GiB cap
    CHECK(!bridge.init(bad_host));

    // Mismatched external pointers (one null, one non-null) MUST be rejected.
    std::vector<uint8_t> ext0(4096, 0);
    LazyKvBridgeConfig bad_ext{};
    bad_ext.half_buffer_bytes = 4096;
    bad_ext.external_buf_0 = ext0.data();
    bad_ext.external_buf_1 = nullptr;
    CHECK(!bridge.init(bad_ext));
}

void test_roundtrip_hit_miss_dedup_and_m7_verify() {
    std::printf("  [2] WHT K4V2 240B 0-ULP round-trip + M=7 dedup + hit/miss...\n");

    constexpr int L = 8;
    constexpr int M = 7;
    constexpr uint32_t N = 1024;
    constexpr size_t S = 256;

    LazyChunkedKvPoolConfig pcfg{};
    pcfg.num_layers = L;
    pcfg.chunk_tokens = 256;
    pcfg.row_bytes = 240;
    pcfg.cacheline_align_rows = false;
    pcfg.max_seq_tokens = N;
    pcfg.max_total_bytes = 64ULL * kLazyKvMiB;
    LazyChunkedKvPool pool(pcfg);
    CHECK(pool.is_initialized());

    HotKvLruConfig hcfg{};
    hcfg.num_layers = L;
    hcfg.slots_per_layer = S;
    hcfg.max_pinned_per_layer = 16;
    hcfg.row_bytes = 240;
    HotKvLruTracker tracker(hcfg);
    CHECK(tracker.is_initialized());

    LazyKvBridgeConfig bcfg{};
    bcfg.num_dsa_layers = L;
    bcfg.row_bytes = 240;
    bcfg.row_stride_bytes = 240;
    bcfg.max_seq_tokens = N;
    bcfg.half_buffer_bytes = 16ULL * kLazyKvMiB;
    bcfg.hot_slots_per_layer = S;
    bcfg.max_verify_rows = M;
    bcfg.max_topk_per_row = 64;
    bcfg.pcie_bandwidth_gbs = 24.0;
    LazyKvBridge bridge;
    CHECK(bridge.init(bcfg));

    SimVramCache vram;
    vram.init(L, S, 240);

    // Populate pageable DDR5 with unique 240 B WHT K4V2 rows across all 8 layers.
    for (int l = 0; l < L; ++l) {
        for (uint32_t pos = 0; pos < N; ++pos) {
            const auto row = make_k4v2_row(l, pos, 1u);
            CHECK(pool.write_row(l, pos, row.data(), row.size()));
        }
    }

    // Wave 1: M=7 verify rows with heavy cross-row overlap (tokens 10..41 shared across rows).
    std::vector<std::vector<std::vector<uint32_t>>> wave1(L);
    for (int l = 0; l < L; ++l) {
        wave1[l].resize(M);
        for (int m = 0; m < M; ++m) {
            for (uint32_t k = 0; k < 16; ++k) {
                wave1[l][m].push_back(10u + k); // Shared across all M=7 rows
            }
            wave1[l][m].push_back(100u + static_cast<uint32_t>(m)); // Unique per row
        }
    }

    LazyKvWaveTelemetry tel1{};
    CHECK(bridge.plan_dsa_wave(wave1, pool, tracker, &tel1));
    CHECK(tel1.ok);
    CHECK(tel1.layers_planned == L);
    CHECK(tel1.total_requests == size_t(L) * M * 17);
    CHECK(tel1.union_count == size_t(L) * 23); // 16 shared + 7 unique per layer
    CHECK(tel1.hit_count == 0);
    CHECK(tel1.miss_count == size_t(L) * 23);
    CHECK(tel1.bytes_staged == tel1.miss_count * 240ULL);
    CHECK(approx_eq(tel1.hit_rate, 0.0));
    const double expected_ms1 = (static_cast<double>(tel1.bytes_staged) / 24e9) * 1000.0;
    CHECK(approx_eq(tel1.pci_est_ms, expected_ms1, 1e-12));
    CHECK(tel1.slabs_used == 1u);
    CHECK(tel1.max_slab_bytes == tel1.bytes_staged);

    // Apply staged slabs to simulated VRAM and verify EVERY byte is bit-exact!
    vram.apply_bridge(bridge);
    for (int l = 0; l < L; ++l) {
        const auto* lp = bridge.layer_plan(l);
        CHECK(lp != nullptr);
        CHECK(lp->union_tokens.size() == 23);
        for (size_t i = 0; i < lp->union_tokens.size(); ++i) {
            const uint32_t tok = lp->union_tokens[i];
            const int32_t slot = lp->vram_slots[i];
            const auto expect = make_k4v2_row(l, tok, 1u);
            CHECK(std::memcmp(vram.slot_ptr(l, slot), expect.data(), 240) == 0);
            // Verify bitmask: shared tokens have bits 0..6 set; unique token has only bit m set.
            if (tok >= 10u && tok < 26u) {
                CHECK(lp->slot_bitmasks[i] == ((uint64_t{1} << M) - 1ULL));
            } else {
                const uint32_t m = tok - 100u;
                CHECK(lp->slot_bitmasks[i] == (uint64_t{1} << m));
            }
        }
    }
    CHECK(bridge.commit_wave(tracker, tel1.wave_epoch));

    // Wave 2: identical request -> 100% hit rate, 0 bytes staged!
    LazyKvWaveTelemetry tel2{};
    CHECK(bridge.plan_dsa_wave(wave1, pool, tracker, &tel2));
    CHECK(tel2.ok);
    CHECK(tel2.hit_count == size_t(L) * 23);
    CHECK(tel2.miss_count == 0);
    CHECK(tel2.bytes_staged == 0);
    CHECK(approx_eq(tel2.hit_rate, 1.0));
    CHECK(approx_eq(tel2.pci_est_ms, 0.0));
    CHECK(tel2.slabs_used == 0u);
    CHECK(bridge.commit_wave(tracker, tel2.wave_epoch));

    // Wave 3: 16 hits + 4 new misses per layer.
    std::vector<std::vector<std::vector<uint32_t>>> wave3(L);
    for (int l = 0; l < L; ++l) {
        wave3[l].resize(1);
        for (uint32_t k = 0; k < 16; ++k) wave3[l][0].push_back(10u + k);
        for (uint32_t k = 0; k < 4; ++k) wave3[l][0].push_back(500u + k);
    }
    LazyKvWaveTelemetry tel3{};
    CHECK(bridge.plan_dsa_wave(wave3, pool, tracker, &tel3));
    CHECK(tel3.hit_count == size_t(L) * 16);
    CHECK(tel3.miss_count == size_t(L) * 4);
    CHECK(approx_eq(tel3.hit_rate, 16.0 / 20.0));
    vram.apply_bridge(bridge);
    CHECK(bridge.commit_wave(tracker, tel3.wave_epoch));

    for (int l = 0; l < L; ++l) {
        CHECK(tracker.validate_invariants(l));
    }
}

void test_sink_pinning_and_no_stale_uninitialized_reads() {
    std::printf("  [3] Sink pinning (0 stale uninitialized reads)...\n");

    constexpr int L = 8;
    constexpr size_t S = 8; // Tight VRAM slots to force heavy eviction pressure
    constexpr uint32_t N = 256;

    LazyChunkedKvPoolConfig pcfg{};
    pcfg.num_layers = L;
    pcfg.chunk_tokens = 256;
    pcfg.row_bytes = 240;
    pcfg.cacheline_align_rows = false;
    pcfg.max_seq_tokens = N;
    pcfg.max_total_bytes = 16ULL * kLazyKvMiB;
    LazyChunkedKvPool pool(pcfg);

    HotKvLruConfig hcfg{};
    hcfg.num_layers = L;
    hcfg.slots_per_layer = S;
    hcfg.max_pinned_per_layer = 4;
    hcfg.row_bytes = 240;
    HotKvLruTracker tracker(hcfg);

    LazyKvBridgeConfig bcfg{};
    bcfg.num_dsa_layers = L;
    bcfg.max_seq_tokens = N;
    bcfg.hot_slots_per_layer = S;
    bcfg.max_verify_rows = 4;
    bcfg.max_topk_per_row = 8;
    LazyKvBridge bridge;
    CHECK(bridge.init(bcfg));

    SimVramCache vram;
    vram.init(L, S, 240);

    // Pin sink tokens 0..3 BEFORE they are resident in VRAM.
    CHECK(bridge.pin_sink_tokens(tracker, 4) == size_t(L) * 4);
    for (int l = 0; l < L; ++l) {
        for (uint32_t tok = 0; tok < 4; ++tok) {
            CHECK(tracker.is_pinned(l, tok));
            CHECK(!tracker.is_resident(l, tok)); // MUST NOT be falsely treated as uploaded!
        }
    }

    // Write rows into pageable DDR5.
    for (int l = 0; l < L; ++l) {
        for (uint32_t pos = 0; pos < 64; ++pos) {
            const auto row = make_k4v2_row(l, pos, 7u);
            CHECK(pool.write_row(l, pos, row.data(), row.size()));
        }
    }

    // First wave requesting sinks 0..3 MUST treat all 4 as misses and stage them!
    std::vector<std::vector<std::vector<uint32_t>>> w1(L, {{0u, 1u, 2u, 3u}});
    LazyKvWaveTelemetry tel1{};
    CHECK(bridge.plan_dsa_wave(w1, pool, tracker, &tel1));
    CHECK(tel1.hit_count == 0);
    CHECK(tel1.miss_count == size_t(L) * 4);
    vram.apply_bridge(bridge);
    CHECK(bridge.commit_wave(tracker, tel1.wave_epoch));

    // Verify all 4 sinks are now resident and bit-exact.
    for (int l = 0; l < L; ++l) {
        for (uint32_t tok = 0; tok < 4; ++tok) {
            CHECK(tracker.is_resident(l, tok));
            const int32_t s = tracker.lookup_slot(l, tok);
            const auto expect = make_k4v2_row(l, tok, 7u);
            CHECK(std::memcmp(vram.slot_ptr(l, s), expect.data(), 240) == 0);
        }
    }

    // Flood cache with unpinned tokens to force eviction; sinks MUST survive!
    for (uint32_t base = 10; base < 50; base += 4) {
        std::vector<std::vector<std::vector<uint32_t>>> wf(L, {{base, base + 1, base + 2, base + 3}});
        LazyKvWaveTelemetry t{};
        CHECK(bridge.plan_dsa_wave(wf, pool, tracker, &t));
        vram.apply_bridge(bridge);
        CHECK(bridge.commit_wave(tracker, t.wave_epoch));
    }

    // Sinks 0..3 MUST still hit 100% with 0 bytes staged!
    LazyKvWaveTelemetry tel_sinks{};
    CHECK(bridge.plan_dsa_wave(w1, pool, tracker, &tel_sinks));
    CHECK(tel_sinks.hit_count == size_t(L) * 4);
    CHECK(tel_sinks.miss_count == 0);
    CHECK(tel_sinks.bytes_staged == 0);
    CHECK(bridge.commit_wave(tracker, tel_sinks.wave_epoch));

    for (int l = 0; l < L; ++l) {
        CHECK(tracker.validate_invariants(l));
    }
}

void test_rollback_truncate_and_spec_reject_safety() {
    std::printf("  [4] Rollback/truncation & spec-reject safety (no stale KV)...\n");

    constexpr int L = 8;
    constexpr size_t S = 64;
    constexpr uint32_t N = 512;

    LazyChunkedKvPoolConfig pcfg{};
    pcfg.num_layers = L;
    pcfg.chunk_tokens = 128;
    pcfg.row_bytes = 240;
    pcfg.cacheline_align_rows = false;
    pcfg.max_seq_tokens = N;
    pcfg.max_total_bytes = 16ULL * kLazyKvMiB;
    LazyChunkedKvPool pool(pcfg);

    HotKvLruConfig hcfg{};
    hcfg.num_layers = L;
    hcfg.slots_per_layer = S;
    hcfg.max_pinned_per_layer = 8;
    hcfg.row_bytes = 240;
    HotKvLruTracker tracker(hcfg);

    LazyKvBridgeConfig bcfg{};
    bcfg.num_dsa_layers = L;
    bcfg.max_seq_tokens = N;
    bcfg.hot_slots_per_layer = S;
    bcfg.max_verify_rows = 4;
    bcfg.max_topk_per_row = 16;
    LazyKvBridge bridge;
    CHECK(bridge.init(bcfg));

    SimVramCache vram;
    vram.init(L, S, 240);

    // Write gen=1 rows for pos 0..200.
    for (int l = 0; l < L; ++l) {
        for (uint32_t pos = 0; pos <= 200; ++pos) {
            const auto row = make_k4v2_row(l, pos, 1u);
            CHECK(pool.write_row(l, pos, row.data(), row.size()));
        }
        // Pin a token ABOVE rollback point to verify rollback invalidates pinned too!
        CHECK(tracker.pin_token(l, 150u));
    }

    // Commit wave touching pos 100 and 150 (gen=1).
    std::vector<std::vector<std::vector<uint32_t>>> w_gen1(L, {{100u, 150u}});
    LazyKvWaveTelemetry tel1{};
    CHECK(bridge.plan_dsa_wave(w_gen1, pool, tracker, &tel1));
    vram.apply_bridge(bridge);
    CHECK(bridge.commit_wave(tracker, tel1.wave_epoch));

    // Start an UNCOMMITTED wave touching pos 160..170.
    std::vector<std::vector<std::vector<uint32_t>>> w_uncommitted(L, {{160u, 165u, 170u}});
    LazyKvWaveTelemetry tel_u{};
    CHECK(bridge.plan_dsa_wave(w_uncommitted, pool, tracker, &tel_u));
    CHECK(bridge.has_active_wave());
    CHECK(!bridge.copy_descs().empty());

    // Spec-reject rollback to committed_len = 120!
    const uint64_t old_epoch = tel_u.wave_epoch;
    (void)bridge.on_spec_reject(pool, tracker, 120);
    CHECK(!bridge.has_active_wave());
    CHECK(bridge.copy_descs().empty());
    CHECK(bridge.slab_descs().empty());
    CHECK(bridge.total_uncommitted_invalidations() > 0);
    CHECK(bridge.bridge_epoch() > old_epoch);
    // Stale commit MUST fail!
    CHECK(!bridge.commit_wave(tracker, old_epoch));

    // Verify pos 100 (< 120) stays resident, while pos 150 (even pinned!) is gone.
    for (int l = 0; l < L; ++l) {
        CHECK(tracker.is_resident(l, 100u));
        CHECK(!tracker.is_cached(l, 150u));
        CHECK(!tracker.is_cached(l, 160u));
    }

    // Rewrite NEW gen=2 bytes at pos 120..160 (including old position 150!).
    for (int l = 0; l < L; ++l) {
        for (uint32_t pos = 120; pos <= 160; ++pos) {
            const auto row = make_k4v2_row(l, pos, 2u);
            CHECK(pool.write_row(l, pos, row.data(), row.size()));
        }
    }

    // Next wave requesting pos 150 MUST miss and serve NEW gen=2 bytes, NEVER gen=1!
    std::vector<std::vector<std::vector<uint32_t>>> w_gen2(L, {{100u, 150u}});
    LazyKvWaveTelemetry tel2{};
    CHECK(bridge.plan_dsa_wave(w_gen2, pool, tracker, &tel2));
    CHECK(tel2.hit_count == size_t(L) * 1);  // pos 100 hit
    CHECK(tel2.miss_count == size_t(L) * 1); // pos 150 miss (new gen=2!)
    vram.apply_bridge(bridge);
    for (int l = 0; l < L; ++l) {
        const auto* lp = bridge.layer_plan(l);
        int32_t slot150 = -1;
        for (size_t i = 0; i < lp->union_tokens.size(); ++i) {
            if (lp->union_tokens[i] == 150u) slot150 = lp->vram_slots[i];
        }
        CHECK(slot150 >= 0);
        const auto expect_new = make_k4v2_row(l, 150u, 2u);
        const auto expect_old = make_k4v2_row(l, 150u, 1u);
        CHECK(std::memcmp(vram.slot_ptr(l, slot150), expect_new.data(), 240) == 0);
        CHECK(std::memcmp(vram.slot_ptr(l, slot150), expect_old.data(), 240) != 0);
    }
    CHECK(bridge.commit_wave(tracker, tel2.wave_epoch));

    // Also test on_truncate(0) full release.
    (void)bridge.on_truncate(pool, tracker, 0);
    CHECK(pool.allocated_bytes() == 0);
    for (int l = 0; l < L; ++l) {
        CHECK(tracker.cached_count(l) == 0);
        CHECK(tracker.validate_invariants(l));
    }
}

void test_tombstone_journal_filtering() {
    std::printf("  [5] TombstoneJournal filtering (1.00 MiB @ 8M bitmap)...\n");

    // Verify 8M TombstoneBitmap is exact 1.00 MiB!
    tombstone_journal::TombstoneBitmap bm8m(kLazyKvSeqTier8M);
    CHECK(bm8m.bitmap_bytes() == kLazyKvMiB);

    constexpr int L = 8;
    constexpr uint32_t N = 256;
    LazyChunkedKvPoolConfig pcfg{};
    pcfg.num_layers = L;
    pcfg.chunk_tokens = 256;
    pcfg.row_bytes = 240;
    pcfg.cacheline_align_rows = false;
    pcfg.max_seq_tokens = N;
    pcfg.max_total_bytes = 16ULL * kLazyKvMiB;
    LazyChunkedKvPool pool(pcfg);

    HotKvLruConfig hcfg{};
    hcfg.num_layers = L;
    hcfg.slots_per_layer = 64;
    hcfg.max_pinned_per_layer = 8;
    hcfg.row_bytes = 240;
    HotKvLruTracker tracker(hcfg);

    LazyKvBridgeConfig bcfg{};
    bcfg.num_dsa_layers = L;
    bcfg.max_seq_tokens = N;
    bcfg.hot_slots_per_layer = 64;
    bcfg.max_verify_rows = 4;
    bcfg.max_topk_per_row = 32;
    LazyKvBridge bridge;
    CHECK(bridge.init(bcfg));

    for (int l = 0; l < L; ++l) {
        for (uint32_t pos = 0; pos < N; ++pos) {
            const auto row = make_k4v2_row(l, pos, 3u);
            CHECK(pool.write_row(l, pos, row.data(), row.size()));
        }
    }

    tombstone_journal::TombstoneBitmap tomb(N);
    CHECK(tomb.mark_range_dead(10, 20) == 10);

    // Request tokens 5..24 (20 tokens/layer, 10 of which are tombstoned).
    std::vector<std::vector<std::vector<uint32_t>>> wave(L);
    for (int l = 0; l < L; ++l) {
        wave[l].resize(1);
        for (uint32_t pos = 5; pos < 25; ++pos) {
            wave[l][0].push_back(pos);
        }
    }

    LazyKvWaveTelemetry tel{};
    CHECK(bridge.plan_dsa_wave(wave, pool, tracker, &tel, &tomb));
    CHECK(tel.tombstoned_skipped == size_t(L) * 10);
    CHECK(tel.union_count == size_t(L) * 10);
    CHECK(tel.miss_count == size_t(L) * 10);
    CHECK(bridge.commit_wave(tracker, tel.wave_epoch));

    for (int l = 0; l < L; ++l) {
        for (uint32_t dead = 10; dead < 20; ++dead) {
            CHECK(!tracker.is_cached(l, dead));
        }
        for (uint32_t live = 5; live < 10; ++live) {
            CHECK(tracker.is_resident(l, live));
        }
        for (uint32_t live = 20; live < 25; ++live) {
            CHECK(tracker.is_resident(l, live));
        }
        CHECK(tracker.validate_invariants(l));
    }
}

void test_worst_case_100pct_miss_32mib_staging_chunking() {
    std::printf("  [6] Worst-case 100%% miss wave chunking (26.25 MiB across 2x16 MiB ping-pong)...\n");

    constexpr int L = 8;
    constexpr int M = 7;
    constexpr uint32_t K = 2048;
    constexpr uint32_t PER_LAYER_UNIQUE = M * K; // 14,336 unique tokens/layer
    constexpr size_t S = PER_LAYER_UNIQUE;       // Exact fit per layer

    LazyChunkedKvPoolConfig pcfg{};
    pcfg.num_layers = L;
    pcfg.chunk_tokens = 16384;
    pcfg.row_bytes = 240;
    pcfg.cacheline_align_rows = false;
    pcfg.max_seq_tokens = 16384;
    pcfg.max_total_bytes = 64ULL * kLazyKvMiB;
    LazyChunkedKvPool pool(pcfg);

    HotKvLruConfig hcfg{};
    hcfg.num_layers = L;
    hcfg.slots_per_layer = S;
    hcfg.max_pinned_per_layer = 16;
    hcfg.row_bytes = 240;
    HotKvLruTracker tracker(hcfg);

    LazyKvBridgeConfig bcfg{};
    bcfg.num_dsa_layers = L;
    bcfg.row_bytes = 240;
    bcfg.row_stride_bytes = 240;
    bcfg.max_seq_tokens = 16384;
    bcfg.half_buffer_bytes = 16ULL * kLazyKvMiB; // 2 x 16 MiB = 32 MiB pinned cap
    bcfg.hot_slots_per_layer = S;
    bcfg.max_verify_rows = M;
    bcfg.max_topk_per_row = K;
    LazyKvBridge bridge;
    CHECK(bridge.init(bcfg));

    SimVramCache vram;
    vram.init(L, S, 240);

    // Fill pageable DDR5.
    for (int l = 0; l < L; ++l) {
        for (uint32_t pos = 0; pos < PER_LAYER_UNIQUE; ++pos) {
            const auto row = make_k4v2_row(l, pos, 9u);
            CHECK(pool.write_row(l, pos, row.data(), row.size()));
        }
    }

    // Build worst-case 100% unique miss wave: 8 * 7 * 2048 = 114,688 rows * 240 B = 26.25 MiB!
    std::vector<std::vector<std::vector<uint32_t>>> wave(L);
    for (int l = 0; l < L; ++l) {
        wave[l].resize(M);
        for (int m = 0; m < M; ++m) {
            wave[l][m].reserve(K);
            const uint32_t base = static_cast<uint32_t>(m) * K;
            for (uint32_t k = 0; k < K; ++k) {
                wave[l][m].push_back(base + k);
            }
        }
    }

    std::vector<uint8_t> seen_bufs;
    size_t callback_rows = 0;
    size_t callback_bytes = 0;
    LazyKvWaveTelemetry tel{};
    const bool ok = bridge.plan_dsa_wave(
        wave, pool, tracker, &tel, nullptr,
        [&](const StagingSlabDesc& slab, const uint8_t* slab_ptr, const StagingCopyDesc* descs) {
            seen_bufs.push_back(slab.buf_idx);
            callback_rows += slab.desc_count;
            callback_bytes += slab.byte_len;
            CHECK(slab.byte_len <= 16ULL * kLazyKvMiB);
            CHECK(slab.byte_len == size_t(slab.desc_count) * 240ULL);
            vram.apply_slab(slab, slab_ptr, descs);
        });
    CHECK(ok);
    CHECK(tel.miss_count == size_t(L) * PER_LAYER_UNIQUE);
    CHECK(tel.bytes_staged == size_t(L) * PER_LAYER_UNIQUE * 240ULL);
    CHECK(tel.bytes_staged == 27525120ULL); // Exact 26.25 MiB
    CHECK(tel.slabs_used == 2u);
    CHECK(seen_bufs.size() == 2u);
    CHECK(seen_bufs[0] == 0u && seen_bufs[1] == 1u);
    CHECK(tel.max_slab_bytes == 69905ULL * 240ULL); // floor(16 MiB / 240) * 240 = 16,777,200 B
    CHECK(callback_rows == tel.miss_count);
    CHECK(callback_bytes == tel.bytes_staged);

    // Spot-check every layer's first, middle, and last row + periodic stride bit-exactness.
    for (int l = 0; l < L; ++l) {
        const auto* lp = bridge.layer_plan(l);
        for (size_t i = 0; i < lp->union_tokens.size(); i += 17) {
            const uint32_t tok = lp->union_tokens[i];
            const int32_t slot = lp->vram_slots[i];
            const auto expect = make_k4v2_row(l, tok, 9u);
            CHECK(std::memcmp(vram.slot_ptr(l, slot), expect.data(), 240) == 0);
        }
        const size_t last = lp->union_tokens.size() - 1;
        const auto expect_last = make_k4v2_row(l, lp->union_tokens[last], 9u);
        CHECK(std::memcmp(vram.slot_ptr(l, lp->vram_slots[last]), expect_last.data(), 240) == 0);
    }
    CHECK(bridge.commit_wave(tracker, tel.wave_epoch));

    // Second wave with smaller 2 MiB half-buffer to test > 2 ping-pong slab alternation (0,1,0,1,...).
    LazyKvBridgeConfig bcfg_small = bcfg;
    bcfg_small.half_buffer_bytes = 2ULL * kLazyKvMiB;
    LazyKvBridge bridge_small;
    CHECK(bridge_small.init(bcfg_small));
    tracker.reset_all();
    vram.init(L, S, 240);

    std::vector<uint8_t> small_bufs;
    LazyKvWaveTelemetry tel_s{};
    CHECK(bridge_small.plan_dsa_wave(
        wave, pool, tracker, &tel_s, nullptr,
        [&](const StagingSlabDesc& slab, const uint8_t* slab_ptr, const StagingCopyDesc* descs) {
            small_bufs.push_back(slab.buf_idx);
            CHECK(slab.byte_len <= 2ULL * kLazyKvMiB);
            vram.apply_slab(slab, slab_ptr, descs);
        }));
    CHECK(tel_s.slabs_used >= 13u); // ceil(26.25 MiB / 2 MiB) = 14 slabs
    for (size_t i = 0; i < small_bufs.size(); ++i) {
        CHECK(small_bufs[i] == static_cast<uint8_t>(i & 1u));
    }
    CHECK(bridge_small.commit_wave(tracker, tel_s.wave_epoch));
    for (int l = 0; l < L; ++l) {
        CHECK(tracker.validate_invariants(l));
    }
}

void test_missing_row_rejection() {
    std::printf("  [7] Missing/unwritten row rejection & partial abort...\n");

    constexpr int L = 8;
    LazyChunkedKvPoolConfig pcfg{};
    pcfg.num_layers = L;
    pcfg.chunk_tokens = 256;
    pcfg.row_bytes = 240;
    pcfg.cacheline_align_rows = false;
    pcfg.max_seq_tokens = 256;
    pcfg.max_total_bytes = 16ULL * kLazyKvMiB;
    LazyChunkedKvPool pool(pcfg);

    HotKvLruConfig hcfg{};
    hcfg.num_layers = L;
    hcfg.slots_per_layer = 32;
    hcfg.max_pinned_per_layer = 4;
    hcfg.row_bytes = 240;
    HotKvLruTracker tracker(hcfg);

    LazyKvBridgeConfig bcfg{};
    bcfg.num_dsa_layers = L;
    bcfg.max_seq_tokens = 256;
    bcfg.hot_slots_per_layer = 32;
    bcfg.max_verify_rows = 2;
    bcfg.max_topk_per_row = 8;
    LazyKvBridge bridge;
    CHECK(bridge.init(bcfg));

    // Write only pos 0 and 2 (leave gap at pos 1).
    for (int l = 0; l < L; ++l) {
        const auto r0 = make_k4v2_row(l, 0u, 1u);
        const auto r2 = make_k4v2_row(l, 2u, 1u);
        CHECK(pool.write_row(l, 0u, r0.data(), r0.size()));
        CHECK(pool.write_row(l, 2u, r2.data(), r2.size()));
    }

    // Request gap pos 1 with allow_missing = false -> MUST fail cleanly!
    std::vector<std::vector<std::vector<uint32_t>>> wave(L, {{0u, 1u, 2u}});
    LazyKvWaveTelemetry tel{};
    CHECK(!bridge.plan_dsa_wave(wave, pool, tracker, &tel, nullptr, nullptr, false));
    CHECK(!tel.ok);
    CHECK(!bridge.has_active_wave());
    for (int l = 0; l < L; ++l) {
        CHECK(tracker.in_flight_wave_count(l) == 0);
        CHECK(tracker.cached_count(l) == 0);
        CHECK(tracker.validate_invariants(l));
    }

    // With allow_missing = true, gap pos 1 is skipped and pos 0 & 2 succeed.
    LazyKvWaveTelemetry tel_ok{};
    CHECK(bridge.plan_dsa_wave(wave, pool, tracker, &tel_ok, nullptr, nullptr, true));
    CHECK(tel_ok.ok);
    CHECK(tel_ok.missing_skipped == size_t(L) * 1);
    CHECK(tel_ok.miss_count == size_t(L) * 2);
    CHECK(bridge.commit_wave(tracker, tel_ok.wave_epoch));
}

} // namespace

int main() {
    std::printf("Running W6-4 LazyKvBridge CPU/ASan/UBSan test suite...\n");
    test_budget_arithmetic_and_guards();
    test_roundtrip_hit_miss_dedup_and_m7_verify();
    test_sink_pinning_and_no_stale_uninitialized_reads();
    test_rollback_truncate_and_spec_reject_safety();
    test_tombstone_journal_filtering();
    test_worst_case_100pct_miss_32mib_staging_chunking();
    test_missing_row_rejection();

    std::printf("\nResult: %d checks passed, %d failed\n", g_checks - g_failures, g_failures);
    return (g_failures == 0) ? 0 : 1;
}
