/*
 * test_uki_freekv_clock_unit.cpp
 * ==============================
 * Offline CPU-only unit tests & benchmarks for nemochonk_uki_freekv_clock.hpp:
 *   1. Bit-exact 1,920 B token-major layout vs layer-major reference (8 DSA layers)
 *   2. Exact cross-layer union deduplication, ratio r = |U|/K & auto-bypass gate (r > 2.0)
 *   3. Zero hot-path heap allocation verification for both TokenMajorKvStore & LockFreeClockCache
 *   4. FreeKvDoubleBuffer alignment, sizing (15 MiB @ 4,096 tok) & swap verification
 *   5. LockFreeClockCache correctness, churn stability, hit-rate, POD device_view &
 *      ns/op speed benchmark vs std::unordered_map + std::list LRU (must be > 5x faster!)
 *   6. ConcurrentClockCache multi-threaded lock-free stress test (8 threads, zero mutexes)
 *   7. RetroInferV2TailCorrector 2nd-order Taylor diagonal-variance LSE accuracy
 *      vs exact full softmax (must achieve > 50% error reduction vs 1st-order centroid-only!)
 */

#include "nemochonk_uki_freekv_clock.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <list>
#include <new>
#include <random>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace hf::nemochonk::uki_clock;

// ============================================================================
// Scoped Global Heap-Allocation Counter (verifies zero hot-path allocations)
// ============================================================================

static std::atomic<uint64_t> g_alloc_count{0u};
static std::atomic<bool>     g_track_allocs{false};

void* operator new(std::size_t n) {
    if (g_track_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1u, std::memory_order_relaxed);
    }
    void* p = std::malloc(n == 0u ? 1u : n);
    if (!p) throw std::bad_alloc();
    return p;
}

void operator delete(void* p) noexcept {
    std::free(p);
}

void operator delete(void* p, std::size_t) noexcept {
    std::free(p);
}

void* operator new(std::size_t n, std::align_val_t al) {
    if (g_track_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1u, std::memory_order_relaxed);
    }
    const std::size_t a = std::max(static_cast<std::size_t>(al), sizeof(void*));
    const std::size_t sz = (n == 0u) ? a : ((n + a - 1u) & ~(a - 1u));
    void* p = std::aligned_alloc(a, sz);
    if (!p) throw std::bad_alloc();
    return p;
}

void operator delete(void* p, std::align_val_t) noexcept {
    std::free(p);
}

void operator delete(void* p, std::size_t, std::align_val_t) noexcept {
    std::free(p);
}

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg); \
            ++g_failures;                                                      \
        }                                                                      \
    } while (0)

#define CHECK_NEAR(a, b, tol, msg)                                             \
    do {                                                                       \
        const double _a = static_cast<double>(a);                              \
        const double _b = static_cast<double>(b);                              \
        if (std::fabs(_a - _b) > (tol)) {                                      \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (got %.9g, exp %.9g, tol %.3g)\n", \
                         __FILE__, __LINE__, msg, _a, _b, static_cast<double>(tol)); \
            ++g_failures;                                                      \
        }                                                                      \
    } while (0)

struct ScopedAllocGuard {
    uint64_t start = 0u;
    ScopedAllocGuard() noexcept {
        g_alloc_count.store(0u, std::memory_order_seq_cst);
        g_track_allocs.store(true, std::memory_order_seq_cst);
    }
    ~ScopedAllocGuard() noexcept {
        g_track_allocs.store(false, std::memory_order_seq_cst);
    }
    uint64_t count() const noexcept {
        return g_alloc_count.load(std::memory_order_seq_cst);
    }
};

// Classic std::unordered_map + std::list LRU reference for speed & hit-rate comparison.
class ReferenceLruCache {
public:
    explicit ReferenceLruCache(std::size_t cap) : cap_(cap) {
        map_.reserve(cap * 2u);
    }

    bool access(uint32_t key) {
        auto it = map_.find(key);
        if (it != map_.end()) {
            order_.splice(order_.begin(), order_, it->second);
            ++hits_;
            return true;
        }
        ++misses_;
        if (order_.size() == cap_) {
            const uint32_t victim = order_.back();
            order_.pop_back();
            map_.erase(victim);
        }
        order_.push_front(key);
        map_[key] = order_.begin();
        return false;
    }

    double hit_rate() const noexcept {
        const uint64_t total = hits_ + misses_;
        return (total > 0u) ? (static_cast<double>(hits_) / static_cast<double>(total)) : 0.0;
    }

private:
    std::size_t cap_;
    std::list<uint32_t> order_;
    std::unordered_map<uint32_t, std::list<uint32_t>::iterator> map_;
    uint64_t hits_ = 0u;
    uint64_t misses_ = 0u;
};

void fill_pattern_240b(uint8_t* dst, uint32_t tok, std::size_t layer) {
    uint64_t s = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(tok) * 0xBF58476D1CE4E5B9ULL)
                                       ^ (static_cast<uint64_t>(layer) * 0x94D049BB133111EBULL);
    for (std::size_t i = 0u; i < kEdenK4V2RowBytes; ++i) {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        dst[i] = static_cast<uint8_t>((s * 0x2545F4914F6CDD1DULL) >> 56);
    }
}

double exact_lse_from_keys(
    const float* q,
    const float* keys,
    std::size_t  count,
    std::size_t  dim,
    float        attn_scale)
{
    double max_z = -std::numeric_limits<double>::infinity();
    double sum_e = 0.0;
    const double lam = static_cast<double>(attn_scale);
    for (std::size_t i = 0u; i < count; ++i) {
        double dot = 0.0;
        const float* k = keys + i * dim;
        for (std::size_t d = 0u; d < dim; ++d) {
            dot += static_cast<double>(q[d]) * static_cast<double>(k[d]);
        }
        const double z = lam * dot;
        if (z > max_z) {
            sum_e = sum_e * std::exp(max_z - z) + 1.0;
            max_z = z;
        } else {
            sum_e += std::exp(z - max_z);
        }
    }
    return max_z + std::log(sum_e);
}

// ============================================================================
// Test 1: Token-Major 1,920 B Bit-Exact Layout & Remap Parity
// ============================================================================

void test_token_major_bit_exact() {
    std::printf("[TEST] TokenMajorKvStore bit-exact 1,920 B layout & remap...\n");

    static_assert(sizeof(TokenMajorRow) == 1920u);
    static_assert(alignof(TokenMajorRow) == 64u);
    static_assert(kCacheLinesPerToken == 30u);

    constexpr std::size_t kNumToks = 8192u;
    std::vector<std::vector<uint8_t>> layer_major(kNumDsaLayers);
    const uint8_t* layer_bases[kNumDsaLayers]{};
    for (std::size_t l = 0u; l < kNumDsaLayers; ++l) {
        layer_major[l].resize(kNumToks * kEdenK4V2RowBytes);
        for (std::size_t t = 0u; t < kNumToks; ++t) {
            fill_pattern_240b(layer_major[l].data() + t * kEdenK4V2RowBytes,
                              static_cast<uint32_t>(t), l);
        }
        layer_bases[l] = layer_major[l].data();
    }

    // 1a. Verify 64-byte alignment and append_token_all_layers (8 ptrs, packed, per-layer).
    TokenMajorKvStore store(kNumToks, 2.0, 16384u);
    CHECK((reinterpret_cast<std::uintptr_t>(store.data()) & 63u) == 0u,
          "TokenMajorKvStore backing buffer must be 64-byte aligned");
    CHECK(store.storage_bytes() == kNumToks * 1920u,
          "TokenMajorKvStore storage_bytes must equal N * 1,920 B");

    for (std::size_t t = 0u; t < kNumToks / 3u; ++t) {
        const uint8_t* ptrs[kNumDsaLayers]{};
        for (std::size_t l = 0u; l < kNumDsaLayers; ++l) {
            ptrs[l] = layer_bases[l] + t * kEdenK4V2RowBytes;
        }
        store.append_token_all_layers(static_cast<uint32_t>(t), ptrs);
    }
    for (std::size_t t = kNumToks / 3u; t < (2u * kNumToks) / 3u; ++t) {
        alignas(64) uint8_t packed[kTokenMajorRowBytes];
        for (std::size_t l = 0u; l < kNumDsaLayers; ++l) {
            std::memcpy(packed + l * kEdenK4V2RowBytes,
                        layer_bases[l] + t * kEdenK4V2RowBytes, kEdenK4V2RowBytes);
        }
        store.append_token_all_layers(static_cast<uint32_t>(t), packed);
    }
    for (std::size_t t = (2u * kNumToks) / 3u; t < kNumToks; ++t) {
        for (std::size_t l = 0u; l < kNumDsaLayers; ++l) {
            store.write_token_layer(static_cast<uint32_t>(t), l,
                                    layer_bases[l] + t * kEdenK4V2RowBytes);
        }
    }

    std::size_t byte_mismatches = 0u;
    for (std::size_t t = 0u; t < kNumToks; ++t) {
        for (std::size_t l = 0u; l < kNumDsaLayers; ++l) {
            const uint8_t* got = store.layer_row_ptr(static_cast<uint32_t>(t), l);
            const uint8_t* ref = layer_bases[l] + t * kEdenK4V2RowBytes;
            if (std::memcmp(got, ref, kEdenK4V2RowBytes) != 0) ++byte_mismatches;
        }
    }
    CHECK(byte_mismatches == 0u, "Bit-exact mismatch in append/write token-major layout");

    // 1b. Verify import_from_layer_major produces identical bytes.
    TokenMajorKvStore store2(kNumToks, 2.0, 16384u);
    store2.import_from_layer_major(layer_bases, kNumToks);
    CHECK(std::memcmp(store.data(), store2.data(), kNumToks * kTokenMajorRowBytes) == 0,
          "import_from_layer_major must be bit-identical to append_token_all_layers");

    // 1c. Verify FreeKvDoubleBuffer sizing & alignment (default 4,096 tok = 15.0 MiB).
    FreeKvDoubleBuffer ring(kDefaultFreeKvCapTokens);
    CHECK(ring.total_bytes() == 15ULL * 1024ULL * 1024ULL,
          "FreeKvDoubleBuffer(4096) must be exactly 15.0 MiB");
    CHECK((reinterpret_cast<std::uintptr_t>(ring.front()) & 63u) == 0u &&
          (reinterpret_cast<std::uintptr_t>(ring.back()) & 63u) == 0u,
          "FreeKvDoubleBuffer planes must be 64-byte aligned");

    // 1d. Build realistic cross-layer top-k lists (K = 2048, r = 1.5 -> |U| = 3072).
    std::mt19937 rng(42u);
    constexpr std::size_t K = kDefaultDsaTopK;
    std::vector<std::array<uint32_t, K>> topk(kNumDsaLayers);
    std::vector<uint32_t> pool(kNumToks);
    for (std::size_t i = 0u; i < kNumToks; ++i) pool[i] = static_cast<uint32_t>(i);
    std::shuffle(pool.begin(), pool.end(), rng);

    // Base shared set of 1536 tokens + per-layer unique slice (1536 + 8*192 = 3072 exact!).
    std::vector<std::vector<uint32_t>> remap(kNumDsaLayers, std::vector<uint32_t>(K, 0u));
    const uint32_t* topk_ptrs[kNumDsaLayers]{};
    uint32_t* remap_ptrs[kNumDsaLayers]{};
    for (std::size_t l = 0u; l < kNumDsaLayers; ++l) {
        for (std::size_t i = 0u; i < 1536u; ++i) topk[l][i] = pool[i];
        for (std::size_t i = 0u; i < 512u; ++i)  topk[l][1536u + i] = pool[1536u + ((l * 192u + i) % 1536u)];
        // Last layer wraps cleanly across [1536..3071] so exact union = 3072.
        std::shuffle(topk[l].begin(), topk[l].end(), rng);
        topk_ptrs[l] = topk[l].data();
        remap_ptrs[l] = remap[l].data();
    }
    // Force exact coverage of [0..3071].
    std::unordered_set<uint32_t> expected_u;
    for (std::size_t l = 0u; l < kNumDsaLayers; ++l) {
        for (std::size_t i = 0u; i < K; ++i) expected_u.insert(topk[l][i]);
    }

    std::vector<uint32_t> unique_ids(kDefaultFreeKvCapTokens, 0u);
    GatherResult res{};
    {
        ScopedAllocGuard guard;
        const std::size_t counts[kNumDsaLayers] = {K, K, K, K, K, K, K, K};
        res = store.gather_into_back_buffer(ring, topk_ptrs, counts,
                                            unique_ids.data(), remap_ptrs, true);
        CHECK(guard.count() == 0u, "gather_union_batch hot path must perform ZERO heap allocations");
    }

    CHECK(!res.bypassed, "r <= 2.0 must NOT bypass");
    CHECK(res.mode == GatherMode::TokenMajorUnion, "Mode must be TokenMajorUnion");
    CHECK(res.unique_count == expected_u.size(), "Exact cross-layer union count mismatch");
    CHECK(res.rows_copied == res.unique_count, "rows_copied must equal unique_count");
    CHECK(res.bytes_copied == res.unique_count * 1920u, "bytes_copied must equal |U| * 1920");

    // Verify every single (layer, i) via remap resolves bit-identically to layer-major ref!
    const uint8_t* gathered = ring.back_bytes();
    std::size_t gather_err = 0u;
    for (std::size_t l = 0u; l < kNumDsaLayers; ++l) {
        for (std::size_t i = 0u; i < K; ++i) {
            const uint32_t tok = topk[l][i];
            const uint32_t slot = remap[l][i];
            if (slot >= res.unique_count || unique_ids[slot] != tok) {
                ++gather_err;
                continue;
            }
            const uint8_t* got = gathered + static_cast<std::size_t>(slot) * kTokenMajorRowBytes
                                          + l * kEdenK4V2RowBytes;
            const uint8_t* ref = layer_bases[l] + static_cast<std::size_t>(tok) * kEdenK4V2RowBytes;
            if (std::memcmp(got, ref, kEdenK4V2RowBytes) != 0) ++gather_err;
        }
    }
    CHECK(gather_err == 0u, "Gathered token-major rows via remap must be bit-identical across 8 layers");

    // Verify extract_layer_slice parity.
    std::vector<uint8_t> extracted(res.unique_count * kEdenK4V2RowBytes);
    store.extract_layer_slice(5u, unique_ids.data(), res.unique_count, extracted.data());
    std::size_t ext_err = 0u;
    for (std::size_t i = 0u; i < res.unique_count; ++i) {
        if (std::memcmp(extracted.data() + i * kEdenK4V2RowBytes,
                        layer_bases[5] + unique_ids[i] * kEdenK4V2RowBytes,
                        kEdenK4V2RowBytes) != 0) {
            ++ext_err;
        }
    }
    CHECK(ext_err == 0u, "extract_layer_slice must match layer-major reference");

    // Verify ring swap toggles active buffer.
    const std::size_t idx0 = ring.active_index();
    ring.swap();
    CHECK(ring.active_index() == (idx0 ^ 1u), "FreeKvDoubleBuffer::swap() must toggle index");
    std::printf("  PASS: |U|=%zu, r=%.3f, fetch_reduction=%.2fx, 0 heap allocs\n",
                res.unique_count, res.union_ratio, res.row_fetch_reduction);
}

// ============================================================================
// Test 2: Exact Cross-Layer Union Ratio r & Auto-Bypass Gate (r > 2.0)
// ============================================================================

void test_union_ratio_and_bypass_gate() {
    std::printf("[TEST] Cross-layer union ratio r & auto-bypass gate (r > 2.0)...\n");

    constexpr std::size_t K = 2048u;
    constexpr std::size_t kMaxToks = 32768u;
    TokenMajorKvStore store(kMaxToks, /*threshold=*/2.0, /*max_remap=*/16384u);
    std::vector<uint8_t> staging(16384u * kTokenMajorRowBytes);

    auto run_case = [&](std::size_t target_union, bool expect_bypass, double exp_reduction, const char* label) {
        std::array<std::vector<uint32_t>, kNumDsaLayers> topk;
        const uint32_t* ptrs[kNumDsaLayers]{};
        const std::size_t extra_total = target_union - K;
        std::size_t cursor = K;
        // Layer 0 retains the full [0..K-1] base set so exact |U| == K + extra_total.
        for (std::size_t l = 0u; l < kNumDsaLayers; ++l) {
            topk[l].resize(K);
            const std::size_t own = (l == 0u) ? 0u :
                ((extra_total * l) / (kNumDsaLayers - 1u) -
                 (extra_total * (l - 1u)) / (kNumDsaLayers - 1u));
            const std::size_t clamped_own = std::min(own, K);
            for (std::size_t i = 0u; i < K - clamped_own; ++i) {
                topk[l][i] = static_cast<uint32_t>(i);
            }
            for (std::size_t i = 0u; i < clamped_own; ++i) {
                topk[l][K - clamped_own + i] = static_cast<uint32_t>(cursor++);
            }
            ptrs[l] = topk[l].data();
        }
        const GatherResult r = store.gather_union_batch(
            ptrs, K, staging.data(), 16384u, nullptr, nullptr, /*honor_bypass_gate=*/true);

        const double exp_ratio = static_cast<double>(target_union) / static_cast<double>(K);
        CHECK(r.unique_count == target_union, label);
        CHECK_NEAR(r.union_ratio, exp_ratio, 1e-9, label);
        CHECK_NEAR(r.row_fetch_reduction, exp_reduction, 1e-6, label);
        CHECK(r.bypassed == expect_bypass, label);
        if (expect_bypass) {
            CHECK(r.mode == GatherMode::BypassLayerMajor, "Bypass mode must be BypassLayerMajor");
            CHECK(r.rows_copied == 0u, "Bypassed gather must copy 0 rows");
        } else {
            CHECK(r.mode == GatherMode::TokenMajorUnion, "Active mode must be TokenMajorUnion");
            CHECK(r.rows_copied == target_union, "Active gather must copy exact |U| rows");
        }
        std::printf("  %-18s: |U|=%5zu, r=%.4f, reduction=%.2fx, bypassed=%d\n",
                    label, r.unique_count, r.union_ratio, r.row_fetch_reduction, r.bypassed ? 1 : 0);
    };

    run_case(2048u,  false, 8.0,            "r=1.00 (full)");
    run_case(2560u,  false, 6.4,            "r=1.25 (6.4x)");
    run_case(3072u,  false, 16.0 / 3.0,     "r=1.50 (5.33x)");
    run_case(4096u,  false, 4.0,            "r=2.00 (boundary)");
    run_case(4097u,  true,  16384.0/4097.0, "r=2.0005 (gate)");
    run_case(5120u,  true,  3.2,            "r=2.50 (bypass)");
    run_case(11223u, true,  16384.0/11223.0,"r=5.48 (low-ovlp)");

    // Ensure bitmap sparse reset left zero residual bits across repeated runs.
    std::array<std::vector<uint32_t>, kNumDsaLayers> single;
    const uint32_t* sptrs[kNumDsaLayers]{};
    const std::size_t scnts[kNumDsaLayers] = {4, 4, 4, 4, 4, 4, 4, 4};
    for (std::size_t l = 0u; l < kNumDsaLayers; ++l) {
        single[l] = {10u, 20u, 30u, 40u};
        sptrs[l] = single[l].data();
    }
    const GatherResult probe = store.measure_union_ratio(sptrs, scnts);
    CHECK(probe.unique_count == 4u, "Sparse bitmap reset must leave no stale bits");
}

// ============================================================================
// Test 3: LockFreeClockCache Correctness, Hit Rate & Speed Bench vs LRU
// ============================================================================

void test_clock_cache_and_benchmark() {
    std::printf("[TEST] LockFreeClockCache correctness, hit rate & speed vs LRU...\n");

    // 3a. Correctness & heavy churn (500,000 ops over cap = 1024).
    constexpr std::size_t kSmallCap = 1024u;
    LockFreeClockCache clock_small(kSmallCap);
    std::mt19937 rng(12345u);
    std::uniform_int_distribution<uint32_t> churn_dist(0u, 16383u);

    {
        // Warm up capacity before checking zero allocs.
        ScopedAllocGuard guard;
        for (int i = 0; i < 500000; ++i) {
            const uint32_t key = churn_dist(rng);
            const ClockAdmitResult r = clock_small.lookup_or_admit(key);
            CHECK(r.slot < kSmallCap, "Slot must be < capacity");
        }
        CHECK(guard.count() == 0u, "LockFreeClockCache hot path must perform ZERO heap allocations");
    }

    CHECK(clock_small.occupancy() == kSmallCap, "Occupancy must equal capacity after churn");
    std::unordered_set<uint32_t> seen_keys;
    for (uint32_t s = 0u; s < kSmallCap; ++s) {
        const uint32_t k = clock_small.key_at_slot(s);
        CHECK(k != kEmptyKey, "Occupied slot key must not be kEmptyKey");
        CHECK(seen_keys.insert(k).second, "No duplicate keys allowed in CLOCK cache");
        CHECK(clock_small.peek(k) == s, "peek(slot_key[s]) must map back to exact slot s");
    }

    // Verify GPU-graph POD device_view exposes identical layout.
    const ClockDeviceTableView dv = clock_small.device_view();
    CHECK(dv.table != nullptr && dv.slot_key != nullptr &&
          dv.slot_ref != nullptr && dv.clock_hand != nullptr &&
          dv.capacity == kSmallCap && (dv.table_mask & (dv.table_mask + 1u)) == 0u,
          "ClockDeviceTableView POD layout invariant failed");

    // 3b. Hit-rate & speed benchmark across L2-tiny (4K), L3-KV hit-path (64K),
    //     and realistic long-context KV churn (256K, 80/20 over 8M token space).
    constexpr std::size_t kNumOps = 2000000u;
    auto bench_regime = [&](std::size_t cap, double hot_prob, const char* label, bool require_5x) {
        std::vector<uint32_t> trace(kNumOps);
        std::uniform_real_distribution<double> coin(0.0, 1.0);
        std::uniform_int_distribution<uint32_t> hot_dist(0u, static_cast<uint32_t>(cap / 2u - 1u));
        std::uniform_int_distribution<uint32_t> cold_dist(static_cast<uint32_t>(cap / 2u), 8388607u);
        for (std::size_t i = 0u; i < kNumOps; ++i) {
            trace[i] = (coin(rng) < hot_prob) ? (hot_dist(rng) * 31u + 5u) : cold_dist(rng);
        }

        LockFreeClockCache clock_cache(cap);
        ReferenceLruCache  lru_cache(cap);
        if (hot_prob >= 0.999) {
            for (uint32_t k = 0u; k < static_cast<uint32_t>(cap / 2u); ++k) {
                clock_cache.lookup_or_admit(k * 31u + 5u);
                lru_cache.access(k * 31u + 5u);
            }
        }

        uint64_t sink_clk = 0u;
        const uint64_t pre_hits_clk = clock_cache.stats().hits;
        const uint64_t pre_miss_clk = clock_cache.stats().misses;
        const auto t0_clk = std::chrono::steady_clock::now();
        for (std::size_t i = 0u; i < kNumOps; ++i) {
            sink_clk += clock_cache.lookup_or_admit(trace[i]).slot;
        }
        const auto t1_clk = std::chrono::steady_clock::now();

        uint64_t sink_lru = 0u;
        const auto t0_lru = std::chrono::steady_clock::now();
        for (std::size_t i = 0u; i < kNumOps; ++i) {
            sink_lru += lru_cache.access(trace[i]) ? 1u : 0u;
        }
        const auto t1_lru = std::chrono::steady_clock::now();
        volatile uint64_t sink_out = sink_clk ^ sink_lru;
        (void)sink_out;

        const double ns_clk = std::chrono::duration<double, std::nano>(t1_clk - t0_clk).count() /
                              static_cast<double>(kNumOps);
        const double ns_lru = std::chrono::duration<double, std::nano>(t1_lru - t0_lru).count() /
                              static_cast<double>(kNumOps);
        const double speedup = ns_lru / ns_clk;
        const uint64_t d_hits = clock_cache.stats().hits - pre_hits_clk;
        const uint64_t d_miss = clock_cache.stats().misses - pre_miss_clk;
        const double hr_clk = static_cast<double>(d_hits) / static_cast<double>(d_hits + d_miss);
        const double hr_lru = static_cast<double>(sink_lru) / static_cast<double>(kNumOps);

        std::printf("  %-24s: CLOCK=%6.2f ns/op (hr=%.3f, %4zu KiB) | LRU=%6.2f ns/op (hr=%.3f) | %.2fx\n",
                    label, ns_clk, hr_clk, clock_cache.footprint_bytes() / 1024u,
                    ns_lru, hr_lru, speedup);
        CHECK(std::fabs(hr_clk - hr_lru) < 0.05, "2-bit CLOCK hit rate should closely track LRU");
        if (require_5x) {
            CHECK(speedup > 5.0, "LockFreeClockCache must be > 5x faster than unordered_map+list LRU");
        }
    };

    bench_regime(4096u,   0.80, "cap=4K   (80/20, L2)",   false);
    bench_regime(65536u,  1.00, "cap=64K  (100% hit)",    false);
    bench_regime(262144u, 0.80, "cap=256K (80/20, L3)",   true);
}

// ============================================================================
// Test 4: ConcurrentClockCache Multi-Threaded Lock-Free Stress Test
// ============================================================================

void test_concurrent_clock_cache() {
    std::printf("[TEST] ConcurrentClockCache 8-thread lock-free stress test...\n");

    constexpr std::size_t kCap = 2048u;
    constexpr int kThreads = 8;
    constexpr int kOpsPerThread = 100000;
    ConcurrentClockCache ccache(kCap);

    std::atomic<uint64_t> total_hits{0u};
    std::vector<std::thread> workers;
    workers.reserve(kThreads);

    for (int tid = 0; tid < kThreads; ++tid) {
        workers.emplace_back([&, tid]() {
            std::mt19937 lrng(static_cast<uint32_t>(1000 + tid * 37));
            std::uniform_real_distribution<double> coin(0.0, 1.0);
            std::uniform_int_distribution<uint32_t> hot(0u, 1023u);
            std::uniform_int_distribution<uint32_t> cold(1024u, 16383u);
            uint64_t local_hits = 0u;
            for (int i = 0; i < kOpsPerThread; ++i) {
                const uint32_t key = (coin(lrng) < 0.80) ? hot(lrng) : cold(lrng);
                const ClockAdmitResult r = ccache.lookup_or_admit(key);
                if (r.slot >= kCap) {
                    ++g_failures;
                }
                if (r.hit) ++local_hits;
            }
            total_hits.fetch_add(local_hits, std::memory_order_relaxed);
        });
    }
    for (auto& th : workers) th.join();

    const ClockCacheStats st = ccache.stats();
    const double hr = static_cast<double>(total_hits.load()) /
                      static_cast<double>(kThreads * kOpsPerThread);
    CHECK(st.occupancy <= kCap, "ConcurrentClockCache occupancy must not exceed capacity");
    CHECK(hr > 0.70, "ConcurrentClockCache hit rate must stay high (> 0.70) under contention");
    std::printf("  PASS: %d ops across %d threads, occ=%u/%u, hit_rate=%.3f\n",
                kThreads * kOpsPerThread, kThreads, st.occupancy, st.capacity, hr);
}

// ============================================================================
// Test 5: RetroInferV2TailCorrector 2nd-Order Taylor LSE Accuracy
// ============================================================================

void test_retroinfer_v2_tail_corrector() {
    std::printf("[TEST] RetroInferV2TailCorrector 2nd-order Taylor LSE vs exact softmax...\n");

    constexpr std::size_t kDim = 128u;
    constexpr std::size_t kBlockTokens = 128u;
    constexpr std::size_t kTailBlocks = 64u;
    constexpr std::size_t kFetchedBlocks = 8u;
    constexpr std::size_t kTotalBlocks = kTailBlocks + kFetchedBlocks;
    constexpr std::size_t kNumQueries = 256u;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(kDim));

    std::mt19937 rng(777u);
    std::normal_distribution<float> n01(0.0f, 1.0f);
    std::uniform_real_distribution<float> std_dist(0.5f, 3.0f);

    RetroInferV2TailCorrector corrector(kTotalBlocks, kDim);
    std::vector<std::vector<float>> block_keys(kTotalBlocks, std::vector<float>(kBlockTokens * kDim));
    std::vector<uint32_t> tail_ids;
    std::vector<uint32_t> fetched_ids;

    // Generate anisotropic Gaussian clusters matching real rotated KV tail blocks.
    for (std::size_t b = 0u; b < kTotalBlocks; ++b) {
        std::vector<float> mu_true(kDim), sigma_true(kDim);
        for (std::size_t d = 0u; d < kDim; ++d) {
            mu_true[d] = n01(rng) * 0.6f;
            sigma_true[d] = std_dist(rng); // anisotropic per-dimension variance!
        }
        for (std::size_t i = 0u; i < kBlockTokens; ++i) {
            for (std::size_t d = 0u; d < kDim; ++d) {
                block_keys[b][i * kDim + d] = mu_true[d] + sigma_true[d] * n01(rng);
            }
        }
        corrector.set_block_from_keys(b, block_keys[b].data(), kBlockTokens);
        if (b < kFetchedBlocks) fetched_ids.push_back(static_cast<uint32_t>(b));
        else                    tail_ids.push_back(static_cast<uint32_t>(b));
    }

    // Flatten tail keys for exact ground-truth LSE computation.
    std::vector<float> all_tail_keys;
    all_tail_keys.reserve(kTailBlocks * kBlockTokens * kDim);
    for (uint32_t b : tail_ids) {
        all_tail_keys.insert(all_tail_keys.end(), block_keys[b].begin(), block_keys[b].end());
    }

    double sum_abs_err_1st = 0.0;
    double sum_abs_err_2nd = 0.0;
    double sum_sq_err_1st = 0.0;
    double sum_sq_err_2nd = 0.0;

    std::vector<float> q(kDim), q_scaled(kDim);
    for (std::size_t qi = 0u; qi < kNumQueries; ++qi) {
        for (std::size_t d = 0u; d < kDim; ++d) {
            q[d] = n01(rng) * 1.4f;
            q_scaled[d] = q[d] * attn_scale;
        }
        const double lse_exact = exact_lse_from_keys(
            q.data(), all_tail_keys.data(), kTailBlocks * kBlockTokens, kDim, attn_scale);
        const double lse_1st = corrector.compute_tail_lse(
            q.data(), tail_ids.data(), tail_ids.size(), attn_scale, /*second_order=*/false);
        const double lse_2nd = corrector.compute_tail_lse(
            q.data(), tail_ids.data(), tail_ids.size(), attn_scale, /*second_order=*/true);

        // Verify parity between explicit tail list, unfetched-complement list, and pre-scaled q.
        if (qi == 0u) {
            const double lse_comp = corrector.compute_unfetched_tail_lse(
                q.data(), fetched_ids.data(), fetched_ids.size(), attn_scale, true);
            const double lse_prescaled = corrector.compute_tail_lse(
                q_scaled.data(), tail_ids.data(), tail_ids.size(), /*attn_scale=*/1.0f, true);
            CHECK_NEAR(lse_2nd, lse_comp, 1e-12, "Unfetched complement LSE must match explicit list");
            CHECK_NEAR(lse_2nd, lse_prescaled, 1e-5, "Pre-scaled q (scale=1) must match attn_scale");
        }

        const double e1 = lse_1st - lse_exact;
        const double e2 = lse_2nd - lse_exact;
        sum_abs_err_1st += std::fabs(e1);
        sum_abs_err_2nd += std::fabs(e2);
        sum_sq_err_1st += e1 * e1;
        sum_sq_err_2nd += e2 * e2;
    }

    const double mae_1st = sum_abs_err_1st / static_cast<double>(kNumQueries);
    const double mae_2nd = sum_abs_err_2nd / static_cast<double>(kNumQueries);
    const double rmse_1st = std::sqrt(sum_sq_err_1st / static_cast<double>(kNumQueries));
    const double rmse_2nd = std::sqrt(sum_sq_err_2nd / static_cast<double>(kNumQueries));
    const double mae_reduction = 1.0 - (mae_2nd / mae_1st);
    const double rmse_reduction = 1.0 - (rmse_2nd / rmse_1st);

    std::printf("  1st-order centroid MAE=%.4f, RMSE=%.4f\n", mae_1st, rmse_1st);
    std::printf("  2nd-order Taylor   MAE=%.4f, RMSE=%.4f\n", mae_2nd, rmse_2nd);
    std::printf("  ERROR REDUCTION: MAE %.1f%%, RMSE %.1f%% (required > 50%%)\n",
                mae_reduction * 100.0, rmse_reduction * 100.0);

    CHECK(mae_reduction > 0.50, "2nd-order Taylor must reduce MAE by > 50% vs 1st-order");
    CHECK(rmse_reduction > 0.50, "2nd-order Taylor must reduce RMSE by > 50% vs 1st-order");

    // Edge cases: empty tail -> -inf; merge_lse & blend_output exactness.
    const double empty_lse = corrector.compute_tail_lse(q.data(), nullptr, 0u, attn_scale, true);
    CHECK(empty_lse == -std::numeric_limits<double>::infinity(), "Empty tail LSE must be -inf");

    const TailMergeResult m = RetroInferV2TailCorrector::merge_lse(2.0, 2.0);
    CHECK_NEAR(m.total_lse, 2.0 + std::log(2.0), 1e-12, "merge_lse(2,2) must equal 2 + ln(2)");
    CHECK_NEAR(m.active_scale, 0.5, 1e-12, "Equal LSE active_scale must be 0.5");
    CHECK_NEAR(m.tail_scale, 0.5, 1e-12, "Equal LSE tail_scale must be 0.5");

    const float act_v[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const float tail_v[4] = {5.0f, 6.0f, 7.0f, 8.0f};
    float out_v[4]{};
    RetroInferV2TailCorrector::blend_output(act_v, 0.0, tail_v, std::log(3.0), 4u, out_v);
    for (int i = 0; i < 4; ++i) {
        CHECK_NEAR(out_v[i], 0.25f * act_v[i] + 0.75f * tail_v[i], 1e-6, "blend_output mismatch");
    }

    // Exact stateless tail_lse_raw parity check against explicit 2-block hand calculation.
    const float q_raw[2] = {1.0f, 2.0f};
    const float mu_raw[4] = {0.5f, -0.25f, 1.0f, 0.0f};
    const float var_raw[4] = {0.4f, 0.2f, 0.1f, 0.5f};
    const uint32_t cnt_raw[2] = {128u, 64u};
    const double t0 = std::log(128.0) + (1.0 * double(mu_raw[0]) + 2.0 * double(mu_raw[1]))
                    + 0.5 * (1.0 * double(var_raw[0]) + 4.0 * double(var_raw[1]));
    const double t1 = std::log(64.0)  + (1.0 * double(mu_raw[2]) + 2.0 * double(mu_raw[3]))
                    + 0.5 * (1.0 * double(var_raw[2]) + 4.0 * double(var_raw[3]));
    const double expected_raw = std::log(std::exp(t0) + std::exp(t1));
    const double got_raw = RetroInferV2TailCorrector::tail_lse_raw(
        q_raw, mu_raw, var_raw, cnt_raw, 2u, 2u, 1.0f, true);
    CHECK_NEAR(got_raw, expected_raw, 1e-12, "tail_lse_raw must match exact closed-form formula");
}

} // namespace

int main() {
    std::printf("=== W29-9 UKI-Gather + FreeKV + RetroInferV2 CLOCK Cache Unit Tests ===\n");
    test_token_major_bit_exact();
    test_union_ratio_and_bypass_gate();
    test_clock_cache_and_benchmark();
    test_concurrent_clock_cache();
    test_retroinfer_v2_tail_corrector();

    if (g_failures == 0) {
        std::printf("=== ALL TESTS PASSED (0 failures) ===\n");
        return 0;
    }
    std::fprintf(stderr, "=== FAILED (%d failures) ===\n", g_failures);
    return 1;
}
