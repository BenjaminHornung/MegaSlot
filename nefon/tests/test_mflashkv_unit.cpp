// W30B-MFlashKV standalone unit tests & real DDR5 / NVMe SSD benchmarks (0% GPU).
// Build (WSL2): g++ -std=c++20 -O3 -march=native -pthread -Wall -Wextra -Werror -Inefon/include nefon/tests/test_mflashkv_unit.cpp -o /tmp/w30b_mflash_test

#include "nemochonk_mflashkv.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#if defined(__linux__) || defined(__unix__)
#include <unistd.h>
#endif

using namespace hf::nemochonk::mflashkv;

namespace {

using SteadyClock = std::chrono::steady_clock;

double elapsed_us(SteadyClock::time_point t0, SteadyClock::time_point t1) noexcept {
    return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

void normalize_vec(std::vector<float>& v, std::size_t off, std::size_t dim) noexcept {
    double nsq = 0.0;
    for (std::size_t d = 0u; d < dim; ++d) {
        const double x = static_cast<double>(v[off + d]);
        nsq += x * x;
    }
    const float inv = (nsq > 0.0) ? static_cast<float>(1.0 / std::sqrt(nsq)) : 0.0f;
    for (std::size_t d = 0u; d < dim; ++d) {
        v[off + d] *= inv;
    }
}

void normalize_arr(float v[kIndexDim]) noexcept {
    double nsq = 0.0;
    for (std::size_t d = 0u; d < kIndexDim; ++d) {
        const double x = static_cast<double>(v[d]);
        nsq += x * x;
    }
    const float inv = (nsq > 0.0) ? static_cast<float>(1.0 / std::sqrt(nsq)) : 0.0f;
    for (std::size_t d = 0u; d < kIndexDim; ++d) {
        v[d] *= inv;
    }
}

float cosine_arr(const float a[kIndexDim], const float b[kIndexDim]) noexcept {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t d = 0u; d < kIndexDim; ++d) {
        dot += static_cast<double>(a[d]) * static_cast<double>(b[d]);
        na += static_cast<double>(a[d]) * static_cast<double>(a[d]);
        nb += static_cast<double>(b[d]) * static_cast<double>(b[d]);
    }
    const double den = std::sqrt(na * nb);
    return (den > 0.0) ? static_cast<float>(dot / den) : 0.0f;
}

// Mix unit vector u with fresh orthogonal noise to achieve target cosine similarity c.
void sample_with_cosine(
    const float base[kIndexDim],
    float target_cos,
    std::mt19937& rng,
    float out[kIndexDim]) noexcept
{
    std::normal_distribution<float> nd(0.0f, 1.0f);
    float noise[kIndexDim]{};
    double proj = 0.0;
    for (std::size_t d = 0u; d < kIndexDim; ++d) {
        noise[d] = nd(rng);
        proj += static_cast<double>(noise[d]) * static_cast<double>(base[d]);
    }
    for (std::size_t d = 0u; d < kIndexDim; ++d) {
        noise[d] -= static_cast<float>(proj) * base[d];
    }
    normalize_arr(noise);
    const float c = std::clamp(target_cos, -1.0f, 1.0f);
    const float s = std::sqrt(std::max(0.0f, 1.0f - c * c));
    for (std::size_t d = 0u; d < kIndexDim; ++d) {
        out[d] = c * base[d] + s * noise[d];
    }
    normalize_arr(out);
}

void require(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        std::exit(1);
    }
}

struct FileCleanupGuard {
    std::string path;
    ~FileCleanupGuard() noexcept {
#if NC_MFLASH_POSIX
        if (!path.empty()) (void)::unlink(path.c_str());
#endif
    }
};

// ============================================================================
// Test 1: 4 KiB Page Layout, Bit-Exact K4V2 Pack/Unpack, CRC-32C & SIMD Parity
// ============================================================================

void test_page_layout_and_roundtrip() {
    static_assert(sizeof(MFlashPageHeader) == 256u);
    static_assert(sizeof(MFlashKvPage4K) == 4096u);
    static_assert(alignof(MFlashKvPage4K) == 4096u);
    require(sizeof(MFlashKvPage4K) == 4096u, "MFlashKvPage4K size != 4096");
    require(alignof(MFlashKvPage4K) == 4096u, "MFlashKvPage4K align != 4096");

    std::mt19937 rng(42);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::normal_distribution<float> f_dist(0.0f, 1.0f);

    alignas(4096) MFlashKvPage4K page{};
    std::array<uint8_t, kTokensPerPage * kK4V2RowBytes> src_rows{};
    std::array<uint8_t, kTokensPerPage * kK4V2RowBytes> dst_rows{};
    std::array<float, kTokensPerPage * kIndexDim> keys{};

    for (auto& b : src_rows) b = static_cast<uint8_t>(byte_dist(rng));
    for (auto& x : keys) x = f_dist(rng);

    // Full 16-token page roundtrip.
    require(pack_k4v2_page(page, 3u, 12345u, src_rows.data(), 16u, keys.data(), true, 99u),
            "pack_k4v2_page full failed");
    require(page.header.layer_id == 3u && page.header.page_id == 12345u &&
            page.header.valid_tokens == 16u && page.header.write_seq == 99u,
            "page header fields mismatch");
    uint16_t got_valid = 0u;
    require(unpack_k4v2_page(page, dst_rows.data(), 16u, &got_valid, true),
            "unpack_k4v2_page full failed");
    require(got_valid == 16u, "got_valid != 16");
    require(std::memcmp(src_rows.data(), dst_rows.data(), src_rows.size()) == 0,
            "full K4V2 payload not bit-exact");

    // Verify centroid residual radius upper bound holds for every token in page.
    for (std::size_t j = 0u; j < 16u; ++j) {
        double dsq = 0.0;
        for (std::size_t d = 0u; d < kIndexDim; ++d) {
            const float mu_hat = static_cast<float>(page.header.centroid[d]) * page.header.centroid_scale;
            const double diff = static_cast<double>(keys[j * kIndexDim + d]) - static_cast<double>(mu_hat);
            dsq += diff * diff;
        }
        const float dist = static_cast<float>(std::sqrt(dsq));
        require(dist <= page.header.centroid_radius + 1e-4f, "centroid_radius bound violated");
    }

    // Partial 7-token page roundtrip.
    dst_rows.fill(0xAAu);
    require(pack_k4v2_page(page, 7u, 88u, src_rows.data(), 7u, keys.data(), true, 100u),
            "pack_k4v2_page partial failed");
    require(unpack_k4v2_page(page, dst_rows.data(), 16u, &got_valid, true),
            "unpack_k4v2_page partial failed");
    require(got_valid == 7u, "got_valid != 7");
    require(std::memcmp(src_rows.data(), dst_rows.data(), 7u * kK4V2RowBytes) == 0,
            "partial K4V2 payload not bit-exact");

    // CRC corruption must fail verification.
    page.payload[17] ^= 0x01u;
    require(!unpack_k4v2_page(page, dst_rows.data(), 16u, &got_valid, true),
            "CRC-32C did not detect payload bit flip");

    // SIMD dot product parity check vs exact scalar reference.
    for (int trial = 0; trial < 200; ++trial) {
        float q[kIndexDim];
        uint8_t c_u8[kIndexDim];
        int8_t c_i8[kIndexDim];
        for (std::size_t d = 0u; d < kIndexDim; ++d) {
            q[d] = f_dist(rng);
            const int v = (byte_dist(rng) % 255) - 127;
            c_i8[d] = static_cast<int8_t>(v);
            c_u8[d] = static_cast<uint8_t>(static_cast<uint8_t>(c_i8[d]) ^ 0x80u);
        }
        const QuantizedQuery128 qq = quantize_query_128(q);
        int32_t ref = 0;
        for (std::size_t d = 0u; d < kIndexDim; ++d) {
            ref += static_cast<int32_t>(c_i8[d]) * static_cast<int32_t>(qq.q_i8[d]);
        }
        require(dot_bias128_u8_i8(c_u8, qq) == ref, "dot_bias128_u8_i8 SIMD mismatch");
        require(dot_i8_128(c_i8, qq) == ref, "dot_i8_128 SIMD mismatch");
    }

    std::printf("[PASS] Test 1: sizeof(MFlashKvPage4K)=%zu align=%zu, bit-exact 16x240B roundtrip, CRC-32C & SIMD parity OK\n",
                sizeof(MFlashKvPage4K), alignof(MFlashKvPage4K));
}

// ============================================================================
// Test 2: Shared 64 MiB CLOCK Page Cache Stress (16 Concurrent Requests)
// ============================================================================

void test_clock_cache_stress() {
    constexpr std::size_t kPoolPages = 16384u; // Exact 64.00 MiB pool
    MFlashClockPageCache cache(kPoolPages);
    require(cache.pool_bytes() == 64ULL * 1024ULL * 1024ULL, "pool_bytes != 64 MiB");

    // 2a. Fail-closed all-pinned check on a tiny 8-page cache.
    {
        MFlashClockPageCache tiny(8u);
        std::array<uint32_t, 8> slots{};
        for (uint32_t i = 0u; i < 8u; ++i) {
            slots[i] = tiny.reserve_slot(PageKey{1u, 0u, i}, true);
            require(slots[i] != kInvalidSlot, "tiny pin failed");
        }
        require(tiny.reserve_slot(PageKey{1u, 0u, 99u}, true) == kInvalidSlot,
                "all-pinned cache did not fail closed");
        tiny.unpin(slots[3]);
        const uint32_t s_new = tiny.reserve_slot(PageKey{1u, 0u, 99u}, true);
        require(s_new == slots[3], "CLOCK did not evict the sole unpinned slot");
        tiny.unpin(s_new);
        for (uint32_t i = 0u; i < 8u; ++i) {
            if (i != 3u) tiny.unpin(slots[i]);
        }
        require(tiny.stats().pinned_pages == 0u, "tiny pinned leak");
    }

    // 2b. 16 concurrent requests hammering the 64 MiB pool with pin protection + eviction.
    constexpr uint32_t kNumReqs = 16u;
    constexpr std::size_t kOpsPerReq = 6000u;
    std::atomic<uint64_t> checksum_errors{0u};
    std::atomic<uint64_t> total_lookups{0u};

    const auto t0 = SteadyClock::now();
    std::vector<std::thread> threads;
    threads.reserve(kNumReqs);
    for (uint32_t r = 0u; r < kNumReqs; ++r) {
        threads.emplace_back([&, r]() {
            std::mt19937 rng(1000u + r);
            std::uniform_int_distribution<uint32_t> pid_dist(0u, 2500u); // 16 * 2500 = 40,000 >> 16,384!
            std::vector<std::pair<PageKey, uint32_t>> held_pins;
            held_pins.reserve(16u);
            for (std::size_t op = 0u; op < kOpsPerReq; ++op) {
                const uint32_t layer = static_cast<uint32_t>(op % kCoreV7DsaLayers);
                const uint32_t pid = pid_dist(rng);
                const PageKey key{r, layer, pid};
                const bool pin_now = (held_pins.size() < 8u && (op % 7u == 0u));
                bool hit = false;
                const uint32_t slot = cache.reserve_slot(key, pin_now, &hit);
                if (slot == kInvalidSlot) continue;
                MFlashKvPage4K* p = cache.page_ptr(slot);
                const uint32_t tag = (r << 20) ^ (layer << 16) ^ pid;
                if (!hit) {
                    p->header.magic = kPageMagic;
                    p->header.layer_id = static_cast<uint16_t>(layer);
                    p->header.page_id = pid;
                    p->header.crc32 = tag;
                } else {
                    if (p->header.magic == kPageMagic && p->header.crc32 != tag) {
                        checksum_errors.fetch_add(1u, std::memory_order_relaxed);
                    }
                }
                if (pin_now) {
                    held_pins.push_back({key, slot});
                }
                total_lookups.fetch_add(1u, std::memory_order_relaxed);
                if (held_pins.size() >= 8u && (op % 5u == 0u)) {
                    const auto [pkey, pslot] = held_pins.back();
                    held_pins.pop_back();
                    const MFlashKvPage4K* vp = cache.page_ptr(pslot);
                    const uint32_t vtag = (pkey.req_id << 20) ^ (pkey.layer_id << 16) ^ pkey.page_id;
                    if (vp->header.crc32 != vtag) {
                        checksum_errors.fetch_add(1u, std::memory_order_relaxed);
                    }
                    cache.unpin(pslot);
                }
            }
            for (const auto& [pkey, pslot] : held_pins) {
                const MFlashKvPage4K* vp = cache.page_ptr(pslot);
                const uint32_t vtag = (pkey.req_id << 20) ^ (pkey.layer_id << 16) ^ pkey.page_id;
                if (vp->header.crc32 != vtag) {
                    checksum_errors.fetch_add(1u, std::memory_order_relaxed);
                }
                cache.unpin(pslot);
            }
        });
    }
    for (auto& th : threads) th.join();
    const double stress_us = elapsed_us(t0, SteadyClock::now());

    require(checksum_errors.load() == 0u, "CLOCK cache pin protection violated");
    const auto st_mid = cache.stats();
    require(st_mid.pinned_pages == 0u, "pinned_pages leak after worker join");
    require(st_mid.evictions > 0u, "stress test did not trigger evictions");

    // 2c. Single-thread O(1) lookup latency measurement.
    constexpr std::size_t kBenchLookups = 200000u;
    std::mt19937 rng_b(777);
    std::uniform_int_distribution<uint32_t> r_dist(0u, kNumReqs - 1u);
    std::uniform_int_distribution<uint32_t> p_dist(0u, 2500u);
    std::size_t sink = 0u;
    const auto tl0 = SteadyClock::now();
    for (std::size_t i = 0u; i < kBenchLookups; ++i) {
        const uint32_t s = cache.lookup_and_pin(
            PageKey{r_dist(rng_b), static_cast<uint32_t>(i % kCoreV7DsaLayers), p_dist(rng_b)}, false);
        sink += (s != kInvalidSlot) ? 1u : 0u;
    }
    const double ns_per_lookup = (elapsed_us(tl0, SteadyClock::now()) * 1000.0) / static_cast<double>(kBenchLookups);

    // 2d. Evict all requests and verify zero leaks.
    std::size_t total_removed = 0u;
    for (uint32_t r = 0u; r < kNumReqs; ++r) {
        total_removed += cache.evict_request(r);
    }
    const auto st_end = cache.stats();
    require(total_removed == st_mid.resident_pages, "evict_request count mismatch");
    require(st_end.resident_pages == 0u && st_end.pinned_pages == 0u, "CLOCK cache leaked pages");

    std::printf(
        "[PASS] Test 2: 64 MiB CLOCK stress (16 reqs, %.1f ms): ops=%llu inserts=%llu evictions=%llu pin_skips=%llu "
        "hit_rate=%.1f%% lookup=%.1f ns/op (found=%zu) leaks=0\n",
        stress_us * 1e-3,
        static_cast<unsigned long long>(total_lookups.load()),
        static_cast<unsigned long long>(st_mid.inserts),
        static_cast<unsigned long long>(st_mid.evictions),
        static_cast<unsigned long long>(st_mid.pin_skips),
        st_mid.hit_rate() * 100.0,
        ns_per_lookup,
        sink);
}

// Helper: populate synthetic clustered 128-D page index.
void build_clustered_index(
    MFlashPageIndex& idx,
    std::vector<float>& topics,
    std::size_t n_topics,
    std::mt19937& rng)
{
    std::normal_distribution<float> nd(0.0f, 1.0f);
    topics.assign(n_topics * kIndexDim, 0.0f);
    for (std::size_t t = 0u; t < n_topics; ++t) {
        for (std::size_t d = 0u; d < kIndexDim; ++d) topics[t * kIndexDim + d] = nd(rng);
        normalize_vec(topics, t * kIndexDim, kIndexDim);
    }
    const std::size_t n_pages = idx.num_pages();
    std::uniform_int_distribution<std::size_t> tdist(0u, n_topics - 1u);
    for (std::size_t p = 0u; p < n_pages; ++p) {
        // Assign coherent runs of 8 pages per topic for realistic temporal/cluster structure.
        const std::size_t t = ((p / 8u) + tdist(rng) / n_topics) % n_topics;
        float v[kIndexDim];
        sample_with_cosine(topics.data() + t * kIndexDim, 0.88f, rng, v);
        idx.set_from_f32(p, v, 0.15f);
    }
}

// ============================================================================
// Test 3: L-4 Lookahead + In-VRAM Reselect Quality vs Full Oracle (1M tokens)
// ============================================================================

void test_lookahead_and_reselect_quality() {
    constexpr std::size_t kPages1M = 65536u; // 1,048,576 tokens @ 16 tok/page
    constexpr std::size_t kTopP = 128u;      // 128 pages = 2,048 tokens
    constexpr std::size_t kCachePerLayer = 2048u; // 8 MiB/layer == 64 MiB shared across 8 DSA layers
    constexpr int kSteps = 200;
    constexpr std::size_t kTopics = 256u;

    std::mt19937 rng(2026);
    MFlashPageIndex idx(kPages1M);
    std::vector<float> topics;
    build_clustered_index(idx, topics, kTopics, rng);

    LookaheadConfig lcfg{};
    lcfg.alpha = 0.5f;
    lcfg.radius_alpha = 0.0f;
    lcfg.base_p = kTopP;
    lcfg.min_p = 96u;
    lcfg.max_p = 192u;
    lcfg.pin_recent_pages = 2u;
    lcfg.pin_sink_page0 = true;
    lcfg.scan_threads = 8u;
    MFlashLookaheadPredictor pred(lcfg);
    MFlashClockPageCache cache(kCachePerLayer);

    std::vector<uint32_t> oracle_ids(kTopP);
    std::vector<uint32_t> pref_ids(lcfg.max_p);
    std::vector<uint32_t> resel_ids(kTopP);
    std::vector<uint32_t> pin_slots;
    pin_slots.reserve(lcfg.max_p);

    // Pre-seed a realistic smooth random walk query inside topic space.
    float q_state[kIndexDim];
    std::memcpy(q_state, topics.data(), kIndexDim * sizeof(float));
    std::uniform_real_distribution<float> cos_e_dist(0.85f, 0.92f);
    std::uniform_real_distribution<float> cos_step_dist(0.90f, 0.95f);

    double sum_pref_recall = 0.0;
    double sum_resel_recall = 0.0;
    double sum_pref_mass = 0.0;
    double sum_resel_mass = 0.0;
    std::size_t total_rescued = 0u;
    double sum_cos_pred = 0.0;
    double sum_cos_early = 0.0;

    std::unordered_set<uint32_t> oracle_set;
    for (int step = 0; step < kSteps; ++step) {
        // Gentle topic transition every 25 steps (models realistic reasoning drift).
        if (step > 0 && (step % 25 == 0)) {
            const std::size_t next_t = static_cast<std::size_t>(step * 7) % kTopics;
            float target_q[kIndexDim];
            std::memcpy(target_q, topics.data() + next_t * kIndexDim, kIndexDim * sizeof(float));
            for (std::size_t d = 0u; d < kIndexDim; ++d) {
                q_state[d] = 0.45f * q_state[d] + 0.55f * target_q[d];
            }
            normalize_arr(q_state);
        }

        float q_real[kIndexDim];
        float q_early[kIndexDim];
        float q_pred[kIndexDim];
        sample_with_cosine(q_state, cos_step_dist(rng), rng, q_real);
        std::memcpy(q_state, q_real, kIndexDim * sizeof(float));
        // L-4 early proxy sees correlated query (cos = 0.85..0.92 vs true Layer L query).
        sample_with_cosine(q_real, cos_e_dist(rng), rng, q_early);
        pred.blend_query(0u, q_early, q_pred);

        sum_cos_early += cosine_arr(q_early, q_real);
        sum_cos_pred += cosine_arr(q_pred, q_real);

        const std::size_t n_oracle = pred.scan_top_pages(idx, kPages1M, q_real, kTopP, oracle_ids.data());
        const std::size_t cur_p = pred.current_budget(0u);
        const std::size_t n_pref = pred.scan_top_pages(idx, kPages1M, q_pred, cur_p, pref_ids.data());

        // Populate CLOCK cache with prefetched pages (pin during step).
        pin_slots.clear();
        std::size_t cache_hits_step = 0u;
        for (std::size_t i = 0u; i < n_pref; ++i) {
            bool hit = false;
            const uint32_t s = cache.reserve_slot(PageKey{0u, 0u, pref_ids[i]}, true, &hit);
            if (s != kInvalidSlot) {
                pin_slots.push_back(s);
                if (hit) ++cache_hits_step;
            }
        }

        // In-VRAM Reselect scores ALL pages for (req=0, layer=0) currently in CLOCK cache using q_real.
        std::size_t rescued_step = 0u;
        const std::size_t n_resel = cache.reselect_in_cache(
            0u, 0u, q_real, &idx, kTopP, resel_ids.data(), nullptr, 0.0f,
            pref_ids.data(), n_pref, &rescued_step);
        total_rescued += rescued_step;

        cache.unpin_batch(pin_slots.data(), pin_slots.size());
        const float step_hit_rate = (n_pref > 0u)
            ? (static_cast<float>(cache_hits_step) / static_cast<float>(n_pref))
            : 0.0f;
        pred.observe_layer_hit_rate(0u, step_hit_rate);
        pred.record_actual_query(0u, q_real);

        // Compute recall@128 pages (== recall@2048 tokens) and softmax attention mass retention.
        const QuantizedQuery128 qq_real = quantize_query_128(q_real);
        oracle_set.clear();
        std::vector<float> oracle_scores(n_oracle);
        float max_s = -std::numeric_limits<float>::infinity();
        for (std::size_t i = 0u; i < n_oracle; ++i) {
            oracle_set.insert(oracle_ids[i]);
            oracle_scores[i] = idx.score_page(oracle_ids[i], qq_real, 0.0f);
            if (oracle_scores[i] > max_s) max_s = oracle_scores[i];
        }
        double denom = 0.0;
        for (std::size_t i = 0u; i < n_oracle; ++i) {
            denom += std::exp(static_cast<double>(oracle_scores[i] - max_s) * 4.0);
        }

        std::size_t pref_hits = 0u;
        double pref_num = 0.0;
        for (std::size_t i = 0u; i < std::min(kTopP, n_pref); ++i) {
            if (oracle_set.count(pref_ids[i])) {
                ++pref_hits;
                const float s = idx.score_page(pref_ids[i], qq_real, 0.0f);
                pref_num += std::exp(static_cast<double>(s - max_s) * 4.0);
            }
        }
        std::size_t resel_hits = 0u;
        double resel_num = 0.0;
        for (std::size_t i = 0u; i < n_resel; ++i) {
            if (oracle_set.count(resel_ids[i])) {
                ++resel_hits;
                const float s = idx.score_page(resel_ids[i], qq_real, 0.0f);
                resel_num += std::exp(static_cast<double>(s - max_s) * 4.0);
            }
        }
        sum_pref_recall += static_cast<double>(pref_hits) / static_cast<double>(n_oracle);
        sum_resel_recall += static_cast<double>(resel_hits) / static_cast<double>(n_oracle);
        sum_pref_mass += (denom > 0.0) ? (pref_num / denom) : 1.0;
        sum_resel_mass += (denom > 0.0) ? (resel_num / denom) : 1.0;
    }

    const double pref_rec = (sum_pref_recall / kSteps) * 100.0;
    const double resel_rec = (sum_resel_recall / kSteps) * 100.0;
    const double pref_mass = (sum_pref_mass / kSteps) * 100.0;
    const double resel_mass = (sum_resel_mass / kSteps) * 100.0;

    require(resel_rec >= pref_rec, "In-VRAM Reselect should never degrade recall vs L-4 prefetch");
    require(total_rescued > 0u, "In-VRAM Reselect did not rescue any warm cached pages");

    std::printf(
        "[PASS] Test 3: 1M-tok L-4 Lookahead + In-VRAM Reselect (200 steps, final_budget=%zu):\n"
        "       cos(q_early,q_real)=%.3f -> cos(q_pred,q_real)=%.3f\n"
        "       L-4 Prefetch Only : recall@2048=%5.2f%%  mass=%5.2f%%\n"
        "       + In-VRAM Reselect: recall@2048=%5.2f%%  mass=%5.2f%%  rescued_pages=%zu (0 extra I/O)\n",
        pred.current_budget(0u),
        sum_cos_early / kSteps,
        sum_cos_pred / kSteps,
        pref_rec, pref_mass,
        resel_rec, resel_mass,
        total_rescued);
}

// ============================================================================
// Test 4: Real DDR5 1M (256 MiB) & 8M (2.0 GiB 1-layer THP) Latency & Overlap
// ============================================================================

void bench_ddr5_scale(const char* label, std::size_t n_pages, std::size_t cache_pages, int steps) {
    constexpr std::size_t kTopP = 128u;
    constexpr double kWindowUs = 1200.0; // 4 x GDP-H3 layers on RX 7900 XTX

    Ddr5Tier ddr;
    require(ddr.allocate(n_pages, true), "Ddr5Tier::allocate failed");
    // Fault in pages with non-zero pattern (sparse stride across full slab so physical RAM is live).
    for (std::size_t p = 0u; p < n_pages; ++p) {
        MFlashKvPage4K* pg = ddr.data() + p;
        pg->header.magic = kPageMagic;
        pg->header.page_id = static_cast<uint32_t>(p);
        pg->header.valid_tokens = 16u;
        pg->payload[0] = static_cast<uint8_t>(p & 0xFFu);
        pg->payload[kPagePayloadBytes - 1u] = static_cast<uint8_t>((p >> 8) & 0xFFu);
    }

    std::mt19937 rng(label[0] == '8' ? 8888u : 1111u);
    MFlashPageIndex idx(n_pages);
    std::vector<float> topics;
    build_clustered_index(idx, topics, 512u, rng);

    LookaheadConfig lcfg{};
    lcfg.base_p = kTopP;
    lcfg.min_p = kTopP;
    lcfg.max_p = kTopP;
    lcfg.scan_threads = 8u;
    MFlashLookaheadPredictor pred(lcfg);
    MFlashClockPageCache cache(cache_pages);
    AsyncPrefetchQueue ioq(4u);

    PageReadFn read_fn = [&ddr](uint32_t page_id, MFlashKvPage4K* dst) -> bool {
        return ddr.read_page(page_id, dst);
    };

    // 4a. Worst-case cold miss burst (all 128 pages = 512 KiB fetched from DDR5!).
    std::vector<uint32_t> miss_ids(kTopP);
    std::vector<MFlashKvPage4K*> dst_ptrs(kTopP);
    std::vector<uint32_t> pin_slots(kTopP);
    std::uniform_int_distribution<uint32_t> full_dist(0u, static_cast<uint32_t>(n_pages - 1u));
    double cold_wall_sum = 0.0, cold_exp_sum = 0.0;
    for (int trial = 0; trial < 10; ++trial) {
        for (std::size_t i = 0u; i < kTopP; ++i) {
            miss_ids[i] = full_dist(rng);
            const uint32_t s = cache.reserve_slot(PageKey{99u, 0u, miss_ids[i]}, true);
            pin_slots[i] = s;
            dst_ptrs[i] = cache.page_ptr(s);
        }
        auto h = ioq.submit_batch(miss_ids.data(), dst_ptrs.data(), kTopP, read_fn);
        const auto wr = ioq.wait_batch(h, kWindowUs);
        cache.unpin_batch(pin_slots.data(), kTopP);
        cold_wall_sum += wr.wall_us;
        cold_exp_sum += wr.exposed_stall_us;
    }
    cache.evict_request(99u);

    // 4b. Steady-state decode loop with L-4 index scan + CLOCK cache + async DDR5 prefetch.
    float q_state[kIndexDim];
    std::memcpy(q_state, topics.data(), kIndexDim * sizeof(float));
    std::vector<uint32_t> pref_ids(kTopP);
    std::vector<uint32_t> fetch_ids;
    std::vector<MFlashKvPage4K*> fetch_dsts;
    std::vector<uint32_t> step_pins;
    fetch_ids.reserve(kTopP);
    fetch_dsts.reserve(kTopP);
    step_pins.reserve(kTopP);

    double sum_scan_us = 0.0, sum_wall_us = 0.0, sum_exposed_us = 0.0;
    std::size_t total_req_pages = 0u, total_hits = 0u;

    for (int step = 0; step < steps; ++step) {
        if (step > 0 && (step % 20 == 0)) {
            const std::size_t nt = static_cast<std::size_t>(step * 13) % 512u;
            for (std::size_t d = 0u; d < kIndexDim; ++d) {
                q_state[d] = 0.6f * q_state[d] + 0.4f * topics[nt * kIndexDim + d];
            }
            normalize_arr(q_state);
        }
        float q_real[kIndexDim], q_early[kIndexDim], q_pred[kIndexDim];
        sample_with_cosine(q_state, 0.94f, rng, q_real);
        std::memcpy(q_state, q_real, kIndexDim * sizeof(float));
        sample_with_cosine(q_real, 0.90f, rng, q_early);
        pred.blend_query(0u, q_early, q_pred);

        const auto ts0 = SteadyClock::now();
        const std::size_t n_pref = pred.scan_top_pages(idx, n_pages, q_pred, kTopP, pref_ids.data());
        sum_scan_us += elapsed_us(ts0, SteadyClock::now());

        fetch_ids.clear();
        fetch_dsts.clear();
        step_pins.clear();
        for (std::size_t i = 0u; i < n_pref; ++i) {
            bool hit = false;
            const uint32_t s = cache.reserve_slot(PageKey{0u, 0u, pref_ids[i]}, true, &hit);
            if (s == kInvalidSlot) continue;
            step_pins.push_back(s);
            ++total_req_pages;
            if (hit) {
                ++total_hits;
            } else {
                fetch_ids.push_back(pref_ids[i]);
                fetch_dsts.push_back(cache.page_ptr(s));
            }
        }
        if (!fetch_ids.empty()) {
            auto h = ioq.submit_batch(fetch_ids.data(), fetch_dsts.data(), fetch_ids.size(), read_fn);
            const auto wr = ioq.wait_batch(h, kWindowUs);
            sum_wall_us += wr.wall_us;
            sum_exposed_us += wr.exposed_stall_us;
        }
        cache.unpin_batch(step_pins.data(), step_pins.size());
        pred.record_actual_query(0u, q_real);
    }

    const double avg_scan_ms = (sum_scan_us / steps) * 1e-3;
    const double avg_io_ms = (sum_wall_us / steps) * 1e-3;
    const double avg_exp_ms = (sum_exposed_us / steps) * 1e-3;
    const double hit_rate = (total_req_pages > 0u)
        ? (static_cast<double>(total_hits) / static_cast<double>(total_req_pages)) * 100.0
        : 0.0;
    // Projected 8M decode tok/s: ~16 ms GPU base + 8 DSA layers * max(0, exposed_io_ms + scan_ms - 1.2 ms).
    // (Note: L-4 scan + fetch both execute concurrently with 4 x GDP-H3 = 1.2 ms GPU compute!)
    const double per_layer_total_ms = avg_scan_ms + avg_io_ms;
    const double per_layer_exposed_ms = std::max(0.0, per_layer_total_ms - 1.2);
    const double projected_tok_s = 1000.0 / (16.0 + 8.0 * per_layer_exposed_ms);

    std::printf(
        "[PASS] Test 4 (%s DDR5, %.1f MiB slab, %.1f MiB idx):\n"
        "       cold 128-page burst: io=%.3f ms  exposed(>1.2ms)=%.3f ms\n"
        "       steady (%d steps)  : hit_rate=%5.1f%%  scan=%.3f ms  io=%.3f ms  "
        "io_exposed=%.3f ms  total_exposed=%.3f ms/layer  proj_decode=%.1f tok/s\n",
        label,
        static_cast<double>(ddr.bytes()) / (1024.0 * 1024.0),
        static_cast<double>(idx.bytes()) / (1024.0 * 1024.0),
        (cold_wall_sum / 10.0) * 1e-3,
        (cold_exp_sum / 10.0) * 1e-3,
        steps, hit_rate, avg_scan_ms, avg_io_ms, avg_exp_ms, per_layer_exposed_ms, projected_tok_s);
}

// ============================================================================
// Test 5: Real Local NVMe SSD (4 KiB pread/pwrite, 256 MiB = 1M tokens)
// ============================================================================

void test_nvme_double_buffer() {
#if NC_MFLASH_POSIX
    constexpr uint32_t n = 4096;
    const auto wsl = hf::platform::detect_runtime("microsoft-standard-WSL2", "", true, false);
    const auto native = hf::platform::detect_runtime("Linux", "", false, true);
    std::mt19937 rng(53);
    for (bool direct : {true, false}) {
        const std::string path = std::string(!direct && ::access("/dev/shm", W_OK) == 0
            ? "/dev/shm/" : "/tmp/") + "w52_nvme_" + std::to_string(::getpid());
        FileCleanupGuard cleanup{path};
        NvmeFileTier tier;
        const uint32_t count = direct ? n : 3;
        require(tier.open(path, count, true, direct), "ping-pong open");
        const bool was_direct = tier.using_o_direct();
        require(direct || !was_direct, "buffered fallback");
        require(!tier.enable_double_buf(3, true, true, false, wsl) && !tier.double_buf_active(),
                "WSL gate ignored");
        std::vector<MFlashKvPage4K> expected(count), actual(count);
        std::vector<MFlashKvPage4K*> dst(count);
        std::vector<uint32_t> ids(count);
        for (uint32_t i = 0; i < count; ++i) {
            for (size_t j = 0; j < kPageBytes; ++j)
                reinterpret_cast<uint8_t*>(&expected[i])[j] = static_cast<uint8_t>(rng());
            require(tier.write_page(i, &expected[i]), "ping-pong write");
            require(tier.read_page(i, &actual[i]) &&
                    std::memcmp(&actual[i], &expected[i], kPageBytes) == 0, "sync read");
            ids[i] = count - i - 1;
            dst[i] = &actual[i];
        }
        require(tier.enable_double_buf(3, false, false, false, native) &&
                was_direct == tier.using_o_direct(), "native auto activation changed file mode");
        for (int l = 0; l < 3; ++l)
            for (int s = 0; s < 2; ++s)
                require(tier.slot_ptr(l, s) && uintptr_t(tier.slot_ptr(l, s)) % kPageBytes == 0,
                        "misaligned NVMe slot");
        require(tier.prefetch_page_async(0, 0, 1) && !tier.prefetch_page_async(0, 0, 0) &&
                tier.wait_page(0, 0, dst[0]) && !tier.wait_page(0, 0, dst[0]) &&
                std::memcmp(dst[0], &expected[1], kPageBytes) == 0, "slot reuse before retirement");
        AsyncPrefetchQueue queue(3);
        std::atomic<unsigned> sync_reads{0};
        const PageReadFn fallback = [&](uint32_t id, MFlashKvPage4K* out) {
            ++sync_reads;
            return tier.read_page(id, out);
        };
        for (uint32_t len : {1u, 2u, count}) {
            std::memset(static_cast<void*>(actual.data()), 0, len * kPageBytes);
            sync_reads = 0;
            auto batch = queue.submit_batch(ids.data(), dst.data(), len, fallback, &tier, 0, count);
            require(queue.wait_batch(batch).pages_failed == 0 && sync_reads == (len == 1 ? 1u : 0u),
                    "stagger dispatch");
            for (uint32_t i = 0; i < len; ++i)
                require(std::memcmp(dst[i], &expected[ids[i]], kPageBytes) == 0, "stagger byte mismatch");
        }
    }
    std::puts("[PASS] W52 NVMe 4096 pages, alignment, stagger, WSL gate and buffered fallback");
#endif
}

void test_real_nvme_ssd_bench() {
#if !NC_MFLASH_POSIX
    std::printf("[SKIP] Test 5: POSIX NVMe SSD benchmark skipped on non-POSIX platform\n");
    return;
#else
    const std::string ssd_path = "/tmp/w30b_mflash_nvme_" + std::to_string(::getpid()) + ".bin";
    FileCleanupGuard cleanup{ssd_path};

    constexpr std::size_t kPages = 65536u;       // 256 MiB = 1,048,576 tokens
    constexpr std::size_t kCachePages = 2048u;   // 8 MiB single-layer share of 64 MiB
    constexpr std::size_t kTopP = 128u;
    constexpr double kWindowUs = 1200.0;

    NvmeFileTier ssd;
    require(ssd.open(ssd_path, kPages, true, true), "NvmeFileTier::open failed");

    // Populate real 4 KiB pages with CRC-32C headers (sample check on reads!).
    alignas(4096) MFlashKvPage4K page{};
    std::array<uint8_t, kPagePayloadBytes> pattern{};
    for (std::size_t p = 0u; p < kPages; ++p) {
        std::memset(pattern.data(), static_cast<int>(p & 0xFFu), 32u);
        std::memcpy(pattern.data() + 32u, &p, sizeof(std::size_t));
        const bool want_crc = (p < 4096u || (p % 16u == 0u));
        require(pack_k4v2_page(page, 0u, static_cast<uint32_t>(p), pattern.data(), 16u, nullptr, want_crc, p),
                "pack SSD page failed");
        require(ssd.write_page(static_cast<uint32_t>(p), &page), "SSD write_page failed");
    }
    require(ssd.fsync_file(), "SSD fsync failed");

    // 5a. Cold single-thread random 4 KiB pread latency.
    (void)ssd.drop_os_cache();
    std::mt19937 rng(5050u);
    std::uniform_int_distribution<uint32_t> pdist(0u, static_cast<uint32_t>(kPages - 1u));
    alignas(4096) MFlashKvPage4K read_buf{};
    constexpr int kRawReads = 256;
    const auto tc0 = SteadyClock::now();
    for (int i = 0; i < kRawReads; ++i) {
        const uint32_t pid = pdist(rng);
        require(ssd.read_page(pid, &read_buf), "cold SSD read_page failed");
        require(read_buf.header.magic == kPageMagic && read_buf.header.page_id == pid,
                "cold SSD page header corrupt");
        if ((read_buf.header.flags & kPageFlagCrcValid) != 0u) {
            require(unpack_k4v2_page(read_buf, nullptr, 16u, nullptr, true), "cold SSD CRC mismatch");
        }
    }
    const double cold_single_us = elapsed_us(tc0, SteadyClock::now()) / kRawReads;

    // 5b. Warm single-thread random 4 KiB pread latency (re-read same 256 pages).
    std::vector<uint32_t> warm_ids(kRawReads);
    for (auto& id : warm_ids) id = pdist(rng);
    for (uint32_t id : warm_ids) require(ssd.read_page(id, &read_buf), "warm prime failed");
    const auto tw0 = SteadyClock::now();
    for (uint32_t id : warm_ids) {
        require(ssd.read_page(id, &read_buf), "warm SSD read_page failed");
    }
    const double warm_single_us = elapsed_us(tw0, SteadyClock::now()) / kRawReads;

    // 5c. 100 multi-step decode queries with CLOCK cache + async 4-thread SSD prefetch behind 1.2 ms window.
    (void)ssd.drop_os_cache();
    MFlashPageIndex idx(kPages);
    std::vector<float> topics;
    build_clustered_index(idx, topics, 256u, rng);

    LookaheadConfig lcfg{};
    lcfg.base_p = kTopP;
    lcfg.min_p = kTopP;
    lcfg.max_p = kTopP;
    lcfg.scan_threads = 8u;
    MFlashLookaheadPredictor pred(lcfg);
    MFlashClockPageCache cache(kCachePages);
    AsyncPrefetchQueue ioq(4u);

    PageReadFn read_fn = [&ssd](uint32_t page_id, MFlashKvPage4K* dst) -> bool {
        return ssd.read_page(page_id, dst);
    };

    float q_state[kIndexDim];
    std::memcpy(q_state, topics.data(), kIndexDim * sizeof(float));
    std::vector<uint32_t> pref_ids(kTopP);
    std::vector<uint32_t> fetch_ids;
    std::vector<MFlashKvPage4K*> fetch_dsts;
    std::vector<uint32_t> step_pins;
    std::size_t total_pages = 0u, total_hits = 0u, crc_verified = 0u;
    double sum_io_us = 0.0, sum_wall_us = 0.0, sum_exp_us = 0.0;
    std::size_t total_fetched = 0u;

    constexpr int kDecodeSteps = 100;
    for (int step = 0; step < kDecodeSteps; ++step) {
        if (step > 0 && (step % 25 == 0)) {
            const std::size_t nt = static_cast<std::size_t>(step * 11) % 256u;
            for (std::size_t d = 0u; d < kIndexDim; ++d) {
                q_state[d] = 0.6f * q_state[d] + 0.4f * topics[nt * kIndexDim + d];
            }
            normalize_arr(q_state);
        }
        float q_real[kIndexDim], q_early[kIndexDim], q_pred[kIndexDim];
        sample_with_cosine(q_state, 0.94f, rng, q_real);
        std::memcpy(q_state, q_real, kIndexDim * sizeof(float));
        sample_with_cosine(q_real, 0.90f, rng, q_early);
        pred.blend_query(0u, q_early, q_pred);

        const std::size_t n_pref = pred.scan_top_pages(idx, kPages, q_pred, kTopP, pref_ids.data());
        fetch_ids.clear();
        fetch_dsts.clear();
        step_pins.clear();
        for (std::size_t i = 0u; i < n_pref; ++i) {
            bool hit = false;
            const uint32_t s = cache.reserve_slot(PageKey{0u, 0u, pref_ids[i]}, true, &hit);
            if (s == kInvalidSlot) continue;
            step_pins.push_back(s);
            ++total_pages;
            if (hit) {
                ++total_hits;
            } else {
                fetch_ids.push_back(pref_ids[i]);
                fetch_dsts.push_back(cache.page_ptr(s));
            }
        }
        if (!fetch_ids.empty()) {
            auto h = ioq.submit_batch(fetch_ids.data(), fetch_dsts.data(), fetch_ids.size(), read_fn);
            const auto wr = ioq.wait_batch(h, kWindowUs);
            require(wr.pages_failed == 0u, "async SSD prefetch had failed page read");
            sum_io_us += wr.avg_io_us * static_cast<double>(wr.pages_fetched);
            sum_wall_us += wr.wall_us;
            sum_exp_us += wr.exposed_stall_us;
            total_fetched += wr.pages_fetched;
            for (std::size_t i = 0u; i < fetch_dsts.size(); ++i) {
                const MFlashKvPage4K* pg = fetch_dsts[i];
                require(pg->header.magic == kPageMagic && pg->header.page_id == fetch_ids[i],
                        "async SSD page header corrupt");
                if ((pg->header.flags & kPageFlagCrcValid) != 0u) {
                    require(unpack_k4v2_page(*pg, nullptr, 16u, nullptr, true), "async SSD CRC failed");
                    ++crc_verified;
                }
            }
        }
        cache.unpin_batch(step_pins.data(), step_pins.size());
        pred.record_actual_query(0u, q_real);
    }

    const double hit_rate = (total_pages > 0u)
        ? (static_cast<double>(total_hits) / static_cast<double>(total_pages)) * 100.0
        : 0.0;
    const double avg_io_us = (total_fetched > 0u) ? (sum_io_us / static_cast<double>(total_fetched)) : 0.0;
    const bool o_direct = ssd.using_o_direct();
    ssd.close();

    std::printf(
        "[PASS] Test 5: Real NVMe SSD 256 MiB (1M tok, O_DIRECT=%d):\n"
        "       raw 4 KiB pread: cold=%.1f us  warm=%.1f us\n"
        "       100-step decode: hit_rate=%5.1f%%  fetched=%zu (crc_ok=%zu)  avg_io=%.1f us/pg  "
        "avg_wall=%.3f ms/step  avg_exposed(>1.2ms)=%.3f ms/step\n",
        o_direct ? 1 : 0,
        cold_single_us, warm_single_us,
        hit_rate, total_fetched, crc_verified, avg_io_us,
        (sum_wall_us / kDecodeSteps) * 1e-3,
        (sum_exp_us / kDecodeSteps) * 1e-3);
#endif
}

// ============================================================================
// Test 7: ClosedForm-EXL3 Sylvester L-4 idx_wq_b Safetensors + Parity + Latency
// ============================================================================

void test_sylvester_l4_predictor() {
    static_assert(src_block_for_dsa_layer(0) == 0 && target_block_for_dsa_layer(0) == 3);
    static_assert(src_block_for_dsa_layer(1) == 3 && target_block_for_dsa_layer(1) == 7);
    static_assert(src_block_for_dsa_layer(2) == 8 && target_block_for_dsa_layer(2) == 12);
    static_assert(src_block_for_dsa_layer(3) == 13 && target_block_for_dsa_layer(3) == 17);
    static_assert(src_block_for_dsa_layer(4) == 18 && target_block_for_dsa_layer(4) == 22);
    static_assert(src_block_for_dsa_layer(5) == 23 && target_block_for_dsa_layer(5) == 27);
    static_assert(src_block_for_dsa_layer(6) == 28 && target_block_for_dsa_layer(6) == 32);
    static_assert(src_block_for_dsa_layer(7) == 32 && target_block_for_dsa_layer(7) == 36);
    static_assert(src_block_for_dsa_layer(-1) == -1 && src_block_for_dsa_layer(8) == -1);
    static_assert(target_block_for_dsa_layer(-1) == -1 && target_block_for_dsa_layer(8) == -1);

    // Fail-closed on absent path.
    {
        MFlashSylvesterL4Predictor bad;
        std::string err;
        require(!bad.load_safetensors("/tmp/nonexistent_w31b3_sylvester.safetensors", &err),
                "missing safetensors path should fail closed");
        require(!bad.loaded() && bad.total_bytes() == 0u && !err.empty(),
                "failed load left dirty state");
    }

    const char* env_path = std::getenv("NEFON_MFLASHKV_L4_WQ_PATH");
    const std::string st_path = (env_path && env_path[0])
        ? std::string(env_path)
        : std::string("/mnt/c/AI/models/core_v7_sprint2_artifacts/mflashkv_l4_sylvester_out/mflashkv_l4_idx_wq_b.safetensors");
    std::FILE* probe = std::fopen(st_path.c_str(), "rb");
    if (probe == nullptr) {
        std::printf("[SKIP] Test 7: Sylvester L-4 safetensors not found at %s\n", st_path.c_str());
        return;
    }
    std::fclose(probe);

    MFlashSylvesterL4Predictor pred;
    std::string err;
    require(pred.load_safetensors(st_path, &err), err.c_str());
    require(pred.loaded(), "Sylvester predictor not marked loaded");
    require(pred.num_layers() == kCoreV7DsaLayers, "Sylvester num_layers != 8");
    require(pred.total_bytes() == kSylvesterTotalBytes, "Sylvester total_bytes != 24 MiB");

    // Verify all 8 tensors are finite with non-zero Frobenius norm.
    std::array<double, kCoreV7DsaLayers> fro_norms{};
    for (int l = 0; l < static_cast<int>(kCoreV7DsaLayers); ++l) {
        const uint16_t* w = pred.layer_weights_bf16(l);
        require(w != nullptr, "layer_weights_bf16 returned null");
        double sq = 0.0;
        for (std::size_t i = 0u; i < kSylvesterLayerElems; ++i) {
            const float v = bf16_to_f32(w[i]);
            require(std::isfinite(v), "non-finite BF16 weight in Sylvester artifact");
            sq += static_cast<double>(v) * static_cast<double>(v);
        }
        fro_norms[static_cast<std::size_t>(l)] = std::sqrt(sq);
        require(fro_norms[static_cast<std::size_t>(l)] > 1.0, "unexpectedly small Sylvester Frobenius norm");
    }

    // Scalar FP64 parity check across all 8 layers (max_abs_err < 1e-5).
    std::mt19937 rng(31337u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    alignas(64) float h_src[kSylvesterInDim];
    for (std::size_t k = 0u; k < kSylvesterInDim; ++k) h_src[k] = nd(rng);
    alignas(64) float q_got[kSylvesterOutDim];
    alignas(64) float q_ref[kSylvesterOutDim];
    alignas(64) float q_ref_l0[kSylvesterOutDim];
    double global_max_err = 0.0;
    for (int l = 0; l < static_cast<int>(kCoreV7DsaLayers); ++l) {
        require(pred.predict_l4_query(l, h_src, q_got), "predict_l4_query failed");
        const uint16_t* w = pred.layer_weights_bf16(l);
        double layer_max_err = 0.0;
        for (std::size_t r = 0u; r < kSylvesterOutDim; ++r) {
            double acc = 0.0;
            const uint16_t* wr = w + r * kSylvesterInDim;
            for (std::size_t k = 0u; k < kSylvesterInDim; ++k) {
                acc += static_cast<double>(bf16_to_f32(wr[k])) * static_cast<double>(h_src[k]);
            }
            q_ref[r] = static_cast<float>(acc);
            if (l == 0) q_ref_l0[r] = q_ref[r];
            const double e = std::fabs(static_cast<double>(q_got[r]) - acc);
            if (e > layer_max_err) layer_max_err = e;
        }
        if (layer_max_err > global_max_err) global_max_err = layer_max_err;
        require(layer_max_err < 1e-5, "Sylvester GEMV max_abs_err >= 1e-5 vs FP64 reference");
    }

    // Warm L3 latency benchmark (round-robin across all 8 layers + single-layer hot L3).
    constexpr int kBenchIters = 200;
    volatile float sink = 0.0f;
    for (int w = 0; w < 16; ++w) {
        (void)pred.predict_l4_query(w & 7, h_src, q_got);
        sink += q_got[0];
    }
    std::vector<double> rr_us(kBenchIters, 0.0);
    for (int i = 0; i < kBenchIters; ++i) {
        const int l = i & 7;
        const auto t0 = SteadyClock::now();
        (void)pred.predict_l4_query(l, h_src, q_got);
        rr_us[static_cast<std::size_t>(i)] = elapsed_us(t0, SteadyClock::now());
        sink += q_got[i & 511];
    }
    double rr_sum = 0.0;
    for (double x : rr_us) rr_sum += x;
    std::sort(rr_us.begin(), rr_us.end());
    const double rr_avg = rr_sum / static_cast<double>(kBenchIters);
    const double rr_p50 = rr_us[static_cast<std::size_t>(kBenchIters / 2)];
    const double rr_p99 = rr_us[static_cast<std::size_t>((kBenchIters * 99) / 100)];

    std::vector<double> hot_us(kBenchIters, 0.0);
    for (int i = 0; i < kBenchIters; ++i) {
        const auto t0 = SteadyClock::now();
        (void)pred.predict_l4_query(0, h_src, q_got);
        hot_us[static_cast<std::size_t>(i)] = elapsed_us(t0, SteadyClock::now());
        sink += q_got[i & 511];
    }
    double hot_sum = 0.0;
    for (double x : hot_us) hot_sum += x;
    std::sort(hot_us.begin(), hot_us.end());
    const double hot_avg = hot_sum / static_cast<double>(kBenchIters);
    const double hot_p50 = hot_us[static_cast<std::size_t>(kBenchIters / 2)];
    const double hot_p99 = hot_us[static_cast<std::size_t>((kBenchIters * 99) / 100)];
    (void)sink;

    // End-to-end MFlashKvRuntime::issue_lookahead_from_hidden smoke test (real weights!).
    {
        constexpr std::size_t kPages = 256u;
        Ddr5Tier ddr;
        require(ddr.allocate(kPages, false), "rt Ddr5Tier alloc failed");
        MFlashPageIndex idx(kPages);
        for (std::size_t p = 0u; p < kPages; ++p) {
            float v[kIndexDim];
            for (std::size_t d = 0u; d < kIndexDim; ++d) v[d] = nd(rng);
            idx.set_from_f32(p, v, 0.05f);
            ddr.data()[p].header.magic = kPageMagic;
            ddr.data()[p].header.page_id = static_cast<uint32_t>(p);
            ddr.data()[p].header.valid_tokens = 16u;
        }
        LookaheadConfig lcfg{};
        lcfg.base_p = 32u;
        lcfg.min_p = 32u;
        lcfg.max_p = 32u;
        lcfg.scan_threads = 1u;
        MFlashLookaheadPredictor la(lcfg);
        MFlashClockPageCache cache(128u);
        AsyncPrefetchQueue ioq(2u);
        MFlashKvRuntime rt(&la, &cache, &ioq);
        std::string rerr;
        require(rt.try_load_sylvester_l4(st_path, &rerr), rerr.c_str());
        require(rt.has_sylvester_l4(), "runtime Sylvester not loaded");

        const float iw4[4] = {0.25f, 0.25f, 0.25f, 0.25f};
        std::vector<uint32_t> pref_ids, fetch_ids, pin_slots;
        std::vector<MFlashKvPage4K*> fetch_dsts;
        alignas(64) float q_rt[kSylvesterOutDim];
        PageReadFn read_fn = [&ddr](uint32_t pid, MFlashKvPage4K* dst) -> bool {
            return ddr.read_page(pid, dst);
        };
        auto h = rt.issue_lookahead_from_hidden(
            0, 7u, h_src, iw4, idx, kPages, 32u, read_fn,
            pref_ids, fetch_ids, fetch_dsts, pin_slots, q_rt);
        auto wr = ioq.wait_batch(h, 1200.0);
        require(pref_ids.size() == 32u && wr.pages_failed == 0u,
                "runtime issue_lookahead_from_hidden failed");
        double rt_err = 0.0;
        for (std::size_t r = 0u; r < kSylvesterOutDim; ++r) {
            const double e = std::fabs(static_cast<double>(q_rt[r]) - static_cast<double>(q_ref_l0[r]));
            if (e > rt_err) rt_err = e;
        }
        require(rt_err < 1e-5, "runtime q_pred mismatch vs layer-0 FP64 reference");
        cache.unpin_batch(pin_slots.data(), pin_slots.size());
        require(cache.stats().pinned_pages == 0u, "runtime left pinned pages");
    }

    std::printf(
        "[PASS] Test 7: Sylvester L-4 idx_wq_b (real 24.00 MiB BF16, 8x[512,3072]):\n"
        "       Frobenius norms: [%.2f, %.2f, %.2f, %.2f, %.2f, %.2f, %.2f, %.2f]\n"
        "       FP64 parity    : max_abs_err=%.3e (< 1e-5)\n"
        "       GEMV 1-thread  : round-robin(24MiB) avg=%.1f us (p50=%.1f, p99=%.1f) | "
        "hot-L3(3MiB) avg=%.1f us (p50=%.1f, p99=%.1f)\n",
        fro_norms[0], fro_norms[1], fro_norms[2], fro_norms[3],
        fro_norms[4], fro_norms[5], fro_norms[6], fro_norms[7],
        global_max_err,
        rr_avg, rr_p50, rr_p99,
        hot_avg, hot_p50, hot_p99);
}

// ============================================================================
// Test 8: Wave-48A Multi-Slot PageKey Isolation (T10 — zero cross-slot rescue)
// ============================================================================

void test_multislot_pagekey_isolation() {
    constexpr std::size_t kPages = 64u;
    constexpr std::size_t kLayer = 2u;
    MFlashClockPageCache cache(128u);

    // Distinct slot-0 and slot-2 indexes containing identical pid=7.
    MFlashPageIndex idx_s0(kPages);
    MFlashPageIndex idx_s2(kPages);
    float v_s0[kIndexDim]{};
    float v_s2[kIndexDim]{};
    v_s0[0] = 1.0f;  // slot 0 aligns with +e_0
    v_s2[1] = 1.0f;  // slot 2 aligns with +e_1
    for (std::size_t p = 0u; p < kPages; ++p) {
        idx_s0.set_from_f32(p, v_s0, 0.0f);
        idx_s2.set_from_f32(p, v_s2, 0.0f);
    }

    const PageKey k0 = make_slot_page_key(0u, static_cast<uint32_t>(kLayer), 7u);
    const PageKey k2 = make_slot_page_key(2u, static_cast<uint32_t>(kLayer), 7u);
    require(!(k0 == k2), "make_slot_page_key aliased slot 0 and slot 2");

    bool hit0 = false, hit2 = false;
    const uint32_t s0 = cache.reserve_slot(k0, true, &hit0);
    const uint32_t s2 = cache.reserve_slot(k2, true, &hit2);
    require(s0 != kInvalidSlot && s2 != kInvalidSlot && s0 != s2, "slots shared cache frame");
    require(!hit0 && !hit2, "fresh slot-2 key erroneously hit slot-0 entry");

    cache.page_ptr(s0)->header.crc32 = 0xAA000007u;
    cache.page_ptr(s2)->header.crc32 = 0xCC000007u;
    // Also insert a unique pid=11 ONLY in slot 2.
    const uint32_t s2_only = cache.reserve_slot(make_slot_page_key(2u, static_cast<uint32_t>(kLayer), 11u), true);
    require(s2_only != kInvalidSlot, "slot-2 pid=11 reserve failed");

    // Reselect for slot 0 must ONLY see slot 0's pid=7, never slot 2's pid=11!
    float q4[4 * kIndexDim]{};
    float w4[4]{1.0f, 1.0f, 1.0f, 1.0f};
    q4[0] = 1.0f;
    q4[1] = 1.0f;
    uint32_t out_ids[16]{};
    uint32_t out_slots[16]{};
    const std::size_t n0 = cache.reselect_in_cache_relu_4head(
        0u, static_cast<uint32_t>(kLayer), q4, w4, &idx_s0, 16u, out_ids, out_slots, 0.0f,
        nullptr, 0u, nullptr);
    require(n0 == 1u && out_ids[0] == 7u && out_slots[0] == s0,
            "slot 0 reselect leaked slot 2 page");
    require(cache.page_ptr(out_slots[0])->header.crc32 == 0xAA000007u,
            "slot 0 returned slot 2 payload");

    const std::size_t n2 = cache.reselect_in_cache_relu_4head(
        2u, static_cast<uint32_t>(kLayer), q4, w4, &idx_s2, 16u, out_ids, out_slots, 0.0f,
        nullptr, 0u, nullptr);
    require(n2 == 2u, "slot 2 reselect did not see both of its own pages");
    for (std::size_t i = 0u; i < n2; ++i) {
        require(out_ids[i] == 7u || out_ids[i] == 11u, "slot 2 returned unexpected pid");
        if (out_ids[i] == 7u) {
            require(out_slots[i] == s2 && cache.page_ptr(out_slots[i])->header.crc32 == 0xCC000007u,
                    "slot 2 returned slot 0 payload for pid=7");
        }
    }
    cache.unpin(s0);
    cache.unpin(s2);
    cache.unpin(s2_only);
    require(cache.evict_request(0u) == 1u, "evict slot 0 did not remove exactly 1 page");
    require(cache.evict_request(2u) == 2u, "evict slot 2 did not remove exactly 2 pages");
    require(cache.stats().resident_pages == 0u && cache.stats().pinned_pages == 0u,
            "multislot isolation test leaked cache pages");
    std::printf("[PASS] Test 8: Wave-48A multi-slot PageKey isolation (T10) OK — 0 cross-slot hits/leaks\n");
}

} // namespace

// ============================================================================
// Part 1 (Astra mflashkv plan, ranks 1-3): demand-weighted CLOCK replay, temporal
// persistence + warm seed, DDR5 index-only selection parity.
// ============================================================================

struct ReplayOutcome {
    double demand_hit_rate = 0.0;
    double probe_hit_rate = 0.0;
    uint64_t demand_hits = 0u, demand_misses = 0u, pred_hits = 0u, pred_misses = 0u;
    uint64_t evictions = 0u, inserts = 0u;
};

// Deterministic L-4 replay over 8 DSA layers. Per step and layer the TRUE query demands `top_p` pages drawn from
// a skewed (80/20) or Zipfian popularity law with 75% persistence from the previous step. The predictor's scored
// probe list has `kScoredProbe` places (128 - 65 forced head pages - 2 latest = 61 in the engine) and reproduces
// only `precision` of them from the demand set; the rest are one-touch noise from the same law. The trace never
// reads cache state, so both policies see byte-identical probes.
ReplayOutcome replay_clock_policy(
    std::size_t tokens, std::size_t cache_mib, bool zipf, uint32_t seed, bool demand_weighted,
    std::size_t steps = 320u, std::size_t warmup_steps = 64u, double precision = 0.6)
{
    constexpr uint32_t kLayers = 8u;
    constexpr std::size_t kTopP = 128u;
    constexpr std::size_t kScoredProbe = 61u;
    const std::size_t pages_per_layer = tokens / kTokensPerPage;
    MFlashClockPageCache cache((cache_mib << 20u) / kPageBytes);
    cache.set_demand_weighted(demand_weighted);
    std::mt19937 rng(seed);
    std::vector<std::vector<uint32_t>> rank_to_id(kLayers);
    for (uint32_t l = 0u; l < kLayers; ++l) {
        rank_to_id[l].resize(pages_per_layer);
        std::iota(rank_to_id[l].begin(), rank_to_id[l].end(), 0u);
        std::shuffle(rank_to_id[l].begin(), rank_to_id[l].end(), rng);
    }
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    auto draw_rank = [&]() -> std::size_t {
        if (!zipf) {
            // Skewed: 80% of the draws from the hottest 10% of pages, 20% uniform over everything.
            if (u01(rng) < 0.8) return static_cast<std::size_t>(u01(rng) * static_cast<double>(pages_per_layer / 10u));
            return static_cast<std::size_t>(u01(rng) * static_cast<double>(pages_per_layer));
        }
        // Zipf, s = 1.2, by inverse CDF over a truncated rank domain (rank 1 .. pages_per_layer).
        constexpr double s = 1.2;
        const double h = std::pow(static_cast<double>(pages_per_layer) + 1.0, 1.0 - s);
        const double r = u01(rng);
        return static_cast<std::size_t>(std::pow(r * (h - 1.0) + 1.0, 1.0 / (1.0 - s)));
    };
    auto draw_id = [&](uint32_t layer) -> uint32_t {
        const std::size_t r = std::min(draw_rank(), pages_per_layer - 1u);
        return rank_to_id[layer][r];
    };
    std::vector<std::vector<uint32_t>> demand(kLayers);
    std::vector<uint32_t> probes, pins;
    probes.reserve(kTopP);
    pins.reserve(kTopP);
    for (uint32_t l = 0u; l < kLayers; ++l) {
        while (demand[l].size() < kTopP) {
            const uint32_t id = draw_id(l);
            if (std::find(demand[l].begin(), demand[l].end(), id) == demand[l].end()) demand[l].push_back(id);
        }
    }
    ClockCacheStats base{};
    for (std::size_t step = 0u; step < steps; ++step) {
        for (uint32_t l = 0u; l < kLayers; ++l) {
            // 75% persistence: replace 32 of the 128 demanded pages with fresh draws.
            for (std::size_t k = 0u; k < 32u; ++k) {
                uint32_t id = 0u;
                do { id = draw_id(l); } while (std::find(demand[l].begin(), demand[l].end(), id) != demand[l].end());
                demand[l][(step * 32u + k * 3u + l) % kTopP] = id;
            }
            // Probe list: kScoredProbe places, `precision` from the demand set, rest one-touch noise.
            probes.clear();
            const std::size_t n_oracle = static_cast<std::size_t>(static_cast<double>(kScoredProbe) * precision);
            std::vector<uint32_t> shuffled = demand[l];
            std::shuffle(shuffled.begin(), shuffled.end(), rng);
            probes.insert(probes.end(), shuffled.begin(), shuffled.begin() + static_cast<std::ptrdiff_t>(n_oracle));
            while (probes.size() < kScoredProbe) {
                const uint32_t id = draw_id(l);
                if (std::find(demand[l].begin(), demand[l].end(), id) == demand[l].end() &&
                    std::find(probes.begin(), probes.end(), id) == probes.end()) probes.push_back(id);
            }
            pins.clear();
            for (const uint32_t id : probes) {
                const uint32_t s = cache.reserve_slot(PageKey{0u, l, id}, /*pin=*/true);
                if (s != kInvalidSlot) pins.push_back(s);
            }
            (void)cache.record_demand_outcome(0u, l, demand[l].data(), kTopP);
            cache.unpin_batch(pins.data(), pins.size());
        }
        if (step + 1u == warmup_steps) base = cache.stats();
    }
    const ClockCacheStats fin = cache.stats();
    ReplayOutcome o;
    o.demand_hits = fin.demand_hits - base.demand_hits;
    o.demand_misses = fin.demand_misses - base.demand_misses;
    o.pred_hits = fin.pred_hits - base.pred_hits;
    o.pred_misses = fin.pred_misses - base.pred_misses;
    o.evictions = fin.evictions - base.evictions;
    o.inserts = fin.inserts - base.inserts;
    const double d = static_cast<double>(o.demand_hits + o.demand_misses);
    o.demand_hit_rate = (d > 0.0) ? static_cast<double>(o.demand_hits) / d : 0.0;
    const double p = static_cast<double>(o.pred_hits + o.pred_misses);
    o.probe_hit_rate = (p > 0.0) ? static_cast<double>(o.pred_hits) / p : 0.0;
    return o;
}

void test_demand_weighted_clock_replay() {
    struct Size { const char* name; std::size_t mib; };
    const Size sizes[4] = {{"16 MiB (pressure)", 16u}, {"64 MiB", 64u}, {"128 MiB", 128u}, {"256 MiB", 256u}};
    struct Trace { const char* name; std::size_t tokens; bool zipf; };
    const Trace traces[2] = {{"300K skewed", 300u * 1024u, false}, {"524K zipf", 524u * 1024u, true}};
    bool any_strict_gain = false;
    for (const Trace& tr : traces) {
        for (const Size& sz : sizes) {
            const ReplayOutcome leg = replay_clock_policy(tr.tokens, sz.mib, tr.zipf, 1234u, false);
            const ReplayOutcome dw = replay_clock_policy(tr.tokens, sz.mib, tr.zipf, 1234u, true);
            std::printf("[REPLAY] %-12s %8s  legacy CLOCK: demand=%.2f%% (probe=%.2f%%, evictions=%llu)  "
                        "demand-weighted: demand=%.2f%% (probe=%.2f%%, evictions=%llu)  delta=%+.2f pp\n",
                        tr.name, sz.name,
                        leg.demand_hit_rate * 100.0, leg.probe_hit_rate * 100.0,
                        static_cast<unsigned long long>(leg.evictions),
                        dw.demand_hit_rate * 100.0, dw.probe_hit_rate * 100.0,
                        static_cast<unsigned long long>(dw.evictions),
                        (dw.demand_hit_rate - leg.demand_hit_rate) * 100.0);
            require(dw.demand_hit_rate >= leg.demand_hit_rate - 1e-9, "demand-weighted CLOCK regressed hit rate");
            if (dw.demand_hit_rate > leg.demand_hit_rate + 1e-6) any_strict_gain = true;
        }
    }
    require(any_strict_gain, "demand-weighted CLOCK showed no hit-rate gain on any trace/size");
    std::printf("[PASS] Test 9: demand-weighted CLOCK replay (300K skewed + 524K zipf @ 16/64/128/256 MiB) >= legacy everywhere\n");
}

void test_temporal_persistence_and_seed() {
    MFlashClockPageCache cache(256u);
    require(cache.temporal_configure(2u, 8u), "temporal_configure failed");
    // Record a committed selection with duplicates and an invalid id: must dedup and cap.
    std::vector<uint32_t> committed(200u);
    for (std::size_t i = 0u; i < committed.size(); ++i) committed[i] = static_cast<uint32_t>(i) % 150u;
    committed[7] = kInvalidPageId;
    const uint32_t* prev = nullptr;
    const std::size_t n_prev = cache.temporal_record_committed(0u, 3u, committed.data(), committed.size());
    require(n_prev == MFlashClockPageCache::kTemporalPrevMax, "temporal set did not cap at 128");
    require(cache.temporal_prev(0u, 3u, prev) == n_prev && prev != nullptr, "temporal_prev mismatch");
    require(cache.temporal_prev(0u, 4u, prev) == 0u, "unrecorded layer has a temporal set");

    // Boost: 160 candidates in score order; the previous committed set is the 16 candidates ranked 128..143, all
    // outside a plain top-128. With bonus 0.2 every one of them must be promoted. The expected output is computed
    // by brute force with the documented formula (ties break by page id ascending); bonus=0 must be bit-identical
    // to a plain truncate+sort.
    std::vector<uint32_t> ids_in(160u);
    for (std::size_t i = 0u; i < ids_in.size(); ++i) ids_in[i] = static_cast<uint32_t>(1000u + i * 3u);
    std::vector<uint32_t> out(160u, 0u), out0(160u, 0u);
    std::vector<uint32_t> tail_members(ids_in.begin() + 128, ids_in.begin() + 144);
    auto brute = [&](float bonus) {
        std::vector<std::pair<float, uint32_t>> sc;
        for (std::size_t i = 0u; i < ids_in.size(); ++i) {
            float s = 1.0f - static_cast<float>(i) / static_cast<float>(ids_in.size());
            if (std::find(tail_members.begin(), tail_members.end(), ids_in[i]) != tail_members.end()) s += bonus;
            sc.emplace_back(s, ids_in[i]);
        }
        std::sort(sc.begin(), sc.end(), [](const auto& a, const auto& b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        });
        sc.resize(128u);
        std::vector<uint32_t> ids;
        for (const auto& p : sc) ids.push_back(p.second);
        std::sort(ids.begin(), ids.end());
        return ids;
    };
    const std::size_t n_boost = apply_temporal_boost(ids_in.data(), ids_in.size(), tail_members.data(), tail_members.size(), 128u, 0.2f, out.data());
    const std::size_t n_plain = apply_temporal_boost(ids_in.data(), ids_in.size(), tail_members.data(), tail_members.size(), 128u, 0.0f, out0.data());
    require(n_boost == 128u && n_plain == 128u, "temporal boost did not return top_p");
    std::sort(out.begin(), out.begin() + static_cast<std::ptrdiff_t>(n_boost));
    std::sort(out0.begin(), out0.begin() + static_cast<std::ptrdiff_t>(n_plain));
    require(std::equal(out.begin(), out.begin() + 128, brute(0.2f).begin()), "boosted output != brute-force expectation");
    require(std::equal(out0.begin(), out0.begin() + 128, brute(0.0f).begin()), "bonus=0 boost is not a plain truncate+sort");
    std::vector<uint32_t> promoted;
    for (const uint32_t id : tail_members) if (std::binary_search(out.begin(), out.begin() + 128, id)) promoted.push_back(id);
    require(promoted.size() == tail_members.size(), "temporal boost failed to promote every previous-committed tail member");

    // Clean clearing: per layer, per slot, and implicitly on reset (evict_request).
    cache.temporal_clear(0u, 3u);
    require(cache.temporal_prev(0u, 3u, prev) == 0u, "temporal_clear(layer) left a set");
    (void)cache.temporal_record_committed(1u, 2u, committed.data(), 11u);   // 10 valid + the invalid id at [7]
    require(cache.temporal_prev(1u, 2u, prev) == 10u, "record after clear failed");
    cache.temporal_clear(1u);
    require(cache.temporal_prev(1u, 2u, prev) == 0u, "temporal_clear(slot) left a set");
    (void)cache.temporal_record_committed(1u, 2u, committed.data(), 11u);
    (void)cache.evict_request(1u);
    require(cache.temporal_prev(1u, 2u, prev) == 0u, "evict_request (reset) left a temporal set behind");

    // Targeted warm seed from committed token ids: two full pages + one partial page (rejected) + a negative id.
    const int32_t toks[] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15, 16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31, 32,33,34,35, -1};
    uint32_t seeded[8] = {};
    const ClockCacheStats s0 = cache.stats();
    const std::size_t n_seed = cache.seed_from_committed_tokens(1u, 5u, toks, sizeof(toks) / sizeof(toks[0]), 128u, seeded);
    const ClockCacheStats s1 = cache.stats();
    require(n_seed == 2u && seeded[0] == 0u && seeded[1] == 1u, "warm seed did not rank full pages by count then id");
    require(s1.ddr5_index_only_skips == s0.ddr5_index_only_skips + 2u, "warm seed did not count index-only skips");
    require(s1.pinned_pages == 0u, "warm seed must not pin");
    require(cache.temporal_prev(1u, 5u, prev) == 2u && prev[0] == 0u && prev[1] == 1u, "seed did not install temporal set");
    // Seeded entries are payload-less: without an index they are an explicit invalid fallback (0 pages), never a
    // stale-header read; with an index they are scored normally.
    alignas(64) float q4[4u * kIndexDim] = {};
    float w4[4] = {0.25f, 0.25f, 0.25f, 0.25f};
    q4[0] = 1.0f; q4[kIndexDim] = 1.0f; q4[2u * kIndexDim] = 1.0f; q4[3u * kIndexDim] = 1.0f;
    uint32_t sel[8] = {};
    require(cache.reselect_in_cache_relu_4head(1u, 5u, q4, w4, nullptr, 8u, sel) == 0u,
            "payload-less entry reached the header-fallback path");
    MFlashPageIndex idx(16u);
    float v[kIndexDim] = {};
    v[0] = 1.0f;
    for (std::size_t p = 0u; p < 16u; ++p) idx.set_from_f32(p, v, 0.1f);
    require(cache.reselect_in_cache_relu_4head(1u, 5u, q4, w4, &idx, 8u, sel) == 2u && sel[0] == 0u && sel[1] == 1u,
            "index-only entries were not scored from the page index");
    // A payload-mode reserve on a payload-less entry reports a miss so the caller repacks it (needs_fetch).
    bool hit = true, needs_fetch = false;
    const uint32_t s = cache.reserve_index_only(PageKey{1u, 6u, 9u}, true, &hit, &needs_fetch);
    require(s != kInvalidSlot && !hit && !needs_fetch, "reserve_index_only contract violated");
    cache.unpin(s);
    const uint32_t s2 = cache.reserve_slot(PageKey{1u, 6u, 9u}, true, &hit);
    require(s2 == s && !hit, "payload-mode reserve on an index-only entry did not request a repack");
    cache.unpin(s2);
    std::printf("[PASS] Test 10: temporal boost (%zu tail members promoted), reset/rollback clearing, warm seed (2 pages)\n",
                promoted.size());
}

void test_ddr5_index_only_parity() {
    constexpr std::size_t kPages = 4096u;
    constexpr std::size_t kTopP = 128u;
    std::mt19937 rng(99u);
    MFlashPageIndex idx(kPages);
    std::vector<float> topics(16u * kIndexDim, 0.0f);
    build_clustered_index(idx, topics, 16u, rng);
    alignas(64) float q4[4u * kIndexDim] = {};
    float w4[4] = {0.4f, 0.3f, 0.2f, 0.1f};
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (std::size_t h = 0u; h < 4u; ++h) {
        for (std::size_t d = 0u; d < kIndexDim; ++d) q4[h * kIndexDim + d] = nd(rng);
        normalize_arr(q4 + h * kIndexDim);
    }
    // Identical probe trace (hits + misses + repeats) for both caches; trace is independent of cache state.
    std::mt19937 rt(7u);
    std::vector<uint32_t> trace(1500u);
    for (std::size_t i = 0u; i < trace.size(); ++i) {
        trace[i] = (i % 3u == 0u) ? static_cast<uint32_t>(rt() % 400u) : static_cast<uint32_t>(rt() % kPages);
    }
    MFlashClockPageCache pay(kPages * 2u);    // payload mode (today's path: 16x240 B repack per miss)
    MFlashClockPageCache ion(kPages * 2u);    // DDR5 index-only mode
    ion.set_ddr5_index_only(true);
    std::vector<MFlashKvPage4K> shadow(1u);
    std::size_t fetch_jobs_payload = 0u, fetch_jobs_index_only = 0u;
    for (const uint32_t pid : trace) {
        bool hit = false;
        const uint32_t sp = pay.reserve_slot(PageKey{0u, 0u, pid}, true, &hit);
        if (!hit) { ++fetch_jobs_payload; std::memcpy(pay.page_ptr(sp), shadow.data(), kPageBytes); }
        pay.unpin(sp);
        bool nf = true;
        const uint32_t si = ion.reserve_index_only(PageKey{0u, 0u, pid}, true, &hit, &nf);
        if (nf) ++fetch_jobs_index_only;       // must never happen
        ion.unpin(si);
    }
    require(fetch_jobs_index_only == 0u, "index-only reservation requested a page repack");
    const ClockCacheStats si_stats = ion.stats();
    require(si_stats.ddr5_index_only_skips == fetch_jobs_payload, "index-only skips != payload repack jobs on the same trace");
    require(si_stats.pred_misses == si_stats.misses && si_stats.pred_hits == si_stats.hits, "prediction counters diverged from legacy counters");
    std::vector<uint32_t> ids_p(kTopP), ids_i(kTopP), slots_p(kTopP), slots_i(kTopP);
    size_t rescued_p = 0, rescued_i = 0;
    const std::size_t n_p = pay.reselect_in_cache_relu_4head(0u, 0u, q4, w4, &idx, kTopP, ids_p.data(), slots_p.data(), 0.10f,
        nullptr, 0u, &rescued_p, kPages);
    const std::size_t n_i = ion.reselect_in_cache_relu_4head(0u, 0u, q4, w4, &idx, kTopP, ids_i.data(), slots_i.data(), 0.10f,
        nullptr, 0u, &rescued_i, kPages);
    require(n_p == n_i && n_p > 0u, "selection size differs between payload and index-only");
    require(std::equal(ids_p.begin(), ids_p.begin() + static_cast<std::ptrdiff_t>(n_p), ids_i.begin()),
            "index-only selection is not bit-exact with payload mode");
    require(std::equal(slots_p.begin(), slots_p.begin() + static_cast<std::ptrdiff_t>(n_p), slots_i.begin()),
            "index-only slot layout differs from payload mode");
    require(rescued_p == rescued_i, "rescue count differs");
    // Ranking counters: the real query consumed n pages from each cache; demand accounting must match.
    const ClockCacheStats sp2 = pay.stats();
    const ClockCacheStats si2 = ion.stats();
    require(sp2.demand_hits == n_p && si2.demand_hits == n_i && sp2.demand_misses == 0u && si2.demand_misses == 0u,
            "reselect demand accounting wrong");
    // Header fallback without an index: payload cache scores from headers, index-only cache fails explicit (0).
    const std::size_t n_p_hdr = pay.reselect_in_cache_relu_4head(0u, 0u, q4, w4, nullptr, kTopP, ids_p.data());
    const std::size_t n_i_hdr = ion.reselect_in_cache_relu_4head(0u, 0u, q4, w4, nullptr, kTopP, ids_i.data());
    require(n_p_hdr == kTopP && n_i_hdr == 0u, "index-only entry reached a header-fallback read");
    std::printf("[PASS] Test 11: DDR5 index-only parity: %zu repacks -> 0 jobs (skips=%llu), selection bit-exact (%zu pages), header fallback explicit\n",
                fetch_jobs_payload, static_cast<unsigned long long>(si_stats.ddr5_index_only_skips), n_p);
}

void test_io_block_counters() {
    AsyncPrefetchQueue ioq(2u);
    MFlashClockPageCache cache(64u);
    MFlashKvRuntime rt;
    rt.attach(nullptr, &cache, &ioq);
    std::vector<MFlashKvPage4K> src(64u);
    for (auto& p : src) p.header.magic = kPageMagic;
    PageReadFn read_fn = [&](uint32_t pid, MFlashKvPage4K* dst) { std::this_thread::sleep_for(std::chrono::microseconds(300)); std::memcpy(dst, &src[pid & 63u], kPageBytes); return true; };
    std::vector<uint32_t> ids(16u); std::vector<MFlashKvPage4K*> dsts(16u);
    for (std::size_t i = 0u; i < ids.size(); ++i) { ids[i] = static_cast<uint32_t>(i); dsts[i] = cache.page_ptr(static_cast<uint32_t>(i)); }
    const auto h = ioq.submit_batch(ids.data(), dsts.data(), ids.size(), read_fn);
    const auto wr = ioq.wait_batch(h, 1200.0);
    const auto wr2 = ioq.wait_batch(h, 1200.0);     // no-pending wait: counted, ~0 us
    const ClockCacheStats s = rt.stats();
    require(wr.pages_fetched == 16u && wr.block_us > 100.0, "wait_batch did not report measured blocking");
    require(s.io_batches == 2u && s.io_block_us_sum >= 100u && wr2.block_us < 50.0,
            "io_block_us_sum / io_batches not accounted (no-pending wait must count with ~0 us)");
    require(cache.stats().io_batches == 2u, "runtime stats() did not publish io totals into the cache");
    std::printf("[PASS] Test 12: blocking counters: io_batches=%llu io_block_us_sum=%llu (wait1=%.0f us, wait2=%.1f us)\n",
                static_cast<unsigned long long>(s.io_batches), static_cast<unsigned long long>(s.io_block_us_sum),
                wr.block_us, wr2.block_us);
}

// ============================================================================
// W57: MFlashKV hit-rate upgrades (0% GPU)
//   L1 telemetry split, L3 slabless index-only region, L2 anchor pre-warm,
//   L6 ghost/frequency admission, L8 per-(slot, layer) soft floor, L7 temporal window.
// Every option is opt-in; Test 13 proves the legacy paths are byte-identical while they are off.
// ============================================================================

std::vector<uint64_t> w57_legacy_counters(const ClockCacheStats& s) {
    return {s.lookups, s.hits, s.misses, s.inserts, s.evictions, s.pin_skips, s.all_pinned_failures,
            s.reselect_calls, s.reselect_scored_pages, s.reselect_rescued_pages,
            static_cast<uint64_t>(s.resident_pages), static_cast<uint64_t>(s.pinned_pages),
            s.demand_hits, s.demand_misses, s.pred_hits, s.pred_misses, s.ddr5_index_only_skips};
}

// Test 13: byte-identical legacy behaviour. A default cache, a cache with every W57 option explicitly off, and a
// cache that turned every option on and off again are driven by the same mixed trace (payload and index-only
// reserves, lookups, reselect, temporal records, warm seed, reset), in plain and in demand-weighted mode.
void test_w57_legacy_byte_identical() {
    constexpr std::size_t kCap = 512u;
    constexpr std::size_t kPages = 4096u;
    std::mt19937 rng(577u);
    MFlashPageIndex idx(kPages);
    std::vector<float> topics(16u * kIndexDim, 0.0f);
    build_clustered_index(idx, topics, 16u, rng);
    alignas(64) float q4[4u * kIndexDim] = {};
    float w4[4] = {0.4f, 0.3f, 0.2f, 0.1f};
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (std::size_t h = 0u; h < 4u; ++h) {
        for (std::size_t d = 0u; d < kIndexDim; ++d) q4[h * kIndexDim + d] = nd(rng);
        normalize_arr(q4 + h * kIndexDim);
    }
    std::vector<int32_t> toks(64u);
    for (std::size_t i = 0u; i < toks.size(); ++i) toks[i] = static_cast<int32_t>(i * 16u);

    const auto drive = [&](MFlashClockPageCache& c) {
        std::mt19937 rt(77u);
        std::vector<uint32_t> ids(128u), slots(128u);
        MFlashKvPage4K page{};
        page.header.magic = kPageMagic;
        std::vector<uint64_t> out;
        for (std::size_t step = 0u; step < 2400u; ++step) {
            const uint32_t layer = static_cast<uint32_t>((step / 7u) % 2u);
            const uint32_t pid = (step % 3u == 0u) ? static_cast<uint32_t>(rt() % 400u)
                                                   : static_cast<uint32_t>(rt() % kPages);
            bool hit = false;
            const uint32_t s = c.reserve_slot(PageKey{0u, layer, pid}, /*pin=*/true, &hit);
            if (s != kInvalidSlot) {
                if (!hit && (step % 5u) == 0u) {
                    page.header.page_id = pid;
                    page.header.layer_id = layer;
                    std::memcpy(c.page_ptr(s), &page, kPageBytes);
                }
                c.unpin(s);
            }
            bool needs_fetch = false;
            (void)c.reserve_index_only(PageKey{1u, layer, pid}, /*pin=*/false, &hit, &needs_fetch);
            if ((step % 11u) == 0u) {
                const uint32_t ls = c.lookup_and_pin(PageKey{0u, layer, pid}, /*pin=*/true);
                if (ls != kInvalidSlot) c.unpin(ls);
            }
            if ((step % 16u) == 15u) {
                for (uint32_t l = 0u; l < 2u; ++l) {
                    std::size_t rescued = 0u;
                    const std::size_t n = c.reselect_in_cache_relu_4head(0u, l, q4, w4, &idx, 64u, ids.data(),
                        slots.data(), 0.10f, nullptr, 0u, &rescued, kPages);
                    (void)c.temporal_record_committed(0u, l, ids.data(), n);
                }
            }
            if (step == 1200u) (void)c.evict_request(1u);
            if (step == 1800u) {
                c.temporal_clear(0u, 1u);
                (void)c.seed_from_committed_tokens(0u, 0u, toks.data(), toks.size(), 16u);
            }
        }
        out = w57_legacy_counters(c.stats());
        for (uint32_t req = 0u; req < 2u; ++req) {
            for (uint32_t l = 0u; l < 2u; ++l) {
                uint64_t bits = 0u;
                for (uint32_t p = 0u; p < 64u; ++p) {
                    if (c.lookup_and_pin(PageKey{req, l, p}, false) != kInvalidSlot) bits |= (1ull << p);
                }
                out.push_back(bits);           // residency of the first 64 pages per (request, layer)
            }
        }
        return out;
    };

    for (const bool demand : {false, true}) {
        MFlashClockPageCache a(kCap), b(kCap), c(kCap);
        a.set_demand_weighted(demand);
        b.set_demand_weighted(demand);
        c.set_demand_weighted(demand);
        require(a.temporal_configure(4u, 8u), "a: legacy temporal configure");
        // b: every W57 option explicitly at its off value.
        require(b.configure_index_only_capacity(0u), "explicit off: index-only capacity");
        require(b.configure_ghost_admission(0u), "explicit off: ghost admission");
        b.set_min_pages_per_layer(0u);
        require(b.temporal_configure(4u, 8u, 1u), "explicit off: temporal window 1");
        // c: every option on, then off again, on an empty cache.
        require(c.configure_index_only_capacity(100000u), "toggle on: index-only capacity");
        require(c.configure_index_only_capacity(0u), "toggle off: index-only capacity");
        require(c.configure_ghost_admission(4096u), "toggle on: ghost admission");
        require(c.configure_ghost_admission(0u), "toggle off: ghost admission");
        c.set_min_pages_per_layer(16u);
        c.set_min_pages_per_layer(0u);
        require(c.temporal_configure(4u, 8u, 4u), "toggle on: temporal window 4");
        require(c.temporal_configure(4u, 8u, 1u), "toggle off: temporal window 1");
        require(c.index_only_capacity_pages() == 0u && !c.ghost_admission_enabled() &&
                c.min_pages_per_layer() == 0u && c.temporal_window() == 1u, "toggle-off did not restore defaults");
        const std::vector<uint64_t> ra = drive(a), rb = drive(b), rc = drive(c);
        require(ra == rb, "legacy stats differ with options explicitly off");
        require(ra == rc, "legacy stats differ after toggling options on and off");
        require(ra.size() == 21u && ra[0u] > 0u && ra[3u] > 0u && ra[4u] > 0u && ra[8u] > 0u,
                "legacy A/B trace did not exercise inserts, evictions and reselect");
        const ClockCacheStats sa = a.stats(), sb = b.stats();
        require(sa.first_touch_misses + sa.evicted_reprobe_misses == sa.misses &&
                sb.first_touch_misses == sa.first_touch_misses && sb.evicted_reprobe_misses == sa.evicted_reprobe_misses,
                "L1 split does not add up to the legacy miss count");
        require(sa.io_capacity_pages == 0u && sa.io_resident_pages == 0u && sa.io_inserts == 0u && sa.io_evictions == 0u &&
                sa.prewarm_admits == 0u && sa.ghost_hits == 0u && sa.floor_skips == 0u,
                "legacy run touched an opt-in counter");
    }
    std::printf("[PASS] Test 13: W57 legacy byte-identical (default vs explicit-off vs toggled), plain + demand CLOCK\n");
}

// Test 14: L1 split exactness on a tiny cache whose every miss can be attributed by hand.
void test_w57_l1_telemetry_split() {
    MFlashClockPageCache c(8u);
    const auto probe = [&](uint32_t page) {
        bool hit = false;
        const uint32_t s = c.reserve_slot(PageKey{0u, 0u, page}, false, &hit);
        return (s != kInvalidSlot) && hit;
    };
    require(!probe(0u), "page 0 must be a first-touch miss");
    ClockCacheStats s = c.stats();
    require(s.first_touch_misses == 1u && s.evicted_reprobe_misses == 0u && s.misses == 1u && s.lookups == 1u,
            "first touch not classified");
    require(probe(0u) && c.stats().first_touch_misses == 1u && c.stats().evicted_reprobe_misses == 0u,
            "resident re-probe must be a hit and not a miss");
    for (uint32_t p = 1u; p < 8u; ++p) require(!probe(p), "slab fill");
    require(!probe(8u), "page 8 evicts page 0 (CLOCK: refs cleared, oldest evicted)");
    require(c.stats().evictions == 1u && c.stats().first_touch_misses == 9u && c.stats().evicted_reprobe_misses == 0u,
            "evicting page 0 must not be counted as a reprobe");
    require(!probe(0u), "page 0 was evicted: re-probe is a miss (and evicts page 1, the next CLOCK candidate)");
    require(probe(5u), "page 5 is still resident");
    require(!probe(100u), "never-seen page");
    require(c.lookup_and_pin(PageKey{0u, 0u, 200u}) == kInvalidSlot, "lookup miss");
    s = c.stats();
    require(s.first_touch_misses == 11u && s.evicted_reprobe_misses == 1u && s.misses == 12u && s.hits == 2u &&
            s.lookups == 14u, "L1 split is not exact");
    require(s.pred_hits == 2u && s.pred_misses == 11u, "probe counters must exclude lookup_and_pin");
    require(std::fabs(s.first_touch_miss_rate() - 11.0 / 12.0) < 1e-12 &&
            std::fabs(s.evicted_reprobe_rate() - 1.0 / 12.0) < 1e-12 &&
            std::fabs(s.first_touch_miss_rate() + s.evicted_reprobe_rate() - 1.0) < 1e-12, "L1 accessors wrong");
    require(std::fabs(s.probe_hit_rate() - 2.0 / 13.0) < 1e-12 && std::fabs(s.hit_rate() - 2.0 / 14.0) < 1e-12 &&
            s.demand_hit_rate() == 0.0, "probe_hit_rate() must match pred_hits/(pred_hits+pred_misses)");
    ClockCacheStats empty{};
    require(empty.probe_hit_rate() == 0.0 && empty.first_touch_miss_rate() == 0.0 && empty.evicted_reprobe_rate() == 0.0,
            "accessors on an empty stats block must be 0");
    std::printf("[PASS] Test 14: L1 telemetry split exact (first_touch=%llu evicted_reprobe=%llu of %llu misses)\n",
                static_cast<unsigned long long>(s.first_touch_misses),
                static_cast<unsigned long long>(s.evicted_reprobe_misses), static_cast<unsigned long long>(s.misses));
}

// Test 15: L2 anchor pre-warm (legacy capped, slabless uncapped) and the L3 slabless mechanics.
void test_w57_slabless_and_prewarm() {
    constexpr std::size_t kPages = 4096u;
    MFlashPageIndex idx(kPages);
    {
        float v[kIndexDim];
        for (std::size_t d = 0u; d < kIndexDim; ++d) v[d] = 0.01f;
        for (std::size_t p = 0u; p < kPages; ++p) idx.set_from_f32(p, v, 0.0f);
        for (std::size_t d = 0u; d < kIndexDim; ++d) v[d] = (d % 3u == 0u) ? 0.5f : -0.25f;
        idx.set_from_f32(100u, v, 0.0f);                  // highest centroid energy
        for (std::size_t d = 0u; d < kIndexDim; ++d) v[d] = 0.1f;
        idx.set_from_f32(200u, v, 0.0f);                  // second highest
    }
    // Candidates for (recent=1000, top_energy=1000, whole index): {0..999} u {3096..4095} = 2000 unique pages.
    constexpr std::size_t kWanted = 2000u;

    MFlashClockPageCache legacy(64u);
    std::size_t already = 1u;
    std::size_t admitted = legacy.prewarm_anchor_pages(0u, 0u, idx, 1000u, 1000u, 0u, &already);
    ClockCacheStats s = legacy.stats();
    require(admitted == 8u && already == 0u, "legacy prewarm must cap at capacity/8");
    require(s.resident_pages == 8u && s.evictions == 0u && s.inserts == 8u && s.prewarm_admits == 8u,
            "legacy prewarm bookkeeping wrong");
    require(s.lookups == 0u && s.hits == 0u && s.misses == 0u && s.pred_hits == 0u && s.pred_misses == 0u &&
            s.first_touch_misses == 0u && s.evicted_reprobe_misses == 0u, "prewarm must not touch probe statistics");
    admitted = legacy.prewarm_anchor_pages(0u, 0u, idx, 1000u, 1000u, 0u, &already);
    require(admitted == 0u && already == 8u && legacy.stats().evictions == 0u, "second prewarm must be all-resident");
    // A payload caller repacks a prewarmed (payload-less) slab page in place.
    bool hit = false, needs_fetch = false;
    const uint32_t io_slot = legacy.reserve_index_only(PageKey{0u, 0u, 3u}, false, &hit, &needs_fetch);
    require(io_slot != kInvalidSlot && hit && !needs_fetch, "prewarmed page must be an index-only hit");
    const uint32_t pay_slot = legacy.reserve_slot(PageKey{0u, 0u, 3u}, false, &hit);
    require(pay_slot == io_slot && !hit && legacy.page_ptr(pay_slot) != nullptr,
            "payload caller must repack a prewarmed slab page in place");

    MFlashClockPageCache sl(64u);
    require(sl.configure_index_only_capacity(2048u), "configure_index_only_capacity");
    require(sl.index_only_capacity_pages() == 2048u, "index-only capacity");
    require(sl.capacity_pages() == 64u && sl.slot_total() == 64u + 2048u && sl.page_ptr(64u) == nullptr &&
            sl.page_ptr(63u) != nullptr, "slabless slot ids must sit above the slab and own no page");
    require(sl.index_only_pool_bytes() > 0u && sl.index_only_pool_bytes() < (std::size_t{64u} << 20),
            "slabless region must be bounded host memory");
    admitted = sl.prewarm_anchor_pages(0u, 0u, idx, 1000u, 1000u, 0u, &already);
    s = sl.stats();
    require(admitted == kWanted && already == 0u, "slabless prewarm must be uncapped");
    require(s.io_resident_pages == kWanted && s.resident_pages == kWanted && s.io_inserts == kWanted &&
            s.evictions == 0u && s.io_evictions == 0u, "slabless prewarm must stay out of the payload slab");
    // Pin / unpin work on slabless ids.
    const uint32_t a = sl.reserve_index_only(PageKey{0u, 0u, 5u}, /*pin=*/true, &hit, &needs_fetch);
    require(a >= 64u && hit && !needs_fetch && sl.stats().pinned_pages == 1u, "pinning a slabless entry");
    sl.unpin(a);
    require(sl.stats().pinned_pages == 0u, "unpinning a slabless entry");
    // A payload caller migrates a slabless entry into the slab; the key keeps resolving.
    MFlashKvPage4K page{};
    page.header.magic = kPageMagic;
    page.header.page_id = 5u;
    const uint32_t moved = sl.insert_or_update(PageKey{0u, 0u, 5u}, page);
    s = sl.stats();
    require(moved < 64u && sl.page_ptr(moved) != nullptr && sl.page_ptr(moved)->header.page_id == 5u,
            "insert_or_update must migrate a slabless entry to the slab");
    require(s.io_resident_pages == kWanted - 1u && s.resident_pages == kWanted && s.io_evictions == 0u &&
            s.evictions == 0u, "migration must move, not evict");
    require(sl.reserve_index_only(PageKey{0u, 0u, 5u}, false, &hit, &needs_fetch) == moved && hit,
            "migrated key must resolve to its slab slot");
    // Selection parity: the same resident set scores bit-exact whether it lives in the slab or slabless.
    std::mt19937 rng(99u);
    MFlashPageIndex idx2(kPages);
    std::vector<float> topics(16u * kIndexDim, 0.0f);
    build_clustered_index(idx2, topics, 16u, rng);
    alignas(64) float q4[4u * kIndexDim] = {};
    float w4[4] = {0.4f, 0.3f, 0.2f, 0.1f};
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (std::size_t h = 0u; h < 4u; ++h) {
        for (std::size_t d = 0u; d < kIndexDim; ++d) q4[h * kIndexDim + d] = nd(rng);
        normalize_arr(q4 + h * kIndexDim);
    }
    MFlashClockPageCache slab(4096u), compact(64u);
    require(compact.configure_index_only_capacity(4096u), "configure");
    bool all_slabless = true;
    for (std::size_t p = 0u; p < kPages; ++p) {
        hit = false;
        needs_fetch = false;
        (void)slab.reserve_index_only(PageKey{0u, 0u, static_cast<uint32_t>(p)}, false, &hit, &needs_fetch);
        all_slabless = all_slabless &&
            compact.reserve_index_only(PageKey{0u, 0u, static_cast<uint32_t>(p)}, false, &hit, &needs_fetch) >= 64u;
    }
    require(all_slabless && compact.stats().io_resident_pages == kPages, "slabless fill");
    std::vector<uint32_t> ids_a(128u), ids_b(128u), slots_a(128u), slots_b(128u);
    std::size_t rescued_a = 0u, rescued_b = 0u;
    const std::size_t n_a = slab.reselect_in_cache_relu_4head(0u, 0u, q4, w4, &idx2, 128u, ids_a.data(), slots_a.data(),
        0.10f, nullptr, 0u, &rescued_a, kPages);
    const std::size_t n_b = compact.reselect_in_cache_relu_4head(0u, 0u, q4, w4, &idx2, 128u, ids_b.data(), slots_b.data(),
        0.10f, nullptr, 0u, &rescued_b, kPages);
    require(n_a == 128u && n_b == n_a && std::equal(ids_a.begin(), ids_a.end(), ids_b.begin()) && rescued_a == rescued_b,
            "slabless selection is not bit-exact with the slab index-only selection");
    require(std::all_of(slots_b.begin(), slots_b.begin() + static_cast<std::ptrdiff_t>(n_b), [](uint32_t x) { return x >= 64u; }),
            "slabless reselect must return slabless ids");
    require(slab.reselect_in_cache_relu_4head(0u, 0u, q4, w4, nullptr, 128u, ids_a.data()) == 0u &&
            compact.reselect_in_cache_relu_4head(0u, 0u, q4, w4, nullptr, 128u, ids_b.data()) == 0u,
            "a payload-less entry reached a header-fallback read");
    // Slabless CLOCK: churn stays inside the compact region, never spills into the slab by itself.
    MFlashClockPageCache e(16u);
    require(e.configure_index_only_capacity(128u), "configure");
    for (uint32_t p = 0u; p < 200u; ++p) {
        hit = false;
        needs_fetch = false;
        const uint32_t es = e.reserve_index_only(PageKey{0u, 0u, p}, false, &hit, &needs_fetch);
        require(es >= 16u && es != kInvalidSlot && !needs_fetch, "index-only admission must be slabless");
    }
    s = e.stats();
    require(s.io_resident_pages == 128u && s.resident_pages == 128u && s.io_evictions == 72u && s.io_inserts == 200u,
            "slabless CLOCK eviction wrong");
    std::vector<uint32_t> pins(128u);
    for (uint32_t p = 72u; p < 200u; ++p) {
        hit = false;
        pins[p - 72u] = e.reserve_index_only(PageKey{0u, 0u, p}, /*pin=*/true, &hit, &needs_fetch);
        require(hit && pins[p - 72u] != kInvalidSlot, "pin resident");
    }
    const uint32_t spilled = e.reserve_index_only(PageKey{0u, 0u, 500u}, /*pin=*/true, &hit, &needs_fetch);
    require(spilled < 16u && !hit && e.stats().pinned_pages == 129u,
            "an exhausted pinned slabless region must fall back to the slab, never fail");
    e.unpin_batch(pins.data(), pins.size());
    e.unpin(spilled);
    require(e.evict_request(0u) == 129u && e.stats().resident_pages == 0u && e.stats().io_resident_pages == 0u &&
            e.stats().pinned_pages == 0u, "evict_request must free both regions");
    (void)e.reserve_index_only(PageKey{0u, 0u, 1u}, false, &hit, &needs_fetch);
    require(!e.configure_index_only_capacity(256u), "reconfiguring a non-empty cache must be refused");
    std::printf("[PASS] Test 15: L2 prewarm (legacy cap 8 / slabless %zu) + L3 slabless mechanics, selection bit-exact\n",
                kWanted);
}

// Test 16: realistic replay. 243.8K tokens x 8 DSA layers = 121,896 pages, P = 128 predicted pages per layer per
// step (17 anchors + 8 needles + 103 Zipf draws), 300 prefill steps (pages appear) + 1500 decode steps, demand
// CLOCK on, DDR5 index-only on: the live W53_SPILL_8M profile. The Zipf exponent is calibrated so the legacy
// 128 MiB configuration (32,768 shared slab pages = 4,096 per layer) reproduces the observed ~71 % band.
struct W57ReplayRow {
    const char* name;
    double probe_hit = 0.0, demand_hit = 0.0;
    uint64_t first_touch = 0u, evicted_reprobe = 0u, slab_evict = 0u, io_evict = 0u, ghost_hits = 0u, floor_skips = 0u;
    std::size_t slab_resident = 0u, io_resident = 0u, host_bytes = 0u;
    double us_per_probe = 0.0;
};

W57ReplayRow w57_replay(const char* name, std::size_t io_entries, bool l2, bool l6, bool l8) {
    constexpr std::size_t kLayers = 8u;
    constexpr std::size_t kPagesPerLayer = 15237u;
    constexpr std::size_t kSlab = 32768u;                 // 128 MiB / 4 KiB
    constexpr std::size_t kNeedles = 8u;   // sink + newest 16, 8 needles (rest: Zipf draws)
    constexpr std::size_t kPrefillSteps = 300u, kDecodeSteps = 1500u;
    constexpr std::size_t kConfirm = 48u;                 // pages the real query consumes per layer per step
    const double kZipfExp = 0.87;                         // calibrated against the live 71.3 %

    MFlashClockPageCache c(kSlab);
    c.set_demand_weighted(true);
    c.set_ddr5_index_only(true);
    if (io_entries > 0u) require(c.configure_index_only_capacity(io_entries), "replay: configure slabless");
    if (l6) require(c.configure_ghost_admission(4096u), "replay: configure ghost");
    if (l8) c.set_min_pages_per_layer(512u);

    std::vector<double> cdf(kPagesPerLayer);
    {
        double acc = 0.0;
        for (std::size_t r = 0u; r < kPagesPerLayer; ++r) {
            acc += 1.0 / std::pow(static_cast<double>(r) + 1.0, kZipfExp);
            cdf[r] = acc;
        }
    }
    std::vector<uint32_t> needle(kLayers * kNeedles);
    for (std::size_t l = 0u; l < kLayers; ++l) {
        for (std::size_t j = 0u; j < kNeedles; ++j) {
            needle[l * kNeedles + j] = static_cast<uint32_t>(kPagesPerLayer * (j + 1u) / (kNeedles + 1u));
        }
    }
    std::vector<MFlashPageIndex> energy;
    if (l2) {
        energy.resize(kLayers);
        float hi[kIndexDim];
        for (std::size_t d = 0u; d < kIndexDim; ++d) hi[d] = (d % 3u == 0u) ? 0.5f : -0.25f;
        for (std::size_t l = 0u; l < kLayers; ++l) {
            energy[l].allocate(kPagesPerLayer);
            for (std::size_t j = 0u; j < kNeedles; ++j) {   // needles are the distinctive pages: top energy
                energy[l].set_from_f32(needle[l * kNeedles + j], hi, 0.0f);
            }
        }
    }
    std::mt19937_64 rng(5757u);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    std::vector<uint32_t> want(128u), pins(128u);
    uint64_t probes = 0u;
    const SteadyClock::time_point t0 = SteadyClock::now();
    for (std::size_t step = 0u; step < kPrefillSteps + kDecodeSteps; ++step) {
        const std::size_t built = (step < kPrefillSteps) ? (kPagesPerLayer * (step + 1u) / kPrefillSteps) : kPagesPerLayer;
        const bool prefill = step < kPrefillSteps;
        for (std::size_t l = 0u; l < kLayers; ++l) {
            if (l2 && prefill) {
                std::size_t dummy = 0u;
                (void)c.prewarm_active_anchor_pages(0u, static_cast<uint32_t>(l), energy[l], built,
                                                   24u, 256u, 2048u, &dummy);
            }
            std::size_t n = 0u;
            want[n++] = 0u;                                                 // sink
            for (std::size_t r = 1u; r <= 16u && r < built; ++r) {          // newest pages
                want[n++] = static_cast<uint32_t>(built - r);
            }
            for (std::size_t j = 0u; j < kNeedles; ++j) {                   // needles once they exist
                if (needle[l * kNeedles + j] < built) want[n++] = needle[l * kNeedles + j];
            }
            while (n < 128u) {                                              // Zipf over the active pages
                const double u = uni(rng) * cdf[built - 1u];
                want[n++] = static_cast<uint32_t>(
                    static_cast<std::size_t>(std::lower_bound(cdf.begin(), cdf.begin() + static_cast<std::ptrdiff_t>(built), u) - cdf.begin()));
            }
            std::size_t np = 0u;
            for (std::size_t i = 0u; i < n; ++i) {
                bool hit = false;
                const PageKey key{0u, static_cast<uint32_t>(l), want[i]};
                bool needs_fetch = true;
                const uint32_t s = io_entries > 0u ? c.reserve_index_only(key, true, &hit, &needs_fetch)
                                                   : c.reserve_probe(key, true, &hit);
                require(io_entries == 0u || !needs_fetch, "compact DDR5 probe requested a fetch");
                if (s != kInvalidSlot) pins[np++] = s;
            }
            probes += n;
            (void)c.record_demand_outcome(0u, static_cast<uint32_t>(l), want.data(), kConfirm);
            c.unpin_batch(pins.data(), np);
        }
    }
    W57ReplayRow row{};
    row.name = name;
    const ClockCacheStats s = c.stats();
    row.probe_hit = s.probe_hit_rate();
    row.demand_hit = s.demand_hit_rate();
    row.first_touch = s.first_touch_misses;
    row.evicted_reprobe = s.evicted_reprobe_misses;
    row.slab_evict = s.evictions - s.io_evictions;
    row.io_evict = s.io_evictions;
    row.ghost_hits = s.ghost_hits;
    row.floor_skips = s.floor_skips;
    row.io_resident = s.io_resident_pages;
    row.slab_resident = s.resident_pages - s.io_resident_pages;
    row.host_bytes = c.index_only_pool_bytes();
    row.us_per_probe = elapsed_us(t0, SteadyClock::now()) / static_cast<double>(probes);
    require(probes == (kPrefillSteps + kDecodeSteps) * kLayers * 128u, "replay probe count");
    return row;
}

void w57_print_row(const W57ReplayRow& r) {
    const uint64_t misses = r.first_touch + r.evicted_reprobe;
    std::printf("  %-34s %6.2f%%   %9llu (%4.1f%%)   %9llu (%4.1f%%)   %9llu %9llu %9zu %8zu %7.1f %6.3f\n",
                r.name, r.probe_hit * 100.0,
                static_cast<unsigned long long>(r.first_touch), misses ? 100.0 * double(r.first_touch) / double(misses) : 0.0,
                static_cast<unsigned long long>(r.evicted_reprobe), misses ? 100.0 * double(r.evicted_reprobe) / double(misses) : 0.0,
                static_cast<unsigned long long>(r.slab_evict), static_cast<unsigned long long>(r.io_evict), r.io_resident,
                r.slab_resident, double(r.host_bytes) / 1048576.0, r.us_per_probe);
}

void test_w57_hit_rate_replay() {
    std::printf("[W57 replay] 243.8K tokens x 8 DSA layers = 121,896 pages; P=128/layer/step; 300 prefill + 1500 decode steps\n");
    std::printf("  %-34s %8s   %19s   %19s   %9s %9s %9s %8s %8s %8s\n", "config", "probe_hit", "first_touch (of miss)",
                "evicted_reprobe", "slab_evict", "io_evict", "io_resid", "slab_res", "host_MiB", "us/probe");
    const W57ReplayRow legacy = w57_replay("legacy 128 MiB (32,768 slab)", 0u, false, false, false);
    const W57ReplayRow l3 = w57_replay("+L3 slabless 262,144", 262144u, false, false, false);
    const W57ReplayRow l3l2 = w57_replay("+L3 +L2 anchor prewarm", 262144u, true, false, false);
    const W57ReplayRow full = w57_replay("+L3 +L2 +L6 ghost +L8 floor", 262144u, true, true, true);
    const W57ReplayRow small = w57_replay("+L3 small 65,536 (io pressure)", 65536u, false, false, false);
    const W57ReplayRow small_full = w57_replay("+L3 small +L2 +L6 +L8", 65536u, true, true, true);
    for (const W57ReplayRow* r : {&legacy, &l3, &l3l2, &full, &small, &small_full}) w57_print_row(*r);

    require(legacy.probe_hit > 0.40 && legacy.probe_hit < 0.80, "replay must reproduce the legacy pressure band");
    require(legacy.evicted_reprobe > legacy.first_touch && legacy.slab_evict > 0u,
            "legacy misses must be dominated by eviction, not first touch");
    require(full.probe_hit >= 0.96, "L3+L2+L6+L8 must reach 96 % probe hit-rate");
    require(full.slab_resident == 0u && full.slab_evict == 0u && full.io_resident <= 262144u,
            "the full upgrade must never touch the payload slab");
    require(full.host_bytes > 0u && full.host_bytes <= (std::size_t{64u} << 20), "slabless region must be bounded host RAM");
    require(l3l2.first_touch < l3.first_touch && l3l2.probe_hit >= l3.probe_hit,
            "anchor prewarm must remove first-touch misses");
    require(full.probe_hit >= l3l2.probe_hit - 1e-9 && full.ghost_hits == 0u && full.floor_skips == 0u,
            "without io pressure L6/L8 must be inert");
    require(small.io_evict > 0u && small_full.probe_hit >= small.probe_hit,
            "L6/L8 must not regress under io pressure");
    for (const W57ReplayRow* r : {&l3, &l3l2, &full}) {
        require(r->first_touch + r->evicted_reprobe < legacy.first_touch + legacy.evicted_reprobe,
                "slabless configs must miss less than legacy");
    }
    std::printf("[PASS] Test 16: replay probe hit-rate legacy %.1f%% -> L3 %.1f%% -> L3+L2 %.1f%% -> full %.1f%% "
                "(%.1f MiB host, 0 slab pages, 0 VRAM, 0.000 ms I/O wait by construction)\n",
                legacy.probe_hit * 100.0, l3.probe_hit * 100.0, l3l2.probe_hit * 100.0, full.probe_hit * 100.0,
                double(full.host_bytes) / 1048576.0);
}

// Test 17: L8 soft floor stops one hot layer from starving another; L6 re-admits an evicted-and-reprobed page warm.
void test_w57_ghost_and_floor() {
    const auto layer1_resident = [](MFlashClockPageCache& c) {
        std::size_t n = 0u;
        for (uint32_t p = 0u; p < 16u; ++p) {
            if (c.lookup_and_pin(PageKey{0u, 1u, p}, false) != kInvalidSlot) ++n;
        }
        return n;
    };
    MFlashClockPageCache no_floor(64u), floor(64u);
    for (uint32_t p = 0u; p < 16u; ++p) {
        bool hit = true;
        (void)no_floor.reserve_slot(PageKey{0u, 1u, p}, false, &hit);
        (void)floor.reserve_slot(PageKey{0u, 1u, p}, false, &hit);
    }
    floor.set_min_pages_per_layer(8u);                       // set while pages are resident: counts are rebuilt
    for (uint32_t p = 0u; p < 101u; ++p) {                   // layer 0 floods 101 pages through a 64 page cache
        bool hit = true;
        (void)no_floor.reserve_slot(PageKey{0u, 0u, 1000u + p}, false, &hit);
        (void)floor.reserve_slot(PageKey{0u, 0u, 1000u + p}, false, &hit);
    }
    require(layer1_resident(no_floor) == 0u, "control: the flood must flush layer 1 completely");
    require(layer1_resident(floor) == 8u && floor.min_pages_per_layer() == 8u,
            "soft floor must keep exactly min_pages pages of the starved layer");
    require(floor.stats().floor_skips > 0u && no_floor.stats().floor_skips == 0u, "floor bookkeeping");
    // The floor is soft: a floor nothing can satisfy never blocks an eviction.
    MFlashClockPageCache soft(16u);
    for (uint32_t p = 0u; p < 16u; ++p) {
        bool hit = true;
        (void)soft.reserve_slot(PageKey{0u, 0u, p}, false, &hit);
    }
    soft.set_min_pages_per_layer(1000u);
    bool hit = true;
    const uint32_t forced = soft.reserve_slot(PageKey{0u, 0u, 99u}, false, &hit);
    require(forced != kInvalidSlot && !hit && soft.stats().evictions == 1u && soft.stats().floor_skips >= 16u,
            "an unsatisfiable floor must still evict (soft)");
    soft.set_min_pages_per_layer(0u);
    require(soft.min_pages_per_layer() == 0u, "floor off");

    const auto ghost_trace = [](MFlashClockPageCache& g, ClockCacheStats& before_final_lookup) {
        g.set_demand_weighted(true);
        std::vector<uint32_t> fillers(7u);
        for (uint32_t i = 0u; i < 7u; ++i) fillers[i] = i + 1u;
        bool hit = true;
        (void)g.reserve_slot(PageKey{0u, 0u, 100u}, false, &hit);                   // X, cold, slot 0
        for (const uint32_t pid : fillers) (void)g.reserve_slot(PageKey{0u, 0u, pid}, false, &hit);   // slots 1..7
        (void)g.record_demand_outcome(0u, 0u, fillers.data(), fillers.size());      // fillers confirmed (lfu=1)
        (void)g.reserve_slot(PageKey{0u, 0u, 101u}, false, &hit);                   // Y evicts the cold X
        (void)g.reserve_slot(PageKey{0u, 0u, 100u}, false, &hit);                   // X re-arrives
        (void)g.reserve_slot(PageKey{0u, 0u, 102u}, false, &hit);                   // Z forces one more eviction
        before_final_lookup = g.stats();
        return g.lookup_and_pin(PageKey{0u, 0u, 100u}, false) != kInvalidSlot;
    };
    MFlashClockPageCache control(8u), ghost(8u);
    require(ghost.configure_ghost_admission(64u) && ghost.ghost_admission_enabled(), "configure ghost");
    ClockCacheStats sc{}, sg{};
    require(!ghost_trace(control, sc), "control: a re-admitted cold page is evicted again");
    require(ghost_trace(ghost, sg), "ghost admission must keep the re-arriving page");
    require(sg.ghost_hits == 1u && sc.ghost_hits == 0u, "ghost promotion count");
    require(sg.first_touch_misses == 10u && sg.evicted_reprobe_misses == 1u && sc.first_touch_misses == 10u &&
            sc.evicted_reprobe_misses == 1u, "the X re-probe must be exactly one evicted-reprobe miss in both caches");
    require(ghost.configure_ghost_admission(0u) && !ghost.ghost_admission_enabled(), "ghost off");
    std::printf("[PASS] Test 17: L8 soft floor (layer-1 survivors 0 -> %zu of 16) + L6 ghost warm re-admission (ghost_hits=%llu)\n",
                layer1_resident(floor), static_cast<unsigned long long>(sg.ghost_hits));
}

// Test 18: L7 multi-step temporal window.
void test_w57_temporal_window() {
    MFlashClockPageCache c(16u);
    require(c.temporal_configure(2u, 4u, 99u) && c.temporal_window() == 4u, "window must clamp to kTemporalWindowMax");
    uint32_t buf[1024u];
    const auto union_of = [&](uint32_t layer) { return c.temporal_window_union(0u, layer, buf, 1024u); };
    const uint32_t s1[3] = {1u, 2u, 3u}, s2[2] = {3u, 4u}, s3[1] = {5u}, s4[2] = {6u, 7u}, s5[1] = {8u};
    (void)c.temporal_record_committed(0u, 0u, s1, 3u);
    (void)c.temporal_record_committed(0u, 0u, s2, 2u);
    (void)c.temporal_record_committed(0u, 0u, s3, 1u);
    (void)c.temporal_record_committed(0u, 0u, s4, 2u);
    require(union_of(0u) == 7u, "window of 4 must retain 4 sets (7 distinct ids)");
    const uint32_t expect1[7] = {6u, 7u, 5u, 3u, 4u, 1u, 2u};
    require(std::equal(buf, buf + 7u, expect1), "union must be newest first and deduplicated");
    (void)c.temporal_record_committed(0u, 0u, s5, 1u);
    const uint32_t expect2[6] = {8u, 6u, 7u, 5u, 3u, 4u};
    require(union_of(0u) == 6u && std::equal(buf, buf + 6u, expect2), "the oldest set must leave the window");
    const uint32_t* prev = nullptr;
    require(c.temporal_prev(0u, 0u, prev) == 1u && prev[0] == 8u, "temporal_prev must still return the newest set");
    require(c.temporal_window_union(0u, 0u, buf, 3u) == 3u && union_of(1u) == 0u, "cap and per-layer isolation");
    // The union feeds the existing boost helper unchanged.
    const uint32_t in[5] = {20u, 3u, 21u, 8u, 22u};
    uint32_t out[5];
    const std::size_t n = union_of(0u);
    require(apply_temporal_boost(in, 5u, buf, n, 3u, 0.5f, out) == 3u && out[0] == 3u && out[1] == 8u && out[2] == 20u,
            "apply_temporal_boost over the window union");
    c.temporal_clear(0u, 0u);
    require(union_of(0u) == 0u, "clear must drop the window too");
    (void)c.temporal_record_committed(0u, 0u, s1, 3u);
    require(union_of(0u) == 3u, "no history may survive a clear");
    (void)c.temporal_record_committed(0u, 1u, s2, 2u);
    c.temporal_clear(0u);                                   // all layers of the request
    require(union_of(0u) == 0u && union_of(1u) == 0u, "request-wide clear must drop every layer's window");
    require(!c.temporal_configure(3u, 4u, 4u) && c.temporal_window() == 4u, "geometry change must be refused");
    // Legacy N = 1 keeps only the newest set.
    MFlashClockPageCache d(16u);
    require(d.temporal_configure(2u, 4u) && d.temporal_window() == 1u, "legacy configure");
    (void)d.temporal_record_committed(0u, 0u, s1, 3u);
    (void)d.temporal_record_committed(0u, 0u, s2, 2u);
    uint32_t dbuf[1024u];
    require(d.temporal_window_union(0u, 0u, dbuf, 1024u) == 2u && dbuf[0] == 3u && dbuf[1] == 4u,
            "window 1 must expose only the newest committed set");
    std::printf("[PASS] Test 18: L7 temporal window N=4 (7 ids over 4 sets, newest first), legacy N=1 unchanged\n");
}

void test_active_warm_and_lookahead() {
    MFlashPageIndex idx;
    idx.allocate(128u);
    float hi[kIndexDim]{};
    hi[0] = 100.f;
    idx.set_from_f32(3u, hi, 0.f);
    idx.set_from_f32(127u, hi, 0.f);
    MFlashClockPageCache cache(16u);
    require(cache.configure_index_only_capacity(8u), "configure compact cache for spill");
    require(cache.prewarm_active_anchor_pages(0u, 0u, idx, 0u, 2u, 1u) == 0u,
            "empty spill must never warm a sink");
    require(cache.prewarm_active_anchor_pages(0u, 0u, idx, 8u, 2u, 1u) == 4u,
            "warm sink, two newest built pages, and highest-energy causal page");
    for (uint32_t p : {0u, 3u, 6u, 7u})
        require(cache.lookup_and_pin({0u, 0u, p}) != kInvalidSlot, "missing causal anchor");
    require(cache.lookup_and_pin({0u, 0u, 127u}) == kInvalidSlot, "future centroid entered cache");
    for (uint32_t p = 0u; p < 4u; ++p)
        require(cache.reserve_index_only({0u, 1u, p}, false) != kInvalidSlot, "fill neighbor layer");
    require(cache.prewarm_active_anchor_pages(0u, 0u, idx, 16u, 2u, 1u) == 0u &&
            cache.stats().evictions == 0u, "prewarm must respect resident demand and other layers");

    LookaheadConfig cfg{};
    cfg.num_layers = 2u;
    cfg.lookahead_depth = 4u;
    MFlashLookaheadPredictor pred(cfg);
    require(MFlashLookaheadPredictor().lookahead_budget(0u, 1u) == 0u, "default remains one step");
    for (std::size_t step = 0u; step < 4u; ++step)
        require(pred.lookahead_budget(0u, step) == (128u >> step), "budget decays by depth");
    require(pred.lookahead_budget(0u, 4u) == 0u, "hard depth limit");
    for (int step = 0; step < 16; ++step) {
        pred.observe_layer_demand(0u, 32u, 64u);
        pred.observe_layer_demand(1u, 64u, 64u);
    }
    require(pred.current_budget(0u) == cfg.max_p && pred.current_budget(1u) == cfg.min_p,
            "demand budgets widen and narrow independently");
    pred.observe_layer_demand(1u, 0u, 0u);
    pred.observe_layer_demand(1u, 65u, 64u);
    require(pred.current_budget(1u) == cfg.min_p, "invalid demand counters must be ignored");

    // Exercise the runtime issue path and the same callback in both modes.
    AsyncPrefetchQueue queue(1u);
    MFlashClockPageCache io_cache(16u);
    require(io_cache.configure_index_only_capacity(16u), "configure compact runtime cache");
    io_cache.set_ddr5_index_only(true);
    MFlashKvRuntime runtime(&pred, &io_cache, &queue);
    float q[4u * kIndexDim]{}, weights[4u]{1.f, 0.f, 0.f, 0.f};
    q[0] = 1.f;
    std::vector<uint32_t> pref, fetch, pins;
    std::vector<MFlashKvPage4K*> destinations;
    const PageReadFn read = [](uint32_t, MFlashKvPage4K* dst) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        dst->header.magic = kPageMagic;
        return true;
    };
    const auto issue = [&](uint32_t req) {
        return runtime.issue_lookahead_from_hidden(0, req, nullptr, weights, idx, 8u, 4u,
                                                   read, pref, fetch, destinations, pins, nullptr, q);
    };
    require(!issue(0u) && pref.size() == 4u && fetch.empty() &&
            runtime.stats().io_block_us_sum == 0u && queue.stats().batches_submitted == 0u &&
            io_cache.stats().io_resident_pages == 4u, "runtime index-only issue must use compact pages and skip I/O");
    io_cache.unpin_batch(pins.data(), pins.size());
    io_cache.set_ddr5_index_only(false);
    const auto batch = issue(1u);
    require(batch && fetch.size() == 4u && queue.stats().batches_submitted == 1u,
            "payload control must schedule I/O for cold pages");
    require(queue.wait_batch(batch, 1200.0).pages_fetched == 4u, "payload control I/O failed");
    io_cache.unpin_batch(pins.data(), pins.size());
    std::printf("[PASS] Test 19: causal spill warmup, no warm evictions, depth 1-4 and per-layer demand budgets\n");
}

int main() {
    test_page_layout_and_roundtrip();
    test_clock_cache_stress();
    test_lookahead_and_reselect_quality();
    bench_ddr5_scale("1M", 65536u, 2048u, 50);
    bench_ddr5_scale("8M (1-layer)", 524288u, 2048u, 40);
    test_nvme_double_buffer();
    test_real_nvme_ssd_bench();
    test_sylvester_l4_predictor();
    test_multislot_pagekey_isolation();
    test_demand_weighted_clock_replay();
    test_temporal_persistence_and_seed();
    test_ddr5_index_only_parity();
    test_io_block_counters();
    test_w57_legacy_byte_identical();
    test_w57_l1_telemetry_split();
    test_w57_slabless_and_prewarm();
    test_w57_hit_rate_replay();
    test_w57_ghost_and_floor();
    test_w57_temporal_window();
    test_active_warm_and_lookahead();
    std::printf("[ALL PASS] MFlashKV Tests 1-19 and benchmarks complete.\n");
    return 0;
}
