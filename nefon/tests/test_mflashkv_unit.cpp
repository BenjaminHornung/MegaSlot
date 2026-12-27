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
            std::memset(actual.data(), 0, len * kPageBytes);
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
    const std::string ssd_path = "/tmp/w30b_mflash_nvme.bin";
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
    std::printf("[ALL PASS] W30B-MFlashKV + W31B-3 Sylvester L-4 + W48A multi-slot unit + Part-1 demand-CLOCK/temporal/index-only unit + benchmarks complete.\n");
    return 0;
}
