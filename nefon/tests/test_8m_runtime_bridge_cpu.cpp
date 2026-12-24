// ============================================================================
// Wave-7D #3: End-to-End CPU ASan+UBSan Test for EightMRuntimePipeline
// ----------------------------------------------------------------------------
// Verifies:
//   1. 8M memory budget report (VRAM <= 600 MiB, DDR5 <= 16 GiB, Pinned <= 64 MiB)
//      for both EDEN 196 B/tok and legacy 240 B/tok payloads.
//   2. Prefill + EDEN K4V2 pack/unpack round-trip accuracy.
//   3. 50 consecutive M=4 decode waves with:
//        - SuccessorInjectionTracker (1.00 copy-chain recall)
//        - SidCacheWorkingSet KV dedup (>= 50% PCIe saved)
//        - SidCacheWorkingSet 1-Lipschitz 0-FN skip gate
//        - Hot-KV LRU hit-rate tracking & 0 slot collisions
//   4. Tombstone range + rollback_to() stress test:
//        - 0 stale KV reads
//        - 0 DMA on tombstoned tokens
//        - Clean re-append after rollback
// ============================================================================

#include "nemochonk_8m_runtime_bridge.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <unordered_set>
#include <vector>

namespace rt8m = hf::nemochonk::rt8m;
namespace eden = hf::nemochonk::eden_kv;
namespace accel = hf::nemochonk::longctx_accel;

static int g_passed = 0;
static int g_failed = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__,     \
                         (msg));                                               \
            ++g_failed;                                                        \
        } else {                                                               \
            ++g_passed;                                                        \
        }                                                                      \
    } while (0)

static void fill_deterministic_kv(uint32_t tok, float* k, float* v) {
    for (size_t d = 0; d < eden::kHeadDim; ++d) {
        const float x = static_cast<float>(tok) * 0.03125f +
                        static_cast<float>(d) * 0.125f;
        k[d] = std::sin(x) + 0.25f * std::cos(x * 0.5f);
        v[d] = std::cos(x * 0.75f) - 0.15f * std::sin(x * 1.25f);
    }
}

static float cosine_sim(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0f;
    return static_cast<float>(dot / std::sqrt(na * nb));
}

static void test_8m_budget_report() {
    rt8m::EightMRuntimeConfig cfg196{};
    cfg196.num_dsa_layers      = 8;
    cfg196.max_seq_tokens      = 8ULL * 1024ULL * 1024ULL;
    cfg196.chunk_tokens        = 1024ULL; // Small chunk for fast CPU test
    cfg196.hot_slots_per_layer = 16384ULL;
    cfg196.max_verify_rows     = 7ULL;
    cfg196.max_topk_per_row    = 2048ULL;
    cfg196.row_bytes           = rt8m::kEdenK4V2RowBytes; // 196 B

    rt8m::EightMRuntimePipeline pipe;
    CHECK(pipe.init(cfg196), "Pipeline init (EDEN 196 B) succeeded");

    const auto rep196 = pipe.budget_report(8ULL * 1024ULL * 1024ULL);
    CHECK(rep196.valid, "8M EDEN 196B budget report valid");
    CHECK(rep196.vram_safe, "8M EDEN 196B VRAM_extra <= 600 MiB");
    CHECK(rep196.ddr5_safe, "8M EDEN 196B DDR5 <= 16 GiB");
    CHECK(rep196.pinned_safe, "8M EDEN 196B Pinned <= 64 MiB");
    CHECK(rep196.all_safe, "8M EDEN 196B all_safe");

    std::printf(
        "[BUDGET 8M EDEN 196B] L1=%.2f MiB, HotKV=%.2f MiB, SID=%.2f MiB, "
        "VRAM_extra=%.2f MiB (<=600), DDR5=%.2f GiB (<=16), Pinned=%.2f MiB "
        "(<=64), Tombstone=%.2f MiB\n",
        rep196.l1_split_orvq_vram_mib,
        rep196.hot_kv_vram_mib,
        rep196.sid_cache_vram_mib,
        rep196.total_vram_extra_mib,
        rep196.pageable_ddr5_gib,
        rep196.pinned_staging_mib,
        rep196.tombstone_bitmap_mib);

    rt8m::EightMRuntimeConfig cfg240 = cfg196;
    cfg240.use_eden_196b = false;
    cfg240.row_bytes     = hf::nemochonk::kLazyKvBridgeK4V2RowBytes; // 240 B
    rt8m::EightMRuntimePipeline pipe240;
    CHECK(pipe240.init(cfg240), "Pipeline init (240 B) succeeded");

    const auto rep240 = pipe240.budget_report(8ULL * 1024ULL * 1024ULL);
    CHECK(rep240.valid && rep240.all_safe, "8M 240B budget report all_safe");
}

#undef CHECK
#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__,     \
                         (msg));                                               \
            ++g_failed;                                                        \
        } else {                                                               \
            ++g_passed;                                                        \
        }                                                                      \
    } while (0)

static void test_budget_240b_and_prefill_waves() {
    rt8m::EightMRuntimeConfig cfg{};
    cfg.num_dsa_layers      = 4;
    cfg.max_seq_tokens      = 4096ULL;
    cfg.chunk_tokens        = 512ULL;
    cfg.hot_slots_per_layer = 1024ULL;
    cfg.max_verify_rows     = 4ULL;
    cfg.max_topk_per_row    = 128ULL;
    cfg.row_bytes           = rt8m::kEdenK4V2RowBytes;
    cfg.half_buffer_bytes   = 1ULL * hf::nemochonk::kLazyKvMiB; // 2 MiB ping-pong

    // Check 8M 240 B budget separately with 8 layers.
    {
        rt8m::EightMRuntimeConfig b240{};
        b240.num_dsa_layers      = 8;
        b240.max_seq_tokens      = 8ULL * 1024ULL * 1024ULL;
        b240.chunk_tokens        = 1024ULL;
        b240.hot_slots_per_layer = 16384ULL;
        b240.max_verify_rows     = 7ULL;
        b240.max_topk_per_row    = 2048ULL;
        b240.use_eden_196b       = false;
        b240.row_bytes           = hf::nemochonk::kLazyKvBridgeK4V2RowBytes;
        rt8m::EightMRuntimePipeline p240;
        CHECK(p240.init(b240), "240B pipeline init succeeded");
        const auto r240 = p240.budget_report(8ULL * 1024ULL * 1024ULL);
        CHECK(r240.valid && r240.all_safe, "8M 240B all_safe");
        std::printf(
            "[BUDGET 8M K4V2 240B] L1=%.2f MiB, HotKV=%.2f MiB, SID=%.2f MiB, "
            "VRAM_extra=%.2f MiB (<=600), DDR5=%.2f GiB (<=16), Pinned=%.2f MiB "
            "(<=64)\n",
            r240.l1_split_orvq_vram_mib,
            r240.hot_kv_vram_mib,
            r240.sid_cache_vram_mib,
            r240.total_vram_extra_mib,
            r240.pageable_ddr5_gib,
            r240.pinned_staging_mib);
    }

    rt8m::EightMRuntimePipeline pipe;
    CHECK(pipe.init(cfg), "Decode-wave pipeline init succeeded");

    // Prefill 512 tokens across layer 0 and verify EDEN K4V2 pack/unpack.
    constexpr uint32_t kPrefillTokens = 512u;
    std::array<float, eden::kHeadDim> k_in{}, v_in{}, k_out{}, v_out{};
    double sum_cos_k = 0.0, sum_cos_v = 0.0;
    for (uint32_t t = 0u; t < kPrefillTokens; ++t) {
        fill_deterministic_kv(t, k_in.data(), v_in.data());
        CHECK(pipe.prefill_append_token(0, t, k_in.data(), v_in.data()),
              "prefill_append_token succeeded");
        if (t % 32u == 0u) {
            CHECK(pipe.read_and_unpack_kv(0, t, k_out.data(), v_out.data()),
                  "read_and_unpack_kv succeeded");
            sum_cos_k += cosine_sim(k_in.data(), k_out.data(), eden::kHeadDim);
            sum_cos_v += cosine_sim(v_in.data(), v_out.data(), eden::kHeadDim);
        }
    }
    const double avg_cos_k = sum_cos_k / 16.0;
    const double avg_cos_v = sum_cos_v / 16.0;
    CHECK(avg_cos_k > 0.95, "EDEN K4 cosine similarity > 0.95");
    CHECK(avg_cos_v > 0.80, "EDEN V2 cosine similarity > 0.80");
    std::printf("[EDEN PACK/UNPACK] avg_cos_K=%.4f, avg_cos_V=%.4f\n",
                avg_cos_k, avg_cos_v);

    // Configure SID-Cache layer 0 for 1-Lipschitz 0-FN skip check.
    accel::SidCacheWorkingSet::QueryVec q0{};
    accel::SidCacheWorkingSet::WeightVec w0{1.0f, 0.5f, 0.25f, 0.1f};
    for (size_t h = 0; h < accel::SidCacheWorkingSet::kNumHeads; ++h) {
        for (size_t d = 0; d < accel::SidCacheWorkingSet::kHeadDim; ++d) {
            q0[h][d] = 0.05f * static_cast<float>((h + 1) * (d % 7 + 1));
        }
    }
    std::vector<uint32_t> cached_ids;
    for (uint32_t i = 0u; i < 128u; ++i) cached_ids.push_back(i);
    pipe.configure_sid_layer(0, cached_ids, {0u, 1u, 2u, 3u}, 0.5f, 1.0f, q0, w0);

    // Seed a copy-chain peak for SuccessorInjectionTracker at position 100.
    pipe.record_wave_peaks(0, 0, {100u});

    // Run 50 consecutive M=4 decode waves with overlapping top-K lists.
    constexpr uint32_t kNumWaves = 50u;
    constexpr uint32_t kWaveM    = 4u;
    double reuse_sum = 0.0;
    size_t total_hits = 0ULL;
    size_t total_misses = 0ULL;
    size_t copy_chain_hits = 0ULL;
    size_t sid_skips = 0ULL;

    for (uint32_t w = 0u; w < kNumWaves; ++w) {
        const uint32_t base = (w % 10u) * 8u + 16u;
        std::vector<std::vector<uint32_t>> raw(kWaveM);
        for (uint32_t m = 0u; m < kWaveM; ++m) {
            // High overlap across the 4 verify rows + sliding shift.
            for (uint32_t k = 0u; k < 24u; ++k) {
                raw[m].push_back(base + k);
            }
            raw[m].push_back(base + 24u + m);
        }

        // Advance peak along a deterministic copy-chain [100 + w].
        const uint32_t expected_succ = std::min<uint32_t>(100u + w, kPrefillTokens - 1u);
        if (w > 0u) {
            pipe.record_wave_peaks(0, 0, {expected_succ - 1u});
        }

        rt8m::WavePlanResult plan{};
        const float tau = (w % 2u == 0u) ? 5.0f : 0.1f;
        CHECK(pipe.plan_decode_wave(0, kWaveM, kPrefillTokens, q0, w0, raw, plan, tau, 4u),
              "plan_decode_wave succeeded");

        // Verify SuccessorInjection recall = 1.00 on copy-chain target.
        const bool found_succ = std::binary_search(
            plan.unique_fetch_tokens.begin(),
            plan.unique_fetch_tokens.end(),
            expected_succ);
        if (found_succ) ++copy_chain_hits;

        // Verify 0 VRAM slot collisions among unique_fetch_tokens in the wave.
        std::unordered_set<int32_t> seen_slots;
        bool collision = false;
        for (int32_t slot : plan.vram_slots) {
            CHECK(slot >= 0, "valid VRAM slot assigned");
            if (!seen_slots.insert(slot).second) {
                collision = true;
            }
        }
        CHECK(!collision, "0 Hot-KV VRAM slot collisions in wave");

        if (plan.sid_skip_triggered) ++sid_skips;
        reuse_sum    += plan.wave_dedup_reuse_ratio;
        total_hits   += plan.hot_kv_hits;
        total_misses += plan.hot_kv_misses;
    }

    const double avg_reuse = reuse_sum / static_cast<double>(kNumWaves);
    const double copy_recall = static_cast<double>(copy_chain_hits) /
                               static_cast<double>(kNumWaves);
    const double avg_hit_rate = static_cast<double>(total_hits) /
                                static_cast<double>(total_hits + total_misses);

    std::printf(
        "[50x M=4 WAVES] copy_chain_recall=%.2f, avg_pcie_dedup_saved=%.1f%%, "
        "hot_kv_hit_rate=%.1f%% (hits=%zu, misses=%zu), sid_skips=%zu\n",
        copy_recall,
        avg_reuse * 100.0,
        avg_hit_rate * 100.0,
        total_hits,
        total_misses,
        sid_skips);

    CHECK(copy_recall == 1.0, "SuccessorInjection copy-chain recall == 1.00");
    CHECK(avg_reuse >= 0.50, "SID-Cache M=4 wave KV dedup saves >= 50% PCIe");
    CHECK(avg_hit_rate > 0.50, "Hot-KV LRU hit rate > 50% across 50 waves");
    CHECK(sid_skips == (kNumWaves / 2u), "SID-Cache 1-Lipschitz skip gate exact");

    // ------------------------------------------------------------------------
    // Tombstone range + rollback_to() stress test
    // ------------------------------------------------------------------------
    const uint64_t epoch_before_ts = pipe.epoch();
    const size_t dead_added = pipe.tombstone_range(50u, 100u);
    CHECK(dead_added == 50ULL, "tombstone_range marked 50 tokens dead");
    CHECK(pipe.epoch() == epoch_before_ts + 1ULL, "tombstone_range bumped epoch");

    // Verify 0 stale reads for tombstoned tokens.
    for (uint32_t t = 50u; t < 100u; ++t) {
        CHECK(!pipe.read_and_unpack_kv(0, t, k_out.data(), v_out.data()),
              "tombstoned token cannot be read");
    }

    // Request tombstoned tokens in a wave -> 0 DMA, 0 staged.
    std::vector<std::vector<uint32_t>> ts_raw(kWaveM);
    for (uint32_t m = 0u; m < kWaveM; ++m) {
        for (uint32_t t = 50u; t < 70u; ++t) ts_raw[m].push_back(t);
    }
    rt8m::WavePlanResult ts_plan{};
    CHECK(pipe.plan_decode_wave(0, kWaveM, kPrefillTokens, q0, w0, ts_raw, ts_plan),
          "plan_decode_wave with tombstoned requests succeeded");
    CHECK(ts_plan.tombstoned_filtered_count >= kWaveM * 20u,
          "all tombstoned requests filtered");
    for (uint32_t tok : ts_plan.staging_miss_tokens) {
        CHECK(tok < 50u || tok >= 100u, "0 DMA on tombstoned tokens");
    }
    for (uint32_t tok : ts_plan.unique_fetch_tokens) {
        CHECK(tok < 50u || tok >= 100u, "0 tombstoned tokens in unique fetch");
    }

    // Rollback to 200 and verify clean invalidation + re-append.
    const uint64_t epoch_before_rb = pipe.epoch();
    (void)pipe.rollback_to(200u);
    CHECK(pipe.epoch() == epoch_before_rb + 1ULL, "rollback_to bumped epoch");
    CHECK(pipe.active_seq_len(0) == 200ULL, "active_seq_len rolled back to 200");
    CHECK(!pipe.read_and_unpack_kv(0, 200u, k_out.data(), v_out.data()),
          "0 stale KV read at rolled-back pos 200");
    CHECK(!pipe.read_and_unpack_kv(0, 350u, k_out.data(), v_out.data()),
          "0 stale KV read at rolled-back pos 350");

    // Re-append new KV at [200, 260) and verify read succeeds with new values.
    for (uint32_t t = 200u; t < 260u; ++t) {
        fill_deterministic_kv(t + 10000u, k_in.data(), v_in.data());
        CHECK(pipe.prefill_append_token(0, t, k_in.data(), v_in.data()),
              "re-append after rollback succeeded");
    }
    CHECK(pipe.active_seq_len(0) == 260ULL, "active_seq_len updated after re-append");
    fill_deterministic_kv(220u + 10000u, k_in.data(), v_in.data());
    CHECK(pipe.read_and_unpack_kv(0, 220u, k_out.data(), v_out.data()),
          "read re-appended token succeeded");
    CHECK(cosine_sim(k_in.data(), k_out.data(), eden::kHeadDim) > 0.95f,
          "re-appended EDEN K4 matches new value");

    // Verify SuccessorInjection peaks >= 200 were pruned on rollback.
    for (size_t h = 0; h < pipe.successor_tracker().sharp_heads_per_layer(); ++h) {
        for (uint32_t p : pipe.successor_tracker().tracked_peaks(0, h)) {
            CHECK(p < 200u, "no stale successor peak >= rollback_len");
        }
    }
}

int main() {
    test_8m_budget_report();
    test_budget_240b_and_prefill_waves();
    std::printf("\nSUMMARY: %d passed, %d failed\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
