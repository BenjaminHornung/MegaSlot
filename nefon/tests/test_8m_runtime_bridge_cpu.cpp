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
//   5. (W8-2 / Paket #7) layer_adaptive_budget_report: exact 169.00 B/tok/L, 10.56 GiB @ 8M,
//      -13.8% vs 12.25 GiB @ 196 B; legacy budget_report unchanged.
//   6. (W8-2 / Paket #7) plan_decode_wave certified Top-K pruning (B*=4 {3,9,28,88} residuals +
//      feasible-16-pattern joint signed-ReLU bound): 0 FN vs brute force over mixed-sign w_h waves,
//      S_ub <= naive UB on 100% of scored candidates, pruning active.
//   7. (W8-2 / Paket #7) prefill_screen_causal_topk (CausalContentBucketScreener, M_c = sqrt(L)):
//      0 future leakage, 0 FN vs brute-force causal Top-K, exact through tombstone_range,
//      rollback_to (index rebuilt) and re-append.
// ============================================================================

#include "nemochonk_8m_runtime_bridge.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <random>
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
    CHECK(rep196.sid_cache_vram_mib == 2.25, "8M EDEN 196B SID-Cache exact 2.25 MiB (no 8x overcount)");
    CHECK(rep196.vram_safe, "8M EDEN 196B VRAM_extra <= 600 MiB");
    CHECK(rep196.ddr5_safe, "8M EDEN 196B DDR5 <= 16 GiB");
    CHECK(rep196.pinned_safe, "8M EDEN 196B Pinned <= 64 MiB");
    CHECK(rep196.causal_prefill_index_safe && rep196.causal_prefill_index_ddr5_gib == 0.0,
          "8M EDEN 196B causal_prefill_index disabled -> 0 GiB");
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

// ============================================================================
// W8-2 (Paket #7) shared helpers: clustered keys, indexer-key mapping, brute force
// ============================================================================
using QueryVec   = accel::SidCacheWorkingSet::QueryVec;
using WeightVec  = accel::SidCacheWorkingSet::WeightVec;
using CertKeyVec = rt8m::EightMRuntimePipeline::CertKeyVec;
using ScoredTok  = rt8m::EightMRuntimePipeline::CertScoredTok;

static void make_cluster_centers(size_t num_clusters, std::vector<CertKeyVec>& centers, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    centers.assign(num_clusters, CertKeyVec{});
    for (auto& c : centers) {
        for (size_t d = 0; d < c.size(); ++d) c[d] = nd(rng) * 0.6f;
    }
}

// Clustered 256-d K with identical halves (half-fold recovers sqrt(2) * center) + deterministic V.
static void fill_clustered_kv(uint32_t tok, const std::vector<CertKeyVec>& centers,
                              std::mt19937& rng, float* k, float* v) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const CertKeyVec& c = centers[tok % centers.size()];
    for (size_t d = 0; d < c.size(); ++d) {
        const float kd = c[d] + nd(rng) * 0.025f;
        k[d] = kd;
        k[d + c.size()] = kd;
    }
    for (size_t d = 0; d < eden::kHeadDim; ++d) {
        v[d] = 0.1f * std::sin(static_cast<float>(d) * 0.125f + static_cast<float>(tok) * 0.03125f);
    }
}

// Exact 128-d indexer key exactly as the pipeline sees it (EDEN K4 dequantized row -> half-fold).
static bool read_index_key(const rt8m::EightMRuntimePipeline& pipe, int layer, uint32_t tok,
                           CertKeyVec& k_idx) {
    std::array<float, eden::kHeadDim> k256{}, v256{};
    if (!pipe.read_and_unpack_kv(layer, tok, k256.data(), v256.data())) return false;
    rt8m::EightMRuntimePipeline::index_key_from_eden(k256.data(), k_idx);
    return true;
}

static double exact_index_score(const QueryVec& q, const WeightVec& w, const CertKeyVec& k) {
    return accel::CausalContentBucketScreener::exact_relu_score(q, w, k);
}

// Mixed-sign w (h0 > 0, h1 < 0) with a query aligned to a target cluster. aligned == false uses
// random per-head polarity (all 4 sign combinations of (w_h, q_h.k): active/dead x pos/neg weight);
// aligned == true keeps positive-weight heads active and negative-weight heads dead (high, positive
// cluster scores -> large certified gaps).
static void make_mixed_sign_query(const std::vector<CertKeyVec>& centers, size_t target_cluster,
                                  std::mt19937& rng, QueryVec& q, WeightVec& w, bool aligned = false) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> wd(-1.5f, 1.5f);
    std::uniform_real_distribution<float> coin(0.0f, 1.0f);
    const CertKeyVec& c = centers[target_cluster % centers.size()];
    for (size_t h = 0; h < w.size(); ++h) {
        w[h] = wd(rng);
        if (h == 0 && w[h] <= 0.0f) w[h] = std::fabs(w[h]) + 0.25f;
        if (h == 1 && w[h] >= 0.0f) w[h] = -(std::fabs(w[h]) + 0.25f);
        const float s = aligned ? ((w[h] > 0.0f) ? 0.8f : -0.5f)
                                : ((coin(rng) < 0.5f) ? 0.8f : -0.5f);
        for (size_t d = 0; d < c.size(); ++d) q[h][d] = s * c[d] + nd(rng) * 0.08f;
    }
}

// ============================================================================
// Test 5 (W8-2): Paket #7 P1.8 Layer-Adaptive 169 B Budget Report
// ============================================================================
static void test_layer_adaptive_budget_report() {
    std::printf("--- W8-2: layer_adaptive_budget_report (P1.8 asymmetric 8-layer rows) ---\n");
    constexpr uint64_t k8M = 8ULL * 1024ULL * 1024ULL;

    // Default-constructed pipeline mirrors serve_cli.hpp usage (pure arithmetic, 0 heap, 0% GPU).
    const rt8m::EightMRuntimePipeline rt_pipe;
    const auto la = rt_pipe.layer_adaptive_budget_report(k8M);
    CHECK(la.valid, "layer-adaptive 8M report valid on default-constructed pipeline");
    CHECK(la.max_ctx_tokens == k8M && la.num_dsa_layers == 8, "layer-adaptive report is 8M x 8L");
    CHECK(la.layer_row_bytes == rt8m::kLayerAdaptiveRowBytes, "rows == {172,172,172,172,156,172,172,164} B");
    CHECK(la.layer_row_bytes[4] == 156u && la.layer_row_bytes[7] == 164u, "L4 = 156 B, L7 = 164 B");
    CHECK(la.mean_row_bytes == 169.0, "mean == 169.00 B/tok/L (exact)");
    CHECK(la.pageable_ddr5_gib == 10.5625, "8M x 8L @ 169 B == 10.5625 GiB");
    CHECK(static_cast<long long>(la.pageable_ddr5_gib * 100.0 + 0.5) == 1056LL, "DDR5 reports as 10.56 GiB");
    CHECK(la.baseline_row_bytes == 196.0 && la.baseline_ddr5_gib == 12.25, "baseline 196 B -> 12.25 GiB");
    CHECK(la.ddr5_saved_gib == 1.6875, "DDR5 saved == 1.6875 GiB");
    CHECK(std::fabs(la.ddr5_reduction_pct - (100.0 * 1.6875 / 12.25)) < 1e-9, "reduction == 13.78 %");
    CHECK(static_cast<long long>(la.ddr5_reduction_pct * 10.0 + 0.5) == 138LL, "reduction reports as -13.8 %");
    CHECK(la.all_safe && la.vram_safe && la.ddr5_safe && la.pinned_safe, "layer-adaptive 8M all_safe");

    const auto eden_rep = rt_pipe.budget_report(k8M);
    CHECK(eden_rep.valid && eden_rep.row_bytes == 196u && eden_rep.pageable_ddr5_gib == 12.25,
          "legacy 196 B budget_report unchanged (12.25 GiB @ 8M)");
    CHECK(la.l1_split_orvq_vram_mib == eden_rep.l1_split_orvq_vram_mib &&
              la.sid_cache_vram_mib == eden_rep.sid_cache_vram_mib &&
              la.sid_cache_vram_mib == 2.25 &&
              la.pinned_staging_mib == eden_rep.pinned_staging_mib &&
              la.tombstone_bitmap_mib == eden_rep.tombstone_bitmap_mib,
          "L1/SID(2.25 MiB)/pinned/tombstone models identical to budget_report");
    CHECK(la.hot_kv_vram_mib < eden_rep.hot_kv_vram_mib, "Hot-KV VRAM shrinks with 169 B rows");

    std::printf("[BUDGET 8M LAYER-ADAPTIVE] rows={%u,%u,%u,%u,%u,%u,%u,%u} B, mean=%.2f B/tok/L, "
                "DDR5=%.2f GiB vs %.2f GiB @ 196 B (-%.1f%%, saved %.4f GiB), HotKV=%.2f MiB, "
                "VRAM_extra=%.2f MiB, Pinned=%.2f MiB\n",
                la.layer_row_bytes[0], la.layer_row_bytes[1], la.layer_row_bytes[2], la.layer_row_bytes[3],
                la.layer_row_bytes[4], la.layer_row_bytes[5], la.layer_row_bytes[6], la.layer_row_bytes[7],
                la.mean_row_bytes, la.pageable_ddr5_gib, la.baseline_ddr5_gib, la.ddr5_reduction_pct,
                la.ddr5_saved_gib, la.hot_kv_vram_mib, la.total_vram_extra_mib, la.pinned_staging_mib);

    CHECK(!rt_pipe.layer_adaptive_budget_report(0ULL).valid, "max_ctx == 0 -> invalid report");

    // 4-layer pipeline: table applied cyclically -> mean of {172,172,172,172}.
    rt8m::EightMRuntimeConfig cfg4{};
    cfg4.num_dsa_layers      = 4;
    cfg4.max_seq_tokens      = 1024ULL;
    cfg4.chunk_tokens        = 256ULL;
    cfg4.hot_slots_per_layer = 256ULL;
    cfg4.max_verify_rows     = 2ULL;
    cfg4.max_topk_per_row    = 64ULL;
    cfg4.half_buffer_bytes   = 1ULL << 20;
    rt8m::EightMRuntimePipeline p4;
    CHECK(p4.init(cfg4), "4-layer pipeline init");
    const auto la4 = p4.layer_adaptive_budget_report(1024ULL);
    CHECK(la4.valid && la4.num_dsa_layers == 4 && la4.mean_row_bytes == 172.0,
          "4-layer cyclic table mean == 172 B/tok/L");
}

// ============================================================================
// Test 6 (W8-2): B*=4 Split-ORVQ + Feasible-16-Pattern Certified Top-K Pruning
// ============================================================================
static void test_certified_topk_pruning_mixed_sign() {
    std::printf("--- W8-2: certified Top-K pruning, B*=4 + feasible-16-pattern (mixed-sign w_h) ---\n");
    using Pipe   = rt8m::EightMRuntimePipeline;
    using Pruner = accel::SplitOrvqCertPruner;

    CHECK(Pipe::CertBandLayout::kBandBounds == (std::array<size_t, 5>{0, 3, 12, 40, 128}),
          "pipeline uses B*=4 {3,9,28,88} band bounds");
    std::array<double, 128> sv{};
    const double alpha = std::log(150.0) / std::log(128.0);
    for (size_t i = 0; i < sv.size(); ++i) sv[i] = std::pow(static_cast<double>(i + 1), -alpha);
    const double kappa_b3 = Pruner::max_band_condition_number_b3(sv);
    const double kappa_b4 = Pruner::max_band_condition_number_b4(sv);
    CHECK(kappa_b3 > 17.4 && kappa_b3 < 17.6, "B=3 {16,32,80} max kappa ~ 17.52");
    CHECK(kappa_b4 > 3.2 && kappa_b4 < 3.3, "B*=4 {3,9,28,88} max kappa ~ 3.24");
    std::printf("  B*=4 layout: max within-band kappa %.2f -> %.2f (%.2fx tighter)\n",
                kappa_b3, kappa_b4, kappa_b3 / kappa_b4);

    rt8m::EightMRuntimeConfig cfg{};
    cfg.num_dsa_layers      = 1;
    cfg.max_seq_tokens      = 2048ULL;
    cfg.chunk_tokens        = 512ULL;
    cfg.hot_slots_per_layer = 1024ULL;
    cfg.max_verify_rows     = 4ULL;
    cfg.max_topk_per_row    = 128ULL;
    cfg.row_bytes           = rt8m::kEdenK4V2RowBytes;
    cfg.half_buffer_bytes   = 1ULL << 20;
    cfg.cert_prune_topk     = 32ULL; // opt-in: certified prune to each row's Top-32
    Pipe pipe;
    CHECK(pipe.init(cfg), "certified-pruning pipeline init");

    std::mt19937 rng(0x8B4F0027u);
    std::vector<CertKeyVec> centers;
    make_cluster_centers(64, centers, rng);

    constexpr uint32_t kTokens = 1024u;
    std::array<float, eden::kHeadDim> k{}, v{};
    for (uint32_t t = 0u; t < kTokens; ++t) {
        fill_clustered_kv(t, centers, rng, k.data(), v.data());
        CHECK(pipe.prefill_append_token(0, t, k.data(), v.data()), "prefill_append_token (pruning test)");
    }

    constexpr uint32_t kWaveM   = 4u;
    constexpr size_t   kTargetK = 32u;
    constexpr size_t   kCands   = 96u; // 48 cluster-mates (3 clusters) + 48 distractors, <= max_topk_per_row
    constexpr int      kWaves   = 24;

    size_t total_fn       = 0ULL;
    size_t total_truth    = 0ULL;
    size_t total_pruned   = 0ULL;
    size_t total_scored   = 0ULL;
    size_t total_le_naive = 0ULL;
    size_t total_fetch    = 0ULL;

    for (int wv = 0; wv < kWaves; ++wv) {
        QueryVec q{};
        WeightVec w{};
        const uint32_t base_cluster = (rng() % 16u) * 4u; // % 4 == 0
        // Even waves: weight-aligned polarity (large certified gaps). Odd waves: random polarity.
        make_mixed_sign_query(centers, base_cluster, rng, q, w, (wv % 2) == 0);

        // Row m only proposes tokens with id % 4 == m, so rows are disjoint and the wave's
        // unique_fetch_tokens is exactly the union of per-row certified survivors.
        std::vector<std::vector<uint32_t>> raw(kWaveM);
        for (uint32_t m = 0u; m < kWaveM; ++m) {
            std::unordered_set<uint32_t> chosen;
            const uint32_t c0 = (base_cluster + m) % 64u;
            for (uint32_t t = m; t < kTokens; t += 4u) {
                const uint32_t c = t % 64u;
                if (c == c0 || c == (c0 + 4u) % 64u || c == (c0 + 8u) % 64u) {
                    raw[m].push_back(t);
                    chosen.insert(t);
                }
            }
            while (raw[m].size() < kCands) {
                const uint32_t t = (rng() % (kTokens / 4u)) * 4u + m;
                if (chosen.insert(t).second) raw[m].push_back(t);
            }
            std::shuffle(raw[m].begin(), raw[m].end(), rng);
        }

        rt8m::WavePlanResult plan{};
        CHECK(pipe.plan_decode_wave(0, kWaveM, kTokens, q, w, raw, plan,
                                    -std::numeric_limits<float>::infinity(), 0u),
              "plan_decode_wave with certified pruning succeeded");
        CHECK(plan.ok && plan.cert_prune_target_k == kTargetK, "certified pruning enabled with K = 32");
        CHECK(plan.cert_candidates_scored == kWaveM * kCands, "every candidate scored (4 x 96)");
        CHECK(plan.cert_ub_le_naive_count == plan.cert_candidates_scored,
              "S_ub <= naive per-head UB on 100% of candidates");
        CHECK(plan.unique_fetch_tokens.size() >= kWaveM * kTargetK,
              ">= K certified survivors per row (tau_k = K-th largest lower bound)");
        CHECK(plan.merged_candidates == plan.unique_fetch_tokens, "merged == unique fetch");

        // Brute force: exact Top-K over each row's candidates under the same indexer-key mapping.
        for (uint32_t m = 0u; m < kWaveM; ++m) {
            std::vector<ScoredTok> bf;
            bf.reserve(raw[m].size());
            for (uint32_t tok : raw[m]) {
                CertKeyVec kidx{};
                CHECK(read_index_key(pipe, 0, tok, kidx), "brute-force key read");
                bf.push_back(ScoredTok{tok, exact_index_score(q, w, kidx)});
            }
            std::sort(bf.begin(), bf.end(), [](const ScoredTok& a, const ScoredTok& b) {
                return (a.score != b.score) ? (a.score > b.score) : (a.token_id < b.token_id);
            });
            if (bf.size() > kTargetK) bf.resize(kTargetK);
            for (const auto& s : bf) {
                ++total_truth;
                if (!std::binary_search(plan.unique_fetch_tokens.begin(),
                                        plan.unique_fetch_tokens.end(), s.token_id)) {
                    ++total_fn;
                }
            }
        }
        total_pruned   += plan.cert_pruned_count;
        total_scored   += plan.cert_candidates_scored;
        total_le_naive += plan.cert_ub_le_naive_count;
        total_fetch    += plan.unique_fetch_tokens.size();
    }

    std::printf("  %d mixed-sign M=%u waves: truth Top-%zu checked=%zu, FN=%zu, scored=%zu, "
                "pruned=%zu (%.1f%%), S_ub<=naive=%zu/%zu, avg staged/wave=%.1f of %zu\n",
                kWaves, kWaveM, kTargetK, total_truth, total_fn, total_scored, total_pruned,
                100.0 * static_cast<double>(total_pruned) / static_cast<double>(total_scored),
                total_le_naive, total_scored,
                static_cast<double>(total_fetch) / static_cast<double>(kWaves),
                static_cast<size_t>(kWaveM) * kCands);
    CHECK(total_fn == 0ULL, "0 FN: every brute-force Top-32 token survives certified pruning");
    CHECK(total_le_naive == total_scored, "S_ub <= naive UB on 100% across all waves");
    CHECK(total_pruned > 0ULL, "certified pruning is active (some candidates certified out)");
}

// ============================================================================
// Test 7 (W8-2): CausalContentBucketScreener prefill_screen_causal_topk
// ============================================================================
static void test_causal_prefill_screen() {
    std::printf("--- W8-2: prefill_screen_causal_topk (M_c = sqrt(L), tombstone + rollback) ---\n");
    using Pipe = rt8m::EightMRuntimePipeline;

    rt8m::EightMRuntimeConfig cfg{};
    cfg.num_dsa_layers       = 2;
    cfg.max_seq_tokens       = 4096ULL;
    cfg.chunk_tokens         = 512ULL;
    cfg.hot_slots_per_layer  = 1024ULL;
    cfg.max_verify_rows      = 2ULL;
    cfg.max_topk_per_row     = 64ULL;
    cfg.half_buffer_bytes    = 1ULL << 20;
    cfg.causal_prefill_index = true; // buckets = ceil(sqrt(4096)) = 64

    Pipe pipe;
    CHECK(pipe.init(cfg), "causal-index pipeline init");
    CHECK(pipe.causal_prefill_index_enabled(), "causal prefill index enabled");
    CHECK(pipe.causal_prefill_bucket_count() == 64ULL, "M_c = ceil(sqrt(4096)) = 64 buckets");

    // Opt-in is honored: a pipeline without the index fails closed.
    rt8m::EightMRuntimeConfig cfg_off = cfg;
    cfg_off.causal_prefill_index = false;
    Pipe pipe_off;
    CHECK(pipe_off.init(cfg_off), "index-disabled pipeline init");
    {
        std::vector<ScoredTok> o{};
        CHECK(!pipe_off.prefill_screen_causal_topk(0, 10u, 5u, QueryVec{}, WeightVec{}, o),
              "disabled index returns false (opt-in)");
        CHECK(!pipe.prefill_screen_causal_topk(7, 10u, 5u, QueryVec{}, WeightVec{}, o),
              "invalid layer -> false");
    }

    std::mt19937 rng(0xC0008D02u);
    std::vector<CertKeyVec> centers;
    make_cluster_centers(64, centers, rng);
    std::array<float, eden::kHeadDim> k{}, v{};
    constexpr uint32_t kTokens = 1024u;
    for (uint32_t t = 0u; t < kTokens; ++t) {
        fill_clustered_kv(t, centers, rng, k.data(), v.data());
        CHECK(pipe.prefill_append_token(0, t, k.data(), v.data()), "prefill_append_token (causal test)");
    }
    CHECK(pipe.causal_prefill_index_keys(0) == kTokens, "layer 0 index holds 1024 keys");
    CHECK(pipe.causal_prefill_index_keys(1) == 0ULL, "layer 1 index empty");

    size_t fn_total            = 0ULL;
    size_t leaks               = 0ULL;
    size_t dead_returned       = 0ULL;
    size_t dead_filtered_total = 0ULL;
    size_t queries             = 0ULL;
    size_t skipped_total       = 0ULL;
    double skip_ratio_sum      = 0.0;

    auto brute_force = [&](uint32_t t_q, size_t top_k, const QueryVec& q, const WeightVec& w) {
        std::vector<ScoredTok> bf;
        for (uint32_t t = 0u; t <= t_q; ++t) {
            CertKeyVec kidx{};
            if (!read_index_key(pipe, 0, t, kidx)) continue; // dead / unwritten rows are not candidates
            bf.push_back(ScoredTok{t, exact_index_score(q, w, kidx)});
        }
        std::sort(bf.begin(), bf.end(), [](const ScoredTok& a, const ScoredTok& b) {
            return (a.score != b.score) ? (a.score > b.score) : (a.token_id < b.token_id);
        });
        if (bf.size() > top_k) bf.resize(top_k);
        return bf;
    };

    auto verify = [&](const char* tag, uint32_t t_q, size_t top_k, const QueryVec& q, const WeightVec& w) {
        std::vector<ScoredTok> got;
        Pipe::CertQueryStats st{};
        size_t dead_filtered = 0ULL;
        CHECK(pipe.prefill_screen_causal_topk(0, t_q, top_k, q, w, got, &st, &dead_filtered), tag);
        const std::vector<ScoredTok> bf = brute_force(t_q, top_k, q, w);
        if (got.size() != bf.size()) {
            std::fprintf(stderr, "  size mismatch @t_q=%u: got=%zu bf=%zu\n", t_q, got.size(), bf.size());
        }
        CHECK(got.size() == bf.size(), "top-k size matches brute force");
        std::unordered_set<uint32_t> got_ids;
        for (const auto& s : got) {
            got_ids.insert(s.token_id);
            if (s.token_id > t_q) ++leaks;
            if (pipe.tombstones().is_dead(s.token_id)) ++dead_returned;
        }
        for (const auto& s : bf) {
            if (!got_ids.contains(s.token_id)) ++fn_total;
        }
        // Exact id+score parity (same key mapping, same exact score) catches stale keys.
        const size_t n = std::min(got.size(), bf.size());
        for (size_t i = 0; i < n; ++i) {
            if (got[i].token_id != bf[i].token_id || got[i].score != bf[i].score) {
                std::fprintf(stderr, "  order/score mismatch @t_q=%u i=%zu: got=(%u,%.6f) bf=(%u,%.6f)\n",
                             t_q, i, got[i].token_id, got[i].score, bf[i].token_id, bf[i].score);
                CHECK(false, "exact id+score parity vs brute force");
            }
        }
        skip_ratio_sum       += st.bucket_skip_ratio();
        skipped_total        += st.buckets_skipped;
        dead_filtered_total  += dead_filtered;
        ++queries;
    };

    // (a) Causal queries across the prefix: 0 future leakage, 0 FN.
    for (uint32_t t_q : {0u, 1u, 63u, 200u, 511u, 1023u}) {
        for (int qi = 0; qi < 4; ++qi) {
            QueryVec q{};
            WeightVec w{};
            make_mixed_sign_query(centers, static_cast<size_t>(t_q) + static_cast<uint32_t>(qi) * 13u, rng, q, w);
            verify("prefill_screen_causal_topk (clean prefix)", t_q, 16u, q, w);
        }
    }
    CHECK(fn_total == 0ULL && leaks == 0ULL, "clean prefix: 0 FN, 0 future leakage");
    CHECK(skipped_total > 0ULL, "sub-quadratic: buckets certified-skipped");

    // (b) tombstone_range [100,160): dead tokens never returned; exactness holds inside/after.
    CHECK(pipe.tombstone_range(100u, 160u) == 60ULL, "tombstone_range(100,160) marked 60 dead");
    const size_t fn_before = fn_total;
    for (uint32_t t_q : {99u, 100u, 150u, 159u, 160u, 511u, 1023u}) {
        for (int qi = 0; qi < 3; ++qi) {
            QueryVec q{};
            WeightVec w{};
            make_mixed_sign_query(centers, static_cast<size_t>(t_q) + static_cast<uint32_t>(qi) * 29u, rng, q, w);
            verify("prefill_screen_causal_topk (tombstoned range)", t_q, 16u, q, w);
        }
    }
    CHECK(fn_total == fn_before && dead_returned == 0ULL,
          "tombstoned: 0 FN vs live brute force, 0 dead returned");

    // (c) rollback_to(300): index rebuilt from surviving rows (300 keys), no stale keys >= 300.
    (void)pipe.rollback_to(300u);
    CHECK(pipe.active_seq_len(0) == 300ULL, "rollback_to(300) active_seq_len");
    CHECK(pipe.causal_prefill_index_keys(0) == 300ULL, "index rebuilt to 300 keys after rollback");
    const size_t fn_rb = fn_total;
    for (uint32_t t_q : {200u, 299u, 300u, 350u, 1023u}) {
        for (int qi = 0; qi < 3; ++qi) {
            QueryVec q{};
            WeightVec w{};
            make_mixed_sign_query(centers, static_cast<size_t>(t_q) + static_cast<uint32_t>(qi) * 11u, rng, q, w);
            verify("prefill_screen_causal_topk (after rollback)", t_q, 16u, q, w);
        }
    }
    CHECK(fn_total == fn_rb && dead_returned == 0ULL, "rollback: 0 FN, 0 dead, no stale keys >= 300");

    // (d) re-append [300,420) with NEW keys -> index grows; stale keys would change scores.
    for (uint32_t t = 300u; t < 420u; ++t) {
        fill_clustered_kv(t + 7777u, centers, rng, k.data(), v.data());
        CHECK(pipe.prefill_append_token(0, t, k.data(), v.data()), "re-append after rollback");
    }
    CHECK(pipe.active_seq_len(0) == 420ULL && pipe.causal_prefill_index_keys(0) == 420ULL,
          "index has 420 keys after re-append");
    const size_t fn_ra = fn_total;
    for (uint32_t t_q : {299u, 350u, 419u}) {
        for (int qi = 0; qi < 3; ++qi) {
            QueryVec q{};
            WeightVec w{};
            make_mixed_sign_query(centers, static_cast<size_t>(t_q) + static_cast<uint32_t>(qi) * 7u, rng, q, w);
            verify("prefill_screen_causal_topk (after re-append)", t_q, 16u, q, w);
        }
    }
    CHECK(fn_total == fn_ra && leaks == 0ULL, "re-append: 0 FN, 0 future leakage");

    // (e) in-place overwrite of a live row rebuilds the layer index (no duplicate ids).
    (void)pipe.rollback_to(100u);
    CHECK(pipe.causal_prefill_index_keys(0) == 100ULL, "rollback_to(100) -> 100 keys");
    fill_clustered_kv(5u + 9999u, centers, rng, k.data(), v.data());
    CHECK(pipe.prefill_append_token(0, 5u, k.data(), v.data()), "in-place overwrite");
    CHECK(pipe.causal_prefill_index_keys(0) == 100ULL, "overwrite keeps 100 keys (index rebuilt, no dup)");
    const size_t fn_ow = fn_total;
    for (int qi = 0; qi < 3; ++qi) {
        QueryVec q{};
        WeightVec w{};
        make_mixed_sign_query(centers, 5u + static_cast<uint32_t>(qi) * 3u, rng, q, w);
        verify("prefill_screen_causal_topk (after overwrite)", 99u, 16u, q, w);
    }
    CHECK(fn_total == fn_ow, "overwrite: 0 FN vs brute force on new key");

    // (f) rollback_to(0) -> empty index.
    (void)pipe.rollback_to(0u);
    CHECK(pipe.causal_prefill_index_keys(0) == 0ULL, "rollback_to(0) -> 0 keys");
    {
        QueryVec q{};
        WeightVec w{};
        make_mixed_sign_query(centers, 3u, rng, q, w);
        verify("prefill_screen_causal_topk (empty index)", 5u, 8u, q, w);
    }

    std::printf("  %zu queries (K=16): FN=%zu, future_leaks=%zu, dead_returned=%zu, dead_filtered=%zu, "
                "buckets_skipped=%zu, avg_bucket_skip=%.1f%%\n",
                queries, fn_total, leaks, dead_returned, dead_filtered_total, skipped_total,
                100.0 * skip_ratio_sum / static_cast<double>(queries));
    CHECK(fn_total == 0ULL, "0 FN vs brute-force causal Top-K across all phases");
    CHECK(leaks == 0ULL, "0 future leakage across all phases");
    CHECK(dead_returned == 0ULL, "0 tombstoned tokens returned across all phases");
}

// ============================================================================
// Test 8 (R10-2): Range-Scoped Hot-KV LRU Invalidation (No Prefix/Suffix Wipe)
// ============================================================================
static void test_hot_kv_range_invalidation() {
    std::printf("--- R10-2: HotKvLruTracker::invalidate_range & tombstone_range preservation ---\n");

    // 8a. Direct HotKvLruTracker unit test across 2 layers (including pinned tokens).
    {
        hf::nemochonk::HotKvLruConfig lcfg{};
        lcfg.num_layers           = 2;
        lcfg.slots_per_layer      = 256ULL;
        lcfg.max_pinned_per_layer = 16ULL;
        lcfg.row_bytes            = rt8m::kEdenK4V2RowBytes;

        hf::nemochonk::HotKvLruTracker trk;
        CHECK(trk.init(lcfg), "HotKvLruTracker init (range invalidation)");
        CHECK(trk.pin_token(0, 5u) && trk.pin_token(0, 45u) && trk.pin_token(0, 110u),
              "pinned tokens inside & outside [40,60)");
        CHECK(trk.pin_token(1, 50u) && trk.pin_token(1, 100u),
              "layer 1 pinned tokens");

        std::vector<std::vector<uint32_t>> req(1);
        for (uint32_t t = 0u; t < 128u; ++t) req[0].push_back(t);
        std::vector<uint32_t> u, miss;
        std::vector<int32_t> slots;
        std::vector<uint64_t> masks;
        uint64_t wid0 = 0ULL, wid1 = 0ULL;
        CHECK(trk.plan_wave_union_delta(0, req, u, miss, slots, masks, nullptr, &wid0) &&
              trk.commit_wave(0, wid0), "warm layer 0 tokens [0,128)");
        CHECK(trk.plan_wave_union_delta(1, req, u, miss, slots, masks, nullptr, &wid1) &&
              trk.commit_wave(1, wid1), "warm layer 1 tokens [0,128)");

        // Edge cases: empty / inverted range is a no-op.
        CHECK(trk.invalidate_range(0, 60u, 40u) == 0ULL, "inverted range is no-op");
        CHECK(trk.invalidate_range(0, 50u, 50u) == 0ULL, "empty range is no-op");
        CHECK(trk.invalidate_all_layers_range(500u, 600u) == 0ULL, "out-of-range is no-op");

        const size_t removed = trk.invalidate_all_layers_range(40u, 60u);
        CHECK(removed == 40ULL, "invalidate_all_layers_range(40,60) evicted exact 20*2 slots");
        CHECK(trk.validate_invariants(0) && trk.validate_invariants(1),
              "HotKvLruTracker invariants hold after range invalidation");

        for (int l = 0; l < 2; ++l) {
            for (uint32_t t = 0u; t < 128u; ++t) {
                const bool in_range = (t >= 40u && t < 60u);
                CHECK(trk.is_resident(l, t) == !in_range,
                      "only [40,60) evicted; [0,40) and [60,128) stay resident");
            }
        }
        CHECK(trk.is_pinned(0, 5u) && !trk.is_pinned(0, 45u) && trk.is_pinned(0, 110u),
              "layer 0 pinned tokens preserved outside [40,60), evicted inside");
        CHECK(!trk.is_pinned(1, 50u) && trk.is_pinned(1, 100u),
              "layer 1 pinned tokens preserved outside [40,60), evicted inside");
    }

    // 8b. End-to-end EightMRuntimePipeline::tombstone_range preserves Hot-KV hit rate.
    rt8m::EightMRuntimeConfig cfg{};
    cfg.num_dsa_layers      = 2;
    cfg.max_seq_tokens      = 2048ULL;
    cfg.chunk_tokens        = 256ULL;
    cfg.hot_slots_per_layer = 1024ULL;
    cfg.max_verify_rows     = 1ULL;
    cfg.max_topk_per_row    = 512ULL;
    cfg.half_buffer_bytes   = 1ULL << 20;

    rt8m::EightMRuntimePipeline pipe;
    CHECK(pipe.init(cfg), "range-invalidation pipeline init");

    std::array<float, eden::kHeadDim> k{}, v{};
    for (uint32_t t = 0u; t < 512u; ++t) {
        fill_deterministic_kv(t, k.data(), v.data());
        CHECK(pipe.prefill_append_token(0, t, k.data(), v.data()), "prefill [0,512)");
    }

    // Warm all 512 tokens into Hot-KV VRAM cache.
    std::vector<std::vector<uint32_t>> warm(1);
    for (uint32_t t = 0u; t < 512u; ++t) warm[0].push_back(t);
    rt8m::WavePlanResult wp{};
    CHECK(pipe.plan_decode_wave(0, 1u, 512u, QueryVec{}, WeightVec{}, warm, wp,
                                -std::numeric_limits<float>::infinity(), 0u),
          "warm wave [0,512)");
    CHECK(pipe.tracker().resident_count(0) == 512ULL, "all 512 tokens resident before tombstone");

    // Tombstone an EARLY span [10, 20): legacy invalidate_all_layers_from(10) would wipe 502/512!
    const size_t dead = pipe.tombstone_range(10u, 20u);
    CHECK(dead == 10ULL, "tombstone_range(10,20) marked 10 tokens dead");
    CHECK(pipe.tracker().validate_invariants(0), "tracker invariants hold post tombstone_range");

    size_t preserved_outside = 0ULL;
    for (uint32_t t = 0u; t < 512u; ++t) {
        if (t >= 10u && t < 20u) {
            CHECK(!pipe.tracker().is_cached(0, t), "tombstoned token evicted from Hot-KV");
        } else if (pipe.tracker().is_resident(0, t)) {
            ++preserved_outside;
        }
    }
    CHECK(preserved_outside == 502ULL, "100% (502/502) of Hot-KV slots outside [10,20) preserved");

    // Subsequent wave requesting all 512 tokens gets 100% Hot-KV hit rate on the 502 live tokens.
    rt8m::WavePlanResult post{};
    CHECK(pipe.plan_decode_wave(0, 1u, 512u, QueryVec{}, WeightVec{}, warm, post,
                                -std::numeric_limits<float>::infinity(), 0u),
          "post-tombstone wave");
    CHECK(post.hot_kv_hits == 502ULL && post.hot_kv_misses == 0ULL && post.hot_kv_hit_rate == 1.0,
          "502/502 Hot-KV hits, 0 PCIe misses after early-span tombstone_range");
    std::printf("  early tombstone [10,20) preserved %zu/502 (100.0%%) Hot-KV slots (hit_rate=%.3f)\n",
                preserved_outside, post.hot_kv_hit_rate);
}

// ============================================================================
// Test 9 (R10-2): Zero-Re-Prefill NoPE Physical KV Compaction
// ============================================================================
static void test_nope_physical_kv_compaction() {
    std::printf("--- R10-2: compact_live_kv_nope (0 re-prefill, bit-exact, k_fetch=1.0x) ---\n");
    using Pipe = rt8m::EightMRuntimePipeline;

    rt8m::EightMRuntimeConfig cfg{};
    cfg.num_dsa_layers       = 2;
    cfg.max_seq_tokens       = 2048ULL;
    cfg.chunk_tokens         = 128ULL; // Small chunk so compaction releases real slabs!
    cfg.hot_slots_per_layer  = 1024ULL;
    cfg.max_pinned_per_layer = 16ULL;
    cfg.max_verify_rows      = 2ULL;
    cfg.max_topk_per_row     = 256ULL;
    cfg.half_buffer_bytes    = 1ULL << 20;
    cfg.causal_prefill_index = true;

    Pipe pipe;
    CHECK(pipe.init(cfg), "compaction pipeline init");

    // Empty compaction is a clean no-op.
    const auto empty_st = pipe.compact_live_kv_nope();
    CHECK(empty_st.ok && empty_st.live_tokens == 0u && empty_st.reclaimed_tokens == 0u &&
              empty_st.bytes_moved == 0ULL && empty_st.reprefill_tokens == 0ULL,
          "empty pipeline compaction is safe no-op");

    std::mt19937 rng(0x102A909Eu);
    std::vector<CertKeyVec> centers;
    make_cluster_centers(32, centers, rng);

    constexpr uint32_t kTokens = 512u;
    std::array<std::vector<eden::EdenK4V2Slot>, 2> orig_slots;
    std::array<std::vector<std::array<float, eden::kHeadDim>>, 2> orig_k, orig_v;
    for (int l = 0; l < 2; ++l) {
        orig_slots[static_cast<size_t>(l)].resize(kTokens);
        orig_k[static_cast<size_t>(l)].resize(kTokens);
        orig_v[static_cast<size_t>(l)].resize(kTokens);
    }

    for (uint32_t t = 0u; t < kTokens; ++t) {
        for (int l = 0; l < 2; ++l) {
            std::array<float, eden::kHeadDim> kin{}, vin{};
            fill_clustered_kv(t + static_cast<uint32_t>(l) * 17u, centers, rng, kin.data(), vin.data());
            CHECK(pipe.prefill_append_token(l, t, kin.data(), vin.data()), "prefill 2 layers");
            CHECK(pipe.read_eden_slot(l, t, orig_slots[static_cast<size_t>(l)][t]),
                  "snapshot raw EDEN slot");
            CHECK(pipe.read_and_unpack_kv(l, t,
                                          orig_k[static_cast<size_t>(l)][t].data(),
                                          orig_v[static_cast<size_t>(l)][t].data()),
                  "snapshot unpacked KV");
        }
    }

    // Warm Hot-KV cache across [0, 512) on layer 0 & record peaks & SID layer.
    QueryVec q0{};
    WeightVec w0{};
    make_mixed_sign_query(centers, 3u, rng, q0, w0, /*aligned=*/true);
    {
        std::vector<std::vector<uint32_t>> req(1);
        for (uint32_t t = 0u; t < 256u; ++t) req[0].push_back(t * 2u); // even tokens cached
        rt8m::WavePlanResult wp{};
        CHECK(pipe.plan_decode_wave(0, 1u, kTokens, q0, w0, req, wp,
                                    -std::numeric_limits<float>::infinity(), 0u),
              "warm even tokens into Hot-KV");
    }
    pipe.record_wave_peaks(0, 0, {10u, 120u, 470u});
    // SID layer 0 caches live tokens {0, 1, 2, 130, 480}; layer 1 caches {100 (will die), 480}.
    pipe.configure_sid_layer(0, {0u, 1u, 2u, 130u, 480u}, {0u, 1u}, 0.5f, 1.0f, q0, w0);
    pipe.configure_sid_layer(1, {100u, 480u}, {100u}, 0.5f, 1.0f, q0, w0);

    // Tombstone 384/512 = 75.0% in 3 fragmented ranges: live = 128 tokens.
    const size_t d1 = pipe.tombstone_range(16u, 112u);   // 96
    const size_t d2 = pipe.tombstone_range(140u, 260u);  // 120
    const size_t d3 = pipe.tombstone_range(290u, 458u);  // 168
    CHECK(d1 + d2 + d3 == 384ULL, "tombstoned 384/512 (75.0%)");

    // Pre-compaction causal Top-16 check: adaptive k_fetch cap prevents 16+384=400 blowup
    // while keeping 0 FN and exact id+score parity vs brute force!
    auto bf_live_topk = [&](uint32_t t_q, size_t top_k, const QueryVec& q, const WeightVec& w) {
        std::vector<ScoredTok> bf;
        for (uint32_t t = 0u; t <= t_q; ++t) {
            CertKeyVec kidx{};
            if (!read_index_key(pipe, 0, t, kidx)) continue;
            bf.push_back(ScoredTok{t, exact_index_score(q, w, kidx)});
        }
        std::sort(bf.begin(), bf.end(), [](const ScoredTok& a, const ScoredTok& b) {
            return (a.score != b.score) ? (a.score > b.score) : (a.token_id < b.token_id);
        });
        if (bf.size() > top_k) bf.resize(top_k);
        return bf;
    };

    size_t k_fetch_before = 0ULL;
    size_t dead_filt_before = 0ULL;
    std::vector<ScoredTok> pre_got;
    CHECK(pipe.prefill_screen_causal_topk(0, kTokens - 1u, 16u, q0, w0, pre_got, nullptr,
                                          &dead_filt_before, &k_fetch_before),
          "pre-compaction causal Top-16");
    const auto pre_bf = bf_live_topk(kTokens - 1u, 16u, q0, w0);
    CHECK(pre_got.size() == pre_bf.size(), "pre-compaction Top-16 size == 16");
    for (size_t i = 0; i < pre_bf.size(); ++i) {
        CHECK(pre_got[i].token_id == pre_bf[i].token_id && pre_got[i].score == pre_bf[i].score,
              "pre-compaction adaptive k_fetch exact parity");
    }
    CHECK(k_fetch_before < 16ULL + 384ULL, "adaptive k_fetch strictly lower than naive k+dead_in_prefix");

    // Capture expected live old token list & epoch before compaction.
    const uint64_t ep_before = pipe.epoch();
    const auto cs = pipe.compact_live_kv_nope();
    CHECK(cs.ok, "compact_live_kv_nope succeeded");
    CHECK(cs.old_seq_len == 512u, "old_seq_len == 512");
    CHECK(cs.live_tokens == 128u, "live_tokens == 128");
    CHECK(cs.reclaimed_tokens == 384u, "reclaimed_tokens == 384");
    CHECK(cs.reprefill_tokens == 0ULL, "0 re-prefill tokens (NoPE invariance)");
    CHECK(cs.bytes_moved > 0ULL, "physical bytes moved during compaction");
    CHECK(cs.released_slabs > 0ULL, "trailing DDR5 slabs released after compaction");
    CHECK(std::fabs(cs.dead_ratio_before - 0.75) < 1e-9, "dead_ratio_before == 0.75");
    CHECK(cs.dead_ratio_after == 0.0, "dead_ratio_after == 0.0");
    CHECK(cs.new_epoch == ep_before + 1ULL, "epoch incremented");
    CHECK(pipe.active_seq_len(0) == 128ULL && pipe.active_seq_len(1) == 128ULL,
          "both layers shrunk to 128 active tokens");
    CHECK(pipe.tombstones().dead_count() == 0ULL && pipe.tombstones().num_tokens() == 128ULL,
          "TombstoneBitmap reset to 128 live / 0 dead");

    // Verify exact bijection & BIT-EXACT live EDEN K/V rows across BOTH layers!
    CHECK(cs.old_to_new.size() == 512ULL && cs.new_to_old.size() == 128ULL,
          "mapping vector sizes exact");
    bool all_bit_exact = true;
    for (uint32_t np = 0u; np < cs.live_tokens; ++np) {
        const uint32_t op = cs.new_to_old[np];
        CHECK(op < 512u && cs.old_to_new[op] == np, "bijection old_to_new[new_to_old[np]] == np");
        for (int l = 0; l < 2; ++l) {
            eden::EdenK4V2Slot got_slot{};
            std::array<float, eden::kHeadDim> got_k{}, got_v{};
            CHECK(pipe.read_eden_slot(l, np, got_slot), "read compacted EDEN slot");
            CHECK(pipe.read_and_unpack_kv(l, np, got_k.data(), got_v.data()),
                  "unpack compacted KV");
            if (std::memcmp(&got_slot, &orig_slots[static_cast<size_t>(l)][op],
                            sizeof(eden::EdenK4V2Slot)) != 0 ||
                std::memcmp(got_k.data(), orig_k[static_cast<size_t>(l)][op].data(),
                            sizeof(got_k)) != 0 ||
                std::memcmp(got_v.data(), orig_v[static_cast<size_t>(l)][op].data(),
                            sizeof(got_v)) != 0) {
                all_bit_exact = false;
            }
        }
    }
    CHECK(all_bit_exact, "100% bit-exact live EDEN K/V rows across both layers after compaction");

    // Verify Hot-KV LRU invariants + live even tokens remained resident at remapped new_pos!
    CHECK(pipe.tracker().validate_invariants(0) && pipe.tracker().validate_invariants(1),
          "HotKvLruTracker invariants hold after remap_tokens");
    size_t hot_remapped_hits = 0ULL;
    for (uint32_t op = 0u; op < kTokens; op += 2u) {
        const uint32_t np = cs.old_to_new[op];
        if (np != hf::nemochonk::kLazyKvInvalidToken) {
            CHECK(pipe.tracker().is_resident(0, np),
                  "live cached token remained resident at remapped new_pos");
            ++hot_remapped_hits;
        }
    }
    CHECK(hot_remapped_hits > 0ULL, "live Hot-KV slots survived compaction without re-staging");

    // Verify SuccessorInjectionTracker peaks were remapped (10->10, 120->24, 470->86).
    const auto& peaks = pipe.successor_tracker().tracked_peaks(0, 0);
    CHECK(peaks.size() == 3ULL &&
              peaks[0] == cs.old_to_new[10u] &&
              peaks[1] == cs.old_to_new[120u] &&
              peaks[2] == cs.old_to_new[470u],
          "SuccessorInjectionTracker peaks remapped exactly");

    // Verify SID-Cache layer 0 was remapped (all cached/pinned ids survived),
    // and layer 1 was invalidated fail-closed (100 was tombstoned).
    const auto& sid0 = pipe.sid_cache().layer_state(0);
    CHECK(sid0.initialized && sid0.cached_indices.size() == 5ULL &&
              sid0.cached_indices[3] == cs.old_to_new[130u] &&
              sid0.cached_indices[4] == cs.old_to_new[480u],
          "SID-Cache layer 0 indices remapped accurately");

    // Post-compaction causal screener: 128 keys, k_fetch == 16 (1.0x blowup!), 0 dead, exact parity!
    CHECK(pipe.causal_prefill_index_keys(0) == 128ULL, "rebuilt screener has exact 128 live keys");
    size_t k_fetch_after = 0ULL;
    size_t dead_filt_after = 0ULL;
    std::vector<ScoredTok> post_got;
    CHECK(pipe.prefill_screen_causal_topk(0, cs.live_tokens - 1u, 16u, q0, w0, post_got, nullptr,
                                          &dead_filt_after, &k_fetch_after),
          "post-compaction causal Top-16");
    CHECK(k_fetch_after == 16ULL, "k_fetch == K (1.0x blowup eliminated!)");
    CHECK(dead_filt_after == 0ULL, "0 dead tokens filtered after compaction");
    const auto post_bf = bf_live_topk(cs.live_tokens - 1u, 16u, q0, w0);
    CHECK(post_got.size() == post_bf.size() && post_got.size() == 16ULL,
          "post-compaction Top-16 size == 16");
    for (size_t i = 0; i < post_bf.size(); ++i) {
        CHECK(post_got[i].token_id == cs.old_to_new[pre_bf[i].token_id] &&
                  post_got[i].token_id == post_bf[i].token_id &&
                  post_got[i].score == pre_bf[i].score,
              "post-compaction Top-16 exact remapped id & bit-exact score parity");
    }

    // Idempotent second compaction: 0 reclaimed, 0 bytes moved, identity map.
    const auto cs2 = pipe.compact_live_kv_nope();
    CHECK(cs2.ok && cs2.reclaimed_tokens == 0u && cs2.bytes_moved == 0ULL &&
              cs2.live_tokens == 128u && cs2.reprefill_tokens == 0ULL,
          "second compaction is idempotent no-op");

    std::printf(
        "  compacted %u -> %u live (reclaimed=%u, dead=%.1f%%->%.1f%%, bytes_moved=%zu, "
        "released_slabs=%zu, reprefill=%zu, hot_remapped=%zu, k_fetch=%zu->%zu)\n",
        cs.old_seq_len, cs.live_tokens, cs.reclaimed_tokens,
        cs.dead_ratio_before * 100.0, cs.dead_ratio_after * 100.0,
        cs.bytes_moved, cs.released_slabs, cs.reprefill_tokens,
        hot_remapped_hits, k_fetch_before, k_fetch_after);
}

// ============================================================================
// Test 10 (R11-6 P2-3): Sparse-Hole Zero-Fill in compact_live_kv_nope()
// ============================================================================
static void test_sparse_hole_compaction_zero_fill() {
    std::printf("--- R11-6 P2-3: compact_live_kv_nope sparse-hole zero-fill ---\n");
    using Pipe = rt8m::EightMRuntimePipeline;

    rt8m::EightMRuntimeConfig cfg{};
    cfg.num_dsa_layers       = 2;
    cfg.max_seq_tokens       = 256ULL;
    cfg.chunk_tokens         = 64ULL;
    cfg.hot_slots_per_layer  = 128ULL;
    cfg.max_verify_rows      = 2ULL;
    cfg.max_topk_per_row     = 32ULL;
    cfg.half_buffer_bytes    = 1ULL << 20;

    // 10a. Destination new_pos had a prior occupant; src old_pos is a hole on layer 1.
    {
        Pipe pipe;
        CHECK(pipe.init(cfg), "sparse-hole pipeline init (10a)");

        std::array<float, eden::kHeadDim> k{}, v{};
        std::vector<eden::EdenK4V2Slot> l0_orig(32);
        for (uint32_t t = 0u; t < 32u; ++t) {
            fill_deterministic_kv(t + 100u, k.data(), v.data());
            CHECK(pipe.prefill_append_token(0, t, k.data(), v.data()), "prefill l0 [0,32)");
            CHECK(pipe.read_eden_slot(0, t, l0_orig[t]), "snapshot l0 slot");
        }
        // Only write [0, 16) on layer 1 (non-zero sentinel values); [16, 32) remain unwritten holes.
        for (uint32_t t = 0u; t < 16u; ++t) {
            fill_deterministic_kv(t + 5000u, k.data(), v.data());
            CHECK(pipe.prefill_append_token(1, t, k.data(), v.data()), "prefill l1 [0,16)");
        }
        // Confirm sparse holes exist on layer 1 before compaction.
        for (uint32_t t = 16u; t < 32u; ++t) {
            CHECK(pipe.pool().row_ptr(1, t) == nullptr, "l1 old_pos is sparse hole before compact");
        }

        // Tombstone [0, 16) -> old [16, 32) compacts into new [0, 16).
        CHECK(pipe.tombstone_range(0u, 16u) == 16ULL, "tombstoned [0,16)");
        const auto cs = pipe.compact_live_kv_nope();
        CHECK(cs.ok && cs.live_tokens == 16u && cs.reclaimed_tokens == 16u,
              "sparse-hole compaction succeeded (32 -> 16)");
        // 16 moved on l0 + 16 zero-filled on l1 = 32 rows.
        CHECK(cs.bytes_moved == 32ULL * cfg.row_bytes,
              "bytes_moved counts both l0 moves and l1 zero-fills");

        eden::EdenK4V2Slot zero_slot{};
        bool l0_exact = true;
        bool l1_zeroed = true;
        for (uint32_t np = 0u; np < 16u; ++np) {
            eden::EdenK4V2Slot s0{}, s1{};
            CHECK(pipe.read_eden_slot(0, np, s0), "read compacted l0 slot");
            CHECK(pipe.read_eden_slot(1, np, s1), "read zero-filled l1 slot");
            if (std::memcmp(&s0, &l0_orig[np + 16u], sizeof(s0)) != 0) l0_exact = false;
            if (std::memcmp(&s1, &zero_slot, sizeof(s1)) != 0) l1_zeroed = false;
        }
        CHECK(l0_exact, "l0 live rows [16,32) compacted bit-exact to [0,16)");
        CHECK(l1_zeroed, "l1 sparse-hole destinations [0,16) zero-filled (0 stale bytes)");
    }

    // 10b. Empty destination remains nullptr (no spurious write/alloc for empty-to-empty hole).
    {
        Pipe pipe;
        CHECK(pipe.init(cfg), "sparse-hole pipeline init (10b)");

        std::array<float, eden::kHeadDim> k{}, v{};
        for (uint32_t t = 0u; t < 32u; ++t) {
            fill_deterministic_kv(t + 200u, k.data(), v.data());
            CHECK(pipe.prefill_append_token(0, t, k.data(), v.data()), "prefill l0 [0,32)");
        }
        // Only write [0, 8) on layer 1; [8, 32) are unwritten holes.
        for (uint32_t t = 0u; t < 8u; ++t) {
            fill_deterministic_kv(t + 6000u, k.data(), v.data());
            CHECK(pipe.prefill_append_token(1, t, k.data(), v.data()), "prefill l1 [0,8)");
        }

        CHECK(pipe.tombstone_range(0u, 16u) == 16ULL, "tombstoned [0,16)");
        const auto cs = pipe.compact_live_kv_nope();
        CHECK(cs.ok && cs.live_tokens == 16u, "10b compaction succeeded");
        // 16 moved on l0 + 8 zero-filled on l1 (positions [0,8)) = 24 rows.
        CHECK(cs.bytes_moved == 24ULL * cfg.row_bytes,
              "bytes_moved skips empty-to-empty holes [8,16) on l1");

        eden::EdenK4V2Slot zero_slot{};
        for (uint32_t np = 0u; np < 8u; ++np) {
            eden::EdenK4V2Slot s1{};
            CHECK(pipe.read_eden_slot(1, np, s1) &&
                      std::memcmp(&s1, &zero_slot, sizeof(s1)) == 0,
                  "occupied l1 destination [0,8) zero-filled");
        }
        for (uint32_t np = 8u; np < 16u; ++np) {
            CHECK(pipe.pool().row_ptr(1, np) == nullptr,
                  "previously empty l1 destination [8,16) stays nullptr");
        }
    }
}

// ============================================================================
// Test 11 (R11-1): Exact 8M Budget Closure & Causal Prefill Index FP32 Guard
// ============================================================================
static void test_8m_budget_closure_and_causal_index_guard() {
    std::printf("--- R11-1: exact 8M budget closure & FP32 causal_prefill_index guard ---\n");
    using Pipe = rt8m::EightMRuntimePipeline;
    using Prec = rt8m::CausalPrefillIndexPrecision;
    constexpr uint64_t k1M = 1ULL * 1024ULL * 1024ULL;
    constexpr uint64_t k8M = 8ULL * 1024ULL * 1024ULL;

    // 11a. Exact 2.25 MiB SID-Cache & full 8M envelope closure (S=16K and S=32K).
    {
        rt8m::EightMRuntimeConfig cfg{};
        cfg.num_dsa_layers      = 8;
        cfg.max_seq_tokens      = k8M;
        cfg.chunk_tokens        = 1024ULL;
        cfg.hot_slots_per_layer = 32768ULL; // 60 MiB Hot-KV VRAM @ 240 B
        cfg.max_verify_rows     = 7ULL;
        cfg.max_topk_per_row    = 2048ULL;
        cfg.use_eden_196b       = false;
        cfg.row_bytes           = hf::nemochonk::kLazyKvBridgeK4V2RowBytes; // 240 B

        Pipe pipe;
        CHECK(pipe.init(cfg), "8M 240B S=32K pipeline init");
        const auto r = pipe.budget_report(k8M);
        CHECK(r.valid && r.all_safe, "8M 240B S=32K all_safe");
        CHECK(r.sid_cache_vram_mib == 2.25, "SID-Cache exact 2.25 MiB (fixed from 18.0 MiB)");
        CHECK(std::fabs(r.hot_kv_vram_mib - 60.0) < 1e-9, "Hot-KV S=32K == 60.0 MiB");
        CHECK(r.total_vram_extra_mib <= 600.0, "VRAM extra <= 600 MiB @ 8M S=32K");
        CHECK(r.pageable_ddr5_gib == 15.0 && r.pageable_ddr5_gib <= 22.0, "DDR5 == 15.0 GiB <= 22 GiB");
        CHECK(r.pinned_staging_mib == 32.0, "bounce ring pinned == 32 MiB");

        // R11-1 fixed WSL2 pinned allocations (excluding KV/idx which are paged):
        // 864 (tok_emb) + 192 (idx_stage) + 30.2 (prefix_stage) + 12 (emb) + 1.5 (misc) + 32 (ring) = 1131.7 MiB
        constexpr double kFixedNonRingPinnedMiB = 1099.7;
        const double total_pinned_gib = (kFixedNonRingPinnedMiB + r.pinned_staging_mib) / 1024.0;
        CHECK(total_pinned_gib <= 1.15, "total WSL2 fixed pinned <= 1.15 GiB");

        const auto la = pipe.layer_adaptive_budget_report(k8M);
        CHECK(la.valid && la.all_safe, "8M layer-adaptive S=32K all_safe");
        CHECK(la.sid_cache_vram_mib == 2.25, "layer-adaptive SID-Cache exact 2.25 MiB");
        CHECK(la.total_vram_extra_mib <= 600.0, "layer-adaptive VRAM extra <= 600 MiB");
        CHECK(la.pageable_ddr5_gib == 10.5625 && la.pageable_ddr5_gib <= 22.0,
              "layer-adaptive DDR5 == 10.5625 GiB <= 22 GiB");
        std::printf("  [CLOSURE 8M 240B S=32K] SID=%.2f MiB, HotKV=%.2f MiB, VRAM_extra=%.2f MiB (<=600), "
                    "DDR5=%.2f GiB (<=22), Pinned_total=%.3f GiB (<=1.15)\n",
                    r.sid_cache_vram_mib, r.hot_kv_vram_mib, r.total_vram_extra_mib,
                    r.pageable_ddr5_gib, total_pinned_gib);
    }

    // 11b. FP32 causal_prefill_index trap (32.25 GiB @ 8M) is rejected by init() above 1M.
    {
        rt8m::EightMRuntimeConfig cfg_trap{};
        cfg_trap.num_dsa_layers       = 8;
        cfg_trap.max_seq_tokens       = k8M;
        cfg_trap.chunk_tokens         = 1024ULL;
        cfg_trap.hot_slots_per_layer  = 16384ULL;
        cfg_trap.max_verify_rows      = 7ULL;
        cfg_trap.max_topk_per_row     = 2048ULL;
        cfg_trap.causal_prefill_index = true;
        cfg_trap.causal_prefill_index_precision = Prec::Fp32;
        Pipe p_trap;
        CHECK(!p_trap.init(cfg_trap), "init() rejects causal_prefill_index > 1M (blocks 32.25 GiB trap)");

        cfg_trap.max_seq_tokens = k1M + 1ULL;
        CHECK(!p_trap.init(cfg_trap), "init() rejects causal_prefill_index at 1M + 1");

        // Exact accounting in budget_report() / layer_adaptive_budget_report() @ 8M.
        cfg_trap.max_seq_tokens = k1M;
        CHECK(p_trap.init(cfg_trap), "init() accepts FP32 causal_prefill_index at 1M cap");
        const auto rf32 = p_trap.budget_report(k8M);
        CHECK(rf32.causal_prefill_index_ddr5_gib == 32.25, "FP32 causal_prefill_index @ 8M == 32.25 GiB");
        CHECK(!rf32.causal_prefill_index_safe && !rf32.ddr5_safe && !rf32.all_safe,
              "FP32 causal_prefill_index @ 8M flagged unsafe");
        const auto la_f32 = p_trap.layer_adaptive_budget_report(k8M);
        CHECK(la_f32.causal_prefill_index_ddr5_gib == 32.25 &&
                  !la_f32.causal_prefill_index_safe && !la_f32.ddr5_safe && !la_f32.all_safe,
              "layer-adaptive flags FP32 32.25 GiB trap unsafe");

        // Compact FP16 / INT8 projected index budgets.
        cfg_trap.causal_prefill_index_precision = Prec::Fp16;
        cfg_trap.max_ddr5_gib = 22.0;
        CHECK(p_trap.init(cfg_trap), "init() with FP16 precision accounting");
        const auto rf16 = p_trap.budget_report(k8M);
        CHECK(std::fabs(rf16.causal_prefill_index_ddr5_gib - 16.25) < 1e-9,
              "FP16 causal_prefill_index @ 8M == 16.25 GiB");
        CHECK(!rf16.ddr5_safe && !rf16.all_safe, "FP16 12.25 + 16.25 = 28.50 GiB exceeds 22 GiB");

        cfg_trap.causal_prefill_index_precision = Prec::Int8;
        CHECK(p_trap.init(cfg_trap), "init() with INT8 precision accounting");
        const auto la_i8 = p_trap.layer_adaptive_budget_report(k8M);
        CHECK(std::fabs(la_i8.causal_prefill_index_ddr5_gib - 8.25) < 1e-9,
              "INT8 causal_prefill_index @ 8M == 8.25 GiB");
        CHECK(la_i8.causal_prefill_index_safe && la_i8.ddr5_safe && la_i8.all_safe,
              "INT8 10.5625 + 8.25 = 18.8125 GiB fits <= 22 GiB DDR5 budget");
        std::printf("  [CAUSAL IDX @ 8M] FP32=%.2f GiB (blocked), FP16=%.2f GiB, INT8=%.2f GiB (+10.56=%.2f GiB)\n",
                    rf32.causal_prefill_index_ddr5_gib,
                    rf16.causal_prefill_index_ddr5_gib,
                    la_i8.causal_prefill_index_ddr5_gib,
                    la_i8.pageable_ddr5_gib + la_i8.causal_prefill_index_ddr5_gib);
    }
}

// ============================================================================
// Test 12 (R12-1 Opus 5.6): KL-Rebalanced L1 Preset & Per-Band Max-Min Bridge
// ============================================================================
static void test_opus7_layer_adaptive_and_band_pruner() {
    std::printf("--- R12-1 Opus 5.6: kLayerAdaptiveRowBytesOpus7 & per-band Max-Min ---\n");
    constexpr uint64_t k8M = 8ULL * 1024ULL * 1024ULL;
    const rt8m::EightMRuntimePipeline pipe;

    const auto legacy = pipe.layer_adaptive_budget_report(k8M);
    const auto opus7  = pipe.layer_adaptive_budget_report_opus7(k8M);
    CHECK(legacy.valid && legacy.layer_row_bytes == rt8m::kLayerAdaptiveRowBytes,
          "legacy kLayerAdaptiveRowBytes untouched");
    CHECK(opus7.valid && opus7.layer_row_bytes == rt8m::kLayerAdaptiveRowBytesOpus7,
          "opus7 preset matches kLayerAdaptiveRowBytesOpus7");
    CHECK(opus7.layer_row_bytes[1] == 180u && opus7.layer_row_bytes[1] > legacy.layer_row_bytes[1],
          "opus7 boosts L1 allocation (172 -> 180 B)");
    CHECK(opus7.mean_row_bytes == 169.0 && opus7.pageable_ddr5_gib == 10.5625,
          "opus7 iso-budget mean == 169.00 B/tok/L (10.5625 GiB @ 8M)");
    CHECK(opus7.all_safe && opus7.total_vram_extra_mib == legacy.total_vram_extra_mib,
          "opus7 all_safe with identical VRAM envelope");

    // Verify per-band 4-band radii routed through Feasible Band Max-Min stay 0-FN and tighter
    // than collapsing r_b4 into scalar r_bound on anisotropic band residuals.
    using B4 = accel::SplitOrvqCertPruner::SpectralBand4Layout;
    std::mt19937 rng(0x0907B400u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> wd(-2.0f, 2.0f);
    size_t fn = 0ULL, tighter = 0ULL;
    for (int t = 0; t < 2000; ++t) {
        std::array<float, 128> k_hat{}, k_res{}, k_true{};
        for (size_t i = 0; i < 128; ++i) {
            k_hat[i] = nd(rng) * 0.2f;
            const float sc = (i < 3) ? 0.6f : (i < 12 ? 0.15f : (i < 40 ? 0.04f : 0.005f));
            k_res[i] = nd(rng) * sc;
            k_true[i] = k_hat[i] + k_res[i];
        }
        const auto r_b4 = B4::compute_band_residual_norms(k_res, true);
        double r_sq = 0.0;
        for (size_t b = 0; b < 4; ++b) r_sq += static_cast<double>(r_b4[b]) * static_cast<double>(r_b4[b]);
        const float r_scalar = std::nextafter(static_cast<float>(std::sqrt(r_sq)),
                                              std::numeric_limits<float>::infinity());
        float q_raw[4][128]{}, q_norm[4]{}, w_raw[4]{}, d_hat[4]{};
        double s_true = 0.0;
        for (size_t h = 0; h < 4; ++h) {
            w_raw[h] = wd(rng);
            double q2 = 0.0, dh = 0.0, dt = 0.0;
            for (size_t i = 0; i < 128; ++i) {
                q_raw[h][i] = nd(rng) * 0.15f;
                q2 += static_cast<double>(q_raw[h][i]) * static_cast<double>(q_raw[h][i]);
                dh += static_cast<double>(q_raw[h][i]) * static_cast<double>(k_hat[i]);
                dt += static_cast<double>(q_raw[h][i]) * static_cast<double>(k_true[i]);
            }
            q_norm[h] = std::nextafter(static_cast<float>(std::sqrt(q2)),
                                       std::numeric_limits<float>::infinity());
            d_hat[h] = static_cast<float>(dh);
            s_true += static_cast<double>(w_raw[h]) * std::max(0.0, dt);
        }
        const float khat_n = std::nextafter(static_cast<float>(std::sqrt([&] {
            double s = 0.0; for (float x : k_hat) s += static_cast<double>(x) * x; return s;
        }())), std::numeric_limits<float>::infinity());
        const double ub_band = accel::SplitOrvqCertPruner::signed_relu_joint_band_upper_bound_feasible<4>(
            d_hat, q_norm, w_raw, r_b4, B4::kBandBounds, q_raw, khat_n);
        const double ub_scalar = accel::SplitOrvqCertPruner::signed_relu_joint_upper_bound_feasible(
            d_hat, q_norm, w_raw, r_scalar, q_raw, khat_n);
        if (ub_band < s_true) ++fn;
        if (ub_band < ub_scalar) ++tighter;
    }
    CHECK(fn == 0ULL, "per-band Feasible Max-Min 0 FN");
    CHECK(tighter > 500ULL, "per-band Feasible Max-Min strictly tighter than scalar r_bound");
    std::printf("  opus7 L1=%u B (mean=%.2f B), per-band Max-Min FN=%zu, tighter_vs_scalar=%zu/2000\n",
                opus7.layer_row_bytes[1], opus7.mean_row_bytes, fn, tighter);
}

// ============================================================================
// Test 13 (R13-2 Alt E2): Multiplicity-Weighted NoPE KV Deduplication (+ln(mult))
// ============================================================================
static void test_nope_multiplicity_dedup() {
    std::printf("--- R13-2 Alt E2: multiplicity-weighted NoPE dedup (+ln(mult)) ---\n");
    using Pipe = rt8m::EightMRuntimePipeline;

    rt8m::EightMRuntimeConfig cfg{};
    cfg.num_dsa_layers      = 2;
    cfg.max_seq_tokens      = 512ULL;
    cfg.chunk_tokens        = 64ULL;
    cfg.hot_slots_per_layer = 256ULL;
    cfg.max_verify_rows     = 2ULL;
    cfg.max_topk_per_row    = 64ULL;
    cfg.half_buffer_bytes   = 1ULL << 20;

    Pipe pipe;
    CHECK(pipe.init(cfg), "NoPE dedup pipeline init");

    // Build 16 unique tokens with exact duplicate chunks:
    //   slot 0..3 repeated 8x (mult=8), slot 4..7 repeated 3x (mult=3), slot 8..15 unique (mult=1)
    //   total live tokens = 4*8 + 4*3 + 8*1 = 52 -> 16 unique slots!
    std::array<std::vector<std::array<float, eden::kHeadDim>>, 2> uniq_k, uniq_v;
    for (int l = 0; l < 2; ++l) {
        uniq_k[l].resize(16);
        uniq_v[l].resize(16);
        for (uint32_t u = 0u; u < 16u; ++u) {
            fill_deterministic_kv(u * 13u + static_cast<uint32_t>(l) * 101u,
                                  uniq_k[l][u].data(), uniq_v[l][u].data());
        }
    }

    std::vector<uint32_t> expected_mult = {8, 8, 8, 8, 3, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1};
    std::vector<uint32_t> seq_pattern;
    for (uint32_t u = 0u; u < 16u; ++u) {
        for (uint32_t c = 0u; c < expected_mult[u]; ++c) {
            seq_pattern.push_back(u);
        }
    }
    const uint32_t total_toks = static_cast<uint32_t>(seq_pattern.size());
    CHECK(total_toks == 52u, "pattern has 52 total tokens (16 unique)");

    // Prefill exact rows (duplicates copy the exact same K/V).
    for (uint32_t t = 0u; t < total_toks; ++t) {
        const uint32_t u = seq_pattern[t];
        for (int l = 0; l < 2; ++l) {
            CHECK(pipe.prefill_append_token(l, t, uniq_k[l][u].data(), uniq_v[l][u].data()),
                  "prefill duplicate token");
        }
    }

    // Warm some duplicate & canonical tokens into Hot-KV LRU to verify no collision wipe.
    {
        std::vector<std::vector<uint32_t>> req(1);
        for (uint32_t t = 0u; t < total_toks; ++t) req[0].push_back(t);
        rt8m::WavePlanResult wp{};
        CHECK(pipe.plan_decode_wave(0, 1u, total_toks, QueryVec{}, WeightVec{}, req, wp,
                                    -std::numeric_limits<float>::infinity(), 0u),
              "warm all 52 tokens into Hot-KV");
    }

    // Snapshot FP64 unpacked K/V for exact full attention reference (before dedup).
    std::vector<std::vector<double>> ref_k(total_toks, std::vector<double>(eden::kHeadDim));
    std::vector<std::vector<double>> ref_v(total_toks, std::vector<double>(eden::kHeadDim));
    for (uint32_t t = 0u; t < total_toks; ++t) {
        std::array<float, eden::kHeadDim> kf{}, vf{};
        CHECK(pipe.read_and_unpack_kv(0, t, kf.data(), vf.data()), "read ref KV before dedup");
        for (size_t d = 0; d < eden::kHeadDim; ++d) {
            ref_k[t][d] = kf[d];
            ref_v[t][d] = vf[d];
        }
    }

    // Execute R13-2 Alt E2 multiplicity-weighted NoPE dedup.
    const auto ds = pipe.dedup_live_kv_nope_weighted();
    CHECK(ds.ok, "dedup_live_kv_nope_weighted succeeded");
    CHECK(ds.live_tokens == 52u && ds.unique_slots == 16u && ds.duplicates_merged == 36u,
          "52 live -> 16 unique slots (36 duplicates merged)");
    CHECK(ds.reprefill_tokens == 0ULL, "0 re-prefill tokens");
    CHECK(ds.bytes_saved == 36ULL * 2ULL * cfg.row_bytes, "exact bytes saved accounted");
    CHECK(ds.multiplicities == expected_mult, "exact per-slot multiplicities preserved");
    CHECK(pipe.active_seq_len(0) == 16ULL && pipe.active_seq_len(1) == 16ULL,
          "both layers compacted to 16 unique slots");
    CHECK(pipe.tracker().validate_invariants(0) && pipe.tracker().validate_invariants(1),
          "HotKvLruTracker invariants hold after dedup canonical remap");

    for (uint32_t u = 0u; u < 16u; ++u) {
        const double expected_bias = (expected_mult[u] <= 1u)
            ? 0.0
            : std::log(static_cast<double>(expected_mult[u]));
        CHECK(std::fabs(ds.logit_biases[u] - expected_bias) == 0.0, "exact +ln(mult) logit bias");
        CHECK(pipe.nope_slot_multiplicity(u) == expected_mult[u], "pipeline multiplicity accessor");
        CHECK(pipe.nope_slot_logit_bias(u) == expected_bias, "pipeline logit bias accessor");
    }

    // Read deduped K/V and compare FP64 softmax attention:
    //   ref (52 tokens, bias=0) vs weighted (16 slots, +ln(mult)) vs unweighted (16 slots, bias=0).
    std::vector<std::vector<double>> ded_k(16, std::vector<double>(eden::kHeadDim));
    std::vector<std::vector<double>> ded_v(16, std::vector<double>(eden::kHeadDim));
    for (uint32_t u = 0u; u < 16u; ++u) {
        std::array<float, eden::kHeadDim> kf{}, vf{};
        CHECK(pipe.read_and_unpack_kv(0, u, kf.data(), vf.data()), "read deduped KV");
        for (size_t d = 0; d < eden::kHeadDim; ++d) {
            ded_k[u][d] = kf[d];
            ded_v[u][d] = vf[d];
        }
    }

    std::vector<double> q(eden::kHeadDim);
    for (size_t d = 0; d < eden::kHeadDim; ++d) {
        q[d] = 0.25 * std::sin(static_cast<double>(d) * 0.37);
    }
    std::vector<double> out_ref, out_weighted, out_unweighted;
    Pipe::multiplicity_weighted_softmax_attention(q, ref_k, ref_v, {}, out_ref);
    Pipe::multiplicity_weighted_softmax_attention(q, ded_k, ded_v, ds.logit_biases, out_weighted);
    Pipe::multiplicity_weighted_softmax_attention(q, ded_k, ded_v, {}, out_unweighted);

    double err_weighted = 0.0, err_unweighted = 0.0;
    for (size_t d = 0; d < eden::kHeadDim; ++d) {
        err_weighted   = std::max(err_weighted,   std::fabs(out_weighted[d]   - out_ref[d]));
        err_unweighted = std::max(err_unweighted, std::fabs(out_unweighted[d] - out_ref[d]));
    }
    std::printf("  52->16 slots (bytes_saved=%zu): weighted_err=%.3e (<1e-15), unweighted_err=%.4f\n",
                ds.bytes_saved, err_weighted, err_unweighted);
    CHECK(err_weighted < 1e-15, "multiplicity-weighted NoPE dedup attention error < 1e-15");
    CHECK(err_unweighted > 0.05, "unweighted dedup has large attention error");

    // Idempotent second call preserves multiplicities and logit biases.
    const auto ds2 = pipe.dedup_live_kv_nope_weighted();
    CHECK(ds2.ok && ds2.unique_slots == 16u && ds2.duplicates_merged == 0u &&
              ds2.multiplicities == expected_mult && ds2.logit_biases == ds.logit_biases,
          "second dedup is idempotent and preserves multiplicities/biases");
}

int main() {
    test_8m_budget_report();
    test_budget_240b_and_prefill_waves();
    test_layer_adaptive_budget_report();
    test_certified_topk_pruning_mixed_sign();
    test_causal_prefill_screen();
    test_hot_kv_range_invalidation();
    test_nope_physical_kv_compaction();
    test_sparse_hole_compaction_zero_fill();
    test_8m_budget_closure_and_causal_index_guard();
    test_opus7_layer_adaptive_and_band_pruner();
    test_nope_multiplicity_dedup();
    std::printf("\nSUMMARY: %d passed, %d failed\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
