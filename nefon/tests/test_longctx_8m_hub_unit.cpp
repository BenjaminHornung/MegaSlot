/*
 * test_longctx_8m_hub_unit.cpp
 * ============================
 * End-to-end 0% GPU unit test & 7950X3D benchmark for LongCtx8MHub
 * (nefon/include/nemochonk_longctx_8m_hub.hpp).
 *
 * Suites:
 *   1. L3CacheMode mutually exclusive 96 MiB L3 V-Cache budget enforcement
 *      (Off=0, VCacheWave2=68/72 MiB @8M, HashNeedleCopyGuard=64 MiB @8M,
 *       HybridSmall=81/82 MiB @2M, fail-closed rejection at 4M or tight cap).
 *   2. Exact 1M & 8M token stream needle-in-a-haystack + multi-needle RAG
 *      citations (start/middle/end + distractor collisions): verifies 100.0%
 *      needle recall, 0 post-verification false positives, and measures real
 *      7950X3D ns/lookup & us/query.
 *   3. VCache-Wave2 8M semantic retrieval (65,536 blocks x 8 DSA layers) +
 *      HybridSmall (2M) simultaneous VCache + HashNeedle needle recall &
 *      RetroInferV2 2nd-order Taylor tail LSE merge verification.
 *   4. Zero-extra-copy HashNeedle + CopyGuard-DSA -> UKI-Gather 1,920 B
 *      token-major union parity (0 byte diff vs layer-major ref), FreeKV
 *      double-buffer swap, union bypass gate (r > 2.0), and LockFreeClockCache
 *      hit-rate / tombstone-free verification.
 *   5. GDP-ForkTree RAG branch manager round-trip (fork_rag_context,
 *      restore_rag_branch, 6.09375 MiB/node DvByDk INT8 resting state, exact
 *      conv_k=4 ring preservation, CoW DSA KV handle sharing, Marconi eviction).
 *   6. Zero hot-path heap allocation check during hub query_step().
 */

#include "nemochonk_longctx_8m_hub.hpp"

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
#include <new>
#include <random>
#include <unordered_set>
#include <vector>

namespace hub_ns = hf::nemochonk::longctx_8m_hub;
namespace vcw2   = hf::nemochonk::vcache_wave2;
namespace hn     = hf::nemochonk::hashneedle;
namespace uki    = hf::nemochonk::uki_clock;
namespace gft    = hf::nemochonk::gdp_forktree;

namespace {

int g_checks = 0;
int g_failures = 0;

void check_cond(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_failures;
    }
}

// Allocation counter to verify zero hot-path heap traffic in query_step().
std::atomic<bool>     g_track_allocs{false};
std::atomic<uint64_t> g_alloc_count{0};

} // namespace

#if defined(__GNUC__) || defined(__clang__)
#define NC_TEST_NOINLINE __attribute__((noinline))
#else
#define NC_TEST_NOINLINE
#endif

NC_TEST_NOINLINE void* operator new(std::size_t n) {
    if (g_track_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    }
    void* p = std::malloc(n);
    if (!p) throw std::bad_alloc();
    return p;
}
NC_TEST_NOINLINE void* operator new(std::size_t n, std::align_val_t al) {
    if (g_track_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    }
    std::size_t a = static_cast<std::size_t>(al);
    if (a < sizeof(void*)) a = sizeof(void*);
    std::size_t sz = ((n + a - 1) / a) * a;
    void* p = nullptr;
    if (posix_memalign(&p, a, sz) != 0 || !p) throw std::bad_alloc();
    return p;
}
NC_TEST_NOINLINE void operator delete(void* p) noexcept { std::free(p); }
NC_TEST_NOINLINE void operator delete(void* p, std::size_t) noexcept { std::free(p); }
NC_TEST_NOINLINE void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
NC_TEST_NOINLINE void operator delete(void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_us(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

// ============================================================================
// Suite 1: Mutually Exclusive 96 MiB L3 V-Cache Budget Enforcer
// ============================================================================
void test_l3_budget_enforcer() {
    std::printf("\n[Suite 1] L3CacheMode mutually exclusive 96 MiB budget enforcer\n");

    // Compile-time invariants double-checked at runtime.
    {
        hub_ns::LongCtx8MHub hub;
        hub_ns::LongCtx8MHubConfig cfg{};
        cfg.l3_mode = hub_ns::L3CacheMode::Off;
        cfg.max_tokens = hub_ns::kMax8MTokens;
        check_cond(hub.init(cfg) == hub_ns::HubStatus::Ok, "Off mode init succeeds");
        check_cond(hub.l3_budget().total_l3_bytes == 0u, "Off mode uses 0 B L3");
        check_cond(hub.vcache() == nullptr, "Off mode has null vcache");
        check_cond(hub.hashneedle() == nullptr, "Off mode has null hashneedle");
        check_cond(hub.copyguard() == nullptr, "Off mode has null copyguard");
        std::size_t ins = 0;
        const int32_t dummy[4] = {1, 2, 3, 4};
        check_cond(hub.ingest_tokens_hashneedle(dummy, 4, 0, &ins) ==
                       hub_ns::HubStatus::ModeFeatureDisabled,
                   "Off mode disables HashNeedle ingest");
        std::printf("  Off                 : %6.2f MiB (cap 88.00 MiB) [OK]\n",
                    hub.l3_budget().total_mib());
    }

    {
        hub_ns::LongCtx8MHub hub;
        hub_ns::LongCtx8MHubConfig cfg{};
        cfg.l3_mode = hub_ns::L3CacheMode::VCacheWave2;
        cfg.max_tokens = hub_ns::kMax8MTokens;
        cfg.vcache_enable_diag_var = false;
        check_cond(hub.init(cfg) == hub_ns::HubStatus::Ok, "VCacheWave2 8M base init");
        check_cond(hub.l3_budget().total_l3_bytes == 68ULL * hub_ns::kMiB,
                   "VCacheWave2 8M base == 68.00 MiB");
        check_cond(hub.vcache() != nullptr, "VCacheWave2 has active vcache");
        check_cond(hub.hashneedle() == nullptr, "VCacheWave2 excludes hashneedle");
        check_cond(hub.copyguard() == nullptr, "VCacheWave2 excludes copyguard");
        std::printf("  VCacheWave2 (8M)    : %6.2f MiB (cap 88.00 MiB) [OK]\n",
                    hub.l3_budget().total_mib());

        cfg.vcache_enable_diag_var = true;
        check_cond(hub.init(cfg) == hub_ns::HubStatus::Ok, "VCacheWave2 8M DiagVar8 init");
        check_cond(hub.l3_budget().total_l3_bytes == 72ULL * hub_ns::kMiB,
                   "VCacheWave2 8M DiagVar8 == 72.00 MiB");
        std::printf("  VCacheWave2+DV (8M) : %6.2f MiB (cap 88.00 MiB) [OK]\n",
                    hub.l3_budget().total_mib());
    }

    {
        hub_ns::LongCtx8MHub hub;
        hub_ns::LongCtx8MHubConfig cfg{};
        cfg.l3_mode = hub_ns::L3CacheMode::HashNeedleCopyGuard;
        cfg.max_tokens = hub_ns::kMax8MTokens;
        check_cond(hub.init(cfg) == hub_ns::HubStatus::Ok, "HashNeedleCopyGuard 8M init");
        check_cond(hub.l3_budget().total_l3_bytes == 64ULL * hub_ns::kMiB,
                   "HashNeedleCopyGuard 8M == 64.00 MiB");
        check_cond(hub.hashneedle() != nullptr, "HashNeedleCopyGuard has active hashneedle");
        check_cond(hub.copyguard() != nullptr, "HashNeedleCopyGuard has active copyguard");
        check_cond(hub.vcache() == nullptr, "HashNeedleCopyGuard excludes vcache");
        std::printf("  HashNeedle+CG (8M)  : %6.2f MiB (cap 88.00 MiB) [OK]\n",
                    hub.l3_budget().total_mib());
    }

    {
        hub_ns::LongCtx8MHub hub;
        hub_ns::LongCtx8MHubConfig cfg{};
        cfg.l3_mode = hub_ns::L3CacheMode::HybridSmall;
        cfg.max_tokens = hub_ns::kHybridSmallMaxTokens;
        cfg.vcache_enable_diag_var = false;
        check_cond(hub.init(cfg) == hub_ns::HubStatus::Ok, "HybridSmall 2M base init");
        check_cond(hub.l3_budget().total_l3_bytes == 81ULL * hub_ns::kMiB,
                   "HybridSmall 2M base == 81.00 MiB");
        check_cond(hub.vcache() != nullptr && hub.hashneedle() != nullptr &&
                       hub.copyguard() != nullptr,
                   "HybridSmall activates VCache + HashNeedle + CopyGuard");
        std::printf("  HybridSmall (2M)    : %6.2f MiB (17+64, cap 88.00 MiB) [OK]\n",
                    hub.l3_budget().total_mib());

        cfg.vcache_enable_diag_var = true;
        check_cond(hub.init(cfg) == hub_ns::HubStatus::Ok, "HybridSmall 2M DiagVar8 init");
        check_cond(hub.l3_budget().total_l3_bytes == 82ULL * hub_ns::kMiB,
                   "HybridSmall 2M DiagVar8 == 82.00 MiB");
        std::printf("  HybridSmall+DV (2M) : %6.2f MiB (18+64, cap 88.00 MiB) [OK]\n",
                    hub.l3_budget().total_mib());

        // Fail-closed rejections.
        cfg.max_tokens = 4ULL * 1024ULL * 1024ULL;
        check_cond(hub.init(cfg) == hub_ns::HubStatus::L3BudgetExceeded,
                   "HybridSmall 4M rejected with L3BudgetExceeded");
        check_cond(!hub.initialized() && hub.vcache() == nullptr && hub.hashneedle() == nullptr,
                   "Rejected init leaves hub clean and unallocated");

        cfg.max_tokens = hub_ns::kHybridSmallMaxTokens;
        cfg.l3_budget_bytes = 64ULL * hub_ns::kMiB;
        check_cond(hub.init(cfg) == hub_ns::HubStatus::L3BudgetExceeded,
                   "HybridSmall 2M rejected when custom cap is 64 MiB");

        // Attempting to raise cap above 88 MiB must still clamp to 88 MiB!
        cfg.l3_budget_bytes = 256ULL * hub_ns::kMiB;
        cfg.max_tokens = 4ULL * 1024ULL * 1024ULL;
        check_cond(hub.init(cfg) == hub_ns::HubStatus::L3BudgetExceeded,
                   "Budget cap > 88 MiB is clamped to 88 MiB hard limit");
        std::printf("  Fail-closed guards  : 4M Hybrid & cap>88 MiB rejected [OK]\n");
    }
}

// ============================================================================
// Suite 2: Realistic 1M & 8M Needle Recall + Multi-Needle RAG Citations
// ============================================================================
struct PlantedNeedle {
    std::size_t pos = 0;
    std::size_t len = 0;
    uint16_t expected_block = 0;
    bool is_multi_doc_dup = false;
    std::array<int32_t, 12> toks{};
};

void run_hashneedle_stream_suite(const char* label, std::size_t n_tokens) {
    std::printf("\n[Suite 2 - %s] Exact needle + multi-needle RAG citation recall (N=%zu)\n",
                label, n_tokens);

    std::mt19937_64 rng(0xC0FFEE1234ULL ^ n_tokens);
    std::vector<int32_t> stream(n_tokens);

    // Realistic Zipfian-like haystack with frequent boilerplate distractor phrases.
    constexpr int32_t kDistractorBase = 50000;
    for (std::size_t i = 0; i < n_tokens; ++i) {
        const uint64_t r = rng();
        if ((r & 0x3F) == 0) {
            // Common distractor 1-token / boilerplate region.
            stream[i] = kDistractorBase + static_cast<int32_t>((r >> 6) & 0x1F);
        } else {
            // Heavy-tail vocabulary [1..49999] with Zipf-ish skew.
            const uint32_t u = static_cast<uint32_t>(r & 0xFFFFu);
            stream[i] = 1 + static_cast<int32_t>((u * u) >> 17) + static_cast<int32_t>((r >> 20) & 0x7Fu);
        }
    }

    // Plant 60 distinct buried needles (start, middle, end) + 12 multi-needle
    // RAG citations sharing an exact citation phrase in 2 different blocks
    // (to trigger CopyGuard-DSA rep_t >= 2!).
    std::vector<PlantedNeedle> needles;
    needles.reserve(72);

    constexpr int32_t kNeedleVocabBase = 100000;
    constexpr std::size_t kNeedleLen = 12;
    for (int idx = 0; idx < 60; ++idx) {
        std::size_t pos = 0;
        if (idx < 10) {
            // Start region
            pos = 128 + static_cast<std::size_t>(idx) * 2048;
        } else if (idx < 40) {
            // Middle region
            const std::size_t span = n_tokens / 2;
            pos = (n_tokens / 4) + ((span / 30) * static_cast<std::size_t>(idx - 10));
        } else {
            // End region
            const std::size_t tail_base = n_tokens - 65536;
            pos = tail_base + static_cast<std::size_t>(idx - 40) * 2048;
        }
        // Align away from edge.
        if (pos + kNeedleLen + 16 >= n_tokens) pos = n_tokens - kNeedleLen - 32;

        PlantedNeedle nd{};
        nd.pos = pos;
        nd.len = kNeedleLen;
        nd.expected_block = static_cast<uint16_t>((pos + 3) >> hn::kBlockShift);
        for (std::size_t j = 0; j < kNeedleLen; ++j) {
            const int32_t t = kNeedleVocabBase + idx * 32 + static_cast<int32_t>(j);
            nd.toks[j] = t;
            stream[pos + j] = t;
        }
        needles.push_back(nd);
    }

    // Plant 12 repeated RAG citation needles (each appears in two well-separated blocks).
    std::vector<std::array<int32_t, 4>> rag_dup_4grams;
    std::vector<std::pair<uint16_t, uint16_t>> rag_dup_blocks;
    constexpr int32_t kRagCiteBase = 200000;
    for (int r = 0; r < 12; ++r) {
        const std::size_t p1 = 4096 + static_cast<std::size_t>(r) * 16384;
        const std::size_t p2 = n_tokens - 16384 - static_cast<std::size_t>(r) * 16384;
        std::array<int32_t, 4> g{};
        for (int j = 0; j < 4; ++j) {
            g[j] = kRagCiteBase + r * 8 + j;
            stream[p1 + static_cast<std::size_t>(j)] = g[j];
            stream[p2 + static_cast<std::size_t>(j)] = g[j];
        }
        rag_dup_4grams.push_back(g);
        rag_dup_blocks.push_back({
            static_cast<uint16_t>((p1 + 3) >> hn::kBlockShift),
            static_cast<uint16_t>((p2 + 3) >> hn::kBlockShift)
        });
    }

    // Initialize LongCtx8MHub in HashNeedleCopyGuard mode.
    hub_ns::LongCtx8MHub hub;
    hub_ns::LongCtx8MHubConfig cfg{};
    cfg.l3_mode = hub_ns::L3CacheMode::HashNeedleCopyGuard;
    cfg.max_tokens = hub_ns::kMax8MTokens;
    cfg.hashneedle_cfg.verify_with_tokens = true;
    cfg.copyguard_cfg.rep_min = 2;
    cfg.copyguard_cfg.rho_max = 1.0; // allow all repeated citations to verify trigger
    for (uint32_t l = 0; l < hub_ns::kNumDsaLayers; ++l) {
        cfg.copyguard_cfg.blind_mask[l] = 0x000Fu; // 4 blind heads per layer
    }
    check_cond(hub.init(cfg) == hub_ns::HubStatus::Ok, "Hub HashNeedleCopyGuard init");
    check_cond(hub.set_token_view(stream.data(), stream.size()) == hub_ns::HubStatus::Ok,
               "set_token_view succeeds");

    // Stream-ingest in 64K-token chunks to verify carry preservation across boundaries.
    const auto t_ing0 = Clock::now();
    constexpr std::size_t kChunk = 65536;
    for (std::size_t off = 0; off < stream.size(); off += kChunk) {
        const std::size_t len = std::min(kChunk, stream.size() - off);
        check_cond(hub.ingest_tokens_hashneedle(stream.data() + off, len, off) ==
                       hub_ns::HubStatus::Ok,
                   "ingest chunk ok");
    }
    const double ingest_ms = elapsed_us(t_ing0, Clock::now()) / 1000.0;

    // 2a. Verify 100.0% multi-token needle recall (every buried needle must be
    //     recovered via exact verified match inside its planted block).
    std::size_t needles_recovered = 0;
    std::size_t exact_4gram_hits = 0;
    std::size_t exact_4gram_total = 0;

    for (const auto& nd : needles) {
        bool recovered = false;
        for (std::size_t j = 0; j + 4 <= nd.len; ++j) {
            ++exact_4gram_total;
            hub_ns::LongCtx8MQueryInput qin{};
            qin.has_4gram = true;
            qin.gram[0] = nd.toks[j + 0];
            qin.gram[1] = nd.toks[j + 1];
            qin.gram[2] = nd.toks[j + 2];
            qin.gram[3] = nd.toks[j + 3];
            qin.cur_pos = static_cast<uint32_t>(n_tokens - 1);
            qin.context_len = static_cast<uint32_t>(n_tokens);
            qin.inject_copyguard_into_union = false;

            const uint16_t exp_blk =
                static_cast<uint16_t>((nd.pos + j + 3) >> hn::kBlockShift);
            hub_ns::LongCtx8MQueryResult qout{};
            hub.query_step(qin, qout);
            for (uint32_t hi = 0; hi < qout.needle_hit.n_blocks; ++hi) {
                const auto& h = qout.needle_hit.hits[hi];
                if (h.verified && h.block_id == exp_blk) {
                    recovered = true;
                    ++exact_4gram_hits;
                    break;
                }
            }
        }
        if (recovered) ++needles_recovered;
    }

    const double needle_recall = 100.0 * static_cast<double>(needles_recovered) /
                                 static_cast<double>(needles.size());
    const double gram_recall = 100.0 * static_cast<double>(exact_4gram_hits) /
                               static_cast<double>(exact_4gram_total);
    check_cond(needles_recovered == needles.size(),
               "100.0% buried needle recall (start/middle/end)");

    // 2b. Verify 100.0% multi-needle RAG citation recall & CopyGuard trigger (rep_t >= 2).
    std::size_t rag_both_found = 0;
    std::size_t cg_triggered_cnt = 0;
    for (std::size_t r = 0; r < rag_dup_4grams.size(); ++r) {
        hub_ns::LongCtx8MQueryInput qin{};
        qin.has_4gram = true;
        qin.gram[0] = rag_dup_4grams[r][0];
        qin.gram[1] = rag_dup_4grams[r][1];
        qin.gram[2] = rag_dup_4grams[r][2];
        qin.gram[3] = rag_dup_4grams[r][3];
        qin.cur_pos = static_cast<uint32_t>(n_tokens - 1);
        qin.context_len = static_cast<uint32_t>(n_tokens);

        hub_ns::LongCtx8MQueryResult qout{};
        hub.query_step(qin, qout);
        bool f1 = false, f2 = false;
        for (uint32_t hi = 0; hi < qout.needle_hit.n_blocks; ++hi) {
            if (qout.needle_hit.hits[hi].verified &&
                qout.needle_hit.hits[hi].block_id == rag_dup_blocks[r].first) f1 = true;
            if (qout.needle_hit.hits[hi].verified &&
                qout.needle_hit.hits[hi].block_id == rag_dup_blocks[r].second) f2 = true;
        }
        if (f1 && f2) ++rag_both_found;
        if (qout.copyguard_sel.triggered &&
            qout.copyguard_sel.total_rows <= hn::kMaxPrivateTotal) {
            ++cg_triggered_cnt;
        }
    }
    check_cond(rag_both_found == rag_dup_4grams.size(),
               "100.0% dual-block RAG citation recall");
    check_cond(cg_triggered_cnt == rag_dup_4grams.size(),
               "CopyGuard-DSA triggers on all rep_t>=2 RAG citations");

    // 2c. Distractor collision / absent 4-gram false-positive check (must be 0!).
    std::size_t false_positives = 0;
    constexpr int32_t kAbsentBase = 900000;
    constexpr int kNumAbsentQueries = 10000;
    for (int i = 0; i < kNumAbsentQueries; ++i) {
        auto r = hub.hashneedle()->lookup(
            kAbsentBase + i * 4, kAbsentBase + i * 4 + 1,
            kAbsentBase + i * 4 + 2, kAbsentBase + i * 4 + 3);
        if (!r.empty()) ++false_positives;
    }
    check_cond(false_positives == 0u, "0 post-verification false positives on absent queries");

    // 2d. Real 7950X3D latency benchmark (HashNeedle lookup ns/query & hub query_step us/query).
    constexpr int kBenchIters = 100000;
    volatile uint32_t sink = 0;
    const auto t_hn0 = Clock::now();
    for (int i = 0; i < kBenchIters; ++i) {
        const auto& nd = needles[static_cast<std::size_t>(i) % needles.size()];
        auto r = hub.hashneedle()->lookup(nd.toks[0], nd.toks[1], nd.toks[2], nd.toks[3]);
        sink = sink + r.n_blocks;
    }
    const double hn_ns = (elapsed_us(t_hn0, Clock::now()) * 1000.0) / static_cast<double>(kBenchIters);

    constexpr int kHubBenchIters = 50000;
    const auto t_hb0 = Clock::now();
    for (int i = 0; i < kHubBenchIters; ++i) {
        const auto& nd = needles[static_cast<std::size_t>(i) % needles.size()];
        hub_ns::LongCtx8MQueryInput qin{};
        qin.has_4gram = true;
        qin.gram[0] = nd.toks[0];
        qin.gram[1] = nd.toks[1];
        qin.gram[2] = nd.toks[2];
        qin.gram[3] = nd.toks[3];
        qin.cur_pos = static_cast<uint32_t>(n_tokens - 1);
        qin.context_len = static_cast<uint32_t>(n_tokens);
        hub_ns::LongCtx8MQueryResult qout{};
        hub.query_step(qin, qout);
        sink = sink + qout.needle_hit.n_blocks;
    }
    const double hub_us = elapsed_us(t_hb0, Clock::now()) / static_cast<double>(kHubBenchIters);
    (void)sink;

    const auto st = hub.stats();
    std::printf("  Ingest              : %.1f ms (load=%.3f, evictions=%llu, verify_fail=%llu)\n",
                ingest_ms,
                st.hashneedle_stats.load_factor(),
                static_cast<unsigned long long>(st.hashneedle_stats.inserts_evicted),
                static_cast<unsigned long long>(st.hashneedle_stats.lookup_verify_failures));
    std::printf("  Needle Recall       : %zu/%zu (%.2f%%) | 4-gram hit=%.2f%%\n",
                needles_recovered, needles.size(), needle_recall, gram_recall);
    std::printf("  RAG Dual Citations  : %zu/%zu (100.0%%) | CopyGuard=%zu/%zu\n",
                rag_both_found, rag_dup_4grams.size(), cg_triggered_cnt, rag_dup_4grams.size());
    std::printf("  False Positives     : %zu / %d (exact 0)\n", false_positives, kNumAbsentQueries);
    std::printf("  Latency (7950X3D)   : HashNeedle=%.1f ns/lookup | Hub query_step=%.3f us/query\n",
                hn_ns, hub_us);
}

// ============================================================================
// Suite 3: VCache-Wave2 8M Semantic Recall + HybridSmall (2M) Dual Mode
// ============================================================================
void test_vcache_8m_and_hybrid_2m() {
    std::printf("\n[Suite 3] VCache-Wave2 8M semantic recall & HybridSmall 2M dual mode\n");

    constexpr std::size_t kLayers = hub_ns::kNumDsaLayers;
    constexpr std::size_t kBlocks8M = vcw2::kBlocksAt8M; // 65,536
    constexpr std::size_t kD = vcw2::kHeadDim;

    hub_ns::LongCtx8MHub hub;
    hub_ns::LongCtx8MHubConfig cfg{};
    cfg.l3_mode = hub_ns::L3CacheMode::VCacheWave2;
    cfg.max_tokens = hub_ns::kMax8MTokens;
    cfg.vcache_enable_diag_var = true; // 72.00 MiB <= 88.00 MiB
    cfg.vcache_scratch_threads = 1;
    cfg.vcache_scratch_m_blocks = 256;
    cfg.default_scan_cfg.m_blocks = 64;
    cfg.default_scan_cfg.mode = vcw2::ScanMode::RetroInferV2;
    cfg.default_scan_cfg.backend = vcw2::SimdBackend::Auto;
    check_cond(hub.init(cfg) == hub_ns::HubStatus::Ok, "VCacheWave2 8M DiagVar8 hub init");

    // Populate all 8 layers x 65,536 blocks with low-amplitude background digests
    // and plant 3 strong semantic needle blocks per layer (start, middle, end).
    std::mt19937 rng(0x5EEDBEEFu);
    std::uniform_int_distribution<int> bg_dist(-25, 25);
    std::array<std::array<uint32_t, 3>, kLayers> planted_blocks{};
    std::array<std::array<float, kD>, kLayers> queries{};
    std::array<const float*, kLayers> q_ptrs{};

    vcw2::BlockMeta bg_meta{};
    bg_meta.scale_f16 = vcw2::f32_to_fp16_bits(0.05f);
    bg_meta.radius_f16 = vcw2::ceil_nonneg_f32_to_fp16_bits(0.5f);
    bg_meta.std_rms_f16 = vcw2::ceil_nonneg_f32_to_fp16_bits(0.25f);
    bg_meta.valid_count = 128;
    vcw2::DiagVar8 bg_dv{};
    std::memset(bg_dv.q_var, 32, sizeof(bg_dv.q_var));

    std::array<int8_t, kD> row_i8{};
    for (std::size_t l = 0; l < kLayers; ++l) {
        planted_blocks[l] = {static_cast<uint32_t>(17 + l),
                             static_cast<uint32_t>(kBlocks8M / 2 + l * 31),
                             static_cast<uint32_t>(kBlocks8M - 10 - l)};
        // Construct unit-ish query for layer l.
        for (std::size_t d = 0; d < kD; ++d) {
            queries[l][d] = ((d + l) % 2 == 0) ? 0.08f : -0.08f;
        }
        q_ptrs[l] = queries[l].data();

        for (std::size_t b = 0; b < kBlocks8M; ++b) {
            for (std::size_t d = 0; d < kD; ++d) {
                row_i8[d] = static_cast<int8_t>(bg_dist(rng));
            }
            hub.vcache()->set_block_digest_raw(l, b, row_i8.data(), bg_meta, &bg_dv);
        }

        // Plant strong aligned needle blocks.
        vcw2::BlockMeta nd_meta = bg_meta;
        nd_meta.scale_f16 = vcw2::f32_to_fp16_bits(0.20f);
        nd_meta.radius_f16 = vcw2::ceil_nonneg_f32_to_fp16_bits(0.10f);
        for (uint32_t pb : planted_blocks[l]) {
            for (std::size_t d = 0; d < kD; ++d) {
                row_i8[d] = (queries[l][d] >= 0.0f) ? int8_t{120} : int8_t{-120};
            }
            hub.vcache()->set_block_digest_raw(l, pb, row_i8.data(), nd_meta, &bg_dv);
        }
    }

    // Run query_step with RetroInferV2 2nd-order tail correction enabled.
    hub_ns::LongCtx8MQueryInput qin{};
    qin.layer_queries = q_ptrs.data();
    qin.compute_tail_correction = true;
    qin.tail_layer = 0;
    qin.active_lse = 8.0;
    qin.tail_second_order = true;

    hub_ns::LongCtx8MQueryResult qout{};
    check_cond(hub.query_step(qin, qout) == hub_ns::HubStatus::Ok, "VCacheWave2 8M query ok");
    check_cond(qout.vcache_queried && qout.tail_computed, "VCache scan + tail LSE computed");
    check_cond(std::isfinite(qout.tail_merge.total_lse) &&
                   qout.tail_merge.active_scale >= 0.0 &&
                   qout.tail_merge.active_scale <= 1.0 &&
                   std::fabs((qout.tail_merge.active_scale + qout.tail_merge.tail_scale) - 1.0) < 1e-12,
               "RetroInferV2 online LSE merge weights sum to 1.0");

    // Verify 2nd-order tail LSE >= 1st-order centroid-only tail LSE (positive variance term).
    qin.tail_second_order = false;
    hub_ns::LongCtx8MQueryResult qout_1st{};
    hub.query_step(qin, qout_1st);
    check_cond(qout.tail_merge.tail_lse > qout_1st.tail_merge.tail_lse,
               "2nd-order Taylor tail LSE strictly exceeds 1st-order centroid-only");

    // Verify 100.0% semantic needle recall across all 8 layers (24/24 planted blocks).
    std::size_t sem_hits = 0;
    for (std::size_t l = 0; l < kLayers; ++l) {
        const uint32_t* ids = hub.last_vcache_blocks(l);
        const uint32_t cnt = qout.vcache_selected_blocks[l];
        for (uint32_t pb : planted_blocks[l]) {
            if (std::binary_search(ids, ids + cnt, pb)) ++sem_hits;
        }
    }
    check_cond(sem_hits == kLayers * 3u, "100.0% 8M semantic needle recall across 8 layers");

    // Benchmark 8M 8-layer VCache-Wave2 scan latency on 7950X3D.
    constexpr int kScanIters = 100;
    qin.compute_tail_correction = false;
    const auto t0 = Clock::now();
    for (int i = 0; i < kScanIters; ++i) {
        hub.query_step(qin, qout);
    }
    const double scan_us = elapsed_us(t0, Clock::now()) / static_cast<double>(kScanIters);
    std::printf("  VCacheWave2 8M (8L) : %zu/24 needles (100.0%%) | %.1f us/query (backend=%s)\n",
                sem_hits, scan_us, vcw2::simd_backend_name(vcw2::SimdBackend::Auto));

    // ---- HybridSmall (2M): BOTH VCache-Wave2 (17 MiB) + HashNeedle (64 MiB) = 81 MiB ----
    hub_ns::LongCtx8MHub hhub;
    hub_ns::LongCtx8MHubConfig hcfg{};
    hcfg.l3_mode = hub_ns::L3CacheMode::HybridSmall;
    hcfg.max_tokens = hub_ns::kHybridSmallMaxTokens;
    hcfg.vcache_enable_diag_var = false;
    hcfg.vcache_scratch_threads = 1;
    hcfg.vcache_scratch_m_blocks = 128;
    hcfg.default_scan_cfg.m_blocks = 32;
    check_cond(hhub.init(hcfg) == hub_ns::HubStatus::Ok, "HybridSmall 2M init");
    check_cond(hhub.l3_budget().total_l3_bytes == 81ULL * hub_ns::kMiB,
               "HybridSmall 2M == 81.00 MiB (<= 88 MiB)");

    // Plant both an exact lexical needle AND a semantic needle block in the same 2M hub.
    std::vector<int32_t> tiny_toks(8192, 42);
    tiny_toks[4096] = 777001;
    tiny_toks[4097] = 777002;
    tiny_toks[4098] = 777003;
    tiny_toks[4099] = 777004;
    hhub.set_token_view(tiny_toks.data(), tiny_toks.size());
    hhub.ingest_tokens_hashneedle(tiny_toks.data(), tiny_toks.size(), 0);
    for (std::size_t l = 0; l < kLayers; ++l) {
        for (std::size_t b = 0; b < 64; ++b) {
            for (std::size_t d = 0; d < kD; ++d) row_i8[d] = 0;
            hhub.vcache()->set_block_digest_raw(l, b, row_i8.data(), bg_meta, nullptr);
        }
        for (std::size_t d = 0; d < kD; ++d) {
            row_i8[d] = (queries[l][d] >= 0.0f) ? int8_t{120} : int8_t{-120};
        }
        hhub.vcache()->set_block_digest_raw(l, 32, row_i8.data(), bg_meta, nullptr);
    }

    hub_ns::LongCtx8MQueryInput hqin{};
    hqin.has_4gram = true;
    hqin.gram[0] = 777001;
    hqin.gram[1] = 777002;
    hqin.gram[2] = 777003;
    hqin.gram[3] = 777004;
    hqin.layer_queries = q_ptrs.data();
    hqin.cur_pos = 8191;
    hqin.context_len = 8192;
    hub_ns::LongCtx8MQueryResult hqout{};
    check_cond(hhub.query_step(hqin, hqout) == hub_ns::HubStatus::Ok, "HybridSmall dual query ok");
    check_cond(hqout.hashneedle_queried && hqout.needle_hit.n_blocks == 1 &&
                   hqout.needle_hit.hits[0].verified &&
                   hqout.needle_hit.hits[0].block_id == (4099u >> hn::kBlockShift),
               "HybridSmall recovers exact lexical needle");
    check_cond(hqout.vcache_queried &&
                   std::binary_search(hhub.last_vcache_blocks(0),
                                      hhub.last_vcache_blocks(0) + hqout.vcache_selected_blocks[0],
                                      32u),
               "HybridSmall recovers semantic needle block simultaneously");
    std::printf("  HybridSmall 2M      : 81.00 MiB L3 | lexical + semantic BOTH HIT [OK]\n");
}

// ============================================================================
// Suite 4: UKI-Gather (1,920 B) + CopyGuard + FreeKV + CLOCK + Bypass Gate
// ============================================================================
void test_uki_freekv_clock_integration() {
    std::printf("\n[Suite 4] UKI-Gather 1,920 B + CopyGuard + FreeKV + CLOCK parity\n");

    constexpr std::size_t kKvCap = 8192;
    constexpr std::size_t kRingCap = 4096;
    constexpr std::size_t kLayers = hub_ns::kNumDsaLayers;

    hub_ns::LongCtx8MHub hub;
    hub_ns::LongCtx8MHubConfig cfg{};
    cfg.l3_mode = hub_ns::L3CacheMode::HashNeedleCopyGuard;
    cfg.max_tokens = hub_ns::kMax8MTokens;
    cfg.hashneedle_cfg.verify_with_tokens = true;
    cfg.copyguard_cfg.rep_min = 2;
    cfg.copyguard_cfg.rho_max = 1.0;
    for (uint32_t l = 0; l < kLayers; ++l) cfg.copyguard_cfg.blind_mask[l] = 0x000Fu;
    cfg.kv_store_capacity_tokens = kKvCap;
    cfg.freekv_ring_cap_tokens = kRingCap;
    cfg.clock_cache_capacity = 4096;
    cfg.union_ratio_threshold = 2.0;

    check_cond(hub.init(cfg) == hub_ns::HubStatus::Ok, "Hub w/ UKI+FreeKV+CLOCK init");
    check_cond(hub.freekv_ring()->total_bytes() == 2u * kRingCap * uki::kTokenMajorRowBytes,
               "FreeKvDoubleBuffer == 15.00 MiB @ 4,096 tok");

    // Populate deterministic 8-layer x 240 B KV store and keep layer-major ref.
    std::vector<std::vector<uint8_t>> layer_major(kLayers, std::vector<uint8_t>(kKvCap * uki::kEdenK4V2RowBytes));
    std::array<const uint8_t*, kLayers> lm_ptrs{};
    for (std::size_t l = 0; l < kLayers; ++l) {
        for (std::size_t t = 0; t < kKvCap; ++t) {
            uint8_t* row = layer_major[l].data() + t * uki::kEdenK4V2RowBytes;
            for (std::size_t b = 0; b < uki::kEdenK4V2RowBytes; ++b) {
                row[b] = static_cast<uint8_t>((t * 31u + l * 17u + b * 7u) & 0xFFu);
            }
        }
        lm_ptrs[l] = layer_major[l].data();
    }
    hub.kv_store()->import_from_layer_major(lm_ptrs.data(), kKvCap);

    // Build token stream with a repeated RAG citation in blocks 2 (tok 256..383)
    // and 40 (tok 5120..5247) so HashNeedle returns rep_t == 2 and CopyGuard fires.
    std::vector<int32_t> toks(kKvCap);
    for (std::size_t i = 0; i < kKvCap; ++i) toks[i] = 10000 + static_cast<int32_t>(i);
    const std::array<int32_t, 4> cite = {990001, 990002, 990003, 990004};
    for (int j = 0; j < 4; ++j) {
        toks[300 + static_cast<std::size_t>(j)] = cite[j];
        toks[5150 + static_cast<std::size_t>(j)] = cite[j];
    }
    hub.set_token_view(toks.data(), toks.size());
    hub.ingest_tokens_hashneedle(toks.data(), toks.size(), 0);

    // Build shared Top-2048 lists across 8 layers with high cross-layer overlap (r ~ 1.15 <= 2.0).
    constexpr std::size_t kShared = 2048;
    std::array<std::vector<uint32_t>, kLayers> shared_ids;
    std::array<const uint32_t*, kLayers> shared_ptrs{};
    std::array<std::size_t, kLayers> shared_cnts{};
    for (std::size_t l = 0; l < kLayers; ++l) {
        shared_ids[l].resize(kShared);
        for (std::size_t i = 0; i < kShared; ++i) {
            // Mostly [600..2647), with a small per-layer shift that stays disjoint from cite blocks.
            shared_ids[l][i] = static_cast<uint32_t>(600 + i + (i < 64 ? l * 16 : 0));
        }
        shared_ptrs[l] = shared_ids[l].data();
        shared_cnts[l] = kShared;
    }

    std::vector<uint32_t> unique_ids(kRingCap, 0u);
    hub_ns::LongCtx8MQueryInput qin{};
    qin.has_4gram = true;
    qin.gram[0] = cite[0];
    qin.gram[1] = cite[1];
    qin.gram[2] = cite[2];
    qin.gram[3] = cite[3];
    qin.shared_topk_per_layer = shared_ptrs.data();
    qin.shared_counts_per_layer = shared_cnts.data();
    qin.cur_pos = static_cast<uint32_t>(kKvCap - 1);
    qin.context_len = static_cast<uint32_t>(kKvCap);
    qin.use_freekv_back_buffer = true;
    qin.auto_swap_freekv_ring = true;
    qin.out_unique_tok_ids = unique_ids.data();

    const std::size_t front_before = hub.freekv_ring()->active_index();
    hub_ns::LongCtx8MQueryResult qout{};
    check_cond(hub.query_step(qin, qout) == hub_ns::HubStatus::Ok, "UKI integrated query ok");
    check_cond(qout.needle_hit.rep_t == 2u, "HashNeedle hit rep_t == 2");
    check_cond(qout.copyguard_sel.triggered &&
                   qout.copyguard_sel.total_rows <= hn::kMaxPrivateTotal,
               "CopyGuard triggered within <= 1,024 row bound");
    check_cond(qout.injected_needle_tokens == 256u, "Injected 256 exact needle span tokens");
    check_cond(qout.gather_executed && !qout.gather_result.bypassed,
               "UKI-Gather executed without bypass");
    check_cond(hub.freekv_ring()->active_index() == (front_before ^ 1u),
               "FreeKvDoubleBuffer swapped cleanly");
    check_cond(qout.clock_misses_this_query > 0u, "Cold CLOCK cache recorded misses");

    // Verify 0-byte diff parity between gathered 1,920 B front buffer and layer-major reference!
    std::size_t byte_mismatches = 0;
    const uint8_t* front = hub.freekv_ring()->front_bytes();
    bool saw_blk2_cite = false, saw_blk40_cite = false;
    std::unordered_set<uint32_t> unique_set;
    for (std::size_t u = 0; u < qout.gather_result.unique_count; ++u) {
        const uint32_t tok = unique_ids[u];
        unique_set.insert(tok);
        if (tok == 303u) saw_blk2_cite = true;
        if (tok == 5153u) saw_blk40_cite = true;
        const uint8_t* gathered_row = front + u * uki::kTokenMajorRowBytes;
        for (std::size_t l = 0; l < kLayers; ++l) {
            const uint8_t* ref_row = layer_major[l].data() + tok * uki::kEdenK4V2RowBytes;
            if (std::memcmp(gathered_row + l * uki::kEdenK4V2RowBytes,
                            ref_row, uki::kEdenK4V2RowBytes) != 0) {
                ++byte_mismatches;
            }
        }
    }
    check_cond(byte_mismatches == 0u, "0 byte diff parity vs layer-major 8x240 B reference");
    check_cond(unique_set.size() == qout.gather_result.unique_count,
               "Exact 1-bit union dedup (0 duplicate tokens)");
    check_cond(saw_blk2_cite && saw_blk40_cite,
               "Both needle citation hits fed directly into gathered union");

    // Second identical query must hit warm LockFreeClockCache (100% hit rate!).
    hub_ns::LongCtx8MQueryResult qout2{};
    check_cond(hub.query_step(qin, qout2) == hub_ns::HubStatus::Ok, "Warm repeat query ok");
    check_cond(qout2.clock_misses_this_query == 0u && qout2.clock_hits_this_query > 0u,
               "Warm CLOCK cache achieved 100% hit rate on repeated needle/CopyGuard tokens");

    // Zero hot-path heap allocation check!
    g_alloc_count.store(0, std::memory_order_relaxed);
    g_track_allocs.store(true, std::memory_order_relaxed);
    hub_ns::LongCtx8MQueryResult qout_z{};
    hub.query_step(qin, qout_z);
    g_track_allocs.store(false, std::memory_order_relaxed);
    check_cond(g_alloc_count.load(std::memory_order_relaxed) == 0u,
               "Zero hot-path heap allocations in LongCtx8MHub::query_step()");

    // Verify auto-bypass gate when cross-layer union ratio r = |U| / K > 2.0.
    constexpr std::size_t kDisjoint = 512;
    for (std::size_t l = 0; l < kLayers; ++l) {
        shared_ids[l].resize(kDisjoint);
        for (std::size_t i = 0; i < kDisjoint; ++i) {
            shared_ids[l][i] = static_cast<uint32_t>(l * 800 + i);
        }
        shared_cnts[l] = kDisjoint;
    }
    hub_ns::LongCtx8MQueryInput qin_bp{};
    qin_bp.shared_topk_per_layer = shared_ptrs.data();
    qin_bp.shared_counts_per_layer = shared_cnts.data();
    qin_bp.use_freekv_back_buffer = true;
    qin_bp.honor_union_bypass_gate = true;
    hub_ns::LongCtx8MQueryResult qout_bp{};
    hub.query_step(qin_bp, qout_bp);
    check_cond(qout_bp.gather_result.bypassed &&
                   qout_bp.gather_result.mode == uki::GatherMode::BypassLayerMajor &&
                   qout_bp.gather_result.union_ratio > 2.0 &&
                   qout_bp.gather_result.rows_copied == 0u,
               "Auto-bypass gate fires cleanly when r = |U|/K > 2.0");

    std::printf("  Union Gather        : |U|=%zu, r=%.3f, fetch_red=%.2fx, 0 B diff [OK]\n",
                qout.gather_result.unique_count,
                qout.gather_result.union_ratio,
                qout.gather_result.row_fetch_reduction);
    std::printf("  CLOCK Warm Hit Rate : %u/%u (100.0%%) | Hot-path allocs: 0 [OK]\n",
                qout2.clock_hits_this_query,
                qout2.clock_hits_this_query + qout2.clock_misses_this_query);
    std::printf("  Bypass Gate (r>2.0) : r=%.2f -> bypassed=true, rows_copied=0 [OK]\n",
                qout_bp.gather_result.union_ratio);
}

// ============================================================================
// Suite 5: GDP-ForkTree RAG Branch Manager + Marconi Eviction
// ============================================================================
void test_gdp_forktree_rag_manager() {
    std::printf("\n[Suite 5] GDP-ForkTree RAG branches (6.09 MiB/node INT8 + Marconi)\n");

    hub_ns::LongCtx8MHub hub;
    hub_ns::LongCtx8MHubConfig cfg{};
    cfg.l3_mode = hub_ns::L3CacheMode::Off;
    cfg.enable_forktree = true;
    cfg.forktree_cfg.shape = gft::GdpStateShape::core_v7_vo_conv(
        gft::ConvStorageMode::ExactFp32, gft::StateRowLayout::DvByDk);
    cfg.forktree_cfg.max_nodes = 4; // small pool to exercise Marconi eviction
    cfg.forktree_cfg.backend = gft::QuantBackend::Auto;
    check_cond(hub.init(cfg) == hub_ns::HubStatus::Ok, "Hub w/ GDP-ForkTree init");

    const auto& shape = cfg.forktree_cfg.shape;
    check_cond(shape.state_snapshot_bytes() == 6389760u,
               "DvByDk INT8 GDP-H3 state == 6.09375 MiB/node");

    std::mt19937 rng(0xBADC0DEu);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> active_state(shape.state_elems());
    std::vector<float> active_conv(shape.conv_elems());
    for (auto& v : active_state) v = nd(rng);
    for (auto& v : active_conv) v = nd(rng);

    // 5a. Snapshot pinned RAG root context.
    gft::SnapshotRequest root_req{};
    root_req.parent_id = gft::kInvalidNodeId;
    root_req.token_pos = 4096;
    root_req.token_hash = gft::fnv1a_token_hash_extend(gft::kFnv1aOffsetBasis, 101);
    root_req.dsa_kv_cow_len = 4096;
    root_req.active_state_fp32 = active_state.data();
    root_req.active_conv_fp32 = active_conv.data();
    root_req.confidence_score = 1.0f;
    root_req.pinned = true;
    root_req.collect_telemetry = true;

    uint32_t root_id = gft::kInvalidNodeId;
    gft::BranchHandle root_br{};
    gft::QuantErrorStats qstat{};
    check_cond(hub.fork_rag_context(root_req, &root_id, &root_br, &qstat) ==
                   hub_ns::HubStatus::Ok,
               "fork_rag_context(root) ok");
    check_cond(qstat.rel_l2 < 7.0e-3 && qstat.cosine_sim > 0.99997 && qstat.conv_max_abs_err == 0.0,
               "INT8 Gaussian state accuracy (rel_l2<7e-3, cos>0.99997) & bit-exact conv_k=4");

    // 5b. Create 3 child RAG hypothesis branches:
    //     - low_id  (low confidence, unpinned, ref=0 -> SHOULD be evicted first by Marconi)
    //     - high_id (high confidence, unpinned, ref=0)
    //     - held_id (medium confidence, active BranchHandle ref=1 -> protected)
    gft::SnapshotRequest c_low = root_req;
    c_low.parent_id = root_id;
    c_low.token_pos = 8192;
    c_low.dsa_kv_cow_len = 8192;
    c_low.confidence_score = 0.05f;
    c_low.pinned = false;
    c_low.collect_telemetry = false;
    uint32_t low_id = gft::kInvalidNodeId;
    check_cond(hub.fork_rag_context(c_low, &low_id) == hub_ns::HubStatus::Ok,
               "fork_rag_context(low) ok");

    gft::SnapshotRequest c_high = c_low;
    c_high.token_pos = 16384;
    c_high.dsa_kv_cow_len = 16384;
    c_high.confidence_score = 0.95f;
    uint32_t high_id = gft::kInvalidNodeId;
    check_cond(hub.fork_rag_context(c_high, &high_id) == hub_ns::HubStatus::Ok,
               "fork_rag_context(high) ok");

    gft::SnapshotRequest c_held = c_low;
    c_held.token_pos = 6000;
    c_held.dsa_kv_cow_len = 6000;
    c_held.confidence_score = 0.01f; // lowest score, BUT protected by BranchHandle ref!
    uint32_t held_id = gft::kInvalidNodeId;
    gft::BranchHandle held_br{};
    check_cond(hub.fork_rag_context(c_held, &held_id, &held_br) == hub_ns::HubStatus::Ok,
               "fork_rag_context(held) ok");

    // 5c. Fork 4th child -> pool full (4/4) -> Marconi MUST evict low_id (not root, not high, not held!).
    gft::SnapshotRequest c_new = c_low;
    c_new.token_pos = 12000;
    c_new.dsa_kv_cow_len = 12000;
    c_new.confidence_score = 0.80f;
    uint32_t new_id = gft::kInvalidNodeId;
    gft::EvictionRecord ev{};
    check_cond(hub.fork_rag_context(c_new, &new_id, nullptr, nullptr, &ev) ==
                   hub_ns::HubStatus::Ok,
               "fork_rag_context triggers Marconi eviction");
    check_cond(ev.valid && ev.node_id == low_id,
               "Marconi evicted lowest-value unprotected leaf (skipped pinned & active-ref)");

    // 5d. Restore root branch & verify round-trip parity + CoW handle sharing.
    std::vector<float> restored_state(shape.state_elems(), 0.0f);
    std::vector<float> restored_conv(shape.conv_elems(), 0.0f);
    gft::RestoreMetadata rmeta{};
    check_cond(hub.restore_rag_branch(root_id, restored_state.data(),
                                      restored_conv.data(), &rmeta) ==
                   hub_ns::HubStatus::Ok,
               "restore_rag_branch(root) ok");
    check_cond(std::memcmp(restored_conv.data(), active_conv.data(),
                           active_conv.size() * sizeof(float)) == 0,
               "Restored conv_k=4 ring is 100% bit-exact FP32");
    check_cond(rmeta.dsa_kv.dsa_kv_cow_len == 4096 && rmeta.dsa_kv.cow_ref_count >= 2u,
               "CoW DSA KV handle tracks shared parent/child refs");

    double err_sq = 0.0, ref_sq = 0.0;
    for (std::size_t i = 0; i < active_state.size(); ++i) {
        const double d = static_cast<double>(restored_state[i]) - static_cast<double>(active_state[i]);
        err_sq += d * d;
        ref_sq += static_cast<double>(active_state[i]) * static_cast<double>(active_state[i]);
    }
    const double rel_l2 = std::sqrt(err_sq / ref_sq);
    check_cond(rel_l2 < 7.0e-3, "Restored active FP32 Gaussian state rel_l2 < 7e-3");

    check_cond(hub.release_rag_branch(held_br) == hub_ns::HubStatus::Ok, "release held branch ok");
    check_cond(hub.release_rag_branch(root_br) == hub_ns::HubStatus::Ok, "release root branch ok");

    const auto ft_st = hub.stats().forktree_stats;
    std::printf("  State Snapshot      : %.5f MiB/node (%.3fx vs FP32) | rel_l2=%.5f, cos=%.6f\n",
                static_cast<double>(shape.state_snapshot_bytes()) / static_cast<double>(hub_ns::kMiB),
                ft_st.state_compression_ratio, rel_l2, qstat.cosine_sim);
    std::printf("  Snap/Restore        : %.1f us / %.1f us | Marconi evicted low_id=%u [OK]\n",
                ft_st.last_quantize_us, ft_st.last_restore_us, ev.node_id);
}

} // namespace

int main() {
    std::printf("=== LongCtx8MHub Unit + 8M Needle/RAG Stress Suite (0%% GPU) ===\n");
    test_l3_budget_enforcer();
    run_hashneedle_stream_suite("1M", 1ULL * 1024ULL * 1024ULL);
    run_hashneedle_stream_suite("8M", 8ULL * 1024ULL * 1024ULL);
    test_vcache_8m_and_hybrid_2m();
    test_uki_freekv_clock_integration();
    test_gdp_forktree_rag_manager();

    std::printf("\n=== SUMMARY: %d checks, %d failures ===\n", g_checks, g_failures);
    return (g_failures == 0) ? 0 : 1;
}
