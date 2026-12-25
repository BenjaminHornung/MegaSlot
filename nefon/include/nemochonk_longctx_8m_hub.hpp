#pragma once

/*
 * nemochonk_longctx_8m_hub.hpp
 * ============================
 * Header-only C++20 (hipcc-host-safe, 0% GPU) unified runtime hub composing
 * the 4 standalone 0-EUR CPU / 7950X3D 96 MiB L3 V-Cache long-context & RAG
 * acceleration modules for nemochonk_engine.cu and RAG pipelines:
 *
 *   1. VCache-Wave2           (nemochonk_vcache_wave2.hpp)
 *      - B=128 block-digest + AVX-512-VNNI semantic retrieval across 8M tokens
 *      - 68.00 MiB L3 base (72.00 MiB w/ DiagVar8) at 8M x 8 DSA layers
 *   2. HashNeedle-L3 + CopyGuard-DSA (nemochonk_hashneedle_copyguard.hpp)
 *      - 64.00 MiB L3 rolling 4-gram -> block table for exact needle / code /
 *        RAG citation recall + blind-head private token repair (<= 1,024 rows)
 *   3. UKI-Gather + FreeKV + RetroInferV2 CLOCK (nemochonk_uki_freekv_clock.hpp)
 *      - Token-major 1,920 B (8 x 240 B) contiguous gather + exact 1-bit union
 *        dedup + double-buffered FreeKV staging + lock-free CLOCK cache +
 *        2nd-order Taylor diagonal-variance tail correction
 *   4. GDP-ForkTree           (nemochonk_gdp_forktree.hpp)
 *      - Resting INT8 GDP-H3 snapshots (6.09375 MiB/node DvByDk + exact
 *        conv_k=4 ring) + CoW DSA KV handles + Marconi value-based eviction
 *
 * Mutually Exclusive 96 MiB L3 V-Cache Budget Enforcer (hard cap <= 88 MiB):
 *   - L3CacheMode::Off                 :  0.00 MiB L3
 *   - L3CacheMode::VCacheWave2         : 68.00 MiB L3 (72.00 MiB w/ DiagVar8) @ 8M
 *   - L3CacheMode::HashNeedleCopyGuard : 64.00 MiB L3 @ 8M
 *   - L3CacheMode::HybridSmall         : 17.00 + 64.00 = 81.00 MiB L3 @ 2M
 *                                        (82.00 MiB w/ DiagVar8; <= 88.00 MiB)
 *
 * Hot-path discipline:
 *   - Zero heap allocations during query_step() after init().
 *   - Direct needle/CopyGuard injection into the UKI-Gather union bitmap pass
 *     (zero redundant intermediate host KV copies).
 *   - Strict fail-closed budget enforcement; never silently exceeds 88 MiB L3.
 */

#include "nemochonk_gdp_forktree.hpp"
#include "nemochonk_hashneedle_copyguard.hpp"
#include "nemochonk_uki_freekv_clock.hpp"
#include "nemochonk_vcache_wave2.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define NC_LCTX8M_HOST __host__
#else
#define NC_LCTX8M_HOST
#endif

namespace hf::nemochonk::longctx_8m_hub {

namespace vcw2 = ::hf::nemochonk::vcache_wave2;
namespace hn   = ::hf::nemochonk::hashneedle;
namespace uki  = ::hf::nemochonk::uki_clock;
namespace gft  = ::hf::nemochonk::gdp_forktree;

// ============================================================================
// Constants & Compile-Time 96 MiB L3 V-Cache Budget Proofs
// ============================================================================

inline constexpr std::size_t kMiB                     = 1024ULL * 1024ULL;
inline constexpr std::size_t kPhysicalL3VCacheBytes   = 96ULL * kMiB;  // 7950X3D 3D V-Cache
inline constexpr std::size_t kMaxL3BudgetBytes        = 88ULL * kMiB;  // 8 MiB OS/runtime headroom
inline constexpr std::size_t kNumDsaLayers            = uki::kNumDsaLayers; // 8
inline constexpr std::size_t kMax8MTokens             = hn::kMaxTokens;     // 8,388,608
inline constexpr std::size_t kHybridSmallMaxTokens    = 2ULL * 1024ULL * 1024ULL; // 2,097,152 (2M)
inline constexpr std::size_t kSharedTopK              = uki::kDefaultDsaTopK;     // 2048
inline constexpr std::size_t kMaxInjectedNeedleTokens = hn::kMaxHitTokens;        // 256
inline constexpr std::size_t kMaxCopyGuardPerLayer    = hn::kMaxPrivatePerLayer;  // 128
inline constexpr std::size_t kMaxMergedLayerIds =
    kSharedTopK + kMaxInjectedNeedleTokens + kMaxCopyGuardPerLayer; // 2,432

// Canonical L3 footprints verified at compile time.
inline constexpr std::size_t kVCache8MBaseBytes =
    vcw2::estimate_footprint_bytes(kNumDsaLayers, kMax8MTokens, false);
inline constexpr std::size_t kVCache8MDiagVarBytes =
    vcw2::estimate_footprint_bytes(kNumDsaLayers, kMax8MTokens, true);
inline constexpr std::size_t kHashNeedle8MBytes = hn::kTableBytes;
inline constexpr std::size_t kHybrid2MBaseBytes =
    vcw2::estimate_footprint_bytes(kNumDsaLayers, kHybridSmallMaxTokens, false) +
    kHashNeedle8MBytes;
inline constexpr std::size_t kHybrid2MDiagVarBytes =
    vcw2::estimate_footprint_bytes(kNumDsaLayers, kHybridSmallMaxTokens, true) +
    kHashNeedle8MBytes;

static_assert(kNumDsaLayers == vcw2::kDefaultLayers && kNumDsaLayers == hn::kDsaLayers &&
                  kNumDsaLayers == gft::kCoreV7DsaLayers,
              "All 4 composed modules must agree on 8 DSA layers");
static_assert(kVCache8MBaseBytes == 68ULL * kMiB,
              "VCache-Wave2 8M base digest must be exactly 68.00 MiB");
static_assert(kVCache8MDiagVarBytes == 72ULL * kMiB,
              "VCache-Wave2 8M DiagVar8 digest must be exactly 72.00 MiB");
static_assert(kHashNeedle8MBytes == 64ULL * kMiB,
              "HashNeedle-L3 table must be exactly 64.00 MiB");
static_assert(kHybrid2MBaseBytes == 81ULL * kMiB,
              "HybridSmall (2M VCache + 64 MiB HashNeedle) must be exactly 81.00 MiB");
static_assert(kHybrid2MDiagVarBytes == 82ULL * kMiB,
              "HybridSmall w/ DiagVar8 must be exactly 82.00 MiB");
static_assert(kVCache8MBaseBytes <= kMaxL3BudgetBytes, "VCacheWave2 exceeds 88 MiB L3 cap");
static_assert(kVCache8MDiagVarBytes <= kMaxL3BudgetBytes, "VCacheWave2+DiagVar exceeds 88 MiB L3 cap");
static_assert(kHashNeedle8MBytes <= kMaxL3BudgetBytes, "HashNeedleCopyGuard exceeds 88 MiB L3 cap");
static_assert(kHybrid2MBaseBytes <= kMaxL3BudgetBytes, "HybridSmall (2M) exceeds 88 MiB L3 cap");
static_assert(kHybrid2MDiagVarBytes <= kMaxL3BudgetBytes, "HybridSmall+DiagVar (2M) exceeds 88 MiB L3 cap");
static_assert(kHybrid2MBaseBytes < kPhysicalL3VCacheBytes, "HybridSmall must fit in 96 MiB L3");
static_assert(hn::kBlockSize == vcw2::kBlockTokens,
              "HashNeedle-L3 and VCache-Wave2 must share B=128 block geometry");

// ============================================================================
// Enums, Status & L3 Budget Calculation
// ============================================================================

enum class L3CacheMode : uint8_t {
    Off                 = 0, // 0 MiB L3
    VCacheWave2         = 1, // 68.00 MiB L3 (72.00 MiB w/ DiagVar8) @ 8M
    HashNeedleCopyGuard = 2, // 64.00 MiB L3 @ 8M (+ CopyGuard-DSA blind-head repair)
    HybridSmall         = 3, // VCacheWave2 (<= 24 MiB) + HashNeedle (64 MiB) <= 88 MiB
};

inline constexpr const char* l3_mode_name(L3CacheMode m) noexcept {
    switch (m) {
        case L3CacheMode::Off:                 return "Off";
        case L3CacheMode::VCacheWave2:         return "VCacheWave2";
        case L3CacheMode::HashNeedleCopyGuard: return "HashNeedleCopyGuard";
        case L3CacheMode::HybridSmall:         return "HybridSmall";
    }
    return "Unknown";
}

enum class HubStatus : uint8_t {
    Ok = 0,
    NotInitialized,
    InvalidArgument,
    L3BudgetExceeded,
    ModeFeatureDisabled,
    ForkTreeDisabled,
    ForkTreeError,
};

inline constexpr const char* hub_status_name(HubStatus s) noexcept {
    switch (s) {
        case HubStatus::Ok:                  return "Ok";
        case HubStatus::NotInitialized:      return "NotInitialized";
        case HubStatus::InvalidArgument:     return "InvalidArgument";
        case HubStatus::L3BudgetExceeded:    return "L3BudgetExceeded";
        case HubStatus::ModeFeatureDisabled: return "ModeFeatureDisabled";
        case HubStatus::ForkTreeDisabled:    return "ForkTreeDisabled";
        case HubStatus::ForkTreeError:       return "ForkTreeError";
    }
    return "Unknown";
}

struct L3BudgetBreakdown {
    L3CacheMode mode               = L3CacheMode::Off;
    std::size_t max_tokens         = 0u;
    std::size_t num_layers         = kNumDsaLayers;
    bool        enable_diag_var    = false;
    std::size_t vcache_bytes       = 0u;
    std::size_t hashneedle_bytes   = 0u;
    std::size_t total_l3_bytes     = 0u;
    std::size_t budget_cap_bytes   = kMaxL3BudgetBytes;
    bool        within_budget      = true;

    [[nodiscard]] double total_mib() const noexcept {
        return static_cast<double>(total_l3_bytes) / static_cast<double>(kMiB);
    }
    [[nodiscard]] double vcache_mib() const noexcept {
        return static_cast<double>(vcache_bytes) / static_cast<double>(kMiB);
    }
    [[nodiscard]] double hashneedle_mib() const noexcept {
        return static_cast<double>(hashneedle_bytes) / static_cast<double>(kMiB);
    }
    [[nodiscard]] double utilization_of_96mib() const noexcept {
        return static_cast<double>(total_l3_bytes) / static_cast<double>(kPhysicalL3VCacheBytes);
    }
};

// Pure constexpr L3 budget calculator (shared by compile-time assertions & runtime init).
[[nodiscard]] inline constexpr L3BudgetBreakdown compute_l3_budget(
    L3CacheMode mode,
    std::size_t max_tokens,
    std::size_t num_layers = kNumDsaLayers,
    bool        enable_diag_var = false,
    std::size_t budget_cap_bytes = kMaxL3BudgetBytes) noexcept
{
    L3BudgetBreakdown b{};
    b.mode = mode;
    b.max_tokens = max_tokens;
    b.num_layers = num_layers;
    b.enable_diag_var = enable_diag_var;
    b.budget_cap_bytes = (budget_cap_bytes <= kMaxL3BudgetBytes)
        ? budget_cap_bytes
        : kMaxL3BudgetBytes;

    switch (mode) {
        case L3CacheMode::Off:
            b.vcache_bytes = 0u;
            b.hashneedle_bytes = 0u;
            break;
        case L3CacheMode::VCacheWave2:
            b.vcache_bytes = (max_tokens > 0u && num_layers > 0u)
                ? vcw2::estimate_footprint_bytes(num_layers, max_tokens, enable_diag_var)
                : 0u;
            b.hashneedle_bytes = 0u;
            break;
        case L3CacheMode::HashNeedleCopyGuard:
            b.vcache_bytes = 0u;
            b.hashneedle_bytes = hn::kTableBytes;
            break;
        case L3CacheMode::HybridSmall:
            b.vcache_bytes = (max_tokens > 0u && num_layers > 0u)
                ? vcw2::estimate_footprint_bytes(num_layers, max_tokens, enable_diag_var)
                : 0u;
            b.hashneedle_bytes = hn::kTableBytes;
            break;
    }

    b.total_l3_bytes = b.vcache_bytes + b.hashneedle_bytes;
    b.within_budget = (b.total_l3_bytes <= b.budget_cap_bytes);
    return b;
}

static_assert(compute_l3_budget(L3CacheMode::Off, kMax8MTokens).total_l3_bytes == 0u);
static_assert(compute_l3_budget(L3CacheMode::VCacheWave2, kMax8MTokens).total_l3_bytes == 68ULL * kMiB);
static_assert(compute_l3_budget(L3CacheMode::HashNeedleCopyGuard, kMax8MTokens).total_l3_bytes == 64ULL * kMiB);
static_assert(compute_l3_budget(L3CacheMode::HybridSmall, kHybridSmallMaxTokens).total_l3_bytes == 81ULL * kMiB);
static_assert(compute_l3_budget(L3CacheMode::HybridSmall, kHybridSmallMaxTokens).within_budget);
static_assert(!compute_l3_budget(L3CacheMode::HybridSmall, 4ULL * kMiB).within_budget,
              "HybridSmall at 4M tokens must fail the 88 MiB L3 budget check");

// ============================================================================
// Configuration & Query I/O Records
// ============================================================================

struct LongCtx8MHubConfig {
    // L3 V-Cache mode & hard ceiling (always clamped <= 88 MiB).
    L3CacheMode l3_mode             = L3CacheMode::HashNeedleCopyGuard;
    std::size_t max_tokens          = kMax8MTokens;
    std::size_t num_layers          = kNumDsaLayers;
    std::size_t l3_budget_bytes     = kMaxL3BudgetBytes;

    // VCache-Wave2 options (active in VCacheWave2 / HybridSmall).
    bool        vcache_enable_diag_var     = false;
    std::size_t vcache_scratch_threads     = 8u;
    std::size_t vcache_scratch_m_blocks    = 1024u;
    vcw2::ScanConfig default_scan_cfg{};

    // HashNeedle-L3 + CopyGuard-DSA options (active in HashNeedleCopyGuard / HybridSmall).
    hn::HashNeedleConfig hashneedle_cfg{};
    hn::CopyGuardConfig  copyguard_cfg{};
    bool                 enable_copyguard  = true;

    // UKI-Gather + FreeKV + RetroInferV2 CLOCK options.
    // Note: kv_store_capacity_tokens is decoupled from max_tokens so 8M L3
    // indexing can run without allocating a 15 GiB backing host KV slab when
    // only a window / paged subset is resident (0 = skip TokenMajorKvStore alloc).
    std::size_t kv_store_capacity_tokens   = 0u;
    double      union_ratio_threshold      = uki::kDefaultUnionRatioThreshold;
    std::size_t kv_max_remap_union_tokens  = 16384u;
    std::size_t freekv_ring_cap_tokens     = 0u; // 0 = no internal double-buffer; 4096 = 15 MiB
    std::size_t clock_cache_capacity       = 0u; // 0 = disabled (e.g. 16384 or 65536)
    std::size_t tail_corrector_max_blocks  = 0u; // 0 = disabled
    std::size_t tail_corrector_dim         = vcw2::kHeadDim;

    // GDP-ForkTree RAG branch manager options.
    bool                  enable_forktree  = false;
    gft::GdpForkTreeConfig forktree_cfg{};
};

struct LongCtx8MQueryInput {
    // Exact lexical rolling 4-gram (for HashNeedle-L3).
    bool     has_4gram    = false;
    int32_t  gram[4]      = {0, 0, 0, 0};
    bool     use_3gram_fallback = false;

    // Optional semantic queries per DSA layer (8 x float[128]) for VCache-Wave2.
    const float* const* layer_queries = nullptr;
    const vcw2::ScanConfig* scan_cfg_override = nullptr;
    vcw2::ParallelDispatchHook dispatch_hook{};

    // Existing shared DSA Top-K lists per layer (optional; <= 2048 per layer).
    const uint32_t* const* shared_topk_per_layer = nullptr;
    const std::size_t*     shared_counts_per_layer = nullptr;
    bool                   shared_is_sorted = false;

    // CopyGuard-DSA context & gating.
    uint32_t cur_pos      = 0u;
    uint32_t context_len  = 0u;
    uint32_t slot         = 0u;
    double   topk_entropy = 0.0;

    // Needle/CopyGuard -> UKI-Gather integration controls.
    bool     inject_needle_tokens_into_union = true;
    bool     inject_copyguard_into_union     = true;
    bool     honor_union_bypass_gate         = true;
    bool     update_clock_cache              = true;

    // Optional destination buffers for zero-extra-copy token-major gather.
    // When out_token_major_rows == nullptr and use_freekv_back_buffer == true,
    // gathers directly into the internal FreeKvDoubleBuffer back buffer.
    uint8_t*         out_token_major_rows   = nullptr;
    std::size_t      out_row_cap            = 0u;
    bool             use_freekv_back_buffer = false;
    bool             auto_swap_freekv_ring  = false;
    uint32_t*        out_unique_tok_ids     = nullptr;
    uint32_t* const* out_layer_remap        = nullptr;

    // Optional RetroInferV2 2nd-order Taylor tail LSE merge.
    bool        compute_tail_correction = false;
    std::size_t tail_layer              = 0u;
    double      active_lse              = -std::numeric_limits<double>::infinity();
    float       tail_attn_scale         = vcw2::kDefaultAttnScale;
    bool        tail_second_order       = true;
};

struct LongCtx8MQueryResult {
    // Stage 1A: HashNeedle-L3 exact lexical hit.
    bool                 hashneedle_queried = false;
    hn::HashNeedleLookup needle_hit{};

    // Stage 1B: CopyGuard-DSA private blind-head repair.
    bool                   copyguard_queried = false;
    hn::CopyGuardSelection copyguard_sel{};

    // Stage 1C: VCache-Wave2 semantic block scan.
    bool                                         vcache_queried = false;
    std::array<vcw2::ScanResult, kNumDsaLayers>  vcache_results{};
    std::array<uint32_t, kNumDsaLayers>          vcache_selected_blocks{};

    // Stage 2: Merged union + UKI-Gather token-major 1,920 B result.
    uint32_t          injected_needle_tokens = 0u;
    uint32_t          injected_copyguard_tokens = 0u;
    bool              gather_executed = false;
    uki::GatherResult gather_result{};

    // Stage 3: RetroInferV2 Lock-Free CLOCK cache telemetry for this query.
    uint32_t clock_hits_this_query   = 0u;
    uint32_t clock_misses_this_query = 0u;

    // Stage 4: RetroInferV2 2nd-order Taylor tail correction merge.
    bool                 tail_computed = false;
    uki::TailMergeResult tail_merge{};

    // Wall-clock stage timings (microseconds).
    double hashneedle_us = 0.0;
    double copyguard_us  = 0.0;
    double vcache_us     = 0.0;
    double gather_us     = 0.0;
    double total_us      = 0.0;
};

struct LongCtx8MHubStats {
    L3BudgetBreakdown budget{};
    bool              initialized = false;
    uint64_t          queries_executed = 0u;
    uint64_t          needle_hits = 0u;
    uint64_t          copyguard_triggers = 0u;
    uint64_t          vcache_scans = 0u;
    uint64_t          union_gathers = 0u;
    uint64_t          union_bypasses = 0u;
    std::size_t       kv_store_bytes = 0u;
    std::size_t       freekv_ring_bytes = 0u;
    std::size_t       clock_cache_bytes = 0u;
    std::size_t       tail_corrector_bytes = 0u;
    uki::ClockCacheStats clock_stats{};
    hn::HashNeedleStats  hashneedle_stats{};
    hn::CopyGuardStats   copyguard_stats{};
    gft::PoolStats       forktree_stats{};
};

// ============================================================================
// LongCtx8MHub
// ============================================================================

class LongCtx8MHub {
public:
    LongCtx8MHub() = default;
    ~LongCtx8MHub() = default;

    LongCtx8MHub(const LongCtx8MHub&) = delete;
    LongCtx8MHub& operator=(const LongCtx8MHub&) = delete;
    LongCtx8MHub(LongCtx8MHub&&) = default;
    LongCtx8MHub& operator=(LongCtx8MHub&&) = default;

    // Initialize hub while strictly enforcing the mutually exclusive 96 MiB L3
    // V-Cache budget (<= 88 MiB hard cap). Fails closed with L3BudgetExceeded
    // before performing any L3 allocation.
    NC_LCTX8M_HOST HubStatus init(const LongCtx8MHubConfig& cfg) {
        reset();

        if (cfg.num_layers == 0u || cfg.num_layers > kNumDsaLayers) {
            return HubStatus::InvalidArgument;
        }
        if (cfg.l3_mode != L3CacheMode::Off && cfg.max_tokens == 0u) {
            return HubStatus::InvalidArgument;
        }
        if ((cfg.l3_mode == L3CacheMode::HashNeedleCopyGuard ||
             cfg.l3_mode == L3CacheMode::HybridSmall) &&
            cfg.max_tokens > kMax8MTokens) {
            return HubStatus::InvalidArgument;
        }

        const L3BudgetBreakdown budget = compute_l3_budget(
            cfg.l3_mode, cfg.max_tokens, cfg.num_layers,
            cfg.vcache_enable_diag_var, cfg.l3_budget_bytes);

        if (!budget.within_budget) {
            last_budget_ = budget;
            return HubStatus::L3BudgetExceeded;
        }

        // Allocate ONLY the L3 structure(s) permitted by l3_mode (mutual exclusion).
        if (cfg.l3_mode == L3CacheMode::VCacheWave2 ||
            cfg.l3_mode == L3CacheMode::HybridSmall) {
            vcache_ = std::make_unique<vcw2::VCacheWave2Indexer>(
                cfg.num_layers, cfg.max_tokens, cfg.vcache_enable_diag_var,
                cfg.vcache_scratch_threads, cfg.vcache_scratch_m_blocks);
            for (std::size_t l = 0u; l < cfg.num_layers; ++l) {
                vcache_out_blocks_[l].resize(
                    std::max<std::size_t>(1u, cfg.vcache_scratch_m_blocks));
            }
        }

        if (cfg.l3_mode == L3CacheMode::HashNeedleCopyGuard ||
            cfg.l3_mode == L3CacheMode::HybridSmall) {
            hashneedle_ = std::make_unique<hn::HashNeedleL3>(cfg.hashneedle_cfg);
            if (cfg.enable_copyguard) {
                copyguard_.set_config(cfg.copyguard_cfg);
                copyguard_enabled_ = true;
            }
        }

        // Verify actual allocated L3 bytes never exceed the cap.
        const std::size_t actual_l3 =
            (vcache_ ? (cfg.num_layers *
                        ((cfg.max_tokens + vcw2::kBlockTokens - 1u) / vcw2::kBlockTokens) *
                        vcw2::bytes_per_block(cfg.vcache_enable_diag_var))
                     : 0u) +
            (hashneedle_ ? hn::HashNeedleL3::table_bytes() : 0u);
        if (actual_l3 > budget.budget_cap_bytes) {
            reset();
            last_budget_ = budget;
            return HubStatus::L3BudgetExceeded;
        }

        // Optional UKI-Gather token-major 1,920 B KV store.
        if (cfg.kv_store_capacity_tokens > 0u) {
            kv_store_ = std::make_unique<uki::TokenMajorKvStore>(
                cfg.kv_store_capacity_tokens,
                cfg.union_ratio_threshold,
                cfg.kv_max_remap_union_tokens);
        }

        // Optional FreeKV double-buffered contiguous staging ring.
        if (cfg.freekv_ring_cap_tokens > 0u) {
            freekv_ring_ = std::make_unique<uki::FreeKvDoubleBuffer>(
                cfg.freekv_ring_cap_tokens);
        }

        // Optional RetroInferV2 lock-free CLOCK cache.
        if (cfg.clock_cache_capacity > 0u) {
            clock_cache_ = std::make_unique<uki::LockFreeClockCache>(
                cfg.clock_cache_capacity);
        }

        // Optional RetroInferV2 2nd-order Taylor tail corrector.
        if (cfg.tail_corrector_max_blocks > 0u && cfg.tail_corrector_dim > 0u) {
            tail_corrector_ = std::make_unique<uki::RetroInferV2TailCorrector>(
                cfg.tail_corrector_max_blocks, cfg.tail_corrector_dim);
        }

        // Optional GDP-ForkTree RAG session/branch manager.
        if (cfg.enable_forktree) {
            const gft::GdpForkStatus fs = forktree_.init(cfg.forktree_cfg);
            if (fs != gft::GdpForkStatus::Ok) {
                last_forktree_status_ = fs;
                reset();
                return HubStatus::ForkTreeError;
            }
            forktree_enabled_ = true;
        }

        cfg_ = cfg;
        last_budget_ = budget;
        initialized_ = true;
        return HubStatus::Ok;
    }

    NC_LCTX8M_HOST void reset() noexcept {
        vcache_.reset();
        hashneedle_.reset();
        copyguard_.reset();
        copyguard_enabled_ = false;
        kv_store_.reset();
        freekv_ring_.reset();
        clock_cache_.reset();
        tail_corrector_.reset();
        forktree_.reset();
        forktree_enabled_ = false;
        last_forktree_status_ = gft::GdpForkStatus::Ok;
        for (auto& v : vcache_out_blocks_) v.clear();
        queries_executed_ = 0u;
        needle_hits_ = 0u;
        copyguard_triggers_ = 0u;
        vcache_scans_ = 0u;
        union_gathers_ = 0u;
        union_bypasses_ = 0u;
        initialized_ = false;
    }

    // ========================================================================
    // Lazy / Standalone Initialization of GDP-ForkTree RAG Branch Manager
    // ========================================================================

    NC_LCTX8M_HOST HubStatus init_forktree(const gft::GdpForkTreeConfig& ft_cfg) {
        const gft::GdpForkStatus s = forktree_.init(ft_cfg);
        last_forktree_status_ = s;
        if (s != gft::GdpForkStatus::Ok) {
            forktree_enabled_ = false;
            return HubStatus::ForkTreeError;
        }
        forktree_enabled_ = true;
        return HubStatus::Ok;
    }

    // ========================================================================
    // Prefill / Streaming Ingest Helpers
    // ========================================================================

    // Ingest token chunk into HashNeedle-L3 (active in HashNeedleCopyGuard / HybridSmall).
    NC_LCTX8M_HOST HubStatus ingest_tokens_hashneedle(
        const int32_t* toks,
        std::size_t    n,
        std::size_t    base_pos,
        std::size_t*   out_inserted = nullptr) noexcept
    {
        if (!initialized_) return HubStatus::NotInitialized;
        if (!hashneedle_) return HubStatus::ModeFeatureDisabled;
        const std::size_t ins = hashneedle_->ingest_tokens(toks, n, base_pos);
        if (out_inserted != nullptr) *out_inserted = ins;
        return HubStatus::Ok;
    }

    // Bind non-owning token stream view for exact 0-FP HashNeedle verification.
    NC_LCTX8M_HOST HubStatus set_token_view(const int32_t* toks, std::size_t n) noexcept {
        if (!initialized_) return HubStatus::NotInitialized;
        if (!hashneedle_) return HubStatus::ModeFeatureDisabled;
        hashneedle_->set_token_view(toks, n);
        return HubStatus::Ok;
    }

    // Build VCache-Wave2 digest for a layer from 72 B/tok WHT-128 INT4 idx_k.
    NC_LCTX8M_HOST HubStatus build_vcache_layer_from_int4(
        std::size_t                layer,
        const uint8_t*             idx_k_base,
        std::size_t                num_tokens,
        vcw2::ParallelDispatchHook hook = vcw2::ParallelDispatchHook{},
        uint8_t                    sink_block0_flags = vcw2::kFlagNone)
    {
        if (!initialized_) return HubStatus::NotInitialized;
        if (!vcache_) return HubStatus::ModeFeatureDisabled;
        vcache_->build_layer_from_int4(layer, idx_k_base, num_tokens, hook, sink_block0_flags);
        return HubStatus::Ok;
    }

    // ========================================================================
    // Unified Zero-Copy Hot-Path Query (Needle/Semantic -> CopyGuard ->
    // UKI-Gather 1,920 B Token-Major Union + CLOCK + RetroInferV2 Tail LSE)
    // ========================================================================

    NC_LCTX8M_HOST HubStatus query_step(
        const LongCtx8MQueryInput& in,
        LongCtx8MQueryResult&      out) noexcept
    {
        out = LongCtx8MQueryResult{};
        if (!initialized_) return HubStatus::NotInitialized;

        using Clock = std::chrono::steady_clock;
        const auto t_start = Clock::now();
        ++queries_executed_;

        // ---- 1A. HashNeedle-L3 exact lexical/citation lookup (~65-78 ns) ----
        if (hashneedle_ && in.has_4gram) {
            const auto t0 = Clock::now();
            out.hashneedle_queried = true;
            if (in.use_3gram_fallback) {
                out.needle_hit = hashneedle_->lookup_with_fallback(
                    in.gram[0], in.gram[1], in.gram[2], in.gram[3]);
            } else {
                out.needle_hit = hashneedle_->lookup(
                    in.gram[0], in.gram[1], in.gram[2], in.gram[3]);
            }
            out.hashneedle_us =
                std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
            if (!out.needle_hit.empty()) ++needle_hits_;
        }

        // ---- 1B. CopyGuard-DSA blind-head private token repair --------------
        if (copyguard_enabled_ && out.hashneedle_queried && !out.needle_hit.empty()) {
            const auto t0 = Clock::now();
            hn::CopyGuardInput cg_in{};
            cg_in.hit = &out.needle_hit;
            cg_in.cur_pos = in.cur_pos;
            cg_in.context_len = (in.context_len > 0u)
                ? in.context_len
                : static_cast<uint32_t>(std::min<uint64_t>(
                      hashneedle_->context_len(),
                      std::numeric_limits<uint32_t>::max()));
            if (in.shared_topk_per_layer != nullptr && in.shared_counts_per_layer != nullptr) {
                cg_in.shared_topk = in.shared_topk_per_layer[0];
                cg_in.n_shared = static_cast<uint32_t>(
                    std::min<std::size_t>(in.shared_counts_per_layer[0], kSharedTopK));
            }
            cg_in.shared_is_sorted = in.shared_is_sorted;
            cg_in.topk_entropy = in.topk_entropy;
            cg_in.slot = in.slot;

            out.copyguard_queried = true;
            copyguard_.select(cg_in, out.copyguard_sel);
            out.copyguard_us =
                std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
            if (out.copyguard_sel.triggered) ++copyguard_triggers_;
        }

        // ---- 1C. VCache-Wave2 broad semantic retrieval across 8M tokens -----
        if (vcache_ && in.layer_queries != nullptr) {
            const auto t0 = Clock::now();
            const vcw2::ScanConfig& scfg = (in.scan_cfg_override != nullptr)
                ? *in.scan_cfg_override
                : cfg_.default_scan_cfg;

            std::array<uint32_t*, kNumDsaLayers> out_ptrs{};
            for (std::size_t l = 0u; l < cfg_.num_layers; ++l) {
                if (vcache_out_blocks_[l].size() < scfg.m_blocks) {
                    // Best-effort guard (no hot-path alloc when initialized properly).
                    out_ptrs[l] = nullptr;
                } else {
                    out_ptrs[l] = vcache_out_blocks_[l].data();
                }
            }
            auto scan_res = vcache_->scan_all_layers(
                in.layer_queries, scfg, out_ptrs.data(), in.dispatch_hook);
            out.vcache_queried = true;
            for (std::size_t l = 0u; l < cfg_.num_layers && l < scan_res.size(); ++l) {
                out.vcache_results[l] = scan_res[l];
                out.vcache_selected_blocks[l] = scan_res[l].selected_blocks;
            }
            out.vcache_us =
                std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
            ++vcache_scans_;
        }

        // ---- 2. Direct Needle/CopyGuard -> Top-2048 Sparse Union Merge ------
        // Pre-allocated fixed per-layer arrays => ZERO heap allocations, ZERO
        // extra host KV copy buffers. UKI-Gather's 1-bit bitmap deduplicates
        // shared + needle + CopyGuard tokens in a single pass.
        const bool want_gather =
            kv_store_ &&
            (in.out_token_major_rows != nullptr ||
             (in.use_freekv_back_buffer && freekv_ring_ != nullptr) ||
             (in.shared_topk_per_layer != nullptr && in.shared_counts_per_layer != nullptr));

        const bool have_needle_inject =
            in.inject_needle_tokens_into_union &&
            out.hashneedle_queried &&
            out.needle_hit.injectable();

        const bool have_cg_inject =
            in.inject_copyguard_into_union &&
            out.copyguard_queried &&
            out.copyguard_sel.triggered;

        // Collect verified exact needle token positions into fixed scratch.
        std::array<uint32_t, kMaxInjectedNeedleTokens> needle_toks{};
        uint32_t n_needle_toks = 0u;
        if (have_needle_inject) {
            for (uint32_t bi = 0u;
                 bi < out.needle_hit.n_blocks && bi < hn::kMaxHitBlocks;
                 ++bi) {
                const hn::HashNeedleHit& hh = out.needle_hit.hits[bi];
                const uint32_t limit = std::min<uint32_t>(
                    hh.span_len,
                    static_cast<uint32_t>(kMaxInjectedNeedleTokens - n_needle_toks));
                for (uint32_t j = 0u; j < limit; ++j) {
                    const uint32_t pos = hh.span_begin + j;
                    if (in.context_len == 0u || pos < in.context_len) {
                        needle_toks[n_needle_toks++] = pos;
                    }
                }
            }
        }
        out.injected_needle_tokens = n_needle_toks;

        std::array<const uint32_t*, kNumDsaLayers> merged_ptrs{};
        std::array<std::size_t, kNumDsaLayers>     merged_counts{};
        uint32_t total_cg_injected = 0u;

        if (want_gather || clock_cache_) {
            for (std::size_t l = 0u; l < cfg_.num_layers; ++l) {
                uint32_t* dst = merged_layer_ids_[l].data();
                std::size_t cnt = 0u;

                // 2a. Caller's shared DSA Top-K list (up to 2,048).
                if (in.shared_topk_per_layer != nullptr &&
                    in.shared_counts_per_layer != nullptr &&
                    in.shared_topk_per_layer[l] != nullptr) {
                    const std::size_t sk = std::min<std::size_t>(
                        in.shared_counts_per_layer[l], kSharedTopK);
                    if (sk > 0u) {
                        std::memcpy(dst, in.shared_topk_per_layer[l], sk * sizeof(uint32_t));
                        cnt += sk;
                    }
                }

                // 2b. Exact HashNeedle-L3 evidence span tokens (up to 256).
                if (n_needle_toks > 0u && cnt + n_needle_toks <= kMaxMergedLayerIds) {
                    std::memcpy(dst + cnt, needle_toks.data(), n_needle_toks * sizeof(uint32_t));
                    cnt += n_needle_toks;
                }

                // 2c. CopyGuard-DSA blind-head private tokens for layer l (<= 128).
                if (have_cg_inject) {
                    const auto& ls = out.copyguard_sel.layer[l];
                    for (uint32_t hi = 0u; hi < ls.n_heads; ++hi) {
                        for (uint32_t ti = 0u; ti < ls.n_tokens[hi]; ++ti) {
                            if (cnt < kMaxMergedLayerIds) {
                                dst[cnt++] = ls.tokens[hi][ti];
                                ++total_cg_injected;
                            }
                        }
                    }
                }

                merged_ptrs[l] = dst;
                merged_counts[l] = cnt;
            }
        }
        out.injected_copyguard_tokens = total_cg_injected;

        // ---- 3. RetroInferV2 Lock-Free CLOCK Cache Admission / Tracking -----
        if (clock_cache_ && in.update_clock_cache) {
            // Track exact needle tokens + layer-0 union head for hot-set telemetry.
            for (uint32_t i = 0u; i < n_needle_toks; ++i) {
                const uki::ClockAdmitResult cr = clock_cache_->lookup_or_admit(needle_toks[i]);
                if (cr.hit) ++out.clock_hits_this_query;
                else ++out.clock_misses_this_query;
            }
            if (have_cg_inject) {
                const auto& ls = out.copyguard_sel.layer[0];
                for (uint32_t hi = 0u; hi < ls.n_heads; ++hi) {
                    for (uint32_t ti = 0u; ti < ls.n_tokens[hi]; ++ti) {
                        const uki::ClockAdmitResult cr =
                            clock_cache_->lookup_or_admit(ls.tokens[hi][ti]);
                        if (cr.hit) ++out.clock_hits_this_query;
                        else ++out.clock_misses_this_query;
                    }
                }
            }
        }

        // ---- 4. Zero-Copy UKI-Gather Token-Major 1,920 B 8-Layer Gather -----
        if (kv_store_ && want_gather) {
            const auto t0 = Clock::now();
            uint8_t* dst_rows = in.out_token_major_rows;
            std::size_t dst_cap = in.out_row_cap;
            if (dst_rows == nullptr && in.use_freekv_back_buffer && freekv_ring_) {
                dst_rows = freekv_ring_->back_bytes();
                dst_cap = freekv_ring_->capacity_tokens();
            } else if (dst_rows == nullptr) {
                // Pure union ratio / dedup telemetry probe.
                dst_cap = kv_store_->capacity_tokens();
            }

            out.gather_result = kv_store_->gather_union_batch(
                merged_ptrs.data(),
                merged_counts.data(),
                dst_rows,
                dst_cap,
                in.out_unique_tok_ids,
                in.out_layer_remap,
                in.honor_union_bypass_gate);
            out.gather_executed = true;
            ++union_gathers_;
            if (out.gather_result.bypassed) ++union_bypasses_;

            if (in.auto_swap_freekv_ring &&
                in.out_token_major_rows == nullptr &&
                in.use_freekv_back_buffer &&
                freekv_ring_ &&
                !out.gather_result.bypassed &&
                !out.gather_result.overflow) {
                freekv_ring_->swap();
            }
            out.gather_us =
                std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
        }

        // ---- 5. RetroInferV2 2nd-Order Taylor Diagonal-Variance Tail LSE ----
        if (in.compute_tail_correction && in.layer_queries != nullptr &&
            in.tail_layer < cfg_.num_layers && in.layer_queries[in.tail_layer] != nullptr) {
            double tail_lse = -std::numeric_limits<double>::infinity();
            if (vcache_ && out.vcache_queried) {
                tail_lse = vcache_->retroinfer_v2_tail_logsumexp(
                    in.tail_layer,
                    in.layer_queries[in.tail_layer],
                    vcache_out_blocks_[in.tail_layer].data(),
                    out.vcache_selected_blocks[in.tail_layer],
                    in.tail_attn_scale,
                    in.tail_second_order,
                    cfg_.vcache_enable_diag_var);
            } else if (tail_corrector_) {
                tail_lse = tail_corrector_->compute_unfetched_tail_lse(
                    in.layer_queries[in.tail_layer],
                    nullptr, 0u,
                    in.tail_attn_scale,
                    in.tail_second_order);
            }
            out.tail_merge = uki::RetroInferV2TailCorrector::merge_lse(
                in.active_lse, tail_lse);
            out.tail_computed = true;
        }

        out.total_us =
            std::chrono::duration<double, std::micro>(Clock::now() - t_start).count();
        return HubStatus::Ok;
    }

    // ========================================================================
    // GDP-ForkTree Session / Multi-Document RAG Branch Manager
    // ========================================================================

    // Snapshot an active FP32/BF16 GDP-H3 state (+ exact conv_k=4 ring) as a
    // resting INT8 RAG context node (6.09375 MiB/node DvByDk) and optionally
    // acquire a ref-counted BranchHandle. Marconi eviction automatically frees
    // the lowest-value evictable leaf when the pool is full.
    NC_LCTX8M_HOST HubStatus fork_rag_context(
        const gft::SnapshotRequest& req,
        uint32_t*                   out_node_id,
        gft::BranchHandle*          out_branch_handle = nullptr,
        gft::QuantErrorStats*       out_telemetry = nullptr,
        gft::EvictionRecord*        out_evicted = nullptr)
    {
        if (!forktree_enabled_) return HubStatus::ForkTreeDisabled;
        const gft::GdpForkStatus s =
            forktree_.snapshot(req, out_node_id, out_telemetry, out_evicted);
        last_forktree_status_ = s;
        if (s != gft::GdpForkStatus::Ok) return HubStatus::ForkTreeError;

        if (out_branch_handle != nullptr && out_node_id != nullptr) {
            const gft::GdpForkStatus fs =
                forktree_.fork_branch(*out_node_id, out_branch_handle, req.lora_id);
            last_forktree_status_ = fs;
            if (fs != gft::GdpForkStatus::Ok) return HubStatus::ForkTreeError;
        }
        return HubStatus::Ok;
    }

    // Lightweight CoW fork from an existing resting RAG context node (zero
    // state copy; increments node & DSA KV CoW ref counts and protects ancestors).
    NC_LCTX8M_HOST HubStatus fork_rag_context(
        uint32_t           parent_node_id,
        gft::BranchHandle* out_branch_handle,
        int32_t            lora_id = -1)
    {
        if (!forktree_enabled_) return HubStatus::ForkTreeDisabled;
        const gft::GdpForkStatus s =
            forktree_.fork_branch(parent_node_id, out_branch_handle, lora_id);
        last_forktree_status_ = s;
        return (s == gft::GdpForkStatus::Ok) ? HubStatus::Ok : HubStatus::ForkTreeError;
    }

    // Restore a resting INT8 RAG branch back into an active FP32 GDP-H3 state
    // + exact conv_k=4 ring.
    NC_LCTX8M_HOST HubStatus restore_rag_branch(
        uint32_t              node_id,
        float*                out_state_fp32,
        float*                out_conv_fp32 = nullptr,
        gft::RestoreMetadata* out_meta = nullptr)
    {
        if (!forktree_enabled_) return HubStatus::ForkTreeDisabled;
        const gft::GdpForkStatus s =
            forktree_.restore(node_id, out_state_fp32, out_conv_fp32, out_meta);
        last_forktree_status_ = s;
        return (s == gft::GdpForkStatus::Ok) ? HubStatus::Ok : HubStatus::ForkTreeError;
    }

    // Restore a resting INT8 RAG branch into an active BF16 GDP-H3 state buffer.
    NC_LCTX8M_HOST HubStatus restore_rag_branch_bf16(
        uint32_t              node_id,
        uint16_t*             out_state_bf16,
        float*                out_conv_fp32 = nullptr,
        gft::RestoreMetadata* out_meta = nullptr)
    {
        if (!forktree_enabled_) return HubStatus::ForkTreeDisabled;
        const gft::GdpForkStatus s =
            forktree_.restore_bf16(node_id, out_state_bf16, out_conv_fp32, out_meta);
        last_forktree_status_ = s;
        return (s == gft::GdpForkStatus::Ok) ? HubStatus::Ok : HubStatus::ForkTreeError;
    }

    NC_LCTX8M_HOST HubStatus release_rag_branch(gft::BranchHandle& handle) {
        if (!forktree_enabled_) return HubStatus::ForkTreeDisabled;
        const gft::GdpForkStatus s = forktree_.release_branch(handle);
        last_forktree_status_ = s;
        return (s == gft::GdpForkStatus::Ok) ? HubStatus::Ok : HubStatus::ForkTreeError;
    }

    NC_LCTX8M_HOST HubStatus release_rag_branch(uint32_t node_id) {
        if (!forktree_enabled_) return HubStatus::ForkTreeDisabled;
        const gft::GdpForkStatus s = forktree_.release_branch(node_id);
        last_forktree_status_ = s;
        return (s == gft::GdpForkStatus::Ok) ? HubStatus::Ok : HubStatus::ForkTreeError;
    }

    // Explicit Marconi value-based eviction (never evicts pinned, ref-counted,
    // ancestor, or protected_node_id nodes).
    NC_LCTX8M_HOST HubStatus evict_rag_marconi(
        gft::EvictionRecord* out_evicted = nullptr,
        uint32_t             protected_node_id = gft::kInvalidNodeId)
    {
        if (!forktree_enabled_) return HubStatus::ForkTreeDisabled;
        const gft::GdpForkStatus s =
            forktree_.evict_one_marconi(out_evicted, protected_node_id);
        last_forktree_status_ = s;
        return (s == gft::GdpForkStatus::Ok) ? HubStatus::Ok : HubStatus::ForkTreeError;
    }

    NC_LCTX8M_HOST HubStatus set_rag_branch_pinned(uint32_t node_id, bool pinned) noexcept {
        if (!forktree_enabled_) return HubStatus::ForkTreeDisabled;
        const gft::GdpForkStatus s = forktree_.set_pinned(node_id, pinned);
        last_forktree_status_ = s;
        return (s == gft::GdpForkStatus::Ok) ? HubStatus::Ok : HubStatus::ForkTreeError;
    }

    // ========================================================================
    // Direct Subsystem Accessors & Telemetry
    // ========================================================================

    [[nodiscard]] bool initialized() const noexcept { return initialized_; }
    [[nodiscard]] L3CacheMode l3_mode() const noexcept { return cfg_.l3_mode; }
    [[nodiscard]] const L3BudgetBreakdown& l3_budget() const noexcept { return last_budget_; }
    [[nodiscard]] const LongCtx8MHubConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] gft::GdpForkStatus last_forktree_status() const noexcept {
        return last_forktree_status_;
    }

    [[nodiscard]] vcw2::VCacheWave2Indexer* vcache() noexcept { return vcache_.get(); }
    [[nodiscard]] const vcw2::VCacheWave2Indexer* vcache() const noexcept { return vcache_.get(); }

    [[nodiscard]] hn::HashNeedleL3* hashneedle() noexcept { return hashneedle_.get(); }
    [[nodiscard]] const hn::HashNeedleL3* hashneedle() const noexcept { return hashneedle_.get(); }

    [[nodiscard]] hn::CopyGuardDSA* copyguard() noexcept {
        return copyguard_enabled_ ? &copyguard_ : nullptr;
    }
    [[nodiscard]] const hn::CopyGuardDSA* copyguard() const noexcept {
        return copyguard_enabled_ ? &copyguard_ : nullptr;
    }

    [[nodiscard]] uki::TokenMajorKvStore* kv_store() noexcept { return kv_store_.get(); }
    [[nodiscard]] const uki::TokenMajorKvStore* kv_store() const noexcept { return kv_store_.get(); }

    [[nodiscard]] uki::FreeKvDoubleBuffer* freekv_ring() noexcept { return freekv_ring_.get(); }
    [[nodiscard]] const uki::FreeKvDoubleBuffer* freekv_ring() const noexcept { return freekv_ring_.get(); }

    [[nodiscard]] uki::LockFreeClockCache* clock_cache() noexcept { return clock_cache_.get(); }
    [[nodiscard]] const uki::LockFreeClockCache* clock_cache() const noexcept { return clock_cache_.get(); }

    [[nodiscard]] uki::RetroInferV2TailCorrector* tail_corrector() noexcept {
        return tail_corrector_.get();
    }
    [[nodiscard]] const uki::RetroInferV2TailCorrector* tail_corrector() const noexcept {
        return tail_corrector_.get();
    }

    [[nodiscard]] gft::GdpForkTreePool* forktree() noexcept {
        return forktree_enabled_ ? &forktree_ : nullptr;
    }
    [[nodiscard]] const gft::GdpForkTreePool* forktree() const noexcept {
        return forktree_enabled_ ? &forktree_ : nullptr;
    }

    [[nodiscard]] const uint32_t* last_vcache_blocks(std::size_t layer) const noexcept {
        return (layer < kNumDsaLayers) ? vcache_out_blocks_[layer].data() : nullptr;
    }

    [[nodiscard]] LongCtx8MHubStats stats() const noexcept {
        LongCtx8MHubStats st{};
        st.budget = last_budget_;
        st.initialized = initialized_;
        st.queries_executed = queries_executed_;
        st.needle_hits = needle_hits_;
        st.copyguard_triggers = copyguard_triggers_;
        st.vcache_scans = vcache_scans_;
        st.union_gathers = union_gathers_;
        st.union_bypasses = union_bypasses_;
        st.kv_store_bytes = kv_store_ ? (kv_store_->storage_bytes() + kv_store_->bitmap_bytes()) : 0u;
        st.freekv_ring_bytes = freekv_ring_ ? freekv_ring_->total_bytes() : 0u;
        st.clock_cache_bytes = clock_cache_ ? clock_cache_->footprint_bytes() : 0u;
        st.tail_corrector_bytes = tail_corrector_ ? tail_corrector_->footprint_bytes() : 0u;
        if (clock_cache_) st.clock_stats = clock_cache_->stats();
        if (hashneedle_) st.hashneedle_stats = hashneedle_->stats();
        if (copyguard_enabled_) st.copyguard_stats = copyguard_.stats();
        if (forktree_enabled_) st.forktree_stats = forktree_.stats();
        return st;
    }

private:
    bool               initialized_ = false;
    LongCtx8MHubConfig cfg_{};
    L3BudgetBreakdown  last_budget_{};

    // Mutually exclusive L3 V-Cache engines.
    std::unique_ptr<vcw2::VCacheWave2Indexer> vcache_{};
    std::unique_ptr<hn::HashNeedleL3>         hashneedle_{};
    hn::CopyGuardDSA                          copyguard_{};
    bool                                      copyguard_enabled_ = false;

    // Unified token-major 1,920 B KV store + FreeKV double-buffer + CLOCK + tail LSE.
    std::unique_ptr<uki::TokenMajorKvStore>         kv_store_{};
    std::unique_ptr<uki::FreeKvDoubleBuffer>        freekv_ring_{};
    std::unique_ptr<uki::LockFreeClockCache>        clock_cache_{};
    std::unique_ptr<uki::RetroInferV2TailCorrector> tail_corrector_{};

    // GDP-ForkTree session/RAG branch pool.
    gft::GdpForkTreePool forktree_{};
    bool                 forktree_enabled_ = false;
    gft::GdpForkStatus   last_forktree_status_ = gft::GdpForkStatus::Ok;

    // Pre-allocated hot-path scratch buffers (zero allocations during query_step).
    std::array<std::vector<uint32_t>, kNumDsaLayers>                  vcache_out_blocks_{};
    std::array<std::array<uint32_t, kMaxMergedLayerIds>, kNumDsaLayers> merged_layer_ids_{};

    // Cumulative telemetry.
    uint64_t queries_executed_   = 0u;
    uint64_t needle_hits_        = 0u;
    uint64_t copyguard_triggers_ = 0u;
    uint64_t vcache_scans_       = 0u;
    uint64_t union_gathers_      = 0u;
    uint64_t union_bypasses_     = 0u;
};

} // namespace hf::nemochonk::longctx_8m_hub
