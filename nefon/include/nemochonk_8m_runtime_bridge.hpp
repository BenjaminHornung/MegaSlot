#pragma once

// ============================================================================
// Wave-7D #3: Unified End-to-End 1M -> 8M Runtime Pipeline Orchestrator
// ----------------------------------------------------------------------------
// Header-only C++20, zero GPU/CUDA/HIP dependencies, ASan/UBSan clean.
//
// Wires together the 4 individually verified Nemochonk building blocks:
//   1. nemochonk_eden_kv.hpp           (EDEN-unbiased 196 B/tok WHT K4V2)
//   2. nemochonk_lazy_kv_bridge.hpp     (15 GiB pageable DDR5 + 32 MiB pinned
//                                        ping-pong staging + TombstoneBitmap)
//   3. nemochonk_lazy_kv_slot_remap.hpp (zero-kernel-rewrite [0,8M)->Hot-KV
//                                        VRAM slot LRU remapper, 30 MiB VRAM)
//   4. nemochonk_longctx_accel.hpp      (SuccessorInjectionTracker +
//                                        SidCacheWorkingSet + SplitOrvqCertPruner)
//
// Safety invariants:
//   - Workstation 8M budget guard:
//       VRAM_extra <= 600 MiB (L1 Split-ORVQ + Hot-KV + SID-Cache)
//       Pageable DDR5 <= 16 GiB (8L * 8M * 196 B = 12.25 GiB; 240 B = 15.00 GiB)
//       Pinned staging <= 64 MiB (default 2 x 16 MiB = 32 MiB)
//   - Tombstoned tokens are never staged (0 DMA) and never served as hits.
//   - rollback_to(new_seq_len) & tombstone_range(lo, hi) atomically advance
//     epoch, invalidate Hot-KV LRU slots, clear stale SID-Cache state, and
//     prune SuccessorInjectionTracker peaks >= new_seq_len (or in [lo, hi)).
//   - rollback_to() rebuilds the opt-in causal prefill bucket index from the
//     surviving pool rows; tombstoned tokens are filtered at query time.
//
// Paket #7 (W8-2) upgrades:
//   - plan_decode_wave: opt-in certified Top-K pruning (cert_prune_topk > 0) using
//     SpectralBand4Layout {3,9,28,88} residuals + the feasible-16-pattern joint
//     signed-ReLU bound (0 FN, <= naive UB) -> pruned rows are never staged.
//   - prefill_screen_causal_topk: opt-in CausalContentBucketScreener (M_c = sqrt(L))
//     sub-quadratic causal Top-K with 0 future leakage / 0 FN.
//   - layer_adaptive_budget_report: P1.8 asymmetric 8-layer rows (mean 169.00 B/tok/L).
// ============================================================================

#include "nemochonk_eden_kv.hpp"
#include "nemochonk_lazy_kv_bridge.hpp"
#include "nemochonk_lazy_kv_slot_remap.hpp"
#include "nemochonk_longctx_accel.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace hf {
namespace nemochonk {
namespace rt8m {

using HotKvSlotRemapper = hf::nemochonk::LazyKvSlotRemapper;

// ----------------------------------------------------------------------------
// Configuration & Budget Accounting
// ----------------------------------------------------------------------------

inline constexpr size_t kEdenK4V2RowBytes          = sizeof(eden_kv::EdenK4V2Slot); // 196 B
inline constexpr double kDefaultMaxVramExtraMiB    = 600.0;
inline constexpr double kDefaultMaxDdr5GiB         = 16.0;
inline constexpr double kDefaultMaxPinnedMiB       = 64.0;
inline constexpr size_t kDefaultMaxPoolTotalBytes  = 16ULL * kLazyKvGiB;
inline constexpr size_t kCausalPrefillIndexMaxFp32Tokens = 1048576ULL; // 1M cap (4.03 GiB @ 8L)

// Storage precision model for the opt-in CausalContentBucketScreener index.
// Note: the underlying CausalContentBucketScreener currently stores FP32 keys
// (516 B/key/layer = 32.25 GiB @ 8M x 8L); Fp16/Int8 provide exact projected
// budget accounting for the compact representation.
enum class CausalPrefillIndexPrecision : uint8_t {
    Fp32 = 0, // 128 * 4 + 4 = 516 B/key/layer (32.25 GiB @ 8M x 8L)
    Fp16 = 1, // 128 * 2 + 4 = 260 B/key/layer (16.25 GiB @ 8M x 8L)
    Int8 = 2, // 128 * 1 + 4 = 132 B/key/layer ( 8.25 GiB @ 8M x 8L)
};

inline constexpr size_t causal_prefill_index_bytes_per_key(
    CausalPrefillIndexPrecision prec) noexcept
{
    constexpr size_t kDim = longctx_accel::SplitOrvqCertPruner::kHeadDim; // 128
    switch (prec) {
        case CausalPrefillIndexPrecision::Fp16: return kDim * 2ULL + sizeof(uint32_t); // 260 B
        case CausalPrefillIndexPrecision::Int8: return kDim * 1ULL + sizeof(uint32_t); // 132 B
        case CausalPrefillIndexPrecision::Fp32:
        default:                                return kDim * 4ULL + sizeof(uint32_t); // 516 B
    }
}

// ----------------------------------------------------------------------------
// Paket #7 P1.8: Layer-Adaptive EDEN Row Budget (asymmetric 8-layer allocation)
// ----------------------------------------------------------------------------
// L0-L3, L5-L6: 172 B | L4: 156 B | L7: 164 B  ->  mean 1352/8 = 169.00 B/tok/L
//   8,388,608 tok x 8 L x 169 B = 11,348,871,168 B = 10.5625 GiB (vs 12.25 GiB @ 196 B, -13.8%)
inline constexpr std::array<uint16_t, 8> kLayerAdaptiveRowBytes = {
    172u, 172u, 172u, 172u, 156u, 172u, 172u, 164u};
inline constexpr size_t kLayerAdaptiveNumLayers = kLayerAdaptiveRowBytes.size();

inline constexpr double layer_adaptive_mean_row_bytes(size_t num_layers) noexcept {
    double sum = 0.0;
    for (size_t l = 0; l < num_layers; ++l) {
        sum += static_cast<double>(kLayerAdaptiveRowBytes[l % kLayerAdaptiveNumLayers]);
    }
    return (num_layers == 0ULL) ? 0.0 : sum / static_cast<double>(num_layers);
}
static_assert(layer_adaptive_mean_row_bytes(8) == 169.0, "Paket #7 P1.8 mean must be 169.00 B/tok/L");

// R12-1 Opus 5.6: KL-rebalanced L1 layer-adaptive row-bytes preset (iso-budget 169.00 B/tok/L).
// Shifts +8 B to L1 (172 -> 180 B, highest KL sensitivity) from interior layers L3/L5 (172 -> 168 B).
// Legacy kLayerAdaptiveRowBytes remains untouched for backward compatibility & existing static_asserts.
inline constexpr std::array<uint16_t, 8> kLayerAdaptiveRowBytesOpus7 = {
    172u, 180u, 172u, 168u, 156u, 168u, 172u, 164u};

inline constexpr double layer_adaptive_opus7_mean_row_bytes(size_t num_layers) noexcept {
    double sum = 0.0;
    for (size_t l = 0; l < num_layers; ++l) {
        sum += static_cast<double>(kLayerAdaptiveRowBytesOpus7[l % kLayerAdaptiveNumLayers]);
    }
    return (num_layers == 0ULL) ? 0.0 : sum / static_cast<double>(num_layers);
}
static_assert(layer_adaptive_opus7_mean_row_bytes(8) == 169.0, "Opus 7 KL-rebalanced mean must be 169.00 B/tok/L");
static_assert(kLayerAdaptiveRowBytesOpus7[1] > kLayerAdaptiveRowBytes[1], "Opus 7 must increase L1 budget");

struct EightMRuntimeConfig {
    int      num_dsa_layers        = kLazyKvDefaultTrunkDsaLayers; // 8 trunk DSA layers
    size_t   max_seq_tokens        = kLazyKvSeqTier8M;             // 8,388,608 tokens
    size_t   chunk_tokens          = kLazyKvDefaultChunkTokens;    // 262,144 tok/chunk
    size_t   hot_slots_per_layer   = kLazyKvSlotRemapDefaultSlots; // 16,384 slots/layer
    size_t   max_pinned_per_layer  = 0ULL;
    size_t   max_verify_rows       = 7ULL;                         // M <= 7 (e.g. M=4)
    size_t   max_topk_per_row      = kLazyKvBridgeMaxTopKPerRow;   // K <= 2048
    size_t   half_buffer_bytes     = kLazyKvBridgeDefaultHalfBytes;// 16 MiB x 2 = 32 MiB
    bool     use_eden_196b         = true;                         // true -> 196 B, false -> 240 B
    size_t   row_bytes             = kEdenK4V2RowBytes;            // 196 B (or 240 B)
    size_t   sharp_heads_per_layer = longctx_accel::SuccessorInjectionTracker::kDefaultSharpHeads;
    uint32_t successor_window_w    = 2u;
    uint64_t eden_seed             = eden_kv::kDefaultSeed;
    double   pcie_bandwidth_gbs    = kLazyKvBridgeDefaultPcieGBs;  // 24 GB/s
    double   max_vram_extra_mib    = kDefaultMaxVramExtraMiB;      // <= 600 MiB
    double   max_ddr5_gib          = kDefaultMaxDdr5GiB;           // <= 16 GiB
    double   max_pinned_mib        = kDefaultMaxPinnedMiB;         // <= 64 MiB
    size_t   max_pool_total_bytes  = kDefaultMaxPoolTotalBytes;    // 16 GiB hard cap
    bool     use_thp_hint          = false;                        // Safe in tests & containers
    bool     init_tombstone_bitmap = true;
    // Paket #7 (W8-2) opt-ins (0/false -> byte-identical legacy behavior).
    // cert_prune_topk: >0 enables B*=4 + feasible-16-pattern certified Top-K pruning in plan_decode_wave
    //   (per row: tau_k = K-th largest certified lower bound; S_ub < tau_k => never staged, 0 FN).
    // causal_prefill_index: per-layer CausalContentBucketScreener (P6) for prefill_screen_causal_topk.
    //   R11-1 guard: the CPU index currently stores float32 keys (516 B/key/layer = 32.25 GiB @ 8M x 8L),
    //   so init() rejects enabling it when max_seq_tokens > kCausalPrefillIndexMaxFp32Tokens (1M).
    //   causal_prefill_index_precision reports exact projected bytes for Fp32/Fp16/Int8 in budget reports.
    size_t   cert_prune_topk        = 0ULL;
    bool     causal_prefill_index   = false;
    size_t   causal_prefill_buckets = 0ULL;   // 0 -> ceil(sqrt(max_seq_tokens)) (M_c = sqrt(L))
    CausalPrefillIndexPrecision causal_prefill_index_precision = CausalPrefillIndexPrecision::Fp32;
};

struct EightMBudgetReport {
    bool   valid                  = false;
    size_t max_ctx_tokens         = 0;
    int    num_dsa_layers         = 0;
    size_t row_bytes              = 0;
    double l1_split_orvq_vram_mib = 0.0;
    double hot_kv_vram_mib        = 0.0;
    double sid_cache_vram_mib     = 0.0;
    double total_vram_extra_mib   = 0.0;
    double pinned_staging_mib     = 0.0;
    double tombstone_bitmap_mib   = 0.0;
    double causal_prefill_index_ddr5_gib = 0.0;
    double pageable_ddr5_gib      = 0.0;
    bool   vram_safe              = false;
    bool   ddr5_safe              = false;
    bool   pinned_safe            = false;
    bool   causal_prefill_index_safe = true;
    bool   all_safe               = false;
};

// Paket #7 P1.8 layer-adaptive DDR5 model (companion to EightMBudgetReport; VRAM/pinned
// fields mirror budget_report() except Hot-KV, which stages the same shorter rows).
struct EightMLayerAdaptiveBudgetReport {
    bool   valid                     = false;
    size_t max_ctx_tokens            = 0;
    int    num_dsa_layers            = 0;
    std::array<uint16_t, kLayerAdaptiveNumLayers> layer_row_bytes = kLayerAdaptiveRowBytes;
    double mean_row_bytes            = 0.0;                       // 169.00 B/tok/L @ 8 layers
    double pageable_ddr5_gib         = 0.0;                       // 10.5625 GiB @ 8M x 8 L
    double causal_prefill_index_ddr5_gib = 0.0;
    double baseline_row_bytes        = static_cast<double>(kEdenK4V2RowBytes); // 196 B (cfg.row_bytes)
    double baseline_ddr5_gib         = 0.0;                       // 12.25 GiB @ 8M x 8 L
    double ddr5_saved_gib            = 0.0;                       // 1.6875 GiB
    double ddr5_reduction_pct        = 0.0;                       // 13.78 %
    double l1_split_orvq_vram_mib    = 0.0;
    double hot_kv_vram_mib           = 0.0;
    double sid_cache_vram_mib        = 0.0;
    double total_vram_extra_mib      = 0.0;
    double pinned_staging_mib        = 0.0;
    double tombstone_bitmap_mib      = 0.0;
    bool   vram_safe                 = false;
    bool   ddr5_safe                 = false;
    bool   pinned_safe               = false;
    bool   causal_prefill_index_safe = true;
    bool   all_safe                  = false;
};

// ----------------------------------------------------------------------------
// Per-Wave Plan Output
// ----------------------------------------------------------------------------

struct WavePlanResult {
    bool     ok                        = false;
    bool     sid_skip_triggered        = false;
    int32_t  layer                     = -1;
    uint32_t wave_m                    = 0u;
    uint32_t seq_len                   = 0u;
    uint64_t epoch                     = 0ULL;
    size_t   raw_candidate_count       = 0ULL;
    size_t   injected_candidate_count  = 0ULL;
    size_t   tombstoned_filtered_count = 0ULL;
    size_t   missing_filtered_count    = 0ULL;
    size_t   unique_fetch_count        = 0ULL;
    double   wave_dedup_reuse_ratio    = 0.0;
    size_t   hot_kv_hits               = 0ULL;
    size_t   hot_kv_misses             = 0ULL;
    size_t   pcie_bytes_staged         = 0ULL;
    double   hot_kv_hit_rate           = 0.0;
    // Paket #7 certified Top-K pruning accounting (all zero when cert_prune_topk == 0).
    size_t   cert_prune_target_k       = 0ULL;
    size_t   cert_candidates_scored    = 0ULL;
    size_t   cert_pruned_count         = 0ULL;   // provably outside the row's exact Top-K (0 FN), never staged
    size_t   cert_ub_le_naive_count    = 0ULL;   // S_ub <= naive per-head UB (must equal cert_candidates_scored)

    std::vector<uint32_t>        merged_candidates;   // Deduplicated after inject + filter
    std::vector<uint32_t>        unique_fetch_tokens; // Sorted ascending across M-token wave
    std::vector<uint32_t>        staging_miss_tokens; // Exact minimal PCIe H2D staging list
    std::vector<int32_t>         vram_slots;          // Parallel to unique_fetch_tokens
    std::vector<StagingCopyDesc> copy_descs;          // Exact H2D descriptors in staging buffer
};

// ----------------------------------------------------------------------------
// EightMRuntimePipeline
// ----------------------------------------------------------------------------

class EightMRuntimePipeline {
public:
    // Paket #7 certified-pruning band layout: B*=4 {3,9,28,88} (max within-band condition
    // number 17.52 -> 3.24 on the D=128 power-law spectrum) drives the Split-ORVQ residual
    // norms used by plan_decode_wave's certified Top-K pruning path.
    using CertBandLayout = longctx_accel::SplitOrvqCertPruner::SpectralBand4Layout;
    using CertKeyVec     = longctx_accel::CausalContentBucketScreener::KeyVec;
    using CertScoredTok  = longctx_accel::CausalContentBucketScreener::ScoredToken;
    using CertQueryStats = longctx_accel::CausalContentBucketScreener::QueryStats;
    static_assert(CertBandLayout::is_valid(), "B*=4 {3,9,28,88} band layout must partition 128 dims");
    static_assert(CertBandLayout::kBandWidths == std::array<size_t, 4>{3, 9, 28, 88});
    static_assert(eden_kv::kHeadDim == 2ULL * longctx_accel::SplitOrvqCertPruner::kHeadDim,
                  "EDEN K row (256-d) must fold onto the 128-d DSA indexer key");
    // 128-d DSA indexer key (4 heads x 128, the key space of the longctx_accel components)
    // derived from the 256-d EDEN K row by an energy-preserving half-fold:
    //   k128[d] = (k256[d] + k256[d + 128]) / sqrt(2)
    // All certified bounds and causal screens are defined on this key, so 0-FN holds exactly
    // against brute force over the same mapping.
    // shortcut: indexer key = half-fold of the EDEN K row; replace with the real DSA indexer K
    //           (128-d) once the kernel-side indexer path is wired (bounds are mapping-agnostic).
    static void index_key_from_eden(const float* k_eden, CertKeyVec& k_idx) noexcept {
        constexpr size_t H = longctx_accel::SplitOrvqCertPruner::kHeadDim; // 128
        constexpr float kInvSqrt2 = 0.70710678118654752440f;
        for (size_t d = 0ULL; d < H; ++d) {
            k_idx[d] = (k_eden[d] + k_eden[d + H]) * kInvSqrt2;
        }
    }

    EightMRuntimePipeline() = default;

    EightMRuntimePipeline(const EightMRuntimePipeline&) = delete;
    EightMRuntimePipeline& operator=(const EightMRuntimePipeline&) = delete;

    bool init(const EightMRuntimeConfig& cfg) {
        release();

        if (cfg.num_dsa_layers <= 0 ||
            cfg.max_seq_tokens == 0ULL ||
            cfg.chunk_tokens == 0ULL ||
            cfg.hot_slots_per_layer == 0ULL ||
            cfg.max_pinned_per_layer > cfg.hot_slots_per_layer ||
            cfg.max_verify_rows == 0ULL ||
            cfg.max_verify_rows > kLazyKvMaxWaveVerifySlots ||
            cfg.max_topk_per_row == 0ULL ||
            cfg.half_buffer_bytes == 0ULL ||
            cfg.pcie_bandwidth_gbs <= 0.0) {
            return false;
        }

        // R11-1 guard: reject enabling the CPU FP32 causal prefill index above 1M tokens
        // (8L x 8M x 516 B = 32.25 GiB host RAM trap).
        if (cfg.causal_prefill_index &&
            cfg.max_seq_tokens > kCausalPrefillIndexMaxFp32Tokens) {
            return false;
        }

        const size_t effective_row_bytes =
            (cfg.row_bytes != 0ULL)
                ? cfg.row_bytes
                : (cfg.use_eden_196b ? kEdenK4V2RowBytes : kLazyKvBridgeK4V2RowBytes);

        if (effective_row_bytes < kEdenK4V2RowBytes ||
            effective_row_bytes > static_cast<size_t>(std::numeric_limits<uint16_t>::max())) {
            return false;
        }

        cfg_ = cfg;
        cfg_.row_bytes = effective_row_bytes;

        // Enforce strict intra-wave slot guard: max_M * max_K <= S - max_pinned.
        size_t max_wave_per_layer = 0ULL;
        if (lazy_kv_mul_overflow(cfg_.max_verify_rows, cfg_.max_topk_per_row, &max_wave_per_layer) ||
            max_wave_per_layer > (cfg_.hot_slots_per_layer - cfg_.max_pinned_per_layer)) {
            return false;
        }

        // 1. Initialize pageable DDR5 chunked pool (0 bytes allocated until first append!).
        LazyChunkedKvPoolConfig pool_cfg{};
        pool_cfg.num_layers           = cfg_.num_dsa_layers;
        pool_cfg.chunk_tokens         = cfg_.chunk_tokens;
        pool_cfg.row_bytes            = cfg_.row_bytes;
        pool_cfg.row_stride_bytes     = cfg_.row_bytes;
        pool_cfg.cacheline_align_rows = false;
        pool_cfg.max_seq_tokens       = cfg_.max_seq_tokens;
        pool_cfg.max_total_bytes      = cfg_.max_pool_total_bytes;
        pool_cfg.use_thp_hint         = cfg_.use_thp_hint;
        if (!pool_.init(pool_cfg)) {
            release();
            return false;
        }

        // 2. Initialize Hot-KV VRAM LRU tracker.
        HotKvLruConfig lru_cfg{};
        lru_cfg.num_layers           = cfg_.num_dsa_layers;
        lru_cfg.slots_per_layer      = cfg_.hot_slots_per_layer;
        lru_cfg.max_pinned_per_layer = cfg_.max_pinned_per_layer;
        lru_cfg.row_bytes            = cfg_.row_bytes;
        if (!tracker_.init(lru_cfg)) {
            release();
            return false;
        }

        // 3. Initialize 32 MiB double-buffered ping-pong staging bridge.
        LazyKvBridgeConfig bridge_cfg{};
        bridge_cfg.num_dsa_layers       = cfg_.num_dsa_layers;
        bridge_cfg.row_bytes            = cfg_.row_bytes;
        bridge_cfg.row_stride_bytes     = cfg_.row_bytes;
        bridge_cfg.max_seq_tokens       = cfg_.max_seq_tokens;
        bridge_cfg.half_buffer_bytes    = cfg_.half_buffer_bytes;
        bridge_cfg.hot_slots_per_layer  = cfg_.hot_slots_per_layer;
        bridge_cfg.max_verify_rows      = cfg_.max_verify_rows;
        bridge_cfg.max_topk_per_row     = cfg_.max_topk_per_row;
        bridge_cfg.pcie_bandwidth_gbs   = cfg_.pcie_bandwidth_gbs;
        bridge_cfg.allocate_staging_buf = true;
        if (!bridge_.init(bridge_cfg)) {
            release();
            return false;
        }

        // 4. Initialize zero-kernel-rewrite Hot-KV slot remapper.
        LazyKvSlotRemapConfig remap_cfg{};
        remap_cfg.num_dsa_layers       = cfg_.num_dsa_layers;
        remap_cfg.max_verify_rows      = cfg_.max_verify_rows;
        remap_cfg.max_topk_per_row     = cfg_.max_topk_per_row;
        remap_cfg.hot_slots_per_layer  = cfg_.hot_slots_per_layer;
        remap_cfg.max_pinned_per_layer = cfg_.max_pinned_per_layer;
        remap_cfg.row_bytes            = cfg_.row_bytes;
        remap_cfg.half_buffer_bytes    = cfg_.half_buffer_bytes;
        if (!remapper_.init(remap_cfg)) {
            release();
            return false;
        }

        // 5. Initialize TombstoneBitmap (lazy size; grows as tokens are appended).
        tombstones_ = tombstone_journal::TombstoneBitmap(0ULL);
        if (cfg_.init_tombstone_bitmap) {
            tombstones_.reserve(std::min(cfg_.max_seq_tokens, size_t{1048576ULL}));
        }

        // 6. Initialize Long-Context Accelerator components.
        successor_ = longctx_accel::SuccessorInjectionTracker(
            static_cast<size_t>(cfg_.num_dsa_layers),
            cfg_.sharp_heads_per_layer,
            longctx_accel::SuccessorInjectionTracker::kMaxPointers);
        sid_cache_ = longctx_accel::SidCacheWorkingSet(
            static_cast<size_t>(cfg_.num_dsa_layers));
        sid_layer_valid_.assign(static_cast<size_t>(cfg_.num_dsa_layers), false);

        // 7. Precompute deterministic per-layer EDEN Rademacher signs for K and V.
        const size_t L = static_cast<size_t>(cfg_.num_dsa_layers);
        k_signs_.resize(L);
        v_signs_.resize(L);
        for (size_t l = 0ULL; l < L; ++l) {
            k_signs_[l] = eden_kv::make_rademacher_signs(
                static_cast<uint32_t>(l), eden_kv::kRoleKey, cfg_.eden_seed);
            v_signs_[l] = eden_kv::make_rademacher_signs(
                static_cast<uint32_t>(l), eden_kv::kRoleValue, cfg_.eden_seed);
        }

        // 8. Reserve scratch buffers to avoid churn in decode waves.
        scratch_row_merged_.reserve(cfg_.max_topk_per_row + 128ULL);
        scratch_wave_lists_.resize(cfg_.max_verify_rows);
        for (auto& lst : scratch_wave_lists_) {
            lst.reserve(cfg_.max_topk_per_row + 128ULL);
        }
        scratch_row_buf_.assign(cfg_.row_bytes, 0u);

        scratch_k_idx_.fill(0.0f);

        // 9. Paket #7 P6 opt-in causal content-clustered prefill index (M_c = ceil(sqrt(L)) buckets/layer).
        screeners_.clear();
        causal_prefill_buckets_ = 0ULL;
        if (cfg_.causal_prefill_index) {
            causal_prefill_buckets_ = (cfg_.causal_prefill_buckets > 0ULL)
                ? cfg_.causal_prefill_buckets
                : longctx_accel::CausalContentBucketScreener::recommended_bucket_count(cfg_.max_seq_tokens);
            screeners_.reserve(L);
            for (size_t l = 0ULL; l < L; ++l) {
                screeners_.emplace_back(causal_prefill_buckets_);
            }
        }
        epoch_       = 1ULL;
        active_buf_  = 0u;
        initialized_ = true;
        return true;
    }

    void release() noexcept {
        remapper_.release();
        bridge_.release();
        pool_.release_all_chunks();
        tombstones_ = tombstone_journal::TombstoneBitmap(0ULL);
        sid_layer_valid_.clear();
        k_signs_.clear();
        v_signs_.clear();
        scratch_row_merged_.clear();
        scratch_wave_lists_.clear();
        scratch_row_buf_.clear();
        screeners_.clear();
        causal_prefill_buckets_ = 0ULL;
        nope_slot_multiplicities_.clear();
        nope_slot_logit_biases_.clear();
        epoch_       = 0ULL;
        active_buf_  = 0u;
        initialized_ = false;
    }

    bool is_initialized() const noexcept { return initialized_; }
    uint64_t epoch() const noexcept { return epoch_; }
    const EightMRuntimeConfig& config() const noexcept { return cfg_; }

    size_t active_seq_len(int layer) const noexcept {
        if (!initialized_ || layer < 0 || layer >= cfg_.num_dsa_layers) return 0ULL;
        return pool_.active_seq_len(static_cast<size_t>(layer));
    }
    size_t active_seq_len() const noexcept {
        return initialized_ ? pool_.active_seq_len() : 0ULL;
    }

    // Read-only / controlled component accessors for diagnostics & integration.
    const LazyChunkedKvPool& pool() const noexcept { return pool_; }
    const HotKvLruTracker& tracker() const noexcept { return tracker_; }
    const LazyKvBridge& bridge() const noexcept { return bridge_; }
    const HotKvSlotRemapper& remapper() const noexcept { return remapper_; }
    const tombstone_journal::TombstoneBitmap& tombstones() const noexcept { return tombstones_; }
    const longctx_accel::SuccessorInjectionTracker& successor_tracker() const noexcept {
        return successor_;
    }
    const longctx_accel::SidCacheWorkingSet& sid_cache() const noexcept { return sid_cache_; }

    // ------------------------------------------------------------------------
    // Step 1: Prefill / Append Token (EDEN WHT K4V2 quant -> DDR5 + live mark)
    // ------------------------------------------------------------------------
    bool prefill_append_token(int layer,
                              uint32_t tok_pos,
                              const float* k_fp32,
                              const float* v_fp32) {
        if (!initialized_ || k_fp32 == nullptr || v_fp32 == nullptr ||
            layer < 0 || layer >= cfg_.num_dsa_layers ||
            static_cast<size_t>(tok_pos) >= cfg_.max_seq_tokens) {
            return false;
        }

        eden_kv::EdenK4V2Slot slot{};
        const size_t l_idx = static_cast<size_t>(layer);
        // Overwriting an already-present row invalidates this layer's causal prefill index
        // (stale key under the same token id) -> it is rebuilt from the pool below.
        const bool had_row = (pool_.row_ptr(layer, static_cast<size_t>(tok_pos)) != nullptr);
        eden_kv::pack_k4(k_fp32, slot, k_signs_[l_idx]);
        eden_kv::pack_v2(v_fp32, slot, v_signs_[l_idx]);

        const bool ok = (cfg_.row_bytes == kEdenK4V2RowBytes)
            ? pool_.write_row(layer, static_cast<size_t>(tok_pos), &slot, kEdenK4V2RowBytes)
            : [&]() {
                  std::memset(scratch_row_buf_.data(), 0, cfg_.row_bytes);
                  std::memcpy(scratch_row_buf_.data(), &slot, kEdenK4V2RowBytes);
                  return pool_.write_row(layer, static_cast<size_t>(tok_pos),
                                         scratch_row_buf_.data(), cfg_.row_bytes);
              }();
        if (!ok) {
            return false;
        }

        // Ensure TombstoneBitmap covers [0, tok_pos + 1). Newly grown bits are 0 (live).
        if (static_cast<size_t>(tok_pos) >= tombstones_.num_tokens()) {
            tombstones_.resize(static_cast<size_t>(tok_pos) + 1ULL);
        }
        if (!screeners_.empty()) {
            if (had_row) {
                rebuild_screener(l_idx);
            } else {
                // Index the exact key the indexer will score: the 128-d DSA indexer key
                // derived from the EDEN K4 dequantized row.
                eden_kv::unpack_k4(slot, k_signs_[l_idx], scratch_k_eden_.data());
                index_key_from_eden(scratch_k_eden_.data(), scratch_k_idx_);
                screeners_[l_idx].insert(tok_pos, scratch_k_idx_);
            }
        }
        return true;
    }

    bool read_eden_slot(int layer,
                        uint32_t tok_pos,
                        eden_kv::EdenK4V2Slot& out_slot) const noexcept {
        if (!initialized_ || layer < 0 || layer >= cfg_.num_dsa_layers ||
            static_cast<size_t>(tok_pos) >= cfg_.max_seq_tokens) {
            return false;
        }
        if (tombstones_.is_dead(static_cast<size_t>(tok_pos))) {
            return false;
        }
        const uint8_t* ptr = pool_.row_ptr(layer, static_cast<size_t>(tok_pos));
        if (ptr == nullptr) {
            return false;
        }
        std::memcpy(&out_slot, ptr, kEdenK4V2RowBytes);
        return true;
    }

    bool read_and_unpack_kv(int layer,
                            uint32_t tok_pos,
                            float* k_out,
                            float* v_out) const noexcept {
        if (k_out == nullptr || v_out == nullptr) return false;
        eden_kv::EdenK4V2Slot slot{};
        if (!read_eden_slot(layer, tok_pos, slot)) {
            return false;
        }
        const size_t l_idx = static_cast<size_t>(layer);
        eden_kv::unpack_k4(slot, k_signs_[l_idx], k_out);
        eden_kv::unpack_v2(slot, v_signs_[l_idx], v_out);
        return true;
    }

    // ------------------------------------------------------------------------
    // Step 1b (Paket #7 P6): Causal Content-Clustered Prefill Screening (opt-in)
    // ------------------------------------------------------------------------
    // Exact causal Top-K over live tokens t <= t_q via the per-layer
    // CausalContentBucketScreener (M_c = ceil(sqrt(L)) buckets, certified bucket pruning,
    // sub-quadratic scans). 0 future leakage, 0 FN vs brute force. Tombstoned tokens are
    // never returned: when dead_in_prefix > 0, query_topk uses adaptive widening capped at
    // max(4*k, k+64) initially (doubling only if fewer than k live tokens appear in the top
    // slice) to avoid the 114.5x-367x k_fetch blowup while remaining mathematically exact.
    // Returns false if the index is disabled (cfg.causal_prefill_index == false) or args are invalid.
    bool prefill_screen_causal_topk(
        int layer,
        uint32_t t_q,
        size_t top_k,
        const longctx_accel::SidCacheWorkingSet::QueryVec& q,
        const longctx_accel::SidCacheWorkingSet::WeightVec& w,
        std::vector<CertScoredTok>& out_topk,
        CertQueryStats* out_stats = nullptr,
        size_t* out_dead_filtered = nullptr,
        size_t* out_k_fetch = nullptr) const {
        out_topk.clear();
        if (out_stats) *out_stats = CertQueryStats{};
        if (out_dead_filtered) *out_dead_filtered = 0ULL;
        if (out_k_fetch) *out_k_fetch = 0ULL;
        if (!initialized_ || layer < 0 || layer >= cfg_.num_dsa_layers ||
            static_cast<size_t>(layer) >= screeners_.size()) {
            return false;
        }

        const size_t causal_avail = static_cast<size_t>(t_q) + 1ULL;
        const size_t k = std::min(top_k, causal_avail);
        if (k == 0ULL) {
            return true;
        }

        const size_t prefix = std::min(causal_avail, tombstones_.num_tokens());
        const size_t dead_in_prefix = tombstones_.count_dead_in_range(0ULL, prefix);
        const size_t live_in_prefix = causal_avail - dead_in_prefix;
        const size_t k_eff = std::min(k, live_in_prefix);
        if (k_eff == 0ULL) {
            if (out_dead_filtered) *out_dead_filtered = dead_in_prefix;
            return true;
        }

        const size_t max_needed = std::min(k_eff + dead_in_prefix, causal_avail);
        const auto& screener = screeners_[static_cast<size_t>(layer)];
        if (dead_in_prefix == 0ULL) {
            screener.query_topk(t_q, k_eff, q, w, out_topk, out_stats);
            if (out_k_fetch) *out_k_fetch = k_eff;
            return true;
        }

        // Safe adaptive k_fetch cap: start small to eliminate dead-ratio blowup,
        // widen geometrically only if the top-k_try window did not yield k_eff live tokens.
        const size_t soft_cap = std::max<size_t>(k_eff * 4ULL, k_eff + 64ULL);
        size_t k_try = std::min(max_needed, soft_cap);
        size_t dead_filtered = 0ULL;
        size_t last_k_fetch = 0ULL;
        for (;;) {
            last_k_fetch = k_try;
            screener.query_topk(t_q, k_try, q, w, out_topk, out_stats);
            const size_t raw_returned = out_topk.size();

            size_t w_idx = 0ULL;
            for (size_t i = 0ULL; i < raw_returned; ++i) {
                if (!tombstones_.is_dead(static_cast<size_t>(out_topk[i].token_id))) {
                    out_topk[w_idx++] = out_topk[i];
                }
            }
            dead_filtered = raw_returned - w_idx;
            out_topk.resize(std::min(w_idx, k_eff));

            if (w_idx >= k_eff || k_try >= max_needed || raw_returned < k_try ||
                out_topk.size() == live_in_prefix) {
                break;
            }
            const size_t next_try = (k_try > max_needed / 2ULL) ? max_needed : (k_try * 2ULL);
            k_try = (next_try <= k_try) ? max_needed : next_try;
        }
        if (out_dead_filtered) *out_dead_filtered = dead_filtered;
        if (out_k_fetch) *out_k_fetch = last_k_fetch;
        return true;
    }

    bool causal_prefill_index_enabled() const noexcept { return !screeners_.empty(); }
    size_t causal_prefill_bucket_count() const noexcept { return causal_prefill_buckets_; }
    size_t causal_prefill_index_keys(int layer) const noexcept {
        if (layer < 0 || static_cast<size_t>(layer) >= screeners_.size()) return 0ULL;
        return screeners_[static_cast<size_t>(layer)].num_keys();
    }

    // ------------------------------------------------------------------------
    // SID-Cache & SuccessorInjection configuration helpers
    // ------------------------------------------------------------------------
    void configure_sid_layer(
        int layer,
        const std::vector<uint32_t>& cached_indices,
        const std::vector<uint32_t>& pinned_norm_ids,
        float tau_ext,
        float r_max_outside,
        const longctx_accel::SidCacheWorkingSet::QueryVec& q_0,
        const longctx_accel::SidCacheWorkingSet::WeightVec& w_0) {
        if (!initialized_ || layer < 0 || layer >= cfg_.num_dsa_layers) return;
        sid_cache_.configure_layer(
            static_cast<size_t>(layer),
            cached_indices,
            pinned_norm_ids,
            tau_ext,
            r_max_outside,
            q_0,
            w_0);
        sid_layer_valid_[static_cast<size_t>(layer)] =
            sid_cache_.layer_state(static_cast<size_t>(layer)).initialized;
    }

    void record_wave_peaks(int layer,
                           size_t head,
                           const std::vector<uint32_t>& top_positions) {
        if (!initialized_ || layer < 0 || layer >= cfg_.num_dsa_layers) return;
        const size_t layer_len = pool_.active_seq_len(static_cast<size_t>(layer));
        std::vector<uint32_t> live_peaks;
        live_peaks.reserve(top_positions.size());
        for (uint32_t p : top_positions) {
            if (static_cast<size_t>(p) < layer_len &&
                !tombstones_.is_dead(static_cast<size_t>(p))) {
                live_peaks.push_back(p);
            }
        }
        if (!live_peaks.empty()) {
            successor_.record_wave_peaks(static_cast<size_t>(layer), head, live_peaks);
        }
    }

    // ------------------------------------------------------------------------
    // Step 2: Plan Decode Wave (SID gate -> SuccessorInject -> Tombstone ->
    //         M-wave KV Dedup -> Hot-KV VRAM Slot Remap & Staging List)
    // ------------------------------------------------------------------------
    bool plan_decode_wave(
        int layer,
        uint32_t wave_m,
        uint32_t seq_len,
        const longctx_accel::SidCacheWorkingSet::QueryVec& q_idx,
        const longctx_accel::SidCacheWorkingSet::WeightVec& w_idx,
        const std::vector<std::vector<uint32_t>>& raw_sketch_candidates,
        WavePlanResult& out_wave_plan,
        float tau_2048_in_w = -std::numeric_limits<float>::infinity(),
        uint32_t successor_window_w = 0u) {
        out_wave_plan = WavePlanResult{};
        out_wave_plan.layer   = static_cast<int32_t>(layer);
        out_wave_plan.wave_m  = wave_m;
        out_wave_plan.seq_len = seq_len;
        out_wave_plan.epoch   = epoch_;

        if (!initialized_ || layer < 0 || layer >= cfg_.num_dsa_layers ||
            wave_m == 0u || static_cast<size_t>(wave_m) > cfg_.max_verify_rows ||
            raw_sketch_candidates.size() != static_cast<size_t>(wave_m)) {
            return false;
        }

        const size_t l_idx = static_cast<size_t>(layer);
        const uint32_t eff_w = (successor_window_w > 0u)
            ? successor_window_w
            : cfg_.successor_window_w;
        const size_t layer_len = pool_.active_seq_len(l_idx);
        const uint32_t bound_seq_len = static_cast<uint32_t>(
            std::min<size_t>(static_cast<size_t>(seq_len), layer_len));

        // 1. Check SidCacheWorkingSet 1-Lipschitz 0-FN skip gate (fail-closed).
        if (sid_layer_valid_[l_idx] &&
            sid_cache_.can_skip_full_scan(l_idx, tau_2048_in_w, q_idx, w_idx)) {
            out_wave_plan.sid_skip_triggered = true;
        }

        // 2. Per-row SuccessorInjection + 3. Tombstone & bounds filtering (0 DMA for dead).
        scratch_wave_lists_.resize(static_cast<size_t>(wave_m));
        for (size_t m = 0ULL; m < static_cast<size_t>(wave_m); ++m) {
            const auto& raw_row = raw_sketch_candidates[m];
            out_wave_plan.raw_candidate_count += raw_row.size();

            scratch_row_merged_.clear();
            successor_.inject_candidates(
                l_idx, wave_m, eff_w, bound_seq_len, raw_row, scratch_row_merged_);
            out_wave_plan.injected_candidate_count += scratch_row_merged_.size();

            auto& filtered_row = scratch_wave_lists_[m];
            filtered_row.clear();
            filtered_row.reserve(scratch_row_merged_.size());

            for (uint32_t tok : scratch_row_merged_) {
                if (tok == kLazyKvInvalidToken) {
                    ++out_wave_plan.missing_filtered_count;
                    continue;
                }
                if (tombstones_.is_dead(static_cast<size_t>(tok))) {
                    ++out_wave_plan.tombstoned_filtered_count;
                    continue;
                }
                if (tok >= bound_seq_len ||
                    pool_.row_ptr(layer, static_cast<size_t>(tok)) == nullptr) {
                    ++out_wave_plan.missing_filtered_count;
                    continue;
                }
                filtered_row.push_back(tok);
            }
        }

        // 3b. Paket #7 certified Top-K pruning (opt-in, cert_prune_topk > 0):
        //     k_true := EDEN-dequantized pool row (exactly what the attention kernel scores),
        //     k_hat  := B*=4 {3,9,28,88} band-wise FP8 sketch proxy,
        //     S_ub   := min(SpectralBand4Layout per-head UB, feasible-16-pattern joint UB)   (0 FN),
        //     S_lb   := certified lower bound (ReLU(d_h -/+ delta_h), sign-matched),
        //     tau_k  := K-th largest S_lb over the row's candidates. Every candidate with
        //     S_ub < tau_k is provably outside the row's exact Top-K -> never staged (0 DMA).
        out_wave_plan.cert_prune_target_k = cfg_.cert_prune_topk;
        if (cfg_.cert_prune_topk > 0ULL) {
            for (size_t m = 0ULL; m < static_cast<size_t>(wave_m); ++m) {
                auto& row = scratch_wave_lists_[m];
                const size_t K = std::min(cfg_.cert_prune_topk, row.size());
                if (row.size() <= K) {
                    continue; // fewer than K+1 candidates: nothing can be certified out.
                }
                scratch_cert_ub_.clear();
                scratch_cert_lb_.clear();
                for (uint32_t tok : row) {
                    CertBounds cb{}; // fail-closed defaults: UB = +inf (never pruned), LB = -inf.
                    eden_kv::EdenK4V2Slot slot{};
                    if (read_eden_slot(layer, tok, slot)) {
                        eden_kv::unpack_k4(slot, k_signs_[l_idx], scratch_k_eden_.data());
                        index_key_from_eden(scratch_k_eden_.data(), scratch_k_idx_);
                        cb = cert_bounds(q_idx, w_idx, scratch_k_idx_);
                    }
                    scratch_cert_ub_.push_back(cb.s_ub);
                    scratch_cert_lb_.push_back(cb.s_lb);
                    ++out_wave_plan.cert_candidates_scored;
                    if (cb.s_ub <= cb.s_naive) {
                        ++out_wave_plan.cert_ub_le_naive_count;
                    }
                }
                std::nth_element(scratch_cert_lb_.begin(),
                                 scratch_cert_lb_.begin() + static_cast<std::ptrdiff_t>(K - 1ULL),
                                 scratch_cert_lb_.end(), std::greater<double>());
                const double tau_k = scratch_cert_lb_[K - 1ULL];
                size_t w = 0ULL;
                for (size_t i = 0ULL; i < row.size(); ++i) {
                    if (longctx_accel::SplitOrvqCertPruner::can_safely_prune(scratch_cert_ub_[i], tau_k)) {
                        ++out_wave_plan.cert_pruned_count;
                        continue;
                    }
                    row[w++] = row[i];
                }
                row.resize(w);
            }
        }

        // 4. Deduplicate topK across the M-token wave via SidCacheWorkingSet.
        double reuse_ratio = 0.0;
        longctx_accel::SidCacheWorkingSet::plan_wave_kv_dedup(
            scratch_wave_lists_, out_wave_plan.unique_fetch_tokens, reuse_ratio);
        out_wave_plan.merged_candidates      = out_wave_plan.unique_fetch_tokens;
        out_wave_plan.unique_fetch_count     = out_wave_plan.unique_fetch_tokens.size();
        out_wave_plan.wave_dedup_reuse_ratio = reuse_ratio;

        if (out_wave_plan.unique_fetch_tokens.empty()) {
            out_wave_plan.ok              = true;
            out_wave_plan.hot_kv_hit_rate = 1.0;
            return true;
        }

        // 5. Remap unique token IDs to Hot-KV VRAM slots via HotKvLruTracker
        //    and stage only true cache misses into ping-pong staging buffer.
        std::vector<uint32_t> u_tokens;
        std::vector<uint32_t> miss_tokens;
        std::vector<int32_t>  vram_slots;
        std::vector<uint64_t> slot_bitmasks;
        WaveDeltaStats        dstats{};
        uint64_t              wave_id = 0ULL;

        if (!tracker_.plan_wave_union_delta(
                layer,
                scratch_wave_lists_,
                u_tokens,
                miss_tokens,
                vram_slots,
                slot_bitmasks,
                &dstats,
                &wave_id)) {
            return false;
        }

        // Stage exact minimal miss list into active ping-pong staging buffer.
        const size_t row_bytes = cfg_.row_bytes;
        const size_t rows_per_buf = std::max<size_t>(1ULL, cfg_.half_buffer_bytes / row_bytes);
        uint8_t cur_buf = active_buf_;
        uint64_t cur_off = 0ULL;
        uint32_t cur_slab_rows = 0u;
        uint32_t cur_slab_idx = 0u;

        out_wave_plan.copy_descs.reserve(miss_tokens.size());
        size_t u_idx = 0ULL;
        for (uint32_t miss_tok : miss_tokens) {
            while (u_idx < u_tokens.size() && u_tokens[u_idx] < miss_tok) {
                ++u_idx;
            }
            if (u_idx >= u_tokens.size() || u_tokens[u_idx] != miss_tok) {
                (void)tracker_.abort_wave(l_idx, wave_id);
                return false;
            }

            if (cur_slab_rows >= rows_per_buf) {
                cur_buf ^= 1u;
                cur_off = 0ULL;
                cur_slab_rows = 0u;
                ++cur_slab_idx;
            }

            const uint8_t* src_row = pool_.row_ptr(layer, static_cast<size_t>(miss_tok));
            if (src_row == nullptr) {
                (void)tracker_.abort_wave(l_idx, wave_id);
                return false;
            }

            uint8_t* dst_buf = bridge_.staging_buffer(cur_buf);
            if (dst_buf != nullptr) {
                std::memcpy(dst_buf + cur_off, src_row, row_bytes);
            }

            StagingCopyDesc desc{};
            desc.layer        = layer;
            desc.host_src_tok = miss_tok;
            desc.staging_off  = cur_off;
            desc.vram_slot    = vram_slots[u_idx];
            desc.slab_idx     = cur_slab_idx;
            desc.buf_idx      = cur_buf;
            desc.row_bytes    = static_cast<uint16_t>(row_bytes);
            out_wave_plan.copy_descs.push_back(desc);

            cur_off += row_bytes;
            ++cur_slab_rows;
        }

        if (!tracker_.commit_wave(l_idx, wave_id)) {
            return false;
        }

        active_buf_ = cur_buf ^ 1u;

        out_wave_plan.unique_fetch_tokens = std::move(u_tokens);
        out_wave_plan.staging_miss_tokens = std::move(miss_tokens);
        out_wave_plan.vram_slots          = std::move(vram_slots);
        out_wave_plan.hot_kv_hits         = dstats.hit_count;
        out_wave_plan.hot_kv_misses       = dstats.miss_count;
        out_wave_plan.pcie_bytes_staged   = dstats.miss_count * row_bytes;
        out_wave_plan.hot_kv_hit_rate     = dstats.hit_rate;
        out_wave_plan.ok                  = true;
        return true;
    }

    // ------------------------------------------------------------------------
    // Step 3: Tombstone Range & Atomic Rollback
    // ------------------------------------------------------------------------
    size_t tombstone_range(uint32_t lo, uint32_t hi) {
        if (!initialized_ || lo >= hi) {
            return 0ULL;
        }
        if (static_cast<size_t>(hi) > tombstones_.num_tokens()) {
            tombstones_.resize(static_cast<size_t>(hi));
        }
        const size_t newly_dead = tombstones_.mark_range_dead(
            static_cast<size_t>(lo), static_cast<size_t>(hi));

        // Range-scoped Hot-KV LRU invalidation: ONLY evicts slots inside [lo, hi)
        // across all layers so cached slots outside [lo, hi) remain warm hits
        // (fixes R10-2 Hot-KV hit-rate drop 97.7% -> 80.0%).
        (void)tracker_.invalidate_all_layers_range(lo, hi);
        remapper_.clear_remapped_table();

        // Clear any SidCacheWorkingSet layer whose cached/pinned ids overlap [lo, hi).
        for (size_t l = 0ULL; l < static_cast<size_t>(cfg_.num_dsa_layers); ++l) {
            if (!sid_layer_valid_[l]) continue;
            const auto& st = sid_cache_.layer_state(l);
            bool overlaps = false;
            for (uint32_t id : st.cached_indices) {
                if (id >= lo && id < hi) {
                    overlaps = true;
                    break;
                }
            }
            if (!overlaps) {
                for (uint32_t id : st.pinned_norm_ids) {
                    if (id >= lo && id < hi) {
                        overlaps = true;
                        break;
                    }
                }
            }
            if (overlaps) {
                sid_layer_valid_[l] = false;
            }
        }

        // Prune tombstoned peaks from SuccessorInjectionTracker.
        prune_successor_peaks([lo, hi](uint32_t p) { return p < lo || p >= hi; });

        ++epoch_;
        return newly_dead;
    }

    size_t rollback_to(uint32_t new_seq_len) {
        if (!initialized_) {
            return 0ULL;
        }

        // 1. Clear remapper table & abort/invalidate bridge + Hot-KV LRU + DDR5 pool.
        remapper_.clear_remapped_table();
        const size_t released_slabs =
            bridge_.on_truncate(pool_, tracker_, static_cast<size_t>(new_seq_len));

        // 2. Shrink tombstone bitmap to clear dead marks >= new_seq_len.
        tombstones_.resize(static_cast<size_t>(new_seq_len));
        if (nope_slot_multiplicities_.size() > static_cast<size_t>(new_seq_len)) {
            nope_slot_multiplicities_.resize(static_cast<size_t>(new_seq_len));
            nope_slot_logit_biases_.resize(static_cast<size_t>(new_seq_len));
        }

        // 2b. Rebuild the causal prefill bucket index per layer from the surviving pool rows:
        //     stale keys >= new_seq_len would otherwise collide with re-appended token ids.
        for (size_t l = 0ULL; l < screeners_.size(); ++l) {
            rebuild_screener(l);
        }
        // 3. Clear all stale SidCacheWorkingSet layer state.
        sid_cache_ = longctx_accel::SidCacheWorkingSet(
            static_cast<size_t>(cfg_.num_dsa_layers));
        std::fill(sid_layer_valid_.begin(), sid_layer_valid_.end(), false);

        // 4. Reset SuccessorInjectionTracker peaks >= new_seq_len (preserve < new_seq_len).
        prune_successor_peaks([new_seq_len](uint32_t p) { return p < new_seq_len; });

        // 5. Advance pipeline epoch.
        active_buf_ = 0u;
        ++epoch_;
        return released_slabs;
    }

    // ------------------------------------------------------------------------
    // Step 3b (R10-2): Zero-Re-Prefill NoPE Physical KV Compaction
    // ------------------------------------------------------------------------
    // Because NemoChonk's 8 backbone DSA layers use NoPE (no rotary position
    // embedding), surviving live (K, V) rows remain bit-exact valid after physical
    // repacking in DDR5 with ZERO KV re-prefill.
    //
    // Compacts all live (non-tombstoned) written rows contiguously into
    // [0, live_tokens), shrinks unused trailing slabs, clears TombstoneBitmap,
    // remaps HotKvLruTracker (preserving resident VRAM hits & LRU order),
    // remaps SidCacheWorkingSet & SuccessorInjectionTracker, and rebuilds any
    // enabled CausalContentBucketScreener so dead_in_prefix == 0 (k_fetch == K).
    struct CompactStats {
        bool                  ok                = false;
        uint32_t              old_seq_len       = 0u;
        uint32_t              live_tokens       = 0u;
        uint32_t              reclaimed_tokens  = 0u;
        size_t                bytes_moved       = 0ULL;
        size_t                released_slabs    = 0ULL;
        double                dead_ratio_before = 0.0;
        double                dead_ratio_after  = 0.0;
        uint64_t              new_epoch         = 0ULL;
        size_t                reprefill_tokens  = 0ULL; // always 0 (NoPE invariance)
        std::vector<uint32_t> old_to_new{};             // len = old_seq_len; kLazyKvInvalidToken if reclaimed
        std::vector<uint32_t> new_to_old{};             // len = live_tokens; strictly ascending old IDs
    };

    CompactStats compact_live_kv_nope() {
        CompactStats stats{};
        if (!initialized_) {
            return stats;
        }

        const size_t L = static_cast<size_t>(cfg_.num_dsa_layers);
        size_t max_len = 0ULL;
        for (size_t l = 0ULL; l < L; ++l) {
            max_len = std::max(max_len, pool_.active_seq_len(l));
        }

        stats.old_seq_len = static_cast<uint32_t>(max_len);
        stats.new_epoch   = epoch_;
        if (max_len == 0ULL) {
            tombstones_.resize(0ULL);
            tombstones_.clear_all();
            stats.ok = true;
            return stats;
        }

        const size_t ts_prefix = std::min(max_len, tombstones_.num_tokens());
        const size_t dead_before = tombstones_.count_dead_in_range(0ULL, ts_prefix);
        stats.dead_ratio_before =
            static_cast<double>(dead_before) / static_cast<double>(max_len);

        // Build exact old_pos -> new_pos and new_pos -> old_pos bijective maps on live rows.
        stats.old_to_new.assign(max_len, kLazyKvInvalidToken);
        stats.new_to_old.reserve(max_len - std::min(dead_before, max_len));

        for (size_t old_pos = 0ULL; old_pos < max_len; ++old_pos) {
            if (tombstones_.is_dead(old_pos)) {
                continue;
            }
            bool any_written = false;
            for (size_t l = 0ULL; l < L; ++l) {
                if (pool_.row_ptr(static_cast<int>(l), old_pos) != nullptr) {
                    any_written = true;
                    break;
                }
            }
            if (!any_written) {
                continue;
            }
            const uint32_t new_pos = static_cast<uint32_t>(stats.new_to_old.size());
            stats.old_to_new[old_pos] = new_pos;
            stats.new_to_old.push_back(static_cast<uint32_t>(old_pos));
        }

        stats.live_tokens      = static_cast<uint32_t>(stats.new_to_old.size());
        stats.reclaimed_tokens = stats.old_seq_len - stats.live_tokens;

        if (stats.reclaimed_tokens == 0u) {
            // Already dense and live; clear any dead marks past active length.
            tombstones_.resize(max_len);
            tombstones_.clear_all();
            stats.dead_ratio_after = 0.0;
            stats.ok = true;
            return stats;
        }

        // Physically pack live EDEN rows contiguously in DDR5.
        // new_to_old is strictly ascending (new_pos <= old_pos), so ascending copy is overlap-safe.
        if (scratch_row_buf_.size() < cfg_.row_bytes) {
            scratch_row_buf_.assign(cfg_.row_bytes, 0u);
        }
        for (size_t l = 0ULL; l < L; ++l) {
            const int li = static_cast<int>(l);
            if (pool_.active_seq_len(l) == 0ULL) {
                continue;
            }
            for (uint32_t new_pos = 0u; new_pos < stats.live_tokens; ++new_pos) {
                const uint32_t old_pos = stats.new_to_old[new_pos];
                if (new_pos == old_pos) {
                    continue;
                }
                const uint8_t* src = pool_.row_ptr(li, static_cast<size_t>(old_pos));
                if (src == nullptr) {
                    // R11-6 P2-3: zero-fill destination new_pos when a previous occupant
                    // lived there so sparse holes on layer `li` never expose stale bytes.
                    if (pool_.row_ptr(li, static_cast<size_t>(new_pos)) == nullptr) {
                        continue;
                    }
                    std::memset(scratch_row_buf_.data(), 0, cfg_.row_bytes);
                } else {
                    std::memcpy(scratch_row_buf_.data(), src, cfg_.row_bytes);
                }
                if (!pool_.write_row(li, static_cast<size_t>(new_pos),
                                     scratch_row_buf_.data(), cfg_.row_bytes)) {
                    return stats;
                }
                stats.bytes_moved += cfg_.row_bytes;
            }
        }

        // Shrink trailing slabs beyond live_tokens.
        stats.released_slabs = pool_.truncate_and_shrink(static_cast<size_t>(stats.live_tokens));

        // Reset TombstoneBitmap to exact live_tokens with 0 dead bits.
        tombstones_.resize(static_cast<size_t>(stats.live_tokens));
        tombstones_.clear_all();
        stats.dead_ratio_after = 0.0;

        // Remap HotKvLruTracker (preserving resident VRAM slots, pinned bits, and LRU order).
        (void)tracker_.remap_all_layers_tokens(stats.old_to_new);
        remapper_.clear_remapped_table();

        // Remap SidCacheWorkingSet layer indices; fail-closed invalidate if any cached id was dropped.
        for (size_t l = 0ULL; l < L; ++l) {
            if (!sid_layer_valid_[l]) continue;
            const auto& st = sid_cache_.layer_state(l);
            std::vector<uint32_t> new_cached;
            new_cached.reserve(st.cached_indices.size());
            bool dropped_cached = false;
            for (uint32_t id : st.cached_indices) {
                if (static_cast<size_t>(id) < stats.old_to_new.size() &&
                    stats.old_to_new[static_cast<size_t>(id)] != kLazyKvInvalidToken) {
                    new_cached.push_back(stats.old_to_new[static_cast<size_t>(id)]);
                } else {
                    dropped_cached = true;
                }
            }
            std::vector<uint32_t> new_pinned;
            new_pinned.reserve(st.pinned_norm_ids.size());
            bool dropped_pinned = false;
            for (uint32_t id : st.pinned_norm_ids) {
                if (static_cast<size_t>(id) < stats.old_to_new.size() &&
                    stats.old_to_new[static_cast<size_t>(id)] != kLazyKvInvalidToken) {
                    new_pinned.push_back(stats.old_to_new[static_cast<size_t>(id)]);
                } else {
                    dropped_pinned = true;
                }
            }
            if (dropped_cached || dropped_pinned || new_cached.empty()) {
                sid_layer_valid_[l] = false;
            } else {
                const float tau_ext = st.tau_ext;
                const float r_max_outside = st.r_max_outside;
                const auto q0 = st.q_0;
                const auto w0 = st.w_0;
                sid_cache_.configure_layer(
                    l, new_cached, new_pinned, tau_ext, r_max_outside, q0, w0);
                sid_layer_valid_[l] = sid_cache_.layer_state(l).initialized;
            }
        }

        // Remap SuccessorInjectionTracker peaks to compacted coordinates.
        const size_t H = successor_.sharp_heads_per_layer();
        std::vector<std::vector<uint32_t>> remapped_peaks(H);
        for (size_t l = 0ULL; l < successor_.num_layers(); ++l) {
            bool any_change = false;
            for (size_t h = 0ULL; h < H; ++h) {
                const auto& peaks = successor_.tracked_peaks(l, h);
                remapped_peaks[h].clear();
                for (uint32_t p : peaks) {
                    if (static_cast<size_t>(p) < stats.old_to_new.size() &&
                        stats.old_to_new[static_cast<size_t>(p)] != kLazyKvInvalidToken) {
                        const uint32_t np = stats.old_to_new[static_cast<size_t>(p)];
                        remapped_peaks[h].push_back(np);
                        if (np != p) any_change = true;
                    } else {
                        any_change = true;
                    }
                }
            }
            if (any_change) {
                successor_.reset_layer(l);
                for (size_t h = 0ULL; h < H; ++h) {
                    if (!remapped_peaks[h].empty()) {
                        successor_.record_wave_peaks(l, h, remapped_peaks[h]);
                    }
                }
            }
        }

        // Rebuild enabled CausalContentBucketScreener from compacted live rows (0 dead keys).
        for (size_t l = 0ULL; l < screeners_.size(); ++l) {
            rebuild_screener(l);
        }

        active_buf_ = 0u;
        ++epoch_;
        stats.new_epoch = epoch_;
        stats.ok = true;
        return stats;
    }

    // ------------------------------------------------------------------------
    // Step 3c (R13-2 Alt E2): Multiplicity-Weighted NoPE KV Deduplication
    // ------------------------------------------------------------------------
    // Exact duplicate live (K, V) rows across all DSA layers share a single
    // physical KV slot with logit bias b_u = +ln(mult_u), yielding mathematically
    // identical softmax attention (< 1e-15 FP64 error vs unweighted ~0.095 error).
    static double nope_multiplicity_logit_bias(uint32_t mult) noexcept {
        return (mult <= 1u) ? 0.0 : std::log(static_cast<double>(mult));
    }

    // Exact FP64 multiplicity-weighted softmax attention helper:
    //   logits[u] = dot(q, keys[u]) / sqrt(dim) + logit_biases[u]
    // Pass logit_biases[u] = ln(mult_u) for exact equivalence with un-deduped KV,
    // or empty vector / zeros for unweighted deduplication.
    static void multiplicity_weighted_softmax_attention(
        const std::vector<double>& q,
        const std::vector<std::vector<double>>& keys,
        const std::vector<std::vector<double>>& vals,
        const std::vector<double>& logit_biases,
        std::vector<double>& out) {
        const size_t n = keys.size();
        const size_t dq = q.size();
        const size_t dv = (n > 0ULL) ? vals[0].size() : 0ULL;
        out.assign(dv, 0.0);
        if (n == 0ULL || dq == 0ULL || dv == 0ULL) {
            return;
        }
        const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(dq));
        std::vector<double> logits(n, 0.0);
        double max_logit = -std::numeric_limits<double>::infinity();
        for (size_t u = 0ULL; u < n; ++u) {
            double dot = 0.0;
            for (size_t d = 0ULL; d < dq; ++d) {
                dot += q[d] * keys[u][d];
            }
            const double bias = (u < logit_biases.size()) ? logit_biases[u] : 0.0;
            logits[u] = dot * inv_sqrt_d + bias;
            if (logits[u] > max_logit) {
                max_logit = logits[u];
            }
        }
        double denom = 0.0;
        for (size_t u = 0ULL; u < n; ++u) {
            const double w = std::exp(logits[u] - max_logit);
            denom += w;
            for (size_t d = 0ULL; d < dv; ++d) {
                out[d] += w * vals[u][d];
            }
        }
        if (denom > 0.0 && std::isfinite(denom)) {
            const double inv_denom = 1.0 / denom;
            for (size_t d = 0ULL; d < dv; ++d) {
                out[d] *= inv_denom;
            }
        }
    }

    struct NopeDedupStats {
        bool                  ok                = false;
        uint32_t              old_seq_len       = 0u;
        uint32_t              live_tokens       = 0u;
        uint32_t              unique_slots      = 0u;
        uint32_t              duplicates_merged = 0u;
        size_t                bytes_saved       = 0ULL;
        size_t                bytes_moved       = 0ULL;
        size_t                released_slabs    = 0ULL;
        uint64_t              new_epoch         = 0ULL;
        size_t                reprefill_tokens  = 0ULL; // always 0 (NoPE invariance)
        std::vector<uint32_t> multiplicities{};         // len = unique_slots (>= 1)
        std::vector<double>   logit_biases{};           // len = unique_slots (+ln(mult))
        std::vector<uint32_t> old_to_new{};             // len = old_seq_len; canonical slot ID
        std::vector<uint32_t> new_to_old{};             // len = unique_slots; strictly ascending
    };

    NopeDedupStats dedup_live_kv_nope_weighted() {
        NopeDedupStats stats{};
        if (!initialized_) {
            return stats;
        }

        const size_t L = static_cast<size_t>(cfg_.num_dsa_layers);
        const size_t row_bytes = cfg_.row_bytes;
        size_t max_len = 0ULL;
        for (size_t l = 0ULL; l < L; ++l) {
            max_len = std::max(max_len, pool_.active_seq_len(l));
        }

        stats.old_seq_len = static_cast<uint32_t>(max_len);
        stats.new_epoch   = epoch_;
        if (max_len == 0ULL) {
            tombstones_.resize(0ULL);
            tombstones_.clear_all();
            nope_slot_multiplicities_.clear();
            nope_slot_logit_biases_.clear();
            stats.ok = true;
            return stats;
        }

        auto hash_row_tuple = [&](size_t pos) -> uint64_t {
            // FNV-1a 64-bit hash over layer presence bits + exact row bytes.
            uint64_t h = 14695981039346656037ULL;
            for (size_t l = 0ULL; l < L; ++l) {
                const uint8_t* ptr = pool_.row_ptr(static_cast<int>(l), pos);
                const uint8_t present = (ptr != nullptr) ? 1u : 0u;
                h ^= static_cast<uint64_t>(present);
                h *= 1099511628211ULL;
                if (ptr != nullptr) {
                    for (size_t b = 0ULL; b < row_bytes; ++b) {
                        h ^= static_cast<uint64_t>(ptr[b]);
                        h *= 1099511628211ULL;
                    }
                }
            }
            return h;
        };

        auto rows_equal = [&](size_t pos_a, size_t pos_b) -> bool {
            for (size_t l = 0ULL; l < L; ++l) {
                const int li = static_cast<int>(l);
                const uint8_t* pa = pool_.row_ptr(li, pos_a);
                const uint8_t* pb = pool_.row_ptr(li, pos_b);
                if ((pa == nullptr) != (pb == nullptr)) {
                    return false;
                }
                if (pa != nullptr && std::memcmp(pa, pb, row_bytes) != 0) {
                    return false;
                }
            }
            return true;
        };

        stats.old_to_new.assign(max_len, kLazyKvInvalidToken);
        std::unordered_map<uint64_t, std::vector<uint32_t>> buckets;
        buckets.reserve(max_len);

        for (size_t old_pos = 0ULL; old_pos < max_len; ++old_pos) {
            if (tombstones_.is_dead(old_pos)) {
                continue;
            }
            bool any_written = false;
            for (size_t l = 0ULL; l < L; ++l) {
                if (pool_.row_ptr(static_cast<int>(l), old_pos) != nullptr) {
                    any_written = true;
                    break;
                }
            }
            if (!any_written) {
                continue;
            }
            ++stats.live_tokens;

            const uint64_t h = hash_row_tuple(old_pos);
            auto& chain = buckets[h];
            bool found = false;
            for (uint32_t new_id : chain) {
                const size_t canon_old = static_cast<size_t>(stats.new_to_old[new_id]);
                if (rows_equal(canon_old, old_pos)) {
                    stats.old_to_new[old_pos] = new_id;
                    const uint32_t prev_mult = (canon_old < nope_slot_multiplicities_.size() &&
                                                nope_slot_multiplicities_[canon_old] > 0u)
                                                   ? nope_slot_multiplicities_[canon_old]
                                                   : 1u;
                    // Accumulate prior multiplicity if re-deduping already-weighted slots.
                    const uint32_t add_mult = (old_pos < nope_slot_multiplicities_.size() &&
                                               nope_slot_multiplicities_[old_pos] > 0u)
                                                  ? nope_slot_multiplicities_[old_pos]
                                                  : 1u;
                    (void)prev_mult;
                    stats.multiplicities[new_id] += add_mult;
                    found = true;
                    break;
                }
            }
            if (!found) {
                const uint32_t new_id = static_cast<uint32_t>(stats.new_to_old.size());
                const uint32_t init_mult = (old_pos < nope_slot_multiplicities_.size() &&
                                            nope_slot_multiplicities_[old_pos] > 0u)
                                               ? nope_slot_multiplicities_[old_pos]
                                               : 1u;
                stats.old_to_new[old_pos] = new_id;
                stats.new_to_old.push_back(static_cast<uint32_t>(old_pos));
                stats.multiplicities.push_back(init_mult);
                chain.push_back(new_id);
            }
        }

        stats.unique_slots      = static_cast<uint32_t>(stats.new_to_old.size());
        stats.duplicates_merged = stats.live_tokens - stats.unique_slots;
        stats.bytes_saved       = static_cast<size_t>(stats.duplicates_merged) * L * row_bytes;
        stats.logit_biases.resize(stats.unique_slots, 0.0);
        for (uint32_t u = 0u; u < stats.unique_slots; ++u) {
            stats.logit_biases[u] = nope_multiplicity_logit_bias(stats.multiplicities[u]);
        }

        const bool need_pack = (stats.unique_slots != stats.old_seq_len);
        if (need_pack) {
            if (scratch_row_buf_.size() < row_bytes) {
                scratch_row_buf_.assign(row_bytes, 0u);
            }
            for (size_t l = 0ULL; l < L; ++l) {
                const int li = static_cast<int>(l);
                if (pool_.active_seq_len(l) == 0ULL) {
                    continue;
                }
                for (uint32_t new_pos = 0u; new_pos < stats.unique_slots; ++new_pos) {
                    const uint32_t old_pos = stats.new_to_old[new_pos];
                    if (new_pos == old_pos) {
                        continue;
                    }
                    const uint8_t* src = pool_.row_ptr(li, static_cast<size_t>(old_pos));
                    if (src == nullptr) {
                        if (pool_.row_ptr(li, static_cast<size_t>(new_pos)) == nullptr) {
                            continue;
                        }
                        std::memset(scratch_row_buf_.data(), 0, row_bytes);
                    } else {
                        std::memcpy(scratch_row_buf_.data(), src, row_bytes);
                    }
                    if (!pool_.write_row(li, static_cast<size_t>(new_pos),
                                         scratch_row_buf_.data(), row_bytes)) {
                        return stats;
                    }
                    stats.bytes_moved += row_bytes;
                }
            }

            stats.released_slabs = pool_.truncate_and_shrink(static_cast<size_t>(stats.unique_slots));
            tombstones_.resize(static_cast<size_t>(stats.unique_slots));
            tombstones_.clear_all();

            // Build injective canonical map for HotKvLruTracker::remap_all_layers_tokens
            // (so duplicate slots are evicted cleanly without triggering full-layer wipe).
            std::vector<uint32_t> canon_old_to_new(max_len, kLazyKvInvalidToken);
            for (uint32_t new_pos = 0u; new_pos < stats.unique_slots; ++new_pos) {
                canon_old_to_new[stats.new_to_old[new_pos]] = new_pos;
            }
            (void)tracker_.remap_all_layers_tokens(canon_old_to_new);
            remapper_.clear_remapped_table();

            // Remap SID-Cache working set layer indices (deduping merged canonical IDs).
            for (size_t l = 0ULL; l < L; ++l) {
                if (!sid_layer_valid_[l]) continue;
                const auto& st = sid_cache_.layer_state(l);
                std::vector<uint32_t> new_cached;
                std::unordered_set<uint32_t> seen_c;
                bool dropped_cached = false;
                for (uint32_t id : st.cached_indices) {
                    if (static_cast<size_t>(id) < stats.old_to_new.size() &&
                        stats.old_to_new[id] != kLazyKvInvalidToken) {
                        const uint32_t nid = stats.old_to_new[id];
                        if (seen_c.insert(nid).second) new_cached.push_back(nid);
                    } else {
                        dropped_cached = true;
                    }
                }
                std::vector<uint32_t> new_pinned;
                std::unordered_set<uint32_t> seen_p;
                bool dropped_pinned = false;
                for (uint32_t id : st.pinned_norm_ids) {
                    if (static_cast<size_t>(id) < stats.old_to_new.size() &&
                        stats.old_to_new[id] != kLazyKvInvalidToken) {
                        const uint32_t nid = stats.old_to_new[id];
                        if (seen_p.insert(nid).second) new_pinned.push_back(nid);
                    } else {
                        dropped_pinned = true;
                    }
                }
                if (dropped_cached || dropped_pinned || new_cached.empty()) {
                    sid_layer_valid_[l] = false;
                } else {
                    const float tau_ext = st.tau_ext;
                    const float r_max_outside = st.r_max_outside;
                    const auto q0 = st.q_0;
                    const auto w0 = st.w_0;
                    sid_cache_.configure_layer(
                        l, new_cached, new_pinned, tau_ext, r_max_outside, q0, w0);
                    sid_layer_valid_[l] = sid_cache_.layer_state(l).initialized;
                }
            }

            // Remap SuccessorInjectionTracker peaks to deduplicated coordinates.
            const size_t H = successor_.sharp_heads_per_layer();
            std::vector<std::vector<uint32_t>> remapped_peaks(H);
            for (size_t l = 0ULL; l < successor_.num_layers(); ++l) {
                bool any_change = false;
                for (size_t h = 0ULL; h < H; ++h) {
                    const auto& peaks = successor_.tracked_peaks(l, h);
                    remapped_peaks[h].clear();
                    for (uint32_t p : peaks) {
                        if (static_cast<size_t>(p) < stats.old_to_new.size() &&
                            stats.old_to_new[p] != kLazyKvInvalidToken) {
                            const uint32_t np = stats.old_to_new[p];
                            remapped_peaks[h].push_back(np);
                            if (np != p) any_change = true;
                        } else {
                            any_change = true;
                        }
                    }
                }
                if (any_change) {
                    successor_.reset_layer(l);
                    for (size_t h = 0ULL; h < H; ++h) {
                        if (!remapped_peaks[h].empty()) {
                            successor_.record_wave_peaks(l, h, remapped_peaks[h]);
                        }
                    }
                }
            }

            for (size_t l = 0ULL; l < screeners_.size(); ++l) {
                rebuild_screener(l);
            }
            active_buf_ = 0u;
            ++epoch_;
        }

        nope_slot_multiplicities_ = stats.multiplicities;
        nope_slot_logit_biases_   = stats.logit_biases;
        stats.new_epoch = epoch_;
        stats.ok = true;
        return stats;
    }

    uint32_t nope_slot_multiplicity(uint32_t slot) const noexcept {
        return (static_cast<size_t>(slot) < nope_slot_multiplicities_.size())
                   ? nope_slot_multiplicities_[slot]
                   : 1u;
    }
    double nope_slot_logit_bias(uint32_t slot) const noexcept {
        return (static_cast<size_t>(slot) < nope_slot_logit_biases_.size())
                   ? nope_slot_logit_biases_[slot]
                   : 0.0;
    }
    const std::vector<uint32_t>& nope_slot_multiplicities() const noexcept {
        return nope_slot_multiplicities_;
    }
    const std::vector<double>& nope_slot_logit_biases() const noexcept {
        return nope_slot_logit_biases_;
    }

    // ------------------------------------------------------------------------
    // Step 4: Exact 1M -> 8M Workstation Memory Budget Report
    // ------------------------------------------------------------------------
    EightMBudgetReport budget_report(uint64_t max_ctx) const noexcept {
        EightMBudgetReport r{};
        if (max_ctx == 0ULL || cfg_.num_dsa_layers <= 0 || cfg_.row_bytes == 0ULL) {
            return r;
        }

        const double mib = static_cast<double>(kLazyKvMiB);
        const double gib = static_cast<double>(kLazyKvGiB);
        const double L = static_cast<double>(cfg_.num_dsa_layers);

        const double l1_mib =
            longctx_accel::SplitOrvqCertPruner::vram_mib_at_tokens(max_ctx);
        const double hot_kv_mib =
            (L * static_cast<double>(cfg_.hot_slots_per_layer) *
             static_cast<double>(cfg_.row_bytes)) / mib;
        // R11-1: SidCacheWorkingSet::kTargetWorkingSetBytes (2.25 MiB = 4096 * 8L * 72 B)
        // already spans all kDefaultNumLayers (8) layers; scale per-layer instead of 8x overcount.
        const double sid_bytes_per_layer = static_cast<double>(
            longctx_accel::SidCacheWorkingSet::kTargetWorkingSetBytes /
            longctx_accel::SidCacheWorkingSet::kDefaultNumLayers);
        const double sid_mib = (L * sid_bytes_per_layer) / mib;
        const double pinned_mib =
            (2.0 * static_cast<double>(cfg_.half_buffer_bytes)) / mib;
        const double tombstone_mib =
            static_cast<double>(tombstone_journal::TombstoneBitmap::words_for_tokens(
                                    static_cast<size_t>(max_ctx)) *
                                sizeof(uint64_t)) / mib;
        const double ddr5_gib =
            (L * static_cast<double>(max_ctx) * static_cast<double>(cfg_.row_bytes)) / gib;
        const double causal_idx_gib = cfg_.causal_prefill_index
            ? (L * static_cast<double>(max_ctx) *
               static_cast<double>(causal_prefill_index_bytes_per_key(
                   cfg_.causal_prefill_index_precision))) / gib
            : 0.0;
        const bool causal_idx_safe = !cfg_.causal_prefill_index ||
            ((cfg_.causal_prefill_index_precision != CausalPrefillIndexPrecision::Fp32 ||
              max_ctx <= kCausalPrefillIndexMaxFp32Tokens) &&
             (causal_idx_gib <= cfg_.max_ddr5_gib));

        r.valid                  = true;
        r.max_ctx_tokens         = static_cast<size_t>(max_ctx);
        r.num_dsa_layers         = cfg_.num_dsa_layers;
        r.row_bytes              = cfg_.row_bytes;
        r.l1_split_orvq_vram_mib = l1_mib;
        r.hot_kv_vram_mib        = hot_kv_mib;
        r.sid_cache_vram_mib     = sid_mib;
        r.total_vram_extra_mib   = l1_mib + hot_kv_mib + sid_mib;
        r.pinned_staging_mib     = pinned_mib;
        r.tombstone_bitmap_mib   = tombstone_mib;
        r.causal_prefill_index_ddr5_gib = causal_idx_gib;
        r.pageable_ddr5_gib      = ddr5_gib;
        r.vram_safe              = (r.total_vram_extra_mib <= cfg_.max_vram_extra_mib);
        r.ddr5_safe              = (r.pageable_ddr5_gib + causal_idx_gib <= cfg_.max_ddr5_gib);
        r.pinned_safe            = (r.pinned_staging_mib <= cfg_.max_pinned_mib);
        r.causal_prefill_index_safe = causal_idx_safe;
        r.all_safe               = r.vram_safe && r.ddr5_safe && r.pinned_safe && r.causal_prefill_index_safe;
        return r;
    }

    // ------------------------------------------------------------------------
    // Step 4b (Paket #7 P1.8): Layer-Adaptive 1M -> 8M Workstation Memory Budget Report
    // ------------------------------------------------------------------------
    // Same VRAM/pinned/tombstone model as budget_report(), but pageable DDR5 (and the Hot-KV
    // VRAM row copies) use the asymmetric 8-layer row sizes {172,172,172,172,156,172,172,164} B
    // (mean 169.00 B/tok/L): 8,388,608 tok x 8 L -> 10.5625 GiB vs 12.25 GiB @ 196 B (-13.8%).
    // Pure arithmetic over the config; valid on a default-constructed pipeline like budget_report().
    EightMLayerAdaptiveBudgetReport layer_adaptive_budget_report(uint64_t max_ctx) const noexcept {
        return build_layer_adaptive_budget_report(max_ctx, kLayerAdaptiveRowBytes);
    }

    // R12-1 Opus 5.6: KL-rebalanced L1 layer-adaptive budget report (iso-budget 169.00 B/tok/L).
    EightMLayerAdaptiveBudgetReport layer_adaptive_budget_report_opus7(uint64_t max_ctx) const noexcept {
        return build_layer_adaptive_budget_report(max_ctx, kLayerAdaptiveRowBytesOpus7);
    }

private:
    EightMLayerAdaptiveBudgetReport build_layer_adaptive_budget_report(
        uint64_t max_ctx,
        const std::array<uint16_t, kLayerAdaptiveNumLayers>& row_table) const noexcept {
        EightMLayerAdaptiveBudgetReport r{};
        if (max_ctx == 0ULL || cfg_.num_dsa_layers <= 0 || cfg_.row_bytes == 0ULL) {
            return r;
        }

        const double mib = static_cast<double>(kLazyKvMiB);
        const double gib = static_cast<double>(kLazyKvGiB);
        const size_t L   = static_cast<size_t>(cfg_.num_dsa_layers);

        double layer_bytes_sum = 0.0;
        for (size_t l = 0ULL; l < L; ++l) {
            layer_bytes_sum += static_cast<double>(row_table[l % kLayerAdaptiveNumLayers]);
        }

        const double l1_mib =
            longctx_accel::SplitOrvqCertPruner::vram_mib_at_tokens(max_ctx);
        const double hot_kv_mib =
            (static_cast<double>(cfg_.hot_slots_per_layer) * layer_bytes_sum) / mib;
        // R11-1: SidCacheWorkingSet::kTargetWorkingSetBytes (2.25 MiB = 4096 * 8L * 72 B)
        // already spans all kDefaultNumLayers (8) layers; scale per-layer instead of 8x overcount.
        const double sid_bytes_per_layer = static_cast<double>(
            longctx_accel::SidCacheWorkingSet::kTargetWorkingSetBytes /
            longctx_accel::SidCacheWorkingSet::kDefaultNumLayers);
        const double sid_mib = (static_cast<double>(L) * sid_bytes_per_layer) / mib;
        const double pinned_mib =
            (2.0 * static_cast<double>(cfg_.half_buffer_bytes)) / mib;
        const double tombstone_mib =
            static_cast<double>(tombstone_journal::TombstoneBitmap::words_for_tokens(
                                    static_cast<size_t>(max_ctx)) *
                                sizeof(uint64_t)) / mib;
        const double ddr5_gib = (layer_bytes_sum * static_cast<double>(max_ctx)) / gib;
        const double causal_idx_gib = cfg_.causal_prefill_index
            ? (static_cast<double>(L) * static_cast<double>(max_ctx) *
               static_cast<double>(causal_prefill_index_bytes_per_key(
                   cfg_.causal_prefill_index_precision))) / gib
            : 0.0;
        const bool causal_idx_safe = !cfg_.causal_prefill_index ||
            ((cfg_.causal_prefill_index_precision != CausalPrefillIndexPrecision::Fp32 ||
              max_ctx <= kCausalPrefillIndexMaxFp32Tokens) &&
             (causal_idx_gib <= cfg_.max_ddr5_gib));
        const double baseline_gib =
            (static_cast<double>(L) * static_cast<double>(max_ctx) *
             static_cast<double>(cfg_.row_bytes)) / gib;

        r.valid                  = true;
        r.max_ctx_tokens         = static_cast<size_t>(max_ctx);
        r.num_dsa_layers         = cfg_.num_dsa_layers;
        r.layer_row_bytes        = row_table;
        r.mean_row_bytes         = layer_bytes_sum / static_cast<double>(L);
        r.pageable_ddr5_gib      = ddr5_gib;
        r.causal_prefill_index_ddr5_gib = causal_idx_gib;
        r.baseline_row_bytes     = static_cast<double>(cfg_.row_bytes);
        r.baseline_ddr5_gib      = baseline_gib;
        r.ddr5_saved_gib         = baseline_gib - ddr5_gib;
        r.ddr5_reduction_pct     = (baseline_gib > 0.0)
                                        ? (100.0 * (baseline_gib - ddr5_gib) / baseline_gib)
                                        : 0.0;
        r.l1_split_orvq_vram_mib = l1_mib;
        r.hot_kv_vram_mib        = hot_kv_mib;
        r.sid_cache_vram_mib     = sid_mib;
        r.total_vram_extra_mib   = l1_mib + hot_kv_mib + sid_mib;
        r.pinned_staging_mib     = pinned_mib;
        r.tombstone_bitmap_mib   = tombstone_mib;
        r.vram_safe              = (r.total_vram_extra_mib <= cfg_.max_vram_extra_mib);
        r.ddr5_safe              = (r.pageable_ddr5_gib + causal_idx_gib <= cfg_.max_ddr5_gib);
        r.pinned_safe            = (r.pinned_staging_mib <= cfg_.max_pinned_mib);
        r.causal_prefill_index_safe = causal_idx_safe;
        r.all_safe               = r.vram_safe && r.ddr5_safe && r.pinned_safe && r.causal_prefill_index_safe;
        return r;
    }

    // ---- Paket #7 certified Top-K pruning helpers -------------------------------
    static float ceil_f32(double exact) noexcept {
        float v = static_cast<float>(exact);
        if (static_cast<double>(v) < exact) {
            v = std::nextafter(v, std::numeric_limits<float>::infinity());
        }
        return v;
    }

    // E4M3FN round-to-nearest (half-away) proxy for the L1 Split-ORVQ sketch key.
    static float fp8_e4m3_round_nearest(float x) noexcept {
        const double ax = std::fabs(static_cast<double>(x));
        if (!(ax <= 448.0)) {
            return (ax > 448.0) ? std::copysign(448.0f, x) : x;
        }
        double step;
        if (ax < (1.0 / 64.0)) {
            step = 1.0 / 512.0; // subnormal grid 2^-9
        } else {
            int e = 0;
            (void)std::frexp(ax, &e);
            step = std::ldexp(1.0, e - 4); // 3 mantissa bits: ulp = 2^(e-4) for x in [2^(e-1), 2^e)
        }
        const double q = std::floor(ax / step + 0.5) * step;
        return static_cast<float>(std::copysign(q, static_cast<double>(x)));
    }

    // shortcut: L1 k_hat is modeled as per-band FP8 E4M3 over the B*=4 bands (per-band max-abs
    //           scale). Swap for the real Split-ORVQ codebook dequant once the GPU L1 layout is
    //           wired; the certified bounds stay 0-FN for any k_hat because r = k_true - k_hat is exact.
    static void quantize_band4_fp8(const float* k_true, float* k_hat) noexcept {
        for (size_t b = 0ULL; b < CertBandLayout::kNumBands; ++b) {
            const size_t lo = CertBandLayout::kBandBounds[b];
            const size_t hi = CertBandLayout::kBandBounds[b + 1];
            float amax = 0.0f;
            for (size_t d = lo; d < hi; ++d) {
                amax = std::max(amax, std::fabs(k_true[d]));
            }
            const float scale = amax * (1.0f / 448.0f);
            for (size_t d = lo; d < hi; ++d) {
                k_hat[d] = (scale > 0.0f && std::isfinite(scale))
                               ? fp8_e4m3_round_nearest(k_true[d] / scale) * scale
                               : 0.0f;
            }
        }
    }

    struct CertBounds {
        double s_ub    = std::numeric_limits<double>::infinity();  // certified upper bound (0 FN)
        double s_lb    = -std::numeric_limits<double>::infinity(); // certified lower bound
        double s_naive = std::numeric_limits<double>::infinity();  // naive per-head UB (parity ref)
        CertBandLayout::ResidualVec r_band{};                      // preserved 4-band residual radii
    };

    // S_ub = min(B*=4 per-head band UB, B*=4 Feasible Band Max-Min UB, scalar feasible Max-Min UB);
    // preserves exact per-band 4-band radii r_b4 instead of collapsing into scalar r_bound!
    CertBounds cert_bounds(const longctx_accel::SidCacheWorkingSet::QueryVec& q,
                           const longctx_accel::SidCacheWorkingSet::WeightVec& w,
                           const CertKeyVec& k_true) const noexcept {
        using Pruner = longctx_accel::SplitOrvqCertPruner;
        constexpr size_t H = Pruner::kNumHeads;
        constexpr size_t D = Pruner::kHeadDim;

        std::array<float, D> k_hat{};
        quantize_band4_fp8(k_true.data(), k_hat.data());

        double khat_sq = 0.0;
        for (size_t d = 0ULL; d < D; ++d) {
            khat_sq += static_cast<double>(k_hat[d]) * static_cast<double>(k_hat[d]);
        }
        const float k_hat_norm = ceil_f32(std::sqrt(khat_sq));

        Pruner::ScoreVec d_hat{};
        float q_norm[H]{};
        float q_raw[H][D]{};
        float w_raw[H]{};
        for (size_t h = 0ULL; h < H; ++h) {
            double dot = 0.0;
            double q_sq = 0.0;
            for (size_t d = 0ULL; d < D; ++d) {
                const double qd = static_cast<double>(q[h][d]);
                dot += qd * static_cast<double>(k_hat[d]);
                q_sq += qd * qd;
                q_raw[h][d] = q[h][d];
            }
            d_hat[h]  = static_cast<float>(dot);
            q_norm[h] = ceil_f32(std::sqrt(q_sq));
            w_raw[h]  = w[h];
        }

        std::array<float, D> res{};
        for (size_t d = 0ULL; d < D; ++d) {
            res[d] = k_true[d] - k_hat[d];
        }
        const CertBandLayout::ResidualVec r_b4 =
            CertBandLayout::compute_band_residual_norms(res, /*apply_fp8_ceil=*/true);

        double r_sq = 0.0;
        for (size_t b = 0ULL; b < CertBandLayout::kNumBands; ++b) {
            r_sq += static_cast<double>(r_b4[b]) * static_cast<double>(r_b4[b]);
        }
        const float r_bound = ceil_f32(std::sqrt(r_sq)); // >= ||k_true - k_hat||_2 (for naive ref)

        CertBounds out{};
        out.r_band = r_b4;
        const double ub_b4 =
            CertBandLayout::compute_certified_upper_bound(q, w, d_hat, r_b4, k_hat_norm);
        const double ub_band_mm =
            Pruner::signed_relu_joint_band_upper_bound_feasible<CertBandLayout::kNumBands>(
                d_hat.data(), q_norm, w_raw, r_b4, CertBandLayout::kBandBounds, q_raw, k_hat_norm);
        const double ub_joint = Pruner::signed_relu_joint_upper_bound_feasible(
            d_hat.data(), q_norm, w_raw, r_bound, q_raw, k_hat_norm);
        out.s_naive = Pruner::signed_relu_naive_upper_bound(d_hat.data(), q_norm, w_raw, r_bound, k_hat_norm);
        out.s_ub    = std::min({ub_b4, ub_band_mm, ub_joint});

        double s_lb = 0.0;
        for (size_t h = 0ULL; h < H; ++h) {
            const double delta_h = CertBandLayout::accumulate_head_error_bound(q[h], r_b4, k_hat_norm);
            const double wh      = static_cast<double>(w[h]);
            const double dh      = static_cast<double>(d_hat[h]);
            s_lb += (wh >= 0.0) ? wh * std::max(0.0, dh - delta_h)
                                : wh * std::max(0.0, dh + delta_h);
        }
        // Fail-closed: a non-finite lower bound must never raise tau_k.
        out.s_lb = std::isfinite(s_lb)
                       ? std::nextafter(s_lb, -std::numeric_limits<double>::infinity())
                       : -std::numeric_limits<double>::infinity();
        return out;
    }

    // Rebuild layer l's causal prefill index from the pool's written rows [0, active_seq_len(l)).
    // Used after rollback_to() and on in-place row overwrite so stale keys never outlive their ids.
    void rebuild_screener(size_t l) {
        if (l >= screeners_.size()) return;
        longctx_accel::CausalContentBucketScreener fresh(causal_prefill_buckets_);
        const size_t len = pool_.active_seq_len(l);
        for (size_t t = 0ULL; t < len; ++t) {
            const uint8_t* ptr = pool_.row_ptr(static_cast<int>(l), t);
            if (ptr == nullptr) continue; // never-written gap rows are not indexed
            eden_kv::EdenK4V2Slot slot{};
            std::memcpy(&slot, ptr, kEdenK4V2RowBytes);
            eden_kv::unpack_k4(slot, k_signs_[l], scratch_k_eden_.data());
            index_key_from_eden(scratch_k_eden_.data(), scratch_k_idx_);
            fresh.insert(static_cast<uint32_t>(t), scratch_k_idx_);
        }
        screeners_[l] = std::move(fresh);
    }

    template <typename KeepPred>
    void prune_successor_peaks(KeepPred&& keep) {
        const size_t L = successor_.num_layers();
        const size_t H = successor_.sharp_heads_per_layer();
        std::vector<std::vector<uint32_t>> kept(H);

        for (size_t l = 0ULL; l < L; ++l) {
            bool any_removed = false;
            for (size_t h = 0ULL; h < H; ++h) {
                const auto& peaks = successor_.tracked_peaks(l, h);
                kept[h].clear();
                for (uint32_t p : peaks) {
                    if (keep(p)) {
                        kept[h].push_back(p);
                    } else {
                        any_removed = true;
                    }
                }
            }
            if (any_removed) {
                successor_.reset_layer(l);
                for (size_t h = 0ULL; h < H; ++h) {
                    if (!kept[h].empty()) {
                        successor_.record_wave_peaks(l, h, kept[h]);
                    }
                }
            }
        }
    }

    bool                                        initialized_ = false;
    EightMRuntimeConfig                         cfg_{};
    uint64_t                                    epoch_       = 0ULL;
    uint8_t                                     active_buf_  = 0u;

    LazyChunkedKvPool                           pool_{};
    HotKvLruTracker                             tracker_{};
    LazyKvBridge                                bridge_{};
    HotKvSlotRemapper                           remapper_{};
    tombstone_journal::TombstoneBitmap          tombstones_{0ULL};
    longctx_accel::SuccessorInjectionTracker    successor_{};
    longctx_accel::SidCacheWorkingSet           sid_cache_{};
    std::vector<bool>                           sid_layer_valid_{};

    std::vector<eden_kv::RademacherSigns>       k_signs_{};
    std::vector<eden_kv::RademacherSigns>       v_signs_{};

    std::vector<uint32_t>                       scratch_row_merged_{};
    std::vector<std::vector<uint32_t>>          scratch_wave_lists_{};
    std::vector<uint8_t>                        scratch_row_buf_{};

    // Paket #7 (W8-2) state: opt-in causal prefill index + certified-pruning scratch.
    std::vector<longctx_accel::CausalContentBucketScreener> screeners_{};
    size_t                                           causal_prefill_buckets_ = 0ULL;
    CertKeyVec                                       scratch_k_idx_{};
    std::array<float, eden_kv::kHeadDim>             scratch_k_eden_{};
    std::vector<double>                              scratch_cert_ub_{};
    std::vector<double>                              scratch_cert_lb_{};
    // R13-2 Alt E2: multiplicity-weighted NoPE deduplication metadata (+ln(mult) logit bias).
    std::vector<uint32_t>                            nope_slot_multiplicities_{};
    std::vector<double>                              nope_slot_logit_biases_{};
};

} // namespace rt8m
} // namespace nemochonk
} // namespace hf
