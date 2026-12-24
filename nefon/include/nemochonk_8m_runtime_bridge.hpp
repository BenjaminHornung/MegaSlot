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
    double pageable_ddr5_gib      = 0.0;
    bool   vram_safe              = false;
    bool   ddr5_safe              = false;
    bool   pinned_safe            = false;
    bool   all_safe               = false;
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

        // Conservatively invalidate Hot-KV LRU slots >= lo across all layers so
        // no tombstoned row can ever be served as a stale VRAM hit.
        (void)tracker_.invalidate_all_layers_from(lo);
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
        const double sid_mib =
            (L * static_cast<double>(
                     longctx_accel::SidCacheWorkingSet::kTargetWorkingSetBytes)) / mib;
        const double pinned_mib =
            (2.0 * static_cast<double>(cfg_.half_buffer_bytes)) / mib;
        const double tombstone_mib =
            static_cast<double>(tombstone_journal::TombstoneBitmap::words_for_tokens(
                                    static_cast<size_t>(max_ctx)) *
                                sizeof(uint64_t)) / mib;
        const double ddr5_gib =
            (L * static_cast<double>(max_ctx) * static_cast<double>(cfg_.row_bytes)) / gib;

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
        r.pageable_ddr5_gib      = ddr5_gib;
        r.vram_safe              = (r.total_vram_extra_mib <= cfg_.max_vram_extra_mib);
        r.ddr5_safe              = (r.pageable_ddr5_gib <= cfg_.max_ddr5_gib);
        r.pinned_safe            = (r.pinned_staging_mib <= cfg_.max_pinned_mib);
        r.all_safe               = r.vram_safe && r.ddr5_safe && r.pinned_safe;
        return r;
    }

private:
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
};

} // namespace rt8m
} // namespace nemochonk
} // namespace hf
