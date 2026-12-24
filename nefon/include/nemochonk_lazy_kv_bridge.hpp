#pragma once

// ============================================================================
// W6-4: 8M Workstation Pageable-DDR5 WHT K4V2 + 32 MiB Pinned-Staging Bridge
// ----------------------------------------------------------------------------
// Standalone, header-only C++20 bridge (zero CUDA/HIP, CPU/ASan/UBSan-safe).
//
// Coordinates:
//   - LazyChunkedKvPool (pageable Layer-Major [L][chunk][row * stride] DDR5)
//   - HotKvLruTracker   (L x S VRAM Hot-KV LRU cache with pin & wave-delta)
//   - Optional TombstoneBitmap / AppendOnlyHunkJournal (1.00 MiB @ 8M)
//   - Double-Buffered 32 MiB Pinned-Staging Ring (2 x 16 MiB ping-pong slabs)
//
// Real Silicon Invariants [M]:
//   - WHT K4V2 exact row payload = 240 B/tok/layer (0-ULP lossless transport).
//   - At 8M (8,388,608 tokens):
//       * 8 DSA layers:  8 * 8,388,608 * 240 B = 15.000 GiB pageable DDR5
//       * 9 KV layers:   9 * 8,388,608 * 240 B = 16.875 GiB pageable DDR5
//     Both fit easily inside WSL2's 47.04 GiB pageable DDR5 while keeping
//     pinned staging strictly <= 32 MiB (far below WSL2 /dev/dxg ceiling).
//   - Zero runtime heap allocations in bridge-owned hot paths after init().
//   - Rollback & Spec-Verify Safety:
//       on_truncate(new_seq_len) / on_spec_reject(committed_len) abort all
//       uncommitted waves, discard staged descriptors, bump bridge epoch,
//       invalidate HotKvLruTracker entries >= target_len (including pinned),
//       and truncate/shrink LazyChunkedKvPool.
// ============================================================================

#include "nemochonk_lazy_kv_ring.hpp"
#include "nemochonk_tombstone_journal.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

namespace hf {
namespace nemochonk {

// ----------------------------------------------------------------------------
// Constants & Budget Guard
// ----------------------------------------------------------------------------

inline constexpr size_t kLazyKvBridgeDefaultHalfBytes    = 16ULL * kLazyKvMiB; // 16 MiB x 2 = 32 MiB
inline constexpr size_t kLazyKvBridgeMaxPinnedBytes      = 32ULL * kLazyKvMiB; // Hard 32 MiB cap
inline constexpr size_t kLazyKvBridgeDefaultMinSlabBytes = 64ULL * 1024ULL;    // 64 KiB min slab
inline constexpr size_t kLazyKvBridgeK4V2RowBytes        = kLazyKvRowBytesK4V2; // 240 B exact
inline constexpr double kLazyKvBridgeDefaultMaxHostGiB   = 32.0;               // Safe within 47.04 GiB WSL2
inline constexpr double kLazyKvBridgeDefaultPcieGBs      = 24.0;               // 24 GB/s PCIe estimate
inline constexpr size_t kLazyKvBridgeMaxVerifyRows       = 16ULL;              // Default M <= 7 (headroom to 16)
inline constexpr size_t kLazyKvBridgeMaxTopKPerRow       = 2048ULL;            // DSA top-K <= 2048

struct LazyKvBridgeBudget {
    bool   valid                = false;
    size_t max_seq_tokens       = 0;
    int    num_dsa_layers       = 0;
    size_t row_bytes            = 0;
    size_t row_stride_bytes     = 0;
    size_t pageable_pool_bytes  = 0;
    size_t pinned_staging_bytes = 0;
    size_t half_buffer_bytes    = 0;
    size_t hot_vram_bytes       = 0;
    size_t max_pinned_bytes     = 0;
    size_t max_host_bytes       = 0;
    bool   fits_pinned_cap      = false;
    bool   fits_host_cap        = false;

    double pageable_pool_gib() const noexcept {
        return static_cast<double>(pageable_pool_bytes) / static_cast<double>(kLazyKvGiB);
    }
    double pinned_staging_mib() const noexcept {
        return static_cast<double>(pinned_staging_bytes) / static_cast<double>(kLazyKvMiB);
    }
    double hot_vram_mib() const noexcept {
        return static_cast<double>(hot_vram_bytes) / static_cast<double>(kLazyKvMiB);
    }
};

inline LazyKvBridgeBudget compute_lazy_kv_bridge_budget(
    size_t max_seq_tokens,
    int    num_dsa_layers,
    size_t row_bytes          = kLazyKvBridgeK4V2RowBytes,
    size_t row_stride_bytes   = kLazyKvBridgeK4V2RowBytes,
    size_t half_buffer_bytes  = kLazyKvBridgeDefaultHalfBytes,
    size_t hot_slots_per_layer = kLazyKvHotSlots32K,
    size_t max_pinned_bytes   = kLazyKvBridgeMaxPinnedBytes,
    double max_host_gib       = kLazyKvBridgeDefaultMaxHostGiB) noexcept
{
    LazyKvBridgeBudget b{};
    if (max_seq_tokens == 0ULL || num_dsa_layers <= 0 || row_bytes == 0ULL ||
        row_stride_bytes < row_bytes || half_buffer_bytes == 0ULL || max_host_gib <= 0.0) {
        return b;
    }

    size_t per_layer_bytes = 0ULL;
    size_t pool_bytes      = 0ULL;
    size_t pinned_bytes    = 0ULL;
    size_t hot_slots_total = 0ULL;
    size_t hot_bytes       = 0ULL;

    if (lazy_kv_mul_overflow(max_seq_tokens, row_stride_bytes, &per_layer_bytes) ||
        lazy_kv_mul_overflow(per_layer_bytes, static_cast<size_t>(num_dsa_layers), &pool_bytes) ||
        lazy_kv_mul_overflow(half_buffer_bytes, 2ULL, &pinned_bytes) ||
        lazy_kv_mul_overflow(static_cast<size_t>(num_dsa_layers), hot_slots_per_layer, &hot_slots_total) ||
        lazy_kv_mul_overflow(hot_slots_total, row_bytes, &hot_bytes)) {
        return b;
    }

    const double max_host_bytes_d = max_host_gib * static_cast<double>(kLazyKvGiB);
    const size_t max_host_bytes = (max_host_bytes_d >= static_cast<double>(std::numeric_limits<size_t>::max()))
        ? std::numeric_limits<size_t>::max()
        : static_cast<size_t>(max_host_bytes_d);

    b.valid                = true;
    b.max_seq_tokens       = max_seq_tokens;
    b.num_dsa_layers       = num_dsa_layers;
    b.row_bytes            = row_bytes;
    b.row_stride_bytes     = row_stride_bytes;
    b.pageable_pool_bytes  = pool_bytes;
    b.pinned_staging_bytes = pinned_bytes;
    b.half_buffer_bytes    = half_buffer_bytes;
    b.hot_vram_bytes       = hot_bytes;
    b.max_pinned_bytes     = max_pinned_bytes;
    b.max_host_bytes       = max_host_bytes;
    b.fits_pinned_cap      = (pinned_bytes <= max_pinned_bytes) &&
                             (pinned_bytes <= kLazyKvBridgeMaxPinnedBytes);
    b.fits_host_cap        = (pool_bytes <= max_host_bytes);
    return b;
}

// ----------------------------------------------------------------------------
// Bridge Config & Descriptors
// ----------------------------------------------------------------------------

struct LazyKvBridgeConfig {
    int      num_dsa_layers       = kLazyKvDefaultTrunkDsaLayers; // 8 trunk (or 9 incl. MTP)
    size_t   row_bytes            = kLazyKvBridgeK4V2RowBytes;    // 240 B exact WHT K4V2
    size_t   row_stride_bytes     = kLazyKvBridgeK4V2RowBytes;    // 240 B (or 256 B aligned)
    size_t   max_seq_tokens       = kLazyKvSeqTier8M;             // 8,388,608 default
    size_t   half_buffer_bytes    = kLazyKvBridgeDefaultHalfBytes;// 16 MiB per ping-pong buf (32 MiB total)
    size_t   min_slab_bytes       = kLazyKvBridgeDefaultMinSlabBytes; // 64 KiB target slab granularity
    size_t   max_pinned_bytes     = kLazyKvBridgeMaxPinnedBytes;  // Hard 32 MiB cap
    double   max_host_gib         = kLazyKvBridgeDefaultMaxHostGiB;// 32 GiB cap (within 47.04 GiB WSL2)
    size_t   hot_slots_per_layer  = kLazyKvHotSlots32K;           // 32,768 slots/layer
    size_t   max_verify_rows      = kLazyKvBridgeMaxVerifyRows;   // Pre-alloc bound on M
    size_t   max_topk_per_row     = kLazyKvBridgeMaxTopKPerRow;   // Pre-alloc bound on K <= 2048
    double   pcie_bandwidth_gbs   = kLazyKvBridgeDefaultPcieGBs;  // 24 GB/s
    bool     allocate_staging_buf = true;                         // False when caller passes external pinned ptrs
    uint8_t* external_buf_0       = nullptr;                      // Optional external pinned buffer 0
    uint8_t* external_buf_1       = nullptr;                      // Optional external pinned buffer 1
};

// Exact descriptor for one 240 B WHT K4V2 row staged for H2D transfer.
struct StagingCopyDesc {
    int32_t  layer        = -1;   // DSA layer index [0, L)
    uint32_t host_src_tok = 0;    // Source token index in pageable LazyChunkedKvPool
    uint64_t staging_off  = 0;    // Byte offset inside staging_buffer(buf_idx)
    int32_t  vram_slot    = -1;   // Destination slot inside HotKvLruTracker
    uint32_t slab_idx     = 0;    // Contiguous slab index within this wave
    uint8_t  buf_idx      = 0;    // Double-buffer ping-pong index (0 or 1)
    uint16_t row_bytes    = 0;    // Exact payload bytes (240 for WHT K4V2)
};

// Describes one contiguous staging slab (64 KiB..16 MiB, or smaller tail).
struct StagingSlabDesc {
    uint32_t slab_idx   = 0;
    uint8_t  buf_idx    = 0; // Ping-pong buffer (0 or 1)
    uint32_t desc_begin = 0; // Offset into copy_descs
    uint32_t desc_count = 0; // Number of rows in this slab
    uint64_t byte_len   = 0; // Contiguous bytes <= half_buffer_bytes
};

struct LazyKvWaveTelemetry {
    uint64_t wave_epoch         = 0;
    bool     ok                 = false;
    size_t   layers_planned     = 0;
    size_t   total_requests     = 0; // Raw requested indices across all layers & verify rows
    size_t   tombstoned_skipped = 0; // Filtered out via TombstoneBitmap
    size_t   missing_skipped    = 0; // Unwritten/OOB rows skipped (only if allow_missing)
    size_t   union_count        = 0; // Sum of deduplicated |U_l| across layers
    size_t   hit_count          = 0; // Resident Hot-KV LRU hits
    size_t   miss_count         = 0; // Rows packed into staging (including reserved misses)
    size_t   bytes_staged       = 0; // miss_count * row_bytes
    double   hit_rate           = 0.0; // hit_count / union_count (1.0 if union_count == 0)
    double   pci_est_ms         = 0.0; // bytes_staged / (pcie_bandwidth_gbs * 1e9) * 1000.0
    uint32_t slabs_used         = 0;
    uint64_t max_slab_bytes     = 0;
    uint64_t copy_desc_count    = 0;
};

struct LazyKvWaveHandle {
    uint64_t epoch     = 0;
    bool     active    = false;
    size_t   num_layers = 0;
    std::vector<uint64_t> layer_wave_ids;
};

// Optional pre-sized per-layer outputs for caller inspection / VRAM scatter.
struct LazyKvLayerPlanView {
    int32_t               layer = -1;
    uint64_t              wave_id = 0;
    std::vector<uint32_t> union_tokens;
    std::vector<uint32_t> miss_tokens;
    std::vector<int32_t>  vram_slots;
    std::vector<uint64_t> slot_bitmasks;
};

// ----------------------------------------------------------------------------
// LazyKvBridge
// ----------------------------------------------------------------------------
// Ownership / threading contract:
//   - Not internally synchronized. Caller holds exclusive lock across
//     plan_dsa_wave / commit_wave / abort_wave / on_truncate / on_spec_reject.
//   - Zero runtime heap allocations in bridge-owned staging & descriptor paths
//     once init() succeeds (caller should reserve output containers if reused).
// ----------------------------------------------------------------------------

class LazyKvBridge {
public:
    LazyKvBridge() = default;
    ~LazyKvBridge() { release(); }

    LazyKvBridge(const LazyKvBridge&) = delete;
    LazyKvBridge& operator=(const LazyKvBridge&) = delete;

    bool init(const LazyKvBridgeConfig& cfg) {
        release();

        if (cfg.num_dsa_layers <= 0 || cfg.row_bytes == 0ULL ||
            cfg.row_bytes > static_cast<size_t>(std::numeric_limits<uint16_t>::max()) ||
            cfg.row_stride_bytes < cfg.row_bytes ||
            cfg.half_buffer_bytes < cfg.row_bytes ||
            cfg.max_verify_rows == 0ULL || cfg.max_verify_rows > kLazyKvMaxWaveVerifySlots ||
            cfg.max_topk_per_row == 0ULL || cfg.pcie_bandwidth_gbs <= 0.0) {
            return false;
        }

        const LazyKvBridgeBudget budget = compute_lazy_kv_bridge_budget(
            cfg.max_seq_tokens,
            cfg.num_dsa_layers,
            cfg.row_bytes,
            cfg.row_stride_bytes,
            cfg.half_buffer_bytes,
            cfg.hot_slots_per_layer,
            cfg.max_pinned_bytes,
            cfg.max_host_gib);
        if (!budget.valid || !budget.fits_pinned_cap || !budget.fits_host_cap) {
            return false;
        }

        // External staging pointers must be either both non-null or both null.
        const bool has_ext = (cfg.external_buf_0 != nullptr || cfg.external_buf_1 != nullptr);
        if (has_ext && (cfg.external_buf_0 == nullptr || cfg.external_buf_1 == nullptr)) {
            return false;
        }

        cfg_    = cfg;
        budget_ = budget;

        if (has_ext) {
            staging_bufs_[0] = cfg.external_buf_0;
            staging_bufs_[1] = cfg.external_buf_1;
            owns_staging_[0] = false;
            owns_staging_[1] = false;
        } else if (cfg.allocate_staging_buf) {
            for (int i = 0; i < 2; ++i) {
                void* p = aligned_alloc_64(cfg.half_buffer_bytes);
                if (p == nullptr) {
                    release();
                    return false;
                }
                staging_bufs_[i] = static_cast<uint8_t*>(p);
                owns_staging_[i] = true;
            }
        }

        // Pre-allocate all bridge-owned scratch buffers (zero runtime allocs after init).
        size_t max_per_layer_req = 0ULL;
        size_t max_total_descs   = 0ULL;
        if (lazy_kv_mul_overflow(cfg.max_verify_rows, cfg.max_topk_per_row, &max_per_layer_req) ||
            lazy_kv_mul_overflow(max_per_layer_req, static_cast<size_t>(cfg.num_dsa_layers), &max_total_descs)) {
            release();
            return false;
        }

        rows_per_half_buf_ = cfg.half_buffer_bytes / cfg.row_bytes;
        if (rows_per_half_buf_ == 0ULL) {
            release();
            return false;
        }
        const size_t min_slab_rows = std::max<size_t>(1ULL, cfg.min_slab_bytes / cfg.row_bytes);
        preferred_slab_rows_ = std::min(rows_per_half_buf_, min_slab_rows);

        const size_t max_slabs = (max_total_descs / rows_per_half_buf_) +
                                 static_cast<size_t>(cfg.num_dsa_layers) + 8ULL;

        copy_descs_.reserve(max_total_descs);
        slab_descs_.reserve(max_slabs);
        filtered_lists_.resize(cfg.max_verify_rows);
        for (auto& lst : filtered_lists_) {
            lst.reserve(cfg.max_topk_per_row);
        }
        layer_plans_.resize(static_cast<size_t>(cfg.num_dsa_layers));
        for (int l = 0; l < cfg.num_dsa_layers; ++l) {
            auto& lp = layer_plans_[static_cast<size_t>(l)];
            lp.layer = l;
            lp.union_tokens.reserve(max_per_layer_req);
            lp.miss_tokens.reserve(max_per_layer_req);
            lp.vram_slots.reserve(max_per_layer_req);
            lp.slot_bitmasks.reserve(max_per_layer_req);
        }
        active_wave_.layer_wave_ids.assign(static_cast<size_t>(cfg.num_dsa_layers), 0ULL);
        active_wave_.num_layers = static_cast<size_t>(cfg.num_dsa_layers);
        active_wave_.active = false;
        active_wave_.epoch = 0ULL;

        bridge_epoch_ = 1ULL;
        active_buf_   = 0u;
        initialized_  = true;
        return true;
    }

    void release() noexcept {
        for (int i = 0; i < 2; ++i) {
            if (owns_staging_[i] && staging_bufs_[i] != nullptr) {
                aligned_free_64(staging_bufs_[i]);
            }
            staging_bufs_[i] = nullptr;
            owns_staging_[i] = false;
        }
        copy_descs_.clear();
        slab_descs_.clear();
        filtered_lists_.clear();
        layer_plans_.clear();
        active_wave_.layer_wave_ids.clear();
        active_wave_.active = false;
        active_wave_.epoch  = 0ULL;
        active_wave_.num_layers = 0ULL;
        initialized_ = false;
        rows_per_half_buf_ = 0ULL;
        preferred_slab_rows_ = 0ULL;
        active_buf_ = 0u;
    }

    bool is_initialized() const noexcept { return initialized_; }
    const LazyKvBridgeConfig& config() const noexcept { return cfg_; }
    const LazyKvBridgeBudget& budget() const noexcept { return budget_; }
    uint64_t bridge_epoch() const noexcept { return bridge_epoch_; }
    uint8_t active_buffer_index() const noexcept { return active_buf_; }
    size_t rows_per_half_buffer() const noexcept { return rows_per_half_buf_; }
    bool has_active_wave() const noexcept { return active_wave_.active; }

    uint8_t* staging_buffer(uint8_t buf_idx) noexcept {
        return (buf_idx < 2u) ? staging_bufs_[buf_idx] : nullptr;
    }
    const uint8_t* staging_buffer(uint8_t buf_idx) const noexcept {
        return (buf_idx < 2u) ? staging_bufs_[buf_idx] : nullptr;
    }

    const std::vector<StagingCopyDesc>& copy_descs() const noexcept { return copy_descs_; }
    const std::vector<StagingSlabDesc>& slab_descs() const noexcept { return slab_descs_; }
    const LazyKvLayerPlanView* layer_plan(int layer) const noexcept {
        if (!initialized_ || layer < 0 || static_cast<size_t>(layer) >= layer_plans_.size()) {
            return nullptr;
        }
        return &layer_plans_[static_cast<size_t>(layer)];
    }

    uint64_t total_uncommitted_invalidations() const noexcept { return uncommitted_invalidations_; }
    uint64_t total_commits() const noexcept { return total_commits_; }
    uint64_t total_aborts() const noexcept { return total_aborts_; }
    uint64_t total_tombstoned_skipped() const noexcept { return total_tombstoned_skipped_; }
    uint64_t total_bytes_staged() const noexcept { return total_bytes_staged_; }

    // Pins sink tokens [0, sink_count) on all DSA layers in `tracker`.
    // Returns number of successful per-layer pins (sink_count * L on full success).
    size_t pin_sink_tokens(HotKvLruTracker& tracker, uint32_t sink_count) {
        if (!initialized_) return 0ULL;
        const int L = std::min(cfg_.num_dsa_layers, tracker.num_layers());
        size_t pinned = 0ULL;
        for (int l = 0; l < L; ++l) {
            for (uint32_t tok = 0u; tok < sink_count; ++tok) {
                if (tracker.pin_token(l, tok)) {
                    ++pinned;
                }
            }
        }
        return pinned;
    }

    // ------------------------------------------------------------------------
    // plan_dsa_wave
    // ------------------------------------------------------------------------
    // Input:
    //   per_layer_topk_lists[layer][verify_row] -> selected token indices
    //     (layer in [0, L), verify_row M <= max_verify_rows, K <= max_topk_per_row)
    //   pool       : pageable DDR5 LazyChunkedKvPool (WHT K4V2 240 B rows)
    //   tracker    : HotKvLruTracker VRAM cache
    //   tombstones : optional TombstoneBitmap (1.00 MiB @ 8M); dead tokens skipped
    //   on_slab_ready(const StagingSlabDesc& slab, const uint8_t* slab_ptr,
    //                 const StagingCopyDesc* descs)
    //              : optional callback invoked as each contiguous slab finishes
    //                packing (required to stream > 2 slabs > 32 MiB cleanly!).
    //
    // Output:
    //   out_telemetry : hit_rate, bytes_staged, pci_est_ms @ 24 GB/s,
    //                   tombstoned_skipped, slabs_used, max_slab_bytes, etc.
    //   copy_descs()  : exact (layer, host_src_tok, staging_off, vram_slot, buf_idx)
    //   slab_descs()  : exact contiguous slab boundaries (<= half_buffer_bytes)
    //
    // After consuming staged slabs, call commit_wave(tracker, wave_epoch) on
    // success or abort_wave(tracker, wave_epoch) on failure.
    // ------------------------------------------------------------------------
    template <typename SlabCallback = std::nullptr_t>
    bool plan_dsa_wave(
        const std::vector<std::vector<std::vector<uint32_t>>>& per_layer_topk_lists,
        const LazyChunkedKvPool&                               pool,
        HotKvLruTracker&                                       tracker,
        LazyKvWaveTelemetry*                                   out_telemetry = nullptr,
        const tombstone_journal::TombstoneBitmap*              tombstones    = nullptr,
        SlabCallback&&                                         on_slab_ready = nullptr,
        bool                                                   allow_missing = false)
    {
        LazyKvWaveTelemetry tel{};
        tel.wave_epoch = bridge_epoch_;
        copy_descs_.clear();
        slab_descs_.clear();

        if (!initialized_ || !pool.is_initialized() || !tracker.is_initialized() ||
            active_wave_.active) {
            if (out_telemetry) *out_telemetry = tel;
            return false;
        }
        if (per_layer_topk_lists.size() != static_cast<size_t>(cfg_.num_dsa_layers) ||
            tracker.num_layers() < cfg_.num_dsa_layers ||
            pool.num_layers() < cfg_.num_dsa_layers ||
            pool.row_bytes() != cfg_.row_bytes) {
            if (out_telemetry) *out_telemetry = tel;
            return false;
        }

        // Phase 1: Filter tombstones & missing tokens, then run HotKvLru wave-union delta per layer.
        for (int l = 0; l < cfg_.num_dsa_layers; ++l) {
            active_wave_.layer_wave_ids[static_cast<size_t>(l)] = 0ULL;
            auto& lp = layer_plans_[static_cast<size_t>(l)];
            lp.wave_id = 0ULL;
            lp.union_tokens.clear();
            lp.miss_tokens.clear();
            lp.vram_slots.clear();
            lp.slot_bitmasks.clear();

            const auto& layer_rows = per_layer_topk_lists[static_cast<size_t>(l)];
            if (layer_rows.empty() || layer_rows.size() > cfg_.max_verify_rows) {
                abort_partial_layers(tracker, l);
                if (out_telemetry) *out_telemetry = tel;
                return false;
            }

            const size_t M = layer_rows.size();
            const size_t layer_len = pool.active_seq_len(static_cast<size_t>(l));

            filtered_lists_.resize(M);
            for (size_t m = 0ULL; m < M; ++m) {
                auto& dst = filtered_lists_[m];
                dst.clear();
                const auto& src = layer_rows[m];
                tel.total_requests += src.size();
                for (uint32_t tok : src) {
                    if (tok == kLazyKvInvalidToken) {
                        abort_partial_layers(tracker, l);
                        if (out_telemetry) *out_telemetry = tel;
                        return false;
                    }
                    if (tombstones != nullptr && tombstones->is_dead(static_cast<size_t>(tok))) {
                        ++tel.tombstoned_skipped;
                        continue;
                    }
                    const size_t pos = static_cast<size_t>(tok);
                    if (pos >= layer_len || pool.row_ptr(l, pos) == nullptr) {
                        ++tel.missing_skipped;
                        if (!allow_missing) {
                            abort_partial_layers(tracker, l);
                            if (out_telemetry) *out_telemetry = tel;
                            return false;
                        }
                        continue;
                    }
                    dst.push_back(tok);
                }
            }

            WaveDeltaStats lstats{};
            uint64_t wave_id = 0ULL;
            if (!tracker.plan_wave_union_delta(
                    l,
                    filtered_lists_,
                    lp.union_tokens,
                    lp.miss_tokens,
                    lp.vram_slots,
                    lp.slot_bitmasks,
                    &lstats,
                    &wave_id)) {
                abort_partial_layers(tracker, l);
                if (out_telemetry) *out_telemetry = tel;
                return false;
            }

            lp.wave_id = wave_id;
            active_wave_.layer_wave_ids[static_cast<size_t>(l)] = wave_id;
            ++tel.layers_planned;
            tel.union_count += lstats.union_count;
            tel.hit_count   += lstats.hit_count;
            tel.miss_count  += lstats.miss_count;
        }

        // Phase 2: Build flat (layer, host_src_tok, vram_slot) miss descriptors in deterministic order.
        const size_t row_bytes = cfg_.row_bytes;
        uint32_t cur_slab_idx  = 0u;
        uint8_t  cur_buf_idx   = active_buf_;
        uint32_t cur_slab_begin = 0u;
        uint32_t cur_slab_rows = 0u;
        uint64_t cur_slab_off  = 0ULL;

        auto flush_slab = [&]() {
            if (cur_slab_rows == 0u) return;
            StagingSlabDesc slab{};
            slab.slab_idx   = cur_slab_idx;
            slab.buf_idx    = cur_buf_idx;
            slab.desc_begin = cur_slab_begin;
            slab.desc_count = cur_slab_rows;
            slab.byte_len   = cur_slab_off;
            slab_descs_.push_back(slab);
            if (slab.byte_len > tel.max_slab_bytes) {
                tel.max_slab_bytes = slab.byte_len;
            }
            if constexpr (!std::is_same_v<std::decay_t<SlabCallback>, std::nullptr_t>) {
                on_slab_ready(slab, staging_bufs_[cur_buf_idx], copy_descs_.data() + slab.desc_begin);
            }
            ++cur_slab_idx;
            cur_buf_idx    ^= 1u;
            cur_slab_begin  = static_cast<uint32_t>(copy_descs_.size());
            cur_slab_rows   = 0u;
            cur_slab_off    = 0ULL;
        };

        for (int l = 0; l < cfg_.num_dsa_layers; ++l) {
            const auto& lp = layer_plans_[static_cast<size_t>(l)];
            if (lp.miss_tokens.empty()) continue;

            // Two-pointer join: both lp.union_tokens and lp.miss_tokens are strictly ascending.
            size_t u_idx = 0ULL;
            for (uint32_t miss_tok : lp.miss_tokens) {
                while (u_idx < lp.union_tokens.size() && lp.union_tokens[u_idx] < miss_tok) {
                    ++u_idx;
                }
                if (u_idx >= lp.union_tokens.size() || lp.union_tokens[u_idx] != miss_tok) {
                    abort_partial_layers(tracker, cfg_.num_dsa_layers);
                    copy_descs_.clear();
                    slab_descs_.clear();
                    if (out_telemetry) *out_telemetry = tel;
                    return false;
                }

                // Roll to next ping-pong buffer if adding this row would exceed half_buffer_bytes.
                if (cur_slab_rows >= rows_per_half_buf_) {
                    flush_slab();
                }

                const int32_t vram_slot = lp.vram_slots[u_idx];
                const uint8_t* src_row = pool.row_ptr(l, static_cast<size_t>(miss_tok));
                if (src_row == nullptr) {
                    abort_partial_layers(tracker, cfg_.num_dsa_layers);
                    copy_descs_.clear();
                    slab_descs_.clear();
                    if (out_telemetry) *out_telemetry = tel;
                    return false;
                }

                // 0-ULP lossless copy of exact 240 B WHT K4V2 row into active ping-pong staging buffer.
                if (staging_bufs_[cur_buf_idx] != nullptr) {
                    std::memcpy(staging_bufs_[cur_buf_idx] + cur_slab_off, src_row, row_bytes);
                }

                StagingCopyDesc desc{};
                desc.layer        = l;
                desc.host_src_tok = miss_tok;
                desc.staging_off  = cur_slab_off;
                desc.vram_slot    = vram_slot;
                desc.slab_idx     = cur_slab_idx;
                desc.buf_idx      = cur_buf_idx;
                desc.row_bytes    = static_cast<uint16_t>(row_bytes);
                copy_descs_.push_back(desc);

                cur_slab_off += row_bytes;
                ++cur_slab_rows;
            }
        }
        flush_slab();

        // Advance active ping-pong buffer index for the next wave.
        active_buf_ = cur_buf_idx;

        active_wave_.active = (tel.miss_count > 0ULL) || (tel.union_count > 0ULL);
        active_wave_.epoch  = bridge_epoch_;

        tel.ok              = true;
        tel.bytes_staged    = tel.miss_count * row_bytes;
        tel.hit_rate        = (tel.union_count == 0ULL)
            ? 1.0
            : (static_cast<double>(tel.hit_count) / static_cast<double>(tel.union_count));
        tel.pci_est_ms      = (static_cast<double>(tel.bytes_staged) /
                               (cfg_.pcie_bandwidth_gbs * 1e9)) * 1000.0;
        tel.slabs_used      = static_cast<uint32_t>(slab_descs_.size());
        tel.copy_desc_count = static_cast<uint64_t>(copy_descs_.size());

        total_tombstoned_skipped_ += tel.tombstoned_skipped;
        total_bytes_staged_       += tel.bytes_staged;

        if (out_telemetry) *out_telemetry = tel;
        return true;
    }

    // Commits all layer waves from the current active wave after H2D copies succeed.
    bool commit_wave(HotKvLruTracker& tracker, uint64_t expected_epoch = 0ULL) {
        if (!initialized_ || !active_wave_.active) {
            return false;
        }
        if (expected_epoch != 0ULL && expected_epoch != active_wave_.epoch) {
            return false;
        }
        bool all_ok = true;
        for (int l = 0; l < cfg_.num_dsa_layers; ++l) {
            const uint64_t wid = active_wave_.layer_wave_ids[static_cast<size_t>(l)];
            if (wid != 0ULL) {
                if (!tracker.commit_wave(static_cast<size_t>(l), wid)) {
                    all_ok = false;
                }
                active_wave_.layer_wave_ids[static_cast<size_t>(l)] = 0ULL;
            }
        }
        active_wave_.active = false;
        ++total_commits_;
        return all_ok;
    }

    // Aborts all layer waves from the current active wave and discards staged descriptors.
    bool abort_wave(HotKvLruTracker& tracker) {
        if (!initialized_ || !active_wave_.active) {
            return false;
        }
        abort_partial_layers(tracker, cfg_.num_dsa_layers);
        copy_descs_.clear();
        slab_descs_.clear();
        active_wave_.active = false;
        ++total_aborts_;
        return true;
    }

    // ------------------------------------------------------------------------
    // Rollback & Spec-Verify Safety Hooks
    // ------------------------------------------------------------------------
    // Invalidates both HotKvLruTracker and any uncommitted staging slots,
    // preventing stale KV serving after rewind/rollback.
    // Returns number of released DDR5 slabs from LazyChunkedKvPool.
    size_t on_truncate(LazyChunkedKvPool& pool,
                       HotKvLruTracker&   tracker,
                       size_t             new_seq_len)
    {
        if (!initialized_) return 0ULL;
        invalidate_uncommitted_staging(tracker);
        ++bridge_epoch_;
        return rollback_kv_pool_and_tracker(pool, tracker, new_seq_len);
    }

    // Speculative verification rejection hook: identical safety guarantee to
    // on_truncate(committed_len), discarding any draft/uncommitted staging
    // slots and invalidating both HotKvLruTracker and pageable DDR5 >= committed_len.
    size_t on_spec_reject(LazyChunkedKvPool& pool,
                          HotKvLruTracker&   tracker,
                          size_t             committed_len)
    {
        return on_truncate(pool, tracker, committed_len);
    }

private:
    static void* aligned_alloc_64(size_t bytes) noexcept {
        const size_t aligned = lazy_kv_align_up(bytes, kLazyKvCacheLineBytes);
        if (aligned == 0ULL) return nullptr;
#if defined(_WIN32)
        return ::_aligned_malloc(aligned, kLazyKvCacheLineBytes);
#else
        void* ptr = nullptr;
        if (::posix_memalign(&ptr, kLazyKvCacheLineBytes, aligned) != 0) {
            return nullptr;
        }
        return ptr;
#endif
    }

    static void aligned_free_64(void* ptr) noexcept {
        if (ptr == nullptr) return;
#if defined(_WIN32)
        ::_aligned_free(ptr);
#else
        std::free(ptr);
#endif
    }

    void abort_partial_layers(HotKvLruTracker& tracker, int up_to_layer_excl) noexcept {
        const int limit = std::min(up_to_layer_excl, cfg_.num_dsa_layers);
        for (int l = 0; l < limit; ++l) {
            const uint64_t wid = active_wave_.layer_wave_ids[static_cast<size_t>(l)];
            if (wid != 0ULL) {
                (void)tracker.abort_wave(static_cast<size_t>(l), wid);
                active_wave_.layer_wave_ids[static_cast<size_t>(l)] = 0ULL;
            }
        }
        active_wave_.active = false;
    }

    void invalidate_uncommitted_staging(HotKvLruTracker& tracker) noexcept {
        if (active_wave_.active) {
            abort_partial_layers(tracker, cfg_.num_dsa_layers);
            ++total_aborts_;
        }
        if (!copy_descs_.empty() || !slab_descs_.empty()) {
            uncommitted_invalidations_ += copy_descs_.size();
            copy_descs_.clear();
            slab_descs_.clear();
        }
        for (auto& lp : layer_plans_) {
            lp.wave_id = 0ULL;
            lp.union_tokens.clear();
            lp.miss_tokens.clear();
            lp.vram_slots.clear();
            lp.slot_bitmasks.clear();
        }
        active_buf_ = 0u;
    }

    bool                                  initialized_               = false;
    LazyKvBridgeConfig                    cfg_{};
    LazyKvBridgeBudget                    budget_{};
    std::array<uint8_t*, 2>               staging_bufs_{nullptr, nullptr};
    std::array<bool, 2>                   owns_staging_{false, false};
    size_t                                rows_per_half_buf_         = 0ULL;
    size_t                                preferred_slab_rows_       = 0ULL;
    uint8_t                               active_buf_                = 0u;
    uint64_t                              bridge_epoch_              = 0ULL;
    uint64_t                              uncommitted_invalidations_ = 0ULL;
    uint64_t                              total_commits_             = 0ULL;
    uint64_t                              total_aborts_              = 0ULL;
    uint64_t                              total_tombstoned_skipped_  = 0ULL;
    uint64_t                              total_bytes_staged_        = 0ULL;

    std::vector<StagingCopyDesc>          copy_descs_;
    std::vector<StagingSlabDesc>          slab_descs_;
    std::vector<std::vector<uint32_t>>    filtered_lists_;
    std::vector<LazyKvLayerPlanView>      layer_plans_;
    LazyKvWaveHandle                      active_wave_{};
};

} // namespace nemochonk
} // namespace hf
