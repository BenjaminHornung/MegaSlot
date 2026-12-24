#pragma once

// ============================================================================
// W6-6: 4M-8M Zero-Kernel-Rewrite Slot-Indirection Adapter
// ----------------------------------------------------------------------------
// Bridges LazyKvBridge (pageable DDR5 WHT K4V2 pool + 32 MiB ping-pong pinned
// staging ring + HotKvLruTracker) directly to the existing `dsa_k4v2_sparse_mqa`
// GPU kernel by remapping logical token indices tok in [0, 8M) to physical
// VRAM Hot-KV slot indices slot in [0, S) (-1 for truncated/tombstoned/invalid).
//
// Memory Budget @ 8M (8 DSA layers, 240 B exact WHT K4V2 payload):
//   - Hot-KV VRAM cache : 8 * 16,384 * 240 B = 30.00 MiB VRAM
//   - Pinned staging    : 2 * 16 MiB         = 32.00 MiB (hard <= 32 MiB cap)
//   - Total extra       :                      62.00 MiB
//   - Pageable DDR5     : 8 * 8,388,608 * 240 B = 15.00 GiB (lazy 256K chunks)
//   - Tombstone bitmap  : 8,388,608 / 8      =  1.00 MiB
//
// Zero runtime heap allocations after init(). Header-only C++20. Zero CUDA/HIP.
// ============================================================================

#include "nemochonk_lazy_kv_bridge.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

namespace hf {
namespace nemochonk {

// ----------------------------------------------------------------------------
// 1M / 4M / 8M Footprint Accounting
// ----------------------------------------------------------------------------

inline constexpr size_t kLazyKvSlotRemapDefaultSlots  = 16384ULL; // 30.00 MiB @ 8L x 240 B
inline constexpr size_t kLazyKvSlotRemapMaxExtraBytes = 62ULL * kLazyKvMiB; // 30 MiB VRAM + 32 MiB pinned
inline constexpr size_t kLazyKvSeqTier1M              = 1ULL * 1048576ULL;  // 1,048,576
inline constexpr size_t kLazyKvSeqTier4M              = 4ULL * 1048576ULL;  // 4,194,304

struct LazyKv8mFootprint {
    bool   valid                        = false;
    int    num_dsa_layers               = 0;
    size_t row_bytes                    = 0;
    size_t row_stride_bytes             = 0;
    size_t hot_slots_per_layer          = 0;
    size_t hot_vram_bytes               = 0;
    size_t half_buffer_bytes            = 0;
    size_t pinned_staging_bytes         = 0;
    size_t total_extra_bytes            = 0; // hot_vram_bytes + pinned_staging_bytes
    size_t pageable_ddr5_bytes_1m       = 0;
    size_t pageable_ddr5_bytes_4m       = 0;
    size_t pageable_ddr5_bytes_8m       = 0;
    size_t tombstone_bitmap_bytes_8m    = 0;
    bool   fits_pinned_32mib_cap        = false;
    bool   fits_total_extra_62mib_cap   = false;

    double hot_vram_mib() const noexcept {
        return static_cast<double>(hot_vram_bytes) / static_cast<double>(kLazyKvMiB);
    }
    double pinned_staging_mib() const noexcept {
        return static_cast<double>(pinned_staging_bytes) / static_cast<double>(kLazyKvMiB);
    }
    double total_extra_mib() const noexcept {
        return static_cast<double>(total_extra_bytes) / static_cast<double>(kLazyKvMiB);
    }
    double ddr5_gib_1m() const noexcept {
        return static_cast<double>(pageable_ddr5_bytes_1m) / static_cast<double>(kLazyKvGiB);
    }
    double ddr5_gib_4m() const noexcept {
        return static_cast<double>(pageable_ddr5_bytes_4m) / static_cast<double>(kLazyKvGiB);
    }
    double ddr5_gib_8m() const noexcept {
        return static_cast<double>(pageable_ddr5_bytes_8m) / static_cast<double>(kLazyKvGiB);
    }
    double tombstone_mib_8m() const noexcept {
        return static_cast<double>(tombstone_bitmap_bytes_8m) / static_cast<double>(kLazyKvMiB);
    }
};

inline LazyKv8mFootprint compute_lazy_kv_8m_footprint(
    int    num_dsa_layers      = kLazyKvDefaultTrunkDsaLayers,
    size_t hot_slots_per_layer = kLazyKvSlotRemapDefaultSlots,
    size_t row_bytes           = kLazyKvBridgeK4V2RowBytes,
    size_t row_stride_bytes    = kLazyKvBridgeK4V2RowBytes,
    size_t half_buffer_bytes   = kLazyKvBridgeDefaultHalfBytes) noexcept
{
    LazyKv8mFootprint fp{};
    if (num_dsa_layers <= 0 || hot_slots_per_layer == 0ULL ||
        row_bytes == 0ULL || row_stride_bytes < row_bytes ||
        half_buffer_bytes == 0ULL) {
        return fp;
    }

    const size_t L = static_cast<size_t>(num_dsa_layers);
    size_t hot_slots_total = 0ULL;
    size_t hot_bytes       = 0ULL;
    size_t pinned_bytes    = 0ULL;
    size_t extra_bytes     = 0ULL;
    size_t per_tok_bytes   = 0ULL;
    size_t ddr5_1m         = 0ULL;
    size_t ddr5_4m         = 0ULL;
    size_t ddr5_8m         = 0ULL;

    if (lazy_kv_mul_overflow(L, hot_slots_per_layer, &hot_slots_total) ||
        lazy_kv_mul_overflow(hot_slots_total, row_bytes, &hot_bytes) ||
        lazy_kv_mul_overflow(half_buffer_bytes, 2ULL, &pinned_bytes) ||
        lazy_kv_add_overflow(hot_bytes, pinned_bytes, &extra_bytes) ||
        lazy_kv_mul_overflow(L, row_stride_bytes, &per_tok_bytes) ||
        lazy_kv_mul_overflow(per_tok_bytes, kLazyKvSeqTier1M, &ddr5_1m) ||
        lazy_kv_mul_overflow(per_tok_bytes, kLazyKvSeqTier4M, &ddr5_4m) ||
        lazy_kv_mul_overflow(per_tok_bytes, kLazyKvSeqTier8M, &ddr5_8m)) {
        return fp;
    }

    fp.valid                      = true;
    fp.num_dsa_layers             = num_dsa_layers;
    fp.row_bytes                  = row_bytes;
    fp.row_stride_bytes           = row_stride_bytes;
    fp.hot_slots_per_layer        = hot_slots_per_layer;
    fp.hot_vram_bytes             = hot_bytes;
    fp.half_buffer_bytes          = half_buffer_bytes;
    fp.pinned_staging_bytes       = pinned_bytes;
    fp.total_extra_bytes          = extra_bytes;
    fp.pageable_ddr5_bytes_1m     = ddr5_1m;
    fp.pageable_ddr5_bytes_4m     = ddr5_4m;
    fp.pageable_ddr5_bytes_8m     = ddr5_8m;
    fp.tombstone_bitmap_bytes_8m  = (kLazyKvSeqTier8M + 7ULL) / 8ULL;
    fp.fits_pinned_32mib_cap      = (pinned_bytes <= kLazyKvBridgeMaxPinnedBytes);
    fp.fits_total_extra_62mib_cap = (extra_bytes <= kLazyKvSlotRemapMaxExtraBytes);
    return fp;
}

// ----------------------------------------------------------------------------
// Config, Scatter Descriptor, and Wave Telemetry
// ----------------------------------------------------------------------------

struct LazyKvSlotRemapConfig {
    int    num_dsa_layers       = kLazyKvDefaultTrunkDsaLayers; // 8 trunk layers
    size_t max_verify_rows      = 7ULL;                         // M <= 7 default (<= 64)
    size_t max_topk_per_row     = kLazyKvBridgeMaxTopKPerRow;   // K <= 2048
    size_t hot_slots_per_layer  = kLazyKvSlotRemapDefaultSlots; // S = 16,384 (30.00 MiB @ 8L x 240 B)
    size_t max_pinned_per_layer = 0ULL;                         // Reserved pinned slots (e.g. sink tokens)
    size_t row_bytes            = kLazyKvBridgeK4V2RowBytes;    // 240 B exact WHT K4V2
    size_t half_buffer_bytes    = kLazyKvBridgeDefaultHalfBytes;// 16 MiB x 2 = 32 MiB pinned staging
};

// Physical scatter entry mapping one row inside a pinned staging slab directly
// to its destination VRAM Hot-KV slot.
struct SlabScatterEntry {
    uint64_t staging_off = 0;
    int32_t  vram_slot   = -1;
    int32_t  layer       = -1;
    uint16_t row_bytes   = 0;
};

struct LazyKvSlotRemapStats {
    bool     ok                 = false;
    uint64_t wave_epoch         = 0;
    size_t   M                  = 0;
    size_t   K_stride           = 0;
    size_t   total_input_slots  = 0; // L * M * K_stride
    size_t   truncated_skipped  = 0; // Entries beyond dynamic topk_counts[m] (0 DMA)
    size_t   sentinel_skipped   = 0; // Entries == -1 inside [0, K_eff) (0 DMA)
    size_t   tombstoned_skipped = 0; // Dead tokens remapped to -1 (0 DMA)
    size_t   missing_skipped    = 0; // Unwritten/OOB tokens when allow_missing (remapped to -1)
    size_t   kept_entries       = 0; // Remapped slots >= 0 guaranteed resident in VRAM
    size_t   union_count        = 0;
    size_t   hit_count          = 0;
    size_t   miss_count         = 0;
    size_t   bytes_staged       = 0;
    double   hit_rate           = 0.0;
    double   pci_est_ms         = 0.0;
    uint32_t slabs_used         = 0;
    size_t   scatter_count      = 0;
};

// ----------------------------------------------------------------------------
// LazyKvSlotRemapper
// ----------------------------------------------------------------------------
// Ownership / threading contract:
//   - Not internally synchronized. Caller holds exclusive lock across
//     remap_wave / on_truncate / on_spec_reject.
//   - Zero runtime heap allocations in remap_wave() after init().
//   - Fail-closed intra-wave eviction safety:
//       * At init(): enforces max_verify_rows * max_topk_per_row <=
//         hot_slots_per_layer - max_pinned_per_layer.
//       * At remap_wave(): enforces M * K_stride <=
//         tracker.slots_per_layer() - tracker.pinned_count(l) for every layer.
// ----------------------------------------------------------------------------

class LazyKvSlotRemapper {
public:
    LazyKvSlotRemapper() = default;

    LazyKvSlotRemapper(const LazyKvSlotRemapper&) = delete;
    LazyKvSlotRemapper& operator=(const LazyKvSlotRemapper&) = delete;

    bool init(const LazyKvSlotRemapConfig& cfg) {
        release();

        if (cfg.num_dsa_layers <= 0 ||
            cfg.max_verify_rows == 0ULL || cfg.max_verify_rows > kLazyKvMaxWaveVerifySlots ||
            cfg.max_topk_per_row == 0ULL ||
            cfg.hot_slots_per_layer == 0ULL ||
            cfg.hot_slots_per_layer > static_cast<size_t>(std::numeric_limits<int32_t>::max()) ||
            cfg.max_pinned_per_layer > cfg.hot_slots_per_layer ||
            cfg.row_bytes == 0ULL ||
            cfg.row_bytes > static_cast<size_t>(std::numeric_limits<uint16_t>::max())) {
            return false;
        }

        // Strict intra-wave self-eviction guard: S >= max_M * max_K + max_pinned.
        size_t max_wave_per_layer = 0ULL;
        if (lazy_kv_mul_overflow(cfg.max_verify_rows, cfg.max_topk_per_row, &max_wave_per_layer)) {
            return false;
        }
        const size_t avail_slots = cfg.hot_slots_per_layer - cfg.max_pinned_per_layer;
        if (max_wave_per_layer > avail_slots) {
            return false;
        }

        const size_t L = static_cast<size_t>(cfg.num_dsa_layers);
        size_t total_table_entries = 0ULL;
        if (lazy_kv_mul_overflow(L, max_wave_per_layer, &total_table_entries)) {
            return false;
        }

        const LazyKv8mFootprint fp = compute_lazy_kv_8m_footprint(
            cfg.num_dsa_layers,
            cfg.hot_slots_per_layer,
            cfg.row_bytes,
            cfg.row_bytes,
            cfg.half_buffer_bytes);
        if (!fp.valid) {
            return false;
        }

        cfg_       = cfg;
        footprint_ = fp;

        // Pre-allocate bounded remapped index table [L][max_M][max_K] filled with -1.
        remapped_table_.assign(total_table_entries, -1);

        // Pre-allocate bounded scatter list for all possible misses in one wave.
        scatter_entries_.reserve(total_table_entries);

        // Pre-allocate per-layer, per-row filtered token lists (zero allocs in hot path).
        filtered_lists_.resize(L);
        for (size_t l = 0ULL; l < L; ++l) {
            filtered_lists_[l].resize(cfg.max_verify_rows);
            for (size_t m = 0ULL; m < cfg.max_verify_rows; ++m) {
                filtered_lists_[l][m].reserve(cfg.max_topk_per_row);
            }
        }

        last_M_        = 0ULL;
        last_K_stride_ = 0ULL;
        initialized_   = true;
        return true;
    }

    void release() noexcept {
        remapped_table_.clear();
        scatter_entries_.clear();
        filtered_lists_.clear();
        cfg_           = {};
        footprint_     = {};
        last_M_        = 0ULL;
        last_K_stride_ = 0ULL;
        initialized_   = false;
    }

    bool is_initialized() const noexcept { return initialized_; }
    const LazyKvSlotRemapConfig& config() const noexcept { return cfg_; }
    const LazyKv8mFootprint& footprint() const noexcept { return footprint_; }

    size_t max_verify_rows() const noexcept { return cfg_.max_verify_rows; }
    size_t max_topk_per_row() const noexcept { return cfg_.max_topk_per_row; }
    size_t last_M() const noexcept { return last_M_; }
    size_t last_K_stride() const noexcept { return last_K_stride_; }

    size_t remapped_layer_stride() const noexcept {
        return cfg_.max_verify_rows * cfg_.max_topk_per_row;
    }
    size_t remapped_row_stride() const noexcept {
        return cfg_.max_topk_per_row;
    }

    const int32_t* remapped_layer(int layer) const noexcept {
        if (!initialized_ || layer < 0 || layer >= cfg_.num_dsa_layers) return nullptr;
        return remapped_table_.data() + static_cast<size_t>(layer) * remapped_layer_stride();
    }

    const int32_t* remapped_row(int layer, size_t m) const noexcept {
        if (!initialized_ || layer < 0 || layer >= cfg_.num_dsa_layers || m >= cfg_.max_verify_rows) {
            return nullptr;
        }
        return remapped_table_.data() +
               static_cast<size_t>(layer) * remapped_layer_stride() +
               m * cfg_.max_topk_per_row;
    }

    int32_t get_remapped_slot(int layer, size_t m, size_t k) const noexcept {
        if (!initialized_ || layer < 0 || layer >= cfg_.num_dsa_layers ||
            m >= cfg_.max_verify_rows || k >= cfg_.max_topk_per_row) {
            return -1;
        }
        return remapped_table_[table_offset(static_cast<size_t>(layer), m, k)];
    }

    // Copies tightly packed [M][K] remapped slot indices for `layer` into `dst`.
    bool copy_remapped_packed(int layer, size_t M, size_t K, int32_t* dst) const noexcept {
        if (!initialized_ || dst == nullptr || layer < 0 || layer >= cfg_.num_dsa_layers ||
            M > cfg_.max_verify_rows || K > cfg_.max_topk_per_row) {
            return false;
        }
        for (size_t m = 0ULL; m < M; ++m) {
            const int32_t* src = remapped_row(layer, m);
            std::copy_n(src, K, dst + m * K);
        }
        return true;
    }

    const std::vector<SlabScatterEntry>& scatter_entries() const noexcept {
        return scatter_entries_;
    }

    void clear_remapped_table() noexcept {
        std::fill(remapped_table_.begin(), remapped_table_.end(), -1);
        scatter_entries_.clear();
        last_M_        = 0ULL;
        last_K_stride_ = 0ULL;
    }

    // ------------------------------------------------------------------------
    // remap_wave
    // ------------------------------------------------------------------------
    // Input:
    //   topk_idx       : flat [L][M][K_stride] int32_t logical token indices
    //                    (< 0 treated as sentinel and remapped to -1, 0 DMA)
    //   M              : verify rows in this wave (1 <= M <= max_verify_rows)
    //   K_stride       : row stride in topk_idx (1 <= K_stride <= max_topk_per_row)
    //   topk_counts    : optional [M] dynamic W6-1 positive-support counts
    //                    (clamped to [0, K_stride]); entries >= topk_counts[m]
    //                    are remapped to -1 with 0 lookup / 0 DMA.
    //   bridge         : initialized LazyKvBridge
    //   pool           : initialized LazyChunkedKvPool
    //   tracker        : initialized HotKvLruTracker
    //   on_upload_slab : DMA callback invoked per contiguous staging slab:
    //                    void(const StagingSlabDesc&, const uint8_t* staging_ptr,
    //                         const StagingCopyDesc* descs, size_t n_descs)
    //   tombstones     : optional TombstoneBitmap; dead tokens remapped to -1
    //   allow_missing  : if true, unwritten/OOB rows are skipped & remapped to -1
    // ------------------------------------------------------------------------
    template <typename UploadCallback = std::nullptr_t>
    bool remap_wave(
        const int32_t*                            topk_idx,
        size_t                                    M,
        size_t                                    K_stride,
        const int32_t*                            topk_counts,
        LazyKvBridge&                             bridge,
        const LazyChunkedKvPool&                  pool,
        HotKvLruTracker&                          tracker,
        UploadCallback&&                          on_upload_slab = nullptr,
        LazyKvSlotRemapStats*                     out_stats      = nullptr,
        const tombstone_journal::TombstoneBitmap* tombstones     = nullptr,
        bool                                      allow_missing  = false)
    {
        LazyKvSlotRemapStats stats{};
        stats.M        = M;
        stats.K_stride = K_stride;
        clear_remapped_table();

        if (!initialized_ || topk_idx == nullptr ||
            !bridge.is_initialized() || !pool.is_initialized() || !tracker.is_initialized()) {
            if (out_stats) *out_stats = stats;
            return false;
        }
        if (M == 0ULL || M > cfg_.max_verify_rows ||
            K_stride == 0ULL || K_stride > cfg_.max_topk_per_row) {
            if (out_stats) *out_stats = stats;
            return false;
        }

        const size_t L = static_cast<size_t>(cfg_.num_dsa_layers);
        if (bridge.config().num_dsa_layers != cfg_.num_dsa_layers ||
            bridge.config().row_bytes != cfg_.row_bytes ||
            bridge.config().max_verify_rows < cfg_.max_verify_rows ||
            bridge.config().max_topk_per_row < K_stride ||
            tracker.num_layers() < cfg_.num_dsa_layers ||
            pool.num_layers() < cfg_.num_dsa_layers ||
            pool.row_bytes() != cfg_.row_bytes) {
            if (out_stats) *out_stats = stats;
            return false;
        }

        // Strict runtime intra-wave self-eviction guard:
        // fail closed if M * K_stride > S - pinned_count(l) on any layer.
        size_t mk_req = 0ULL;
        if (lazy_kv_mul_overflow(M, K_stride, &mk_req)) {
            if (out_stats) *out_stats = stats;
            return false;
        }
        const size_t S = tracker.slots_per_layer();
        for (int l = 0; l < cfg_.num_dsa_layers; ++l) {
            const size_t pinned = tracker.pinned_count(l);
            if (pinned > S || mk_req > (S - pinned)) {
                if (out_stats) *out_stats = stats;
                return false;
            }
        }

        if (lazy_kv_mul_overflow(L, mk_req, &stats.total_input_slots)) {
            if (out_stats) *out_stats = stats;
            return false;
        }

        // Phase 1: Filter dynamic W6-1 topk_counts, -1 sentinels, and tombstones.
        // Unused trailing rows [M, max_verify_rows) stay cleared (empty) so zero
        // heap alloc/free occurs on variable M <= max_verify_rows.
        for (size_t l = 0ULL; l < L; ++l) {
            for (size_t m = 0ULL; m < M; ++m) {
                auto& dst = filtered_lists_[l][m];
                dst.clear();

                size_t eff_k = K_stride;
                if (topk_counts != nullptr) {
                    const int32_t raw_c = topk_counts[m];
                    eff_k = (raw_c <= 0) ? 0ULL : std::min(K_stride, static_cast<size_t>(raw_c));
                    stats.truncated_skipped += (K_stride - eff_k);
                }

                const int32_t* row_ptr = topk_idx + (l * mk_req) + (m * K_stride);
                for (size_t k = 0ULL; k < eff_k; ++k) {
                    const int32_t raw_tok = row_ptr[k];
                    if (raw_tok < 0) {
                        ++stats.sentinel_skipped;
                        continue;
                    }
                    const uint32_t tok = static_cast<uint32_t>(raw_tok);
                    if (tok == kLazyKvInvalidToken) {
                        ++stats.sentinel_skipped;
                        continue;
                    }
                    if (tombstones != nullptr && tombstones->is_dead(static_cast<size_t>(tok))) {
                        ++stats.tombstoned_skipped;
                        continue;
                    }
                    dst.push_back(tok);
                }
            }
            for (size_t m = M; m < cfg_.max_verify_rows; ++m) {
                filtered_lists_[l][m].clear();
            }
        }

        // Phase 2: Plan wave via LazyKvBridge and stream each slab to caller DMA callback.
        auto slab_adapter = [&](const StagingSlabDesc& slab,
                                const uint8_t*         staging_ptr,
                                const StagingCopyDesc* descs) {
            for (uint32_t i = 0u; i < slab.desc_count; ++i) {
                SlabScatterEntry sc{};
                sc.staging_off = descs[i].staging_off;
                sc.vram_slot   = descs[i].vram_slot;
                sc.layer       = descs[i].layer;
                sc.row_bytes   = descs[i].row_bytes;
                scatter_entries_.push_back(sc);
            }
            if constexpr (!std::is_same_v<std::decay_t<UploadCallback>, std::nullptr_t>) {
                on_upload_slab(slab, staging_ptr, descs, static_cast<size_t>(slab.desc_count));
            }
        };

        LazyKvWaveTelemetry tel{};
        if (!bridge.plan_dsa_wave(
                filtered_lists_,
                pool,
                tracker,
                &tel,
                tombstones,
                slab_adapter,
                allow_missing)) {
            scatter_entries_.clear();
            if (out_stats) *out_stats = stats;
            return false;
        }

        // Phase 3: Commit active wave so all kept tokens become resident in their slots.
        if (bridge.has_active_wave()) {
            if (!bridge.commit_wave(tracker, tel.wave_epoch)) {
                scatter_entries_.clear();
                if (out_stats) *out_stats = stats;
                return false;
            }
        }

        // Phase 4: Populate remapped_table_[l][m][k] via O(log |U_l|) binary search on
        // LazyKvLayerPlanView::union_tokens (strictly ascending, zero allocations).
        size_t kept = 0ULL;
        for (size_t l = 0ULL; l < L; ++l) {
            const LazyKvLayerPlanView* lp = bridge.layer_plan(static_cast<int>(l));
            if (lp == nullptr) {
                clear_remapped_table();
                if (out_stats) *out_stats = stats;
                return false;
            }
            const auto& u_toks  = lp->union_tokens;
            const auto& u_slots = lp->vram_slots;

            for (size_t m = 0ULL; m < M; ++m) {
                size_t eff_k = K_stride;
                if (topk_counts != nullptr) {
                    const int32_t raw_c = topk_counts[m];
                    eff_k = (raw_c <= 0) ? 0ULL : std::min(K_stride, static_cast<size_t>(raw_c));
                }

                const int32_t* src_row = topk_idx + (l * mk_req) + (m * K_stride);
                int32_t*       dst_row = remapped_table_.data() +
                                         (l * remapped_layer_stride()) +
                                         (m * cfg_.max_topk_per_row);

                for (size_t k = 0ULL; k < eff_k; ++k) {
                    const int32_t raw_tok = src_row[k];
                    if (raw_tok < 0) continue;
                    const uint32_t tok = static_cast<uint32_t>(raw_tok);
                    if (tok == kLazyKvInvalidToken) continue;
                    if (tombstones != nullptr && tombstones->is_dead(static_cast<size_t>(tok))) {
                        continue;
                    }
                    const auto it = std::lower_bound(u_toks.begin(), u_toks.end(), tok);
                    if (it != u_toks.end() && *it == tok) {
                        const size_t u_idx = static_cast<size_t>(it - u_toks.begin());
                        const int32_t slot = u_slots[u_idx];
                        dst_row[k] = slot;
                        if (slot >= 0) {
                            ++kept;
                        }
                    }
                }
            }
        }

        last_M_        = M;
        last_K_stride_ = K_stride;

        stats.ok            = true;
        stats.wave_epoch    = tel.wave_epoch;
        stats.missing_skipped = tel.missing_skipped;
        stats.kept_entries  = kept;
        stats.union_count   = tel.union_count;
        stats.hit_count     = tel.hit_count;
        stats.miss_count    = tel.miss_count;
        stats.bytes_staged  = tel.bytes_staged;
        stats.hit_rate      = tel.hit_rate;
        stats.pci_est_ms    = tel.pci_est_ms;
        stats.slabs_used    = tel.slabs_used;
        stats.scatter_count = scatter_entries_.size();

        if (out_stats) *out_stats = stats;
        return true;
    }

    // ------------------------------------------------------------------------
    // Rollback & Spec-Verify Safety Hooks
    // ------------------------------------------------------------------------
    size_t on_truncate(LazyKvBridge&      bridge,
                       LazyChunkedKvPool& pool,
                       HotKvLruTracker&   tracker,
                       size_t             new_seq_len)
    {
        clear_remapped_table();
        return bridge.on_truncate(pool, tracker, new_seq_len);
    }

    size_t on_spec_reject(LazyKvBridge&      bridge,
                          LazyChunkedKvPool& pool,
                          HotKvLruTracker&   tracker,
                          size_t             committed_len)
    {
        clear_remapped_table();
        return bridge.on_spec_reject(pool, tracker, committed_len);
    }

private:
    size_t table_offset(size_t layer, size_t m, size_t k) const noexcept {
        return layer * remapped_layer_stride() + m * cfg_.max_topk_per_row + k;
    }

    bool                                        initialized_   = false;
    LazyKvSlotRemapConfig                       cfg_{};
    LazyKv8mFootprint                           footprint_{};
    size_t                                      last_M_        = 0ULL;
    size_t                                      last_K_stride_ = 0ULL;
    std::vector<int32_t>                        remapped_table_;
    std::vector<SlabScatterEntry>               scatter_entries_;
    std::vector<std::vector<std::vector<uint32_t>>> filtered_lists_;
};

} // namespace nemochonk
} // namespace hf
