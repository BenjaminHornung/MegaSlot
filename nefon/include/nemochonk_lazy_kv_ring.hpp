#pragma once

// ============================================================================
// W4-B2: Workstation-Safe 8M-10M Lazy 256K-Chunk Unpinned DDR5 KV Pool
//        (2 MiB THP + 256 B Cacheline-Aligned Row Option + Layer-by-Layer
//         C=4 Staging-Ring Gather)
//        + Hot-KV VRAM Working-Set LRU Cache & Wave-Union Delta Tracker
// ----------------------------------------------------------------------------
// Standalone, zero-dependency C++20 header (zero CUDA/HIP, zero repo includes).
// Safe for host-only C++20 TUs, ASan/UBSan builds, Linux/WSL2, and Windows.
//
// Key Design Grounded in Real 7950X3D [M] Findings (Verify-Triad):
//   - Layer-Major layout: [layer][chunk_id][row_in_chunk * row_stride_bytes]
//   - Row stride options:
//       * 240 B (K4V2 exact; avg 4.50 cachelines/row across 64 B boundaries)
//       * 256 B (cacheline-aligned; exact 4.00 cachelines/row -> +21.4% faster
//                random gather on real 7950X3D [M]!)
//       * 208 B (K3V2: 96 B K3 + 64 B V2 + 48 B metadata)
//       * 192 B (K3V2 compact: exact 3.00 cachelines/row with 32 B metadata)
//   - Lazy 256K-token chunks:
//       * 0 GiB DDR5 allocated on construction / short chats <= 256K
//       * Allocates each chunk ONLY when written / explicitly ensured
//       * Linux/WSL2: anonymous mmap + 2 MiB alignment + madvise(MADV_HUGEPAGE)
//         so 1 layer's 2 MiB pages fit inside Zen-4's 3,072-entry L2 DTLB
//       * Windows: VirtualAlloc(MEM_RESERVE | MEM_COMMIT) demand-paged fallback
//       * Hard workstation max_total_bytes cap prevents OOMing OS/browser/IDEs
//       * truncate_and_shrink() / release_unused_chunks() immediately returns
//         unused chunks to the OS via munmap / VirtualFree
//   - Layer-by-layer C=4 staging-ring gather:
//       * Sorts & deduplicates requested indices per layer (ascending order)
//       * Dispatches in C=4 micro-chunks into caller-supplied contiguous buffer
//         for double-buffered 32 MiB Pinned-Staging-Ring flow-shop overlap
//   - HotKvLruTracker:
//       * L DSA layers x S VRAM cache slots (e.g. 8 x 8,192 x 240 B = 15 MiB,
//         or 8 x 32,768 x 240 B = 60 MiB)
//       * Pinned slots (Sink tokens 0..3 & Ghost-Looper Multi-Hop Needles) with
//         hard max_pinned_per_layer cap so LRU never starves
//       * Deterministic O(1) intrusive doubly-linked LRU
//       * Exact wave-union delta planner:
//           U_n     = union_{m=0..M-1} I_m   (sorted, deduplicated)
//           Delta_n = U_n \ C_VRAM           (exact PCIe misses)
//           1-bit per-slot membership bitmasks (0 cross-slot leakage!)
//           Transact-safe: hits promoted before eviction; capacity check before
//           any mutation so no token in U_n can ever evict another token in U_n
// ============================================================================

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <sys/mman.h>
#  include <unistd.h>
#endif

namespace hf {
namespace nemochonk {

// ----------------------------------------------------------------------------
// Core Constants & Overflow-Safe Arithmetic Helpers
// ----------------------------------------------------------------------------

inline constexpr size_t   kLazyKvMiB                      = size_t{1} << 20;
inline constexpr size_t   kLazyKvGiB                      = size_t{1} << 30;
inline constexpr size_t   kLazyKvCacheLineBytes           = 64ULL;
inline constexpr size_t   kLazyKvThpAlignBytes            = 2ULL * kLazyKvMiB; // 2 MiB THP

inline constexpr size_t   kLazyKvDefaultChunkTokens       = 262144ULL; // 256K tokens/chunk
inline constexpr int      kLazyKvDefaultTrunkDsaLayers    = 8;
inline constexpr int      kLazyKvDefaultTotalDsaLayers    = 9; // 8 trunk + 1 MTP

inline constexpr size_t   kLazyKvRowBytesK4V2             = 240ULL; // K4V2 exact
inline constexpr size_t   kLazyKvRowBytesK4V2Aligned      = 256ULL; // 4.00 cachelines/row (+21.4% 7950X3D)
inline constexpr size_t   kLazyKvRowBytesK3V2             = 208ULL; // K3(96) + V2(64) + meta(48)
inline constexpr size_t   kLazyKvRowBytesK3V2Aligned192   = 192ULL; // K3(96) + V2(64) + meta(32) = 3.00 CL

inline constexpr size_t   kLazyKvSeqTier256K              = 262144ULL;
inline constexpr size_t   kLazyKvSeqTier8M                = 8ULL * 1048576ULL;  // 8,388,608 (32 x 256K)
inline constexpr size_t   kLazyKvSeqTier10M               = 10ULL * 1048576ULL; // 10,485,760 (40 x 256K)

inline constexpr size_t   kLazyKvDefaultStagingChunks     = 4ULL;               // C = 4 micro-chunks
inline constexpr size_t   kLazyKvStagingRingHalfBytes     = 32ULL * kLazyKvMiB; // 32 MiB half-ring
inline constexpr size_t   kLazyKvStagingRingTotalBytes    = 2ULL * kLazyKvStagingRingHalfBytes; // 64 MiB
inline constexpr size_t   kLazyKvDefaultMaxTotalBytes     = 24ULL * kLazyKvGiB; // Workstation-safe default cap

inline constexpr size_t   kLazyKvHotSlots8K               = 8192ULL;
inline constexpr size_t   kLazyKvHotSlots32K              = 32768ULL;
inline constexpr size_t   kLazyKvMaxHotVramBytes          = 60ULL * kLazyKvMiB; // 60 MiB cap

inline constexpr size_t   kLazyKvMaxWaveVerifySlots       = 64ULL; // 1 bit per slot in uint64_t
inline constexpr uint32_t kLazyKvInvalidToken             = 0xFFFFFFFFu;

inline constexpr bool lazy_kv_mul_overflow(size_t a, size_t b, size_t* out) noexcept {
    if (a != 0ULL && b > std::numeric_limits<size_t>::max() / a) {
        return true;
    }
    *out = a * b;
    return false;
}

inline constexpr bool lazy_kv_add_overflow(size_t a, size_t b, size_t* out) noexcept {
    if (b > std::numeric_limits<size_t>::max() - a) {
        return true;
    }
    *out = a + b;
    return false;
}

inline constexpr size_t lazy_kv_align_up(size_t n, size_t align) noexcept {
    if (align == 0ULL) return n;
    const size_t rem = n % align;
    if (rem == 0ULL) return n;
    const size_t pad = align - rem;
    return (pad > std::numeric_limits<size_t>::max() - n) ? 0ULL : (n + pad);
}

// Exact average number of 64 B cachelines touched by a uniformly indexed row
// of stride `row_stride_bytes` starting from a 64 B-aligned chunk base.
// Examples: 256 B -> 4.00, 240 B -> 4.50, 208 B -> 4.00, 192 B -> 3.00.
inline double lazy_kv_avg_cachelines_per_row(size_t row_stride_bytes,
                                             size_t cacheline_bytes = kLazyKvCacheLineBytes) noexcept {
    if (row_stride_bytes == 0ULL || cacheline_bytes == 0ULL) return 0.0;
    // Period of (i * row_stride_bytes) % cacheline_bytes divides cacheline_bytes.
    size_t a = row_stride_bytes;
    size_t b = cacheline_bytes;
    while (b != 0ULL) {
        const size_t t = a % b;
        a = b;
        b = t;
    }
    const size_t period = cacheline_bytes / a;
    size_t total_lines = 0ULL;
    for (size_t i = 0ULL; i < period; ++i) {
        const size_t offset = (i * row_stride_bytes) % cacheline_bytes;
        const size_t span   = offset + row_stride_bytes;
        total_lines += (span + cacheline_bytes - 1ULL) / cacheline_bytes;
    }
    return static_cast<double>(total_lines) / static_cast<double>(period);
}

inline size_t lazy_kv_os_page_size() noexcept {
#if defined(_WIN32)
    SYSTEM_INFO si{};
    ::GetSystemInfo(&si);
    return (si.dwPageSize > 0) ? static_cast<size_t>(si.dwPageSize) : 4096ULL;
#else
    const long pg = ::sysconf(_SC_PAGESIZE);
    return (pg > 0) ? static_cast<size_t>(pg) : 4096ULL;
#endif
}

// ----------------------------------------------------------------------------
// Workstation DDR5 / Hot-KV VRAM / Staging-Ring Budget Planners
// ----------------------------------------------------------------------------

struct WorkstationKvBudget {
    bool   valid                     = false;
    size_t max_seq_tokens            = 0;
    size_t chunk_tokens              = 0;
    size_t num_chunks                = 0;
    int    num_kv_layers             = 0;
    size_t row_bytes                 = 0;
    size_t row_stride_bytes          = 0;
    double avg_cachelines_per_row    = 0.0;
    size_t chunk_bytes_per_layer     = 0;
    size_t chunk_bytes_all_layers    = 0;
    size_t total_ddr5_bytes          = 0;
    int    hot_kv_layers             = 0;
    size_t hot_kv_slots_per_layer    = 0;
    size_t hot_kv_row_bytes          = 0;
    size_t hot_kv_vram_bytes         = 0;
    size_t staging_ring_bytes        = 0;
    size_t ddr5_cap_bytes            = 0;
    size_t hot_vram_cap_bytes        = 0;
    bool   fits_ddr5_cap             = false;
    bool   fits_hot_vram_cap         = false;

    double total_ddr5_gib() const noexcept {
        return static_cast<double>(total_ddr5_bytes) / static_cast<double>(kLazyKvGiB);
    }
    double chunk_all_layers_mib() const noexcept {
        return static_cast<double>(chunk_bytes_all_layers) / static_cast<double>(kLazyKvMiB);
    }
    double hot_kv_vram_mib() const noexcept {
        return static_cast<double>(hot_kv_vram_bytes) / static_cast<double>(kLazyKvMiB);
    }
    double staging_ring_mib() const noexcept {
        return static_cast<double>(staging_ring_bytes) / static_cast<double>(kLazyKvMiB);
    }
};

inline WorkstationKvBudget compute_workstation_kv_budget(
    size_t max_seq_tokens,
    int    num_kv_layers,
    size_t row_bytes,
    bool   cacheline_align_rows,
    int    hot_kv_layers      = kLazyKvDefaultTrunkDsaLayers,
    size_t hot_kv_slots       = kLazyKvHotSlots32K,
    size_t hot_kv_row_bytes   = kLazyKvRowBytesK4V2,
    size_t chunk_tokens       = kLazyKvDefaultChunkTokens,
    size_t staging_ring_bytes = kLazyKvStagingRingTotalBytes,
    size_t ddr5_cap_bytes     = 20ULL * kLazyKvGiB,
    size_t hot_vram_cap_bytes = kLazyKvMaxHotVramBytes) noexcept
{
    WorkstationKvBudget b{};
    if (max_seq_tokens == 0ULL || chunk_tokens == 0ULL || num_kv_layers <= 0 ||
        row_bytes == 0ULL || hot_kv_layers < 0) {
        return b;
    }

    const size_t stride = cacheline_align_rows
        ? lazy_kv_align_up(row_bytes, kLazyKvCacheLineBytes)
        : row_bytes;
    if (stride == 0ULL) return b;

    const size_t chunks = (max_seq_tokens - 1ULL) / chunk_tokens + 1ULL;
    size_t c_per_layer = 0ULL;
    size_t c_all       = 0ULL;
    size_t total_ddr5  = 0ULL;
    size_t hot_tmp     = 0ULL;
    size_t hot_vram    = 0ULL;

    if (lazy_kv_mul_overflow(chunk_tokens, stride, &c_per_layer) ||
        lazy_kv_mul_overflow(c_per_layer, static_cast<size_t>(num_kv_layers), &c_all) ||
        lazy_kv_mul_overflow(chunks, c_all, &total_ddr5) ||
        lazy_kv_mul_overflow(static_cast<size_t>(hot_kv_layers), hot_kv_slots, &hot_tmp) ||
        lazy_kv_mul_overflow(hot_tmp, hot_kv_row_bytes, &hot_vram)) {
        return b;
    }

    b.valid                  = true;
    b.max_seq_tokens         = max_seq_tokens;
    b.chunk_tokens           = chunk_tokens;
    b.num_chunks             = chunks;
    b.num_kv_layers          = num_kv_layers;
    b.row_bytes              = row_bytes;
    b.row_stride_bytes       = stride;
    b.avg_cachelines_per_row = lazy_kv_avg_cachelines_per_row(stride);
    b.chunk_bytes_per_layer  = c_per_layer;
    b.chunk_bytes_all_layers = c_all;
    b.total_ddr5_bytes       = total_ddr5;
    b.hot_kv_layers          = hot_kv_layers;
    b.hot_kv_slots_per_layer = hot_kv_slots;
    b.hot_kv_row_bytes       = hot_kv_row_bytes;
    b.hot_kv_vram_bytes      = hot_vram;
    b.staging_ring_bytes     = staging_ring_bytes;
    b.ddr5_cap_bytes         = ddr5_cap_bytes;
    b.hot_vram_cap_bytes     = hot_vram_cap_bytes;
    b.fits_ddr5_cap          = (total_ddr5 <= ddr5_cap_bytes);
    b.fits_hot_vram_cap      = (hot_vram <= hot_vram_cap_bytes);
    return b;
}

struct StagingRingSlotLayout {
    bool   valid                = false;
    size_t half_ring_bytes      = 0;
    size_t total_ring_bytes     = 0;
    size_t micro_chunks         = 0;
    size_t row_stride_bytes     = 0;
    size_t bytes_per_microchunk = 0;
    size_t rows_per_microchunk  = 0;
    size_t rows_per_half_ring   = 0;
};

inline StagingRingSlotLayout compute_staging_ring_layout(
    size_t half_ring_bytes  = kLazyKvStagingRingHalfBytes,
    size_t micro_chunks     = kLazyKvDefaultStagingChunks,
    size_t row_stride_bytes = kLazyKvRowBytesK4V2Aligned) noexcept
{
    StagingRingSlotLayout l{};
    if (half_ring_bytes == 0ULL || micro_chunks == 0ULL || row_stride_bytes == 0ULL) {
        return l;
    }
    size_t total_bytes = 0ULL;
    if (lazy_kv_mul_overflow(half_ring_bytes, 2ULL, &total_bytes)) {
        return l;
    }
    const size_t per_chunk = half_ring_bytes / micro_chunks;
    const size_t rows_each = per_chunk / row_stride_bytes;
    size_t rows_total = 0ULL;
    if (rows_each == 0ULL || lazy_kv_mul_overflow(rows_each, micro_chunks, &rows_total)) {
        return l;
    }
    l.valid                = true;
    l.half_ring_bytes      = half_ring_bytes;
    l.total_ring_bytes     = total_bytes;
    l.micro_chunks         = micro_chunks;
    l.row_stride_bytes     = row_stride_bytes;
    l.bytes_per_microchunk = per_chunk;
    l.rows_per_microchunk  = rows_each;
    l.rows_per_half_ring   = rows_total;
    return l;
}

// ----------------------------------------------------------------------------
// Component 1: LazyChunkedKvPool (Layer-Major [layer][chunk_id][row * stride])
// ----------------------------------------------------------------------------

struct LazyChunkedKvPoolConfig {
    int    num_layers            = kLazyKvDefaultTotalDsaLayers;
    size_t chunk_tokens          = kLazyKvDefaultChunkTokens;
    size_t row_bytes             = kLazyKvRowBytesK4V2;
    size_t row_stride_bytes      = 0; // 0 -> auto (row_bytes, or 64 B aligned if flag set)
    bool   cacheline_align_rows  = true;
    size_t max_seq_tokens        = kLazyKvSeqTier8M;
    size_t max_total_bytes       = kLazyKvDefaultMaxTotalBytes; // Must be > 0 (workstation-safe 24 GiB default)
    bool   use_thp_hint          = true;
    size_t thp_min_chunk_bytes   = kLazyKvThpAlignBytes; // >= 2 MiB gets 2 MiB align + MADV_HUGEPAGE
};

struct GatherChunkStats {
    size_t requested_count      = 0;
    size_t unique_valid_count   = 0;
    size_t duplicate_count      = 0;
    size_t oob_or_missing_count = 0;
    size_t micro_chunks_used    = 0;
    size_t bytes_gathered       = 0;
    size_t copy_stride_bytes    = 0;
};

// Thread-safety / external-locking contract:
//   LazyChunkedKvPool is NOT internally synchronized. Callers MUST coordinate
//   access with an external reader/writer lock (or single-threaded ownership):
//     - Exclusive lock required for init(), ensure_chunk(), ensure_capacity_for_pos(),
//       write_row(), row_ptr_mut(), commit_rows(), truncate_and_shrink(),
//       release_unused_chunks(), and release_all_chunks().
//     - Shared/read lock is sufficient for concurrent gather_layer_chunked(),
//       row_ptr(), read_row(), chunk_data(), has_chunk(), and active_seq_len().
//     - NEVER run truncate_and_shrink()/release_*() concurrently with
//       gather_layer_chunked()/row_ptr()/read_row() without external locking!
//
// Rollback pairing contract:
//   When rolling back via truncate_and_shrink(new_seq_len), callers MUST also
//   invalidate HotKvLruTracker entries >= new_seq_len on all layers (including
//   pinned entries) via HotKvLruTracker::invalidate_all_layers_from(...) — or
//   call rollback_kv_pool_and_tracker(pool, tracker, new_seq_len).
//
// Written-row validity contract (Opus Window #1 P2, C4):
//   active_seq_len_per_layer_[layer] is a HIGH-WATER mark only — it does NOT
//   imply every row below it exists. Rows become valid exclusively via
//   write_row() or row_ptr_mut() (which marks the row written on handout);
//   ensure_chunk()/ensure_capacity_for_pos()/commit_rows() never mark rows
//   written. gather_layer_chunked(), read_row() and row_ptr() reject rows
//   that were never written (counted in GatherChunkStats::oob_or_missing_count),
//   so unwritten gap rows can never be read back as valid KV data.
//   truncate_and_shrink() clears written marks >= the new length in kept
//   slabs; released slabs take their bitmaps with them. The per-chunk bitmap
//   (1 bit/row, calloc'd with the slab) is metadata outside the KV byte cap.
class LazyChunkedKvPool {
public:
    LazyChunkedKvPool() = default;
    explicit LazyChunkedKvPool(const LazyChunkedKvPoolConfig& cfg) { (void)init(cfg); }

    ~LazyChunkedKvPool() { release_all_chunks(); }

    LazyChunkedKvPool(const LazyChunkedKvPool&) = delete;
    LazyChunkedKvPool& operator=(const LazyChunkedKvPool&) = delete;

    LazyChunkedKvPool(LazyChunkedKvPool&& other) noexcept { move_from(std::move(other)); }
    LazyChunkedKvPool& operator=(LazyChunkedKvPool&& other) noexcept {
        if (this != &other) {
            release_all_chunks();
            move_from(std::move(other));
        }
        return *this;
    }

    // Validates config and prepares empty chunk pointer tables.
    // Allocates ZERO bytes of KV chunk memory (0 GiB DDR5 on short chats!).
    bool init(const LazyChunkedKvPoolConfig& cfg) {
        release_all_chunks();
        initialized_ = false;
        cfg_ = {};
        row_stride_bytes_ = 0;
        chunk_bytes_per_layer_ = 0;
        max_chunks_ = 0;
        max_total_bytes_ = 0;
        active_seq_len_per_layer_.clear();
        allocated_slab_count_ = 0;
        allocated_bytes_ = 0;
        mapped_bytes_ = 0;
        peak_allocated_bytes_ = 0;
        thp_advised_chunks_ = 0;
        cap_rejections_ = 0;
        slabs_.clear();
        layer_chunk_refcount_.clear();

        if (cfg.num_layers <= 0 || cfg.chunk_tokens == 0ULL ||
            cfg.row_bytes == 0ULL || cfg.max_seq_tokens == 0ULL ||
            cfg.max_total_bytes == 0ULL) {
            return false;
        }

        size_t stride = cfg.row_stride_bytes;
        if (stride == 0ULL) {
            stride = cfg.cacheline_align_rows
                ? lazy_kv_align_up(cfg.row_bytes, kLazyKvCacheLineBytes)
                : cfg.row_bytes;
        }
        if (stride == 0ULL || stride < cfg.row_bytes) {
            return false;
        }

        size_t chunk_bytes = 0ULL;
        if (lazy_kv_mul_overflow(cfg.chunk_tokens, stride, &chunk_bytes) || chunk_bytes == 0ULL) {
            return false;
        }

        const size_t max_chunks = (cfg.max_seq_tokens - 1ULL) / cfg.chunk_tokens + 1ULL;
        size_t table_slots = 0ULL;
        if (lazy_kv_mul_overflow(static_cast<size_t>(cfg.num_layers), max_chunks, &table_slots)) {
            return false;
        }

        // Guard against pathological metadata allocation when max_seq_tokens / chunk_tokens is huge.
        constexpr size_t kMaxSlabTableEntries = size_t{1} << 22; // 4M entries
        if (table_slots > kMaxSlabTableEntries) {
            return false;
        }

        cfg_                   = cfg;
        cfg_.row_stride_bytes  = stride;
        row_stride_bytes_      = stride;
        chunk_bytes_per_layer_ = chunk_bytes;
        max_chunks_            = max_chunks;
        max_total_bytes_       = cfg.max_total_bytes;
        active_seq_len_per_layer_.assign(static_cast<size_t>(cfg.num_layers), 0ULL);
        slabs_.resize(table_slots);
        layer_chunk_refcount_.assign(max_chunks, 0u);
        initialized_           = true;
        return true;
    }

    bool is_initialized() const noexcept { return initialized_; }
    const LazyChunkedKvPoolConfig& config() const noexcept { return cfg_; }
    int num_layers() const noexcept { return cfg_.num_layers; }
    size_t row_bytes() const noexcept { return cfg_.row_bytes; }
    size_t row_stride_bytes() const noexcept { return row_stride_bytes_; }
    size_t chunk_tokens() const noexcept { return cfg_.chunk_tokens; }
    size_t chunk_bytes_per_layer() const noexcept { return chunk_bytes_per_layer_; }
    size_t max_seq_tokens() const noexcept { return cfg_.max_seq_tokens; }
    size_t max_chunks() const noexcept { return max_chunks_; }
    size_t max_total_bytes() const noexcept { return max_total_bytes_; }

    size_t allocated_chunks() const noexcept { return allocated_slab_count_; }
    size_t allocated_logical_chunks() const noexcept {
        size_t n = 0ULL;
        for (uint32_t rc : layer_chunk_refcount_) {
            if (rc > 0u) ++n;
        }
        return n;
    }
    size_t allocated_bytes() const noexcept { return allocated_bytes_; }
    size_t mapped_bytes() const noexcept { return mapped_bytes_; }
    size_t peak_allocated_bytes() const noexcept { return peak_allocated_bytes_; }
    size_t thp_advised_chunks() const noexcept { return thp_advised_chunks_; }
    size_t cap_rejections() const noexcept { return cap_rejections_; }
    size_t active_seq_len(size_t layer) const noexcept {
        if (!initialized_ || layer >= active_seq_len_per_layer_.size()) return 0ULL;
        return active_seq_len_per_layer_[layer];
    }
    // Conservative sequence length valid across ALL layers (minimum per-layer committed length).
    size_t active_seq_len() const noexcept {
        if (!initialized_ || active_seq_len_per_layer_.empty()) return 0ULL;
        size_t min_len = active_seq_len_per_layer_[0];
        for (size_t l = 1ULL; l < active_seq_len_per_layer_.size(); ++l) {
            min_len = std::min(min_len, active_seq_len_per_layer_[l]);
        }
        return min_len;
    }

    bool has_chunk(int layer, size_t chunk_id) const noexcept {
        if (!valid_layer_chunk(layer, chunk_id)) return false;
        return slabs_[slab_index(layer, chunk_id)].data != nullptr;
    }

    bool chunk_thp_advised(int layer, size_t chunk_id) const noexcept {
        if (!valid_layer_chunk(layer, chunk_id)) return false;
        return slabs_[slab_index(layer, chunk_id)].thp_advised;
    }

    const uint8_t* chunk_data(int layer, size_t chunk_id) const noexcept {
        if (!valid_layer_chunk(layer, chunk_id)) return nullptr;
        return slabs_[slab_index(layer, chunk_id)].data;
    }

    // Lazily allocates ONE (layer, chunk_id) slab if absent, strictly enforcing max_total_bytes_.
    bool ensure_chunk(int layer, size_t chunk_id) {
        if (!initialized_ || !valid_layer_chunk(layer, chunk_id)) {
            return false;
        }
        ChunkSlab& slab = slabs_[slab_index(layer, chunk_id)];
        if (slab.data != nullptr) {
            return true;
        }
        size_t next_bytes = 0ULL;
        if (lazy_kv_add_overflow(allocated_bytes_, chunk_bytes_per_layer_, &next_bytes) ||
            next_bytes > max_total_bytes_) {
            ++cap_rejections_;
            return false;
        }
        if (!allocate_slab(slab)) {
            return false;
        }
        allocated_bytes_ = next_bytes;
        mapped_bytes_ += slab.mapped_bytes;
        ++allocated_slab_count_;
        ++layer_chunk_refcount_[chunk_id];
        if (slab.thp_advised) ++thp_advised_chunks_;
        if (allocated_bytes_ > peak_allocated_bytes_) peak_allocated_bytes_ = allocated_bytes_;
        return true;
    }

    // Atomically checks and allocates chunk_id = pos / chunk_tokens across ALL layers.
    // Rolls back cleanly if any OS allocation fails; rejects before allocating if cap would be hit.
    bool ensure_capacity_for_pos(size_t pos) {
        if (!initialized_ || pos >= cfg_.max_seq_tokens) {
            return false;
        }
        const size_t chunk_id = pos / cfg_.chunk_tokens;
        size_t missing = 0ULL;
        for (int l = 0; l < cfg_.num_layers; ++l) {
            if (slabs_[slab_index(l, chunk_id)].data == nullptr) ++missing;
        }
        if (missing == 0ULL) {
            return true;
        }
        size_t add_bytes  = 0ULL;
        size_t next_bytes = 0ULL;
        if (lazy_kv_mul_overflow(missing, chunk_bytes_per_layer_, &add_bytes) ||
            lazy_kv_add_overflow(allocated_bytes_, add_bytes, &next_bytes) ||
            next_bytes > max_total_bytes_) {
            ++cap_rejections_;
            return false;
        }

        std::vector<int> newly_allocated;
        newly_allocated.reserve(missing);
        for (int l = 0; l < cfg_.num_layers; ++l) {
            if (slabs_[slab_index(l, chunk_id)].data != nullptr) continue;
            if (!ensure_chunk(l, chunk_id)) {
                for (int rl : newly_allocated) {
                    release_slab(rl, chunk_id);
                }
                return false;
            }
            newly_allocated.push_back(l);
        }
        return true;
    }

    bool write_row(int layer, size_t pos, const void* src, size_t src_bytes = 0ULL) {
        if (!initialized_ || src == nullptr || layer < 0 || layer >= cfg_.num_layers ||
            pos >= cfg_.max_seq_tokens) {
            return false;
        }
        const size_t nbytes = (src_bytes == 0ULL) ? cfg_.row_bytes : src_bytes;
        if (nbytes > cfg_.row_bytes) {
            return false;
        }
        const size_t chunk_id     = pos / cfg_.chunk_tokens;
        const size_t row_in_chunk = pos % cfg_.chunk_tokens;
        if (!ensure_chunk(layer, chunk_id)) {
            return false;
        }
        uint8_t* dst = slabs_[slab_index(layer, chunk_id)].data + row_in_chunk * row_stride_bytes_;
        if (nbytes > 0ULL) {
            std::memcpy(dst, src, nbytes);
        }
        if (nbytes < row_stride_bytes_) {
            std::memset(dst + nbytes, 0, row_stride_bytes_ - nbytes);
        }
        // Opus Window #1 P2 (C4): mark the row as written so gather/read
        // paths can reject never-written gap rows below the high-water length.
        mark_row_written(slabs_[slab_index(layer, chunk_id)], row_in_chunk);
        size_t& layer_len = active_seq_len_per_layer_[static_cast<size_t>(layer)];
        if (pos + 1ULL > layer_len) {
            layer_len = pos + 1ULL;
        }
        return true;
    }

    // Commits a range [begin_pos, begin_pos + count) written via row_ptr_mut() on one layer,
    // verifying all spanned chunks are allocated before advancing active_seq_len_per_layer_[layer].
    // Opus Window #1 P2 (C4): commit_rows() advances the high-water length ONLY — it does
    // NOT mark rows as written. Written-ness comes exclusively from write_row() /
    // row_ptr_mut(), so committing a range across a gap does NOT validate the
    // unwritten gap rows (gather/read_row still reject them).
    bool commit_rows(size_t layer, size_t begin_pos, size_t count) noexcept {
        if (!initialized_ || layer >= static_cast<size_t>(cfg_.num_layers)) {
            return false;
        }
        if (count == 0ULL) {
            return begin_pos <= cfg_.max_seq_tokens;
        }
        size_t end_pos = 0ULL;
        if (lazy_kv_add_overflow(begin_pos, count, &end_pos) || end_pos > cfg_.max_seq_tokens) {
            return false;
        }
        const size_t first_chunk = begin_pos / cfg_.chunk_tokens;
        const size_t last_chunk  = (end_pos - 1ULL) / cfg_.chunk_tokens;
        for (size_t c = first_chunk; c <= last_chunk; ++c) {
            if (slabs_[slab_index(static_cast<int>(layer), c)].data == nullptr) {
                return false;
            }
        }
        size_t& layer_len = active_seq_len_per_layer_[layer];
        if (end_pos > layer_len) {
            layer_len = end_pos;
        }
        return true;
    }

    // Raw READ pointer. Opus Window #1 P2 (C4): returns nullptr for rows that
    // were never written via write_row()/row_ptr_mut() — unwritten gap rows
    // below the high-water active_seq_len are NOT readable. Use row_ptr_mut()
    // for the write path.
    const uint8_t* row_ptr(int layer, size_t pos) const noexcept {
        if (!row_written(layer, pos)) {
            return nullptr;
        }
        const size_t chunk_id     = pos / cfg_.chunk_tokens;
        const size_t row_in_chunk = pos % cfg_.chunk_tokens;
        const uint8_t* base = slabs_[slab_index(layer, chunk_id)].data;
        if (base == nullptr) return nullptr;
        return base + row_in_chunk * row_stride_bytes_;
    }

    // Raw WRITE pointer. Returns nullptr for invalid layer/pos or unallocated
    // chunk (allocation alone does NOT mark a row written). Opus Window #1
    // P2 (C4): handing out a mutable row pointer marks the row as WRITTEN —
    // callers must actually write the row before commit_rows(); commit_rows()
    // itself does not validate unwritten rows.
    uint8_t* row_ptr_mut(int layer, size_t pos) noexcept {
        if (!initialized_ || layer < 0 || layer >= cfg_.num_layers ||
            pos >= cfg_.max_seq_tokens) {
            return nullptr;
        }
        const size_t chunk_id     = pos / cfg_.chunk_tokens;
        const size_t row_in_chunk = pos % cfg_.chunk_tokens;
        ChunkSlab& slab = slabs_[slab_index(layer, chunk_id)];
        if (slab.data == nullptr) {
            return nullptr;
        }
        mark_row_written(slab, row_in_chunk);
        return slab.data + row_in_chunk * row_stride_bytes_;
    }

    // Checked row copy. Opus Window #1 P2 (C4): fails for rows that were
    // never written (row_ptr rejects them), so gap rows can never be read
    // back as if they were valid KV data.
    bool read_row(int layer, size_t pos, void* dst, size_t dst_bytes = 0ULL) const noexcept {
        if (dst == nullptr) return false;
        const uint8_t* src = row_ptr(layer, pos);
        if (src == nullptr) return false;
        const size_t nbytes = (dst_bytes == 0ULL) ? cfg_.row_bytes : dst_bytes;
        if (nbytes > row_stride_bytes_) return false;
        if (nbytes > 0ULL) {
            std::memcpy(dst, src, nbytes);
        }
        return true;
    }

    // Rewinds per-layer active sequence lengths to <= new_seq_len and immediately returns all
    // chunks with chunk_id >= ceil(new_seq_len / chunk_tokens) back to the OS.
    // Callers MUST pair this with HotKvLruTracker::invalidate_all_layers_from(...) and hold
    // an exclusive external lock (never run concurrently with gather_layer_chunked()).
    size_t truncate_and_shrink(size_t new_seq_len) {
        if (!initialized_) return 0ULL;
        const size_t clamped_len = std::min(new_seq_len, cfg_.max_seq_tokens);
        const size_t keep_chunks = (clamped_len == 0ULL)
            ? 0ULL
            : ((clamped_len - 1ULL) / cfg_.chunk_tokens + 1ULL);
        size_t released = 0ULL;
        for (size_t c = keep_chunks; c < max_chunks_; ++c) {
            if (layer_chunk_refcount_[c] == 0u) continue;
            for (int l = 0; l < cfg_.num_layers; ++l) {
                if (release_slab(l, c)) {
                    ++released;
                }
            }
        }
        // Opus Window #1 P2 (C4): drop written marks at/after the new length
        // in every KEPT slab (released slabs take their bitmaps with them),
        // so truncated rows cannot reappear as valid after a later write
        // re-extends the high-water length.
        for (int l = 0; l < cfg_.num_layers; ++l) {
            for (size_t c = 0ULL; c < keep_chunks; ++c) {
                ChunkSlab& slab = slabs_[slab_index(l, c)];
                if (slab.data != nullptr) {
                    clear_written_range(slab, c, clamped_len,
                                        (c + 1ULL) * cfg_.chunk_tokens);
                }
            }
        }
        for (size_t l = 0ULL; l < active_seq_len_per_layer_.size(); ++l) {
            if (clamped_len < active_seq_len_per_layer_[l]) {
                active_seq_len_per_layer_[l] = clamped_len;
            }
        }
        return released;
    }

    size_t release_unused_chunks() {
        if (!initialized_) return 0ULL;
        size_t released = 0ULL;
        for (int l = 0; l < cfg_.num_layers; ++l) {
            const size_t layer_len = active_seq_len_per_layer_[static_cast<size_t>(l)];
            const size_t keep_chunks = (layer_len == 0ULL)
                ? 0ULL
                : ((layer_len - 1ULL) / cfg_.chunk_tokens + 1ULL);
            for (size_t c = keep_chunks; c < max_chunks_; ++c) {
                if (release_slab(l, c)) {
                    ++released;
                }
            }
        }
        return released;
    }

    size_t release_all_chunks() {
        return truncate_and_shrink(0ULL);
    }

    // Layer-by-layer C=4 staging-ring gather:
    //   1. Sorts and deduplicates requested indices for ONE layer (keeps 1 layer's
    //      2 MiB THP pages inside Zen-4's 3,072-entry L2 DTLB!).
    //   2. Strictly checks EVERY requested index against active_seq_len_per_layer_[layer],
    //      max_seq_tokens, chunk allocation, AND the per-row written bitmap
    //      (Opus Window #1 P2 C4: unwritten gap rows below the high-water
    //      length are rejected as missing — an allocated chunk or a raised
    //      length alone never makes a row valid). When allow_missing == false
    //      (default),
    //      ANY missing/unwritten/OOB row fails immediately by returning false (never
    //      silently dropping/compacting rows, which would shift scatter offsets!).
    //   3. Gathers rows in ascending token order into caller-supplied contiguous
    //      staging_buf, partitioned into up to C micro-chunks.
    //   4. Invokes on_micro_chunk_ready(chunk_idx, ptr, row_count, byte_count) as
    //      each micro-chunk completes (zero-overhead when nullptr).
    template <typename Callback = std::nullptr_t>
    bool gather_layer_chunked(
        int                          layer,
        const std::vector<uint32_t>& indices,
        uint8_t*                     staging_buf,
        size_t                       staging_capacity_rows,
        std::vector<uint32_t>&       out_unique_indices,
        GatherChunkStats*            out_stats            = nullptr,
        size_t                       micro_chunks_C       = kLazyKvDefaultStagingChunks,
        bool                         copy_aligned_stride  = true,
        Callback&&                   on_micro_chunk_ready = nullptr,
        bool                         allow_missing        = false) const
    {
        out_unique_indices.clear();
        GatherChunkStats stats{};
        stats.requested_count   = indices.size();
        const size_t copy_bytes = copy_aligned_stride ? row_stride_bytes_ : cfg_.row_bytes;
        stats.copy_stride_bytes = copy_bytes;

        if (!initialized_ || layer < 0 || layer >= cfg_.num_layers || copy_bytes == 0ULL) {
            if (out_stats) *out_stats = stats;
            return false;
        }
        if (indices.empty()) {
            if (out_stats) *out_stats = stats;
            return true;
        }

        const size_t layer_seq_len = active_seq_len_per_layer_[static_cast<size_t>(layer)];
        std::vector<uint32_t> sorted;
        sorted.reserve(indices.size());
        for (uint32_t tok : indices) {
            const size_t pos = static_cast<size_t>(tok);
            // C4: gatherable only if inside the high-water length AND actually
            // written (allocated chunk + written bit) — gap rows are missing.
            if (pos >= layer_seq_len || pos >= cfg_.max_seq_tokens ||
                !row_written(layer, pos)) {
                ++stats.oob_or_missing_count;
                continue;
            }
            sorted.push_back(tok);
        }

        if (!allow_missing && stats.oob_or_missing_count > 0ULL) {
            if (out_stats) *out_stats = stats;
            return false;
        }

        std::sort(sorted.begin(), sorted.end());
        out_unique_indices.reserve(sorted.size());
        uint32_t prev = 0u;
        for (size_t i = 0ULL; i < sorted.size(); ++i) {
            const uint32_t tok = sorted[i];
            if (i > 0ULL && tok == prev) {
                ++stats.duplicate_count;
                continue;
            }
            out_unique_indices.push_back(tok);
            prev = tok;
        }

        const size_t unique_count = out_unique_indices.size();
        stats.unique_valid_count = unique_count;
        if (unique_count == 0ULL) {
            if (out_stats) *out_stats = stats;
            return true;
        }
        if (staging_buf == nullptr || unique_count > staging_capacity_rows) {
            if (out_stats) *out_stats = stats;
            return false;
        }

        size_t total_bytes = 0ULL;
        if (lazy_kv_mul_overflow(unique_count, copy_bytes, &total_bytes)) {
            if (out_stats) *out_stats = stats;
            return false;
        }

        const size_t num_c   = std::max<size_t>(1ULL, std::min(micro_chunks_C, unique_count));
        const size_t per_c   = (unique_count - 1ULL) / num_c + 1ULL;
        const size_t chunk_t = cfg_.chunk_tokens;
        const size_t stride  = row_stride_bytes_;

        for (size_t c = 0ULL; c < num_c; ++c) {
            const size_t begin = c * per_c;
            if (begin >= unique_count) break;
            const size_t end   = std::min(unique_count, begin + per_c);
            uint8_t* chunk_dst = staging_buf + begin * copy_bytes;

            for (size_t i = begin; i < end; ++i) {
                const size_t pos      = static_cast<size_t>(out_unique_indices[i]);
                const size_t chunk_id = pos / chunk_t;
                const size_t row_off  = (pos % chunk_t) * stride;
                const uint8_t* src    = slabs_[slab_index(layer, chunk_id)].data + row_off;
                uint8_t* dst          = staging_buf + i * copy_bytes;
                std::memcpy(dst, src, copy_bytes);
            }

            ++stats.micro_chunks_used;
            if constexpr (!std::is_same_v<std::decay_t<Callback>, std::nullptr_t>) {
                on_micro_chunk_ready(c, chunk_dst, end - begin, (end - begin) * copy_bytes);
            }
        }

        stats.bytes_gathered = total_bytes;
        if (out_stats) *out_stats = stats;
        return true;
    }

private:
    struct ChunkSlab {
        uint8_t* raw_ptr      = nullptr; // OS mapping base (for munmap / VirtualFree)
        size_t   raw_bytes    = 0;
        uint8_t* data         = nullptr; // Usable chunk start (2 MiB-aligned when THP enabled)
        size_t   mapped_bytes = 0;
        bool     thp_advised  = false;
        // Opus Window #1 P2 (C4): per-chunk written-row bitmap (1 bit per
        // row, calloc'd with the slab, freed with it). Tracks which rows were
        // actually written via write_row()/row_ptr_mut() so gather/read paths
        // can reject never-written gap rows below the high-water length.
        // Metadata only: NOT counted in allocated_bytes_/mapped_bytes_ (the
        // KV cap accounts chunk data only; bitmap is <= 1/8 byte per row).
        uint64_t* written_bits  = nullptr;
        size_t    written_words = 0;
    };

    bool valid_layer_chunk(int layer, size_t chunk_id) const noexcept {
        return initialized_ && layer >= 0 && layer < cfg_.num_layers && chunk_id < max_chunks_;
    }

    size_t slab_index(int layer, size_t chunk_id) const noexcept {
        return static_cast<size_t>(layer) * max_chunks_ + chunk_id;
    }

    bool allocate_slab(ChunkSlab& slab) const noexcept {
        const size_t page_sz = lazy_kv_os_page_size();
        const size_t need_bytes = lazy_kv_align_up(chunk_bytes_per_layer_, page_sz);
        if (need_bytes == 0ULL) return false;
        // C4: written-row bitmap word count (guard against size_t overflow).
        if (cfg_.chunk_tokens > (std::numeric_limits<size_t>::max() - 63ULL)) {
            return false;
        }
        const size_t written_words = (cfg_.chunk_tokens + 63ULL) >> 6ULL;

        const bool want_thp = cfg_.use_thp_hint &&
                              (cfg_.thp_min_chunk_bytes > 0ULL) &&
                              (chunk_bytes_per_layer_ >= cfg_.thp_min_chunk_bytes);

#if defined(_WIN32)
        const size_t alloc_bytes = need_bytes;
        void* p = ::VirtualAlloc(nullptr, alloc_bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (p == nullptr) return false;
        slab.raw_ptr      = static_cast<uint8_t*>(p);
        slab.raw_bytes    = alloc_bytes;
        slab.data         = slab.raw_ptr;
        slab.mapped_bytes = alloc_bytes;
        slab.thp_advised  = false;
        (void)want_thp;
        slab.written_words = written_words;
        slab.written_bits  = static_cast<uint64_t*>(
            std::calloc(written_words, sizeof(uint64_t)));
        if (slab.written_bits == nullptr) {
            free_slab_memory(slab);
            return false;
        }
        return true;
#else
        size_t map_bytes = need_bytes;
        if (want_thp) {
            if (lazy_kv_add_overflow(need_bytes, kLazyKvThpAlignBytes, &map_bytes)) {
                return false;
            }
        }
        void* p = ::mmap(nullptr, map_bytes, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED || p == nullptr) {
            return false;
        }
        auto* raw = static_cast<uint8_t*>(p);
        uint8_t* aligned = raw;
        if (want_thp) {
            const uintptr_t addr = reinterpret_cast<uintptr_t>(raw);
            const uintptr_t mask = kLazyKvThpAlignBytes - 1ULL;
            const uintptr_t a    = (addr + mask) & ~mask;
            aligned = reinterpret_cast<uint8_t*>(a);
        }
        bool advised = false;
#  if defined(MADV_HUGEPAGE)
        if (want_thp) {
            const size_t advise_len = lazy_kv_align_up(need_bytes, kLazyKvThpAlignBytes);
            const size_t tail_avail = map_bytes - static_cast<size_t>(aligned - raw);
            const size_t len = (advise_len > 0ULL && advise_len <= tail_avail)
                ? advise_len
                : need_bytes;
            advised = (::madvise(aligned, len, MADV_HUGEPAGE) == 0);
        }
#  endif
        slab.raw_ptr      = raw;
        slab.raw_bytes    = map_bytes;
        slab.data         = aligned;
        slab.mapped_bytes = map_bytes;
        slab.thp_advised  = advised;
        slab.written_words = written_words;
        slab.written_bits  = static_cast<uint64_t*>(
            std::calloc(written_words, sizeof(uint64_t)));
        if (slab.written_bits == nullptr) {
            free_slab_memory(slab);
            return false;
        }
        return true;
#endif
    }

    static void free_slab_memory(ChunkSlab& slab) noexcept {
        if (slab.raw_ptr != nullptr) {
#if defined(_WIN32)
            ::VirtualFree(slab.raw_ptr, 0, MEM_RELEASE);
#else
            ::munmap(slab.raw_ptr, slab.raw_bytes);
#endif
        }
        if (slab.written_bits != nullptr) {
            std::free(slab.written_bits);
        }
        slab = {};
    }

    // ---- C4 written-row bitmap helpers (Opus Window #1 P2) ----------------

    // Marks row_in_chunk of this slab as written (write_row / row_ptr_mut).
    static void mark_row_written(ChunkSlab& slab, size_t row_in_chunk) noexcept {
        if (slab.written_bits != nullptr) {
            slab.written_bits[row_in_chunk >> 6ULL] |=
                uint64_t{1} << (row_in_chunk & 63ULL);
        }
    }

    // True iff (layer, pos) names a row that was actually written via
    // write_row()/row_ptr_mut() — NOT merely covered by the high-water
    // active_seq_len_per_layer_[layer] or by an allocated chunk.
    bool row_written(int layer, size_t pos) const noexcept {
        if (!initialized_ || layer < 0 || layer >= cfg_.num_layers ||
            pos >= cfg_.max_seq_tokens) {
            return false;
        }
        const ChunkSlab& slab =
            slabs_[slab_index(layer, pos / cfg_.chunk_tokens)];
        if (slab.data == nullptr || slab.written_bits == nullptr) {
            return false;
        }
        const size_t row_in_chunk = pos % cfg_.chunk_tokens;
        return (slab.written_bits[row_in_chunk >> 6ULL] &
                (uint64_t{1} << (row_in_chunk & 63ULL))) != 0ULL;
    }

    // Clears written bits for global positions [from_pos, to_pos) that fall
    // inside this slab's chunk (word-level; used by truncate_and_shrink on
    // kept slabs so truncated rows cannot reappear as valid later).
    void clear_written_range(ChunkSlab& slab, size_t chunk_id, size_t from_pos,
                             size_t to_pos) noexcept {
        if (slab.written_bits == nullptr) {
            return;
        }
        const size_t chunk_start = chunk_id * cfg_.chunk_tokens;
        const size_t chunk_end   = chunk_start + cfg_.chunk_tokens;
        const size_t lo = std::max(from_pos, chunk_start);
        const size_t hi = std::min(to_pos, chunk_end);
        if (lo >= hi) {
            return;
        }
        const size_t lo_r = lo - chunk_start;
        const size_t hi_r = hi - chunk_start;  // exclusive
        const size_t w_lo = lo_r >> 6ULL;
        const size_t w_hi = (hi_r - 1ULL) >> 6ULL;
        for (size_t w = w_lo; w <= w_hi; ++w) {
            const size_t bit_lo = (w == w_lo) ? (lo_r & 63ULL) : 0ULL;
            const size_t bit_hi = (w == w_hi) ? ((hi_r - 1ULL) & 63ULL) : 63ULL;
            const uint64_t lo_mask =
                (bit_lo == 0ULL) ? 0ULL : ((uint64_t{1} << bit_lo) - 1ULL);
            const uint64_t hi_mask =
                (bit_hi == 63ULL) ? ~uint64_t{0}
                                  : ((uint64_t{1} << (bit_hi + 1ULL)) - 1ULL);
            slab.written_bits[w] &= ~(hi_mask & ~lo_mask);
        }
    }

    bool release_slab(int layer, size_t chunk_id) noexcept {
        ChunkSlab& slab = slabs_[slab_index(layer, chunk_id)];
        if (slab.data == nullptr) return false;
        const size_t mapped = slab.mapped_bytes;
        const bool was_thp  = slab.thp_advised;
        free_slab_memory(slab);
        allocated_bytes_ -= chunk_bytes_per_layer_;
        mapped_bytes_ -= mapped;
        --allocated_slab_count_;
        --layer_chunk_refcount_[chunk_id];
        if (was_thp) --thp_advised_chunks_;
        return true;
    }

    void move_from(LazyChunkedKvPool&& other) noexcept {
        initialized_           = other.initialized_;
        cfg_                   = other.cfg_;
        row_stride_bytes_      = other.row_stride_bytes_;
        chunk_bytes_per_layer_ = other.chunk_bytes_per_layer_;
        max_chunks_                = other.max_chunks_;
        max_total_bytes_           = other.max_total_bytes_;
        active_seq_len_per_layer_  = std::move(other.active_seq_len_per_layer_);
        allocated_slab_count_      = other.allocated_slab_count_;
        allocated_bytes_           = other.allocated_bytes_;
        mapped_bytes_              = other.mapped_bytes_;
        peak_allocated_bytes_      = other.peak_allocated_bytes_;
        thp_advised_chunks_        = other.thp_advised_chunks_;
        cap_rejections_            = other.cap_rejections_;
        slabs_                     = std::move(other.slabs_);
        layer_chunk_refcount_      = std::move(other.layer_chunk_refcount_);

        other.initialized_           = false;
        other.row_stride_bytes_      = 0;
        other.chunk_bytes_per_layer_ = 0;
        other.max_chunks_            = 0;
        other.max_total_bytes_       = 0;
        other.active_seq_len_per_layer_.clear();
        other.allocated_slab_count_  = 0;
        other.allocated_bytes_       = 0;
        other.mapped_bytes_          = 0;
        other.peak_allocated_bytes_  = 0;
        other.thp_advised_chunks_    = 0;
        other.cap_rejections_        = 0;
        other.slabs_.clear();
        other.layer_chunk_refcount_.clear();
    }

    bool                         initialized_           = false;
    LazyChunkedKvPoolConfig      cfg_{};
    size_t                       row_stride_bytes_      = 0;
    size_t                       chunk_bytes_per_layer_ = 0;
    size_t                       max_chunks_            = 0;
    size_t                       max_total_bytes_       = 0;
    std::vector<size_t>          active_seq_len_per_layer_;
    size_t                       allocated_slab_count_  = 0;
    size_t                       allocated_bytes_       = 0;
    size_t                       mapped_bytes_          = 0;
    size_t                       peak_allocated_bytes_  = 0;
    size_t                       thp_advised_chunks_    = 0;
    size_t                       cap_rejections_        = 0;
    std::vector<ChunkSlab>       slabs_;
    std::vector<uint32_t>        layer_chunk_refcount_;
};

// ----------------------------------------------------------------------------
// Component 2: HotKvLruTracker (L x S VRAM Cache + Pins + Wave-Union Delta)
// ----------------------------------------------------------------------------

struct HotKvLruConfig {
    int    num_layers           = kLazyKvDefaultTrunkDsaLayers; // 8 trunk (or 9 incl. MTP)
    size_t slots_per_layer      = kLazyKvHotSlots8K;            // 8,192 (15 MiB) or 32,768 (60 MiB)
    size_t max_pinned_per_layer = 256ULL;                       // Hard cap prevents LRU starvation
    size_t row_bytes            = kLazyKvRowBytesK4V2;          // Used for VRAM/PCIe accounting
};

struct WaveDeltaStats {
    uint64_t wave_id                   = 0; // 0 for empty waves (no commit/abort required)
    size_t   num_verify_slots          = 0;
    size_t   total_requests            = 0; // sum_m |I_m|
    size_t   union_count               = 0; // |U_n|
    size_t   hit_count                 = 0; // |U_n cap C_resident|
    size_t   miss_count                = 0; // |Delta_n| = |U_n \ C_resident|
    size_t   pinned_hit_count          = 0; // pinned AND resident
    size_t   reserved_miss_count       = 0; // already slotted (e.g. pinned/in-flight) but resident == false
    size_t   free_slots_used           = 0;
    size_t   evicted_count             = 0;
    size_t   pcie_bytes_transferred    = 0;
    size_t   pcie_bytes_saved_vs_union = 0;
    double   hit_rate                  = 0.0; // hit_count / union_count
    double   miss_elimination_vs_union = 0.0; // == hit_rate
    double   miss_elimination_vs_raw   = 0.0; // 1.0 - miss_count / total_requests
};

// Thread-safety / external-locking contract:
//   HotKvLruTracker is NOT internally synchronized. Callers MUST hold an external
//   lock when coordinating wave planning, commit/abort, pin/unpin, invalidation,
//   and lookup operations.
//
// In-flight wave & residency contract:
//   - pin_token() on an uncached token reserves a slot with resident = false.
//   - plan_wave_union_delta() treats ONLY resident == true slots as hits; every
//     non-resident slot (including newly pinned or previously aborted entries)
//     is emitted in out_miss_tokens so the caller uploads it.
//   - plan_wave_union_delta() increments in_flight_refs on ALL slots used by the
//     wave (both hits and misses); neither pin_token() nor subsequent waves may
//     evict any slot with in_flight_refs > 0.
//   - Call commit_wave(layer, wave_id) after DMA uploads succeed to mark miss
//     slots resident = true and release in_flight_refs.
//   - Call abort_wave(layer, wave_id) if DMA uploads fail; in_flight_refs are
//     released and unpinned non-resident miss slots return to the free list
//     (pinned non-resident slots remain reserved with resident = false).
//   - Pair LazyChunkedKvPool::truncate_and_shrink(new_seq_len) with
//     invalidate_all_layers_from(new_seq_len) (or invalidate_from(layer, pos))
//     so stale entries — including pinned ones — can never become false hits.
class HotKvLruTracker {
public:
    HotKvLruTracker() = default;
    explicit HotKvLruTracker(const HotKvLruConfig& cfg) { (void)init(cfg); }

    bool init(const HotKvLruConfig& cfg) {
        initialized_ = false;
        layers_.clear();
        cfg_ = {};
        if (cfg.num_layers <= 0 || cfg.slots_per_layer == 0ULL ||
            cfg.slots_per_layer > static_cast<size_t>(std::numeric_limits<int32_t>::max()) ||
            cfg.max_pinned_per_layer > cfg.slots_per_layer) {
            return false;
        }
        size_t total_slots = 0ULL;
        size_t vram_bytes  = 0ULL;
        if (lazy_kv_mul_overflow(static_cast<size_t>(cfg.num_layers), cfg.slots_per_layer, &total_slots) ||
            lazy_kv_mul_overflow(total_slots, cfg.row_bytes, &vram_bytes)) {
            return false;
        }

        cfg_ = cfg;
        layers_.resize(static_cast<size_t>(cfg.num_layers));
        for (int l = 0; l < cfg.num_layers; ++l) {
            reset_layer_impl(layers_[static_cast<size_t>(l)]);
        }
        vram_footprint_bytes_ = vram_bytes;
        initialized_ = true;
        return true;
    }

    bool is_initialized() const noexcept { return initialized_; }
    const HotKvLruConfig& config() const noexcept { return cfg_; }
    int num_layers() const noexcept { return cfg_.num_layers; }
    size_t slots_per_layer() const noexcept { return cfg_.slots_per_layer; }
    size_t max_pinned_per_layer() const noexcept { return cfg_.max_pinned_per_layer; }
    size_t row_bytes() const noexcept { return cfg_.row_bytes; }
    size_t vram_footprint_bytes() const noexcept { return vram_footprint_bytes_; }

    size_t pinned_count(int layer) const noexcept {
        return valid_layer(layer) ? layers_[static_cast<size_t>(layer)].pinned_count : 0ULL;
    }
    size_t unpinned_count(int layer) const noexcept {
        return valid_layer(layer) ? layers_[static_cast<size_t>(layer)].unpinned_count : 0ULL;
    }
    size_t cached_count(int layer) const noexcept {
        if (!valid_layer(layer)) return 0ULL;
        const LayerState& st = layers_[static_cast<size_t>(layer)];
        return st.pinned_count + st.unpinned_count;
    }
    size_t free_count(int layer) const noexcept {
        return valid_layer(layer) ? layers_[static_cast<size_t>(layer)].free_slots.size() : 0ULL;
    }
    size_t quarantined_count(int layer) const noexcept {
        return valid_layer(layer) ? layers_[static_cast<size_t>(layer)].quarantined_count : 0ULL;
    }
    size_t in_flight_wave_count(int layer) const noexcept {
        return valid_layer(layer) ? layers_[static_cast<size_t>(layer)].in_flight_waves.size() : 0ULL;
    }
    size_t resident_count(int layer) const noexcept {
        if (!valid_layer(layer)) return 0ULL;
        const LayerState& st = layers_[static_cast<size_t>(layer)];
        size_t n = 0ULL;
        for (const auto& kv : st.tok_to_slot) {
            if (st.slots[static_cast<size_t>(kv.second)].resident) ++n;
        }
        return n;
    }
    uint32_t slot_in_flight_refs(int layer, int32_t slot) const noexcept {
        if (!valid_layer(layer) || slot < 0 ||
            static_cast<size_t>(slot) >= cfg_.slots_per_layer) {
            return 0u;
        }
        return layers_[static_cast<size_t>(layer)].slots[static_cast<size_t>(slot)].in_flight_refs;
    }
    uint64_t total_hits(int layer) const noexcept {
        return valid_layer(layer) ? layers_[static_cast<size_t>(layer)].total_hits : 0ULL;
    }
    uint64_t total_misses(int layer) const noexcept {
        return valid_layer(layer) ? layers_[static_cast<size_t>(layer)].total_misses : 0ULL;
    }
    uint64_t total_evictions(int layer) const noexcept {
        return valid_layer(layer) ? layers_[static_cast<size_t>(layer)].total_evictions : 0ULL;
    }
    uint64_t total_invalidations(int layer) const noexcept {
        return valid_layer(layer) ? layers_[static_cast<size_t>(layer)].total_invalidations : 0ULL;
    }

    bool is_cached(int layer, uint32_t tok_id) const noexcept {
        return lookup_slot(layer, tok_id) >= 0;
    }

    bool is_resident(int layer, uint32_t tok_id) const noexcept {
        const int32_t s = lookup_slot(layer, tok_id);
        if (s < 0) return false;
        return layers_[static_cast<size_t>(layer)].slots[static_cast<size_t>(s)].resident;
    }

    bool is_pinned(int layer, uint32_t tok_id) const noexcept {
        const int32_t s = lookup_slot(layer, tok_id);
        if (s < 0) return false;
        return layers_[static_cast<size_t>(layer)].slots[static_cast<size_t>(s)].pinned;
    }

    int32_t lookup_slot(int layer, uint32_t tok_id) const noexcept {
        if (!valid_layer(layer) || tok_id == kLazyKvInvalidToken) return -1;
        const LayerState& st = layers_[static_cast<size_t>(layer)];
        const auto it = st.tok_to_slot.find(tok_id);
        return (it == st.tok_to_slot.end()) ? -1 : it->second;
    }

    void reset_layer(int layer) {
        if (!valid_layer(layer)) return;
        reset_layer_impl(layers_[static_cast<size_t>(layer)]);
    }

    void reset_all() {
        if (!initialized_) return;
        for (LayerState& st : layers_) {
            reset_layer_impl(st);
        }
    }

    // Pins a token (e.g., Sink tokens 0..3 or Ghost-Looper Multi-Hop Needles) in VRAM.
    // Enforces hard max_pinned_per_layer cap so unpinned LRU never starves.
    // Newly pinned tokens are reserved with resident = false (NOT treated as uploaded
    // until a wave uploads them and commit_wave() succeeds!).
    // Never evicts any slot with in_flight_refs > 0.
    bool pin_token(int layer, uint32_t tok_id, int32_t* out_slot = nullptr) {
        if (!valid_layer(layer) || tok_id == kLazyKvInvalidToken) {
            return false;
        }
        LayerState& st = layers_[static_cast<size_t>(layer)];
        const auto it = st.tok_to_slot.find(tok_id);
        if (it != st.tok_to_slot.end()) {
            const int32_t s = it->second;
            SlotEntry& e = st.slots[static_cast<size_t>(s)];
            if (e.pinned) {
                if (out_slot) *out_slot = s;
                return true; // idempotent; preserves existing e.resident
            }
            if (st.pinned_count >= cfg_.max_pinned_per_layer) {
                return false;
            }
            unlink_lru(st, s);
            --st.unpinned_count;
            e.pinned = true;
            ++st.pinned_count;
            if (out_slot) *out_slot = s;
            return true;
        }

        if (st.pinned_count >= cfg_.max_pinned_per_layer) {
            return false;
        }

        int32_t s = -1;
        if (!st.free_slots.empty()) {
            s = st.free_slots.back();
            st.free_slots.pop_back();
        } else {
            s = find_evictable_lru(st);
            if (s < 0) {
                return false; // all remaining slots are pinned or in-flight
            }
            unlink_lru(st, s);
            st.tok_to_slot.erase(st.slots[static_cast<size_t>(s)].tok_id);
            --st.unpinned_count;
            ++st.total_evictions;
        }

        SlotEntry& e = st.slots[static_cast<size_t>(s)];
        e.tok_id         = tok_id;
        e.prev           = -1;
        e.next           = -1;
        e.occupied       = true;
        e.pinned         = true;
        e.resident       = false;
        e.in_flight_refs = 0u;
        e.last_wave_id   = 0ULL;
        e.slot_gen      += 1ULL;
        st.tok_to_slot.emplace(tok_id, s);
        ++st.pinned_count;
        if (out_slot) *out_slot = s;
        return true;
    }

    // Invalidates and removes EVERY entry on `layer` with tok_id >= from_pos,
    // INCLUDING pinned entries. Any invalidated slot that still has
    // in_flight_refs > 0 is detached from tok_to_slot immediately (so future
    // waves MUST treat tok_id as a miss) and quarantined until the remaining
    // in-flight waves commit or abort — preventing both stale hits and DMA aliasing.
    // Returns the number of entries removed from `tok_to_slot`.
    size_t invalidate_from(size_t layer, uint32_t from_pos) {
        if (!valid_layer_sz(layer)) {
            return 0ULL;
        }
        LayerState& st = layers_[layer];
        size_t removed = 0ULL;
        for (auto it = st.tok_to_slot.begin(); it != st.tok_to_slot.end(); ) {
            if (it->first < from_pos) {
                ++it;
                continue;
            }
            const int32_t s = it->second;
            it = st.tok_to_slot.erase(it);
            SlotEntry& e = st.slots[static_cast<size_t>(s)];
            if (e.pinned) {
                e.pinned = false;
                --st.pinned_count;
            } else {
                unlink_lru(st, s);
                --st.unpinned_count;
            }
            e.tok_id       = kLazyKvInvalidToken;
            e.occupied     = false;
            e.resident     = false;
            e.last_wave_id = 0ULL;
            e.slot_gen    += 1ULL;
            if (e.in_flight_refs == 0u) {
                st.free_slots.push_back(s);
            } else {
                ++st.quarantined_count;
            }
            ++removed;
        }
        st.total_invalidations += removed;
        return removed;
    }

    // Invalidates every entry with tok_id >= from_pos across ALL layers (including pinned).
    // Pair with LazyChunkedKvPool::truncate_and_shrink(from_pos) on rollback.
    size_t invalidate_all_layers_from(uint32_t from_pos) {
        if (!initialized_) return 0ULL;
        size_t total = 0ULL;
        for (size_t l = 0ULL; l < layers_.size(); ++l) {
            total += invalidate_from(l, from_pos);
        }
        return total;
    }

    // Invalidates and removes ONLY entries on `layer` with tok_id in [lo, hi),
    // INCLUDING pinned entries. Preserves all cached/pinned slots outside [lo, hi)
    // (fixes prefix/suffix Hot-KV wipe on mid-context tombstoning).
    // In-flight slots are detached from tok_to_slot and quarantined until refs hit 0.
    size_t invalidate_range(size_t layer, uint32_t lo, uint32_t hi) {
        if (!valid_layer_sz(layer) || lo >= hi) {
            return 0ULL;
        }
        LayerState& st = layers_[layer];
        size_t removed = 0ULL;
        for (auto it = st.tok_to_slot.begin(); it != st.tok_to_slot.end(); ) {
            if (it->first < lo || it->first >= hi) {
                ++it;
                continue;
            }
            const int32_t s = it->second;
            it = st.tok_to_slot.erase(it);
            SlotEntry& e = st.slots[static_cast<size_t>(s)];
            if (e.pinned) {
                e.pinned = false;
                --st.pinned_count;
            } else {
                unlink_lru(st, s);
                --st.unpinned_count;
            }
            e.tok_id       = kLazyKvInvalidToken;
            e.occupied     = false;
            e.resident     = false;
            e.last_wave_id = 0ULL;
            e.slot_gen    += 1ULL;
            if (e.in_flight_refs == 0u) {
                st.free_slots.push_back(s);
            } else {
                ++st.quarantined_count;
            }
            ++removed;
        }
        st.total_invalidations += removed;
        return removed;
    }

    // Invalidates every entry with tok_id in [lo, hi) across ALL layers (including pinned).
    // Pair with TombstoneBitmap::mark_range_dead(lo, hi) for range tombstoning.
    size_t invalidate_all_layers_range(uint32_t lo, uint32_t hi) {
        if (!initialized_ || lo >= hi) return 0ULL;
        size_t total = 0ULL;
        for (size_t l = 0ULL; l < layers_.size(); ++l) {
            total += invalidate_range(l, lo, hi);
        }
        return total;
    }

    // Remaps surviving cached token IDs through `old_to_new` after physical NoPE
    // KV compaction. Entries with old_tok >= old_to_new.size() or
    // old_to_new[old_tok] == kLazyKvInvalidToken are evicted (or quarantined if
    // in-flight). Surviving entries retain their exact VRAM slot, resident bit,
    // pinned status, and MRU->LRU ordering with zero redundant PCIe re-staging.
    // Returns the number of entries evicted/removed.
    size_t remap_tokens(size_t layer, const std::vector<uint32_t>& old_to_new) {
        if (!valid_layer_sz(layer)) {
            return 0ULL;
        }
        LayerState& st = layers_[layer];
        std::unordered_map<uint32_t, int32_t> next_map;
        next_map.reserve(st.tok_to_slot.size());

        // Pre-validate injectivity on currently cached live tokens so we never
        // partially mutate state if a caller passes a colliding mapping.
        for (const auto& kv : st.tok_to_slot) {
            const uint32_t old_tok = kv.first;
            if (static_cast<size_t>(old_tok) >= old_to_new.size()) continue;
            const uint32_t new_tok = old_to_new[static_cast<size_t>(old_tok)];
            if (new_tok == kLazyKvInvalidToken) continue;
            if (!next_map.emplace(new_tok, kv.second).second) {
                return invalidate_from(layer, 0u);
            }
        }

        size_t removed = 0ULL;
        for (const auto& kv : st.tok_to_slot) {
            const uint32_t old_tok = kv.first;
            const int32_t s = kv.second;
            SlotEntry& e = st.slots[static_cast<size_t>(s)];
            const bool keep = (static_cast<size_t>(old_tok) < old_to_new.size()) &&
                              (old_to_new[static_cast<size_t>(old_tok)] != kLazyKvInvalidToken);
            if (keep) {
                e.tok_id = old_to_new[static_cast<size_t>(old_tok)];
            } else {
                if (e.pinned) {
                    e.pinned = false;
                    --st.pinned_count;
                } else {
                    unlink_lru(st, s);
                    --st.unpinned_count;
                }
                e.tok_id       = kLazyKvInvalidToken;
                e.occupied     = false;
                e.resident     = false;
                e.last_wave_id = 0ULL;
                e.slot_gen    += 1ULL;
                if (e.in_flight_refs == 0u) {
                    st.free_slots.push_back(s);
                } else {
                    ++st.quarantined_count;
                }
                ++removed;
            }
        }
        st.tok_to_slot = std::move(next_map);
        st.total_invalidations += removed;
        return removed;
    }

    size_t remap_all_layers_tokens(const std::vector<uint32_t>& old_to_new) {
        if (!initialized_) return 0ULL;
        size_t total = 0ULL;
        for (size_t l = 0ULL; l < layers_.size(); ++l) {
            total += remap_tokens(l, old_to_new);
        }
        return total;
    }

    // Commits a previously planned wave after DMA uploads for out_miss_tokens succeed.
    // Marks the wave's miss slots resident = true (unless invalidated mid-flight),
    // decrements in_flight_refs on all slots of the wave, and reclaims any slots
    // quarantined by invalidate_from() once their last in-flight ref drops.
    // Returns false if wave_id is invalid/unknown or if any slot in the wave was
    // invalidated while in-flight (in which case refs are still cleanly released).
    bool commit_wave(size_t layer, uint64_t wave_id) {
        if (!valid_layer_sz(layer) || wave_id == 0ULL) {
            return false;
        }
        LayerState& st = layers_[layer];
        const auto it = st.in_flight_waves.find(wave_id);
        if (it == st.in_flight_waves.end()) {
            return false;
        }
        InFlightWave wave = std::move(it->second);
        st.in_flight_waves.erase(it);

        bool had_stale = false;
        for (const WaveSlotRef& ref : wave.miss_slots) {
            SlotEntry& e = st.slots[static_cast<size_t>(ref.slot)];
            if (e.occupied && e.slot_gen == ref.slot_gen) {
                e.resident = true;
            } else {
                had_stale = true;
            }
        }
        for (const WaveSlotRef& ref : wave.all_slots) {
            SlotEntry& e = st.slots[static_cast<size_t>(ref.slot)];
            if (!e.occupied || e.slot_gen != ref.slot_gen) {
                had_stale = true;
            }
            if (e.in_flight_refs > 0u) {
                --e.in_flight_refs;
            }
            if (!e.occupied && e.in_flight_refs == 0u) {
                e.slot_gen += 1ULL;
                --st.quarantined_count;
                st.free_slots.push_back(ref.slot);
            }
        }
        return !had_stale;
    }

    // Aborts a previously planned wave (e.g. on DMA failure or rollback).
    // Decrements in_flight_refs on all wave slots; already-resident slots stay
    // resident, pinned non-resident slots stay reserved with resident = false,
    // unpinned non-resident miss slots with no remaining refs return cleanly to
    // free_slots, and quarantined invalidated slots are reclaimed once refs hit 0.
    // Returns false if wave_id is invalid/unknown or if any slot in the wave was
    // quarantined/invalidated while in-flight (matching commit_wave symmetry;
    // refs are still cleanly released).
    bool abort_wave(size_t layer, uint64_t wave_id) {
        if (!valid_layer_sz(layer) || wave_id == 0ULL) {
            return false;
        }
        LayerState& st = layers_[layer];
        const auto it = st.in_flight_waves.find(wave_id);
        if (it == st.in_flight_waves.end()) {
            return false;
        }
        InFlightWave wave = std::move(it->second);
        st.in_flight_waves.erase(it);

        bool had_stale = false;
        for (const WaveSlotRef& ref : wave.all_slots) {
            SlotEntry& e = st.slots[static_cast<size_t>(ref.slot)];
            if (!e.occupied || e.slot_gen != ref.slot_gen) {
                had_stale = true;
            }
            if (e.in_flight_refs > 0u) {
                --e.in_flight_refs;
            }
            if (e.in_flight_refs == 0u) {
                if (!e.occupied) {
                    e.slot_gen += 1ULL;
                    --st.quarantined_count;
                    st.free_slots.push_back(ref.slot);
                } else if (e.slot_gen == ref.slot_gen && !e.resident && !e.pinned) {
                    unlink_lru(st, ref.slot);
                    st.tok_to_slot.erase(e.tok_id);
                    --st.unpinned_count;
                    e.tok_id       = kLazyKvInvalidToken;
                    e.occupied     = false;
                    e.pinned       = false;
                    e.resident     = false;
                    e.last_wave_id = 0ULL;
                    e.slot_gen    += 1ULL;
                    st.free_slots.push_back(ref.slot);
                }
            }
        }
        return !had_stale;
    }

    // Unpins a token, keeping it cached at MRU so it ages out normally via LRU.
    bool unpin_token(int layer, uint32_t tok_id) {
        if (!valid_layer(layer) || tok_id == kLazyKvInvalidToken) {
            return false;
        }
        LayerState& st = layers_[static_cast<size_t>(layer)];
        const auto it = st.tok_to_slot.find(tok_id);
        if (it == st.tok_to_slot.end()) return false;
        const int32_t s = it->second;
        SlotEntry& e = st.slots[static_cast<size_t>(s)];
        if (!e.pinned) return false;
        e.pinned = false;
        --st.pinned_count;
        push_mru(st, s);
        ++st.unpinned_count;
        return true;
    }

    // Returns current unpinned LRU order from MRU (index 0) to LRU (back), for diagnostics/tests.
    std::vector<uint32_t> lru_order_mru_to_lru(int layer) const {
        std::vector<uint32_t> out;
        if (!valid_layer(layer)) return out;
        const LayerState& st = layers_[static_cast<size_t>(layer)];
        out.reserve(st.unpinned_count);
        int32_t cur = st.head;
        while (cur >= 0) {
            out.push_back(st.slots[static_cast<size_t>(cur)].tok_id);
            cur = st.slots[static_cast<size_t>(cur)].next;
        }
        return out;
    }

    // Plans one verify wave on a single DSA layer:
    //   - Computes exact deduplicated U_n = union_{m=0..M-1} I_m (sorted ascending).
    //   - Computes exact 1-bit per-slot membership bitmasks (0 cross-slot leakage!).
    //   - Counts ONLY resident == true slots as hits; non-resident reserved slots
    //     (e.g., freshly pinned tokens) keep their slot ID and are emitted in out_miss_tokens.
    //   - Increments in_flight_refs on ALL wave slots (hits & misses) and records an
    //     in-flight wave ID; call commit_wave() on upload success or abort_wave() on failure.
    //   - Never evicts any pinned slot or any slot with in_flight_refs > 0.
    //   - Fails cleanly (without mutating cache state!) if capacity is oversubscribed.
    //
    // Output contract (all parallel of length U = |U_n|):
    //   out_union_tokens[i]  : unique token ID u_i (sorted ascending)
    //   out_vram_slots[i]    : assigned VRAM slot ID in [0, S)
    //   out_slot_bitmasks[i] : bit m == 1 iff u_i appears in per_slot_topk_lists[m]
    //   out_miss_tokens      : sorted subset Delta_n = U_n \ C_resident
    //   out_wave_id          : optional non-zero wave ID (0 when U == 0); also stored in out_stats->wave_id
    bool plan_wave_union_delta(
        int                                        layer,
        const std::vector<std::vector<uint32_t>>&  per_slot_topk_lists,
        std::vector<uint32_t>&                     out_union_tokens,
        std::vector<uint32_t>&                     out_miss_tokens,
        std::vector<int32_t>&                      out_vram_slots,
        std::vector<uint64_t>&                     out_slot_bitmasks,
        WaveDeltaStats*                            out_stats = nullptr,
        uint64_t*                                  out_wave_id = nullptr)
    {
        out_union_tokens.clear();
        out_miss_tokens.clear();
        out_vram_slots.clear();
        out_slot_bitmasks.clear();
        if (out_stats) *out_stats = {};
        if (out_wave_id) *out_wave_id = 0ULL;

        const size_t M = per_slot_topk_lists.size();
        if (!valid_layer(layer) || M == 0ULL || M > kLazyKvMaxWaveVerifySlots) {
            return false;
        }

        // Flatten (tok_id, slot_m) pairs and validate sentinels before mutating state.
        size_t total_req = 0ULL;
        for (const auto& lst : per_slot_topk_lists) {
            if (lazy_kv_add_overflow(total_req, lst.size(), &total_req)) return false;
        }

        struct TokSlotPair {
            uint32_t tok;
            uint8_t  slot_m;
        };
        std::vector<TokSlotPair> pairs;
        pairs.reserve(total_req);
        for (size_t m = 0ULL; m < M; ++m) {
            for (uint32_t tok : per_slot_topk_lists[m]) {
                if (tok == kLazyKvInvalidToken) {
                    return false;
                }
                pairs.push_back({tok, static_cast<uint8_t>(m)});
            }
        }

        WaveDeltaStats stats{};
        stats.num_verify_slots = M;
        stats.total_requests   = total_req;

        if (pairs.empty()) {
            stats.hit_rate                  = 1.0;
            stats.miss_elimination_vs_union = 1.0;
            stats.miss_elimination_vs_raw   = 1.0;
            if (out_stats) *out_stats = stats;
            return true;
        }

        std::sort(pairs.begin(), pairs.end(), [](const TokSlotPair& a, const TokSlotPair& b) {
            if (a.tok != b.tok) return a.tok < b.tok;
            return a.slot_m < b.slot_m;
        });

        out_union_tokens.reserve(pairs.size());
        out_slot_bitmasks.reserve(pairs.size());
        for (size_t i = 0ULL; i < pairs.size(); ) {
            const uint32_t tok = pairs[i].tok;
            uint64_t mask = 0ULL;
            while (i < pairs.size() && pairs[i].tok == tok) {
                mask |= (uint64_t{1} << pairs[i].slot_m);
                ++i;
            }
            out_union_tokens.push_back(tok);
            out_slot_bitmasks.push_back(mask);
        }

        const size_t U = out_union_tokens.size();
        out_vram_slots.assign(U, -1);

        LayerState& st = layers_[static_cast<size_t>(layer)];

        // Pre-flight feasibility check (read-only: zero state mutation on failure!).
        size_t hit_count           = 0ULL;
        size_t pinned_hit_count    = 0ULL;
        size_t reserved_miss_count = 0ULL;
        size_t new_alloc_needed    = 0ULL;
        std::vector<int32_t> reused_unpinned_slots;
        reused_unpinned_slots.reserve(U);

        for (size_t i = 0ULL; i < U; ++i) {
            const auto it = st.tok_to_slot.find(out_union_tokens[i]);
            if (it != st.tok_to_slot.end()) {
                const int32_t s = it->second;
                const SlotEntry& e = st.slots[static_cast<size_t>(s)];
                out_vram_slots[i] = s;
                if (e.resident) {
                    ++hit_count;
                    if (e.pinned) {
                        ++pinned_hit_count;
                    }
                } else {
                    ++reserved_miss_count;
                }
                if (!e.pinned) {
                    reused_unpinned_slots.push_back(s);
                }
            } else {
                ++new_alloc_needed;
            }
        }

        const size_t miss_count = U - hit_count;
        const size_t need_evictions = (new_alloc_needed > st.free_slots.size())
            ? (new_alloc_needed - st.free_slots.size())
            : 0ULL;

        std::vector<int32_t> victims;
        if (need_evictions > 0ULL) {
            std::sort(reused_unpinned_slots.begin(), reused_unpinned_slots.end());
            victims.reserve(need_evictions);
            int32_t cur = st.tail;
            while (cur >= 0 && victims.size() < need_evictions) {
                const SlotEntry& e = st.slots[static_cast<size_t>(cur)];
                if (!e.pinned && e.in_flight_refs == 0u &&
                    !std::binary_search(reused_unpinned_slots.begin(),
                                        reused_unpinned_slots.end(), cur)) {
                    victims.push_back(cur);
                }
                cur = e.prev;
            }
            if (victims.size() < need_evictions) {
                out_union_tokens.clear();
                out_slot_bitmasks.clear();
                out_vram_slots.clear();
                return false;
            }
        }

        // Reserve all output/tracking buffers and hash-map buckets before mutating cache state.
        InFlightWave wave{};
        wave.all_slots.reserve(U);
        wave.miss_slots.reserve(miss_count);
        out_miss_tokens.reserve(miss_count);
        if (new_alloc_needed > 0ULL) {
            st.tok_to_slot.reserve(st.tok_to_slot.size() + new_alloc_needed);
        }
        st.in_flight_waves.reserve(st.in_flight_waves.size() + 1ULL);

        // Advance wave ID (skip sentinel 0 on wrap).
        uint64_t wave_id = ++st.wave_seq;
        if (wave_id == 0ULL) {
            wave_id = ++st.wave_seq;
        }

        // Pin & promote ALL preexisting slots (hits and reserved misses) BEFORE any eviction.
        for (size_t i = 0ULL; i < U; ++i) {
            const int32_t s = out_vram_slots[i];
            if (s < 0) continue;
            SlotEntry& e = st.slots[static_cast<size_t>(s)];
            e.last_wave_id = wave_id;
            ++e.in_flight_refs;
            if (!e.pinned) {
                move_to_mru(st, s);
            }
            wave.all_slots.push_back({s, e.slot_gen});
            if (!e.resident) {
                wave.miss_slots.push_back({s, e.slot_gen});
            }
        }

        // Emit sorted out_miss_tokens and allocate free/evicted slots for unslotted misses.
        size_t free_used  = 0ULL;
        size_t evicted    = 0ULL;
        size_t victim_idx = 0ULL;
        for (size_t i = 0ULL; i < U; ++i) {
            const uint32_t tok = out_union_tokens[i];
            const int32_t existing_slot = out_vram_slots[i];
            if (existing_slot >= 0) {
                if (!st.slots[static_cast<size_t>(existing_slot)].resident) {
                    out_miss_tokens.push_back(tok);
                }
                continue;
            }

            out_miss_tokens.push_back(tok);
            int32_t s = -1;
            if (!st.free_slots.empty()) {
                s = st.free_slots.back();
                st.free_slots.pop_back();
                ++free_used;
            } else {
                s = victims[victim_idx++];
                SlotEntry& victim = st.slots[static_cast<size_t>(s)];
                unlink_lru(st, s);
                st.tok_to_slot.erase(victim.tok_id);
                --st.unpinned_count;
                ++evicted;
            }

            SlotEntry& e = st.slots[static_cast<size_t>(s)];
            e.tok_id         = tok;
            e.occupied       = true;
            e.pinned         = false;
            e.resident       = false; // Marked true ONLY by commit_wave()!
            e.in_flight_refs = 1u;
            e.last_wave_id   = wave_id;
            e.slot_gen      += 1ULL;
            push_mru(st, s);
            ++st.unpinned_count;
            st.tok_to_slot.emplace(tok, s);
            out_vram_slots[i] = s;
            wave.all_slots.push_back({s, e.slot_gen});
            wave.miss_slots.push_back({s, e.slot_gen});
        }

        st.in_flight_waves.emplace(wave_id, std::move(wave));

        st.total_hits      += hit_count;
        st.total_misses    += miss_count;
        st.total_evictions += evicted;

        stats.wave_id                   = wave_id;
        stats.union_count               = U;
        stats.hit_count                 = hit_count;
        stats.miss_count                = miss_count;
        stats.pinned_hit_count          = pinned_hit_count;
        stats.reserved_miss_count       = reserved_miss_count;
        stats.free_slots_used           = free_used;
        stats.evicted_count             = evicted;
        stats.pcie_bytes_transferred    = miss_count * cfg_.row_bytes;
        stats.pcie_bytes_saved_vs_union = hit_count * cfg_.row_bytes;
        stats.hit_rate                  = static_cast<double>(hit_count) / static_cast<double>(U);
        stats.miss_elimination_vs_union = stats.hit_rate;
        stats.miss_elimination_vs_raw   = 1.0 - (static_cast<double>(miss_count) / static_cast<double>(total_req));
        if (out_stats) *out_stats = stats;
        if (out_wave_id) *out_wave_id = wave_id;
        return true;
    }

    // Structural integrity checker for unit tests / debug builds.
    bool validate_invariants(int layer) const {
        if (!valid_layer(layer)) return false;
        const LayerState& st = layers_[static_cast<size_t>(layer)];
        const size_t S = cfg_.slots_per_layer;
        if (st.slots.size() != S) return false;
        if (st.pinned_count > cfg_.max_pinned_per_layer) return false;
        if (st.pinned_count + st.unpinned_count + st.quarantined_count + st.free_slots.size() != S) {
            return false;
        }
        if (st.tok_to_slot.size() != st.pinned_count + st.unpinned_count) return false;

        std::vector<uint8_t> seen_slot(S, 0u);
        std::vector<uint32_t> expected_refs(S, 0u);

        // Verify all in-flight wave records and compute expected per-slot refcounts.
        for (const auto& kv : st.in_flight_waves) {
            if (kv.first == 0ULL) return false;
            const InFlightWave& w = kv.second;
            std::vector<WaveSlotRef> all_sorted;
            all_sorted.reserve(w.all_slots.size());
            for (const WaveSlotRef& ref : w.all_slots) {
                if (ref.slot < 0 || static_cast<size_t>(ref.slot) >= S) return false;
                const SlotEntry& e = st.slots[static_cast<size_t>(ref.slot)];
                if (e.occupied && ref.slot_gen != e.slot_gen) return false;
                all_sorted.push_back(ref);
                ++expected_refs[static_cast<size_t>(ref.slot)];
            }
            std::sort(all_sorted.begin(), all_sorted.end(),
                      [](const WaveSlotRef& a, const WaveSlotRef& b) {
                          return a.slot < b.slot;
                      });
            for (size_t i = 1ULL; i < all_sorted.size(); ++i) {
                if (all_sorted[i].slot == all_sorted[i - 1ULL].slot) return false;
            }
            for (const WaveSlotRef& ref : w.miss_slots) {
                if (ref.slot < 0 || static_cast<size_t>(ref.slot) >= S) return false;
                const SlotEntry& e = st.slots[static_cast<size_t>(ref.slot)];
                if (e.occupied && ref.slot_gen != e.slot_gen) return false;
                const auto it = std::lower_bound(
                    all_sorted.begin(), all_sorted.end(), ref.slot,
                    [](const WaveSlotRef& a, int32_t s) { return a.slot < s; });
                if (it == all_sorted.end() || it->slot != ref.slot ||
                    it->slot_gen != ref.slot_gen) {
                    return false;
                }
            }
        }

        // Check free list (unique, unoccupied, unpinned, non-resident, zero refs).
        for (int32_t fs : st.free_slots) {
            if (fs < 0 || static_cast<size_t>(fs) >= S) return false;
            const size_t idx = static_cast<size_t>(fs);
            if (seen_slot[idx] != 0u) return false;
            seen_slot[idx] = 1u;
            const SlotEntry& e = st.slots[idx];
            if (e.occupied || e.pinned || e.resident || e.in_flight_refs != 0u ||
                e.prev != -1 || e.next != -1) {
                return false;
            }
        }

        // Walk MRU -> LRU
        size_t walk_fwd = 0ULL;
        int32_t cur = st.head;
        int32_t prev = -1;
        while (cur >= 0) {
            if (static_cast<size_t>(cur) >= S) return false;
            const SlotEntry& e = st.slots[static_cast<size_t>(cur)];
            if (!e.occupied || e.pinned || e.prev != prev) return false;
            const auto it = st.tok_to_slot.find(e.tok_id);
            if (it == st.tok_to_slot.end() || it->second != cur) return false;
            prev = cur;
            cur = e.next;
            ++walk_fwd;
            if (walk_fwd > S) return false; // cycle guard
        }
        if (walk_fwd != st.unpinned_count || prev != st.tail) return false;

        // Walk LRU -> MRU
        size_t walk_bwd = 0ULL;
        cur = st.tail;
        int32_t next = -1;
        while (cur >= 0) {
            const SlotEntry& e = st.slots[static_cast<size_t>(cur)];
            if (e.next != next) return false;
            next = cur;
            cur = e.prev;
            ++walk_bwd;
            if (walk_bwd > S) return false;
        }
        if (walk_bwd != st.unpinned_count || next != st.head) return false;

        // Check map bijection & pinned count
        size_t seen_pinned = 0ULL;
        for (const auto& kv : st.tok_to_slot) {
            if (kv.first == kLazyKvInvalidToken || kv.second < 0 ||
                static_cast<size_t>(kv.second) >= S) {
                return false;
            }
            const size_t idx = static_cast<size_t>(kv.second);
            if (seen_slot[idx] != 0u) return false;
            seen_slot[idx] = 1u;
            const SlotEntry& e = st.slots[idx];
            if (!e.occupied || e.tok_id != kv.first) return false;
            if (e.pinned) {
                if (e.prev != -1 || e.next != -1) return false;
                ++seen_pinned;
            }
        }
        if (seen_pinned != st.pinned_count) return false;

        // Remaining unseen slots must be exact quarantined in-flight invalidated slots.
        size_t seen_quarantined = 0ULL;
        for (size_t i = 0ULL; i < S; ++i) {
            const SlotEntry& e = st.slots[i];
            if (e.in_flight_refs != expected_refs[i]) return false;
            if (seen_slot[i] == 0u) {
                if (e.occupied || e.pinned || e.resident || e.in_flight_refs == 0u ||
                    e.prev != -1 || e.next != -1) {
                    return false;
                }
                ++seen_quarantined;
            }
        }
        return seen_quarantined == st.quarantined_count;
    }

private:
    struct WaveSlotRef {
        int32_t  slot     = -1;
        uint64_t slot_gen = 0ULL;
    };

    struct InFlightWave {
        std::vector<WaveSlotRef> all_slots;
        std::vector<WaveSlotRef> miss_slots;
    };

    struct SlotEntry {
        uint32_t tok_id         = kLazyKvInvalidToken;
        int32_t  prev           = -1; // toward MRU (head)
        int32_t  next           = -1; // toward LRU (tail)
        bool     occupied       = false;
        bool     pinned         = false;
        bool     resident       = false;
        uint32_t in_flight_refs = 0u;
        uint64_t last_wave_id   = 0ULL;
        uint64_t slot_gen       = 0ULL;
    };

    struct LayerState {
        std::vector<SlotEntry>                      slots;
        std::vector<int32_t>                        free_slots;
        std::unordered_map<uint32_t, int32_t>       tok_to_slot;
        std::unordered_map<uint64_t, InFlightWave>  in_flight_waves;
        int32_t                                     head                = -1; // MRU
        int32_t                                     tail                = -1; // LRU
        size_t                                      pinned_count        = 0ULL;
        size_t                                      unpinned_count      = 0ULL;
        size_t                                      quarantined_count   = 0ULL;
        uint64_t                                    wave_seq            = 0ULL;
        uint64_t                                    total_hits          = 0ULL;
        uint64_t                                    total_misses        = 0ULL;
        uint64_t                                    total_evictions     = 0ULL;
        uint64_t                                    total_invalidations = 0ULL;
    };

    bool valid_layer(int layer) const noexcept {
        return initialized_ && layer >= 0 && layer < cfg_.num_layers;
    }

    bool valid_layer_sz(size_t layer) const noexcept {
        return initialized_ && layer < layers_.size();
    }

    void reset_layer_impl(LayerState& st) {
        const size_t S = cfg_.slots_per_layer;
        st.slots.assign(S, SlotEntry{});
        st.free_slots.resize(S);
        // Push S-1 .. 0 so pop_back() yields deterministic slots 0, 1, 2, ...
        for (size_t i = 0ULL; i < S; ++i) {
            st.free_slots[i] = static_cast<int32_t>(S - 1ULL - i);
        }
        st.tok_to_slot.clear();
        st.tok_to_slot.reserve(S);
        st.in_flight_waves.clear();
        st.head                = -1;
        st.tail                = -1;
        st.pinned_count        = 0ULL;
        st.unpinned_count      = 0ULL;
        st.quarantined_count   = 0ULL;
        // Keep st.wave_seq monotonic so stale wave IDs from before reset never collide.
        st.total_hits          = 0ULL;
        st.total_misses        = 0ULL;
        st.total_evictions     = 0ULL;
        st.total_invalidations = 0ULL;
    }

    static int32_t find_evictable_lru(const LayerState& st) noexcept {
        int32_t cur = st.tail;
        while (cur >= 0) {
            const SlotEntry& e = st.slots[static_cast<size_t>(cur)];
            if (!e.pinned && e.in_flight_refs == 0u) {
                return cur;
            }
            cur = e.prev;
        }
        return -1;
    }

    static void unlink_lru(LayerState& st, int32_t s) noexcept {
        SlotEntry& e = st.slots[static_cast<size_t>(s)];
        if (e.prev >= 0) {
            st.slots[static_cast<size_t>(e.prev)].next = e.next;
        } else {
            st.head = e.next;
        }
        if (e.next >= 0) {
            st.slots[static_cast<size_t>(e.next)].prev = e.prev;
        } else {
            st.tail = e.prev;
        }
        e.prev = -1;
        e.next = -1;
    }

    static void push_mru(LayerState& st, int32_t s) noexcept {
        SlotEntry& e = st.slots[static_cast<size_t>(s)];
        e.prev = -1;
        e.next = st.head;
        if (st.head >= 0) {
            st.slots[static_cast<size_t>(st.head)].prev = s;
        } else {
            st.tail = s;
        }
        st.head = s;
    }

    static void move_to_mru(LayerState& st, int32_t s) noexcept {
        if (st.head == s) return;
        unlink_lru(st, s);
        push_mru(st, s);
    }

    bool                    initialized_          = false;
    HotKvLruConfig          cfg_{};
    size_t                  vram_footprint_bytes_ = 0ULL;
    std::vector<LayerState> layers_;
};

// Paired rollback helper: invalidates all tracker entries >= new_seq_len (including
// pinned entries) on every layer FIRST, then truncates & shrinks the DDR5 KV pool.
// Callers MUST hold exclusive external locks on both `pool` and `tracker` (no
// concurrent gather_layer_chunked() or wave planning).
inline size_t rollback_kv_pool_and_tracker(LazyChunkedKvPool& pool,
                                           HotKvLruTracker&   tracker,
                                           size_t             new_seq_len) {
    if (new_seq_len < static_cast<size_t>(kLazyKvInvalidToken)) {
        (void)tracker.invalidate_all_layers_from(static_cast<uint32_t>(new_seq_len));
    }
    return pool.truncate_and_shrink(new_seq_len);
}

} // namespace nemochonk
} // namespace hf
