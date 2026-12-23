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
    size_t max_total_bytes       = 0; // 0 -> derive full max_seq_tokens ceiling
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
        active_seq_len_ = 0;
        allocated_slab_count_ = 0;
        allocated_bytes_ = 0;
        mapped_bytes_ = 0;
        peak_allocated_bytes_ = 0;
        thp_advised_chunks_ = 0;
        cap_rejections_ = 0;
        slabs_.clear();
        layer_chunk_refcount_.clear();

        if (cfg.num_layers <= 0 || cfg.chunk_tokens == 0ULL ||
            cfg.row_bytes == 0ULL || cfg.max_seq_tokens == 0ULL) {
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

        size_t cap_bytes = cfg.max_total_bytes;
        if (cap_bytes == 0ULL) {
            if (lazy_kv_mul_overflow(table_slots, chunk_bytes, &cap_bytes)) {
                return false;
            }
        }

        cfg_                   = cfg;
        cfg_.row_stride_bytes  = stride;
        cfg_.max_total_bytes   = cap_bytes;
        row_stride_bytes_      = stride;
        chunk_bytes_per_layer_ = chunk_bytes;
        max_chunks_            = max_chunks;
        max_total_bytes_       = cap_bytes;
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
    size_t active_seq_len() const noexcept { return active_seq_len_; }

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
        if (pos + 1ULL > active_seq_len_) {
            active_seq_len_ = pos + 1ULL;
        }
        return true;
    }

    const uint8_t* row_ptr(int layer, size_t pos) const noexcept {
        if (!initialized_ || layer < 0 || layer >= cfg_.num_layers || pos >= cfg_.max_seq_tokens) {
            return nullptr;
        }
        const size_t chunk_id     = pos / cfg_.chunk_tokens;
        const size_t row_in_chunk = pos % cfg_.chunk_tokens;
        const uint8_t* base = slabs_[slab_index(layer, chunk_id)].data;
        if (base == nullptr) return nullptr;
        return base + row_in_chunk * row_stride_bytes_;
    }

    uint8_t* row_ptr_mut(int layer, size_t pos) noexcept {
        return const_cast<uint8_t*>(static_cast<const LazyChunkedKvPool*>(this)->row_ptr(layer, pos));
    }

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

    // Rewinds active sequence length to new_seq_len and immediately returns all
    // chunks with chunk_id >= ceil(new_seq_len / chunk_tokens) back to the OS.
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
        if (clamped_len < active_seq_len_) {
            active_seq_len_ = clamped_len;
        }
        return released;
    }

    size_t release_unused_chunks() {
        return truncate_and_shrink(active_seq_len_);
    }

    size_t release_all_chunks() {
        return truncate_and_shrink(0ULL);
    }

    // Layer-by-layer C=4 staging-ring gather:
    //   1. Sorts and deduplicates requested indices for ONE layer (keeps 1 layer's
    //      2 MiB THP pages inside Zen-4's 3,072-entry L2 DTLB!).
    //   2. Filters out OOB (>= active_seq_len_ or >= max_seq_tokens) and unallocated
    //      chunk rows cleanly without UB.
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
        Callback&&                   on_micro_chunk_ready = nullptr) const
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

        std::vector<uint32_t> sorted;
        sorted.reserve(indices.size());
        for (uint32_t tok : indices) {
            const size_t pos = static_cast<size_t>(tok);
            if (pos >= active_seq_len_ || pos >= cfg_.max_seq_tokens ||
                slabs_[slab_index(layer, pos / cfg_.chunk_tokens)].data == nullptr) {
                ++stats.oob_or_missing_count;
                continue;
            }
            sorted.push_back(tok);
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

        const size_t num_c   = std::max<size_t>(1ULL, micro_chunks_C);
        const size_t per_c   = (unique_count + num_c - 1ULL) / num_c;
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
        slab = {};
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
        max_chunks_            = other.max_chunks_;
        max_total_bytes_       = other.max_total_bytes_;
        active_seq_len_        = other.active_seq_len_;
        allocated_slab_count_  = other.allocated_slab_count_;
        allocated_bytes_       = other.allocated_bytes_;
        mapped_bytes_          = other.mapped_bytes_;
        peak_allocated_bytes_  = other.peak_allocated_bytes_;
        thp_advised_chunks_    = other.thp_advised_chunks_;
        cap_rejections_        = other.cap_rejections_;
        slabs_                 = std::move(other.slabs_);
        layer_chunk_refcount_  = std::move(other.layer_chunk_refcount_);

        other.initialized_           = false;
        other.row_stride_bytes_      = 0;
        other.chunk_bytes_per_layer_ = 0;
        other.max_chunks_            = 0;
        other.max_total_bytes_       = 0;
        other.active_seq_len_        = 0;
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
    size_t                       active_seq_len_        = 0;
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
    size_t num_verify_slots          = 0;
    size_t total_requests            = 0; // sum_m |I_m|
    size_t union_count               = 0; // |U_n|
    size_t hit_count                 = 0; // |U_n cap C_VRAM|
    size_t miss_count                = 0; // |Delta_n| = |U_n \ C_VRAM|
    size_t pinned_hit_count          = 0;
    size_t free_slots_used           = 0;
    size_t evicted_count             = 0;
    size_t pcie_bytes_transferred    = 0;
    size_t pcie_bytes_saved_vs_union = 0;
    double hit_rate                  = 0.0; // hit_count / union_count
    double miss_elimination_vs_union = 0.0; // == hit_rate
    double miss_elimination_vs_raw   = 0.0; // 1.0 - miss_count / total_requests
};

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
    uint64_t total_hits(int layer) const noexcept {
        return valid_layer(layer) ? layers_[static_cast<size_t>(layer)].total_hits : 0ULL;
    }
    uint64_t total_misses(int layer) const noexcept {
        return valid_layer(layer) ? layers_[static_cast<size_t>(layer)].total_misses : 0ULL;
    }
    uint64_t total_evictions(int layer) const noexcept {
        return valid_layer(layer) ? layers_[static_cast<size_t>(layer)].total_evictions : 0ULL;
    }

    bool is_cached(int layer, uint32_t tok_id) const noexcept {
        return lookup_slot(layer, tok_id) >= 0;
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
                return true; // idempotent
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
        } else if (st.tail >= 0) {
            s = st.tail;
            unlink_lru(st, s);
            st.tok_to_slot.erase(st.slots[static_cast<size_t>(s)].tok_id);
            --st.unpinned_count;
            ++st.total_evictions;
        } else {
            return false; // all slots pinned
        }

        SlotEntry& e = st.slots[static_cast<size_t>(s)];
        e.tok_id       = tok_id;
        e.prev         = -1;
        e.next         = -1;
        e.occupied     = true;
        e.pinned       = true;
        e.last_wave_id = 0ULL;
        st.tok_to_slot.emplace(tok_id, s);
        ++st.pinned_count;
        if (out_slot) *out_slot = s;
        return true;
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
    //   - Separates hits (C_VRAM) vs misses (Delta_n = U_n \ C_VRAM).
    //   - Promotes all unpinned hits to MRU BEFORE evicting any unpinned LRU slot.
    //   - Fails cleanly (without mutating cache state!) if capacity is oversubscribed.
    //
    // Output contract (all parallel of length U = |U_n|):
    //   out_union_tokens[i]  : unique token ID u_i (sorted ascending)
    //   out_vram_slots[i]    : assigned VRAM slot ID in [0, S)
    //   out_slot_bitmasks[i] : bit m == 1 iff u_i appears in per_slot_topk_lists[m]
    //   out_miss_tokens      : sorted subset Delta_n = U_n \ C_VRAM
    bool plan_wave_union_delta(
        int                                        layer,
        const std::vector<std::vector<uint32_t>>&  per_slot_topk_lists,
        std::vector<uint32_t>&                     out_union_tokens,
        std::vector<uint32_t>&                     out_miss_tokens,
        std::vector<int32_t>&                      out_vram_slots,
        std::vector<uint64_t>&                     out_slot_bitmasks,
        WaveDeltaStats*                            out_stats = nullptr)
    {
        out_union_tokens.clear();
        out_miss_tokens.clear();
        out_vram_slots.clear();
        out_slot_bitmasks.clear();
        if (out_stats) *out_stats = {};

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
        size_t hit_count        = 0ULL;
        size_t pinned_hit_count = 0ULL;
        for (size_t i = 0ULL; i < U; ++i) {
            const auto it = st.tok_to_slot.find(out_union_tokens[i]);
            if (it != st.tok_to_slot.end()) {
                const int32_t s = it->second;
                out_vram_slots[i] = s;
                ++hit_count;
                if (st.slots[static_cast<size_t>(s)].pinned) {
                    ++pinned_hit_count;
                }
            }
        }
        const size_t miss_count         = U - hit_count;
        const size_t pinned_not_in_wave = st.pinned_count - pinned_hit_count;
        const size_t capacity_for_wave  = cfg_.slots_per_layer - pinned_not_in_wave;
        if (U > capacity_for_wave) {
            out_union_tokens.clear();
            out_slot_bitmasks.clear();
            out_vram_slots.clear();
            return false;
        }

        // Advance wave ID and promote ALL unpinned hits to MRU BEFORE any eviction.
        const uint64_t wave_id = ++st.wave_seq;
        for (size_t i = 0ULL; i < U; ++i) {
            const int32_t s = out_vram_slots[i];
            if (s < 0) continue;
            SlotEntry& e = st.slots[static_cast<size_t>(s)];
            e.last_wave_id = wave_id;
            if (!e.pinned) {
                move_to_mru(st, s);
            }
        }

        // Allocate free slots first, then evict unpinned LRU (guaranteed not in current wave!).
        out_miss_tokens.reserve(miss_count);
        size_t free_used = 0ULL;
        size_t evicted   = 0ULL;
        for (size_t i = 0ULL; i < U; ++i) {
            if (out_vram_slots[i] >= 0) continue;
            const uint32_t tok = out_union_tokens[i];
            out_miss_tokens.push_back(tok);

            int32_t s = -1;
            if (!st.free_slots.empty()) {
                s = st.free_slots.back();
                st.free_slots.pop_back();
                ++free_used;
            } else {
                s = st.tail;
                if (s < 0) {
                    return false;
                }
                SlotEntry& victim = st.slots[static_cast<size_t>(s)];
                // Invariant guaranteed by pre-flight check + hit promotion.
                if (victim.pinned || victim.last_wave_id == wave_id) {
                    return false;
                }
                unlink_lru(st, s);
                st.tok_to_slot.erase(victim.tok_id);
                --st.unpinned_count;
                ++evicted;
            }

            SlotEntry& e = st.slots[static_cast<size_t>(s)];
            e.tok_id       = tok;
            e.occupied     = true;
            e.pinned       = false;
            e.last_wave_id = wave_id;
            push_mru(st, s);
            ++st.unpinned_count;
            st.tok_to_slot.emplace(tok, s);
            out_vram_slots[i] = s;
        }

        st.total_hits      += hit_count;
        st.total_misses    += miss_count;
        st.total_evictions += evicted;

        stats.union_count               = U;
        stats.hit_count                 = hit_count;
        stats.miss_count                = miss_count;
        stats.pinned_hit_count          = pinned_hit_count;
        stats.free_slots_used           = free_used;
        stats.evicted_count             = evicted;
        stats.pcie_bytes_transferred    = miss_count * cfg_.row_bytes;
        stats.pcie_bytes_saved_vs_union = hit_count * cfg_.row_bytes;
        stats.hit_rate                  = static_cast<double>(hit_count) / static_cast<double>(U);
        stats.miss_elimination_vs_union = stats.hit_rate;
        stats.miss_elimination_vs_raw   = 1.0 - (static_cast<double>(miss_count) / static_cast<double>(total_req));
        if (out_stats) *out_stats = stats;
        return true;
    }

    // Structural integrity checker for unit tests / debug builds.
    bool validate_invariants(int layer) const noexcept {
        if (!valid_layer(layer)) return false;
        const LayerState& st = layers_[static_cast<size_t>(layer)];
        if (st.slots.size() != cfg_.slots_per_layer) return false;
        if (st.pinned_count > cfg_.max_pinned_per_layer) return false;
        if (st.pinned_count + st.unpinned_count + st.free_slots.size() != cfg_.slots_per_layer) return false;
        if (st.tok_to_slot.size() != st.pinned_count + st.unpinned_count) return false;

        // Check free list
        for (int32_t fs : st.free_slots) {
            if (fs < 0 || static_cast<size_t>(fs) >= cfg_.slots_per_layer) return false;
            const SlotEntry& e = st.slots[static_cast<size_t>(fs)];
            if (e.occupied || e.pinned || e.prev != -1 || e.next != -1) return false;
        }

        // Walk MRU -> LRU
        size_t walk_fwd = 0ULL;
        int32_t cur = st.head;
        int32_t prev = -1;
        while (cur >= 0) {
            if (static_cast<size_t>(cur) >= cfg_.slots_per_layer) return false;
            const SlotEntry& e = st.slots[static_cast<size_t>(cur)];
            if (!e.occupied || e.pinned || e.prev != prev) return false;
            const auto it = st.tok_to_slot.find(e.tok_id);
            if (it == st.tok_to_slot.end() || it->second != cur) return false;
            prev = cur;
            cur = e.next;
            ++walk_fwd;
            if (walk_fwd > cfg_.slots_per_layer) return false; // cycle guard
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
            if (walk_bwd > cfg_.slots_per_layer) return false;
        }
        if (walk_bwd != st.unpinned_count || next != st.head) return false;

        // Check map bijection & pinned count
        size_t seen_pinned = 0ULL;
        for (const auto& kv : st.tok_to_slot) {
            if (kv.first == kLazyKvInvalidToken || kv.second < 0 ||
                static_cast<size_t>(kv.second) >= cfg_.slots_per_layer) {
                return false;
            }
            const SlotEntry& e = st.slots[static_cast<size_t>(kv.second)];
            if (!e.occupied || e.tok_id != kv.first) return false;
            if (e.pinned) {
                if (e.prev != -1 || e.next != -1) return false;
                ++seen_pinned;
            }
        }
        return seen_pinned == st.pinned_count;
    }

private:
    struct SlotEntry {
        uint32_t tok_id       = kLazyKvInvalidToken;
        int32_t  prev         = -1; // toward MRU (head)
        int32_t  next         = -1; // toward LRU (tail)
        bool     occupied     = false;
        bool     pinned       = false;
        uint64_t last_wave_id = 0ULL;
    };

    struct LayerState {
        std::vector<SlotEntry>               slots;
        std::vector<int32_t>                 free_slots;
        std::unordered_map<uint32_t, int32_t> tok_to_slot;
        int32_t                              head            = -1; // MRU
        int32_t                              tail            = -1; // LRU
        size_t                               pinned_count    = 0ULL;
        size_t                               unpinned_count  = 0ULL;
        uint64_t                             wave_seq        = 0ULL;
        uint64_t                             total_hits      = 0ULL;
        uint64_t                             total_misses    = 0ULL;
        uint64_t                             total_evictions = 0ULL;
    };

    bool valid_layer(int layer) const noexcept {
        return initialized_ && layer >= 0 && layer < cfg_.num_layers;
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
        st.head            = -1;
        st.tail            = -1;
        st.pinned_count    = 0ULL;
        st.unpinned_count  = 0ULL;
        st.wave_seq        = 0ULL;
        st.total_hits      = 0ULL;
        st.total_misses    = 0ULL;
        st.total_evictions = 0ULL;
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

} // namespace nemochonk
} // namespace hf
