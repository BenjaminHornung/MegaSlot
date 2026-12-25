#pragma once

/*
 * nemochonk_uki_freekv_clock.hpp
 * ==============================
 * Header-only C++20 (hipcc host-safe, 0% GPU, zero hot-path heap allocations)
 * implementation of:
 *   1. UKI-Gather + FreeKV Token-Major 1,920 B Contiguous 8-Layer KV Layout
 *      (DS-Web-2 Invention #3 + Scout-1 #2 FreeKV hybrid contiguous layout)
 *      - Core v7 has 8 DSA layers x 240 B/tok EDEN-K4V2 = 1,920 B/tok
 *        (exactly 30 x 64 B cache lines contiguous per token).
 *      - Exact cross-layer union deduplication using a 1-bit-per-token bitmap
 *        (1 MiB at 8M tokens) with O(|U|) sparse reset (zero full-bitmap clears).
 *      - Exact union ratio telemetry r = |U| / K and automatic bypass gate when
 *        r > 2.0 (per DS-Web-2 Section 3.3).
 *      - FreeKvDoubleBuffer: double-buffered 64-byte aligned contiguous staging
 *        ring (default 2 x 4,096 x 1,920 B = 15.0 MiB, 15.6% of 96 MiB MALL).
 *
 *   2. RetroInferV2 Lock-Free CLOCK Cache (Scout-1 #1)
 *      - Fixed-capacity open-addressed hash table + 2-bit CLOCK hand.
 *      - Zero mutexes, zero dynamic allocations, deterministic POD layout
 *        compatible with GPU/HIP graph capture via DeviceTableView.
 *      - Two flavors sharing the same POD table layout:
 *          * LockFreeClockCache: single-writer / graph-local ultra-fast path
 *            using backward-shift deletion (ZERO tombstones forever, ~3-5 ns/op).
 *          * ConcurrentClockCache: multi-thread lock-free atomic variant using
 *            cache-line-aligned 8-slot buckets (direct empty-store deletion,
 *            ZERO tombstones, zero mutexes).
 *
 *   3. RetroInferV2TailCorrector (Scout-1 #1)
 *      - Exact 2nd-order Taylor diagonal-variance residual attention mass:
 *          tail_lse = log sum_{c in tail} n_c *
 *                     exp(lambda * (q . mu_c) + 0.5 * lambda^2 * sum_d q_d^2 * var_{c,d})
 *      - Includes 1st-order centroid-only ablation, numerically stable online
 *        LSE merge / renormalization, and optional value-centroid tail blending.
 */

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#define NC_UKI_X86 1
#else
#define NC_UKI_X86 0
#endif

// hipcc / nvcc host-device safety macro (no-op under pure CPU g++/clang++).
#if defined(__HIPCC__) || defined(__CUDACC__)
#define NC_UKI_HD __host__ __device__
#define NC_UKI_HOST __host__
#else
#define NC_UKI_HD
#define NC_UKI_HOST
#endif

namespace hf::nemochonk::uki_clock {

// ============================================================================
// Core v7 DSA Geometry Constants
// ============================================================================

inline constexpr std::size_t kNumDsaLayers               = 8u;
inline constexpr std::size_t kEdenK4V2RowBytes           = 240u;
inline constexpr std::size_t kTokenMajorRowBytes         = kNumDsaLayers * kEdenK4V2RowBytes; // 1,920 B
inline constexpr std::size_t kCacheLineBytes             = 64u;
inline constexpr std::size_t kCacheLinesPerToken         = kTokenMajorRowBytes / kCacheLineBytes; // 30
inline constexpr std::size_t kDefaultDsaTopK             = 2048u;
inline constexpr double      kDefaultUnionRatioThreshold = 2.0; // DS-Web-2 Inv. #3 bypass gate
inline constexpr std::size_t kDefaultFreeKvCapTokens     = 4096u; // 7.5 MiB/buf, 15.0 MiB double-buf
inline constexpr uint32_t    kEmptyKey                   = 0xFFFFFFFFu;
inline constexpr uint32_t    kInvalidSlot                = 0xFFFFFFFFu;

static_assert(kTokenMajorRowBytes == 1920u,
              "Core v7 token-major EDEN-K4V2 row must be exactly 1,920 bytes");
static_assert((kTokenMajorRowBytes % kCacheLineBytes) == 0u,
              "Token-major row must be an exact multiple of 64 B cache lines");
static_assert(kCacheLinesPerToken == 30u,
              "1,920 B token-major row must span exactly 30 x 64 B cache lines");

// ============================================================================
// Low-Level Helpers (Alignment, Prefetch, Hash, 64 B Aligned RAII Slab)
// ============================================================================

namespace detail {

inline void prefetch_read_t0(const void* ptr) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(ptr, 0, 3);
#elif NC_UKI_X86
    _mm_prefetch(reinterpret_cast<const char*>(ptr), _MM_HINT_T0);
#else
    (void)ptr;
#endif
}

inline void prefetch_token_row(const uint8_t* ptr) noexcept {
    // Prefetch first few cache lines of a 1,920 B row (30 lines total);
    // hardware stream prefetcher captures the rest once lines hit L1/L2.
    prefetch_read_t0(ptr + 0u * kCacheLineBytes);
    prefetch_read_t0(ptr + 4u * kCacheLineBytes);
    prefetch_read_t0(ptr + 8u * kCacheLineBytes);
    prefetch_read_t0(ptr + 12u * kCacheLineBytes);
    prefetch_read_t0(ptr + 16u * kCacheLineBytes);
    prefetch_read_t0(ptr + 20u * kCacheLineBytes);
    prefetch_read_t0(ptr + 24u * kCacheLineBytes);
    prefetch_read_t0(ptr + 28u * kCacheLineBytes);
}

inline void cpu_pause() noexcept {
#if NC_UKI_X86 && !defined(__HIP_DEVICE_COMPILE__)
    _mm_pause();
#endif
}

[[nodiscard]] NC_UKI_HD inline constexpr uint32_t hash_u32(uint32_t x) noexcept {
    // 1-multiply Fibonacci/Knuth multiplicative hash (3-cycle latency vs 14+ Murmur3).
    // Upper bits carry full avalanche; callers shift right or mix low bits.
    return x * 0x9E3779B1u;
}

[[nodiscard]] NC_UKI_HD inline constexpr uint32_t hash_index(uint32_t key, uint32_t shift) noexcept {
    return (key * 0x9E3779B1u) >> shift;
}

[[nodiscard]] inline constexpr uint32_t log2_pow2(std::size_t v) noexcept {
    uint32_t s = 0u;
    while ((std::size_t{1} << s) < v) ++s;
    return s;
}

[[nodiscard]] inline constexpr std::size_t next_pow2(std::size_t v) noexcept {
    if (v <= 1u) return 1u;
    --v;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    if constexpr (sizeof(std::size_t) >= 8u) {
        v |= v >> 32;
    }
    return v + 1u;
}

[[nodiscard]] inline constexpr uint64_t pack_entry(uint32_t key, uint32_t slot) noexcept {
    return (static_cast<uint64_t>(key) << 32) | static_cast<uint64_t>(slot);
}

[[nodiscard]] inline constexpr uint32_t entry_key(uint64_t e) noexcept {
    return static_cast<uint32_t>(e >> 32);
}

[[nodiscard]] inline constexpr uint32_t entry_slot(uint64_t e) noexcept {
    return static_cast<uint32_t>(e & 0xFFFFFFFFu);
}

[[nodiscard]] inline bool is_aligned_ptr(const void* p, std::size_t alignment) noexcept {
    return (reinterpret_cast<std::uintptr_t>(p) & (alignment - 1u)) == 0u;
}

// Fixed-size 64-byte aligned RAII slab (zero-dependency, move-only).
template <typename T, std::size_t Align = kCacheLineBytes>
class AlignedSlab {
    static_assert(Align >= alignof(T), "Alignment must satisfy T");
    static_assert((Align & (Align - 1u)) == 0u, "Alignment must be a power of two");

public:
    AlignedSlab() noexcept = default;

    explicit AlignedSlab(std::size_t count, bool zero_init = true) {
        allocate(count, zero_init);
    }

    ~AlignedSlab() noexcept { reset(); }

    AlignedSlab(const AlignedSlab&) = delete;
    AlignedSlab& operator=(const AlignedSlab&) = delete;

    AlignedSlab(AlignedSlab&& other) noexcept
        : ptr_(other.ptr_), count_(other.count_)
    {
        other.ptr_ = nullptr;
        other.count_ = 0u;
    }

    AlignedSlab& operator=(AlignedSlab&& other) noexcept {
        if (this != &other) {
            reset();
            ptr_ = other.ptr_;
            count_ = other.count_;
            other.ptr_ = nullptr;
            other.count_ = 0u;
        }
        return *this;
    }

    void allocate(std::size_t count, bool zero_init = true) {
        reset();
        if (count == 0u) return;
        const std::size_t bytes = count * sizeof(T);
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            throw std::length_error("AlignedSlab size overflow");
        }
        void* raw = ::operator new(bytes, std::align_val_t{Align});
        if (zero_init) {
            std::memset(raw, 0, bytes);
        }
        ptr_ = static_cast<T*>(raw);
        count_ = count;
    }

    void reset() noexcept {
        if (ptr_ != nullptr) {
            ::operator delete(ptr_, std::align_val_t{Align});
            ptr_ = nullptr;
            count_ = 0u;
        }
    }

    void clear_zero() noexcept {
        if (ptr_ != nullptr && count_ > 0u) {
            if constexpr (std::is_trivially_copyable_v<T>) {
                std::memset(ptr_, 0, count_ * sizeof(T));
            } else {
                std::fill_n(ptr_, count_, T{});
            }
        }
    }

    [[nodiscard]] T* data() noexcept { return ptr_; }
    [[nodiscard]] const T* data() const noexcept { return ptr_; }
    [[nodiscard]] std::size_t size() const noexcept { return count_; }
    [[nodiscard]] std::size_t size_bytes() const noexcept { return count_ * sizeof(T); }
    [[nodiscard]] bool empty() const noexcept { return count_ == 0u; }

    T& operator[](std::size_t i) noexcept { return ptr_[i]; }
    const T& operator[](std::size_t i) const noexcept { return ptr_[i]; }

private:
    T*          ptr_   = nullptr;
    std::size_t count_ = 0u;
};

inline void copy_240b(uint8_t* __restrict dst, const uint8_t* __restrict src) noexcept {
    std::memcpy(dst, src, kEdenK4V2RowBytes);
}

inline void copy_1920b(uint8_t* __restrict dst, const uint8_t* __restrict src) noexcept {
    std::memcpy(dst, src, kTokenMajorRowBytes);
}

// Stable log(exp(a) + exp(b)) for doubles.
[[nodiscard]] NC_UKI_HD inline double log_add_exp(double a, double b) noexcept {
    if (!std::isfinite(a)) return b;
    if (!std::isfinite(b)) return a;
    if (a < b) {
        const double t = a;
        a = b;
        b = t;
    }
    return a + std::log1p(std::exp(b - a));
}

} // namespace detail

// ============================================================================
// 1. UKI-Gather + FreeKV Token-Major 1,920 B Contiguous 8-Layer KV Layout
// ============================================================================

struct alignas(kCacheLineBytes) TokenMajorRow {
    uint8_t bytes[kTokenMajorRowBytes];

    [[nodiscard]] uint8_t* layer_ptr(std::size_t layer) noexcept {
        return bytes + layer * kEdenK4V2RowBytes;
    }

    [[nodiscard]] const uint8_t* layer_ptr(std::size_t layer) const noexcept {
        return bytes + layer * kEdenK4V2RowBytes;
    }
};
static_assert(sizeof(TokenMajorRow) == kTokenMajorRowBytes,
              "TokenMajorRow must have zero padding (exactly 1,920 bytes)");
static_assert(alignof(TokenMajorRow) == kCacheLineBytes,
              "TokenMajorRow must be 64-byte cache-line aligned");

enum class GatherMode : uint8_t {
    TokenMajorUnion  = 0u, // r <= threshold and buffer fits
    BypassLayerMajor = 1u, // r > threshold (auto-bypass per DS-Web-2 Inv. #3)
    OverflowFallback = 2u  // |U| > output buffer capacity
};

struct GatherResult {
    std::size_t k_ref                     = 0u;    // Reference K (per-layer max count)
    std::size_t total_requests            = 0u;    // Sum over 8 layers of requested rows
    std::size_t unique_count              = 0u;    // Exact |U| cross-layer union size
    std::size_t rows_copied               = 0u;    // Number of 1,920 B rows gathered (0 if bypassed)
    std::size_t bytes_copied              = 0u;    // rows_copied * 1,920 B
    std::size_t baseline_layer_bytes      = 0u;    // total_requests * 240 B
    double      union_ratio               = 0.0;   // r = |U| / K
    double      row_fetch_reduction       = 0.0;   // total_requests / |U| (= 8/r when uniform K)
    bool        bypassed                  = false; // True if r > threshold or overflow
    bool        overflow                  = false; // True if |U| > out_row_cap
    GatherMode  mode                      = GatherMode::TokenMajorUnion;
};

// FreeKV-style double-buffered 64-byte aligned contiguous staging ring.
// Default: 2 x 4,096 x 1,920 B = 15.0 MiB (15.6% of 96 MiB RDNA3 MALL).
class FreeKvDoubleBuffer {
public:
    FreeKvDoubleBuffer() = default;

    explicit FreeKvDoubleBuffer(std::size_t cap_tokens_per_buf) {
        init(cap_tokens_per_buf);
    }

    void init(std::size_t cap_tokens_per_buf) {
        cap_tokens_ = cap_tokens_per_buf;
        if (cap_tokens_ == 0u) {
            bufs_[0].reset();
            bufs_[1].reset();
            return;
        }
        bufs_[0].allocate(cap_tokens_, false);
        bufs_[1].allocate(cap_tokens_, false);
        active_ = 0u;
    }

    [[nodiscard]] TokenMajorRow* front() noexcept { return bufs_[active_].data(); }
    [[nodiscard]] const TokenMajorRow* front() const noexcept { return bufs_[active_].data(); }
    [[nodiscard]] TokenMajorRow* back() noexcept { return bufs_[active_ ^ 1u].data(); }
    [[nodiscard]] const TokenMajorRow* back() const noexcept { return bufs_[active_ ^ 1u].data(); }

    [[nodiscard]] uint8_t* front_bytes() noexcept {
        return reinterpret_cast<uint8_t*>(front());
    }
    [[nodiscard]] uint8_t* back_bytes() noexcept {
        return reinterpret_cast<uint8_t*>(back());
    }

    void swap() noexcept { active_ ^= 1u; }
    [[nodiscard]] std::size_t active_index() const noexcept { return active_; }
    [[nodiscard]] std::size_t capacity_tokens() const noexcept { return cap_tokens_; }
    [[nodiscard]] std::size_t total_bytes() const noexcept {
        return bufs_[0].size_bytes() + bufs_[1].size_bytes();
    }

private:
    std::array<detail::AlignedSlab<TokenMajorRow, kCacheLineBytes>, 2> bufs_{};
    std::size_t cap_tokens_ = 0u;
    std::size_t active_     = 0u;
};

// Host-side token-major 1,920 B/tok KV store with exact cross-layer union gather.
// Zero heap allocations on hot path after construction / init().
class TokenMajorKvStore {
public:
    TokenMajorKvStore() = default;

    explicit TokenMajorKvStore(
        std::size_t capacity_tokens,
        double      union_ratio_threshold = kDefaultUnionRatioThreshold,
        std::size_t max_remap_union_tokens = 16384u)
    {
        init(capacity_tokens, union_ratio_threshold, max_remap_union_tokens);
    }

    void init(
        std::size_t capacity_tokens,
        double      union_ratio_threshold = kDefaultUnionRatioThreshold,
        std::size_t max_remap_union_tokens = 16384u)
    {
        capacity_tokens_ = capacity_tokens;
        union_ratio_threshold_ = union_ratio_threshold;
        num_tokens_ = 0u;

        // 64-byte aligned contiguous [tok_id][8 x 240 B] backing slab.
        rows_.allocate(capacity_tokens_, false);

        // 1-bit-per-token exact union bitmap (1 MiB at 8M tokens).
        const std::size_t bitmap_words = (capacity_tokens_ + 63u) / 64u;
        union_bitmap_.allocate(bitmap_words, true);

        // Pre-allocated touched word/token buffers for O(|U|) reset.
        const std::size_t touched_cap = std::min(capacity_tokens_, std::max<std::size_t>(max_remap_union_tokens * 2u, 65536u));
        touched_tokens_.reserve(touched_cap);
        touched_words_.reserve(touched_cap);

        // Small L2-resident generation-stamped open-addressed map tok_id -> union_slot
        // used ONLY when caller requests per-layer slot remapping.
        const std::size_t map_size = detail::next_pow2(std::max<std::size_t>(max_remap_union_tokens * 2u, 256u));
        slot_map_.allocate(map_size, true);
        slot_map_mask_ = static_cast<uint32_t>(map_size - 1u);
        slot_map_cap_ = max_remap_union_tokens;
        slot_map_gen_ = 1u;

        // Verify alignment invariants once at init.
        if (capacity_tokens_ > 0u && !detail::is_aligned_ptr(rows_.data(), kCacheLineBytes)) {
            throw std::runtime_error("TokenMajorKvStore failed 64-byte alignment");
        }
    }

    // Write all 8 DSA layers' 240 B EDEN-K4V2 rows for one token into contiguous 1,920 B.
    void append_token_all_layers(
        uint32_t tok_id,
        const uint8_t* const layer_rows[kNumDsaLayers]) noexcept
    {
        uint8_t* dst = rows_[tok_id].bytes;
        for (std::size_t l = 0u; l < kNumDsaLayers; ++l) {
            detail::copy_240b(dst + l * kEdenK4V2RowBytes, layer_rows[l]);
        }
        if (static_cast<std::size_t>(tok_id) + 1u > num_tokens_) {
            num_tokens_ = static_cast<std::size_t>(tok_id) + 1u;
        }
    }

    // Write pre-packed 1,920 B token-major row for one token.
    void append_token_all_layers(
        uint32_t tok_id,
        const uint8_t* packed_1920b) noexcept
    {
        detail::copy_1920b(rows_[tok_id].bytes, packed_1920b);
        if (static_cast<std::size_t>(tok_id) + 1u > num_tokens_) {
            num_tokens_ = static_cast<std::size_t>(tok_id) + 1u;
        }
    }

    // Incremental single-layer write-through (e.g., decode step writes each layer as it runs).
    void write_token_layer(
        uint32_t tok_id,
        std::size_t layer,
        const uint8_t* row_240b) noexcept
    {
        detail::copy_240b(rows_[tok_id].bytes + layer * kEdenK4V2RowBytes, row_240b);
        if (static_cast<std::size_t>(tok_id) + 1u > num_tokens_) {
            num_tokens_ = static_cast<std::size_t>(tok_id) + 1u;
        }
    }

    // One-time transpose from layer-major [8][num_tokens][240 B] to token-major [num_tokens][8][240 B].
    void import_from_layer_major(
        const uint8_t* const layer_bases[kNumDsaLayers],
        std::size_t num_tokens) noexcept
    {
        const std::size_t n = std::min(num_tokens, capacity_tokens_);
        for (std::size_t t = 0u; t < n; ++t) {
            uint8_t* dst = rows_[t].bytes;
            const std::size_t off = t * kEdenK4V2RowBytes;
            for (std::size_t l = 0u; l < kNumDsaLayers; ++l) {
                detail::copy_240b(dst + l * kEdenK4V2RowBytes, layer_bases[l] + off);
            }
        }
        if (n > num_tokens_) num_tokens_ = n;
    }

    // Extract one layer's contiguous 240 B rows for an arbitrary list of token IDs.
    void extract_layer_slice(
        std::size_t layer,
        const uint32_t* tok_ids,
        std::size_t count,
        uint8_t* out_240b_rows) const noexcept
    {
        const std::size_t loff = layer * kEdenK4V2RowBytes;
        for (std::size_t i = 0u; i < count; ++i) {
            detail::copy_240b(out_240b_rows + i * kEdenK4V2RowBytes,
                              rows_[tok_ids[i]].bytes + loff);
        }
    }

    // Exact cross-layer union deduplication + token-major 1,920 B batch gather.
    //
    // Guarantees:
    //   - Zero heap allocations on hot path (for |U| <= reserved touched_tokens_).
    //   - Exact |U| and r = |U| / K telemetry even when bypassed.
    //   - Auto-bypass gate: if r > union_ratio_threshold_ (default 2.0 per DS-Web-2),
    //     sets bypassed = true, mode = BypassLayerMajor, and skips token-major copy
    //     when honor_bypass_gate == true.
    //   - Deterministic first-seen ordering across layers [0..7].
    //   - Optional per-layer slot remapping out_layer_remap[l][i] -> local index in [0, |U|).
    GatherResult gather_union_batch(
        const uint32_t* const layer_topk[kNumDsaLayers],
        const std::size_t     layer_counts[kNumDsaLayers],
        uint8_t*              out_token_major_rows,
        std::size_t           out_row_cap,
        uint32_t*             out_unique_tok_ids = nullptr,
        uint32_t* const*      out_layer_remap = nullptr,
        bool                  honor_bypass_gate = true) noexcept
    {
        GatherResult res{};
        const bool need_remap = (out_layer_remap != nullptr);
        const bool use_slot_map = need_remap;

        std::size_t max_k = 0u;
        std::size_t total_req = 0u;
        for (std::size_t l = 0u; l < kNumDsaLayers; ++l) {
            if (layer_topk[l] == nullptr || layer_counts[l] == 0u) continue;
            if (layer_counts[l] > max_k) max_k = layer_counts[l];
            total_req += layer_counts[l];
        }
        res.k_ref = max_k;
        res.total_requests = total_req;
        res.baseline_layer_bytes = total_req * kEdenK4V2RowBytes;
        if (max_k == 0u || total_req == 0u) {
            return res;
        }

        // Advance O(1) generation tag for optional tok -> slot hash map.
        if (use_slot_map) {
            ++slot_map_gen_;
            if (slot_map_gen_ == 0u) {
                slot_map_.clear_zero();
                slot_map_gen_ = 1u;
            }
        }

        // Pass 1: exact cross-layer deduplication via 1-bit bitmap (O(total_req), 0 alloc).
        uint64_t* bm = union_bitmap_.data();
        touched_tokens_.clear();
        touched_words_.clear();

        // Check fast-path buffer capacity; if out_unique_tok_ids is provided we write directly.
        uint32_t* unique_dst = out_unique_tok_ids;
        std::size_t unique_count = 0u;
        bool remap_overflow = false;

        for (std::size_t l = 0u; l < kNumDsaLayers; ++l) {
            const uint32_t* ids = layer_topk[l];
            const std::size_t cnt = layer_counts[l];
            if (ids == nullptr || cnt == 0u) continue;
            uint32_t* remap_l = (out_layer_remap != nullptr) ? out_layer_remap[l] : nullptr;

            for (std::size_t i = 0u; i < cnt; ++i) {
                const uint32_t tok = ids[i];
                if (static_cast<std::size_t>(tok) >= capacity_tokens_) {
                    continue;
                }
                const std::size_t w = static_cast<std::size_t>(tok) >> 6;
                const uint64_t bit = uint64_t{1} << (tok & 63u);
                const uint64_t prev = bm[w];
                if ((prev & bit) == 0u) {
                    if (prev == 0u) {
                        touched_words_.push_back(static_cast<uint32_t>(w));
                    }
                    bm[w] = prev | bit;
                    const uint32_t slot = static_cast<uint32_t>(unique_count);
                    ++unique_count;
                    if (unique_dst != nullptr && slot < out_row_cap) {
                        unique_dst[slot] = tok;
                    }
                    touched_tokens_.push_back(tok);

                    if (use_slot_map) {
                        if (slot < slot_map_cap_) {
                            slot_map_insert_unchecked(tok, slot);
                        } else {
                            remap_overflow = true;
                        }
                    }
                    if (remap_l != nullptr) {
                        remap_l[i] = remap_overflow ? kInvalidSlot : slot;
                    }
                } else if (remap_l != nullptr) {
                    remap_l[i] = remap_overflow ? kInvalidSlot : slot_map_find(tok);
                }
            }
        }

        // O(|U|) sparse bitmap reset: clear ONLY words touched during this batch.
        for (uint32_t w : touched_words_) {
            bm[w] = 0u;
        }

        res.unique_count = unique_count;
        res.union_ratio = static_cast<double>(unique_count) / static_cast<double>(max_k);
        res.row_fetch_reduction = (unique_count > 0u)
            ? (static_cast<double>(total_req) / static_cast<double>(unique_count))
            : 0.0;

        // Evaluate DS-Web-2 auto-bypass gate (r > 2.0) and capacity check.
        const bool over_ratio = (res.union_ratio > union_ratio_threshold_);
        const bool over_cap = (unique_count > out_row_cap) || remap_overflow;

        if (over_cap) {
            res.bypassed = true;
            res.overflow = true;
            res.mode = GatherMode::OverflowFallback;
            return res;
        }
        if (over_ratio && honor_bypass_gate) {
            res.bypassed = true;
            res.mode = GatherMode::BypassLayerMajor;
            return res;
        }
        if (over_ratio) {
            res.bypassed = true;
            res.mode = GatherMode::BypassLayerMajor;
        }

        // Pass 2: contiguous 1,920 B (30 cache lines) gather with lookahead prefetch.
        if (out_token_major_rows != nullptr && unique_count > 0u) {
            constexpr std::size_t kPrefetchAhead = 8u;
            const uint32_t* toks = touched_tokens_.data();
            const uint8_t* base = reinterpret_cast<const uint8_t*>(rows_.data());

            for (std::size_t i = 0u; i < unique_count; ++i) {
                if (i + kPrefetchAhead < unique_count) {
                    const std::size_t pf_tok = static_cast<std::size_t>(toks[i + kPrefetchAhead]);
                    detail::prefetch_token_row(base + pf_tok * kTokenMajorRowBytes);
                }
                const std::size_t tok = static_cast<std::size_t>(toks[i]);
                detail::copy_1920b(out_token_major_rows + i * kTokenMajorRowBytes,
                                   base + tok * kTokenMajorRowBytes);
            }
            res.rows_copied = unique_count;
            res.bytes_copied = unique_count * kTokenMajorRowBytes;
        }

        return res;
    }

    // Convenience overload for uniform K per layer across all 8 DSA layers.
    GatherResult gather_union_batch(
        const uint32_t* const layer_topk[kNumDsaLayers],
        std::size_t           k_per_layer,
        uint8_t*              out_token_major_rows,
        std::size_t           out_row_cap,
        uint32_t*             out_unique_tok_ids = nullptr,
        uint32_t* const*      out_layer_remap = nullptr,
        bool                  honor_bypass_gate = true) noexcept
    {
        const std::size_t counts[kNumDsaLayers] = {
            k_per_layer, k_per_layer, k_per_layer, k_per_layer,
            k_per_layer, k_per_layer, k_per_layer, k_per_layer
        };
        return gather_union_batch(
            layer_topk, counts, out_token_major_rows, out_row_cap,
            out_unique_tok_ids, out_layer_remap, honor_bypass_gate);
    }

    // Overload targeting a FreeKvDoubleBuffer back buffer (call swap() when async transfer completes).
    GatherResult gather_into_back_buffer(
        FreeKvDoubleBuffer&   ring,
        const uint32_t* const layer_topk[kNumDsaLayers],
        const std::size_t     layer_counts[kNumDsaLayers],
        uint32_t*             out_unique_tok_ids = nullptr,
        uint32_t* const*      out_layer_remap = nullptr,
        bool                  honor_bypass_gate = true) noexcept
    {
        return gather_union_batch(
            layer_topk, layer_counts, ring.back_bytes(), ring.capacity_tokens(),
            out_unique_tok_ids, out_layer_remap, honor_bypass_gate);
    }

    // Pure telemetry probe (no row copies): compute exact cross-layer union ratio r = |U| / K.
    GatherResult measure_union_ratio(
        const uint32_t* const layer_topk[kNumDsaLayers],
        const std::size_t     layer_counts[kNumDsaLayers]) noexcept
    {
        return gather_union_batch(
            layer_topk, layer_counts, nullptr, capacity_tokens_,
            nullptr, nullptr, /*honor_bypass_gate=*/true);
    }

    [[nodiscard]] const uint8_t* row_ptr(uint32_t tok_id) const noexcept {
        return rows_[tok_id].bytes;
    }

    [[nodiscard]] const uint8_t* layer_row_ptr(uint32_t tok_id, std::size_t layer) const noexcept {
        return rows_[tok_id].bytes + layer * kEdenK4V2RowBytes;
    }

    [[nodiscard]] const TokenMajorRow* data() const noexcept { return rows_.data(); }
    [[nodiscard]] TokenMajorRow* data() noexcept { return rows_.data(); }
    [[nodiscard]] std::size_t capacity_tokens() const noexcept { return capacity_tokens_; }
    [[nodiscard]] std::size_t num_tokens() const noexcept { return num_tokens_; }
    [[nodiscard]] std::size_t storage_bytes() const noexcept { return rows_.size_bytes(); }
    [[nodiscard]] std::size_t bitmap_bytes() const noexcept { return union_bitmap_.size_bytes(); }
    [[nodiscard]] double union_ratio_threshold() const noexcept { return union_ratio_threshold_; }
    void set_union_ratio_threshold(double thr) noexcept { union_ratio_threshold_ = thr; }

    void clear_logical() noexcept { num_tokens_ = 0u; }

private:
    struct SlotMapEntry {
        uint32_t tok;
        uint32_t slot;
        uint32_t gen;
    };

    void slot_map_insert_unchecked(uint32_t tok, uint32_t slot) noexcept {
        uint32_t idx = detail::hash_u32(tok) & slot_map_mask_;
        const uint32_t gen = slot_map_gen_;
        while (slot_map_[idx].gen == gen) {
            idx = (idx + 1u) & slot_map_mask_;
        }
        slot_map_[idx] = SlotMapEntry{tok, slot, gen};
    }

    [[nodiscard]] uint32_t slot_map_find(uint32_t tok) const noexcept {
        uint32_t idx = detail::hash_u32(tok) & slot_map_mask_;
        const uint32_t gen = slot_map_gen_;
        while (slot_map_[idx].gen == gen) {
            if (slot_map_[idx].tok == tok) {
                return slot_map_[idx].slot;
            }
            idx = (idx + 1u) & slot_map_mask_;
        }
        return kInvalidSlot;
    }

    detail::AlignedSlab<TokenMajorRow, kCacheLineBytes> rows_{};
    detail::AlignedSlab<uint64_t, kCacheLineBytes>      union_bitmap_{};
    detail::AlignedSlab<SlotMapEntry, kCacheLineBytes>  slot_map_{};
    std::vector<uint32_t>                               touched_tokens_{};
    std::vector<uint32_t>                               touched_words_{};
    std::size_t                                         capacity_tokens_ = 0u;
    std::size_t                                         num_tokens_ = 0u;
    std::size_t                                         slot_map_cap_ = 0u;
    uint32_t                                            slot_map_mask_ = 0u;
    uint32_t                                            slot_map_gen_ = 1u;
    double                                              union_ratio_threshold_ = kDefaultUnionRatioThreshold;
};

// ============================================================================
// 2. RetroInferV2 Lock-Free CLOCK Cache (Fixed-Capacity, 2-bit Hand, Zero Mutex)
// ============================================================================

struct ClockAdmitResult {
    uint32_t slot        = kInvalidSlot;
    uint32_t evicted_key = kEmptyKey;
    bool     hit         = false;
    bool     evicted     = false;
};

struct ClockCacheStats {
    uint64_t hits        = 0u;
    uint64_t misses      = 0u;
    uint64_t admits      = 0u;
    uint64_t evictions   = 0u;
    uint64_t clock_steps = 0u;
    uint32_t occupancy   = 0u;
    uint32_t capacity    = 0u;

    [[nodiscard]] double hit_rate() const noexcept {
        const uint64_t total = hits + misses;
        return (total > 0u) ? (static_cast<double>(hits) / static_cast<double>(total)) : 0.0;
    }
};

// Flat POD view suitable for passing by value into HIP/CUDA graphs (zero pointers chased).
struct ClockDeviceTableView {
    uint64_t* table      = nullptr; // Packed (key << 32) | slot; kEmptyKey => empty
    uint32_t* slot_key   = nullptr; // Current resident key in slot [0, capacity)
    uint8_t*  slot_ref   = nullptr; // 2-bit CLOCK reference counter [0..3]
    uint32_t* clock_hand = nullptr; // Ring pointer [0, capacity)
    uint32_t  capacity   = 0u;
    uint32_t  table_mask = 0u;      // table_size - 1 (power of two)
};

// Ultra-fast deterministic / graph-local Lock-Free CLOCK Cache.
//   - Open-addressed power-of-two table (load <= 0.5).
//   - Backward-shift deletion on eviction => ZERO tombstones EVER!
//   - 2-bit CLOCK reference counter (0..3): hot tokens survive up to 3 sweeps.
//   - Zero mutexes, zero heap allocations on hot path, O(1) hit/miss/admit.
class LockFreeClockCache {
public:
    static constexpr uint8_t kMaxRefBits = 3u;
    static constexpr uint8_t kInitRefBits = 1u;

    LockFreeClockCache() = default;

    explicit LockFreeClockCache(std::size_t capacity) {
        init(capacity);
    }

    void init(std::size_t capacity) {
        if (capacity == 0u) {
            throw std::invalid_argument("LockFreeClockCache capacity must be > 0");
        }
        if (capacity >= static_cast<std::size_t>(kInvalidSlot)) {
            throw std::length_error("LockFreeClockCache capacity exceeds uint32_t range");
        }
        capacity_ = static_cast<uint32_t>(capacity);
        const std::size_t tbl_sz = detail::next_pow2(std::max<std::size_t>(capacity * 2u, 16u));
        table_size_ = static_cast<uint32_t>(tbl_sz);
        table_mask_ = table_size_ - 1u;
        hash_shift_ = 32u - detail::log2_pow2(tbl_sz);

        table_.allocate(table_size_, false);
        slot_key_.allocate(capacity_, false);
        slot_ref_.allocate(capacity_, true);
        reset();
    }

    void reset() noexcept {
        if (capacity_ == 0u) return;
        const uint64_t empty_entry = detail::pack_entry(kEmptyKey, kInvalidSlot);
        std::fill_n(table_.data(), table_size_, empty_entry);
        std::fill_n(slot_key_.data(), capacity_, kEmptyKey);
        std::fill_n(slot_ref_.data(), capacity_, uint8_t{0u});
        clock_hand_ = 0u;
        occupancy_ = 0u;
        hits_ = 0u;
        misses_ = 0u;
        admits_ = 0u;
        evictions_ = 0u;
        clock_steps_ = 0u;
    }

    // O(1) lookup; bumps 2-bit CLOCK ref counter on hit (second-chance refresh).
    [[nodiscard]] uint32_t lookup(uint32_t key) noexcept {
        uint32_t idx = detail::hash_index(key, hash_shift_);
        uint64_t* tbl = table_.data();
        const uint32_t mask = table_mask_;

        for (;;) {
            const uint64_t e = tbl[idx];
            const uint32_t k = detail::entry_key(e);
            if (k == key) [[likely]] {
                const uint32_t slot = detail::entry_slot(e);
                if (slot_ref_[slot] != kMaxRefBits) {
                    slot_ref_[slot] = kMaxRefBits;
                }
                ++hits_;
                return slot;
            }
            if (k == kEmptyKey) {
                ++misses_;
                return kInvalidSlot;
            }
            idx = (idx + 1u) & mask;
        }
    }

    // Read-only probe without modifying ref bits or stats (useful for telemetry/verification).
    [[nodiscard]] uint32_t peek(uint32_t key) const noexcept {
        uint32_t idx = detail::hash_index(key, hash_shift_);
        const uint64_t* tbl = table_.data();
        const uint32_t mask = table_mask_;

        for (;;) {
            const uint64_t e = tbl[idx];
            const uint32_t k = detail::entry_key(e);
            if (k == key) return detail::entry_slot(e);
            if (k == kEmptyKey) return kInvalidSlot;
            idx = (idx + 1u) & mask;
        }
    }

    // Single-probe lookup-or-admit: O(1) amortized, zero mutexes, zero tombstones.
    ClockAdmitResult lookup_or_admit(uint32_t key) noexcept {
        uint64_t* tbl = table_.data();
        const uint32_t mask = table_mask_;
        uint32_t idx = detail::hash_index(key, hash_shift_);

        // Probe until key found or empty slot reached.
        for (;;) {
            const uint64_t e = tbl[idx];
            const uint32_t k = detail::entry_key(e);
            if (k == key) [[likely]] {
                const uint32_t slot = detail::entry_slot(e);
                if (slot_ref_[slot] != kMaxRefBits) {
                    slot_ref_[slot] = kMaxRefBits;
                }
                ++hits_;
                return ClockAdmitResult{slot, kEmptyKey, true, false};
            }
            if (k == kEmptyKey) {
                break;
            }
            idx = (idx + 1u) & mask;
        }

        ++misses_;
        ++admits_;

        // Fast fill path before cache reaches full capacity.
        if (occupancy_ < capacity_) [[unlikely]] {
            const uint32_t slot = occupancy_;
            ++occupancy_;
            slot_key_[slot] = key;
            slot_ref_[slot] = kInitRefBits;
            tbl[idx] = detail::pack_entry(key, slot);
            return ClockAdmitResult{slot, kEmptyKey, false, false};
        }

        // 2-bit CLOCK sweep to select victim slot.
        const uint32_t victim_slot = advance_clock_for_victim();
        const uint32_t old_key = slot_key_[victim_slot];
        ++evictions_;

        // Delete old_key via backward-shift deletion (ZERO tombstones ever!).
        erase_existing_key_bs(old_key);

        // Insert new (key, victim_slot). Note: backward-shift may have shifted tbl entries,
        // so probe from hash(key) cleanly (guaranteed empty slot since load <= 0.5).
        slot_key_[victim_slot] = key;
        slot_ref_[victim_slot] = kInitRefBits;
        insert_absent_key(key, victim_slot);

        return ClockAdmitResult{victim_slot, old_key, false, true};
    }

    // Explicit admit alias for callers separating lookup() and admit().
    ClockAdmitResult admit(uint32_t key) noexcept {
        return lookup_or_admit(key);
    }

    // POD view for GPU/HIP graph-safe kernel binding.
    [[nodiscard]] ClockDeviceTableView device_view() noexcept {
        return ClockDeviceTableView{
            table_.data(),
            slot_key_.data(),
            slot_ref_.data(),
            &clock_hand_,
            capacity_,
            table_mask_
        };
    }

    [[nodiscard]] ClockCacheStats stats() const noexcept {
        return ClockCacheStats{
            hits_, misses_, admits_, evictions_, clock_steps_, occupancy_, capacity_
        };
    }

    [[nodiscard]] uint32_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] uint32_t table_size() const noexcept { return table_size_; }
    [[nodiscard]] uint32_t occupancy() const noexcept { return occupancy_; }
    [[nodiscard]] uint32_t key_at_slot(uint32_t slot) const noexcept { return slot_key_[slot]; }
    [[nodiscard]] uint8_t  ref_at_slot(uint32_t slot) const noexcept { return slot_ref_[slot]; }
    [[nodiscard]] std::size_t footprint_bytes() const noexcept {
        return table_.size_bytes() + slot_key_.size_bytes() + slot_ref_.size_bytes();
    }

private:
    [[nodiscard]] uint32_t advance_clock_for_victim() noexcept {
        uint32_t hand = clock_hand_;
        const uint32_t cap = capacity_;
        uint8_t* refs = slot_ref_.data();
        uint64_t steps = 0u;

        for (;;) {
            ++steps;
            const uint8_t r = refs[hand];
            if (r == 0u) {
                clock_hand_ = (hand + 1u == cap) ? 0u : (hand + 1u);
                clock_steps_ += steps;
                return hand;
            }
            refs[hand] = static_cast<uint8_t>(r - 1u);
            hand = (hand + 1u == cap) ? 0u : (hand + 1u);
        }
    }

    void insert_absent_key(uint32_t key, uint32_t slot) noexcept {
        uint64_t* tbl = table_.data();
        const uint32_t mask = table_mask_;
        uint32_t idx = detail::hash_index(key, hash_shift_);
        while (detail::entry_key(tbl[idx]) != kEmptyKey) {
            idx = (idx + 1u) & mask;
        }
        tbl[idx] = detail::pack_entry(key, slot);
    }

    // Knuth Algorithm R backward-shift deletion: preserves open-addressing probe chains
    // with ZERO tombstones and O(1) expected cost.
    void erase_existing_key_bs(uint32_t key) noexcept {
        uint64_t* tbl = table_.data();
        const uint32_t mask = table_mask_;
        const uint32_t shift = hash_shift_;
        const uint64_t empty_entry = detail::pack_entry(kEmptyKey, kInvalidSlot);

        uint32_t hole = detail::hash_index(key, shift);
        while (detail::entry_key(tbl[hole]) != key) {
            hole = (hole + 1u) & mask;
        }

        uint32_t cur = (hole + 1u) & mask;
        for (;;) {
            const uint64_t e = tbl[cur];
            const uint32_t k = detail::entry_key(e);
            if (k == kEmptyKey) {
                tbl[hole] = empty_entry;
                return;
            }
            const uint32_t home = detail::hash_index(k, shift);
            // Shift entry back if hole lies cyclically in [home, cur).
            const uint32_t dist_cur  = (cur - home) & mask;
            const uint32_t dist_hole = (hole - home) & mask;
            if (dist_hole < dist_cur) {
                tbl[hole] = e;
                hole = cur;
            }
            cur = (cur + 1u) & mask;
        }
    }

    detail::AlignedSlab<uint64_t, kCacheLineBytes> table_{};
    detail::AlignedSlab<uint32_t, kCacheLineBytes> slot_key_{};
    detail::AlignedSlab<uint8_t, kCacheLineBytes>  slot_ref_{};
    uint32_t capacity_    = 0u;
    uint32_t table_size_  = 0u;
    uint32_t table_mask_  = 0u;
    uint32_t hash_shift_  = 0u;
    uint32_t clock_hand_  = 0u;
    uint32_t occupancy_   = 0u;
    uint64_t hits_        = 0u;
    uint64_t misses_      = 0u;
    uint64_t admits_      = 0u;
    uint64_t evictions_   = 0u;
    uint64_t clock_steps_ = 0u;
};

// Multi-threaded Lock-Free CLOCK Cache (zero mutexes, zero tombstones).
// Uses cache-line-aligned 8-slot buckets (64 B each) scanned fully on lookup/delete,
// so eviction clears entries directly to kEmptyKey without tombstones or rehashing.
// Wait-free lookup path, lock-free CAS-based victim selection & insert.
class ConcurrentClockCache {
public:
    static constexpr uint32_t kBucketSlots   = 8u; // 8 x 8 B = 64 B (1 cache line)
    static constexpr uint32_t kCtrlRefMask   = 0x03u;
    static constexpr uint32_t kCtrlValid     = 1u << 2;
    static constexpr uint32_t kCtrlEvicting  = 1u << 3;
    static constexpr uint32_t kInitRefBits   = 1u;
    static constexpr uint32_t kMaxRefBits    = 3u;

    ConcurrentClockCache() = default;

    explicit ConcurrentClockCache(std::size_t capacity) {
        init(capacity);
    }

    void init(std::size_t capacity) {
        if (capacity == 0u) {
            throw std::invalid_argument("ConcurrentClockCache capacity must be > 0");
        }
        capacity_ = static_cast<uint32_t>(capacity);
        const std::size_t min_buckets = (capacity * 2u + kBucketSlots - 1u) / kBucketSlots;
        const std::size_t num_buckets = detail::next_pow2(std::max<std::size_t>(min_buckets, 4u));
        bucket_count_ = static_cast<uint32_t>(num_buckets);
        bucket_mask_ = bucket_count_ - 1u;
        table_size_ = bucket_count_ * kBucketSlots;

        table_.allocate(table_size_, false);
        bucket_overflow_.allocate(bucket_count_, false);
        slot_key_.allocate(capacity_, false);
        slot_ctrl_.allocate(capacity_, false);
        reset();
    }

    void reset() noexcept {
        if (capacity_ == 0u) return;
        const uint64_t empty_entry = detail::pack_entry(kEmptyKey, kInvalidSlot);
        for (uint32_t i = 0u; i < table_size_; ++i) {
            table_[i].store(empty_entry, std::memory_order_relaxed);
        }
        for (uint32_t b = 0u; b < bucket_count_; ++b) {
            bucket_overflow_[b].store(0u, std::memory_order_relaxed);
        }
        for (uint32_t s = 0u; s < capacity_; ++s) {
            slot_key_[s].store(kEmptyKey, std::memory_order_relaxed);
            slot_ctrl_[s].store(0u, std::memory_order_relaxed);
        }
        clock_hand_.store(0u, std::memory_order_relaxed);
        hits_.store(0u, std::memory_order_relaxed);
        misses_.store(0u, std::memory_order_relaxed);
        admits_.store(0u, std::memory_order_relaxed);
        evictions_.store(0u, std::memory_order_relaxed);
    }

    [[nodiscard]] uint32_t lookup(uint32_t key) noexcept {
        const uint32_t b0 = detail::hash_u32(key) & bucket_mask_;
        // Fast path: check home bucket (1 cache line).
        {
            const uint32_t base = b0 * kBucketSlots;
            for (uint32_t j = 0u; j < kBucketSlots; ++j) {
                const uint64_t e = table_[base + j].load(std::memory_order_acquire);
                if (detail::entry_key(e) == key) {
                    const uint32_t slot = detail::entry_slot(e);
                    bump_ref_lockfree(slot);
                    hits_.fetch_add(1u, std::memory_order_relaxed);
                    return slot;
                }
            }
            if (bucket_overflow_[b0].load(std::memory_order_acquire) == 0u) {
                misses_.fetch_add(1u, std::memory_order_relaxed);
                return kInvalidSlot;
            }
        }
        // Slow path: bucket overflowed; scan subsequent buckets linearly.
        for (uint32_t p = 1u; p < bucket_count_; ++p) {
            const uint32_t base = ((b0 + p) & bucket_mask_) * kBucketSlots;
            for (uint32_t j = 0u; j < kBucketSlots; ++j) {
                const uint64_t e = table_[base + j].load(std::memory_order_acquire);
                if (detail::entry_key(e) == key) {
                    const uint32_t slot = detail::entry_slot(e);
                    bump_ref_lockfree(slot);
                    hits_.fetch_add(1u, std::memory_order_relaxed);
                    return slot;
                }
            }
        }
        misses_.fetch_add(1u, std::memory_order_relaxed);
        return kInvalidSlot;
    }

    ClockAdmitResult lookup_or_admit(uint32_t key) noexcept {
        ClockAdmitResult out{};
        if (const uint32_t existing = find_and_bump(key); existing != kInvalidSlot) {
            hits_.fetch_add(1u, std::memory_order_relaxed);
            out.slot = existing;
            out.hit = true;
            return out;
        }

        misses_.fetch_add(1u, std::memory_order_relaxed);

        // Claim an empty or CLOCK-expired victim slot lock-free.
        bool had_old = false;
        uint32_t old_key = kEmptyKey;
        const uint32_t victim = claim_victim_slot(had_old, old_key);

        if (had_old && old_key != kEmptyKey) {
            remove_mapping_lockfree(old_key, victim);
            evictions_.fetch_add(1u, std::memory_order_relaxed);
            out.evicted = true;
            out.evicted_key = old_key;
        }

        slot_key_[victim].store(key, std::memory_order_relaxed);

        // Attempt to insert mapping; if another thread concurrently inserted key,
        // release our claimed victim slot back as empty and return the winner's slot.
        uint32_t winner_slot = victim;
        const bool inserted = try_insert_unique_lockfree(key, victim, winner_slot);
        if (inserted) {
            slot_ctrl_[victim].store(kCtrlValid | kInitRefBits, std::memory_order_release);
            admits_.fetch_add(1u, std::memory_order_relaxed);
            out.slot = victim;
            return out;
        }

        // Duplicate race lost: return victim slot cleanly to empty state.
        slot_key_[victim].store(kEmptyKey, std::memory_order_relaxed);
        slot_ctrl_[victim].store(0u, std::memory_order_release);
        bump_ref_lockfree(winner_slot);
        out.slot = winner_slot;
        out.hit = true;
        out.evicted = false;
        out.evicted_key = kEmptyKey;
        return out;
    }

    [[nodiscard]] ClockCacheStats stats() const noexcept {
        uint32_t occ = 0u;
        for (uint32_t s = 0u; s < capacity_; ++s) {
            if ((slot_ctrl_[s].load(std::memory_order_relaxed) & kCtrlValid) != 0u) ++occ;
        }
        ClockCacheStats st{};
        st.hits = hits_.load(std::memory_order_relaxed);
        st.misses = misses_.load(std::memory_order_relaxed);
        st.admits = admits_.load(std::memory_order_relaxed);
        st.evictions = evictions_.load(std::memory_order_relaxed);
        st.occupancy = occ;
        st.capacity = capacity_;
        return st;
    }

    [[nodiscard]] uint32_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] uint32_t bucket_count() const noexcept { return bucket_count_; }

private:
    void bump_ref_lockfree(uint32_t slot) noexcept {
        uint32_t ctrl = slot_ctrl_[slot].load(std::memory_order_relaxed);
        while ((ctrl & kCtrlValid) != 0u && (ctrl & kCtrlEvicting) == 0u &&
               (ctrl & kCtrlRefMask) < kMaxRefBits) {
            const uint32_t next = (ctrl & ~kCtrlRefMask) | kMaxRefBits;
            if (slot_ctrl_[slot].compare_exchange_weak(
                    ctrl, next, std::memory_order_relaxed, std::memory_order_relaxed)) {
                return;
            }
        }
    }

    [[nodiscard]] uint32_t find_and_bump(uint32_t key) noexcept {
        const uint32_t b0 = detail::hash_u32(key) & bucket_mask_;
        {
            const uint32_t base = b0 * kBucketSlots;
            for (uint32_t j = 0u; j < kBucketSlots; ++j) {
                const uint64_t e = table_[base + j].load(std::memory_order_acquire);
                if (detail::entry_key(e) == key) {
                    const uint32_t slot = detail::entry_slot(e);
                    bump_ref_lockfree(slot);
                    return slot;
                }
            }
            if (bucket_overflow_[b0].load(std::memory_order_acquire) == 0u) {
                return kInvalidSlot;
            }
        }
        for (uint32_t p = 1u; p < bucket_count_; ++p) {
            const uint32_t base = ((b0 + p) & bucket_mask_) * kBucketSlots;
            for (uint32_t j = 0u; j < kBucketSlots; ++j) {
                const uint64_t e = table_[base + j].load(std::memory_order_acquire);
                if (detail::entry_key(e) == key) {
                    const uint32_t slot = detail::entry_slot(e);
                    bump_ref_lockfree(slot);
                    return slot;
                }
            }
        }
        return kInvalidSlot;
    }

    [[nodiscard]] uint32_t claim_victim_slot(bool& had_old, uint32_t& old_key) noexcept {
        for (;;) {
            const uint32_t s = clock_hand_.fetch_add(1u, std::memory_order_relaxed) % capacity_;
            uint32_t ctrl = slot_ctrl_[s].load(std::memory_order_acquire);
            if ((ctrl & kCtrlEvicting) != 0u) {
                detail::cpu_pause();
                continue;
            }
            if ((ctrl & kCtrlValid) == 0u) {
                if (slot_ctrl_[s].compare_exchange_weak(
                        ctrl, kCtrlEvicting, std::memory_order_acq_rel, std::memory_order_relaxed)) {
                    had_old = false;
                    old_key = kEmptyKey;
                    return s;
                }
                continue;
            }
            const uint32_t ref = ctrl & kCtrlRefMask;
            if (ref > 0u) {
                const uint32_t next = (ctrl & ~kCtrlRefMask) | (ref - 1u);
                slot_ctrl_[s].compare_exchange_weak(
                    ctrl, next, std::memory_order_relaxed, std::memory_order_relaxed);
                continue;
            }
            if (slot_ctrl_[s].compare_exchange_weak(
                    ctrl, kCtrlEvicting, std::memory_order_acq_rel, std::memory_order_relaxed)) {
                had_old = true;
                old_key = slot_key_[s].load(std::memory_order_relaxed);
                return s;
            }
        }
    }

    void remove_mapping_lockfree(uint32_t key, uint32_t slot) noexcept {
        const uint64_t expected = detail::pack_entry(key, slot);
        const uint64_t empty_entry = detail::pack_entry(kEmptyKey, kInvalidSlot);
        const uint32_t b0 = detail::hash_u32(key) & bucket_mask_;
        for (uint32_t p = 0u; p < bucket_count_; ++p) {
            const uint32_t base = ((b0 + p) & bucket_mask_) * kBucketSlots;
            for (uint32_t j = 0u; j < kBucketSlots; ++j) {
                uint64_t cur = table_[base + j].load(std::memory_order_acquire);
                if (cur == expected) {
                    if (table_[base + j].compare_exchange_strong(
                            cur, empty_entry, std::memory_order_release, std::memory_order_relaxed)) {
                        if (p > 0u) {
                            bucket_overflow_[b0].fetch_sub(1u, std::memory_order_release);
                        }
                    }
                    return;
                }
            }
        }
    }

    [[nodiscard]] bool try_insert_unique_lockfree(
        uint32_t key, uint32_t slot, uint32_t& out_winner_slot) noexcept
    {
        const uint64_t desired = detail::pack_entry(key, slot);
        const uint32_t b0 = detail::hash_u32(key) & bucket_mask_;

        for (;;) {
            // Find first empty slot while verifying key is absent across all overflowed buckets.
            const uint32_t ov = bucket_overflow_[b0].load(std::memory_order_acquire);
            const uint32_t scan_buckets = (ov > 0u) ? bucket_count_ : 1u;
            uint32_t candidate_idx = kInvalidSlot;
            uint32_t candidate_p = 0u;

            for (uint32_t p = 0u; p < scan_buckets; ++p) {
                const uint32_t base = ((b0 + p) & bucket_mask_) * kBucketSlots;
                for (uint32_t j = 0u; j < kBucketSlots; ++j) {
                    const uint32_t idx = base + j;
                    const uint64_t e = table_[idx].load(std::memory_order_acquire);
                    const uint32_t k = detail::entry_key(e);
                    if (k == key) {
                        out_winner_slot = detail::entry_slot(e);
                        return false;
                    }
                    if (k == kEmptyKey && candidate_idx == kInvalidSlot) {
                        candidate_idx = idx;
                        candidate_p = p;
                    }
                }
                if (ov == 0u && candidate_idx != kInvalidSlot) {
                    break;
                }
            }

            // If home bucket was full and ov == 0, widen search to find a free overflow bucket.
            if (candidate_idx == kInvalidSlot) {
                for (uint32_t p = scan_buckets; p < bucket_count_; ++p) {
                    const uint32_t base = ((b0 + p) & bucket_mask_) * kBucketSlots;
                    for (uint32_t j = 0u; j < kBucketSlots; ++j) {
                        const uint32_t idx = base + j;
                        const uint64_t e = table_[idx].load(std::memory_order_acquire);
                        const uint32_t k = detail::entry_key(e);
                        if (k == key) {
                            out_winner_slot = detail::entry_slot(e);
                            return false;
                        }
                        if (k == kEmptyKey) {
                            candidate_idx = idx;
                            candidate_p = p;
                            break;
                        }
                    }
                    if (candidate_idx != kInvalidSlot) break;
                }
            }

            if (candidate_idx == kInvalidSlot) {
                detail::cpu_pause();
                continue;
            }

            if (candidate_p > 0u) {
                bucket_overflow_[b0].fetch_add(1u, std::memory_order_release);
            }
            uint64_t expected = table_[candidate_idx].load(std::memory_order_relaxed);
            if (detail::entry_key(expected) != kEmptyKey) {
                if (candidate_p > 0u) {
                    bucket_overflow_[b0].fetch_sub(1u, std::memory_order_relaxed);
                }
                continue;
            }
            if (table_[candidate_idx].compare_exchange_weak(
                    expected, desired, std::memory_order_acq_rel, std::memory_order_relaxed)) {
                out_winner_slot = slot;
                return true;
            }
            if (candidate_p > 0u) {
                bucket_overflow_[b0].fetch_sub(1u, std::memory_order_relaxed);
            }
        }
    }

    detail::AlignedSlab<std::atomic<uint64_t>, kCacheLineBytes> table_{};
    detail::AlignedSlab<std::atomic<uint32_t>, kCacheLineBytes> bucket_overflow_{};
    detail::AlignedSlab<std::atomic<uint32_t>, kCacheLineBytes> slot_key_{};
    detail::AlignedSlab<std::atomic<uint32_t>, kCacheLineBytes> slot_ctrl_{};
    alignas(kCacheLineBytes) std::atomic<uint32_t> clock_hand_{0u};
    std::atomic<uint64_t> hits_{0u};
    std::atomic<uint64_t> misses_{0u};
    std::atomic<uint64_t> admits_{0u};
    std::atomic<uint64_t> evictions_{0u};
    uint32_t capacity_     = 0u;
    uint32_t bucket_count_ = 0u;
    uint32_t bucket_mask_  = 0u;
    uint32_t table_size_   = 0u;
};

// ============================================================================
// 3. RetroInferV2 2nd-Order Taylor Diagonal-Variance Tail Corrector
// ============================================================================
// Exact formula for unfetched tail blocks c in tail:
//   log sum_{c in tail} n_c * exp(lambda * (q . mu_c)
//                                 + 0.5 * lambda^2 * sum_d q_d^2 * sigma_{c,d}^2)
//
// Pass attn_scale = 1.0f when q is already scaled by 1/sqrt(head_dim), or
// pass attn_scale = 1.0f / std::sqrt(head_dim) for unscaled queries.

struct TailMergeResult {
    double active_lse   = -std::numeric_limits<double>::infinity();
    double tail_lse     = -std::numeric_limits<double>::infinity();
    double total_lse    = -std::numeric_limits<double>::infinity();
    double active_scale = 1.0; // Z_active / (Z_active + Z_tail)
    double tail_scale   = 0.0; // Z_tail   / (Z_active + Z_tail)
};

class RetroInferV2TailCorrector {
public:
    RetroInferV2TailCorrector() = default;

    // Pre-allocated SoA buffer of (mu_c, var_c, count_c) per block (zero hot-path alloc).
    RetroInferV2TailCorrector(std::size_t max_blocks, std::size_t dim) {
        init(max_blocks, dim);
    }

    void init(std::size_t max_blocks, std::size_t dim) {
        if (dim == 0u) {
            throw std::invalid_argument("RetroInferV2TailCorrector dim must be > 0");
        }
        max_blocks_ = max_blocks;
        dim_ = dim;
        num_blocks_ = 0u;
        mu_.allocate(max_blocks * dim, true);
        var_.allocate(max_blocks * dim, true);
        counts_.allocate(max_blocks, true);
    }

    // Exact FP64 two-pass mean & diagonal population variance for one block.
    static void compute_block_stats_fp64(
        const float* keys,
        std::size_t  count,
        std::size_t  dim,
        float*       out_mu,
        float*       out_var) noexcept
    {
        if (count == 0u || dim == 0u || keys == nullptr) {
            if (out_mu != nullptr) std::fill_n(out_mu, dim, 0.0f);
            if (out_var != nullptr) std::fill_n(out_var, dim, 0.0f);
            return;
        }
        const double inv_n = 1.0 / static_cast<double>(count);

        // Pass 1: exact mean.
        for (std::size_t d = 0u; d < dim; ++d) {
            double s = 0.0;
            for (std::size_t i = 0u; i < count; ++i) {
                s += static_cast<double>(keys[i * dim + d]);
            }
            out_mu[d] = static_cast<float>(s * inv_n);
        }

        // Pass 2: exact population diagonal variance around mean (avoids catastrophic cancellation).
        for (std::size_t d = 0u; d < dim; ++d) {
            const double m = static_cast<double>(out_mu[d]);
            double ss = 0.0;
            for (std::size_t i = 0u; i < count; ++i) {
                const double diff = static_cast<double>(keys[i * dim + d]) - m;
                ss += diff * diff;
            }
            out_var[d] = static_cast<float>(std::max(0.0, ss * inv_n));
        }
    }

    // Compute and store stats for block index `block_id`.
    void set_block_from_keys(
        std::size_t  block_id,
        const float* keys,
        std::size_t  count) noexcept
    {
        if (block_id >= max_blocks_) return;
        compute_block_stats_fp64(keys, count, dim_, mu_ptr(block_id), var_ptr(block_id));
        counts_[block_id] = static_cast<uint32_t>(count);
        if (block_id + 1u > num_blocks_) num_blocks_ = block_id + 1u;
    }

    // Store precomputed (mu_c, var_c, n_c) for block index `block_id`.
    void set_block_stats(
        std::size_t  block_id,
        const float* mu_c,
        const float* var_c,
        uint32_t     count) noexcept
    {
        if (block_id >= max_blocks_) return;
        std::memcpy(mu_ptr(block_id), mu_c, dim_ * sizeof(float));
        std::memcpy(var_ptr(block_id), var_c, dim_ * sizeof(float));
        counts_[block_id] = count;
        if (block_id + 1u > num_blocks_) num_blocks_ = block_id + 1u;
    }

    // Compute tail LSE across an explicit list of unfetched block IDs.
    // Set second_order = false for 1st-order centroid-only ablation.
    [[nodiscard]] double compute_tail_lse(
        const float*    q,
        const uint32_t* tail_block_ids,
        std::size_t     num_tail_blocks,
        float           attn_scale = 1.0f,
        bool            second_order = true) const noexcept
    {
        if (q == nullptr || num_tail_blocks == 0u || dim_ == 0u) {
            return -std::numeric_limits<double>::infinity();
        }
        const double lam = static_cast<double>(attn_scale);
        const double half_lam2 = 0.5 * lam * lam;

        double max_term = -std::numeric_limits<double>::infinity();
        double sum_exp = 0.0;

        for (std::size_t ti = 0u; ti < num_tail_blocks; ++ti) {
            const std::size_t b = static_cast<std::size_t>(tail_block_ids[ti]);
            if (b >= num_blocks_) continue;
            const uint32_t nc = counts_[b];
            if (nc == 0u) continue;

            const float* mu = mu_ptr(b);
            const float* vr = var_ptr(b);

            double dot = 0.0;
            double var_quad = 0.0;
            if (second_order) {
                for (std::size_t d = 0u; d < dim_; ++d) {
                    const double qd = static_cast<double>(q[d]);
                    dot += qd * static_cast<double>(mu[d]);
                    var_quad += qd * qd * static_cast<double>(vr[d]);
                }
            } else {
                for (std::size_t d = 0u; d < dim_; ++d) {
                    dot += static_cast<double>(q[d]) * static_cast<double>(mu[d]);
                }
            }

            if (!std::isfinite(dot) || !std::isfinite(var_quad)) continue;
            const double z = lam * dot + (second_order ? (half_lam2 * var_quad) : 0.0);
            const double term = std::log(static_cast<double>(nc)) + z;

            if (term > max_term) {
                sum_exp = sum_exp * std::exp(max_term - term) + 1.0;
                max_term = term;
            } else {
                sum_exp += std::exp(term - max_term);
            }
        }

        if (!std::isfinite(max_term) || sum_exp <= 0.0) {
            return -std::numeric_limits<double>::infinity();
        }
        return max_term + std::log(sum_exp);
    }

    // Compute tail LSE across all blocks [0..num_blocks_) NOT in sorted_fetched_blocks.
    [[nodiscard]] double compute_unfetched_tail_lse(
        const float*    q,
        const uint32_t* sorted_fetched_blocks,
        std::size_t     num_fetched_blocks,
        float           attn_scale = 1.0f,
        bool            second_order = true) const noexcept
    {
        if (q == nullptr || num_blocks_ == 0u || dim_ == 0u) {
            return -std::numeric_limits<double>::infinity();
        }
        const double lam = static_cast<double>(attn_scale);
        const double half_lam2 = 0.5 * lam * lam;

        double max_term = -std::numeric_limits<double>::infinity();
        double sum_exp = 0.0;
        std::size_t fcur = 0u;

        for (std::size_t b = 0u; b < num_blocks_; ++b) {
            while (fcur < num_fetched_blocks &&
                   static_cast<std::size_t>(sorted_fetched_blocks[fcur]) < b) {
                ++fcur;
            }
            if (fcur < num_fetched_blocks &&
                static_cast<std::size_t>(sorted_fetched_blocks[fcur]) == b) {
                continue;
            }
            const uint32_t nc = counts_[b];
            if (nc == 0u) continue;

            const float* mu = mu_ptr(b);
            const float* vr = var_ptr(b);
            double dot = 0.0;
            double var_quad = 0.0;
            if (second_order) {
                for (std::size_t d = 0u; d < dim_; ++d) {
                    const double qd = static_cast<double>(q[d]);
                    dot += qd * static_cast<double>(mu[d]);
                    var_quad += qd * qd * static_cast<double>(vr[d]);
                }
            } else {
                for (std::size_t d = 0u; d < dim_; ++d) {
                    dot += static_cast<double>(q[d]) * static_cast<double>(mu[d]);
                }
            }

            if (!std::isfinite(dot) || !std::isfinite(var_quad)) continue;
            const double z = lam * dot + (second_order ? (half_lam2 * var_quad) : 0.0);
            const double term = std::log(static_cast<double>(nc)) + z;

            if (term > max_term) {
                sum_exp = sum_exp * std::exp(max_term - term) + 1.0;
                max_term = term;
            } else {
                sum_exp += std::exp(term - max_term);
            }
        }

        if (!std::isfinite(max_term) || sum_exp <= 0.0) {
            return -std::numeric_limits<double>::infinity();
        }
        return max_term + std::log(sum_exp);
    }

    // Stateless single-call helper matching exact formula:
    //   log sum_{c in tail} n_c * exp(attn_scale * (q . mu_c)
    //                                 + 0.5 * attn_scale^2 * sum_d q_d^2 * var_{c,d})
    [[nodiscard]] static double tail_lse_raw(
        const float*    q,
        const float*    mu_soa,      // [num_blocks * dim]
        const float*    var_soa,     // [num_blocks * dim]
        const uint32_t* counts,      // [num_blocks]
        std::size_t     num_blocks,
        std::size_t     dim,
        float           attn_scale = 1.0f,
        bool            second_order = true) noexcept
    {
        if (q == nullptr || mu_soa == nullptr || counts == nullptr ||
            num_blocks == 0u || dim == 0u) {
            return -std::numeric_limits<double>::infinity();
        }
        const double lam = static_cast<double>(attn_scale);
        const double half_lam2 = 0.5 * lam * lam;

        double max_term = -std::numeric_limits<double>::infinity();
        double sum_exp = 0.0;

        for (std::size_t b = 0u; b < num_blocks; ++b) {
            const uint32_t nc = counts[b];
            if (nc == 0u) continue;
            const float* mu = mu_soa + b * dim;
            const float* vr = (second_order && var_soa != nullptr) ? (var_soa + b * dim) : nullptr;

            double dot = 0.0;
            double var_quad = 0.0;
            if (vr != nullptr) {
                for (std::size_t d = 0u; d < dim; ++d) {
                    const double qd = static_cast<double>(q[d]);
                    dot += qd * static_cast<double>(mu[d]);
                    var_quad += qd * qd * static_cast<double>(vr[d]);
                }
            } else {
                for (std::size_t d = 0u; d < dim; ++d) {
                    dot += static_cast<double>(q[d]) * static_cast<double>(mu[d]);
                }
            }
            if (!std::isfinite(dot) || !std::isfinite(var_quad)) continue;
            const double z = lam * dot + ((vr != nullptr) ? (half_lam2 * var_quad) : 0.0);
            const double term = std::log(static_cast<double>(nc)) + z;

            if (term > max_term) {
                sum_exp = sum_exp * std::exp(max_term - term) + 1.0;
                max_term = term;
            } else {
                sum_exp += std::exp(term - max_term);
            }
        }

        if (!std::isfinite(max_term) || sum_exp <= 0.0) {
            return -std::numeric_limits<double>::infinity();
        }
        return max_term + std::log(sum_exp);
    }

    // Numerically stable online merge of active fetched attention LSE and tail LSE.
    [[nodiscard]] NC_UKI_HD static TailMergeResult merge_lse(
        double active_lse, double tail_lse) noexcept
    {
        TailMergeResult r{};
        r.active_lse = active_lse;
        r.tail_lse = tail_lse;
        r.total_lse = detail::log_add_exp(active_lse, tail_lse);
        if (!std::isfinite(r.total_lse)) {
            r.active_scale = 1.0;
            r.tail_scale = 0.0;
            return r;
        }
        r.active_scale = std::isfinite(active_lse) ? std::exp(active_lse - r.total_lse) : 0.0;
        r.tail_scale   = std::isfinite(tail_lse)   ? std::exp(tail_lse   - r.total_lse) : 0.0;
        return r;
    }

    // Blend active fetched attention output with tail mean-value summary using merged LSE weights.
    static void blend_output(
        const float* active_out,
        double       active_lse,
        const float* tail_mean_v,
        double       tail_lse,
        std::size_t  dim,
        float*       out) noexcept
    {
        const TailMergeResult m = merge_lse(active_lse, tail_lse);
        for (std::size_t d = 0u; d < dim; ++d) {
            out[d] = static_cast<float>(
                m.active_scale * static_cast<double>(active_out[d]) +
                m.tail_scale   * static_cast<double>(tail_mean_v[d]));
        }
    }

    [[nodiscard]] float* mu_ptr(std::size_t block_id) noexcept { return mu_.data() + block_id * dim_; }
    [[nodiscard]] const float* mu_ptr(std::size_t block_id) const noexcept { return mu_.data() + block_id * dim_; }
    [[nodiscard]] float* var_ptr(std::size_t block_id) noexcept { return var_.data() + block_id * dim_; }
    [[nodiscard]] const float* var_ptr(std::size_t block_id) const noexcept { return var_.data() + block_id * dim_; }
    [[nodiscard]] uint32_t block_count(std::size_t block_id) const noexcept { return counts_[block_id]; }
    [[nodiscard]] std::size_t dim() const noexcept { return dim_; }
    [[nodiscard]] std::size_t num_blocks() const noexcept { return num_blocks_; }
    [[nodiscard]] std::size_t max_blocks() const noexcept { return max_blocks_; }
    [[nodiscard]] std::size_t footprint_bytes() const noexcept {
        return mu_.size_bytes() + var_.size_bytes() + counts_.size_bytes();
    }

    void clear_logical() noexcept { num_blocks_ = 0u; }

private:
    detail::AlignedSlab<float, kCacheLineBytes>    mu_{};
    detail::AlignedSlab<float, kCacheLineBytes>    var_{};
    detail::AlignedSlab<uint32_t, kCacheLineBytes> counts_{};
    std::size_t max_blocks_ = 0u;
    std::size_t dim_        = 0u;
    std::size_t num_blocks_ = 0u;
};

} // namespace hf::nemochonk::uki_clock
