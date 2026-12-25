#pragma once

/*
 * nemochonk_vcache_wave2.hpp
 * ==========================
 * Header-only C++20 (hipcc host-safe, 0% GPU) implementation of VCache-Wave2:
 * Ryzen 9 7950X3D 96 MiB L3 3D V-Cache Block-Digest Indexer + RetroInferV2
 * 2nd-Order Diagonal Variance Correction (Scout-1 Invention #3).
 *
 * Exact on-disk / host-RAM idx_k format parity with nemochonk_kernels.cu:
 *   - dsa_idx_k_row_bytes_i4(128) = 72 bytes per token:
 *       bytes [ 0..63]: 128 packed 4-bit unsigned nibbles [0..15]
 *                       elem 2*b+0 = row[b] & 0x0F, elem 2*b+1 = (row[b] >> 4) & 0x0F
 *       bytes [64..71]: 4 x IEEE-754 binary16 (FP16) little-endian group-32 scales
 *   - Dequantization:
 *       k[d] = (float(nibble[d]) - 7.5f) * g_sc[d >> 5]
 *
 * Cache-line-aligned SoA Block-Digest Footprint (B = 128 tok/blk, D = 128, 8 layers):
 *   - N = 8,388,608 (8M tokens) => 65,536 blocks/layer:
 *       * centroids_u8 (bias-128 INT8): 8 x 65,536 x 128 B = 64.00 MiB (2 x 64 B lines/blk)
 *       * meta (BlockMeta, 8 B/blk):    8 x 65,536 x   8 B =  4.00 MiB (8 blks/64 B line)
 *       * Base Total (default):                              68.00 MiB (70.8% of 96 MiB V-Cache)
 *       * Optional diag_var (8 B/blk):  8 x 65,536 x   8 B =  4.00 MiB (8-group variance slab)
 *       * Total w/ DiagVar8:                                 72.00 MiB (75.0% of 96 MiB V-Cache)
 *   - Every slab per layer is allocated on a 64-byte cache-line boundary.
 *   - Note: An AoS alignas(64) struct per block would pad 136 B -> 192 B (96 MiB total,
 *     leaving 0 headroom in V-Cache). Keeping each 128 B centroid on 2 contiguous 64 B
 *     cache lines and packing 8 BlockMeta structs per 64 B cache line achieves 68.00 MiB
 *     (72.00 MiB w/ DiagVar8) with peak sequential prefetcher efficiency.
 *
 * SIMD Backends (bit-exact int32 dot product => 0 diff parity across all backends):
 *   - Avx512Vnni : _mm512_dpbusd_epi32 (Zen 4 7950X3D fast path, 2 ops/block)
 *   - Avx512     : _mm512_madd_epi16 on exact epi16-widened signed operands
 *   - Avx2       : _mm256_madd_epi16 on exact epi16-widened signed operands
 *   - Scalar     : portable exact int32_t loop
 *
 * Threading:
 *   - Standalone single-threaded by default, with optional ParallelDispatchHook
 *     compatible with hf::nemochonk::pageable_gather::GatherThreadPool /
 *     ParallelDispatchHook (zero header coupling via adapt_dispatch_hook).
 */

#include <algorithm>
#include <array>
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
#define NC_VCW2_X86 1
#else
#define NC_VCW2_X86 0
#endif

#if defined(__AVX512F__) && defined(__AVX512BW__)
#define NC_VCW2_HAS_AVX512 1
#else
#define NC_VCW2_HAS_AVX512 0
#endif

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
#define NC_VCW2_HAS_AVX512_VNNI 1
#else
#define NC_VCW2_HAS_AVX512_VNNI 0
#endif

#if defined(__AVX2__)
#define NC_VCW2_HAS_AVX2 1
#else
#define NC_VCW2_HAS_AVX2 0
#endif

#if defined(__F16C__)
#define NC_VCW2_HAS_F16C 1
#else
#define NC_VCW2_HAS_F16C 0
#endif

namespace hf::nemochonk::vcache_wave2 {

// ============================================================================
// Constants & Compile-Time Footprint Verification
// ============================================================================

inline constexpr std::size_t kHeadDim             = 128u;
inline constexpr std::size_t kNumHeadsDsa         = 4u;
inline constexpr std::size_t kGroupSizeI4         = 32u;
inline constexpr std::size_t kNumGroupsI4         = kHeadDim / kGroupSizeI4; // 4
inline constexpr std::size_t kPackedBytesI4       = kHeadDim / 2u;           // 64
inline constexpr std::size_t kScaleBytesI4        = kNumGroupsI4 * 2u;       // 8
inline constexpr std::size_t kIdxKRowBytesI4      = kPackedBytesI4 + kScaleBytesI4; // 72

inline constexpr std::size_t kBlockTokens         = 128u; // B = 128 tokens/block
inline constexpr std::size_t kDefaultLayers       = 8u;   // 8 DSA layers in Core v7
inline constexpr std::size_t kDefaultMaxTokens    = 8ULL * 1024ULL * 1024ULL; // 8M
inline constexpr std::size_t kBlocksAt8M          = kDefaultMaxTokens / kBlockTokens; // 65,536
inline constexpr std::size_t kCacheLineBytes      = 64u;
inline constexpr std::size_t kDiagVarGroups       = 8u;   // 8 groups of 16 dims
inline constexpr std::size_t kDiagVarGroupDim     = kHeadDim / kDiagVarGroups; // 16
inline constexpr std::size_t kVcacheBudgetBytes   = 96ULL * 1024ULL * 1024ULL; // 96 MiB
inline constexpr float       kDefaultAttnScale    = 0.08838834764831844f; // 1 / sqrt(128)
inline constexpr float       kMuNormBoundFactor   = 1437.5479122450143f;  // 127 * sqrt(128)

// Higham rounding error constant gamma_128 = 128*u / (1 - 128*u), u = 2^-24.
inline constexpr double kUnitRoundoffF32 = 1.0 / 16777216.0;
inline constexpr double kGamma128 =
    (128.0 * kUnitRoundoffF32) / (1.0 - 128.0 * kUnitRoundoffF32);

static_assert(kIdxKRowBytesI4 == 72u, "WHT-128 INT4 idx_k row must be exactly 72 bytes");
static_assert(kHeadDim == 128u && kBlockTokens == 128u, "Expected D=128, B=128");
static_assert(kBlocksAt8M == 65536u, "Expected 65,536 blocks/layer at 8M tokens");
static_assert(kDiagVarGroups * kDiagVarGroupDim == kHeadDim, "DiagVar groups must tile D");

// BlockMeta flag bits.
inline constexpr uint8_t kFlagNone       = 0u;
inline constexpr uint8_t kFlagVaultedInf = 1u << 0; // Fail-closed: always keep block active (+inf)
inline constexpr uint8_t kFlagPartial    = 1u << 1; // valid_count < 128 (tail or partial block)
inline constexpr uint8_t kFlagSinkPin    = 1u << 2; // Always keep block active (e.g. attention sink)
inline constexpr uint8_t kFlagDirty      = 1u << 3; // Appended tokens pending flush/exact digest

// ============================================================================
// Cache-Line-Aligned Block Metadata Structures (SoA Layout)
// ============================================================================

// Packed 8-byte metadata (8 entries fit cleanly in one 64 B cache line).
struct alignas(8) BlockMeta {
    uint16_t scale_f16   = 0u; // INT8 centroid scale s_b: mu_hat[d] = mu_i8[d] * s_b
    uint16_t radius_f16  = 0u; // Upward-rounded L2 residual radius >= max_j ||k_j - mu_hat||_2
    uint16_t std_rms_f16 = 0u; // Upward-rounded RMS diagonal std: sqrt(mean_d var_{b,d})
    uint8_t  valid_count = 0u; // Number of valid tokens in block [0..128]
    uint8_t  flags       = kFlagNone;
};
static_assert(sizeof(BlockMeta) == 8u, "BlockMeta must be exactly 8 bytes");
static_assert((kCacheLineBytes % sizeof(BlockMeta)) == 0u, "BlockMeta must tile 64 B cache line");

// Optional 8-byte anisotropic diagonal variance slab (8 groups x 16 dims).
// Because variance >= 0 and mean_g var_g == std_rms^2, every group satisfies:
//   0 <= var_g <= 8 * std_rms^2
// Encoding q_var[g] = ceil(255 * var_g / (8 * std_rms^2)) guarantees:
//   hat_var_g = q_var[g] * (8 * std_rms^2 / 255) >= var_g
// with ZERO extra scale bytes.
struct alignas(8) DiagVar8 {
    uint8_t q_var[kDiagVarGroups]{};
};
static_assert(sizeof(DiagVar8) == 8u, "DiagVar8 must be exactly 8 bytes");

// Exact bytes-per-block and total footprint helpers.
inline constexpr std::size_t bytes_per_block(bool enable_diag_var = false) noexcept {
    return kHeadDim + sizeof(BlockMeta) + (enable_diag_var ? sizeof(DiagVar8) : 0u);
}

inline constexpr std::size_t estimate_footprint_bytes(
    std::size_t num_layers,
    std::size_t max_tokens,
    bool enable_diag_var = false) noexcept
{
    const std::size_t n_blocks = (max_tokens + kBlockTokens - 1u) / kBlockTokens;
    return num_layers * n_blocks * bytes_per_block(enable_diag_var);
}

static_assert(bytes_per_block(false) == 136u, "Base digest is 136 B/block");
static_assert(bytes_per_block(true) == 144u, "DiagVar8 digest is 144 B/block");
static_assert(estimate_footprint_bytes(8u, kDefaultMaxTokens, false) == 68ULL * 1024ULL * 1024ULL,
              "8M x 8-layer base digest must be exactly 68 MiB");
static_assert(estimate_footprint_bytes(8u, kDefaultMaxTokens, true) == 72ULL * 1024ULL * 1024ULL,
              "8M x 8-layer DiagVar8 digest must be exactly 72 MiB");
static_assert(estimate_footprint_bytes(8u, kDefaultMaxTokens, true) < kVcacheBudgetBytes,
              "8M x 8-layer digest must fit strictly inside 96 MiB 7950X3D L3 V-Cache");

// ============================================================================
// Portable Parallel Dispatch Hook (zero coupling to pageable_gather header)
// ============================================================================

using ParallelTaskFn = void (*)(
    void* task_ctx,
    std::size_t tid,
    std::size_t begin,
    std::size_t end);

using ParallelForFn = void (*)(
    void* user_ctx,
    std::size_t count,
    std::size_t min_chunk,
    ParallelTaskFn task,
    void* task_ctx);

struct ParallelDispatchHook {
    ParallelForFn fn = nullptr;
    void* user_ctx = nullptr;
    std::size_t max_threads = 1u; // Hint for per-worker scratch sizing (optional)

    explicit operator bool() const noexcept { return fn != nullptr; }
};

namespace detail {

template <typename ExternalHook>
struct ExternalHookThunk {
    ExternalHook hook;
    static void dispatch(
        void* user_ctx,
        std::size_t count,
        std::size_t min_chunk,
        ParallelTaskFn task,
        void* task_ctx)
    {
        auto* self = static_cast<ExternalHookThunk*>(user_ctx);
        self->hook.fn(self->hook.user_ctx, count, min_chunk, task, task_ctx);
    }
};

// Generic helper accepting any object matching GatherThreadPool's interface:
//   pool.dispatch_raw(count, min_chunk, task, task_ctx) and pool.num_threads().
template <typename Pool>
inline void pool_dispatch_raw(
    void* user_ctx,
    std::size_t count,
    std::size_t min_chunk,
    ParallelTaskFn task,
    void* task_ctx)
{
    static_cast<Pool*>(user_ctx)->dispatch_raw(count, min_chunk, task, task_ctx);
}

} // namespace detail

// Adapts any GatherThreadPool-like pool directly (zero allocation, zero UB).
template <typename Pool>
inline ParallelDispatchHook make_pool_hook(Pool& pool) noexcept {
    return ParallelDispatchHook{
        &detail::pool_dispatch_raw<Pool>,
        std::addressof(pool),
        std::max<std::size_t>(1u, pool.num_threads())
    };
}

// Scoped adapter for hf::nemochonk::pageable_gather::ParallelDispatchHook (or any
// structurally compatible {fn, user_ctx} hook). Keep this object alive during calls.
template <typename ExternalHook>
struct ScopedHookAdapter {
    detail::ExternalHookThunk<ExternalHook> thunk;
    std::size_t max_threads = 1u;

    ScopedHookAdapter(ExternalHook h, std::size_t threads_hint = 1u) noexcept
        : thunk{std::move(h)}, max_threads(std::max<std::size_t>(1u, threads_hint)) {}

    ParallelDispatchHook as_hook() noexcept {
        if (!thunk.hook.fn) return ParallelDispatchHook{};
        return ParallelDispatchHook{
            &detail::ExternalHookThunk<ExternalHook>::dispatch,
            &thunk,
            max_threads
        };
    }
};

template <typename ExternalHook>
inline ScopedHookAdapter<ExternalHook> adapt_dispatch_hook(
    ExternalHook hook,
    std::size_t max_threads_hint = 1u) noexcept
{
    return ScopedHookAdapter<ExternalHook>(std::move(hook), max_threads_hint);
}

// ============================================================================
// Cache-Line-Aligned RAII Buffer (pure C++20, hipcc host-safe)
// ============================================================================

template <typename T, std::size_t Alignment = kCacheLineBytes>
class AlignedBuffer {
    static_assert(Alignment >= alignof(T), "Alignment must satisfy alignof(T)");
    static_assert((Alignment & (Alignment - 1u)) == 0u, "Alignment must be power of 2");
    static_assert(std::is_trivially_copyable_v<T>, "AlignedBuffer expects trivially copyable T");

public:
    AlignedBuffer() = default;

    explicit AlignedBuffer(std::size_t count, bool zero_init = true) {
        allocate(count, zero_init);
    }

    ~AlignedBuffer() noexcept { release(); }

    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;

    AlignedBuffer(AlignedBuffer&& other) noexcept
        : ptr_(other.ptr_), count_(other.count_), bytes_(other.bytes_) {
        other.ptr_ = nullptr;
        other.count_ = 0u;
        other.bytes_ = 0u;
    }

    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
        if (this != &other) {
            release();
            ptr_ = other.ptr_;
            count_ = other.count_;
            bytes_ = other.bytes_;
            other.ptr_ = nullptr;
            other.count_ = 0u;
            other.bytes_ = 0u;
        }
        return *this;
    }

    void allocate(std::size_t count, bool zero_init = true) {
        release();
        if (count == 0u) return;
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            throw std::overflow_error("AlignedBuffer::allocate: byte size overflow");
        }
        const std::size_t raw_bytes = count * sizeof(T);
        // Round up to Alignment multiple for clean aligned deallocation/tail safety.
        const std::size_t rem = raw_bytes & (Alignment - 1u);
        const std::size_t padded_bytes =
            (rem == 0u) ? raw_bytes : (raw_bytes + (Alignment - rem));
        void* mem = ::operator new(padded_bytes, std::align_val_t{Alignment});
        if (zero_init) {
            std::memset(mem, 0, padded_bytes);
        }
        ptr_ = static_cast<T*>(mem);
        count_ = count;
        bytes_ = padded_bytes;
    }

    void release() noexcept {
        if (ptr_ != nullptr) {
            ::operator delete(ptr_, std::align_val_t{Alignment});
            ptr_ = nullptr;
            count_ = 0u;
            bytes_ = 0u;
        }
    }

    T* data() noexcept { return ptr_; }
    const T* data() const noexcept { return ptr_; }
    std::size_t size() const noexcept { return count_; }
    std::size_t bytes() const noexcept { return bytes_; }
    bool empty() const noexcept { return count_ == 0u; }

    T& operator[](std::size_t i) noexcept { return ptr_[i]; }
    const T& operator[](std::size_t i) const noexcept { return ptr_[i]; }

private:
    T* ptr_ = nullptr;
    std::size_t count_ = 0u;
    std::size_t bytes_ = 0u;
};

// ============================================================================
// Portable IEEE-754 binary16 <-> binary32 (with exact upward rounding helper)
// ============================================================================

inline float fp16_bits_to_f32(uint16_t h) noexcept {
#if NC_VCW2_HAS_F16C
    return _cvtsh_ss(h);
#else
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t out_bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            out_bits = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            out_bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        out_bits = sign | 0x7F800000u | (mant << 13);
    } else {
        out_bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &out_bits, sizeof(float));
    return out;
#endif
}

inline uint16_t f32_to_fp16_bits(float f) noexcept {
#if NC_VCW2_HAS_F16C
    return _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
#else
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, sizeof(uint32_t));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int32_t  exp  = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;

    if (((bits >> 23) & 0xFFu) == 0xFFu) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        const uint32_t round_bit = 1u << (shift - 1u);
        const uint32_t sticky = mant & (round_bit - 1u);
        uint32_t h_mant = mant >> shift;
        if ((mant & round_bit) != 0u && (sticky != 0u || (h_mant & 1u) != 0u)) {
            ++h_mant;
        }
        return static_cast<uint16_t>(sign | h_mant);
    }
    const uint32_t round_bit = 0x00001000u;
    const uint32_t sticky = mant & 0x00000FFFu;
    uint32_t h_mant = mant >> 13;
    if ((mant & round_bit) != 0u && (sticky != 0u || (h_mant & 1u) != 0u)) {
        ++h_mant;
        if (h_mant == 0x0400u) {
            const int32_t next_exp = exp + 1;
            if (next_exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
            return static_cast<uint16_t>(sign | (static_cast<uint32_t>(next_exp) << 10));
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | h_mant);
#endif
}

// Upward-rounded non-negative FP16 conversion (guarantees fp16_bits_to_f32(ret) >= x).
// NaN or overflow > 65504 returns +inf (0x7C00) for fail-closed upper bounds.
inline uint16_t ceil_nonneg_f32_to_fp16_bits(float x) noexcept {
    if (std::isnan(x)) return 0x7C00u;
    if (x <= 0.0f) return 0x0000u;
    if (std::isinf(x) || x > 65504.0f) return 0x7C00u;
    uint16_t h = f32_to_fp16_bits(x);
    if (h < 0x7C00u && fp16_bits_to_f32(h) < x) {
        ++h;
    }
    return h;
}

// ============================================================================
// Exact 72-Byte WHT-128 INT4 idx_k Pack / Dequant Helpers
// ============================================================================

inline void pack_idx_k_72b(const float in_vals[kHeadDim], uint8_t out_row[kIdxKRowBytesI4]) noexcept {
    std::memset(out_row, 0, kIdxKRowBytesI4);
    for (std::size_t g = 0u; g < kNumGroupsI4; ++g) {
        const std::size_t base = g * kGroupSizeI4;
        float amax = 0.0f;
        for (std::size_t i = 0u; i < kGroupSizeI4; ++i) {
            const float a = std::fabs(in_vals[base + i]);
            if (a > amax) amax = a;
        }
        const float raw_sc = (amax > 0.0f) ? (amax * (1.0f / 7.5f)) : 0.0f;
        const uint16_t h_sc = f32_to_fp16_bits(raw_sc);
        const float sc_f = fp16_bits_to_f32(h_sc);
        const float inv_sc = (amax > 0.0f && sc_f > 0.0f && std::isfinite(sc_f)) ? (1.0f / sc_f) : 0.0f;

        for (std::size_t i = 0u; i < kGroupSizeI4; i += 2u) {
            int u0 = static_cast<int>(std::floor(in_vals[base + i + 0u] * inv_sc + 8.0f));
            int u1 = static_cast<int>(std::floor(in_vals[base + i + 1u] * inv_sc + 8.0f));
            u0 = std::max(0, std::min(15, u0));
            u1 = std::max(0, std::min(15, u1));
            out_row[(base + i) >> 1] = static_cast<uint8_t>(u0 | (u1 << 4));
        }
        std::memcpy(out_row + kPackedBytesI4 + g * 2u, &h_sc, sizeof(uint16_t));
    }
}

inline void dequant_idx_k_72b(const uint8_t row[kIdxKRowBytesI4], float out_vals[kHeadDim]) noexcept {
    float g_sc[kNumGroupsI4];
    for (std::size_t g = 0u; g < kNumGroupsI4; ++g) {
        uint16_t h_sc = 0u;
        std::memcpy(&h_sc, row + kPackedBytesI4 + g * 2u, sizeof(uint16_t));
        g_sc[g] = fp16_bits_to_f32(h_sc);
    }
    for (std::size_t g = 0u; g < kNumGroupsI4; ++g) {
        const float sc = g_sc[g];
        const std::size_t base = g * kGroupSizeI4;
        for (std::size_t i = 0u; i < kGroupSizeI4; i += 2u) {
            const uint8_t b = row[(base + i) >> 1];
            out_vals[base + i + 0u] = (static_cast<float>(b & 0x0Fu) - 7.5f) * sc;
            out_vals[base + i + 1u] = (static_cast<float>((b >> 4) & 0x0Fu) - 7.5f) * sc;
        }
    }
}

// ============================================================================
// Query Quantization & SIMD Backend Selection
// ============================================================================

enum class SimdBackend : uint8_t {
    Auto       = 0,
    Scalar     = 1,
    Avx2       = 2,
    Avx512     = 3,
    Avx512Vnni = 4,
};

enum class ScanMode : uint8_t {
    CertifiedUpperBound = 0, // dot(q, mu) + alpha * ||q||_2 * r_b (+ optional q quant slack)
    RetroInferV2        = 1, // dot(q, mu) + alpha * ||q||_2 * r_b + 0.5 * attn_scale * sum_g q_g^2 * var_g
    CentroidOnly        = 2, // pure dot(q, mu) baseline for ablations
};

inline SimdBackend resolve_simd_backend(SimdBackend req) noexcept {
    if (req != SimdBackend::Auto) {
        if (req == SimdBackend::Avx512Vnni) {
#if NC_VCW2_HAS_AVX512_VNNI
            return SimdBackend::Avx512Vnni;
#else
            req = SimdBackend::Avx512;
#endif
        }
        if (req == SimdBackend::Avx512) {
#if NC_VCW2_HAS_AVX512
            return SimdBackend::Avx512;
#else
            req = SimdBackend::Avx2;
#endif
        }
        if (req == SimdBackend::Avx2) {
#if NC_VCW2_HAS_AVX2
            return SimdBackend::Avx2;
#else
            return SimdBackend::Scalar;
#endif
        }
        return SimdBackend::Scalar;
    }
#if NC_VCW2_HAS_AVX512_VNNI
    return SimdBackend::Avx512Vnni;
#elif NC_VCW2_HAS_AVX512
    return SimdBackend::Avx512;
#elif NC_VCW2_HAS_AVX2
    return SimdBackend::Avx2;
#else
    return SimdBackend::Scalar;
#endif
}

inline const char* simd_backend_name(SimdBackend b) noexcept {
    switch (resolve_simd_backend(b)) {
        case SimdBackend::Avx512Vnni: return "AVX-512-VNNI";
        case SimdBackend::Avx512:     return "AVX-512";
        case SimdBackend::Avx2:       return "AVX2";
        case SimdBackend::Scalar:     return "Scalar";
        case SimdBackend::Auto:       return "Auto";
    }
    return "Scalar";
}

struct alignas(64) QuantizedQuery {
    int8_t  q_i8[kHeadDim]{};             // Symmetric INT8 query in [-127, 127]
    float   q_grp_sq[kDiagVarGroups]{};   // Sum of q[d]^2 per 16-dim group (for RetroInferV2)
    float   q_scale      = 0.0f;          // q_hat[d] = float(q_i8[d]) * q_scale
    float   q_norm_l2    = 0.0f;          // Exact ||q||_2
    float   q_norm_sq    = 0.0f;          // Exact ||q||_2^2
    float   q_err_l2     = 0.0f;          // Exact ||q - q_hat||_2
    int32_t q_i8_sum     = 0;             // sum_d q_i8[d] (bias-128 correction constant)
    bool    non_finite   = false;
};

inline QuantizedQuery quantize_query(const float q[kHeadDim]) noexcept {
    QuantizedQuery out{};
    if (q == nullptr) {
        out.non_finite = true;
        return out;
    }

    float amax = 0.0f;
    double norm_sq = 0.0;
    for (std::size_t g = 0u; g < kDiagVarGroups; ++g) {
        double g_sq = 0.0;
        const std::size_t base = g * kDiagVarGroupDim;
        for (std::size_t i = 0u; i < kDiagVarGroupDim; ++i) {
            const float v = q[base + i];
            if (!std::isfinite(v)) {
                out.non_finite = true;
                return out;
            }
            const float a = std::fabs(v);
            if (a > amax) amax = a;
            g_sq += static_cast<double>(v) * static_cast<double>(v);
        }
        out.q_grp_sq[g] = static_cast<float>(g_sq);
        norm_sq += g_sq;
    }

    out.q_norm_sq = static_cast<float>(norm_sq);
    out.q_norm_l2 = static_cast<float>(std::sqrt(norm_sq));
    if (amax == 0.0f) {
        out.q_scale = 0.0f;
        out.q_err_l2 = 0.0f;
        out.q_i8_sum = 0;
        return out;
    }

    const float scale = amax * (1.0f / 127.0f);
    const float inv_scale = 1.0f / scale;
    out.q_scale = scale;

    int32_t sum_i8 = 0;
    double err_sq = 0.0;
    for (std::size_t d = 0u; d < kHeadDim; ++d) {
        long qi = std::lrint(static_cast<double>(q[d]) * static_cast<double>(inv_scale));
        qi = std::max<long>(-127L, std::min<long>(127L, qi));
        const int8_t qs = static_cast<int8_t>(qi);
        out.q_i8[d] = qs;
        sum_i8 += static_cast<int32_t>(qs);
        const double diff = static_cast<double>(q[d]) - static_cast<double>(qs) * static_cast<double>(scale);
        err_sq += diff * diff;
    }
    out.q_i8_sum = sum_i8;
    out.q_err_l2 = static_cast<float>(std::sqrt(err_sq));
    return out;
}

// ============================================================================
// Scan Configuration, Candidate Selection & Statistics
// ============================================================================

struct BlockCandidate {
    float    score    = -std::numeric_limits<float>::infinity();
    uint32_t block_id = std::numeric_limits<uint32_t>::max();
};

// Deterministic ordering: higher score first; tie-break by lower block_id first.
inline bool is_better_candidate(const BlockCandidate& a, const BlockCandidate& b) noexcept {
    if (a.score != b.score) {
        return a.score > b.score;
    }
    return a.block_id < b.block_id;
}

struct ScanConfig {
    uint32_t    m_blocks               = 256u; // Candidate blocks to return (e.g. 256 = 32K tok)
    uint32_t    pin_recent_blocks      = 0u;   // Always include last R blocks (0 = pure top-M)
    float       alpha                  = 1.0f; // Radius weight in dot(q, mu) + alpha * ||q||_2 * r_b
    float       attn_scale             = kDefaultAttnScale; // lambda = 1/sqrt(d) for RetroInferV2
    float       variance_weight        = 1.0f; // Multiplier on 0.5 * lambda * sum q_g^2 * var_g
    bool        include_q_quant_slack  = false; // Add ||q - q_hat||_2 * ||mu||_ub for strict q+k bound
    bool        force_partial_active   = false; // Keep all kFlagPartial blocks active (fail-closed)
    bool        use_diag_var_if_avail  = true;  // Use 8-group DiagVar8 when allocated in RetroInferV2
    ScanMode    mode                   = ScanMode::CertifiedUpperBound;
    SimdBackend backend                = SimdBackend::Auto;
};

struct ScanResult {
    uint32_t total_blocks    = 0u;
    uint32_t active_blocks   = 0u; // Blocks with valid_count > 0 or vaulted
    uint32_t selected_blocks = 0u; // Written into out_block_ids (sorted ascending)
    uint32_t forced_blocks   = 0u; // Vaulted / dirty / sink / pinned-recent blocks kept
    float    min_kept_score  = -std::numeric_limits<float>::infinity();
    float    max_kept_score  = -std::numeric_limits<float>::infinity();
};

// ============================================================================
// Internal SIMD Dot-Product Kernels (bit-exact int32_t across all backends)
// ============================================================================

namespace detail {

inline void prefetch_t0(const void* p) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(p, 0, 3);
#else
    (void)p;
#endif
}

inline int32_t dot_bias128_scalar(
    const uint8_t mu_u8[kHeadDim],
    const int8_t  q_i8[kHeadDim],
    int32_t       /*q_i8_sum*/) noexcept
{
    int32_t acc = 0;
    for (std::size_t d = 0u; d < kHeadDim; ++d) {
        const int32_t m = static_cast<int32_t>(static_cast<int8_t>(mu_u8[d] ^ 0x80u));
        acc += m * static_cast<int32_t>(q_i8[d]);
    }
    return acc;
}

#if NC_VCW2_HAS_AVX2
inline int32_t hsum_epi32_avx2(__m256i v) noexcept {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

inline int32_t dot_bias128_avx2(
    const uint8_t mu_u8[kHeadDim],
    const int8_t  q_i8[kHeadDim]) noexcept
{
    const __m256i sign_flip = _mm256_set1_epi8(static_cast<char>(0x80u));
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();

    // 4 x 32 elements = 128 elements. Widening signed int8 -> int16 avoids
    // maddubs_epi16 saturation (max pair sum = 128*127*2 = 32,512 <= 32,767).
    for (std::size_t off = 0u; off < kHeadDim; off += 32u) {
        const __m256i m_raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(mu_u8 + off));
        const __m256i m_s8  = _mm256_xor_si256(m_raw, sign_flip);
        const __m256i q_s8  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q_i8 + off));

        const __m256i m_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(m_s8));
        const __m256i q_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(q_s8));
        const __m256i m_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(m_s8, 1));
        const __m256i q_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(q_s8, 1));

        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(m_lo, q_lo));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(m_hi, q_hi));
    }
    return hsum_epi32_avx2(_mm256_add_epi32(acc0, acc1));
}
#endif

#if NC_VCW2_HAS_AVX512
inline int32_t dot_bias128_avx512(
    const uint8_t mu_u8[kHeadDim],
    const __m512i q0_lo,
    const __m512i q0_hi,
    const __m512i q1_lo,
    const __m512i q1_hi) noexcept
{
    const __m512i sign_flip = _mm512_set1_epi8(static_cast<char>(0x80u));
    const __m512i m0 = _mm512_xor_si512(
        _mm512_load_si512(reinterpret_cast<const void*>(mu_u8)), sign_flip);
    const __m512i m1 = _mm512_xor_si512(
        _mm512_load_si512(reinterpret_cast<const void*>(mu_u8 + 64u)), sign_flip);

    // Exact int16 widening: max pair product sum = 128*127*2 = 32,512 <= 32,767.
    const __m512i m0_lo = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(m0));
    const __m512i m0_hi = _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(m0, 1));
    const __m512i m1_lo = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(m1));
    const __m512i m1_hi = _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(m1, 1));

    __m512i acc0 = _mm512_madd_epi16(m0_lo, q0_lo);
    __m512i acc1 = _mm512_madd_epi16(m0_hi, q0_hi);
    acc0 = _mm512_add_epi32(acc0, _mm512_madd_epi16(m1_lo, q1_lo));
    acc1 = _mm512_add_epi32(acc1, _mm512_madd_epi16(m1_hi, q1_hi));
    return _mm512_reduce_add_epi32(_mm512_add_epi32(acc0, acc1));
}
#endif

#if NC_VCW2_HAS_AVX512_VNNI
inline int32_t dot_bias128_avx512_vnni(
    const uint8_t mu_u8[kHeadDim],
    const __m512i q0,
    const __m512i q1,
    int32_t       q_bias) noexcept
{
    const __m512i m0 = _mm512_load_si512(reinterpret_cast<const void*>(mu_u8));
    const __m512i m1 = _mm512_load_si512(reinterpret_cast<const void*>(mu_u8 + 64u));
    // sum(mu_u8 * q_i8) - 128 * sum(q_i8) == sum(mu_i8 * q_i8), max |sum| = 4.15M << INT32_MAX.
    __m512i acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), m0, q0);
    acc = _mm512_dpbusd_epi32(acc, m1, q1);
    return _mm512_reduce_add_epi32(acc) - q_bias;
}
#endif

// Computes final block score from exact int32_t dot product (shared across ALL SIMD
// backends so AVX-512-VNNI / AVX-512 / AVX2 / Scalar produce 0-diff bit-exact floats).
inline float finalize_block_score(
    int32_t               dot_i32,
    const BlockMeta&      meta,
    const DiagVar8*       dvar, // nullable
    const QuantizedQuery& qq,
    const ScanConfig&     cfg,
    float                 q_norm_alpha,
    float                 riv2_coeff) noexcept
{
    if (qq.non_finite || (meta.flags & (kFlagVaultedInf | kFlagSinkPin | kFlagDirty)) != 0u) {
        return std::numeric_limits<float>::infinity();
    }
    if (cfg.force_partial_active && (meta.flags & kFlagPartial) != 0u) {
        return std::numeric_limits<float>::infinity();
    }
    if (meta.valid_count == 0u) {
        return -std::numeric_limits<float>::infinity();
    }

    const float b_scale = fp16_bits_to_f32(meta.scale_f16);
    if (!std::isfinite(b_scale)) {
        return std::numeric_limits<float>::infinity();
    }

    const float dot_f = static_cast<float>(dot_i32) * (qq.q_scale * b_scale);
    if (cfg.mode == ScanMode::CentroidOnly) {
        return dot_f;
    }

    const float b_radius = fp16_bits_to_f32(meta.radius_f16);
    if (!std::isfinite(b_radius)) {
        return std::numeric_limits<float>::infinity();
    }

    float score = dot_f + q_norm_alpha * b_radius;

    if (cfg.include_q_quant_slack && qq.q_err_l2 > 0.0f) {
        // Strict q-quantization residual bound: ||q - q_hat||_2 * ||mu_hat||_2
        // where ||mu_hat||_2 <= 127 * sqrt(128) * s_b.
        score += qq.q_err_l2 * (b_scale * kMuNormBoundFactor);
    }

    if (cfg.mode == ScanMode::RetroInferV2 && riv2_coeff != 0.0f) {
        const float b_std = fp16_bits_to_f32(meta.std_rms_f16);
        if (!std::isfinite(b_std)) {
            return std::numeric_limits<float>::infinity();
        }
        const float var_mean = b_std * b_std;
        float var_quad = 0.0f;
        if (dvar != nullptr && cfg.use_diag_var_if_avail) {
            const float var_step = var_mean * (8.0f / 255.0f);
            float q_wsum = 0.0f;
            for (std::size_t g = 0u; g < kDiagVarGroups; ++g) {
                q_wsum += qq.q_grp_sq[g] * static_cast<float>(dvar->q_var[g]);
            }
            var_quad = q_wsum * var_step;
        } else {
            var_quad = qq.q_norm_sq * var_mean;
        }
        score += riv2_coeff * var_quad;
    }

    return score;
}

// ============================================================================
// Fixed-Capacity Min-Heap for Streaming O(num_blocks) Top-M Selection
// ============================================================================

inline void min_heap_sift_down(BlockCandidate* heap, std::size_t n, std::size_t idx) noexcept {
    while (true) {
        const std::size_t left = idx * 2u + 1u;
        if (left >= n) break;
        std::size_t worst = left;
        const std::size_t right = left + 1u;
        // Root of the min-heap is the WORST kept candidate (lowest score, or highest ID on tie).
        if (right < n && is_better_candidate(heap[worst], heap[right])) {
            worst = right;
        }
        if (is_better_candidate(heap[worst], heap[idx])) break;
        const BlockCandidate tmp = heap[idx];
        heap[idx] = heap[worst];
        heap[worst] = tmp;
        idx = worst;
    }
}

inline void min_heap_sift_up(BlockCandidate* heap, std::size_t idx) noexcept {
    while (idx > 0u) {
        const std::size_t parent = (idx - 1u) >> 1;
        // Root must be the WORST kept candidate; stop once parent is strictly worse than idx.
        if (is_better_candidate(heap[idx], heap[parent])) break;
        const BlockCandidate tmp = heap[idx];
        heap[idx] = heap[parent];
        heap[parent] = tmp;
        idx = parent;
    }
}

struct StreamingTopM {
    BlockCandidate* heap   = nullptr;
    std::size_t     cap    = 0u;
    std::size_t     size   = 0u;
    float           thresh = -std::numeric_limits<float>::infinity();

    inline void push(float score, uint32_t block_id) noexcept {
        if (cap == 0u) return;
        if (size < cap) {
            const BlockCandidate cand{score, block_id};
            heap[size] = cand;
            min_heap_sift_up(heap, size);
            ++size;
            if (size == cap) thresh = heap[0].score;
        } else if (score >= thresh) {
            const BlockCandidate cand{score, block_id};
            if (is_better_candidate(cand, heap[0])) {
                heap[0] = cand;
                min_heap_sift_down(heap, size, 0u);
                thresh = heap[0].score;
            }
        }
    }
};

// Exact O(n) threshold-based Top-M extraction from a contiguous score slice
// [begin, end) stored hot in L1D/L2 cache (eliminates heap-sift storms for large M).
// Produces the exact same top-M set (score DESC, block_id ASC) as StreamingTopM.
inline std::size_t select_top_m_from_slice(
    const float*    scores,
    std::size_t     begin,
    std::size_t     count,
    std::size_t     m_cap,
    float*          pivot_scratch,
    BlockCandidate* out_cands) noexcept
{
    if (count == 0u || m_cap == 0u) return 0u;
    if (count <= m_cap) {
        for (std::size_t i = 0u; i < count; ++i) {
            out_cands[i] = BlockCandidate{scores[i], static_cast<uint32_t>(begin + i)};
        }
        return count;
    }

    std::memcpy(pivot_scratch, scores, count * sizeof(float));
    std::nth_element(
        pivot_scratch,
        pivot_scratch + static_cast<std::ptrdiff_t>(m_cap - 1u),
        pivot_scratch + static_cast<std::ptrdiff_t>(count),
        std::greater<float>{});
    const float tau = pivot_scratch[m_cap - 1u];

    std::size_t gt_cnt = 0u;
    for (std::size_t i = 0u; i < count; ++i) {
        if (scores[i] > tau) {
            out_cands[gt_cnt++] = BlockCandidate{scores[i], static_cast<uint32_t>(begin + i)};
        }
    }
    if (gt_cnt < m_cap) {
        // Ascending scan naturally breaks ties by lowest block_id first.
        for (std::size_t i = 0u; i < count && gt_cnt < m_cap; ++i) {
            if (scores[i] == tau) {
                out_cands[gt_cnt++] = BlockCandidate{tau, static_cast<uint32_t>(begin + i)};
            }
        }
    }
    return gt_cnt;
}

// ============================================================================
// Block Range Scan Implementations (Scalar, AVX2, AVX-512, AVX-512-VNNI)
// ============================================================================

inline void scan_range_scalar(
    const uint8_t*        centroids,
    const BlockMeta*      meta,
    const DiagVar8*       dvar_base,
    std::size_t           begin,
    std::size_t           end,
    const QuantizedQuery& qq,
    const ScanConfig&     cfg,
    float                 q_norm_alpha,
    float                 riv2_coeff,
    StreamingTopM&        topk,
    float*                out_scores_base,
    std::size_t           out_scores_offset,
    bool                  push_heap,
    uint32_t&             out_active,
    uint32_t&             out_forced) noexcept
{
    uint32_t active = 0u;
    uint32_t forced = 0u;
    for (std::size_t b = begin; b < end; ++b) {
        const BlockMeta m = meta[b];
        const bool is_forced = (m.flags & (kFlagVaultedInf | kFlagSinkPin | kFlagDirty)) != 0u ||
                               (cfg.force_partial_active && (m.flags & kFlagPartial) != 0u);
        if (m.valid_count > 0u || is_forced) ++active;
        if (is_forced) ++forced;

        const int32_t dot_i32 = dot_bias128_scalar(centroids + b * kHeadDim, qq.q_i8, qq.q_i8_sum);
        const DiagVar8* dv = (dvar_base != nullptr) ? (dvar_base + b) : nullptr;
        const float sc = finalize_block_score(dot_i32, m, dv, qq, cfg, q_norm_alpha, riv2_coeff);
        if (out_scores_base != nullptr) out_scores_base[b - out_scores_offset] = sc;
        if (push_heap) topk.push(sc, static_cast<uint32_t>(b));
    }
    out_active = active;
    out_forced = forced;
}

#if NC_VCW2_HAS_AVX2
inline void scan_range_avx2(
    const uint8_t*        centroids,
    const BlockMeta*      meta,
    const DiagVar8*       dvar_base,
    std::size_t           begin,
    std::size_t           end,
    const QuantizedQuery& qq,
    const ScanConfig&     cfg,
    float                 q_norm_alpha,
    float                 riv2_coeff,
    StreamingTopM&        topk,
    float*                out_scores_base,
    std::size_t           out_scores_offset,
    bool                  push_heap,
    uint32_t&             out_active,
    uint32_t&             out_forced) noexcept
{
    uint32_t active = 0u;
    uint32_t forced = 0u;
    constexpr std::size_t kPrefetchBlocks = 16u;
    for (std::size_t b = begin; b < end; ++b) {
        if (b + kPrefetchBlocks < end) {
            prefetch_t0(centroids + (b + kPrefetchBlocks) * kHeadDim);
            prefetch_t0(centroids + (b + kPrefetchBlocks) * kHeadDim + 64u);
            if (((b + kPrefetchBlocks) & 7u) == 0u) {
                prefetch_t0(meta + b + kPrefetchBlocks);
            }
        }
        const BlockMeta m = meta[b];
        const bool is_forced = (m.flags & (kFlagVaultedInf | kFlagSinkPin | kFlagDirty)) != 0u ||
                               (cfg.force_partial_active && (m.flags & kFlagPartial) != 0u);
        if (m.valid_count > 0u || is_forced) ++active;
        if (is_forced) ++forced;

        const int32_t dot_i32 = dot_bias128_avx2(centroids + b * kHeadDim, qq.q_i8);
        const DiagVar8* dv = (dvar_base != nullptr) ? (dvar_base + b) : nullptr;
        const float sc = finalize_block_score(dot_i32, m, dv, qq, cfg, q_norm_alpha, riv2_coeff);
        if (out_scores_base != nullptr) out_scores_base[b - out_scores_offset] = sc;
        if (push_heap) topk.push(sc, static_cast<uint32_t>(b));
    }
    out_active = active;
    out_forced = forced;
}
#endif

#if NC_VCW2_HAS_AVX512
inline void scan_range_avx512(
    const uint8_t*        centroids,
    const BlockMeta*      meta,
    const DiagVar8*       dvar_base,
    std::size_t           begin,
    std::size_t           end,
    const QuantizedQuery& qq,
    const ScanConfig&     cfg,
    float                 q_norm_alpha,
    float                 riv2_coeff,
    StreamingTopM&        topk,
    float*                out_scores_base,
    std::size_t           out_scores_offset,
    bool                  push_heap,
    uint32_t&             out_active,
    uint32_t&             out_forced) noexcept
{
    const __m512i q0 = _mm512_load_si512(reinterpret_cast<const void*>(qq.q_i8));
    const __m512i q1 = _mm512_load_si512(reinterpret_cast<const void*>(qq.q_i8 + 64u));
    const __m512i q0_lo = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(q0));
    const __m512i q0_hi = _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(q0, 1));
    const __m512i q1_lo = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(q1));
    const __m512i q1_hi = _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(q1, 1));

    uint32_t active = 0u;
    uint32_t forced = 0u;
    constexpr std::size_t kPrefetchBlocks = 16u;
    for (std::size_t b = begin; b < end; ++b) {
        if (b + kPrefetchBlocks < end) {
            prefetch_t0(centroids + (b + kPrefetchBlocks) * kHeadDim);
            prefetch_t0(centroids + (b + kPrefetchBlocks) * kHeadDim + 64u);
            if (((b + kPrefetchBlocks) & 7u) == 0u) {
                prefetch_t0(meta + b + kPrefetchBlocks);
            }
        }
        const BlockMeta m = meta[b];
        const bool is_forced = (m.flags & (kFlagVaultedInf | kFlagSinkPin | kFlagDirty)) != 0u ||
                               (cfg.force_partial_active && (m.flags & kFlagPartial) != 0u);
        if (m.valid_count > 0u || is_forced) ++active;
        if (is_forced) ++forced;

        const int32_t dot_i32 = dot_bias128_avx512(
            centroids + b * kHeadDim, q0_lo, q0_hi, q1_lo, q1_hi);
        const DiagVar8* dv = (dvar_base != nullptr) ? (dvar_base + b) : nullptr;
        const float sc = finalize_block_score(dot_i32, m, dv, qq, cfg, q_norm_alpha, riv2_coeff);
        if (out_scores_base != nullptr) out_scores_base[b - out_scores_offset] = sc;
        if (push_heap) topk.push(sc, static_cast<uint32_t>(b));
    }
    out_active = active;
    out_forced = forced;
}
#endif

#if NC_VCW2_HAS_AVX512_VNNI
inline void scan_range_avx512_vnni(
    const uint8_t*        centroids,
    const BlockMeta*      meta,
    const DiagVar8*       dvar_base,
    std::size_t           begin,
    std::size_t           end,
    const QuantizedQuery& qq,
    const ScanConfig&     cfg,
    float                 q_norm_alpha,
    float                 riv2_coeff,
    StreamingTopM&        topk,
    float*                out_scores_base,
    std::size_t           out_scores_offset,
    bool                  push_heap,
    uint32_t&             out_active,
    uint32_t&             out_forced) noexcept
{
    const __m512i q0 = _mm512_load_si512(reinterpret_cast<const void*>(qq.q_i8));
    const __m512i q1 = _mm512_load_si512(reinterpret_cast<const void*>(qq.q_i8 + 64u));
    const int32_t q_bias = qq.q_i8_sum * 128;
    const __m128i qb_v = _mm_set1_epi32(q_bias);
    const __m512i zero = _mm512_setzero_si512();
    const bool fast_cert =
        (cfg.mode == ScanMode::CertifiedUpperBound || cfg.mode == ScanMode::CentroidOnly) &&
        !cfg.force_partial_active &&
        !cfg.include_q_quant_slack &&
        !qq.non_finite;
    const bool is_cert_only = (cfg.mode == ScanMode::CentroidOnly);
    const float q_sc = qq.q_scale;

    uint32_t active = 0u;
    uint32_t forced = 0u;
    float thresh = topk.thresh;
    std::size_t b = begin;

    // 4x unrolled Zen 4 V-Cache streaming path with 4-way vectorized horizontal reduce.
    // Max |sum(mu_u8 * q_i8)| = 4.15M << INT32_MAX, so integer reduction order is exact.
    for (; b + 4u <= end; b += 4u) {
        const uint8_t* c0 = centroids + (b + 0u) * kHeadDim;
        const uint8_t* c1 = centroids + (b + 1u) * kHeadDim;
        const uint8_t* c2 = centroids + (b + 2u) * kHeadDim;
        const uint8_t* c3 = centroids + (b + 3u) * kHeadDim;

        __m512i a0 = _mm512_dpbusd_epi32(zero, _mm512_load_si512(c0), q0);
        __m512i a1 = _mm512_dpbusd_epi32(zero, _mm512_load_si512(c1), q0);
        __m512i a2 = _mm512_dpbusd_epi32(zero, _mm512_load_si512(c2), q0);
        __m512i a3 = _mm512_dpbusd_epi32(zero, _mm512_load_si512(c3), q0);

        a0 = _mm512_dpbusd_epi32(a0, _mm512_load_si512(c0 + 64u), q1);
        a1 = _mm512_dpbusd_epi32(a1, _mm512_load_si512(c1 + 64u), q1);
        a2 = _mm512_dpbusd_epi32(a2, _mm512_load_si512(c2 + 64u), q1);
        a3 = _mm512_dpbusd_epi32(a3, _mm512_load_si512(c3 + 64u), q1);

        const __m512i s01 = _mm512_add_epi32(
            _mm512_unpacklo_epi32(a0, a1), _mm512_unpackhi_epi32(a0, a1));
        const __m512i s23 = _mm512_add_epi32(
            _mm512_unpacklo_epi32(a2, a3), _mm512_unpackhi_epi32(a2, a3));
        const __m512i s0123 = _mm512_add_epi32(
            _mm512_unpacklo_epi64(s01, s23), _mm512_unpackhi_epi64(s01, s23));
        const __m256i r256 = _mm256_add_epi32(
            _mm512_castsi512_si256(s0123), _mm512_extracti32x8_epi32(s0123, 1));
        const __m128i r128 = _mm_sub_epi32(
            _mm_add_epi32(_mm256_castsi256_si128(r256), _mm256_extracti128_si256(r256, 1)),
            qb_v);

        alignas(16) int32_t d[4];
        _mm_store_si128(reinterpret_cast<__m128i*>(d), r128);

        if (fast_cert && out_scores_base == nullptr && push_heap) {
            float scs[4];
            bool any_hit = false;
            for (std::size_t k = 0u; k < 4u; ++k) {
                const BlockMeta m = meta[b + k];
                float sc = -std::numeric_limits<float>::infinity();
                if (__builtin_expect(m.flags == 0u && m.valid_count != 0u, 1)) {
                    ++active;
                    const float b_sc = fp16_bits_to_f32(m.scale_f16);
                    if (__builtin_expect(std::isfinite(b_sc), 1)) {
                        const float dot_f = static_cast<float>(d[k]) * (q_sc * b_sc);
                        if (is_cert_only) {
                            sc = dot_f;
                        } else {
                            const float b_rad = fp16_bits_to_f32(m.radius_f16);
                            sc = std::isfinite(b_rad)
                                ? (dot_f + q_norm_alpha * b_rad)
                                : std::numeric_limits<float>::infinity();
                        }
                    } else {
                        sc = std::numeric_limits<float>::infinity();
                    }
                } else {
                    const bool fl_forced = (m.flags & (kFlagVaultedInf | kFlagSinkPin | kFlagDirty)) != 0u;
                    if (m.valid_count > 0u || fl_forced) ++active;
                    if (fl_forced) {
                        ++forced;
                        sc = std::numeric_limits<float>::infinity();
                    }
                }
                scs[k] = sc;
                if (sc >= thresh) any_hit = true;
            }
            if (__builtin_expect(any_hit, 0)) {
                for (std::size_t k = 0u; k < 4u; ++k) {
                    topk.push(scs[k], static_cast<uint32_t>(b + k));
                }
                thresh = topk.thresh;
            }
        } else {
            for (std::size_t k = 0u; k < 4u; ++k) {
                const std::size_t bk = b + k;
                const BlockMeta m = meta[bk];
                const bool is_forced = (m.flags & (kFlagVaultedInf | kFlagSinkPin | kFlagDirty)) != 0u ||
                                       (cfg.force_partial_active && (m.flags & kFlagPartial) != 0u);
                if (m.valid_count > 0u || is_forced) ++active;
                if (is_forced) ++forced;
                const DiagVar8* dv = (dvar_base != nullptr) ? (dvar_base + bk) : nullptr;
                const float sc = finalize_block_score(d[k], m, dv, qq, cfg, q_norm_alpha, riv2_coeff);
                if (out_scores_base != nullptr) out_scores_base[bk - out_scores_offset] = sc;
                if (push_heap) topk.push(sc, static_cast<uint32_t>(bk));
            }
            thresh = topk.thresh;
        }
    }

    for (; b < end; ++b) {
        const BlockMeta m = meta[b];
        const bool is_forced = (m.flags & (kFlagVaultedInf | kFlagSinkPin | kFlagDirty)) != 0u ||
                               (cfg.force_partial_active && (m.flags & kFlagPartial) != 0u);
        if (m.valid_count > 0u || is_forced) ++active;
        if (is_forced) ++forced;

        const int32_t dot_i32 = dot_bias128_avx512_vnni(
            centroids + b * kHeadDim, q0, q1, q_bias);
        const DiagVar8* dv = (dvar_base != nullptr) ? (dvar_base + b) : nullptr;
        const float sc = finalize_block_score(dot_i32, m, dv, qq, cfg, q_norm_alpha, riv2_coeff);
        if (out_scores_base != nullptr) out_scores_base[b - out_scores_offset] = sc;
        if (push_heap) topk.push(sc, static_cast<uint32_t>(b));
    }
    out_active = active;
    out_forced = forced;
}
#endif

inline void dispatch_scan_range(
    SimdBackend           backend,
    const uint8_t*        centroids,
    const BlockMeta*      meta,
    const DiagVar8*       dvar_base,
    std::size_t           begin,
    std::size_t           end,
    const QuantizedQuery& qq,
    const ScanConfig&     cfg,
    float                 q_norm_alpha,
    float                 riv2_coeff,
    StreamingTopM&        topk,
    float*                out_scores_base,
    std::size_t           out_scores_offset,
    bool                  push_heap,
    uint32_t&             out_active,
    uint32_t&             out_forced) noexcept
{
    switch (resolve_simd_backend(backend)) {
#if NC_VCW2_HAS_AVX512_VNNI
        case SimdBackend::Avx512Vnni:
            scan_range_avx512_vnni(centroids, meta, dvar_base, begin, end, qq, cfg,
                                   q_norm_alpha, riv2_coeff, topk, out_scores_base,
                                   out_scores_offset, push_heap, out_active, out_forced);
            return;
#endif
#if NC_VCW2_HAS_AVX512
        case SimdBackend::Avx512:
            scan_range_avx512(centroids, meta, dvar_base, begin, end, qq, cfg,
                              q_norm_alpha, riv2_coeff, topk, out_scores_base,
                              out_scores_offset, push_heap, out_active, out_forced);
            return;
#endif
#if NC_VCW2_HAS_AVX2
        case SimdBackend::Avx2:
            scan_range_avx2(centroids, meta, dvar_base, begin, end, qq, cfg,
                            q_norm_alpha, riv2_coeff, topk, out_scores_base,
                            out_scores_offset, push_heap, out_active, out_forced);
            return;
#endif
        case SimdBackend::Scalar:
        default:
            scan_range_scalar(centroids, meta, dvar_base, begin, end, qq, cfg,
                              q_norm_alpha, riv2_coeff, topk, out_scores_base,
                              out_scores_offset, push_heap, out_active, out_forced);
            return;
    }
}

// ============================================================================
// Exact Dot-Product Helper for Stage-2 Fine INT4 Rescoring
// ============================================================================

inline float dot_f32_128_i4_72b(const float q[kHeadDim], const uint8_t row_72b[kIdxKRowBytesI4]) noexcept {
    float g_sc[kNumGroupsI4];
    for (std::size_t g = 0u; g < kNumGroupsI4; ++g) {
        uint16_t h_sc = 0u;
        std::memcpy(&h_sc, row_72b + kPackedBytesI4 + g * 2u, sizeof(uint16_t));
        g_sc[g] = fp16_bits_to_f32(h_sc);
    }
    float total = 0.0f;
    for (std::size_t g = 0u; g < kNumGroupsI4; ++g) {
        const float sc = g_sc[g];
        const std::size_t base = g * kGroupSizeI4;
        float gdot = 0.0f;
        for (std::size_t i = 0u; i < kGroupSizeI4; i += 2u) {
            const uint8_t byte = row_72b[(base + i) >> 1];
            const float k0 = static_cast<float>(byte & 0x0Fu) - 7.5f;
            const float k1 = static_cast<float>((byte >> 4) & 0x0Fu) - 7.5f;
            gdot = std::fmaf(q[base + i + 0u], k0, gdot);
            gdot = std::fmaf(q[base + i + 1u], k1, gdot);
        }
        total = std::fmaf(gdot, sc, total);
    }
    return total;
}

} // namespace detail

// Direct public dot-product helper matching bit-exact parity across backends.
inline int32_t dot_bias128_i8(
    const uint8_t mu_u8_bias128[kHeadDim],
    const QuantizedQuery& qq,
    SimdBackend backend = SimdBackend::Auto) noexcept
{
    switch (resolve_simd_backend(backend)) {
#if NC_VCW2_HAS_AVX512_VNNI
        case SimdBackend::Avx512Vnni: {
            const __m512i q0 = _mm512_load_si512(reinterpret_cast<const void*>(qq.q_i8));
            const __m512i q1 = _mm512_load_si512(reinterpret_cast<const void*>(qq.q_i8 + 64u));
            return detail::dot_bias128_avx512_vnni(mu_u8_bias128, q0, q1, qq.q_i8_sum * 128);
        }
#endif
#if NC_VCW2_HAS_AVX512
        case SimdBackend::Avx512: {
            const __m512i q0 = _mm512_load_si512(reinterpret_cast<const void*>(qq.q_i8));
            const __m512i q1 = _mm512_load_si512(reinterpret_cast<const void*>(qq.q_i8 + 64u));
            const __m512i q0_lo = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(q0));
            const __m512i q0_hi = _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(q0, 1));
            const __m512i q1_lo = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(q1));
            const __m512i q1_hi = _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(q1, 1));
            return detail::dot_bias128_avx512(mu_u8_bias128, q0_lo, q0_hi, q1_lo, q1_hi);
        }
#endif
#if NC_VCW2_HAS_AVX2
        case SimdBackend::Avx2:
            return detail::dot_bias128_avx2(mu_u8_bias128, qq.q_i8);
#endif
        case SimdBackend::Scalar:
        default:
            return detail::dot_bias128_scalar(mu_u8_bias128, qq.q_i8, qq.q_i8_sum);
    }
}

// ============================================================================
// VCacheWave2Indexer: L3 V-Cache Block-Digest + Two-Stage & RetroInferV2 API
// ============================================================================

class VCacheWave2Indexer {
public:
    VCacheWave2Indexer() = default;

    VCacheWave2Indexer(
        std::size_t num_layers,
        std::size_t max_tokens,
        bool enable_diag_var = false,
        std::size_t max_scratch_threads = 16u,
        std::size_t max_scratch_m_blocks = 4096u)
    {
        init(num_layers, max_tokens, enable_diag_var, max_scratch_threads, max_scratch_m_blocks);
    }

    // Allocates 64 B-aligned SoA digest slabs for all layers.
    void init(
        std::size_t num_layers,
        std::size_t max_tokens,
        bool enable_diag_var = false,
        std::size_t max_scratch_threads = 16u,
        std::size_t max_scratch_m_blocks = 4096u)
    {
        if (num_layers == 0u || max_tokens == 0u) {
            throw std::invalid_argument("VCacheWave2Indexer::init: num_layers and max_tokens must be > 0");
        }
        const std::size_t blocks_per_layer = (max_tokens + kBlockTokens - 1u) / kBlockTokens;
        if (blocks_per_layer > static_cast<std::size_t>(std::numeric_limits<uint32_t>::max())) {
            throw std::invalid_argument("VCacheWave2Indexer::init: blocks_per_layer exceeds uint32");
        }

        num_layers_ = num_layers;
        max_tokens_ = max_tokens;
        blocks_per_layer_ = blocks_per_layer;
        enable_diag_var_ = enable_diag_var;

        layers_.clear();
        layers_.resize(num_layers_);
        for (std::size_t l = 0u; l < num_layers_; ++l) {
            LayerDigest& ld = layers_[l];
            ld.centroids.allocate(blocks_per_layer_ * kHeadDim, /*zero_init=*/true);
            ld.meta.allocate(blocks_per_layer_, /*zero_init=*/true);
            if (enable_diag_var_) {
                ld.diag_var.allocate(blocks_per_layer_, /*zero_init=*/true);
            }
            ld.num_tokens = 0u;
            ld.num_blocks_populated = 0u;
            ld.active_block = kNoActiveBlock;
            ld.active_dirty = false;
            ld.active_mask.fill(0u);
        }

        reserve_scan_scratch(max_scratch_threads, max_scratch_m_blocks);
    }

    // Pre-allocates per-worker Top-M scratch so hot-path scans do 0 heap allocations.
    void reserve_scan_scratch(std::size_t max_threads, std::size_t max_m_blocks) {
        const std::size_t nt = std::max<std::size_t>(1u, max_threads);
        const std::size_t mb = std::max<std::size_t>(1u, max_m_blocks);
        scratch_heaps_.resize(nt);
        for (auto& h : scratch_heaps_) {
            if (h.size() < mb) h.resize(mb);
        }
        scratch_active_.resize(nt, 0u);
        scratch_forced_.resize(nt, 0u);
        scratch_heap_sizes_.resize(nt, 0u);
        scratch_scores_.resize(nt);
        scratch_pivots_.resize(nt);
        scratch_merge_.reserve(nt * std::min<std::size_t>(mb, 4096u));
    }

    // Clears all layer digests back to empty without freeing memory.
    void reset_all() noexcept {
        for (auto& ld : layers_) {
            std::memset(ld.centroids.data(), 0, ld.centroids.bytes());
            std::fill_n(ld.meta.data(), ld.meta.size(), BlockMeta{});
            if (!ld.diag_var.empty()) {
                std::fill_n(ld.diag_var.data(), ld.diag_var.size(), DiagVar8{});
            }
            ld.num_tokens = 0u;
            ld.num_blocks_populated = 0u;
            ld.active_block = kNoActiveBlock;
            ld.active_dirty = false;
            ld.active_mask.fill(0u);
        }
    }

    // Accessors & Footprint Telemetry
    std::size_t num_layers() const noexcept { return num_layers_; }
    std::size_t max_tokens() const noexcept { return max_tokens_; }
    std::size_t blocks_per_layer() const noexcept { return blocks_per_layer_; }
    bool has_diag_var() const noexcept { return enable_diag_var_; }

    std::size_t layer_tokens(std::size_t layer) const {
        return layers_.at(layer).num_tokens;
    }

    std::size_t layer_blocks_populated(std::size_t layer) const {
        return layers_.at(layer).num_blocks_populated;
    }

    std::size_t digest_bytes_per_layer() const noexcept {
        if (layers_.empty()) return 0u;
        return layers_[0].centroids.bytes() + layers_[0].meta.bytes() + layers_[0].diag_var.bytes();
    }

    std::size_t total_digest_bytes() const noexcept {
        std::size_t total = 0u;
        for (const auto& ld : layers_) {
            total += ld.centroids.bytes() + ld.meta.bytes() + ld.diag_var.bytes();
        }
        return total;
    }

    const uint8_t* layer_centroids_u8(std::size_t layer) const {
        return layers_.at(layer).centroids.data();
    }

    const BlockMeta* layer_meta(std::size_t layer) const {
        return layers_.at(layer).meta.data();
    }

    const DiagVar8* layer_diag_var(std::size_t layer) const {
        return layers_.at(layer).diag_var.data();
    }

    void get_centroid_i8(std::size_t layer, std::size_t block_idx, int8_t out_i8[kHeadDim]) const {
        const auto& ld = layers_.at(layer);
        if (block_idx >= blocks_per_layer_) {
            throw std::out_of_range("get_centroid_i8: block_idx out of range");
        }
        const uint8_t* src = ld.centroids.data() + block_idx * kHeadDim;
        for (std::size_t d = 0u; d < kHeadDim; ++d) {
            out_i8[d] = static_cast<int8_t>(src[d] ^ 0x80u);
        }
    }

    void set_block_flag(std::size_t layer, std::size_t block_idx, uint8_t flag_mask) {
        auto& ld = layers_.at(layer);
        if (block_idx >= blocks_per_layer_) {
            throw std::out_of_range("set_block_flag: block_idx out of range");
        }
        ld.meta[block_idx].flags |= flag_mask;
    }

    // Directly writes a pre-synthesized bias-128 INT8 centroid + BlockMeta (for fast
    // synthetic benchmarks at 8M tokens without materializing 4.5 GiB of DDR5 idx_k).
    void set_block_digest_raw(
        std::size_t layer,
        std::size_t block_idx,
        const int8_t centroid_i8[kHeadDim],
        const BlockMeta& meta,
        const DiagVar8* dvar = nullptr)
    {
        auto& ld = layers_.at(layer);
        if (block_idx >= blocks_per_layer_) {
            throw std::out_of_range("set_block_digest_raw: block_idx out of range");
        }
        uint8_t* dst = ld.centroids.data() + block_idx * kHeadDim;
        for (std::size_t d = 0u; d < kHeadDim; ++d) {
            dst[d] = static_cast<uint8_t>(static_cast<uint8_t>(centroid_i8[d]) ^ 0x80u);
        }
        ld.meta[block_idx] = meta;
        if (dvar != nullptr && !ld.diag_var.empty()) {
            ld.diag_var[block_idx] = *dvar;
        }
        if (block_idx + 1u > ld.num_blocks_populated) {
            ld.num_blocks_populated = block_idx + 1u;
        }
        const std::size_t end_tok = block_idx * kBlockTokens + static_cast<std::size_t>(meta.valid_count);
        if (end_tok > ld.num_tokens) {
            ld.num_tokens = std::min(end_tok, max_tokens_);
        }
    }

    // ========================================================================
    // Block Construction from Exact 72 B/tok WHT-128 INT4 idx_k Format
    // ========================================================================

    void build_block_from_int4(
        std::size_t layer,
        std::size_t block_idx,
        const uint8_t* block_rows_72b,
        uint32_t valid_count,
        uint8_t extra_flags = kFlagNone)
    {
        LayerDigest& ld = layers_.at(layer);
        if (block_idx >= blocks_per_layer_) {
            throw std::out_of_range("build_block_from_int4: block_idx out of range");
        }
        build_block_from_int4_unlocked(layer, block_idx, block_rows_72b, valid_count, extra_flags);
        if (ld.active_block == block_idx) {
            ld.active_block = kNoActiveBlock;
            ld.active_dirty = false;
            ld.active_mask.fill(0u);
        }
        if (block_idx + 1u > ld.num_blocks_populated) {
            ld.num_blocks_populated = block_idx + 1u;
        }
        const uint32_t clamped_cnt = std::min<uint32_t>(valid_count, static_cast<uint32_t>(kBlockTokens));
        const std::size_t end_tok = block_idx * kBlockTokens + static_cast<std::size_t>(clamped_cnt);
        if (end_tok > ld.num_tokens) {
            ld.num_tokens = std::min(end_tok, max_tokens_);
        }
    }

    // Build all blocks of a layer from a contiguous [num_tokens, 72] INT4 idx_k slab.
    void build_layer_from_int4(
        std::size_t layer,
        const uint8_t* idx_k_base,
        std::size_t num_tokens,
        ParallelDispatchHook hook = ParallelDispatchHook{},
        uint8_t sink_block0_flags = kFlagNone)
    {
        LayerDigest& ld = layers_.at(layer);
        if (num_tokens > max_tokens_) {
            throw std::invalid_argument("build_layer_from_int4: num_tokens exceeds max_tokens");
        }
        ld.active_block = kNoActiveBlock;
        ld.active_dirty = false;
        ld.active_mask.fill(0u);
        ld.num_tokens = num_tokens;
        if (num_tokens == 0u) {
            ld.num_blocks_populated = 0u;
            return;
        }
        if (idx_k_base == nullptr) {
            throw std::invalid_argument("build_layer_from_int4: null idx_k_base with num_tokens > 0");
        }

        const std::size_t n_blocks = (num_tokens + kBlockTokens - 1u) / kBlockTokens;
        ld.num_blocks_populated = n_blocks;

        struct BuildCtx {
            VCacheWave2Indexer* self;
            std::size_t layer;
            const uint8_t* base;
            std::size_t num_tokens;
            uint8_t sink_flags;
        };
        BuildCtx ctx{this, layer, idx_k_base, num_tokens, sink_block0_flags};

        auto task = [](void* raw, [[maybe_unused]] std::size_t tid, std::size_t begin, std::size_t end) noexcept {
            const auto& c = *static_cast<const BuildCtx*>(raw);
            for (std::size_t b = begin; b < end; ++b) {
                const std::size_t tok_start = b * kBlockTokens;
                const uint32_t cnt = static_cast<uint32_t>(
                    std::min<std::size_t>(kBlockTokens, c.num_tokens - tok_start));
                const uint8_t extra = (b == 0u) ? c.sink_flags : kFlagNone;
                c.self->build_block_from_int4_unlocked(
                    c.layer, b, c.base + tok_start * kIdxKRowBytesI4, cnt, extra);
            }
        };

        if (hook && n_blocks >= 8u) {
            hook.fn(hook.user_ctx, n_blocks, 4u, task, &ctx);
        } else {
            task(&ctx, 0u, 0u, n_blocks);
        }
    }

    // Incremental single-token append matching exact 72 B WHT-128 INT4 idx_k format.
    // Fast O(1) buffering for the active block; auto-finalizes exact centroid/radius/variance
    // when all 128 slots fill or flush_partial == true. While un-flushed, sets kFlagDirty
    // so scans remain fail-closed safe even before flush_layer(layer) is called.
    void append_token(
        std::size_t layer,
        std::size_t tok_idx,
        const uint8_t* idx_k_72b,
        bool flush_partial = false)
    {
        LayerDigest& ld = layers_.at(layer);
        if (tok_idx >= max_tokens_) {
            throw std::out_of_range("append_token: tok_idx exceeds max_tokens");
        }
        if (idx_k_72b == nullptr) {
            throw std::invalid_argument("append_token: null idx_k_72b");
        }

        const std::size_t b = tok_idx / kBlockTokens;
        const std::size_t slot = tok_idx % kBlockTokens;

        if (tok_idx + 1u > ld.num_tokens) {
            ld.num_tokens = tok_idx + 1u;
        }
        if (b + 1u > ld.num_blocks_populated) {
            ld.num_blocks_populated = b + 1u;
        }

        // Case 1: out-of-order write into a previously flushed block -> fail-closed radius bump.
        if (ld.active_block != b && ld.meta[b].valid_count > 0u &&
            (ld.meta[b].flags & kFlagDirty) == 0u) {
            float k_f[kHeadDim];
            dequant_idx_k_72b(idx_k_72b, k_f);
            bool ok = true;
            const float b_sc = fp16_bits_to_f32(ld.meta[b].scale_f16);
            if (!std::isfinite(b_sc)) {
                ok = false;
            } else {
                const uint8_t* c_ptr = ld.centroids.data() + b * kHeadDim;
                double dist_sq = 0.0;
                double norm_sq = 0.0;
                for (std::size_t d = 0u; d < kHeadDim; ++d) {
                    if (!std::isfinite(k_f[d])) {
                        ok = false;
                        break;
                    }
                    const double mu_d = static_cast<double>(static_cast<int8_t>(c_ptr[d] ^ 0x80u)) *
                                        static_cast<double>(b_sc);
                    const double diff = static_cast<double>(k_f[d]) - mu_d;
                    dist_sq += diff * diff;
                    norm_sq += static_cast<double>(k_f[d]) * static_cast<double>(k_f[d]);
                }
                if (ok) {
                    const float new_r = static_cast<float>(
                        std::sqrt(dist_sq) + kGamma128 * std::sqrt(norm_sq));
                    const uint16_t h_new = ceil_nonneg_f32_to_fp16_bits(
                        std::nextafter(new_r, std::numeric_limits<float>::infinity()));
                    if (h_new > ld.meta[b].radius_f16) {
                        ld.meta[b].radius_f16 = h_new;
                    }
                }
            }
            if (!ok) {
                ld.meta[b].flags |= kFlagVaultedInf;
            }
            return;
        }

        // Case 2: switching to a new active block -> flush previous active block cleanly.
        if (ld.active_block != b) {
            if (ld.active_block != kNoActiveBlock && ld.active_dirty) {
                flush_active_block(ld);
            }
            ld.active_block = b;
            ld.active_dirty = false;
            ld.active_mask.fill(0u);
            std::memset(ld.active_rows.data(), 0, ld.active_rows.size());
        }

        std::memcpy(ld.active_rows.data() + slot * kIdxKRowBytesI4, idx_k_72b, kIdxKRowBytesI4);
        ld.active_mask[slot >> 6] |= (uint64_t{1} << (slot & 63u));
        ld.active_dirty = true;

        const bool full = (ld.active_mask[0] == std::numeric_limits<uint64_t>::max()) &&
                          (ld.active_mask[1] == std::numeric_limits<uint64_t>::max());
        if (full || flush_partial) {
            flush_active_block(ld);
        } else {
            ld.meta[b].flags |= (kFlagPartial | kFlagDirty);
        }
    }

    // Finalizes the buffered active partial block for a layer with exact stats.
    void flush_layer(std::size_t layer) noexcept {
        LayerDigest& ld = layers_[layer];
        if (ld.active_block != kNoActiveBlock && ld.active_dirty) {
            flush_active_block(ld);
        }
    }

    void flush_all() noexcept {
        for (std::size_t l = 0u; l < num_layers_; ++l) {
            flush_layer(l);
        }
    }

    // ========================================================================
    // Stage-1 Coarse Block Scanner + Linear-Time Top-M Selection (Sorted IDs)
    // ========================================================================

    // out_block_ids must have room for at least min(cfg.m_blocks, num_blocks).
    // Returns ScanResult with selected_blocks written strictly sorted ascending.
    // Optionally pass out_scores != nullptr (length >= num_blocks) to record all
    // raw block scores (e.g., for parity/recall tests and RetroInferV2 ablation).
    ScanResult scan_blocks(
        std::size_t          layer,
        const float          q[kHeadDim],
        const ScanConfig&    cfg,
        uint32_t*            out_block_ids,
        ParallelDispatchHook hook = ParallelDispatchHook{},
        float*               out_scores = nullptr)
    {
        const QuantizedQuery qq = quantize_query(q);
        return scan_blocks_quantized(layer, qq, cfg, out_block_ids, hook, out_scores);
    }

    ScanResult scan_blocks_quantized(
        std::size_t           layer,
        const QuantizedQuery& qq,
        const ScanConfig&     cfg,
        uint32_t*             out_block_ids,
        ParallelDispatchHook  hook = ParallelDispatchHook{},
        float*                out_scores = nullptr)
    {
        const LayerDigest& ld = layers_.at(layer);
        ScanResult res{};
        const std::size_t total_blocks = ld.num_blocks_populated;
        res.total_blocks = static_cast<uint32_t>(total_blocks);

        if (total_blocks == 0u || cfg.m_blocks == 0u || out_block_ids == nullptr) {
            return res;
        }

        const std::size_t target_m = std::min<std::size_t>(cfg.m_blocks, total_blocks);
        const std::size_t pin_recent = std::min<std::size_t>(cfg.pin_recent_blocks, target_m);
        const std::size_t scan_blocks_cnt = total_blocks - pin_recent;
        const std::size_t heap_m = target_m - pin_recent;

        const float q_norm_alpha = cfg.alpha * qq.q_norm_l2;
        const float riv2_coeff = (cfg.mode == ScanMode::RetroInferV2)
            ? (0.5f * cfg.attn_scale * cfg.variance_weight)
            : 0.0f;
        const DiagVar8* dvar_ptr =
            (cfg.mode == ScanMode::RetroInferV2 && cfg.use_diag_var_if_avail && !ld.diag_var.empty())
                ? ld.diag_var.data()
                : nullptr;

        if (heap_m > 0u && scan_blocks_cnt > 0u) {
            const std::size_t req_threads = hook ? std::max<std::size_t>(1u, hook.max_threads) : 1u;
            const bool use_parallel = hook && req_threads > 1u && scan_blocks_cnt >= 2048u;
            const std::size_t eff_threads = use_parallel ? req_threads : 1u;
            // For larger M (>= 512), branchless L1D float score pass + O(n) nth_element
            // threshold selection eliminates heap-sift storms completely while staying
            // 100% bit-exact with StreamingTopM.
            const bool use_threshold_select = (out_scores == nullptr) && (heap_m >= 512u);

            ensure_scratch_runtime(eff_threads, heap_m);
            const std::size_t max_chunk = (scan_blocks_cnt + eff_threads - 1u) / eff_threads;
            if (use_threshold_select) {
                for (std::size_t t = 0u; t < eff_threads; ++t) {
                    if (scratch_scores_[t].size() < max_chunk) scratch_scores_[t].resize(max_chunk);
                    if (scratch_pivots_[t].size() < max_chunk) scratch_pivots_[t].resize(max_chunk);
                }
            }
            for (std::size_t t = 0u; t < eff_threads; ++t) {
                scratch_active_[t] = 0u;
                scratch_forced_[t] = 0u;
            }

            if (!use_parallel) {
                detail::StreamingTopM topk{scratch_heaps_[0].data(), heap_m, 0u, -std::numeric_limits<float>::infinity()};
                std::size_t kept = 0u;
                if (use_threshold_select) {
                    float* sc_buf = scratch_scores_[0].data();
                    detail::dispatch_scan_range(
                        cfg.backend, ld.centroids.data(), ld.meta.data(), dvar_ptr,
                        0u, scan_blocks_cnt, qq, cfg, q_norm_alpha, riv2_coeff,
                        topk, sc_buf, 0u, /*push_heap=*/false, scratch_active_[0], scratch_forced_[0]);
                    kept = detail::select_top_m_from_slice(
                        sc_buf, 0u, scan_blocks_cnt, heap_m,
                        scratch_pivots_[0].data(), scratch_heaps_[0].data());
                } else {
                    detail::dispatch_scan_range(
                        cfg.backend, ld.centroids.data(), ld.meta.data(), dvar_ptr,
                        0u, scan_blocks_cnt, qq, cfg, q_norm_alpha, riv2_coeff,
                        topk, out_scores, 0u, /*push_heap=*/true, scratch_active_[0], scratch_forced_[0]);
                    kept = topk.size;
                }

                res.active_blocks = scratch_active_[0];
                res.forced_blocks = scratch_forced_[0];
                float min_sc = std::numeric_limits<float>::infinity();
                float max_sc = -std::numeric_limits<float>::infinity();
                for (std::size_t i = 0u; i < kept; ++i) {
                    const float sc = scratch_heaps_[0][i].score;
                    if (sc < min_sc) min_sc = sc;
                    if (sc > max_sc) max_sc = sc;
                    out_block_ids[i] = scratch_heaps_[0][i].block_id;
                }
                res.min_kept_score = (kept > 0u) ? min_sc : -std::numeric_limits<float>::infinity();
                res.max_kept_score = max_sc;
                res.selected_blocks = static_cast<uint32_t>(kept);
            } else {
                struct ScanCtx {
                    const uint8_t*        centroids;
                    const BlockMeta*      meta;
                    const DiagVar8*       dvar;
                    const QuantizedQuery* qq;
                    const ScanConfig*     cfg;
                    float                 q_norm_alpha;
                    float                 riv2_coeff;
                    float*                out_scores;
                    std::size_t           heap_m;
                    bool                  use_thresh;
                    std::vector<std::vector<BlockCandidate>>* heaps;
                    std::vector<std::vector<float>>* scores_l1;
                    std::vector<std::vector<float>>* pivots_l1;
                    std::vector<std::size_t>* heap_sizes;
                    std::vector<uint32_t>* active;
                    std::vector<uint32_t>* forced;
                };
                for (std::size_t t = 0u; t < eff_threads; ++t) {
                    scratch_heap_sizes_[t] = 0u;
                }
                ScanCtx ctx{
                    ld.centroids.data(), ld.meta.data(), dvar_ptr, &qq, &cfg,
                    q_norm_alpha, riv2_coeff, out_scores, heap_m, use_threshold_select,
                    &scratch_heaps_, &scratch_scores_, &scratch_pivots_,
                    &scratch_heap_sizes_, &scratch_active_, &scratch_forced_
                };

                auto task = [](void* raw, std::size_t tid, std::size_t begin, std::size_t end) noexcept {
                    auto& c = *static_cast<ScanCtx*>(raw);
                    if (tid >= c.heaps->size()) return;
                    detail::StreamingTopM topk{(*c.heaps)[tid].data(), c.heap_m, 0u, -std::numeric_limits<float>::infinity()};
                    if (c.use_thresh) {
                        const std::size_t cnt = end - begin;
                        float* sc_buf = (*c.scores_l1)[tid].data();
                        detail::dispatch_scan_range(
                            c.cfg->backend, c.centroids, c.meta, c.dvar,
                            begin, end, *c.qq, *c.cfg, c.q_norm_alpha, c.riv2_coeff,
                            topk, sc_buf, begin, /*push_heap=*/false, (*c.active)[tid], (*c.forced)[tid]);
                        (*c.heap_sizes)[tid] = detail::select_top_m_from_slice(
                            sc_buf, begin, cnt, c.heap_m,
                            (*c.pivots_l1)[tid].data(), (*c.heaps)[tid].data());
                    } else {
                        detail::dispatch_scan_range(
                            c.cfg->backend, c.centroids, c.meta, c.dvar,
                            begin, end, *c.qq, *c.cfg, c.q_norm_alpha, c.riv2_coeff,
                            topk, c.out_scores, 0u, /*push_heap=*/true, (*c.active)[tid], (*c.forced)[tid]);
                        (*c.heap_sizes)[tid] = topk.size;
                    }
                };

                const std::size_t min_chunk = std::max<std::size_t>(
                    256u, (scan_blocks_cnt + eff_threads - 1u) / eff_threads);
                hook.fn(hook.user_ctx, scan_blocks_cnt, min_chunk, task, &ctx);

                scratch_merge_.clear();
                for (std::size_t t = 0u; t < eff_threads; ++t) {
                    res.active_blocks += scratch_active_[t];
                    res.forced_blocks += scratch_forced_[t];
                    const std::size_t sz = scratch_heap_sizes_[t];
                    for (std::size_t i = 0u; i < sz; ++i) {
                        scratch_merge_.push_back(scratch_heaps_[t][i]);
                    }
                }

                const std::size_t kept = std::min<std::size_t>(heap_m, scratch_merge_.size());
                if (scratch_merge_.size() > kept) {
                    std::nth_element(
                        scratch_merge_.begin(),
                        scratch_merge_.begin() + static_cast<std::ptrdiff_t>(kept),
                        scratch_merge_.end(),
                        is_better_candidate);
                }

                float min_sc = std::numeric_limits<float>::infinity();
                float max_sc = -std::numeric_limits<float>::infinity();
                for (std::size_t i = 0u; i < kept; ++i) {
                    const float sc = scratch_merge_[i].score;
                    if (sc < min_sc) min_sc = sc;
                    if (sc > max_sc) max_sc = sc;
                    out_block_ids[i] = scratch_merge_[i].block_id;
                }
                res.min_kept_score = (kept > 0u) ? min_sc : -std::numeric_limits<float>::infinity();
                res.max_kept_score = max_sc;
                res.selected_blocks = static_cast<uint32_t>(kept);
            }
        }

        // Append pinned recent blocks (guaranteeing zero missed local-window tokens).
        if (pin_recent > 0u) {
            const std::size_t start_pin = total_blocks - pin_recent;
            for (std::size_t i = 0u; i < pin_recent; ++i) {
                const std::size_t b = start_pin + i;
                out_block_ids[res.selected_blocks++] = static_cast<uint32_t>(b);
                if (ld.meta[b].valid_count > 0u) ++res.active_blocks;
                ++res.forced_blocks;
                if (out_scores != nullptr) {
                    const int32_t dot_i32 = dot_bias128_i8(
                        ld.centroids.data() + b * kHeadDim, qq, cfg.backend);
                    const DiagVar8* dv = (dvar_ptr != nullptr) ? (dvar_ptr + b) : nullptr;
                    out_scores[b] = detail::finalize_block_score(
                        dot_i32, ld.meta[b], dv, qq, cfg, q_norm_alpha, riv2_coeff);
                }
            }
        }

        // Sort candidate block IDs ascending for sequential DDR5 idx_k page access.
        std::sort(out_block_ids, out_block_ids + res.selected_blocks);
        return res;
    }

    // Convenience: scan all layers in parallel (1 layer per worker -> 1 single barrier,
    // zero cross-thread merge, zero nth_element overhead) when hook.max_threads > 1 and
    // num_layers >= 2. Output per layer is bit-exact identical to single-thread scan_blocks.
    std::vector<ScanResult> scan_all_layers(
        const float* const*  q_per_layer,
        const ScanConfig&    cfg,
        uint32_t* const*     out_block_ids_per_layer,
        ParallelDispatchHook hook = ParallelDispatchHook{})
    {
        std::vector<ScanResult> results(num_layers_);
        if (num_layers_ == 0u) return results;

        const std::size_t req_threads = hook ? std::max<std::size_t>(1u, hook.max_threads) : 1u;
        if (!hook || req_threads <= 1u || num_layers_ < 2u) {
            for (std::size_t l = 0u; l < num_layers_; ++l) {
                results[l] = scan_blocks(l, q_per_layer[l], cfg, out_block_ids_per_layer[l], hook);
            }
            return results;
        }

        const std::size_t eff_threads = std::min(req_threads, num_layers_);
        std::size_t max_heap_m = 1u;
        for (std::size_t l = 0u; l < num_layers_; ++l) {
            const std::size_t tb = layers_[l].num_blocks_populated;
            const std::size_t tm = std::min<std::size_t>(cfg.m_blocks, tb);
            const std::size_t pr = std::min<std::size_t>(cfg.pin_recent_blocks, tm);
            max_heap_m = std::max(max_heap_m, tm - pr);
        }
        ensure_scratch_runtime(eff_threads, max_heap_m);

        struct AllLayersCtx {
            const VCacheWave2Indexer* self;
            const float* const*       qs;
            const ScanConfig*         cfg;
            uint32_t* const*          outs;
            ScanResult*               results;
            std::vector<std::vector<BlockCandidate>>* heaps;
        };
        AllLayersCtx ctx{this, q_per_layer, &cfg, out_block_ids_per_layer, results.data(), &scratch_heaps_};

        auto task = [](void* raw, std::size_t tid, std::size_t begin, std::size_t end) noexcept {
            auto& c = *static_cast<AllLayersCtx*>(raw);
            if (tid >= c.heaps->size()) return;
            BlockCandidate* heap_buf = (*c.heaps)[tid].data();
            const ScanConfig& scfg = *c.cfg;
            const float riv2_coeff = (scfg.mode == ScanMode::RetroInferV2)
                ? (0.5f * scfg.attn_scale * scfg.variance_weight)
                : 0.0f;

            for (std::size_t l = begin; l < end; ++l) {
                const LayerDigest& ld = c.self->layers_[l];
                ScanResult res{};
                const std::size_t total_blocks = ld.num_blocks_populated;
                res.total_blocks = static_cast<uint32_t>(total_blocks);
                uint32_t* out_ids = c.outs[l];
                if (total_blocks == 0u || scfg.m_blocks == 0u || out_ids == nullptr) {
                    c.results[l] = res;
                    continue;
                }

                const QuantizedQuery qq = quantize_query(c.qs[l]);
                const std::size_t target_m = std::min<std::size_t>(scfg.m_blocks, total_blocks);
                const std::size_t pin_recent = std::min<std::size_t>(scfg.pin_recent_blocks, target_m);
                const std::size_t scan_cnt = total_blocks - pin_recent;
                const std::size_t heap_m = target_m - pin_recent;
                const float q_norm_alpha = scfg.alpha * qq.q_norm_l2;
                const DiagVar8* dvar_ptr =
                    (scfg.mode == ScanMode::RetroInferV2 && scfg.use_diag_var_if_avail && !ld.diag_var.empty())
                        ? ld.diag_var.data()
                        : nullptr;

                if (heap_m > 0u && scan_cnt > 0u) {
                    detail::StreamingTopM topk{heap_buf, heap_m, 0u, -std::numeric_limits<float>::infinity()};
                    uint32_t act = 0u, frc = 0u;
                    detail::dispatch_scan_range(
                        scfg.backend, ld.centroids.data(), ld.meta.data(), dvar_ptr,
                        0u, scan_cnt, qq, scfg, q_norm_alpha, riv2_coeff,
                        topk, nullptr, 0u, /*push_heap=*/true, act, frc);
                    res.active_blocks = act;
                    res.forced_blocks = frc;
                    const std::size_t kept = topk.size;
                    float max_sc = -std::numeric_limits<float>::infinity();
                    for (std::size_t i = 0u; i < kept; ++i) {
                        if (heap_buf[i].score > max_sc) max_sc = heap_buf[i].score;
                        out_ids[i] = heap_buf[i].block_id;
                    }
                    res.min_kept_score = (kept > 0u) ? heap_buf[0].score : -std::numeric_limits<float>::infinity();
                    res.max_kept_score = max_sc;
                    res.selected_blocks = static_cast<uint32_t>(kept);
                }

                if (pin_recent > 0u) {
                    const std::size_t start_pin = total_blocks - pin_recent;
                    for (std::size_t i = 0u; i < pin_recent; ++i) {
                        const std::size_t b = start_pin + i;
                        out_ids[res.selected_blocks++] = static_cast<uint32_t>(b);
                        if (ld.meta[b].valid_count > 0u) ++res.active_blocks;
                        ++res.forced_blocks;
                    }
                }
                std::sort(out_ids, out_ids + res.selected_blocks);
                c.results[l] = res;
            }
        };

        hook.fn(hook.user_ctx, num_layers_, 1u, task, &ctx);
        return results;
    }

    // ========================================================================
    // Stage-2 Fine INT4 72 B/tok Rescore Over Selected Candidate Blocks Only
    // ========================================================================

    struct ScoredToken {
        float    score = -std::numeric_limits<float>::infinity();
        uint32_t tok_idx = std::numeric_limits<uint32_t>::max();
    };

    static inline bool is_better_token(const ScoredToken& a, const ScoredToken& b) noexcept {
        if (a.score != b.score) return a.score > b.score;
        return a.tok_idx < b.tok_idx;
    }

    std::size_t fine_rescore_blocks_int4(
        std::size_t     layer,
        const float     q[kHeadDim],
        const uint8_t*  idx_k_base,
        std::size_t     total_tokens,
        const uint32_t* candidate_blocks,
        std::size_t     num_candidate_blocks,
        std::size_t     top_k,
        uint32_t*       out_tok_ids,
        float*          out_tok_scores = nullptr) const
    {
        (void)layer;
        if (q == nullptr || idx_k_base == nullptr || candidate_blocks == nullptr ||
            num_candidate_blocks == 0u || top_k == 0u || out_tok_ids == nullptr) {
            return 0u;
        }
        std::vector<ScoredToken> heap;
        heap.reserve(top_k);

        auto sift_up = [&](std::size_t idx) noexcept {
            while (idx > 0u) {
                const std::size_t p = (idx - 1u) >> 1;
                if (is_better_token(heap[idx], heap[p])) break;
                std::swap(heap[idx], heap[p]);
                idx = p;
            }
        };
        auto sift_down = [&](std::size_t idx) noexcept {
            const std::size_t n = heap.size();
            while (true) {
                const std::size_t l = idx * 2u + 1u;
                if (l >= n) break;
                std::size_t worst = l;
                const std::size_t r = l + 1u;
                if (r < n && is_better_token(heap[worst], heap[r])) worst = r;
                if (is_better_token(heap[worst], heap[idx])) break;
                std::swap(heap[idx], heap[worst]);
                idx = worst;
            }
        };

        for (std::size_t ci = 0u; ci < num_candidate_blocks; ++ci) {
            const std::size_t b = static_cast<std::size_t>(candidate_blocks[ci]);
            const std::size_t t_begin = b * kBlockTokens;
            if (t_begin >= total_tokens) continue;
            const std::size_t t_end = std::min(total_tokens, t_begin + kBlockTokens);
            for (std::size_t t = t_begin; t < t_end; ++t) {
                if (t + 4u < t_end) {
                    detail::prefetch_t0(idx_k_base + (t + 4u) * kIdxKRowBytesI4);
                }
                const float sc = detail::dot_f32_128_i4_72b(
                    q, idx_k_base + t * kIdxKRowBytesI4);
                const ScoredToken cand{sc, static_cast<uint32_t>(t)};
                if (heap.size() < top_k) {
                    heap.push_back(cand);
                    sift_up(heap.size() - 1u);
                } else if (is_better_token(cand, heap[0])) {
                    heap[0] = cand;
                    sift_down(0u);
                }
            }
        }

        std::sort(heap.begin(), heap.end(), is_better_token);
        for (std::size_t i = 0u; i < heap.size(); ++i) {
            out_tok_ids[i] = heap[i].tok_idx;
            if (out_tok_scores != nullptr) out_tok_scores[i] = heap[i].score;
        }
        return heap.size();
    }

    // ========================================================================
    // RetroInferV2 Second-Order Taylor Tail Log-Sum-Exp Estimator
    // ========================================================================
    // For every unfetched tail block b not in sorted_selected_blocks:
    //   E_{k in b}[exp(lambda * q^T k)] ~= exp(lambda * q^T mu_b + 0.5 * lambda^2 * sum_i q_i^2 * var_{b,i})
    //   tail_lse = log( sum_{b unselected} n_b * E[exp(lambda * q^T k)] )
    // Set second_order = false to ablate against 1st-order (mean-only) estimation.
    double retroinfer_v2_tail_logsumexp(
        std::size_t     layer,
        const float     q[kHeadDim],
        const uint32_t* sorted_selected_blocks,
        std::size_t     num_selected_blocks,
        float           attn_scale = kDefaultAttnScale,
        bool            second_order = true,
        bool            use_diag_var_if_avail = true,
        SimdBackend     backend = SimdBackend::Auto) const
    {
        const LayerDigest& ld = layers_.at(layer);
        const QuantizedQuery qq = quantize_query(q);
        const std::size_t total_blocks = ld.num_blocks_populated;
        if (total_blocks == 0u || qq.non_finite) {
            return -std::numeric_limits<double>::infinity();
        }

        const DiagVar8* dvar_base =
            (second_order && use_diag_var_if_avail && !ld.diag_var.empty())
                ? ld.diag_var.data()
                : nullptr;
        const double lam = static_cast<double>(attn_scale);
        const double half_lam2 = 0.5 * lam * lam;

        double max_term = -std::numeric_limits<double>::infinity();
        double sum_exp = 0.0;
        std::size_t sel_cursor = 0u;

        for (std::size_t b = 0u; b < total_blocks; ++b) {
            while (sel_cursor < num_selected_blocks &&
                   static_cast<std::size_t>(sorted_selected_blocks[sel_cursor]) < b) {
                ++sel_cursor;
            }
            if (sel_cursor < num_selected_blocks &&
                static_cast<std::size_t>(sorted_selected_blocks[sel_cursor]) == b) {
                continue;
            }
            const BlockMeta m = ld.meta[b];
            if (m.valid_count == 0u) continue;
            const float b_sc = fp16_bits_to_f32(m.scale_f16);
            if (!std::isfinite(b_sc)) continue;

            const int32_t dot_i32 = dot_bias128_i8(
                ld.centroids.data() + b * kHeadDim, qq, backend);
            const double dot_d = static_cast<double>(dot_i32) *
                                 static_cast<double>(qq.q_scale) *
                                 static_cast<double>(b_sc);
            double z = lam * dot_d;
            if (second_order) {
                const float b_std = fp16_bits_to_f32(m.std_rms_f16);
                if (std::isfinite(b_std)) {
                    const double var_mean = static_cast<double>(b_std) * static_cast<double>(b_std);
                    double var_quad = 0.0;
                    if (dvar_base != nullptr) {
                        const double step = var_mean * (8.0 / 255.0);
                        double ws = 0.0;
                        for (std::size_t g = 0u; g < kDiagVarGroups; ++g) {
                            ws += static_cast<double>(qq.q_grp_sq[g]) *
                                  static_cast<double>(dvar_base[b].q_var[g]);
                        }
                        var_quad = ws * step;
                    } else {
                        var_quad = static_cast<double>(qq.q_norm_sq) * var_mean;
                    }
                    z += half_lam2 * var_quad;
                }
            }
            const double term = std::log(static_cast<double>(m.valid_count)) + z;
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

    // Calibrates the denominator weight factor Z_sel / (Z_sel + Z_tail) using online LSEs.
    static inline double retroinfer_v2_denominator_scale(
        double selected_lse,
        double tail_lse) noexcept
    {
        if (!std::isfinite(tail_lse)) return 1.0;
        if (!std::isfinite(selected_lse)) return 0.0;
        const double diff = tail_lse - selected_lse;
        if (diff > 700.0) return 0.0;
        if (diff < -700.0) return 1.0;
        return 1.0 / (1.0 + std::exp(diff));
    }

    // ========================================================================
    // Optional 4-Head ReLU-DSA Single-Pass Coarse Block Scan (matches Core v7)
    //   score(j) = sum_{h=0..3} w_h * max(0, q_h^T k_j)
    // ========================================================================

    ScanResult scan_blocks_relu_4head(
        std::size_t     layer,
        const float     q4[kNumHeadsDsa][kHeadDim],
        const float     w4[kNumHeadsDsa],
        uint32_t        m_blocks,
        float           alpha,
        uint32_t*       out_block_ids,
        SimdBackend     backend = SimdBackend::Auto)
    {
        const LayerDigest& ld = layers_.at(layer);
        ScanResult res{};
        const std::size_t total_blocks = ld.num_blocks_populated;
        res.total_blocks = static_cast<uint32_t>(total_blocks);
        if (total_blocks == 0u || m_blocks == 0u || out_block_ids == nullptr) return res;

        std::array<QuantizedQuery, kNumHeadsDsa> qq{};
        bool any_nonfinite = false;
        for (std::size_t h = 0u; h < kNumHeadsDsa; ++h) {
            qq[h] = quantize_query(q4[h]);
            if (qq[h].non_finite || !std::isfinite(w4[h])) any_nonfinite = true;
        }

        const std::size_t target_m = std::min<std::size_t>(m_blocks, total_blocks);
        ensure_scratch_runtime(1u, target_m);
        detail::StreamingTopM topk{scratch_heaps_[0].data(), target_m, 0u, -std::numeric_limits<float>::infinity()};

        for (std::size_t b = 0u; b < total_blocks; ++b) {
            const BlockMeta m = ld.meta[b];
            const bool is_forced = any_nonfinite ||
                                   (m.flags & (kFlagVaultedInf | kFlagSinkPin | kFlagDirty)) != 0u;
            if (m.valid_count > 0u || is_forced) ++res.active_blocks;
            if (is_forced) {
                ++res.forced_blocks;
                topk.push(std::numeric_limits<float>::infinity(), static_cast<uint32_t>(b));
                continue;
            }
            if (m.valid_count == 0u) {
                topk.push(-std::numeric_limits<float>::infinity(), static_cast<uint32_t>(b));
                continue;
            }
            const float b_sc = fp16_bits_to_f32(m.scale_f16);
            const float b_rad = fp16_bits_to_f32(m.radius_f16);
            if (!std::isfinite(b_sc) || !std::isfinite(b_rad)) {
                ++res.forced_blocks;
                topk.push(std::numeric_limits<float>::infinity(), static_cast<uint32_t>(b));
                continue;
            }
            const uint8_t* c_ptr = ld.centroids.data() + b * kHeadDim;
            float ub = 0.0f;
            for (std::size_t h = 0u; h < kNumHeadsDsa; ++h) {
                const int32_t d_i32 = dot_bias128_i8(c_ptr, qq[h], backend);
                const float mu_dot = static_cast<float>(d_i32) * (qq[h].q_scale * b_sc);
                const float rad_term = alpha * qq[h].q_norm_l2 * b_rad;
                const float q_slack = qq[h].q_err_l2 * (b_sc * kMuNormBoundFactor);
                if (w4[h] >= 0.0f) {
                    const float h_ub = std::max(0.0f, mu_dot + rad_term + q_slack);
                    ub += w4[h] * h_ub;
                } else {
                    const float h_lb = std::max(0.0f, mu_dot - rad_term - q_slack);
                    ub += w4[h] * h_lb;
                }
            }
            topk.push(ub, static_cast<uint32_t>(b));
        }

        const std::size_t kept = topk.size;
        res.min_kept_score = (kept > 0u) ? topk.heap[0].score : -std::numeric_limits<float>::infinity();
        float max_sc = -std::numeric_limits<float>::infinity();
        for (std::size_t i = 0u; i < kept; ++i) {
            if (topk.heap[i].score > max_sc) max_sc = topk.heap[i].score;
            out_block_ids[i] = topk.heap[i].block_id;
        }
        res.max_kept_score = max_sc;
        res.selected_blocks = static_cast<uint32_t>(kept);
        std::sort(out_block_ids, out_block_ids + kept);
        return res;
    }

private:
    static constexpr std::size_t kNoActiveBlock = std::numeric_limits<std::size_t>::max();

    struct LayerDigest {
        AlignedBuffer<uint8_t, kCacheLineBytes>   centroids; // [blocks_per_layer * 128]
        AlignedBuffer<BlockMeta, kCacheLineBytes> meta;      // [blocks_per_layer]
        AlignedBuffer<DiagVar8, kCacheLineBytes>  diag_var;  // optional [blocks_per_layer]
        std::size_t num_tokens = 0u;
        std::size_t num_blocks_populated = 0u;

        // Tiny per-layer active block staging buffer (9 KiB/layer = 72 KiB across 8 layers).
        std::array<uint8_t, kBlockTokens * kIdxKRowBytesI4> active_rows{};
        std::array<uint64_t, 2> active_mask{};
        std::size_t active_block = kNoActiveBlock;
        bool active_dirty = false;
    };

    void build_block_from_int4_unlocked(
        std::size_t layer,
        std::size_t block_idx,
        const uint8_t* block_rows_72b,
        uint32_t valid_count,
        uint8_t extra_flags = kFlagNone) noexcept
    {
        LayerDigest& ld = layers_[layer];
        uint8_t* dst_c = ld.centroids.data() + block_idx * kHeadDim;
        BlockMeta& dst_m = ld.meta[block_idx];
        DiagVar8* dst_v = ld.diag_var.empty() ? nullptr : (ld.diag_var.data() + block_idx);

        std::memset(dst_c, 0x80, kHeadDim); // signed 0
        dst_m = BlockMeta{};
        if (dst_v != nullptr) *dst_v = DiagVar8{};

        if (block_rows_72b == nullptr || valid_count == 0u) {
            dst_m.flags = static_cast<uint8_t>(extra_flags | (block_rows_72b == nullptr ? kFlagVaultedInf : kFlagNone));
            return;
        }

        const uint32_t count = std::min<uint32_t>(valid_count, static_cast<uint32_t>(kBlockTokens));
        uint8_t flags = extra_flags;
        if (count < static_cast<uint32_t>(kBlockTokens)) flags |= kFlagPartial;

        // Pass 1: exact FP64 mean & second moment (for diagonal variance).
        alignas(64) float decoded[kBlockTokens * kHeadDim];
        double sum_d[kHeadDim]{};
        double sum_sq_d[kHeadDim]{};
        bool any_nonfinite = false;

        for (uint32_t j = 0u; j < count; ++j) {
            float* row_f = decoded + static_cast<std::size_t>(j) * kHeadDim;
            dequant_idx_k_72b(block_rows_72b + static_cast<std::size_t>(j) * kIdxKRowBytesI4, row_f);
            for (std::size_t d = 0u; d < kHeadDim; ++d) {
                const float v = row_f[d];
                if (!std::isfinite(v)) {
                    any_nonfinite = true;
                    break;
                }
                const double dv = static_cast<double>(v);
                sum_d[d] += dv;
                sum_sq_d[d] += dv * dv;
            }
            if (any_nonfinite) break;
        }

        if (any_nonfinite) {
            dst_m.valid_count = static_cast<uint8_t>(count);
            dst_m.flags = static_cast<uint8_t>(flags | kFlagVaultedInf);
            return;
        }

        const double inv_n = 1.0 / static_cast<double>(count);
        double mu_f64[kHeadDim];
        double amax_mu = 0.0;
        for (std::size_t d = 0u; d < kHeadDim; ++d) {
            const double m = sum_d[d] * inv_n;
            mu_f64[d] = m;
            const double a = std::fabs(m);
            if (a > amax_mu) amax_mu = a;
        }

        // Quantize centroid to symmetric INT8 [-127, 127] with FP16 scale.
        uint16_t scale_h = 0u;
        float scale_rec = 0.0f;
        float mu_hat[kHeadDim]{};

        if (amax_mu > 0.0) {
            const float raw_scale = static_cast<float>(amax_mu * (1.0 / 127.0));
            scale_h = f32_to_fp16_bits(raw_scale);
            scale_rec = fp16_bits_to_f32(scale_h);
            if (!std::isfinite(scale_rec)) {
                dst_m.valid_count = static_cast<uint8_t>(count);
                dst_m.flags = static_cast<uint8_t>(flags | kFlagVaultedInf);
                return;
            }
            if (scale_rec > 0.0f) {
                const double inv_s = 1.0 / static_cast<double>(scale_rec);
                for (std::size_t d = 0u; d < kHeadDim; ++d) {
                    long qi = std::lrint(mu_f64[d] * inv_s);
                    qi = std::max<long>(-127L, std::min<long>(127L, qi));
                    const int8_t qs = static_cast<int8_t>(qi);
                    dst_c[d] = static_cast<uint8_t>(static_cast<uint8_t>(qs) ^ 0x80u);
                    mu_hat[d] = static_cast<float>(qs) * scale_rec;
                }
            } else {
                // Underflowed FP16 subnormal: keep centroid at 0; radius absorbs full norm.
                scale_h = 0u;
            }
        }

        // Pass 2: exact residual L2 radius against the QUANTIZED centroid mu_hat
        // (absorbs both intra-block spread AND INT8 centroid quantization error).
        double max_dist_sq = 0.0;
        double max_norm_sq = 0.0;
        for (uint32_t j = 0u; j < count; ++j) {
            const float* row_f = decoded + static_cast<std::size_t>(j) * kHeadDim;
            double dist_sq = 0.0;
            double norm_sq = 0.0;
            for (std::size_t d = 0u; d < kHeadDim; ++d) {
                const double v = static_cast<double>(row_f[d]);
                const double diff = v - static_cast<double>(mu_hat[d]);
                dist_sq += diff * diff;
                norm_sq += v * v;
            }
            if (dist_sq > max_dist_sq) max_dist_sq = dist_sq;
            if (norm_sq > max_norm_sq) max_norm_sq = norm_sq;
        }

        // Include Higham FP32 rounding slack + upward FP16 conversion.
        const double max_dist = std::sqrt(max_dist_sq);
        const double max_norm = std::sqrt(max_norm_sq);
        const float r_raw = static_cast<float>(max_dist + kGamma128 * max_norm);
        const float r_safe = (max_dist_sq > 0.0)
            ? std::nextafter(r_raw, std::numeric_limits<float>::infinity())
            : 0.0f;
        const uint16_t radius_h = ceil_nonneg_f32_to_fp16_bits(r_safe);

        // Diagonal variance per dim & 8-group mean variance slab.
        double var_grp[kDiagVarGroups]{};
        double var_sum = 0.0;
        for (std::size_t g = 0u; g < kDiagVarGroups; ++g) {
            const std::size_t base = g * kDiagVarGroupDim;
            double gs = 0.0;
            for (std::size_t i = 0u; i < kDiagVarGroupDim; ++i) {
                const std::size_t d = base + i;
                const double ex2 = sum_sq_d[d] * inv_n;
                const double ex = mu_f64[d];
                const double v = std::max(0.0, ex2 - ex * ex);
                gs += v;
            }
            var_grp[g] = gs * (1.0 / static_cast<double>(kDiagVarGroupDim));
            var_sum += var_grp[g];
        }
        const double var_mean = var_sum * (1.0 / static_cast<double>(kDiagVarGroups));
        const float std_rms = static_cast<float>(std::sqrt(std::max(0.0, var_mean)));
        const uint16_t std_rms_h = ceil_nonneg_f32_to_fp16_bits(std_rms);

        if (dst_v != nullptr) {
            const float std_rec = fp16_bits_to_f32(std_rms_h);
            const double var_cap = 8.0 * static_cast<double>(std_rec) * static_cast<double>(std_rec);
            if (std_rec > 0.0f && std::isfinite(std_rec) && var_cap > 0.0) {
                for (std::size_t g = 0u; g < kDiagVarGroups; ++g) {
                    const double ratio = (var_grp[g] / var_cap) * 255.0;
                    long qv = static_cast<long>(std::ceil(ratio));
                    qv = std::max<long>(0L, std::min<long>(255L, qv));
                    dst_v->q_var[g] = static_cast<uint8_t>(qv);
                }
            }
        }

        dst_m.scale_f16 = scale_h;
        dst_m.radius_f16 = radius_h;
        dst_m.std_rms_f16 = std_rms_h;
        dst_m.valid_count = static_cast<uint8_t>(count);
        dst_m.flags = flags;
    }

    void flush_active_block(LayerDigest& ld) noexcept {
        const std::size_t b = ld.active_block;
        if (b == kNoActiveBlock || !ld.active_dirty) return;
        const std::size_t layer_idx = static_cast<std::size_t>(&ld - layers_.data());

        // Check if active_mask is a contiguous prefix [0..count-1].
        uint32_t count = 0u;
        bool contiguous = true;
        for (std::size_t i = 0u; i < kBlockTokens; ++i) {
            const bool present = ((ld.active_mask[i >> 6] >> (i & 63u)) & 1u) != 0u;
            if (present) {
                if (count != i) {
                    contiguous = false;
                    break;
                }
                ++count;
            }
        }
        if (contiguous && count > 0u) {
            build_block_from_int4_unlocked(layer_idx, b, ld.active_rows.data(), count, kFlagNone);
        } else {
            // Compact sparse slots into a local temporary buffer so build_block_from_int4_unlocked
            // stays exact even for non-contiguous out-of-order block fills.
            alignas(64) uint8_t compact[kBlockTokens * kIdxKRowBytesI4];
            uint32_t n = 0u;
            for (std::size_t i = 0u; i < kBlockTokens; ++i) {
                if (((ld.active_mask[i >> 6] >> (i & 63u)) & 1u) != 0u) {
                    std::memcpy(compact + static_cast<std::size_t>(n) * kIdxKRowBytesI4,
                                ld.active_rows.data() + i * kIdxKRowBytesI4,
                                kIdxKRowBytesI4);
                    ++n;
                }
            }
            if (n > 0u) {
                build_block_from_int4_unlocked(layer_idx, b, compact, n, kFlagNone);
            }
        }
        ld.active_dirty = false;
    }

    void ensure_scratch_runtime(std::size_t threads, std::size_t m_blocks) {
        if (scratch_heaps_.size() < threads) {
            scratch_heaps_.resize(threads);
            scratch_active_.resize(threads, 0u);
            scratch_forced_.resize(threads, 0u);
            scratch_heap_sizes_.resize(threads, 0u);
            scratch_scores_.resize(threads);
            scratch_pivots_.resize(threads);
        }
        for (std::size_t t = 0u; t < threads; ++t) {
            if (scratch_heaps_[t].size() < m_blocks) {
                scratch_heaps_[t].resize(m_blocks);
            }
        }
        if (threads > 1u && scratch_merge_.capacity() < threads * m_blocks) {
            scratch_merge_.reserve(threads * m_blocks);
        }
    }

    std::size_t num_layers_ = 0u;
    std::size_t max_tokens_ = 0u;
    std::size_t blocks_per_layer_ = 0u;
    bool enable_diag_var_ = false;
    std::vector<LayerDigest> layers_;

    // Reusable zero-allocation scan scratch pools.
    std::vector<std::vector<BlockCandidate>> scratch_heaps_;
    std::vector<BlockCandidate>              scratch_merge_;
    std::vector<std::vector<float>>          scratch_scores_;
    std::vector<std::vector<float>>          scratch_pivots_;
    std::vector<uint32_t>                    scratch_active_;
    std::vector<uint32_t>                    scratch_forced_;
    std::vector<std::size_t>                 scratch_heap_sizes_;
};

} // namespace hf::nemochonk::vcache_wave2
