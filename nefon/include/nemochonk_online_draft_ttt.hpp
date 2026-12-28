#pragma once

// ============================================================================
// W28-4: CCD1-Pinned Live Online 16K Draft-Head LoRA Test-Time Trainer
// ============================================================================
// Header-only C++20, hipcc-host-safe, AVX-512 + AVX2 + scalar fallback.
//
// Core v7 Ground-Truth Geometry (matched to nemochonk_draft_head_16k.hpp):
//   * kFullVocab       = 147,456
//   * kDraftVocab      =  16,384
//   * kHiddenDim       =   3,072
//   * kSpecialPinCount =   1,000
//
// Adapter parameterization: delta_W = scale * (B @ A), scale = lora_alpha / r
//   * A : [r, D] row-major FP32 (64B aligned)
//   * B : [V, r] row-major FP32 (64B aligned)
//   * r=4:  77,824 params = 0.297 MiB FP32 weights, 0.891 MiB w/ FP32 Adam (m,v)
//   * r=8: 155,648 params = 0.594 MiB FP32 weights, 1.781 MiB w/ FP32 Adam (m,v)
//
// Free exact local gradient source:
//   Whenever Core v7 speculative verification rejects a draft token, the target
//   model has already produced the exact ground-truth target_local_id. Running
//   exact sparse sampled-softmax cross-entropy over {target, draft, Top-K} gives
//   sharp contrastive gradients at ~100x lower cost than a 16,384-way CPU softmax
//   with ZERO extra GPU forward passes and ZERO CCD0 96 MiB V-Cache pollution.
//
// Concurrency model:
//   * Lock-free SPSC ring buffer (SampleRing<256>) with zero-copy peek/consume
//     passing rejected samples from decode loop -> pinned CCD1 worker thread.
//   * Double-buffered delta_W snapshot (A_pub[2], B_pub[2] + atomic generation +
//     per-slot seqlock counter) for wait-free reader delta_logit(tok) queries.
//   * Zero heap allocations in all hot paths (push, pop, step, publish, read).
//
// Safety guard:
//   * Tracks rolling base vs pre-update (out-of-sample) vs post-update loss and
//     Top-1 draft acceptance over a fixed circular window.
//   * Immediately resets B = 0 on non-finite loss/grad or hard loss blowup.
//   * Auto-decays B toward zero on mild rolling regression and hard-resets B = 0
//     if regression persists beyond guard_patience.
// ============================================================================

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <vector>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#define NC_OTTT_X86 1
#else
#define NC_OTTT_X86 0
#endif

#if defined(__AVX512F__)
#define NC_OTTT_HAS_AVX512 1
#else
#define NC_OTTT_HAS_AVX512 0
#endif

#if defined(__AVX2__)
#define NC_OTTT_HAS_AVX2 1
#else
#define NC_OTTT_HAS_AVX2 0
#endif

#if defined(__FMA__)
#define NC_OTTT_HAS_FMA 1
#else
#define NC_OTTT_HAS_FMA 0
#endif

#if defined(__F16C__)
#define NC_OTTT_HAS_F16C 1
#else
#define NC_OTTT_HAS_F16C 0
#endif

namespace hf::nemochonk::online_ttt {

// ============================================================================
// Core v7 Ground-Truth Constants & Exact Memory Footprint Proofs
// ============================================================================

inline constexpr std::size_t kFullVocab = 147456u;
inline constexpr std::size_t kDraftVocab = 16384u;
inline constexpr std::size_t kHiddenDim = 3072u;
inline constexpr std::size_t kSpecialPinCount = 1000u;
inline constexpr std::size_t kCacheLineBytes = 64u;
inline constexpr std::size_t kDefaultRingCapacity = 256u;
inline constexpr std::size_t kDefaultMaxTopK = 32u;
inline constexpr int32_t kOovLocalId = -1;

// Sample flags
inline constexpr uint16_t kSampleFlagRejected = 1u << 0;
inline constexpr uint16_t kSampleFlagHasTargetLogit = 1u << 1;
inline constexpr uint16_t kSampleFlagHasDraftLogit = 1u << 2;
inline constexpr uint16_t kSampleFlagFp16Hidden = 1u << 3;

constexpr std::size_t lora_param_count(std::size_t rank,
                                       std::size_t hidden_dim = kHiddenDim,
                                       std::size_t draft_vocab = kDraftVocab) noexcept {
    return rank * (hidden_dim + draft_vocab);
}

constexpr std::size_t lora_weight_bytes_fp32(std::size_t rank,
                                             std::size_t hidden_dim = kHiddenDim,
                                             std::size_t draft_vocab = kDraftVocab) noexcept {
    return lora_param_count(rank, hidden_dim, draft_vocab) * sizeof(float);
}

constexpr std::size_t lora_adam_state_bytes_fp32(std::size_t rank,
                                                 std::size_t hidden_dim = kHiddenDim,
                                                 std::size_t draft_vocab = kDraftVocab) noexcept {
    // Weights + first moment m + second moment v (3x FP32 params).
    return lora_weight_bytes_fp32(rank, hidden_dim, draft_vocab) * 3u;
}

static_assert(lora_param_count(4u) == 77824u, "r=4 Core v7 draft LoRA = 77,824 params");
static_assert(lora_param_count(8u) == 155648u, "r=8 Core v7 draft LoRA = 155,648 params");
static_assert(lora_adam_state_bytes_fp32(4u) == 933888u, "r=4 FP32 Adam = 0.891 MiB");
static_assert(lora_adam_state_bytes_fp32(8u) == 1867776u, "r=8 FP32 Adam = 1.781 MiB");

// ============================================================================
// SIMD Backend Selection & Helpers
// ============================================================================

enum class SimdBackend : uint8_t {
    Auto = 0,
    Avx512 = 1,
    Avx2 = 2,
    Scalar = 3,
};

constexpr const char* simd_backend_name(SimdBackend b) noexcept {
    switch (b) {
        case SimdBackend::Auto:   return "auto";
        case SimdBackend::Avx512: return "avx512";
        case SimdBackend::Avx2:   return "avx2";
        case SimdBackend::Scalar: return "scalar";
    }
    return "unknown";
}

constexpr bool simd_backend_compiled(SimdBackend b) noexcept {
    switch (b) {
        case SimdBackend::Auto:   return true;
        case SimdBackend::Avx512: return NC_OTTT_HAS_AVX512 != 0;
        case SimdBackend::Avx2:   return NC_OTTT_HAS_AVX2 != 0;
        case SimdBackend::Scalar: return true;
    }
    return false;
}

constexpr SimdBackend resolve_simd_backend(SimdBackend req) noexcept {
    if (req == SimdBackend::Avx512 && NC_OTTT_HAS_AVX512) return SimdBackend::Avx512;
    if (req == SimdBackend::Avx2 && NC_OTTT_HAS_AVX2) return SimdBackend::Avx2;
    if (req == SimdBackend::Scalar) return SimdBackend::Scalar;
#if NC_OTTT_HAS_AVX512
    return SimdBackend::Avx512;
#elif NC_OTTT_HAS_AVX2
    return SimdBackend::Avx2;
#else
    return SimdBackend::Scalar;
#endif
}

// ============================================================================
// 64-Byte Cache-Line-Aligned RAII Buffer (C++20, hipcc-host-safe)
// ============================================================================

class AlignedFloatBuffer {
public:
    AlignedFloatBuffer() noexcept = default;

    explicit AlignedFloatBuffer(std::size_t count) {
        reset(count);
    }

    AlignedFloatBuffer(const AlignedFloatBuffer&) = delete;
    AlignedFloatBuffer& operator=(const AlignedFloatBuffer&) = delete;

    AlignedFloatBuffer(AlignedFloatBuffer&& other) noexcept
        : data_(other.data_), size_(other.size_) {
        other.data_ = nullptr;
        other.size_ = 0u;
    }

    AlignedFloatBuffer& operator=(AlignedFloatBuffer&& other) noexcept {
        if (this != &other) {
            release();
            data_ = other.data_;
            size_ = other.size_;
            other.data_ = nullptr;
            other.size_ = 0u;
        }
        return *this;
    }

    ~AlignedFloatBuffer() noexcept {
        release();
    }

    void reset(std::size_t count) {
        release();
        if (count == 0u) return;
        const std::size_t bytes = count * sizeof(float);
        data_ = static_cast<float*>(
            ::operator new(bytes, std::align_val_t{kCacheLineBytes}));
        size_ = count;
        std::memset(data_, 0, bytes);
    }

    void zero() noexcept {
        if (data_ != nullptr && size_ != 0u) {
            std::memset(data_, 0, size_ * sizeof(float));
        }
    }

    void copy_from(const AlignedFloatBuffer& src) noexcept {
        if (size_ == src.size_ && size_ != 0u) {
            std::memcpy(data_, src.data_, size_ * sizeof(float));
        }
    }

    float* data() noexcept { return data_; }
    const float* data() const noexcept { return data_; }
    std::size_t size() const noexcept { return size_; }
    bool empty() const noexcept { return size_ == 0u; }

    float& operator[](std::size_t i) noexcept { return data_[i]; }
    const float& operator[](std::size_t i) const noexcept { return data_[i]; }

private:
    void release() noexcept {
        if (data_ != nullptr) {
            ::operator delete(data_, std::align_val_t{kCacheLineBytes});
            data_ = nullptr;
            size_ = 0u;
        }
    }

    float* data_ = nullptr;
    std::size_t size_ = 0u;
};

// ============================================================================
// Portable IEEE-754 FP16 <-> FP32 Converters (+ F16C Fast Path)
// ============================================================================

inline float f16_to_f32_scalar(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) return std::bit_cast<float>(sign);
        int e = -14;
        uint32_t m = mant;
        while ((m & 0x0400u) == 0u) {
            m <<= 1;
            --e;
        }
        m &= 0x03FFu;
        return std::bit_cast<float>(
            sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13));
    }
    if (exp == 31u) {
        if (mant == 0u) return std::bit_cast<float>(sign | 0x7F800000u);
        return std::bit_cast<float>(sign | 0x7FC00000u | (mant << 13));
    }
    return std::bit_cast<float>(sign | ((exp + 112u) << 23) | (mant << 13));
}

inline uint16_t f32_to_f16_rne_scalar(float v) noexcept {
    const uint32_t x = std::bit_cast<uint32_t>(v);
    const uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
    const uint32_t exp_raw = (x >> 23) & 0xFFu;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp_raw == 0xFFu) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant != 0u ? 0x0200u : 0u));
    }
    const int32_t exp = static_cast<int32_t>(exp_raw) - 127 + 15;
    if (exp <= 0) {
        if (exp < -10) return sign;
        mant |= 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        const uint32_t half_lsb = 1u << (shift - 1u);
        const uint32_t rounded = (mant + half_lsb - 1u + ((mant >> shift) & 1u)) >> shift;
        return static_cast<uint16_t>(sign | rounded);
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    const uint32_t round_bit = (mant >> 12) & 1u;
    const uint32_t lsb = (mant >> 13) & 1u;
    uint32_t h_mant = (mant >> 13) + (round_bit & (lsb | ((mant & 0x0FFFu) != 0u)));
    int32_t h_exp = exp;
    if (h_mant == 0x0400u) {
        h_mant = 0u;
        ++h_exp;
        if (h_exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(h_exp) << 10) | h_mant);
}

inline void f16_to_f32_batch(const uint16_t* src,
                             float* dst,
                             std::size_t n,
                             SimdBackend backend = SimdBackend::Auto) noexcept {
    const SimdBackend resolved = resolve_simd_backend(backend);
    std::size_t i = 0u;
#if NC_OTTT_HAS_AVX512 && NC_OTTT_HAS_F16C
    if (resolved == SimdBackend::Avx512) {
        for (; i + 16u <= n; i += 16u) {
            const __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            const __m512 f = _mm512_cvtph_ps(h);
            _mm512_storeu_ps(dst + i, f);
        }
    }
#endif
#if NC_OTTT_HAS_AVX2 && NC_OTTT_HAS_F16C
    if (resolved == SimdBackend::Avx2 || resolved == SimdBackend::Avx512) {
        for (; i + 8u <= n; i += 8u) {
            const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
            const __m256 f = _mm256_cvtph_ps(h);
            _mm256_storeu_ps(dst + i, f);
        }
    }
#else
    (void)resolved;
#endif
    for (; i < n; ++i) {
        dst[i] = f16_to_f32_scalar(src[i]);
    }
}

inline void f32_to_f16_batch(const float* src,
                             uint16_t* dst,
                             std::size_t n,
                             SimdBackend backend = SimdBackend::Auto) noexcept {
    const SimdBackend resolved = resolve_simd_backend(backend);
    std::size_t i = 0u;
#if NC_OTTT_HAS_AVX512 && NC_OTTT_HAS_F16C
    if (resolved == SimdBackend::Avx512) {
        for (; i + 16u <= n; i += 16u) {
            const __m512 f = _mm512_loadu_ps(src + i);
            const __m256i h = _mm512_cvtps_ph(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), h);
        }
    }
#endif
#if NC_OTTT_HAS_AVX2 && NC_OTTT_HAS_F16C
    if (resolved == SimdBackend::Avx2 || resolved == SimdBackend::Avx512) {
        for (; i + 8u <= n; i += 8u) {
            const __m256 f = _mm256_loadu_ps(src + i);
            const __m128i h = _mm256_cvtps_ph(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), h);
        }
    }
#else
    (void)resolved;
#endif
    for (; i < n; ++i) {
        dst[i] = f32_to_f16_rne_scalar(src[i]);
    }
}

// ============================================================================
// Deterministic Tiny PRNG (SplitMix64 + Box-Muller) for Reproducible Init
// ============================================================================

inline uint64_t splitmix64_next(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

inline double uniform01_open(uint64_t& state) noexcept {
    // Strictly in (0, 1) using top 53 bits.
    const uint64_t bits = splitmix64_next(state) >> 11;
    return (static_cast<double>(bits) + 0.5) * (1.0 / 9007199254740992.0);
}

inline float normal_sample(uint64_t& state, float stddev) noexcept {
    const double u1 = uniform01_open(state);
    const double u2 = uniform01_open(state);
    constexpr double kTwoPi = 6.28318530717958647692;
    const double r = std::sqrt(-2.0 * std::log(u1));
    return static_cast<float>(r * std::cos(kTwoPi * u2) * static_cast<double>(stddev));
}

// ============================================================================
// SIMD Kernels: Dot Product, LoRA Projection, Fused AdamW Update, Decay
// ============================================================================

namespace detail {

#if NC_OTTT_HAS_AVX2
inline float hsum256_ps(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
    sum = _mm_add_ss(sum, _mm_shuffle_ps(sum, sum, 1));
    return _mm_cvtss_f32(sum);
}
#endif

// Scalar reference matching 16-lane blocked FMA reduction so AVX-512 vs Scalar
// achieves <1e-7 (typically 0-ULP bit-exact) parity when FMA is enabled.
inline float dot_f32_scalar(const float* a, const float* b, std::size_t n) noexcept {
    alignas(64) float lanes[16] = {};
    std::size_t i = 0u;
    for (; i + 16u <= n; i += 16u) {
        for (std::size_t k = 0u; k < 16u; ++k) {
            lanes[k] = std::fmaf(a[i + k], b[i + k], lanes[k]);
        }
    }
    float tail = 0.0f;
    for (; i < n; ++i) {
        tail = std::fmaf(a[i], b[i], tail);
    }
    // Pairwise reduction mirrors _mm512_reduce_add_ps cleanly.
    float s8[8];
    for (std::size_t k = 0u; k < 8u; ++k) s8[k] = lanes[k] + lanes[k + 8u];
    float s4[4];
    for (std::size_t k = 0u; k < 4u; ++k) s4[k] = s8[k] + s8[k + 4u];
    const float s2_0 = s4[0] + s4[2];
    const float s2_1 = s4[1] + s4[3];
    return (s2_0 + s2_1) + tail;
}

inline float dot_f32(const float* a,
                     const float* b,
                     std::size_t n,
                     SimdBackend backend) noexcept {
    const SimdBackend resolved = resolve_simd_backend(backend);
#if NC_OTTT_HAS_AVX512
    if (resolved == SimdBackend::Avx512) {
        __m512 acc = _mm512_setzero_ps();
        std::size_t i = 0u;
        for (; i + 16u <= n; i += 16u) {
            const __m512 va = _mm512_loadu_ps(a + i);
            const __m512 vb = _mm512_loadu_ps(b + i);
            acc = _mm512_fmadd_ps(va, vb, acc);
        }
        float sum = _mm512_reduce_add_ps(acc);
        for (; i < n; ++i) {
            sum = std::fmaf(a[i], b[i], sum);
        }
        return sum;
    }
#endif
#if NC_OTTT_HAS_AVX2
    if (resolved == SimdBackend::Avx2) {
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        std::size_t i = 0u;
        for (; i + 16u <= n; i += 16u) {
            const __m256 va0 = _mm256_loadu_ps(a + i);
            const __m256 vb0 = _mm256_loadu_ps(b + i);
            const __m256 va1 = _mm256_loadu_ps(a + i + 8u);
            const __m256 vb1 = _mm256_loadu_ps(b + i + 8u);
#if NC_OTTT_HAS_FMA
            acc0 = _mm256_fmadd_ps(va0, vb0, acc0);
            acc1 = _mm256_fmadd_ps(va1, vb1, acc1);
#else
            acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(va0, vb0));
            acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(va1, vb1));
#endif
        }
        float sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
        for (; i < n; ++i) {
            sum = std::fmaf(a[i], b[i], sum);
        }
        return sum;
    }
#else
    (void)resolved;
#endif
    return dot_f32_scalar(a, b, n);
}

inline float l2_norm_sq_f32(const float* x, std::size_t n, SimdBackend backend) noexcept {
    return dot_f32(x, x, n, backend);
}

// Compute z[0..Rank) = A[Rank, D] @ h[D], and optionally h_norm_sq = ||h||_2^2.
inline void project_a_h(const float* a_mat,
                        const float* h,
                        float* z_out,
                        std::size_t rank,
                        std::size_t hidden_dim,
                        float* h_norm_sq_out,
                        SimdBackend backend) noexcept {
    const SimdBackend resolved = resolve_simd_backend(backend);
#if NC_OTTT_HAS_AVX512
    if (resolved == SimdBackend::Avx512 && rank == 8u) {
        __m512 acc0 = _mm512_setzero_ps();
        __m512 acc1 = _mm512_setzero_ps();
        __m512 acc2 = _mm512_setzero_ps();
        __m512 acc3 = _mm512_setzero_ps();
        __m512 acc4 = _mm512_setzero_ps();
        __m512 acc5 = _mm512_setzero_ps();
        __m512 acc6 = _mm512_setzero_ps();
        __m512 acc7 = _mm512_setzero_ps();
        __m512 h2 = _mm512_setzero_ps();
        std::size_t c = 0u;
        for (; c + 16u <= hidden_dim; c += 16u) {
            const __m512 vh = _mm512_loadu_ps(h + c);
            h2 = _mm512_fmadd_ps(vh, vh, h2);
            acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a_mat + 0u * hidden_dim + c), vh, acc0);
            acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a_mat + 1u * hidden_dim + c), vh, acc1);
            acc2 = _mm512_fmadd_ps(_mm512_loadu_ps(a_mat + 2u * hidden_dim + c), vh, acc2);
            acc3 = _mm512_fmadd_ps(_mm512_loadu_ps(a_mat + 3u * hidden_dim + c), vh, acc3);
            acc4 = _mm512_fmadd_ps(_mm512_loadu_ps(a_mat + 4u * hidden_dim + c), vh, acc4);
            acc5 = _mm512_fmadd_ps(_mm512_loadu_ps(a_mat + 5u * hidden_dim + c), vh, acc5);
            acc6 = _mm512_fmadd_ps(_mm512_loadu_ps(a_mat + 6u * hidden_dim + c), vh, acc6);
            acc7 = _mm512_fmadd_ps(_mm512_loadu_ps(a_mat + 7u * hidden_dim + c), vh, acc7);
        }
        float z0 = _mm512_reduce_add_ps(acc0);
        float z1 = _mm512_reduce_add_ps(acc1);
        float z2 = _mm512_reduce_add_ps(acc2);
        float z3 = _mm512_reduce_add_ps(acc3);
        float z4 = _mm512_reduce_add_ps(acc4);
        float z5 = _mm512_reduce_add_ps(acc5);
        float z6 = _mm512_reduce_add_ps(acc6);
        float z7 = _mm512_reduce_add_ps(acc7);
        float hsq = _mm512_reduce_add_ps(h2);
        for (; c < hidden_dim; ++c) {
            const float hv = h[c];
            hsq = std::fmaf(hv, hv, hsq);
            z0 = std::fmaf(a_mat[0u * hidden_dim + c], hv, z0);
            z1 = std::fmaf(a_mat[1u * hidden_dim + c], hv, z1);
            z2 = std::fmaf(a_mat[2u * hidden_dim + c], hv, z2);
            z3 = std::fmaf(a_mat[3u * hidden_dim + c], hv, z3);
            z4 = std::fmaf(a_mat[4u * hidden_dim + c], hv, z4);
            z5 = std::fmaf(a_mat[5u * hidden_dim + c], hv, z5);
            z6 = std::fmaf(a_mat[6u * hidden_dim + c], hv, z6);
            z7 = std::fmaf(a_mat[7u * hidden_dim + c], hv, z7);
        }
        z_out[0] = z0; z_out[1] = z1; z_out[2] = z2; z_out[3] = z3;
        z_out[4] = z4; z_out[5] = z5; z_out[6] = z6; z_out[7] = z7;
        if (h_norm_sq_out != nullptr) *h_norm_sq_out = hsq;
        return;
    }
    if (resolved == SimdBackend::Avx512 && rank == 4u) {
        __m512 acc0 = _mm512_setzero_ps();
        __m512 acc1 = _mm512_setzero_ps();
        __m512 acc2 = _mm512_setzero_ps();
        __m512 acc3 = _mm512_setzero_ps();
        __m512 h2 = _mm512_setzero_ps();
        std::size_t c = 0u;
        for (; c + 16u <= hidden_dim; c += 16u) {
            const __m512 vh = _mm512_loadu_ps(h + c);
            h2 = _mm512_fmadd_ps(vh, vh, h2);
            acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a_mat + 0u * hidden_dim + c), vh, acc0);
            acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a_mat + 1u * hidden_dim + c), vh, acc1);
            acc2 = _mm512_fmadd_ps(_mm512_loadu_ps(a_mat + 2u * hidden_dim + c), vh, acc2);
            acc3 = _mm512_fmadd_ps(_mm512_loadu_ps(a_mat + 3u * hidden_dim + c), vh, acc3);
        }
        float z0 = _mm512_reduce_add_ps(acc0);
        float z1 = _mm512_reduce_add_ps(acc1);
        float z2 = _mm512_reduce_add_ps(acc2);
        float z3 = _mm512_reduce_add_ps(acc3);
        float hsq = _mm512_reduce_add_ps(h2);
        for (; c < hidden_dim; ++c) {
            const float hv = h[c];
            hsq = std::fmaf(hv, hv, hsq);
            z0 = std::fmaf(a_mat[0u * hidden_dim + c], hv, z0);
            z1 = std::fmaf(a_mat[1u * hidden_dim + c], hv, z1);
            z2 = std::fmaf(a_mat[2u * hidden_dim + c], hv, z2);
            z3 = std::fmaf(a_mat[3u * hidden_dim + c], hv, z3);
        }
        z_out[0] = z0; z_out[1] = z1; z_out[2] = z2; z_out[3] = z3;
        if (h_norm_sq_out != nullptr) *h_norm_sq_out = hsq;
        return;
    }
#endif
    (void)resolved;
    for (std::size_t j = 0u; j < rank; ++j) {
        z_out[j] = dot_f32(a_mat + j * hidden_dim, h, hidden_dim, backend);
    }
    if (h_norm_sq_out != nullptr) {
        *h_norm_sq_out = l2_norm_sq_f32(h, hidden_dim, backend);
    }
}

// Single-pass fused AdamW update for A[row, 0..hidden_dim):
//   g[c] = g_z_scaled * h[c]
//   w[c] *= wd_mul
//   m[c] = beta1 * m[c] + (1 - beta1) * g[c]
//   v[c] = beta2 * v[c] + (1 - beta2) * g[c]^2
//   w[c] -= step_size * m[c] / (sqrt(v[c]) * inv_sqrt_bc2 + eps)
// Algebraically identical to standard AdamW with bc1, bc2 factored cleanly:
//   step_size = lr / bc1,  inv_sqrt_bc2 = 1 / sqrt(bc2).
inline void adamw_update_a_row(float* w,
                               float* m,
                               float* v,
                               const float* h,
                               std::size_t n,
                               float g_z_scaled,
                               float beta1,
                               float one_minus_beta1,
                               float beta2,
                               float one_minus_beta2,
                               float step_size,
                               float inv_sqrt_bc2,
                               float eps,
                               float wd_mul,
                               SimdBackend backend) noexcept {
    const SimdBackend resolved = resolve_simd_backend(backend);
    std::size_t c = 0u;
#if NC_OTTT_HAS_AVX512
    if (resolved == SimdBackend::Avx512) {
        const __m512 vg_z = _mm512_set1_ps(g_z_scaled);
        const __m512 vb1 = _mm512_set1_ps(beta1);
        const __m512 v1b1 = _mm512_set1_ps(one_minus_beta1);
        const __m512 vb2 = _mm512_set1_ps(beta2);
        const __m512 v1b2 = _mm512_set1_ps(one_minus_beta2);
        const __m512 vstep = _mm512_set1_ps(step_size);
        const __m512 visbc2 = _mm512_set1_ps(inv_sqrt_bc2);
        const __m512 veps = _mm512_set1_ps(eps);
        const __m512 vwd = _mm512_set1_ps(wd_mul);
        for (; c + 16u <= n; c += 16u) {
            const __m512 g = _mm512_mul_ps(vg_z, _mm512_loadu_ps(h + c));
            const __m512 g2 = _mm512_mul_ps(g, g);
            __m512 vm = _mm512_loadu_ps(m + c);
            __m512 vv = _mm512_loadu_ps(v + c);
            __m512 vw = _mm512_loadu_ps(w + c);
            vm = _mm512_fmadd_ps(vb1, vm, _mm512_mul_ps(v1b1, g));
            vv = _mm512_fmadd_ps(vb2, vv, _mm512_mul_ps(v1b2, g2));
            const __m512 denom = _mm512_fmadd_ps(_mm512_sqrt_ps(vv), visbc2, veps);
            const __m512 upd = _mm512_div_ps(_mm512_mul_ps(vstep, vm), denom);
            vw = _mm512_fnmadd_ps(_mm512_set1_ps(1.0f), upd, _mm512_mul_ps(vw, vwd));
            _mm512_storeu_ps(m + c, vm);
            _mm512_storeu_ps(v + c, vv);
            _mm512_storeu_ps(w + c, vw);
        }
    }
#endif
#if NC_OTTT_HAS_AVX2
    if (resolved == SimdBackend::Avx2) {
        const __m256 vg_z = _mm256_set1_ps(g_z_scaled);
        const __m256 vb1 = _mm256_set1_ps(beta1);
        const __m256 v1b1 = _mm256_set1_ps(one_minus_beta1);
        const __m256 vb2 = _mm256_set1_ps(beta2);
        const __m256 v1b2 = _mm256_set1_ps(one_minus_beta2);
        const __m256 vstep = _mm256_set1_ps(step_size);
        const __m256 visbc2 = _mm256_set1_ps(inv_sqrt_bc2);
        const __m256 veps = _mm256_set1_ps(eps);
        const __m256 vwd = _mm256_set1_ps(wd_mul);
        for (; c + 8u <= n; c += 8u) {
            const __m256 g = _mm256_mul_ps(vg_z, _mm256_loadu_ps(h + c));
            const __m256 g2 = _mm256_mul_ps(g, g);
            __m256 vm = _mm256_loadu_ps(m + c);
            __m256 vv = _mm256_loadu_ps(v + c);
            __m256 vw = _mm256_loadu_ps(w + c);
#if NC_OTTT_HAS_FMA
            vm = _mm256_fmadd_ps(vb1, vm, _mm256_mul_ps(v1b1, g));
            vv = _mm256_fmadd_ps(vb2, vv, _mm256_mul_ps(v1b2, g2));
            const __m256 denom = _mm256_fmadd_ps(_mm256_sqrt_ps(vv), visbc2, veps);
#else
            vm = _mm256_add_ps(_mm256_mul_ps(vb1, vm), _mm256_mul_ps(v1b1, g));
            vv = _mm256_add_ps(_mm256_mul_ps(vb2, vv), _mm256_mul_ps(v1b2, g2));
            const __m256 denom = _mm256_add_ps(_mm256_mul_ps(_mm256_sqrt_ps(vv), visbc2), veps);
#endif
            const __m256 upd = _mm256_div_ps(_mm256_mul_ps(vstep, vm), denom);
            vw = _mm256_sub_ps(_mm256_mul_ps(vw, vwd), upd);
            _mm256_storeu_ps(m + c, vm);
            _mm256_storeu_ps(v + c, vv);
            _mm256_storeu_ps(w + c, vw);
        }
    }
#else
    (void)resolved;
#endif
    for (; c < n; ++c) {
        const float g = g_z_scaled * h[c];
        const float g2 = g * g;
        const float vm = std::fmaf(beta1, m[c], one_minus_beta1 * g);
        const float vv = std::fmaf(beta2, v[c], one_minus_beta2 * g2);
        const float denom = std::fmaf(std::sqrt(vv), inv_sqrt_bc2, eps);
        const float upd = (step_size * vm) / denom;
        m[c] = vm;
        v[c] = vv;
        w[c] = w[c] * wd_mul - upd;
    }
}

inline void scale_f32(float* x, std::size_t n, float factor, SimdBackend backend) noexcept {
    const SimdBackend resolved = resolve_simd_backend(backend);
    std::size_t i = 0u;
#if NC_OTTT_HAS_AVX512
    if (resolved == SimdBackend::Avx512) {
        const __m512 vf = _mm512_set1_ps(factor);
        for (; i + 16u <= n; i += 16u) {
            _mm512_storeu_ps(x + i, _mm512_mul_ps(_mm512_loadu_ps(x + i), vf));
        }
    }
#endif
#if NC_OTTT_HAS_AVX2
    if (resolved == SimdBackend::Avx2) {
        const __m256 vf = _mm256_set1_ps(factor);
        for (; i + 8u <= n; i += 8u) {
            _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), vf));
        }
    }
#else
    (void)resolved;
#endif
    for (; i < n; ++i) {
        x[i] *= factor;
    }
}

inline void copy_scaled_f32(const float* src,
                            float* dst,
                            std::size_t n,
                            float factor,
                            SimdBackend backend) noexcept {
    const SimdBackend resolved = resolve_simd_backend(backend);
    std::size_t i = 0u;
#if NC_OTTT_HAS_AVX512
    if (resolved == SimdBackend::Avx512) {
        const __m512 vf = _mm512_set1_ps(factor);
        for (; i + 16u <= n; i += 16u) {
            _mm512_storeu_ps(dst + i, _mm512_mul_ps(_mm512_loadu_ps(src + i), vf));
        }
    }
#endif
#if NC_OTTT_HAS_AVX2
    if (resolved == SimdBackend::Avx2) {
        const __m256 vf = _mm256_set1_ps(factor);
        for (; i + 8u <= n; i += 8u) {
            _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_loadu_ps(src + i), vf));
        }
    }
#else
    (void)resolved;
#endif
    for (; i < n; ++i) {
        dst[i] = src[i] * factor;
    }
}

inline void cpu_pause() noexcept {
#if NC_OTTT_X86
    _mm_pause();
#else
    std::this_thread::yield();
#endif
}

}  // namespace detail

// ============================================================================
// CCD1 Affinity Detection & Pinning (Ryzen 9 7950X3D + Graceful Fallback)
// ============================================================================

struct AffinityInfo {
    bool pinned = false;
    int logical_cpu = -1;
    int physical_core = -1;
    const char* method = "none";
    int err = 0;
};

namespace detail {

#if defined(__linux__)
inline bool read_text_file(const std::string& path, std::string& out) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) return false;
    std::getline(ifs, out);
    while (!out.empty() && std::isspace(static_cast<unsigned char>(out.back()))) {
        out.pop_back();
    }
    return !out.empty();
}

inline bool parse_int_strict(std::string_view s, int& out) noexcept {
    if (s.empty()) return false;
    int val = 0;
    for (char c : s) {
        if (c < '0' || c > '9') return false;
        if (val > (std::numeric_limits<int>::max() - (c - '0')) / 10) return false;
        val = val * 10 + (c - '0');
    }
    out = val;
    return true;
}

inline uint64_t parse_cache_size_bytes(std::string_view s) noexcept {
    if (s.empty()) return 0ull;
    uint64_t mult = 1ull;
    const char last = s.back();
    if (last == 'K' || last == 'k') {
        mult = 1024ull;
        s.remove_suffix(1);
    } else if (last == 'M' || last == 'm') {
        mult = 1024ull * 1024ull;
        s.remove_suffix(1);
    } else if (last == 'G' || last == 'g') {
        mult = 1024ull * 1024ull * 1024ull;
        s.remove_suffix(1);
    }
    uint64_t val = 0ull;
    for (char c : s) {
        if (c < '0' || c > '9') return 0ull;
        val = val * 10ull + static_cast<uint64_t>(c - '0');
    }
    return val * mult;
}

inline int read_core_id(int cpu) {
    std::string text;
    if (!read_text_file(
            "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/core_id", text)) {
        return cpu;
    }
    int id = cpu;
    return parse_int_strict(text, id) ? id : cpu;
}
#endif

}  // namespace detail

// Select a CCD1 (non-V-Cache, cores 8..15) logical CPU on Ryzen 9 7950X3D.
// Handles BOTH bare-metal Linux (separate sysfs L3 cache groups: 32 MiB vs
// 96 MiB V-Cache) AND Hyper-V / WSL2 (interleaved SMT pairs where physical
// core_id 8..15 maps to logical CPUs 16,18,...,30).
inline AffinityInfo detect_ccd1_cpu(std::size_t core_offset = 0u) noexcept {
    AffinityInfo info{};
#if defined(__linux__)
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(cpu_set_t), &allowed) != 0) {
        info.method = "sched_getaffinity_failed";
        info.err = errno;
        return info;
    }

    struct CpuEntry {
        int cpu = -1;
        int core_id = -1;
        std::string l3_list;
        uint64_t l3_bytes = 0ull;
    };
    std::vector<CpuEntry> online;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(cpu, &allowed)) continue;
        CpuEntry e{};
        e.cpu = cpu;
        e.core_id = detail::read_core_id(cpu);
        (void)detail::read_text_file(
            "/sys/devices/system/cpu/cpu" + std::to_string(cpu) +
                "/cache/index3/shared_cpu_list",
            e.l3_list);
        std::string l3_sz;
        if (detail::read_text_file(
                "/sys/devices/system/cpu/cpu" + std::to_string(cpu) +
                    "/cache/index3/size",
                l3_sz)) {
            e.l3_bytes = detail::parse_cache_size_bytes(l3_sz);
        }
        online.push_back(std::move(e));
    }
    if (online.empty()) {
        info.method = "no_online_cpus";
        return info;
    }

    // Strategy 1: Distinct sysfs L3 cache domains (bare-metal dual-CCD Linux).
    struct L3Group {
        std::string key;
        uint64_t bytes = 0ull;
        int min_core = std::numeric_limits<int>::max();
        std::vector<std::pair<int, int>> primaries;  // (core_id, lowest logical cpu)
    };
    std::vector<L3Group> groups;
    for (const auto& e : online) {
        if (e.l3_list.empty()) continue;
        auto it = std::find_if(groups.begin(), groups.end(),
                               [&](const L3Group& g) { return g.key == e.l3_list; });
        if (it == groups.end()) {
            L3Group g{};
            g.key = e.l3_list;
            g.bytes = e.l3_bytes;
            groups.push_back(std::move(g));
            it = groups.end() - 1;
        }
        it->min_core = std::min(it->min_core, e.core_id);
        auto pit = std::find_if(it->primaries.begin(), it->primaries.end(),
                                [&](const auto& p) { return p.first == e.core_id; });
        if (pit == it->primaries.end()) {
            it->primaries.emplace_back(e.core_id, e.cpu);
        } else if (e.cpu < pit->second) {
            pit->second = e.cpu;
        }
    }
    if (groups.size() >= 2u) {
        // Prefer smaller L3 (non-V-Cache CCD1: 32 MiB vs 96 MiB CCD0); tie-break higher core_id.
        std::sort(groups.begin(), groups.end(), [](const L3Group& a, const L3Group& b) {
            if (a.bytes != 0ull && b.bytes != 0ull && a.bytes != b.bytes) {
                return a.bytes < b.bytes;
            }
            return a.min_core > b.min_core;
        });
        auto& chosen = groups.front();
        std::sort(chosen.primaries.begin(), chosen.primaries.end());
        if (!chosen.primaries.empty()) {
            const auto& pick = chosen.primaries[core_offset % chosen.primaries.size()];
            info.logical_cpu = pick.second;
            info.physical_core = pick.first;
            info.method = "sysfs_l3_non_vcache";
            return info;
        }
    }

    // Strategy 2: Upper half of physical cores (core_id >= 8 on 16-core 7950X3D).
    // Works correctly on WSL2/Hyper-V where SMT siblings are interleaved.
    std::vector<std::pair<int, int>> upper_primaries;
    for (const auto& e : online) {
        if (e.core_id < 8 || e.core_id > 15) continue;
        auto pit = std::find_if(upper_primaries.begin(), upper_primaries.end(),
                                [&](const auto& p) { return p.first == e.core_id; });
        if (pit == upper_primaries.end()) {
            upper_primaries.emplace_back(e.core_id, e.cpu);
        } else if (e.cpu < pit->second) {
            pit->second = e.cpu;
        }
    }
    if (!upper_primaries.empty()) {
        std::sort(upper_primaries.begin(), upper_primaries.end());
        const auto& pick = upper_primaries[core_offset % upper_primaries.size()];
        info.logical_cpu = pick.second;
        info.physical_core = pick.first;
        info.method = "sysfs_core_id_8_15";
        return info;
    }

    // Strategy 3: Fallback to logical CPUs 8..15 if allowed.
    std::vector<int> fallback;
    for (const auto& e : online) {
        if (e.cpu >= 8 && e.cpu <= 15) fallback.push_back(e.cpu);
    }
    if (!fallback.empty()) {
        const int cpu = fallback[core_offset % fallback.size()];
        info.logical_cpu = cpu;
        info.physical_core = detail::read_core_id(cpu);
        info.method = "fallback_logical_8_15";
        return info;
    }

    info.method = "unpinned_fallback";
    return info;
#else
    (void)core_offset;
    info.method = "unsupported_os";
    return info;
#endif
}

inline AffinityInfo pin_current_thread_to_cpu(int logical_cpu,
                                              const char* method = "explicit_cpu") noexcept {
    AffinityInfo info{};
    info.logical_cpu = logical_cpu;
    info.method = method;
#if defined(__linux__)
    if (logical_cpu < 0 || logical_cpu >= CPU_SETSIZE) {
        info.method = "invalid_cpu_id";
        info.err = EINVAL;
        return info;
    }
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(logical_cpu, &set);
    if (sched_setaffinity(0, sizeof(cpu_set_t), &set) != 0) {
        info.err = errno;
        info.pinned = false;
        info.method = "sched_setaffinity_failed";
        return info;
    }
    info.pinned = true;
    info.physical_core = detail::read_core_id(logical_cpu);
    return info;
#else
    info.pinned = false;
    info.method = "unsupported_os";
    return info;
#endif
}

inline AffinityInfo pin_current_thread_to_ccd1(std::size_t core_offset = 0u) noexcept {
    AffinityInfo target = detect_ccd1_cpu(core_offset);
    if (target.logical_cpu < 0) return target;
    return pin_current_thread_to_cpu(target.logical_cpu, target.method);
}

// ============================================================================
// Lock-Free SPSC Ring Buffer (SampleRing<256>)
// ============================================================================

template <std::size_t HiddenDim = kHiddenDim,
          std::size_t MaxTopK = 32u,
          typename HiddenT = uint16_t>
struct alignas(kCacheLineBytes) DraftRejectSample {
    static_assert(std::is_same_v<HiddenT, uint16_t> || std::is_same_v<HiddenT, float>,
                  "HiddenT must be uint16_t (FP16) or float (FP32)");
    static_assert(HiddenDim > 0u, "HiddenDim must be positive");
    static_assert(MaxTopK > 0u && MaxTopK <= 64u, "MaxTopK must be in [1, 64]");

    using hidden_type = HiddenT;
    static constexpr std::size_t kHiddenDimValue = HiddenDim;
    static constexpr std::size_t kMaxTopKValue = MaxTopK;
    static constexpr bool kIsFp16 = std::is_same_v<HiddenT, uint16_t>;

    uint64_t step_seq = 0ull;
    int32_t target_local_id = kOovLocalId;
    int32_t draft_local_id = kOovLocalId;
    float target_base_logit = 0.0f;
    float draft_base_logit = 0.0f;
    float sample_weight = 1.0f;
    uint16_t top_k_count = 0u;
    uint16_t flags = 0u;
    std::array<int32_t, MaxTopK> top_k_ids{};
    std::array<float, MaxTopK> top_k_logits{};
    alignas(kCacheLineBytes) std::array<HiddenT, HiddenDim> h{};
};

template <std::size_t Capacity = kDefaultRingCapacity,
          std::size_t HiddenDim = kHiddenDim,
          std::size_t MaxTopK = kDefaultMaxTopK,
          typename HiddenT = uint16_t>
class SampleRing {
public:
    static_assert(Capacity >= 2u && (Capacity & (Capacity - 1u)) == 0u,
                  "SampleRing Capacity must be a power of 2 >= 2");

    using Slot = DraftRejectSample<HiddenDim, MaxTopK, HiddenT>;
    static constexpr std::size_t kCapacity = Capacity;
    static constexpr std::size_t kMask = Capacity - 1u;

    SampleRing()
        : slots_(static_cast<Slot*>(
              ::operator new(sizeof(Slot) * Capacity, std::align_val_t{kCacheLineBytes}))) {}

    SampleRing(const SampleRing&) = delete;
    SampleRing& operator=(const SampleRing&) = delete;
    SampleRing(SampleRing&&) = delete;
    SampleRing& operator=(SampleRing&&) = delete;

    ~SampleRing() noexcept {
        if (slots_ != nullptr) {
            ::operator delete(slots_, std::align_val_t{kCacheLineBytes});
            slots_ = nullptr;
        }
    }

    // Producer-only: copy a pre-built sample slot into the ring.
    bool try_push(const Slot& sample) noexcept {
        Slot* dst = reserve_slot();
        if (dst == nullptr) return false;
        std::memcpy(dst, &sample, sizeof(Slot));
        commit_slot();
        return true;
    }

    // Producer-only: push directly from decode-loop pointers (zero temp copy).
    bool try_push_raw(const HiddenT* h_ptr,
                      int32_t target_local_id,
                      int32_t draft_local_id,
                      const int32_t* top_k_ids,
                      const float* top_k_logits,
                      std::size_t top_k_count,
                      float target_base_logit = 0.0f,
                      float draft_base_logit = 0.0f,
                      uint64_t step_seq = 0ull,
                      uint16_t flags = kSampleFlagRejected,
                      float sample_weight = 1.0f) noexcept {
        if (h_ptr == nullptr) return false;
        Slot* dst = reserve_slot();
        if (dst == nullptr) return false;
        fill_metadata(*dst, target_local_id, draft_local_id, top_k_ids, top_k_logits,
                      top_k_count, target_base_logit, draft_base_logit, step_seq,
                      static_cast<uint16_t>(flags | (Slot::kIsFp16 ? kSampleFlagFp16Hidden : 0u)),
                      sample_weight);
        std::memcpy(dst->h.data(), h_ptr, HiddenDim * sizeof(HiddenT));
        commit_slot();
        return true;
    }

    // Producer-only: push FP32 hidden state (auto-converts to FP16 if HiddenT==uint16_t).
    bool try_push_f32(const float* h_f32,
                      int32_t target_local_id,
                      int32_t draft_local_id,
                      const int32_t* top_k_ids,
                      const float* top_k_logits,
                      std::size_t top_k_count,
                      float target_base_logit = 0.0f,
                      float draft_base_logit = 0.0f,
                      uint64_t step_seq = 0ull,
                      uint16_t flags = kSampleFlagRejected,
                      float sample_weight = 1.0f,
                      SimdBackend conv_backend = SimdBackend::Auto) noexcept {
        if (h_f32 == nullptr) return false;
        Slot* dst = reserve_slot();
        if (dst == nullptr) return false;
        fill_metadata(*dst, target_local_id, draft_local_id, top_k_ids, top_k_logits,
                      top_k_count, target_base_logit, draft_base_logit, step_seq,
                      static_cast<uint16_t>(flags | (Slot::kIsFp16 ? kSampleFlagFp16Hidden : 0u)),
                      sample_weight);
        if constexpr (Slot::kIsFp16) {
            f32_to_f16_batch(h_f32, dst->h.data(), HiddenDim, conv_backend);
        } else {
            (void)conv_backend;
            std::memcpy(dst->h.data(), h_f32, HiddenDim * sizeof(float));
        }
        commit_slot();
        return true;
    }

    // Consumer-only: zero-copy peek. Must be paired with consume().
    const Slot* peek() noexcept {
        const std::size_t t = tail_.load(std::memory_order_relaxed);
        if (head_cache_ == t) {
            head_cache_ = head_.load(std::memory_order_acquire);
            if (head_cache_ == t) return nullptr;
        }
        return &slots_[t & kMask];
    }

    // Consumer-only: release the slot previously returned by peek().
    void consume() noexcept {
        const std::size_t t = tail_.load(std::memory_order_relaxed);
        tail_.store(t + 1u, std::memory_order_release);
        consumed_.fetch_add(1ull, std::memory_order_relaxed);
    }

    // Consumer-only: copy pop.
    bool try_pop(Slot& out) noexcept {
        const Slot* src = peek();
        if (src == nullptr) return false;
        std::memcpy(&out, src, sizeof(Slot));
        consume();
        return true;
    }

    std::size_t size_approx() const noexcept {
        const std::size_t h = head_.load(std::memory_order_acquire);
        const std::size_t t = tail_.load(std::memory_order_acquire);
        return h >= t ? (h - t) : 0u;
    }

    bool empty_approx() const noexcept { return size_approx() == 0u; }
    uint64_t pushed() const noexcept { return pushed_.load(std::memory_order_relaxed); }
    uint64_t consumed() const noexcept { return consumed_.load(std::memory_order_relaxed); }
    uint64_t dropped() const noexcept { return dropped_.load(std::memory_order_relaxed); }

    void reset_counters() noexcept {
        pushed_.store(0ull, std::memory_order_relaxed);
        consumed_.store(0ull, std::memory_order_relaxed);
        dropped_.store(0ull, std::memory_order_relaxed);
    }

private:
    Slot* reserve_slot() noexcept {
        const std::size_t h = head_.load(std::memory_order_relaxed);
        if (h - tail_cache_ >= Capacity) {
            tail_cache_ = tail_.load(std::memory_order_acquire);
            if (h - tail_cache_ >= Capacity) {
                dropped_.fetch_add(1ull, std::memory_order_relaxed);
                return nullptr;
            }
        }
        return &slots_[h & kMask];
    }

    void commit_slot() noexcept {
        const std::size_t h = head_.load(std::memory_order_relaxed);
        head_.store(h + 1u, std::memory_order_release);
        pushed_.fetch_add(1ull, std::memory_order_relaxed);
    }

    static void fill_metadata(Slot& dst,
                              int32_t target_local_id,
                              int32_t draft_local_id,
                              const int32_t* top_k_ids,
                              const float* top_k_logits,
                              std::size_t top_k_count,
                              float target_base_logit,
                              float draft_base_logit,
                              uint64_t step_seq,
                              uint16_t flags,
                              float sample_weight) noexcept {
        dst.step_seq = step_seq;
        dst.target_local_id = target_local_id;
        dst.draft_local_id = draft_local_id;
        dst.target_base_logit = target_base_logit;
        dst.draft_base_logit = draft_base_logit;
        dst.sample_weight = sample_weight;
        dst.flags = flags;
        const std::size_t k =
            (top_k_ids != nullptr && top_k_logits != nullptr)
                ? std::min(top_k_count, MaxTopK)
                : 0u;
        dst.top_k_count = static_cast<uint16_t>(k);
        if (k > 0u) {
            std::memcpy(dst.top_k_ids.data(), top_k_ids, k * sizeof(int32_t));
            std::memcpy(dst.top_k_logits.data(), top_k_logits, k * sizeof(float));
        }
    }

    Slot* slots_ = nullptr;

    // Separate cache lines to eliminate false sharing across CCD0/CCD1.
    alignas(kCacheLineBytes) std::atomic<std::size_t> head_{0u};
    std::size_t tail_cache_ = 0u;
    std::atomic<uint64_t> pushed_{0ull};
    std::atomic<uint64_t> dropped_{0ull};

    alignas(kCacheLineBytes) std::atomic<std::size_t> tail_{0u};
    std::size_t head_cache_ = 0u;
    std::atomic<uint64_t> consumed_{0ull};
};

// ============================================================================
// Online Sparse-Contrastive Draft-Head LoRA Trainer (r = 4 / 8 / generic)
// ============================================================================

// ============================================================================
// CLS-v2 Trust-Region, Length-Invariant LR & Synaptic Habituation Law
// ============================================================================

inline constexpr std::size_t kHabituationSlots = 4096u;
inline constexpr std::size_t kHabituationWays = 4u;
inline constexpr std::size_t kHabituationSets = kHabituationSlots / kHabituationWays;
inline constexpr std::size_t kHabituationShingleLen = 8u;
static_assert(kHabituationSlots * sizeof(uint64_t) == 32768u,
              "Habituation shingle table must be exactly 32 KiB");

struct ClsV2TrustRegionConfig {
    bool enabled = false;                 // opt-in so legacy TrainerConfig{} behavior is unchanged
    bool enable_length_invariant_lr = true;
    uint32_t warmup_chunks = 4u;          // eff_lr = base_lr * min(1, warmup_chunks / active_chunks)
    uint32_t chunk_tokens = 1024u;        // token chunk denominator for active_chunks

    bool enable_habituation = true;
    float habituated_lr_scale = 0.0f;     // 0.0 => skip AdamW entirely on repeated 8-token shingle
    float low_loss_skip_tau = 0.25f;      // skip AdamW when sample CE loss < tau (<= 0 disables)

    bool enable_trust_region = true;
    float max_frob_norm = 0.15f;          // strict bound: ||scale * (B @ A)||_F <= max_frob_norm
    uint32_t gram_resync_interval = 4096u; // periodic exact FP64 G_B resync (0 disables)
};

struct ClsV2Stats {
    uint64_t habituation_skips = 0ull;
    uint64_t low_loss_skips = 0ull;
    uint64_t trust_region_clamps = 0ull;
    uint64_t total_seen_tokens = 0ull;
    uint64_t active_chunks = 1ull;
    float last_eff_lr = 0.0f;
    float last_frob_norm = 0.0f;
};

struct TrainerConfig {
    std::size_t hidden_dim = kHiddenDim;
    std::size_t draft_vocab = kDraftVocab;

    // LoRA scaling & initialization
    float lora_alpha = 0.0f;            // <= 0 defaults to float(Rank) => scale = 1.0f
    float init_a_std = 0.0f;            // <= 0 defaults to 1 / sqrt(hidden_dim)
    uint64_t seed = 0xC0DEC707BEEFCAFEull;

    // AdamW optimizer
    float lr = 2.0e-2f;
    float min_lr = 1.5e-3f;
    float lr_a_scale = 0.0f;            // <= 0 auto-scales A by sqrt(Rank)/hidden_dim (muP balance)
    float beta1 = 0.9f;
    float beta2 = 0.999f;
    float eps = 1e-8f;
    float weight_decay = 1e-4f;         // decoupled AdamW decay on A & touched B rows
    float drift_decay = 0.9995f;        // global anti-forgetting decay on all B rows per step
    float max_grad_norm = 5.0f;         // <= 0 disables clipping
    bool bias_correction_per_row = true;

    // Optional margin hinge alongside exact sparse CE (0 = pure exact CE)
    float draft_margin = 0.0f;
    float margin_weight = 0.0f;

    // Double-buffered snapshot publish cadence
    std::size_t publish_every = 32u;

    // Zero-regression safety guard
    bool guard_enabled = true;
    std::size_t guard_window = 64u;
    std::size_t guard_min_samples = 16u;
    std::size_t guard_patience = 2u;
    float max_loss_regression = 0.35f;          // unbiased loss delta (nats above base)
    float max_loss_regression_rejected = 1.50f; // rejected-only stream (accounts for selection bias)
    float max_acc_drop = 0.05f;                 // Top-1 acceptance drop on unbiased verify outcomes
    float hard_loss_limit = 30.0f;              // immediate hard reset if post_loss exceeds
    float guard_decay_factor = 0.5f;            // soft decay multiplier on mild regression
    float guard_lr_backoff = 0.7f;              // LR multiplier on rollback reset

    // W30B-CLS2: opt-in length-invariant LR, synaptic habituation & exact Frobenius trust-region
    ClsV2TrustRegionConfig cls_v2{};

    SimdBackend backend = SimdBackend::Auto;
};

struct StepResult {
    bool applied = false;
    bool skipped_invalid = false;
    bool published = false;
    bool guard_decayed = false;
    bool guard_reset = false;
    std::size_t active_candidates = 0u;
    float base_loss = 0.0f;
    float pre_loss = 0.0f;
    float post_loss = 0.0f;
    float grad_norm = 0.0f;
    bool base_top1_hit = false;
    bool pre_top1_hit = false;
    bool post_top1_hit = false;
    // W30B-CLS2 telemetry fields (default-initialized for full backward compatibility)
    bool skipped_habituated = false;
    bool skipped_low_loss = false;
    bool trust_region_clamped = false;
    float eff_lr = 0.0f;
    float frob_norm = 0.0f;
};

struct GuardStats {
    std::size_t samples_in_window = 0u;
    std::size_t unbiased_acc_samples = 0u;
    double rolling_base_loss = 0.0;
    double rolling_pre_loss = 0.0;
    double rolling_post_loss = 0.0;
    double rolling_base_top1 = 0.0;
    double rolling_pre_top1 = 0.0;
    double rolling_post_top1 = 0.0;
    double unbiased_base_top1 = 0.0;
    double unbiased_adapted_top1 = 0.0;
    uint64_t decay_events = 0ull;
    uint64_t rollback_resets = 0ull;
    uint64_t divergence_resets = 0ull;
    float current_lr = 0.0f;
};

struct MemoryFootprint {
    std::size_t param_count = 0u;
    std::size_t weight_bytes_fp32 = 0u;
    std::size_t core_adam_bytes_fp32 = 0u;     // W + m + v
    std::size_t double_buffer_bytes_fp32 = 0u; // 2x (A_pub + B_pub)
    std::size_t aux_bytes = 0u;                // row_step + guard ring + h scratch
    std::size_t total_bytes = 0u;
};

struct PublishedRef {
    const float* a = nullptr;
    const float* b = nullptr;
    std::size_t rank = 0u;
    std::size_t hidden_dim = 0u;
    std::size_t draft_vocab = 0u;
    float scale = 1.0f;
    uint64_t generation = 0ull;
    uint64_t step = 0ull;
    uint32_t slot = 0u;
    uint64_t seq = 0ull;
};

template <std::size_t Rank = 8u>
class OnlineDraftLoRA {
public:
    static_assert(Rank > 0u && Rank <= 64u, "LoRA Rank must be in [1, 64]");
    static constexpr std::size_t kRank = Rank;
    static constexpr std::size_t kMaxActive = 66u;  // MaxTopK (64) + target + draft

    explicit OnlineDraftLoRA(const TrainerConfig& cfg = TrainerConfig{})
        : cfg_(cfg),
          hidden_dim_(cfg.hidden_dim),
          draft_vocab_(cfg.draft_vocab),
          lora_scale_((cfg.lora_alpha > 0.0f ? cfg.lora_alpha : static_cast<float>(Rank)) /
                      static_cast<float>(Rank)),
          current_lr_(cfg.lr),
          a_(Rank * cfg.hidden_dim),
          b_(cfg.draft_vocab * Rank),
          m_a_(Rank * cfg.hidden_dim),
          v_a_(Rank * cfg.hidden_dim),
          m_b_(cfg.draft_vocab * Rank),
          v_b_(cfg.draft_vocab * Rank),
          row_steps_(cfg.draft_vocab, 0u),
          h_scratch_(cfg.hidden_dim),
          guard_cap_(std::max<std::size_t>(cfg.guard_window, 1u)),
          guard_base_loss_(guard_cap_, 0.0f),
          guard_pre_loss_(guard_cap_, 0.0f),
          guard_post_loss_(guard_cap_, 0.0f),
          guard_base_hit_(guard_cap_, 0u),
          guard_pre_hit_(guard_cap_, 0u),
          guard_post_hit_(guard_cap_, 0u),
          guard_unbiased_base_hit_(guard_cap_, 0u),
          guard_unbiased_adapt_hit_(guard_cap_, 0u) {
        if (hidden_dim_ == 0u || draft_vocab_ == 0u) {
            hidden_dim_ = kHiddenDim;
            draft_vocab_ = kDraftVocab;
        }
        lr_a_scale_ = (cfg_.lr_a_scale > 0.0f)
                          ? cfg_.lr_a_scale
                          : (std::sqrt(static_cast<float>(Rank)) /
                             static_cast<float>(hidden_dim_));
        pub_bufs_[0].a.reset(Rank * hidden_dim_);
        pub_bufs_[0].b.reset(draft_vocab_ * Rank);
        pub_bufs_[1].a.reset(Rank * hidden_dim_);
        pub_bufs_[1].b.reset(draft_vocab_ * Rank);
        init_weights(cfg_.seed);
        publish_snapshot_internal(/*apply_decay=*/false);
    }

    OnlineDraftLoRA(const OnlineDraftLoRA&) = delete;
    OnlineDraftLoRA& operator=(const OnlineDraftLoRA&) = delete;

    // Copy exact optimizer + weight state for parity/backend A/B unit tests.
    void copy_state_from(const OnlineDraftLoRA& src) noexcept {
        if (hidden_dim_ != src.hidden_dim_ || draft_vocab_ != src.draft_vocab_) return;
        a_.copy_from(src.a_);
        b_.copy_from(src.b_);
        m_a_.copy_from(src.m_a_);
        v_a_.copy_from(src.v_a_);
        m_b_.copy_from(src.m_b_);
        v_b_.copy_from(src.v_b_);
        row_steps_ = src.row_steps_;
        step_ = src.step_;
        steps_since_decay_ = src.steps_since_decay_;
        steps_since_publish_ = src.steps_since_publish_;
        current_lr_ = src.current_lr_;
        g_b_ = src.g_b_;
        seen_tokens_ = src.seen_tokens_;
        explicit_active_chunks_ = src.explicit_active_chunks_;
        hab_table_ = src.hab_table_;
        hab_set_cursor_ = src.hab_set_cursor_;
        shingle_ring_ = src.shingle_ring_;
        shingle_pos_ = src.shingle_pos_;
        shingle_len_ = src.shingle_len_;
        cls_v2_stats_ = src.cls_v2_stats_;
        clear_guard_window();
        publish_snapshot_internal(/*apply_decay=*/false);
    }

    void reset_adapter(bool reinit_a = false, bool reset_lr = false) noexcept {
        b_.zero();
        g_b_.fill(0.0);
        steps_since_gram_resync_ = 0u;
        cls_v2_stats_.last_frob_norm = 0.0f;
        m_a_.zero();
        v_a_.zero();
        m_b_.zero();
        v_b_.zero();
        std::fill(row_steps_.begin(), row_steps_.end(), 0u);
        if (reinit_a) {
            reseed_counter_ += 1ull;
            init_a_matrix(cfg_.seed ^ (reseed_counter_ * 0xD6E8FEB86659FD93ull));
        }
        if (reset_lr) current_lr_ = cfg_.lr;
        step_ = 0ull;
        steps_since_decay_ = 0u;
        steps_since_publish_ = 0u;
        consecutive_regressions_ = 0u;
        clear_guard_window();
        publish_snapshot_internal(/*apply_decay=*/false);
    }

    void set_backend(SimdBackend b) noexcept { cfg_.backend = b; }
    SimdBackend backend() const noexcept { return cfg_.backend; }
    SimdBackend resolved_backend() const noexcept { return resolve_simd_backend(cfg_.backend); }
    std::size_t hidden_dim() const noexcept { return hidden_dim_; }
    std::size_t draft_vocab() const noexcept { return draft_vocab_; }
    float lora_scale() const noexcept { return lora_scale_; }
    uint64_t step_count() const noexcept { return step_; }
    uint64_t skipped_oov_count() const noexcept { return skipped_oov_; }
    uint64_t published_generation() const noexcept {
        return pub_gen_.load(std::memory_order_acquire);
    }
    float current_lr() const noexcept { return current_lr_; }

    // ------------------------------------------------------------------------
    // W30B-CLS2 Trust-Region, Length-Invariant LR & Synaptic Habituation API
    // ------------------------------------------------------------------------

    void set_cls_v2_config(const ClsV2TrustRegionConfig& c) noexcept { cfg_.cls_v2 = c; }
    const ClsV2TrustRegionConfig& cls_v2_config() const noexcept { return cfg_.cls_v2; }

    void set_active_chunks(uint64_t active_chunks) noexcept {
        explicit_active_chunks_ = std::max<uint64_t>(1ull, active_chunks);
    }

    void clear_explicit_active_chunks() noexcept { explicit_active_chunks_ = 0ull; }

    void reset_habituation() noexcept {
        hab_table_.fill(0ull);
        hab_set_cursor_.fill(0u);
        shingle_ring_.fill(0);
        shingle_pos_ = 0u;
        shingle_len_ = 0u;
    }

    void reset_cls_v2_stats() noexcept {
        cls_v2_stats_ = ClsV2Stats{};
        cls_v2_stats_.active_chunks = current_active_chunks();
    }

    ClsV2Stats cls_v2_stats() const noexcept { return cls_v2_stats_; }
    uint64_t habituation_skips() const noexcept { return cls_v2_stats_.habituation_skips; }
    uint64_t low_loss_skips() const noexcept { return cls_v2_stats_.low_loss_skips; }
    uint64_t trust_region_clamps() const noexcept { return cls_v2_stats_.trust_region_clamps; }
    float last_frob_norm() const noexcept { return cls_v2_stats_.last_frob_norm; }

    float compute_effective_lr() const noexcept {
        if (!cfg_.cls_v2.enabled || !cfg_.cls_v2.enable_length_invariant_lr) {
            return current_lr_;
        }
        const float num = static_cast<float>(std::max<uint32_t>(1u, cfg_.cls_v2.warmup_chunks));
        const float den = static_cast<float>(current_active_chunks());
        return current_lr_ * std::min(1.0f, num / std::max(1.0f, den));
    }

    // Feed an arbitrary token into the 8-token rolling shingle window (zero-heap O(1)).
    // Returns the computed 64-bit shingle hash once >= 8 tokens have been observed, else 0.
    uint64_t observe_context_token(int32_t tok_id) noexcept {
        shingle_ring_[shingle_pos_] = tok_id;
        shingle_pos_ = (shingle_pos_ + 1u) % kHabituationShingleLen;
        if (shingle_len_ < kHabituationShingleLen) {
            ++shingle_len_;
            return 0ull;
        }
        return hash_current_shingle();
    }

    // Check 4-way set-associative 32 KiB shingle table; inserts on miss. Returns true if seen.
    bool check_and_mark_shingle(uint64_t raw_hash) noexcept {
        const uint64_t h = (raw_hash == 0ull) ? 1ull : raw_hash;
        const std::size_t set_idx = static_cast<std::size_t>(h & (kHabituationSets - 1u));
        const std::size_t base = set_idx * kHabituationWays;
        for (std::size_t w = 0u; w < kHabituationWays; ++w) {
            if (hab_table_[base + w] == h) return true;
        }
        const uint8_t cur = hab_set_cursor_[set_idx];
        hab_table_[base + cur] = h;
        hab_set_cursor_[set_idx] = static_cast<uint8_t>((cur + 1u) & (kHabituationWays - 1u));
        return false;
    }

    // Recompute exact FP64 G_B = B^T B (call after direct external writes to mutable_b()).
    void recompute_gram_b() noexcept {
        g_b_.fill(0.0);
        const float* bp = b_.data();
        for (std::size_t r = 0u; r < draft_vocab_; ++r) {
            const float* row = bp + r * Rank;
            for (std::size_t i = 0u; i < Rank; ++i) {
                const double ri = static_cast<double>(row[i]);
                if (ri == 0.0) continue;
                for (std::size_t j = i; j < Rank; ++j) {
                    g_b_[i * Rank + j] += ri * static_cast<double>(row[j]);
                }
            }
        }
        for (std::size_t i = 0u; i < Rank; ++i) {
            for (std::size_t j = 0u; j < i; ++j) {
                g_b_[i * Rank + j] = g_b_[j * Rank + i];
            }
        }
        steps_since_gram_resync_ = 0u;
    }

    // Exact O(r^2 * (d_in + d_out)) Frobenius norm via tr(G_B * G_A), where G_B is maintained
    // incrementally on touched rows in FP64 and G_A = A @ A^T is computed with SIMD dot_f32.
    double compute_frob_norm_sq_exact() const noexcept {
        alignas(kCacheLineBytes) double g_a[Rank * Rank];
        const float* ap = a_.data();
        for (std::size_t i = 0u; i < Rank; ++i) {
            const float* ai = ap + i * hidden_dim_;
            for (std::size_t j = i; j < Rank; ++j) {
                const double d = static_cast<double>(
                    detail::dot_f32(ai, ap + j * hidden_dim_, hidden_dim_, cfg_.backend));
                g_a[i * Rank + j] = d;
                g_a[j * Rank + i] = d;
            }
        }
        double tr = 0.0;
        for (std::size_t i = 0u; i < Rank; ++i) {
            for (std::size_t j = 0u; j < Rank; ++j) {
                tr += g_b_[i * Rank + j] * g_a[i * Rank + j];
            }
        }
        const double s = static_cast<double>(lora_scale_);
        const double val = s * s * tr;
        return val > 0.0 ? val : 0.0;
    }

    float compute_exact_frob_norm() const noexcept {
        return static_cast<float>(std::sqrt(compute_frob_norm_sq_exact()));
    }

    // Explicit trust-region enforcement: if ||scale * (B @ A)||_F > max_frob_norm,
    // symmetrically rescale A and B by sqrt(max_frob_norm / frob).
    bool enforce_trust_region(float* out_frob = nullptr) noexcept {
        const double max_f = static_cast<double>(cfg_.cls_v2.max_frob_norm);
        const double fsq = compute_frob_norm_sq_exact();
        const double frob = std::sqrt(fsq);
        if (!cfg_.cls_v2.enable_trust_region || max_f <= 0.0 || frob <= max_f || frob <= 0.0) {
            cls_v2_stats_.last_frob_norm = static_cast<float>(frob);
            if (out_frob != nullptr) *out_frob = cls_v2_stats_.last_frob_norm;
            return false;
        }
        const float alpha = static_cast<float>(std::sqrt(max_f / frob));
        detail::scale_f32(a_.data(), a_.size(), alpha, cfg_.backend);
        detail::scale_f32(b_.data(), b_.size(), alpha, cfg_.backend);
        scale_gram_b(alpha);
        // Guard against 1-ULP FP32 overshoot above max_frob_norm.
        double post_frob = std::sqrt(compute_frob_norm_sq_exact());
        if (post_frob > max_f && post_frob > 0.0) {
            const float nudge = static_cast<float>(std::sqrt((max_f * (1.0 - 1e-6)) / post_frob));
            detail::scale_f32(a_.data(), a_.size(), nudge, cfg_.backend);
            detail::scale_f32(b_.data(), b_.size(), nudge, cfg_.backend);
            scale_gram_b(nudge);
            post_frob = std::sqrt(compute_frob_norm_sq_exact());
        }
        ++cls_v2_stats_.trust_region_clamps;
        cls_v2_stats_.last_frob_norm = static_cast<float>(post_frob);
        if (out_frob != nullptr) *out_frob = cls_v2_stats_.last_frob_norm;
        return true;
    }

    float* mutable_a() noexcept { return a_.data(); }
    float* mutable_b() noexcept { return b_.data(); }
    const float* a_data() const noexcept { return a_.data(); }
    const float* b_data() const noexcept { return b_.data(); }
    const float* m_a_data() const noexcept { return m_a_.data(); }
    const float* v_a_data() const noexcept { return v_a_.data(); }
    const float* m_b_data() const noexcept { return m_b_.data(); }
    const float* v_b_data() const noexcept { return v_b_.data(); }

    MemoryFootprint memory_footprint() const noexcept {
        MemoryFootprint fp{};
        fp.param_count = lora_param_count(Rank, hidden_dim_, draft_vocab_);
        fp.weight_bytes_fp32 = lora_weight_bytes_fp32(Rank, hidden_dim_, draft_vocab_);
        fp.core_adam_bytes_fp32 = lora_adam_state_bytes_fp32(Rank, hidden_dim_, draft_vocab_);
        fp.double_buffer_bytes_fp32 = fp.weight_bytes_fp32 * 2u;
        fp.aux_bytes = row_steps_.size() * sizeof(uint32_t) +
                       h_scratch_.size() * sizeof(float) +
                       guard_cap_ * (3u * sizeof(float) + 5u * sizeof(uint8_t));
        fp.total_bytes = fp.core_adam_bytes_fp32 + fp.double_buffer_bytes_fp32 + fp.aux_bytes;
        return fp;
    }

    // ------------------------------------------------------------------------
    // Low-Level Forward & Exact Sparse-CE Loss/Gradient (for Tests & Hot Path)
    // ------------------------------------------------------------------------

    void project_hidden(const float* h_f32, float* z_out) const noexcept {
        detail::project_a_h(a_.data(), h_f32, z_out, Rank, hidden_dim_, nullptr, cfg_.backend);
    }

    float delta_logit_from_z(const float* z, int32_t tok_id) const noexcept {
        if (tok_id < 0 || static_cast<std::size_t>(tok_id) >= draft_vocab_) return 0.0f;
        const float* b_row = b_.data() + static_cast<std::size_t>(tok_id) * Rank;
        float acc = 0.0f;
        for (std::size_t j = 0u; j < Rank; ++j) {
            acc = std::fmaf(b_row[j], z[j], acc);
        }
        return lora_scale_ * acc;
    }

    float delta_logit(const float* h_f32, int32_t tok_id) const noexcept {
        alignas(kCacheLineBytes) float z[Rank];
        project_hidden(h_f32, z);
        return delta_logit_from_z(z, tok_id);
    }

    // Pure exact forward + sparse-CE analytical gradient computation without
    // mutating weights or Adam moments. Used directly by finite-difference checks.
    struct ActiveGradPack {
        std::size_t count = 0u;
        float loss = 0.0f;
        float base_loss = 0.0f;
        float grad_norm_sq = 0.0f;
        bool base_top1_hit = false;
        bool pre_top1_hit = false;
        std::array<int32_t, kMaxActive> ids{};
        std::array<float, kMaxActive> base_logits{};
        std::array<float, kMaxActive> logits{};
        std::array<float, kMaxActive> g_tilde{};  // weight * lora_scale * dL/dlogit
        alignas(kCacheLineBytes) std::array<float, Rank> z{};
        alignas(kCacheLineBytes) std::array<float, Rank> g_z{};
    };

    bool compute_loss_and_active_grads(const float* h_f32,
                                       int32_t target_local_id,
                                       int32_t draft_local_id,
                                       const int32_t* top_k_ids,
                                       const float* top_k_logits,
                                       std::size_t top_k_count,
                                       float target_base_logit,
                                       float draft_base_logit,
                                       uint16_t flags,
                                       float sample_weight,
                                       ActiveGradPack& out) const noexcept {
        out.count = 0u;
        if (h_f32 == nullptr) return false;
        if (target_local_id < 0 || static_cast<std::size_t>(target_local_id) >= draft_vocab_) {
            return false;
        }
        int32_t draft_pos = -1;
        out.count = build_active_set(target_local_id, draft_local_id, top_k_ids, top_k_logits,
                                     top_k_count, target_base_logit, draft_base_logit, flags,
                                     out.ids, out.base_logits, draft_pos);
        if (out.count < 2u) return false;  // need >= 1 competing token for contrastive CE

        float h_norm_sq = 0.0f;
        detail::project_a_h(a_.data(), h_f32, out.z.data(), Rank, hidden_dim_,
                            &h_norm_sq, cfg_.backend);
        if (!std::isfinite(h_norm_sq)) {
            out.loss = std::numeric_limits<float>::quiet_NaN();
            out.grad_norm_sq = std::numeric_limits<float>::quiet_NaN();
            return true;
        }

        // Base-only metrics + adapted logits
        float base_max = out.base_logits[0];
        std::size_t base_arg = 0u;
        float pre_max = -std::numeric_limits<float>::infinity();
        std::size_t pre_arg = 0u;
        const float* b_ptr = b_.data();
        for (std::size_t m = 0u; m < out.count; ++m) {
            const float bl = out.base_logits[m];
            if (bl > base_max) {
                base_max = bl;
                base_arg = m;
            }
            const float* b_row = b_ptr + static_cast<std::size_t>(out.ids[m]) * Rank;
            float dot = 0.0f;
            for (std::size_t j = 0u; j < Rank; ++j) {
                dot = std::fmaf(b_row[j], out.z[j], dot);
            }
            const float al = bl + lora_scale_ * dot;
            out.logits[m] = al;
            if (al > pre_max) {
                pre_max = al;
                pre_arg = m;
            }
        }
        out.base_top1_hit = (base_arg == 0u);
        out.pre_top1_hit = (pre_arg == 0u);

        // Base loss
        float base_sum = 0.0f;
        for (std::size_t m = 0u; m < out.count; ++m) {
            base_sum += std::exp(out.base_logits[m] - base_max);
        }
        out.base_loss = (base_max + std::log(base_sum)) - out.base_logits[0];

        // Adapted softmax + CE loss
        float pre_sum = 0.0f;
        alignas(kCacheLineBytes) float exps[kMaxActive];
        for (std::size_t m = 0u; m < out.count; ++m) {
            const float e = std::exp(out.logits[m] - pre_max);
            exps[m] = e;
            pre_sum += e;
        }
        if (!std::isfinite(pre_sum) || pre_sum <= 0.0f) {
            out.loss = std::numeric_limits<float>::quiet_NaN();
            out.grad_norm_sq = std::numeric_limits<float>::quiet_NaN();
            return true;
        }
        const float inv_sum = 1.0f / pre_sum;
        float ce_loss = (pre_max + std::log(pre_sum)) - out.logits[0];

        const float w_scale = sample_weight * lora_scale_;
        for (std::size_t m = 0u; m < out.count; ++m) {
            const float p_m = exps[m] * inv_sum;
            const float g_m = (m == 0u) ? (p_m - 1.0f) : p_m;
            out.g_tilde[m] = w_scale * g_m;
        }

        // Optional pairwise margin hinge against rejected draft token
        if (cfg_.draft_margin > 0.0f && cfg_.margin_weight > 0.0f && draft_pos > 0) {
            const float diff = out.logits[0] - out.logits[static_cast<std::size_t>(draft_pos)];
            if (diff < cfg_.draft_margin) {
                ce_loss += cfg_.margin_weight * (cfg_.draft_margin - diff);
                const float mg = w_scale * cfg_.margin_weight;
                out.g_tilde[0] -= mg;
                out.g_tilde[static_cast<std::size_t>(draft_pos)] += mg;
            }
        }
        out.loss = sample_weight * ce_loss;

        // Backprop to z: g_z = sum_m g_tilde[m] * B[v_m]
        out.g_z.fill(0.0f);
        float z_norm_sq = 0.0f;
        for (std::size_t j = 0u; j < Rank; ++j) {
            z_norm_sq = std::fmaf(out.z[j], out.z[j], z_norm_sq);
        }
        float grad_b_norm_sq = 0.0f;
        for (std::size_t m = 0u; m < out.count; ++m) {
            const float gt = out.g_tilde[m];
            const float* b_row = b_ptr + static_cast<std::size_t>(out.ids[m]) * Rank;
            for (std::size_t j = 0u; j < Rank; ++j) {
                out.g_z[j] = std::fmaf(gt, b_row[j], out.g_z[j]);
            }
            grad_b_norm_sq = std::fmaf(gt * gt, z_norm_sq, grad_b_norm_sq);
        }

        // Exact rank-1 Frobenius norm shortcut: ||g_z @ h^T||_F^2 = ||g_z||^2 * ||h||^2
        float gz_norm_sq = 0.0f;
        for (std::size_t j = 0u; j < Rank; ++j) {
            gz_norm_sq = std::fmaf(out.g_z[j], out.g_z[j], gz_norm_sq);
        }
        out.grad_norm_sq = std::fmaf(gz_norm_sq, h_norm_sq, grad_b_norm_sq);
        return true;
    }

    // ------------------------------------------------------------------------
    // Online AdamW Step (+ Clipping + Drift Decay + Guard + Snapshot Publish)
    // ------------------------------------------------------------------------

    template <std::size_t S_Dim, std::size_t S_TopK, typename HiddenT>
    StepResult step_from_sample(const DraftRejectSample<S_Dim, S_TopK, HiddenT>& sample) noexcept {
        if (S_Dim != hidden_dim_) {
            StepResult r{};
            r.skipped_invalid = true;
            return r;
        }
        const float* h_ptr = nullptr;
        if constexpr (std::is_same_v<HiddenT, uint16_t>) {
            f16_to_f32_batch(sample.h.data(), h_scratch_.data(), hidden_dim_, cfg_.backend);
            h_ptr = h_scratch_.data();
        } else {
            h_ptr = sample.h.data();
        }
        return step_f32(h_ptr,
                        sample.target_local_id,
                        sample.draft_local_id,
                        sample.top_k_ids.data(),
                        sample.top_k_logits.data(),
                        sample.top_k_count,
                        sample.target_base_logit,
                        sample.draft_base_logit,
                        sample.flags,
                        sample.sample_weight);
    }

    StepResult step_f32(const float* h_f32,
                        int32_t target_local_id,
                        int32_t draft_local_id,
                        const int32_t* top_k_ids,
                        const float* top_k_logits,
                        std::size_t top_k_count,
                        float target_base_logit = 0.0f,
                        float draft_base_logit = 0.0f,
                        uint16_t flags = kSampleFlagRejected,
                        float sample_weight = 1.0f) noexcept {
        StepResult res{};
        if (h_f32 == nullptr || !std::isfinite(sample_weight) || sample_weight <= 0.0f) {
            res.skipped_invalid = true;
            return res;
        }
        if (target_local_id < 0 || static_cast<std::size_t>(target_local_id) >= draft_vocab_) {
            ++skipped_oov_;
            res.skipped_invalid = true;
            return res;
        }

        // Check hidden vector finiteness cheaply inside compute_loss_and_active_grads
        ActiveGradPack pack{};
        if (!compute_loss_and_active_grads(h_f32, target_local_id, draft_local_id,
                                           top_k_ids, top_k_logits, top_k_count,
                                           target_base_logit, draft_base_logit, flags,
                                           sample_weight, pack)) {
            res.skipped_invalid = true;
            return res;
        }
        res.active_candidates = pack.count;
        res.base_loss = pack.base_loss;
        res.pre_loss = pack.loss;
        res.base_top1_hit = pack.base_top1_hit;
        res.pre_top1_hit = pack.pre_top1_hit;

        // Hard divergence guard on non-finite forward / gradient.
        if (!std::isfinite(pack.loss) || !std::isfinite(pack.grad_norm_sq) ||
            !std::isfinite(pack.base_loss)) {
            if (cfg_.guard_enabled) {
                trigger_divergence_reset();
                res.guard_reset = true;
                res.published = true;
            }
            res.skipped_invalid = true;
            return res;
        }

        const float gnorm = std::sqrt(pack.grad_norm_sq);
        res.grad_norm = gnorm;
        float clip_scale = 1.0f;
        if (cfg_.max_grad_norm > 0.0f && gnorm > cfg_.max_grad_norm) {
            clip_scale = cfg_.max_grad_norm / gnorm;
        }

        // W30B-CLS2: Length-invariant LR, synaptic habituation & low-loss skip
        float base_step_lr = current_lr_;
        if (cfg_.cls_v2.enabled) {
            ++seen_tokens_;
            cls_v2_stats_.total_seen_tokens = seen_tokens_;
            cls_v2_stats_.active_chunks = current_active_chunks();
            base_step_lr = compute_effective_lr();

            if (cfg_.cls_v2.low_loss_skip_tau > 0.0f &&
                pack.loss < cfg_.cls_v2.low_loss_skip_tau) {
                ++cls_v2_stats_.low_loss_skips;
                res.skipped_low_loss = true;
                res.eff_lr = base_step_lr;
                res.frob_norm = cls_v2_stats_.last_frob_norm;
                cls_v2_stats_.last_eff_lr = base_step_lr;
                return res;
            }

            if (cfg_.cls_v2.enable_habituation) {
                const uint64_t sh = observe_context_token(target_local_id);
                if (sh != 0ull && check_and_mark_shingle(sh)) {
                    ++cls_v2_stats_.habituation_skips;
                    const float hscale = std::clamp(cfg_.cls_v2.habituated_lr_scale, 0.0f, 1.0f);
                    if (hscale <= 0.0f) {
                        res.skipped_habituated = true;
                        res.eff_lr = 0.0f;
                        res.frob_norm = cls_v2_stats_.last_frob_norm;
                        cls_v2_stats_.last_eff_lr = 0.0f;
                        return res;
                    }
                    base_step_lr *= hscale;
                }
            }
            cls_v2_stats_.last_eff_lr = base_step_lr;
        }
        res.eff_lr = base_step_lr;

        // Advance global step counter
        ++step_;
        ++steps_since_decay_;
        ++steps_since_publish_;

        const float beta1 = cfg_.beta1;
        const float beta2 = cfg_.beta2;
        const float one_m_b1 = 1.0f - beta1;
        const float one_m_b2 = 1.0f - beta2;
        const float eps = cfg_.eps;
        const float lr_b = base_step_lr;
        const float lr_a = base_step_lr * lr_a_scale_;
        const float wd_mul_b = 1.0f - lr_b * cfg_.weight_decay;
        const float wd_mul_a = 1.0f - lr_a * cfg_.weight_decay;

        const float bc1_global = 1.0f - std::pow(beta1, static_cast<float>(step_));
        const float bc2_global = 1.0f - std::pow(beta2, static_cast<float>(step_));
        const float step_size_a = lr_a / std::max(bc1_global, 1e-12f);
        const float step_size_b_global = lr_b / std::max(bc1_global, 1e-12f);
        const float inv_sqrt_bc2_global = 1.0f / std::sqrt(std::max(bc2_global, 1e-12f));

        // 1) Update touched rows of B (sparse: <= K+2 rows) + incremental FP64 G_B = B^T B
        const bool track_gb = cfg_.cls_v2.enabled && cfg_.cls_v2.enable_trust_region;
        float* b_ptr = b_.data();
        float* mb_ptr = m_b_.data();
        float* vb_ptr = v_b_.data();
        for (std::size_t m = 0u; m < pack.count; ++m) {
            const std::size_t row = static_cast<std::size_t>(pack.ids[m]);
            const std::size_t offset = row * Rank;
            if (track_gb) {
                for (std::size_t i = 0u; i < Rank; ++i) {
                    const double oi = static_cast<double>(b_ptr[offset + i]);
                    if (oi == 0.0) continue;
                    for (std::size_t j = 0u; j < Rank; ++j) {
                        g_b_[i * Rank + j] -= oi * static_cast<double>(b_ptr[offset + j]);
                    }
                }
            }
            float step_size_b = step_size_b_global;
            float inv_sqrt_bc2_b = inv_sqrt_bc2_global;
            if (cfg_.bias_correction_per_row) {
                const uint32_t rt = ++row_steps_[row];
                const float rbc1 = 1.0f - std::pow(beta1, static_cast<float>(rt));
                const float rbc2 = 1.0f - std::pow(beta2, static_cast<float>(rt));
                step_size_b = lr_b / std::max(rbc1, 1e-12f);
                inv_sqrt_bc2_b = 1.0f / std::sqrt(std::max(rbc2, 1e-12f));
            }
            const float gt = clip_scale * pack.g_tilde[m];
            for (std::size_t j = 0u; j < Rank; ++j) {
                const float g = gt * pack.z[j];
                const float g2 = g * g;
                const float vm = std::fmaf(beta1, mb_ptr[offset + j], one_m_b1 * g);
                const float vv = std::fmaf(beta2, vb_ptr[offset + j], one_m_b2 * g2);
                const float denom = std::fmaf(std::sqrt(vv), inv_sqrt_bc2_b, eps);
                const float upd = (step_size_b * vm) / denom;
                mb_ptr[offset + j] = vm;
                vb_ptr[offset + j] = vv;
                b_ptr[offset + j] = b_ptr[offset + j] * wd_mul_b - upd;
            }
            if (track_gb) {
                for (std::size_t i = 0u; i < Rank; ++i) {
                    const double ni = static_cast<double>(b_ptr[offset + i]);
                    if (ni == 0.0) continue;
                    for (std::size_t j = 0u; j < Rank; ++j) {
                        g_b_[i * Rank + j] += ni * static_cast<double>(b_ptr[offset + j]);
                    }
                }
            }
        }

        // 2) Single-pass fused AdamW update on A[Rank, hidden_dim]
        float* a_ptr = a_.data();
        float* ma_ptr = m_a_.data();
        float* va_ptr = v_a_.data();
        for (std::size_t j = 0u; j < Rank; ++j) {
            const float gz_scaled = clip_scale * pack.g_z[j];
            detail::adamw_update_a_row(a_ptr + j * hidden_dim_,
                                       ma_ptr + j * hidden_dim_,
                                       va_ptr + j * hidden_dim_,
                                       h_f32,
                                       hidden_dim_,
                                       gz_scaled,
                                       beta1, one_m_b1,
                                       beta2, one_m_b2,
                                       step_size_a, inv_sqrt_bc2_global,
                                       eps, wd_mul_a,
                                       cfg_.backend);
        }

        // 2b) W30B-CLS2 exact O(r^2*(d_in + d_out)) Frobenius trust-region clamp
        if (track_gb) {
            ++steps_since_gram_resync_;
            bool neg_diag = false;
            for (std::size_t i = 0u; i < Rank; ++i) {
                if (g_b_[i * Rank + i] < -1e-12) {
                    neg_diag = true;
                    break;
                }
            }
            if (neg_diag || (cfg_.cls_v2.gram_resync_interval > 0u &&
                             steps_since_gram_resync_ >= cfg_.cls_v2.gram_resync_interval)) {
                recompute_gram_b();
            }
            res.trust_region_clamped = enforce_trust_region(&res.frob_norm);
        }

        // 3) Evaluate post-update loss & Top-1 hit on the active candidate set
        alignas(kCacheLineBytes) float z_post[Rank];
        detail::project_a_h(a_ptr, h_f32, z_post, Rank, hidden_dim_, nullptr, cfg_.backend);
        float post_max = -std::numeric_limits<float>::infinity();
        std::size_t post_arg = 0u;
        alignas(kCacheLineBytes) float post_logits[kMaxActive];
        for (std::size_t m = 0u; m < pack.count; ++m) {
            const float* b_row = b_ptr + static_cast<std::size_t>(pack.ids[m]) * Rank;
            float dot = 0.0f;
            for (std::size_t j = 0u; j < Rank; ++j) {
                dot = std::fmaf(b_row[j], z_post[j], dot);
            }
            const float pl = pack.base_logits[m] + lora_scale_ * dot;
            post_logits[m] = pl;
            if (pl > post_max) {
                post_max = pl;
                post_arg = m;
            }
        }
        float post_sum = 0.0f;
        for (std::size_t m = 0u; m < pack.count; ++m) {
            post_sum += std::exp(post_logits[m] - post_max);
        }
        const float post_loss = sample_weight * ((post_max + std::log(post_sum)) - post_logits[0]);
        res.post_loss = post_loss;
        res.post_top1_hit = (post_arg == 0u);
        res.applied = true;

        // 4) Zero-regression safety guard
        if (cfg_.guard_enabled) {
            if (!std::isfinite(post_loss) || post_loss > cfg_.hard_loss_limit) {
                trigger_divergence_reset();
                res.guard_reset = true;
                res.published = true;
                return res;
            }
            const bool rejected_only = (flags & kSampleFlagRejected) != 0u;
            record_guard_sample(pack.base_loss, pack.loss, post_loss,
                                pack.base_top1_hit, pack.pre_top1_hit, res.post_top1_hit);
            if (!rejected_only) {
                observe_verification_outcome(pack.base_top1_hit, pack.pre_top1_hit);
            }
            if (check_guard_regression(rejected_only, res.guard_decayed, res.guard_reset)) {
                res.published = true;
                return res;
            }
        }

        // 5) Periodic snapshot publish (with uniform anti-forgetting drift decay on B)
        if (cfg_.publish_every > 0u && steps_since_publish_ >= cfg_.publish_every) {
            publish_snapshot_internal(/*apply_decay=*/true);
            res.published = true;
        }
        return res;
    }

    // Explicitly apply pending drift decay and publish double-buffered snapshot.
    uint64_t publish_snapshot() noexcept {
        return publish_snapshot_internal(/*apply_decay=*/true);
    }

    // ------------------------------------------------------------------------
    // Wait-Free Double-Buffered Reader Interface
    // ------------------------------------------------------------------------

    // Acquire a read-only view of the latest published snapshot (for DMA / CPU).
    PublishedRef acquire_snapshot() const noexcept {
        PublishedRef ref{};
        const uint32_t slot = active_slot_.load(std::memory_order_acquire);
        const uint64_t seq = slot_seq_[slot].load(std::memory_order_acquire);
        if ((seq & 1ull) != 0ull) return ref;
        const Snapshot& s = pub_bufs_[slot];
        ref.a = s.a.data();
        ref.b = s.b.data();
        ref.rank = Rank;
        ref.hidden_dim = hidden_dim_;
        ref.draft_vocab = draft_vocab_;
        ref.scale = s.scale;
        ref.generation = s.generation;
        ref.step = s.step;
        ref.slot = slot;
        ref.seq = seq;
        return ref;
    }

    // Verify no writer recycled the slot while reading from PublishedRef.
    bool validate_snapshot(const PublishedRef& ref) const noexcept {
        if (ref.a == nullptr || ref.b == nullptr || ref.slot > 1u) return false;
        std::atomic_thread_fence(std::memory_order_acq_rel);
        return slot_seq_[ref.slot].load(std::memory_order_acquire) == ref.seq;
    }

    // Tear-free delta_logit evaluation for a batch of candidate local token IDs.
    // Retries automatically if a concurrent publish occurs mid-read.
    bool read_published_delta_logits(const float* h_f32,
                                     const int32_t* tok_ids,
                                     float* out_deltas,
                                     std::size_t count,
                                     uint64_t* out_gen = nullptr,
                                     SimdBackend backend = SimdBackend::Auto) const noexcept {
        if (h_f32 == nullptr || tok_ids == nullptr || out_deltas == nullptr) return false;
        const SimdBackend use_backend =
            (backend == SimdBackend::Auto) ? cfg_.backend : backend;
        alignas(kCacheLineBytes) float z[Rank];
        for (int attempt = 0; attempt < 64; ++attempt) {
            const PublishedRef ref = acquire_snapshot();
            if (ref.a == nullptr) {
                detail::cpu_pause();
                continue;
            }
            detail::project_a_h(ref.a, h_f32, z, Rank, hidden_dim_, nullptr, use_backend);
            for (std::size_t i = 0u; i < count; ++i) {
                const int32_t id = tok_ids[i];
                if (id < 0 || static_cast<std::size_t>(id) >= draft_vocab_) {
                    out_deltas[i] = 0.0f;
                    continue;
                }
                const float* b_row = ref.b + static_cast<std::size_t>(id) * Rank;
                float dot = 0.0f;
                for (std::size_t j = 0u; j < Rank; ++j) {
                    dot = std::fmaf(b_row[j], z[j], dot);
                }
                out_deltas[i] = ref.scale * dot;
            }
            if (validate_snapshot(ref)) {
                if (out_gen != nullptr) *out_gen = ref.generation;
                return true;
            }
        }
        return false;
    }

    // Convenience: apply pending drift decay explicitly (even without publishing).
    void apply_drift_decay_now() noexcept {
        apply_pending_drift_decay();
    }

    // Record an unbiased verification outcome (called on BOTH accepted and
    // rejected tokens) so the Top-1 safety guard avoids rejection-selection bias.
    void observe_verification_outcome(bool base_top1_hit, bool adapted_top1_hit) noexcept {
        guard_unbiased_base_hit_[guard_unbiased_head_] = base_top1_hit ? 1u : 0u;
        guard_unbiased_adapt_hit_[guard_unbiased_head_] = adapted_top1_hit ? 1u : 0u;
        guard_unbiased_head_ = (guard_unbiased_head_ + 1u) % guard_cap_;
        if (guard_unbiased_count_ < guard_cap_) ++guard_unbiased_count_;
    }

    // Wave-65 Track 3: Accepted-token stabilization overload so the unbiased guard
    // is populated on EVERY verification outcome (fixing guard_unbiased_count_==0).
    // When h_f32 is provided for an accepted token, checks whether the live adapter
    // preserves the target top-1 advantage over the draft/runner-up margin.
    void observe_verification_outcome(bool accepted,
                                      int32_t target_local_id,
                                      int32_t draft_local_id,
                                      const float* h_f32 = nullptr,
                                      float target_base_logit = 0.0f,
                                      float draft_base_logit = 0.0f) noexcept {
        const bool base_hit = accepted ||
                              (target_local_id >= 0 && target_local_id == draft_local_id);
        bool adapted_hit = base_hit;
        if (h_f32 != nullptr &&
            target_local_id >= 0 && static_cast<std::size_t>(target_local_id) < draft_vocab_ &&
            draft_local_id >= 0 && static_cast<std::size_t>(draft_local_id) < draft_vocab_ &&
            target_local_id != draft_local_id) {
            alignas(kCacheLineBytes) float z[Rank];
            project_hidden(h_f32, z);
            const float t_tot = target_base_logit + delta_logit_from_z(z, target_local_id);
            const float d_tot = draft_base_logit + delta_logit_from_z(z, draft_local_id);
            adapted_hit = (t_tot >= d_tot);
        }
        observe_verification_outcome(base_hit, adapted_hit);
        if (accepted) {
            ++accepted_guard_obs_;
        } else {
            ++rejected_guard_obs_;
        }
    }

    uint64_t accepted_guard_observations() const noexcept { return accepted_guard_obs_; }
    uint64_t rejected_guard_observations() const noexcept { return rejected_guard_obs_; }

    GuardStats guard_stats() const noexcept {
        GuardStats st{};
        st.samples_in_window = guard_count_;
        st.unbiased_acc_samples = guard_unbiased_count_;
        if (guard_count_ > 0u) {
            double sbl = 0.0, spl = 0.0, spt = 0.0;
            double sbh = 0.0, sph = 0.0, spth = 0.0;
            for (std::size_t i = 0u; i < guard_count_; ++i) {
                sbl += static_cast<double>(guard_base_loss_[i]);
                spl += static_cast<double>(guard_pre_loss_[i]);
                spt += static_cast<double>(guard_post_loss_[i]);
                sbh += static_cast<double>(guard_base_hit_[i]);
                sph += static_cast<double>(guard_pre_hit_[i]);
                spth += static_cast<double>(guard_post_hit_[i]);
            }
            const double inv = 1.0 / static_cast<double>(guard_count_);
            st.rolling_base_loss = sbl * inv;
            st.rolling_pre_loss = spl * inv;
            st.rolling_post_loss = spt * inv;
            st.rolling_base_top1 = sbh * inv;
            st.rolling_pre_top1 = sph * inv;
            st.rolling_post_top1 = spth * inv;
        }
        if (guard_unbiased_count_ > 0u) {
            double sub = 0.0, sua = 0.0;
            for (std::size_t i = 0u; i < guard_unbiased_count_; ++i) {
                sub += static_cast<double>(guard_unbiased_base_hit_[i]);
                sua += static_cast<double>(guard_unbiased_adapt_hit_[i]);
            }
            const double inv_u = 1.0 / static_cast<double>(guard_unbiased_count_);
            st.unbiased_base_top1 = sub * inv_u;
            st.unbiased_adapted_top1 = sua * inv_u;
        }
        st.decay_events = decay_events_;
        st.rollback_resets = rollback_resets_;
        st.divergence_resets = divergence_resets_;
        st.current_lr = current_lr_;
        return st;
    }

    // Test/verification helper: publish a synthetic uniform-value snapshot
    // into the inactive buffer and swap atomically (used by concurrency tests).
    uint64_t publish_constant_snapshot_for_test(float value) noexcept {
        const uint32_t next = 1u - active_slot_.load(std::memory_order_relaxed);
        const uint64_t odd_seq = slot_seq_[next].load(std::memory_order_relaxed) + 1ull;
        slot_seq_[next].store(odd_seq, std::memory_order_release);
        std::atomic_thread_fence(std::memory_order_acq_rel);

        Snapshot& dst = pub_bufs_[next];
        std::fill_n(dst.a.data(), dst.a.size(), value);
        std::fill_n(dst.b.data(), dst.b.size(), value);
        dst.scale = lora_scale_;
        const uint64_t gen = pub_gen_.load(std::memory_order_relaxed) + 1ull;
        dst.generation = gen;
        dst.step = step_;

        slot_seq_[next].store(odd_seq + 1ull, std::memory_order_release);
        active_slot_.store(next, std::memory_order_release);
        pub_gen_.store(gen, std::memory_order_release);
        return gen;
    }

private:
    struct Snapshot {
        AlignedFloatBuffer a;
        AlignedFloatBuffer b;
        float scale = 1.0f;
        uint64_t generation = 0ull;
        uint64_t step = 0ull;
    };

    void init_a_matrix(uint64_t seed) noexcept {
        uint64_t rng = seed;
        const float std_a = (cfg_.init_a_std > 0.0f)
                                ? cfg_.init_a_std
                                : (1.0f / std::sqrt(static_cast<float>(hidden_dim_)));
        const std::size_t n = Rank * hidden_dim_;
        for (std::size_t i = 0u; i < n; ++i) {
            a_[i] = normal_sample(rng, std_a);
        }
    }

    uint64_t current_active_chunks() const noexcept {
        if (explicit_active_chunks_ > 0ull) return explicit_active_chunks_;
        const uint64_t ct = std::max<uint64_t>(1ull, cfg_.cls_v2.chunk_tokens);
        return std::max<uint64_t>(1ull, (seen_tokens_ + ct - 1ull) / ct);
    }

    void scale_gram_b(float factor) noexcept {
        const double f2 = static_cast<double>(factor) * static_cast<double>(factor);
        for (double& x : g_b_) x *= f2;
    }

    uint64_t hash_current_shingle() const noexcept {
        uint64_t h = 0x9E3779B97F4A7C15ull;
        for (std::size_t k = 0u; k < kHabituationShingleLen; ++k) {
            const uint64_t tok =
                static_cast<uint64_t>(static_cast<uint32_t>(
                    shingle_ring_[(shingle_pos_ + k) % kHabituationShingleLen]));
            uint64_t s = h ^ (tok + 0xBF58476D1CE4E5B9ull);
            h = splitmix64_next(s);
        }
        return h == 0ull ? 1ull : h;
    }

    void init_weights(uint64_t seed) noexcept {
        b_.zero();
        g_b_.fill(0.0);
        steps_since_gram_resync_ = 0u;
        m_a_.zero();
        v_a_.zero();
        m_b_.zero();
        v_b_.zero();
        std::fill(row_steps_.begin(), row_steps_.end(), 0u);
        init_a_matrix(seed);
    }

    std::size_t build_active_set(int32_t target_local_id,
                                 int32_t draft_local_id,
                                 const int32_t* top_k_ids,
                                 const float* top_k_logits,
                                 std::size_t top_k_count,
                                 float target_base_logit,
                                 float draft_base_logit,
                                 uint16_t flags,
                                 std::array<int32_t, kMaxActive>& out_ids,
                                 std::array<float, kMaxActive>& out_logits,
                                 int32_t& out_draft_pos) const noexcept {
        const bool has_t_logit = (flags & kSampleFlagHasTargetLogit) != 0u;
        const bool has_d_logit = (flags & kSampleFlagHasDraftLogit) != 0u;
        const std::size_t k =
            (top_k_ids != nullptr && top_k_logits != nullptr)
                ? std::min<std::size_t>(top_k_count, kMaxActive - 2u)
                : 0u;

        // Compute fallback logit for target/draft if not explicitly provided or found in Top-K.
        float min_topk = 0.0f;
        bool saw_finite_topk = false;
        float t_logit = target_base_logit;
        bool t_resolved = has_t_logit;
        float d_logit = draft_base_logit;
        bool d_resolved = has_d_logit;
        for (std::size_t i = 0u; i < k; ++i) {
            const int32_t id = top_k_ids[i];
            const float lg = top_k_logits[i];
            if (id < 0 || static_cast<std::size_t>(id) >= draft_vocab_) continue;
            if (!std::isfinite(lg)) {
                // Propagate non-finite logit so divergence guard catches it cleanly.
                out_ids[0] = target_local_id;
                out_logits[0] = lg;
                out_ids[1] = id;
                out_logits[1] = lg;
                out_draft_pos = -1;
                return 2u;
            }
            if (!saw_finite_topk || lg < min_topk) {
                min_topk = lg;
                saw_finite_topk = true;
            }
            if (!t_resolved && id == target_local_id) {
                t_logit = lg;
                t_resolved = true;
            }
            if (!d_resolved && id == draft_local_id) {
                d_logit = lg;
                d_resolved = true;
            }
        }
        if (!t_resolved) t_logit = saw_finite_topk ? (min_topk - 1.0f) : target_base_logit;
        if (!d_resolved) d_logit = saw_finite_topk ? (min_topk - 1.0f) : draft_base_logit;

        std::size_t m = 0u;
        out_ids[m] = target_local_id;
        out_logits[m] = t_logit;
        ++m;

        out_draft_pos = -1;
        if (draft_local_id >= 0 && static_cast<std::size_t>(draft_local_id) < draft_vocab_ &&
            draft_local_id != target_local_id) {
            out_draft_pos = static_cast<int32_t>(m);
            out_ids[m] = draft_local_id;
            out_logits[m] = d_logit;
            ++m;
        }

        for (std::size_t i = 0u; i < k && m < kMaxActive; ++i) {
            const int32_t id = top_k_ids[i];
            if (id < 0 || static_cast<std::size_t>(id) >= draft_vocab_) continue;
            bool dup = false;
            for (std::size_t e = 0u; e < m; ++e) {
                if (out_ids[e] == id) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;
            out_ids[m] = id;
            out_logits[m] = top_k_logits[i];
            ++m;
        }
        return m;
    }

    void apply_pending_drift_decay() noexcept {
        if (steps_since_decay_ == 0u) return;
        const float d = cfg_.drift_decay;
        if (d > 0.0f && d < 1.0f) {
            const float factor = std::pow(d, static_cast<float>(steps_since_decay_));
            detail::scale_f32(b_.data(), b_.size(), factor, cfg_.backend);
            scale_gram_b(factor);
        }
        steps_since_decay_ = 0u;
    }

    uint64_t publish_snapshot_internal(bool apply_decay) noexcept {
        const float decay_factor =
            (apply_decay && steps_since_decay_ > 0u && cfg_.drift_decay > 0.0f &&
             cfg_.drift_decay < 1.0f)
                ? std::pow(cfg_.drift_decay, static_cast<float>(steps_since_decay_))
                : 1.0f;
        if (apply_decay) {
            if (decay_factor != 1.0f) {
                detail::scale_f32(b_.data(), b_.size(), decay_factor, cfg_.backend);
                scale_gram_b(decay_factor);
            }
            steps_since_decay_ = 0u;
        }
        steps_since_publish_ = 0u;

        const uint32_t next = 1u - active_slot_.load(std::memory_order_relaxed);
        const uint64_t odd_seq = slot_seq_[next].load(std::memory_order_relaxed) + 1ull;
        slot_seq_[next].store(odd_seq, std::memory_order_release);
        std::atomic_thread_fence(std::memory_order_acq_rel);

        Snapshot& dst = pub_bufs_[next];
        dst.a.copy_from(a_);
        dst.b.copy_from(b_);
        dst.scale = lora_scale_;
        const uint64_t gen = pub_gen_.load(std::memory_order_relaxed) + 1ull;
        dst.generation = gen;
        dst.step = step_;

        slot_seq_[next].store(odd_seq + 1ull, std::memory_order_release);
        active_slot_.store(next, std::memory_order_release);
        pub_gen_.store(gen, std::memory_order_release);
        return gen;
    }

    void clear_guard_window() noexcept {
        guard_head_ = 0u;
        guard_count_ = 0u;
        guard_unbiased_head_ = 0u;
        guard_unbiased_count_ = 0u;
    }

    void record_guard_sample(float base_loss,
                             float pre_loss,
                             float post_loss,
                             bool base_hit,
                             bool pre_hit,
                             bool post_hit) noexcept {
        guard_base_loss_[guard_head_] = base_loss;
        guard_pre_loss_[guard_head_] = pre_loss;
        guard_post_loss_[guard_head_] = post_loss;
        guard_base_hit_[guard_head_] = base_hit ? 1u : 0u;
        guard_pre_hit_[guard_head_] = pre_hit ? 1u : 0u;
        guard_post_hit_[guard_head_] = post_hit ? 1u : 0u;
        guard_head_ = (guard_head_ + 1u) % guard_cap_;
        if (guard_count_ < guard_cap_) ++guard_count_;
    }

    void trigger_divergence_reset() noexcept {
        ++divergence_resets_;
        ++rollback_resets_;
        current_lr_ = std::max(cfg_.min_lr, current_lr_ * cfg_.guard_lr_backoff);
        reset_adapter(/*reinit_a=*/false, /*reset_lr=*/false);
    }

    bool check_guard_regression(bool rejected_only, bool& out_decayed, bool& out_reset) noexcept {
        out_decayed = false;
        out_reset = false;
        const std::size_t min_n = std::max<std::size_t>(cfg_.guard_min_samples, 1u);
        if (guard_count_ < min_n) return false;

        const GuardStats st = guard_stats();
        const double max_loss_delta =
            rejected_only ? static_cast<double>(cfg_.max_loss_regression_rejected)
                          : static_cast<double>(cfg_.max_loss_regression);
        const bool loss_bad = (st.rolling_pre_loss > st.rolling_base_loss + max_loss_delta);
        const bool loss_severe =
            (st.rolling_pre_loss > st.rolling_base_loss + 2.0 * max_loss_delta);

        // Only check Top-1 accuracy drop on the unbiased verification population
        // (avoids guaranteed false positives when only rejected tokens are trained).
        bool acc_bad = false;
        if (st.unbiased_acc_samples >= min_n) {
            acc_bad = (st.unbiased_adapted_top1 + cfg_.max_acc_drop < st.unbiased_base_top1);
        }

        if (!loss_bad && !acc_bad) {
            consecutive_regressions_ = 0u;
            return false;
        }

        ++consecutive_regressions_;
        if (loss_severe || consecutive_regressions_ >= std::max<std::size_t>(cfg_.guard_patience, 1u)) {
            ++rollback_resets_;
            current_lr_ = std::max(cfg_.min_lr, current_lr_ * cfg_.guard_lr_backoff);
            reset_adapter(/*reinit_a=*/false, /*reset_lr=*/false);
            out_reset = true;
            return true;
        }

        // Mild regression: decay B toward zero and dampen moments.
        ++decay_events_;
        const float df = std::clamp(cfg_.guard_decay_factor, 0.0f, 0.99f);
        detail::scale_f32(b_.data(), b_.size(), df, cfg_.backend);
        scale_gram_b(df);
        detail::scale_f32(m_b_.data(), m_b_.size(), df, cfg_.backend);
        clear_guard_window();
        publish_snapshot_internal(/*apply_decay=*/false);
        out_decayed = true;
        return true;
    }

    TrainerConfig cfg_{};
    std::size_t hidden_dim_ = kHiddenDim;
    std::size_t draft_vocab_ = kDraftVocab;
    float lora_scale_ = 1.0f;
    float lr_a_scale_ = 1.0f;
    float current_lr_ = 0.0f;
    uint64_t step_ = 0ull;
    std::size_t steps_since_decay_ = 0u;
    std::size_t steps_since_publish_ = 0u;
    uint64_t skipped_oov_ = 0ull;
    uint64_t reseed_counter_ = 0ull;

    // Trainer state (CCD1-owned)
    AlignedFloatBuffer a_;
    AlignedFloatBuffer b_;
    AlignedFloatBuffer m_a_;
    AlignedFloatBuffer v_a_;
    AlignedFloatBuffer m_b_;
    AlignedFloatBuffer v_b_;
    std::vector<uint32_t> row_steps_;
    AlignedFloatBuffer h_scratch_;

    // Rolling guard state (CCD1-owned, fixed-size pre-allocated)
    std::size_t guard_cap_ = 64u;
    std::size_t guard_head_ = 0u;
    std::size_t guard_count_ = 0u;
    std::size_t guard_unbiased_head_ = 0u;
    std::size_t guard_unbiased_count_ = 0u;
    std::size_t consecutive_regressions_ = 0u;
    std::vector<float> guard_base_loss_;
    std::vector<float> guard_pre_loss_;
    std::vector<float> guard_post_loss_;
    std::vector<uint8_t> guard_base_hit_;
    std::vector<uint8_t> guard_pre_hit_;
    std::vector<uint8_t> guard_post_hit_;
    std::vector<uint8_t> guard_unbiased_base_hit_;
    std::vector<uint8_t> guard_unbiased_adapt_hit_;
    uint64_t decay_events_ = 0ull;
    uint64_t rollback_resets_ = 0ull;
    uint64_t divergence_resets_ = 0ull;
    uint64_t accepted_guard_obs_ = 0ull;
    uint64_t rejected_guard_obs_ = 0ull;

    // W30B-CLS2 state (zero heap allocations on hot path; 32 KiB 4-way shingle table)
    std::array<double, Rank * Rank> g_b_{};
    uint32_t steps_since_gram_resync_ = 0u;
    uint64_t seen_tokens_ = 0ull;
    uint64_t explicit_active_chunks_ = 0ull;
    std::array<uint64_t, kHabituationSlots> hab_table_{};
    std::array<uint8_t, kHabituationSets> hab_set_cursor_{};
    std::array<int32_t, kHabituationShingleLen> shingle_ring_{};
    std::size_t shingle_pos_ = 0u;
    std::size_t shingle_len_ = 0u;
    ClsV2Stats cls_v2_stats_{};

    // Double-buffered published snapshot (shared with decode thread)
    alignas(kCacheLineBytes) Snapshot pub_bufs_[2]{};
    alignas(kCacheLineBytes) std::atomic<uint32_t> active_slot_{0u};
    std::atomic<uint64_t> pub_gen_{0ull};
    std::array<std::atomic<uint64_t>, 2> slot_seq_{{0ull, 0ull}};
};

// ============================================================================
// Pinned CCD1 Worker Service (SampleRing<256> -> OnlineDraftLoRA<Rank>)
// ============================================================================

struct WorkerConfig {
    TrainerConfig trainer{};
    int explicit_cpu_id = -1;       // >= 0 pins to this exact logical CPU
    std::size_t ccd1_core_offset = 0u;
    bool enable_pinning = true;
    uint32_t idle_spin_iters = 64u;
    uint32_t idle_sleep_us = 50u;
    bool drain_on_stop = true;
    bool publish_on_stop = true;
};

template <std::size_t Rank = 8u,
          std::size_t RingCapacity = kDefaultRingCapacity,
          std::size_t HiddenDim = kHiddenDim,
          std::size_t MaxTopK = kDefaultMaxTopK,
          typename HiddenT = uint16_t>
class OnlineDraftTTTService {
public:
    using Ring = SampleRing<RingCapacity, HiddenDim, MaxTopK, HiddenT>;
    using Trainer = OnlineDraftLoRA<Rank>;

    explicit OnlineDraftTTTService(const WorkerConfig& cfg = WorkerConfig{})
        : cfg_(cfg), trainer_(cfg.trainer) {}

    ~OnlineDraftTTTService() { stop(); }

    OnlineDraftTTTService(const OnlineDraftTTTService&) = delete;
    OnlineDraftTTTService& operator=(const OnlineDraftTTTService&) = delete;

    bool start() {
        if (running_.load(std::memory_order_acquire)) return false;
        stop_requested_.store(false, std::memory_order_release);
        ready_.store(false, std::memory_order_release);
        running_.store(true, std::memory_order_release);
        worker_ = std::thread([this] { worker_loop(); });
        while (!ready_.load(std::memory_order_acquire)) {
            detail::cpu_pause();
        }
        return true;
    }

    void stop() {
        if (!running_.exchange(false, std::memory_order_acq_rel)) return;
        stop_requested_.store(true, std::memory_order_release);
        if (worker_.joinable()) worker_.join();
    }

    Ring& ring() noexcept { return ring_; }
    const Ring& ring() const noexcept { return ring_; }
    Trainer& trainer() noexcept { return trainer_; }
    const Trainer& trainer() const noexcept { return trainer_; }
    AffinityInfo worker_affinity() const noexcept { return affinity_; }
    uint64_t processed_samples() const noexcept {
        return processed_.load(std::memory_order_acquire);
    }

private:
    void worker_loop() noexcept {
        if (cfg_.enable_pinning) {
            if (cfg_.explicit_cpu_id >= 0) {
                affinity_ = pin_current_thread_to_cpu(cfg_.explicit_cpu_id, "explicit_cpu");
            } else {
                affinity_ = pin_current_thread_to_ccd1(cfg_.ccd1_core_offset);
            }
        } else {
            affinity_.method = "pinning_disabled";
        }
        ready_.store(true, std::memory_order_release);

        uint32_t idle_spins = 0u;
        while (true) {
            const auto* slot = ring_.peek();
            if (slot != nullptr) {
                (void)trainer_.step_from_sample(*slot);
                ring_.consume();
                processed_.fetch_add(1ull, std::memory_order_release);
                idle_spins = 0u;
                continue;
            }
            if (stop_requested_.load(std::memory_order_acquire)) {
                if (cfg_.drain_on_stop) {
                    while (const auto* rem = ring_.peek()) {
                        (void)trainer_.step_from_sample(*rem);
                        ring_.consume();
                        processed_.fetch_add(1ull, std::memory_order_release);
                    }
                }
                break;
            }
            if (idle_spins < cfg_.idle_spin_iters) {
                ++idle_spins;
                detail::cpu_pause();
            } else if (cfg_.idle_sleep_us > 0u) {
                std::this_thread::sleep_for(std::chrono::microseconds(cfg_.idle_sleep_us));
            } else {
                std::this_thread::yield();
            }
        }

        if (cfg_.publish_on_stop) {
            (void)trainer_.publish_snapshot();
        }
    }

    WorkerConfig cfg_{};
    Ring ring_{};
    Trainer trainer_;
    AffinityInfo affinity_{};
    std::thread worker_;
    std::atomic<bool> running_{false};
    std::atomic<bool> ready_{false};
    std::atomic<bool> stop_requested_{false};
    std::atomic<uint64_t> processed_{0ull};
};

// ============================================================================
// Wave-65 Track 3: Non-Blocking 64-Slot Pinned-FP16 Async Sample Ring (384 KiB)
// + 16-Step Batched FP16 (A_pub [8, 3072], B_pub [16384, 8]) Snapshot (304 KiB)
// ============================================================================
// Eliminates the P0 write-only / blocking cudaStreamSynchronize / zero-logit bugs:
//   * Contiguous 64 x 3072 x 2 B = 393,216 B (384 KiB) FP16 hidden slab suitable
//     for host-pinned DMA (cudaHostRegister / hipHostMalloc) with 0.000 ms decode stall.
//   * Captures real DH16 top-16 (local_ids, target_logits) + was_accepted flag so
//     accepted tokens stabilize the unbiased Top-1 guard (no pure-reject collapse!).
//   * Publishes double-buffered seqlock FP16 (A_pub [8, 3072], B_pub [16384, 8])
//     (48 KiB + 256 KiB = 304 KiB) every 16 steps for async H2D into v4_speed::launch_dh.
// ============================================================================

inline constexpr std::size_t kAsyncRingSlots = 64u;
inline constexpr std::size_t kAsyncTopK = 16u;
inline constexpr std::size_t kAsyncHiddenSlabBytes =
    kAsyncRingSlots * kHiddenDim * sizeof(uint16_t);
static_assert(kAsyncHiddenSlabBytes == 393216u,
              "64-slot FP16 async hidden slab must be exactly 384 KiB");

struct alignas(kCacheLineBytes) AsyncSampleMeta {
    uint64_t step_seq = 0ull;
    int32_t target_local_id = kOovLocalId;
    int32_t draft_local_id = kOovLocalId;
    float target_base_logit = 0.0f;
    float draft_base_logit = 0.0f;
    uint8_t was_accepted = 0u;
    uint8_t top16_count = 0u;
    uint16_t flags = 0u;
    std::array<int32_t, kAsyncTopK> top16_local_ids{};
    std::array<float, kAsyncTopK> top16_target_logits{};
};

class AsyncFp16SampleRing64 {
public:
    static constexpr std::size_t kCapacity = kAsyncRingSlots;
    static constexpr std::size_t kMask = kCapacity - 1u;

    // Optional external pinned slab (must hold >= kAsyncHiddenSlabBytes, 64B aligned).
    // When nullptr, allocates an internal 64B-aligned host slab (zero GPU SDK dep).
    explicit AsyncFp16SampleRing64(uint16_t* external_pinned_slab = nullptr)
        : owns_slab_(external_pinned_slab == nullptr) {
        if (external_pinned_slab != nullptr) {
            h_slab_ = external_pinned_slab;
        } else {
            h_slab_ = static_cast<uint16_t*>(
                ::operator new(kAsyncHiddenSlabBytes, std::align_val_t{kCacheLineBytes}));
            std::memset(h_slab_, 0, kAsyncHiddenSlabBytes);
        }
        meta_ = static_cast<AsyncSampleMeta*>(
            ::operator new(sizeof(AsyncSampleMeta) * kCapacity, std::align_val_t{kCacheLineBytes}));
        for (std::size_t i = 0u; i < kCapacity; ++i) {
            meta_[i] = AsyncSampleMeta{};
        }
    }

    AsyncFp16SampleRing64(const AsyncFp16SampleRing64&) = delete;
    AsyncFp16SampleRing64& operator=(const AsyncFp16SampleRing64&) = delete;

    ~AsyncFp16SampleRing64() noexcept {
        if (owns_slab_ && h_slab_ != nullptr) {
            ::operator delete(h_slab_, std::align_val_t{kCacheLineBytes});
            h_slab_ = nullptr;
        }
        if (meta_ != nullptr) {
            ::operator delete(meta_, std::align_val_t{kCacheLineBytes});
            meta_ = nullptr;
        }
    }

    static constexpr std::size_t hidden_slab_bytes() noexcept { return kAsyncHiddenSlabBytes; }
    uint16_t* hidden_slab_base() noexcept { return h_slab_; }
    const uint16_t* hidden_slab_base() const noexcept { return h_slab_; }

    // Non-blocking producer Phase 1: reserve slot for async D2H DMA into pinned FP16 slab.
    // Returns nullptr if ring is full (increments dropped_ without blocking decode).
    uint16_t* reserve_dma_slot(std::size_t& out_slot_idx) noexcept {
        const std::size_t h = head_.load(std::memory_order_relaxed);
        if (h - tail_cache_ >= kCapacity) {
            tail_cache_ = tail_.load(std::memory_order_acquire);
            if (h - tail_cache_ >= kCapacity) {
                dropped_.fetch_add(1ull, std::memory_order_relaxed);
                return nullptr;
            }
        }
        out_slot_idx = h & kMask;
        return h_slab_ + out_slot_idx * kHiddenDim;
    }

    // Non-blocking producer Phase 2: fill metadata and publish slot after queueing async copy.
    void commit_dma_slot(std::size_t slot_idx,
                         int32_t target_local_id,
                         int32_t draft_local_id,
                         const int32_t* top16_ids,
                         const float* top16_logits,
                         std::size_t top16_count,
                         bool was_accepted,
                         float target_base_logit = 0.0f,
                         float draft_base_logit = 0.0f,
                         uint64_t step_seq = 0ull,
                         uint16_t extra_flags = 0u) noexcept {
        AsyncSampleMeta& m = meta_[slot_idx & kMask];
        m.step_seq = step_seq;
        m.target_local_id = target_local_id;
        m.draft_local_id = draft_local_id;
        m.target_base_logit = target_base_logit;
        m.draft_base_logit = draft_base_logit;
        m.was_accepted = was_accepted ? 1u : 0u;
        uint16_t f = static_cast<uint16_t>(extra_flags | kSampleFlagFp16Hidden);
        if (!was_accepted) f = static_cast<uint16_t>(f | kSampleFlagRejected);
        m.flags = f;
        const std::size_t k = (top16_ids != nullptr && top16_logits != nullptr)
                                  ? std::min(top16_count, kAsyncTopK)
                                  : 0u;
        m.top16_count = static_cast<uint8_t>(k);
        if (k > 0u) {
            std::memcpy(m.top16_local_ids.data(), top16_ids, k * sizeof(int32_t));
            std::memcpy(m.top16_target_logits.data(), top16_logits, k * sizeof(float));
        }
        const std::size_t h = head_.load(std::memory_order_relaxed);
        head_.store(h + 1u, std::memory_order_release);
        pushed_.fetch_add(1ull, std::memory_order_relaxed);
    }

    // Convenience CPU/test producer from FP16 hidden vector.
    bool try_push_fp16(const uint16_t* h_fp16,
                       int32_t target_local_id,
                       int32_t draft_local_id,
                       const int32_t* top16_ids,
                       const float* top16_logits,
                       std::size_t top16_count,
                       bool was_accepted,
                       float target_base_logit = 0.0f,
                       float draft_base_logit = 0.0f,
                       uint64_t step_seq = 0ull,
                       uint16_t extra_flags = 0u) noexcept {
        if (h_fp16 == nullptr) return false;
        std::size_t idx = 0u;
        uint16_t* dst = reserve_dma_slot(idx);
        if (dst == nullptr) return false;
        std::memcpy(dst, h_fp16, kHiddenDim * sizeof(uint16_t));
        commit_dma_slot(idx, target_local_id, draft_local_id, top16_ids, top16_logits,
                        top16_count, was_accepted, target_base_logit, draft_base_logit,
                        step_seq, extra_flags);
        return true;
    }

    // Convenience CPU/test producer from FP32 hidden vector (auto-packs RNE FP16).
    bool try_push_f32(const float* h_f32,
                      int32_t target_local_id,
                      int32_t draft_local_id,
                      const int32_t* top16_ids,
                      const float* top16_logits,
                      std::size_t top16_count,
                      bool was_accepted,
                      float target_base_logit = 0.0f,
                      float draft_base_logit = 0.0f,
                      uint64_t step_seq = 0ull,
                      uint16_t extra_flags = 0u,
                      SimdBackend conv_backend = SimdBackend::Auto) noexcept {
        if (h_f32 == nullptr) return false;
        std::size_t idx = 0u;
        uint16_t* dst = reserve_dma_slot(idx);
        if (dst == nullptr) return false;
        f32_to_f16_batch(h_f32, dst, kHiddenDim, conv_backend);
        commit_dma_slot(idx, target_local_id, draft_local_id, top16_ids, top16_logits,
                        top16_count, was_accepted, target_base_logit, draft_base_logit,
                        step_seq, extra_flags);
        return true;
    }

    // Consumer-only zero-copy peek. Must be paired with consume().
    bool peek(const uint16_t*& out_h_fp16, const AsyncSampleMeta*& out_meta) noexcept {
        const std::size_t t = tail_.load(std::memory_order_relaxed);
        if (head_cache_ == t) {
            head_cache_ = head_.load(std::memory_order_acquire);
            if (head_cache_ == t) return false;
        }
        const std::size_t idx = t & kMask;
        out_h_fp16 = h_slab_ + idx * kHiddenDim;
        out_meta = &meta_[idx];
        return true;
    }

    void consume() noexcept {
        const std::size_t t = tail_.load(std::memory_order_relaxed);
        tail_.store(t + 1u, std::memory_order_release);
        consumed_.fetch_add(1ull, std::memory_order_relaxed);
    }

    uint64_t pushed() const noexcept { return pushed_.load(std::memory_order_relaxed); }
    uint64_t consumed() const noexcept { return consumed_.load(std::memory_order_relaxed); }
    uint64_t dropped() const noexcept { return dropped_.load(std::memory_order_relaxed); }

    std::size_t size_approx() const noexcept {
        const std::size_t h = head_.load(std::memory_order_acquire);
        const std::size_t t = tail_.load(std::memory_order_acquire);
        return (h >= t) ? (h - t) : 0u;
    }

    // Helper: process one async sample on trainer (stabilizes guard on accepted tokens,
    // runs sparse top-16 contrastive AdamW step on rejected tokens).
    template <std::size_t Rank>
    static StepResult process_sample(OnlineDraftLoRA<Rank>& trainer,
                                     const uint16_t* h_fp16,
                                     const AsyncSampleMeta& meta,
                                     float* h_f32_scratch) noexcept {
        StepResult res{};
        if (h_fp16 == nullptr || h_f32_scratch == nullptr) {
            res.skipped_invalid = true;
            return res;
        }
        f16_to_f32_batch(h_fp16, h_f32_scratch, kHiddenDim, trainer.backend());
        if (meta.was_accepted != 0u) {
            trainer.observe_verification_outcome(
                /*accepted=*/true,
                meta.target_local_id,
                meta.draft_local_id,
                h_f32_scratch,
                meta.target_base_logit,
                meta.draft_base_logit);
            return res;
        }
        trainer.observe_verification_outcome(
            /*accepted=*/false,
            meta.target_local_id,
            meta.draft_local_id,
            h_f32_scratch,
            meta.target_base_logit,
            meta.draft_base_logit);
        return trainer.step_f32(
            h_f32_scratch,
            meta.target_local_id,
            meta.draft_local_id,
            meta.top16_count > 0u ? meta.top16_local_ids.data() : nullptr,
            meta.top16_count > 0u ? meta.top16_target_logits.data() : nullptr,
            static_cast<std::size_t>(meta.top16_count),
            meta.target_base_logit,
            meta.draft_base_logit,
            meta.flags);
    }

private:
    uint16_t* h_slab_ = nullptr;
    AsyncSampleMeta* meta_ = nullptr;
    bool owns_slab_ = false;

    alignas(kCacheLineBytes) std::atomic<std::size_t> head_{0u};
    std::size_t tail_cache_ = 0u;
    std::atomic<uint64_t> pushed_{0ull};
    std::atomic<uint64_t> dropped_{0ull};

    alignas(kCacheLineBytes) std::atomic<std::size_t> tail_{0u};
    std::size_t head_cache_ = 0u;
    std::atomic<uint64_t> consumed_{0ull};
};

// 16-step batched FP16 snapshot payload for async H2D upload into v4_speed::launch_dh:
//   A_pub : [8, 3072]   FP16 =  49,152 B ( 48 KiB)
//   B_pub : [16384, 8]  FP16 = 262,144 B (256 KiB)
//   Total :                    311,296 B (304 KiB)
inline constexpr std::size_t kDhPubRank = 8u;
inline constexpr std::size_t kDhPubAElems = kDhPubRank * kHiddenDim;
inline constexpr std::size_t kDhPubBElems = kDraftVocab * kDhPubRank;
inline constexpr std::size_t kDhPubABytes = kDhPubAElems * sizeof(uint16_t);
inline constexpr std::size_t kDhPubBBytes = kDhPubBElems * sizeof(uint16_t);
inline constexpr std::size_t kDhPubTotalBytes = kDhPubABytes + kDhPubBBytes;
inline constexpr uint64_t kDefaultFp16PublishCadence = 16ull;

static_assert(kDhPubABytes == 49152u, "A_pub [8, 3072] FP16 must be 48 KiB");
static_assert(kDhPubBBytes == 262144u, "B_pub [16384, 8] FP16 must be 256 KiB");
static_assert(kDhPubTotalBytes == 311296u, "A_pub + B_pub FP16 must be exactly 304 KiB");

struct alignas(kCacheLineBytes) Fp16DhSnapshot304K {
    static constexpr std::size_t kABytes = kDhPubABytes;
    static constexpr std::size_t kBBytes = kDhPubBBytes;
    static constexpr std::size_t kTotalBytes = kDhPubTotalBytes;

    alignas(kCacheLineBytes) std::array<uint16_t, kDhPubAElems> a_fp16{};
    alignas(kCacheLineBytes) std::array<uint16_t, kDhPubBElems> b_fp16{};
    float scale = 1.0f;
    uint64_t generation = 0ull;
    uint64_t step = 0ull;
};

class Fp16SnapshotPublisher {
public:
    Fp16SnapshotPublisher()
        : bufs_{static_cast<Fp16DhSnapshot304K*>(
                    ::operator new(sizeof(Fp16DhSnapshot304K), std::align_val_t{kCacheLineBytes})),
                static_cast<Fp16DhSnapshot304K*>(
                    ::operator new(sizeof(Fp16DhSnapshot304K), std::align_val_t{kCacheLineBytes}))} {
        bufs_[0]->a_fp16.fill(0u);
        bufs_[0]->b_fp16.fill(0u);
        bufs_[0]->scale = 1.0f;
        bufs_[0]->generation = 0ull;
        bufs_[0]->step = 0ull;
        bufs_[1]->a_fp16.fill(0u);
        bufs_[1]->b_fp16.fill(0u);
        bufs_[1]->scale = 1.0f;
        bufs_[1]->generation = 0ull;
        bufs_[1]->step = 0ull;
    }

    Fp16SnapshotPublisher(const Fp16SnapshotPublisher&) = delete;
    Fp16SnapshotPublisher& operator=(const Fp16SnapshotPublisher&) = delete;

    ~Fp16SnapshotPublisher() noexcept {
        for (auto*& p : bufs_) {
            if (p != nullptr) {
                ::operator delete(p, std::align_val_t{kCacheLineBytes});
                p = nullptr;
            }
        }
    }

    static constexpr std::size_t payload_bytes() noexcept { return kDhPubTotalBytes; }

    uint64_t publish_now(const OnlineDraftLoRA<kDhPubRank>& trainer) noexcept {
        if (trainer.hidden_dim() != kHiddenDim || trainer.draft_vocab() != kDraftVocab) {
            return pub_gen_.load(std::memory_order_acquire);
        }
        const uint32_t next = 1u - active_slot_.load(std::memory_order_relaxed);
        const uint64_t odd_seq = slot_seq_[next].load(std::memory_order_relaxed) + 1ull;
        slot_seq_[next].store(odd_seq, std::memory_order_release);
        std::atomic_thread_fence(std::memory_order_acq_rel);

        Fp16DhSnapshot304K& dst = *bufs_[next];
        f32_to_f16_batch(trainer.a_data(), dst.a_fp16.data(), kDhPubAElems, trainer.backend());
        f32_to_f16_batch(trainer.b_data(), dst.b_fp16.data(), kDhPubBElems, trainer.backend());
        dst.scale = trainer.lora_scale();
        const uint64_t gen = pub_gen_.load(std::memory_order_relaxed) + 1ull;
        dst.generation = gen;
        dst.step = trainer.step_count();

        slot_seq_[next].store(odd_seq + 1ull, std::memory_order_release);
        active_slot_.store(next, std::memory_order_release);
        pub_gen_.store(gen, std::memory_order_release);
        last_published_step_ = dst.step;
        return gen;
    }

    // Publishes iff at least `cadence` (default 16) trainer steps elapsed since last publish.
    bool maybe_publish(const OnlineDraftLoRA<kDhPubRank>& trainer,
                       uint64_t cadence = kDefaultFp16PublishCadence) noexcept {
        if (cadence == 0ull) return false;
        const uint64_t st = trainer.step_count();
        if (st < last_published_step_ + cadence) return false;
        (void)publish_now(trainer);
        return true;
    }

    uint64_t published_generation() const noexcept {
        return pub_gen_.load(std::memory_order_acquire);
    }

    // Wait-free tear-free copy into host/pinned staging buffers for async H2D upload.
    bool copy_latest_for_h2d(uint16_t* dst_a_fp16,
                             uint16_t* dst_b_fp16,
                             float* out_scale = nullptr,
                             uint64_t* out_gen = nullptr,
                             uint64_t* out_step = nullptr) const noexcept {
        if (dst_a_fp16 == nullptr || dst_b_fp16 == nullptr) return false;
        for (int attempt = 0; attempt < 64; ++attempt) {
            const uint32_t slot = active_slot_.load(std::memory_order_acquire);
            const uint64_t seq = slot_seq_[slot].load(std::memory_order_acquire);
            if ((seq & 1ull) != 0ull) {
                detail::cpu_pause();
                continue;
            }
            const Fp16DhSnapshot304K& src = *bufs_[slot];
            std::memcpy(dst_a_fp16, src.a_fp16.data(), kDhPubABytes);
            std::memcpy(dst_b_fp16, src.b_fp16.data(), kDhPubBBytes);
            const float sc = src.scale;
            const uint64_t gen = src.generation;
            const uint64_t st = src.step;
            std::atomic_thread_fence(std::memory_order_acq_rel);
            if (slot_seq_[slot].load(std::memory_order_acquire) == seq) {
                if (out_scale != nullptr) *out_scale = sc;
                if (out_gen != nullptr) *out_gen = gen;
                if (out_step != nullptr) *out_step = st;
                return true;
            }
        }
        return false;
    }

private:
    Fp16DhSnapshot304K* bufs_[2]{nullptr, nullptr};
    alignas(kCacheLineBytes) std::atomic<uint32_t> active_slot_{0u};
    std::atomic<uint64_t> pub_gen_{0ull};
    std::array<std::atomic<uint64_t>, 2> slot_seq_{{0ull, 0ull}};
    uint64_t last_published_step_ = 0ull;
};

}  // namespace hf::nemochonk::online_ttt
