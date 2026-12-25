#pragma once

// ============================================================================
// W29-5: GDP-ForkTree — StateTier INT8 Resting GDP-H3 Snapshots
//        + Marconi Value-Based Eviction + CoW DSA KV Handles
//        (Scout-4 Invention #2, Core v7 512E-QAD, 0 CU, zero-weight)
//
// Header-only C++20, hipcc-safe, AVX-512 / AVX2 / Scalar per-row symmetric
// INT8 quantization with IEEE-754 FP16 per-row scales.
//
// Hard 2026 Quantization Rule (StateTier / Joint KV & Recurrent-State Quant):
//   - Active running GDP-H3 recurrent states MUST remain exact FP32/BF16.
//     NEVER quantize active running states to INT4!
//   - Resting prefix/fork snapshots compress the fixed-size [32, 24, 128, 64]
//     GDP-H3 state to per-row symmetric INT8 + FP16 scales:
//       * DvByDk [L=32, H=24, DV=64, DK=128]: 49,152 rows x 128
//           6,291,456 B (INT8) +  98,304 B (FP16 scales) = 6,389,760 B
//           = 6.09375 MiB/node (3.938x vs 24.000 MiB FP32; 16 nodes = 97.50 MiB)
//       * DkByDv [L=32, H=24, DK=128, DV=64]: 98,304 rows x 64
//           6,291,456 B (INT8) + 196,608 B (FP16 scales) = 6,488,064 B
//           = 6.18750 MiB/node (3.879x vs 24.000 MiB FP32; 16 nodes = 99.00 MiB)
//   - conv_k=4 short-conv ring state (conv_state_len = conv_k - 1 = 3) is
//     preserved in exact FP32 or FP16 (never quantized to INT8/INT4).
//   - 8 NoPE-DSA layers share immutable prefix KV ranges copy-on-write via
//     DsaKvCowHandle (dsa_kv_cow_len + block-group id + ref accounting).
//
// Marconi Eviction Policy (arXiv:2411.19379, MLSys 2025):
//   Scores evictable leaf nodes by:
//       value(n) = forecasted_reuse(n) * prefill_flops_saved(n) / size_bytes(n)
//   Hard protection invariants:
//     - Never evicts pinned nodes.
//     - Never evicts nodes with active ref_count > 0.
//     - Never evicts internal nodes (child_count > 0), guaranteeing that
//       ancestors of any live or active branch are never orphaned/evicted.
//     - Never evicts the parent_id passed to snapshot() while making room.
//
// Namespace: hf::nemochonk::gdp_forktree
// ============================================================================

#include <algorithm>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <utility>
#include <vector>

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__CUDA_ARCH__) && \
    !defined(__HIP_DEVICE_COMPILE__)
#define GDP_FORKTREE_X86_HOST 1
#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif
#else
#define GDP_FORKTREE_X86_HOST 0
#endif

#if defined(__CUDACC__) || defined(__HIPCC__)
#define GDP_FORKTREE_HD __host__ __device__
#else
#define GDP_FORKTREE_HD
#endif

namespace hf::nemochonk::gdp_forktree {

// ----------------------------------------------------------------------------
// Core v7 512E-QAD Architectural Constants
// ----------------------------------------------------------------------------
inline constexpr size_t kCoreV7GdpLayers = 32;
inline constexpr size_t kCoreV7GdpHeads = 24;
inline constexpr size_t kCoreV7GdpDk = 128;
inline constexpr size_t kCoreV7GdpDv = 64;
inline constexpr size_t kCoreV7GdpHouseholder = 3;
inline constexpr size_t kCoreV7GdpConvK = 4;
inline constexpr size_t kCoreV7GdpConvStateLen = kCoreV7GdpConvK - 1;  // 3
inline constexpr size_t kCoreV7GdpVoDim = kCoreV7GdpHeads * kCoreV7GdpDv;  // 1536
// Matches nefon/csrc/nemochonk/nemochonk_engine.cu:5252 (q + R*k + R*v).
inline constexpr size_t kCoreV7GdpFullConvDim =
    kCoreV7GdpHeads * (kCoreV7GdpDk +
                       kCoreV7GdpHouseholder * kCoreV7GdpDk +
                       kCoreV7GdpHouseholder * kCoreV7GdpDv);  // 16896
inline constexpr size_t kCoreV7DsaLayers = 8;

inline constexpr uint32_t kDefaultMaxNodes = 16;
inline constexpr uint32_t kInvalidNodeId = std::numeric_limits<uint32_t>::max();
inline constexpr uint32_t kInvalidBranchId = std::numeric_limits<uint32_t>::max();
inline constexpr size_t kSlabAlignment = 64;
inline constexpr bool kAllowActiveInt4 = false;

inline constexpr double kMiB = 1024.0 * 1024.0;
inline constexpr double kLn2 = 0.693147180559945309417;

// ----------------------------------------------------------------------------
// Enumerations & Shape Specification
// ----------------------------------------------------------------------------
enum class StateRowLayout : uint8_t {
    // [L, H, DV, DK] -> 49,152 rows x 128 cols (matches engine layout, 6.09375 MiB)
    DvByDk = 0,
    // [L, H, DK, DV] -> 98,304 rows x 64 cols (6.18750 MiB)
    DkByDv = 1,
};

enum class ConvStorageMode : uint8_t {
    // Exact 32-bit float preservation (0.0 bit-exact round-trip error).
    ExactFp32 = 0,
    // Exact IEEE-754 binary16 preservation (lossless for FP16 conv states).
    ExactFp16 = 1,
};

enum class QuantBackend : uint8_t {
    Auto = 0,
    Scalar = 1,
    Avx2 = 2,
    Avx512 = 3,
};

enum class GdpForkStatus : uint8_t {
    Ok = 0,
    NotInitialized,
    InvalidArgument,
    InvalidNode,
    InvalidBranch,
    NodeProtected,
    PoolFullProtected,
    RefCountUnderflow,
    ShapeOverflow,
    AllocationFailed,
};

inline constexpr const char* status_to_string(GdpForkStatus s) noexcept {
    switch (s) {
        case GdpForkStatus::Ok: return "Ok";
        case GdpForkStatus::NotInitialized: return "NotInitialized";
        case GdpForkStatus::InvalidArgument: return "InvalidArgument";
        case GdpForkStatus::InvalidNode: return "InvalidNode";
        case GdpForkStatus::InvalidBranch: return "InvalidBranch";
        case GdpForkStatus::NodeProtected: return "NodeProtected";
        case GdpForkStatus::PoolFullProtected: return "PoolFullProtected";
        case GdpForkStatus::RefCountUnderflow: return "RefCountUnderflow";
        case GdpForkStatus::ShapeOverflow: return "ShapeOverflow";
        case GdpForkStatus::AllocationFailed: return "AllocationFailed";
    }
    return "Unknown";
}

inline constexpr bool backend_compiled(QuantBackend b) noexcept {
    switch (b) {
        case QuantBackend::Auto:
        case QuantBackend::Scalar:
            return true;
        case QuantBackend::Avx2:
#if GDP_FORKTREE_X86_HOST && defined(__AVX2__)
            return true;
#else
            return false;
#endif
        case QuantBackend::Avx512:
#if GDP_FORKTREE_X86_HOST && defined(__AVX512F__)
            return true;
#else
            return false;
#endif
    }
    return false;
}

inline constexpr QuantBackend resolve_backend(QuantBackend requested) noexcept {
    if (requested == QuantBackend::Scalar) {
        return QuantBackend::Scalar;
    }
    if (requested == QuantBackend::Avx512) {
#if GDP_FORKTREE_X86_HOST && defined(__AVX512F__)
        return QuantBackend::Avx512;
#elif GDP_FORKTREE_X86_HOST && defined(__AVX2__)
        return QuantBackend::Avx2;
#else
        return QuantBackend::Scalar;
#endif
    }
    if (requested == QuantBackend::Avx2) {
#if GDP_FORKTREE_X86_HOST && defined(__AVX2__)
        return QuantBackend::Avx2;
#else
        return QuantBackend::Scalar;
#endif
    }
    // Auto
#if GDP_FORKTREE_X86_HOST && defined(__AVX512F__)
    return QuantBackend::Avx512;
#elif GDP_FORKTREE_X86_HOST && defined(__AVX2__)
    return QuantBackend::Avx2;
#else
    return QuantBackend::Scalar;
#endif
}

inline constexpr const char* backend_to_string(QuantBackend b) noexcept {
    switch (b) {
        case QuantBackend::Auto: return "Auto";
        case QuantBackend::Scalar: return "Scalar";
        case QuantBackend::Avx2: return "AVX2";
        case QuantBackend::Avx512: return "AVX-512";
    }
    return "Unknown";
}

namespace detail {

inline bool checked_mul(size_t a, size_t b, size_t& out) noexcept {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

inline bool checked_add(size_t a, size_t b, size_t& out) noexcept {
    if (b > std::numeric_limits<size_t>::max() - a) {
        return false;
    }
    out = a + b;
    return true;
}

inline size_t align_up(size_t value, size_t alignment) noexcept {
    if (alignment <= 1) {
        return value;
    }
    const size_t mask = alignment - 1;
    if (value > std::numeric_limits<size_t>::max() - mask) {
        return 0;
    }
    return (value + mask) & ~mask;
}

inline double now_us() noexcept {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::micro>(
               clock::now().time_since_epoch())
        .count();
}

}  // namespace detail

// ----------------------------------------------------------------------------
// Exact IEEE-754 Binary16 (FP16) & BFloat16 Bit Conversions (hipcc-safe)
// ----------------------------------------------------------------------------
GDP_FORKTREE_HD inline uint32_t float_bits(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

GDP_FORKTREE_HD inline float bits_to_float(uint32_t u) noexcept {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// IEEE-754 float32 -> binary16 round-to-nearest-even (handles subnormals,
// signed zero, Inf, NaN faithfully without F16C requirement).
GDP_FORKTREE_HD inline uint16_t float_to_fp16_bits(float f) noexcept {
    const uint32_t x = float_bits(f);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t abs_x = x & 0x7FFFFFFFu;

    if (abs_x >= 0x7F800000u) {
        // Inf or NaN
        if (abs_x > 0x7F800000u) {
            return static_cast<uint16_t>(sign | 0x7E00u);  // quiet NaN
        }
        return static_cast<uint16_t>(sign | 0x7C00u);  // signed Inf
    }

    if (abs_x >= 0x477FF000u) {
        // Overflow to signed Inf (max finite fp16 = 65504.0f, halfway = 65520.0f)
        if (abs_x >= 0x47800000u) {
            return static_cast<uint16_t>(sign | 0x7C00u);
        }
        // Check exact halfway to 65520.0f (0x47800000)
        // 65504 is 0x477FE000 (even mantissa 0x3FF -> odd; rounds up on tie).
        // 65504.0f = (1 + 1023/1024)*2^15, next half ulp = 32, tie = 65520 = 0x477FF000?
        // Actually 0x477FE000 = 65504, 0x477FF000 = 65520, so >= 0x477FF000 overflows.
        return static_cast<uint16_t>(sign | 0x7C00u);
    }

    if (abs_x < 0x33000000u) {
        // Underflow to signed zero (< 2^-25)
        return static_cast<uint16_t>(sign);
    }

    if (abs_x < 0x38800000u) {
        // Subnormal binary16 range: [2^-25, 2^-14)
        const uint32_t exp = (abs_x >> 23) & 0xFFu;
        const uint32_t mant = (abs_x & 0x007FFFFFu) | 0x00800000u;
        const uint32_t shift = 126u - exp;  // in [14, 24]
        const uint32_t sub = mant >> shift;
        const uint32_t rem_mask = (1u << shift) - 1u;
        const uint32_t rem = mant & rem_mask;
        const uint32_t half = 1u << (shift - 1u);
        const uint32_t round_up =
            (rem > half || (rem == half && (sub & 1u) != 0u)) ? 1u : 0u;
        return static_cast<uint16_t>(sign | (sub + round_up));
    }

    // Normal binary16 range
    const uint32_t exp_biased = ((abs_x >> 23) - 112u);  // in [1, 30]
    const uint32_t mant = abs_x & 0x007FFFFFu;
    const uint32_t h_mant = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    const uint32_t round_up =
        (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u) != 0u)) ? 1u : 0u;
    uint32_t h = (exp_biased << 10) + h_mant + round_up;
    return static_cast<uint16_t>(sign | h);
}

// IEEE-754 binary16 -> float32 (exact for all finite/subnormal/inf/nan values).
GDP_FORKTREE_HD inline float fp16_bits_to_float(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;

    if (exp == 0u) {
        if (mant == 0u) {
            return bits_to_float(sign);  // signed zero
        }
        // Normalize subnormal binary16
        uint32_t m = mant;
        uint32_t e = 127u - 14u;
        while ((m & 0x0400u) == 0u) {
            m <<= 1;
            --e;
        }
        m &= 0x03FFu;
        return bits_to_float(sign | (e << 23) | (m << 13));
    }

    if (exp == 31u) {
        if (mant == 0u) {
            return bits_to_float(sign | 0x7F800000u);  // signed Inf
        }
        return bits_to_float(sign | 0x7FC00000u | (mant << 13));  // quiet NaN
    }

    return bits_to_float(sign | ((exp + 112u) << 23) | (mant << 13));
}

// Exact BFloat16 <-> FP32 helpers (for active BF16 running state callers).
GDP_FORKTREE_HD inline float bf16_bits_to_float(uint16_t b) noexcept {
    return bits_to_float(static_cast<uint32_t>(b) << 16);
}

GDP_FORKTREE_HD inline uint16_t float_to_bf16_bits(float f) noexcept {
    const uint32_t x = float_bits(f);
    if ((x & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((x >> 16) | 0x0040u);  // quiet NaN
    }
    const uint32_t lsb = (x >> 16) & 1u;
    const uint32_t rounded = x + 0x7FFFu + lsb;
    return static_cast<uint16_t>(rounded >> 16);
}

// Convenient FNV-1a token chain hash extender for prefix matching.
inline constexpr uint64_t kFnv1aOffsetBasis = 14695981039346656037ULL;
inline constexpr uint64_t kFnv1aPrime = 1099511628211ULL;

inline constexpr uint64_t fnv1a_token_hash_extend(uint64_t prev_hash,
                                                  int32_t token_id) noexcept {
    uint64_t h = prev_hash;
    const uint32_t u = static_cast<uint32_t>(token_id);
    for (int i = 0; i < 4; ++i) {
        h ^= static_cast<uint64_t>((u >> (i * 8)) & 0xFFu);
        h *= kFnv1aPrime;
    }
    return h;
}

// ----------------------------------------------------------------------------
// GdpStateShape
// ----------------------------------------------------------------------------
struct GdpStateShape {
    size_t num_layers = kCoreV7GdpLayers;
    size_t num_heads = kCoreV7GdpHeads;
    size_t dk = kCoreV7GdpDk;
    size_t dv = kCoreV7GdpDv;
    size_t conv_k = kCoreV7GdpConvK;
    size_t conv_slots = kCoreV7GdpConvStateLen;  // causal state ring length (conv_k - 1)
    size_t conv_channels_per_layer = 0;
    StateRowLayout row_layout = StateRowLayout::DvByDk;
    ConvStorageMode conv_storage = ConvStorageMode::ExactFp32;

    static constexpr GdpStateShape core_v7(
        ConvStorageMode conv_mode = ConvStorageMode::ExactFp32,
        size_t conv_channels = 0,
        StateRowLayout layout = StateRowLayout::DvByDk) noexcept {
        GdpStateShape s{};
        s.num_layers = kCoreV7GdpLayers;
        s.num_heads = kCoreV7GdpHeads;
        s.dk = kCoreV7GdpDk;
        s.dv = kCoreV7GdpDv;
        s.conv_k = kCoreV7GdpConvK;
        s.conv_slots = kCoreV7GdpConvStateLen;
        s.conv_channels_per_layer = conv_channels;
        s.row_layout = layout;
        s.conv_storage = conv_mode;
        return s;
    }

    // Core v7 with compact output-channel conv_k=4 ring (vo_dim = 24 * 64 = 1536).
    static constexpr GdpStateShape core_v7_vo_conv(
        ConvStorageMode conv_mode = ConvStorageMode::ExactFp32,
        StateRowLayout layout = StateRowLayout::DvByDk) noexcept {
        return core_v7(conv_mode, kCoreV7GdpVoDim, layout);
    }

    // Core v7 with exact nemochonk_engine.cu packed Q+R*K+R*V conv_k=4 ring (16896).
    static constexpr GdpStateShape core_v7_full_conv(
        ConvStorageMode conv_mode = ConvStorageMode::ExactFp32,
        StateRowLayout layout = StateRowLayout::DvByDk) noexcept {
        return core_v7(conv_mode, kCoreV7GdpFullConvDim, layout);
    }

    bool validate() const noexcept {
        if (num_layers == 0 || num_heads == 0 || dk == 0 || dv == 0) {
            return false;
        }
        if (conv_channels_per_layer > 0 && conv_slots == 0) {
            return false;
        }
        size_t tmp = 0;
        if (!detail::checked_mul(num_layers, num_heads, tmp)) return false;
        if (!detail::checked_mul(tmp, dv, tmp)) return false;
        if (!detail::checked_mul(tmp, dk, tmp)) return false;

        size_t ce = 0;
        if (!detail::checked_mul(num_layers, conv_channels_per_layer, ce)) return false;
        if (!detail::checked_mul(ce, conv_slots, ce)) return false;
        const size_t conv_elem_b =
            (conv_storage == ConvStorageMode::ExactFp32) ? sizeof(float) : sizeof(uint16_t);
        size_t cb = 0;
        if (!detail::checked_mul(ce, conv_elem_b, cb)) return false;

        const size_t rows = num_rows();
        size_t sb = 0;
        if (!detail::checked_mul(rows, sizeof(uint16_t), sb)) return false;
        size_t tb = 0;
        if (!detail::checked_add(state_elems(), sb, tb)) return false;
        if (!detail::checked_add(tb, cb, tb)) return false;
        return true;
    }

    constexpr size_t row_len() const noexcept {
        return (row_layout == StateRowLayout::DvByDk) ? dk : dv;
    }

    constexpr size_t rows_per_head() const noexcept {
        return (row_layout == StateRowLayout::DvByDk) ? dv : dk;
    }

    constexpr size_t num_rows() const noexcept {
        return num_layers * num_heads * rows_per_head();
    }

    constexpr size_t state_elems() const noexcept {
        return num_layers * num_heads * dv * dk;
    }

    constexpr size_t state_q_bytes() const noexcept {
        return state_elems() * sizeof(int8_t);
    }

    constexpr size_t state_scale_bytes() const noexcept {
        return num_rows() * sizeof(uint16_t);  // FP16 per-row scales
    }

    constexpr size_t state_snapshot_bytes() const noexcept {
        return state_q_bytes() + state_scale_bytes();
    }

    constexpr size_t active_fp32_state_bytes() const noexcept {
        return state_elems() * sizeof(float);
    }

    constexpr size_t active_bf16_state_bytes() const noexcept {
        return state_elems() * sizeof(uint16_t);
    }

    constexpr size_t conv_elems() const noexcept {
        return num_layers * conv_channels_per_layer * conv_slots;
    }

    constexpr size_t conv_elem_bytes() const noexcept {
        return (conv_storage == ConvStorageMode::ExactFp32) ? sizeof(float)
                                                            : sizeof(uint16_t);
    }

    constexpr size_t conv_bytes() const noexcept {
        return conv_elems() * conv_elem_bytes();
    }

    constexpr size_t active_fp32_conv_bytes() const noexcept {
        return conv_elems() * sizeof(float);
    }

    constexpr size_t total_node_bytes() const noexcept {
        return state_snapshot_bytes() + conv_bytes();
    }

    constexpr size_t total_active_fp32_bytes() const noexcept {
        return active_fp32_state_bytes() + active_fp32_conv_bytes();
    }

    double state_compression_ratio() const noexcept {
        const size_t sb = state_snapshot_bytes();
        return (sb > 0) ? (static_cast<double>(active_fp32_state_bytes()) /
                           static_cast<double>(sb))
                        : 0.0;
    }

    double total_compression_ratio() const noexcept {
        const size_t tb = total_node_bytes();
        return (tb > 0) ? (static_cast<double>(total_active_fp32_bytes()) /
                           static_cast<double>(tb))
                        : 0.0;
    }
};

// ----------------------------------------------------------------------------
// Quantization Error & Timing Telemetry
// ----------------------------------------------------------------------------
struct QuantErrorStats {
    double rel_l2 = 0.0;
    double max_abs_err = 0.0;
    double mean_abs_err = 0.0;
    double cosine_sim = 1.0;
    double max_row_rel_l2 = 0.0;
    double state_rms = 0.0;
    uint64_t non_finite_inputs = 0;
    uint64_t saturated_elems = 0;
    uint64_t num_rows = 0;
    uint64_t num_elems = 0;
    double conv_max_abs_err = 0.0;
    double conv_rel_l2 = 0.0;
    double quantize_us = 0.0;
    double restore_us = 0.0;
    QuantBackend backend_used = QuantBackend::Scalar;
};

// ----------------------------------------------------------------------------
// Per-Row Symmetric INT8 Quantizer / Dequantizer (Scalar, AVX2, AVX-512)
// ----------------------------------------------------------------------------
namespace detail {

// Computes canonical FP16 row scale and exact float value decoded from it.
// Guarantees non-zero tiny rows never underflow to scale=0 (uses min subnormal
// 2^-24 = 0x0001) and huge rows saturate cleanly to max finite FP16 (65504.0f).
inline uint16_t compute_row_scale_fp16(float max_abs, float& out_scale_used) noexcept {
    if (!(max_abs > 0.0f)) {
        out_scale_used = 0.0f;
        return 0u;
    }
    const float ideal = max_abs * (1.0f / 127.0f);
    uint16_t h = float_to_fp16_bits(ideal);
    if (h == 0u) {
        h = 0x0001u;  // smallest positive FP16 subnormal (~5.96e-8f)
    } else if ((h & 0x7FFFu) >= 0x7C00u) {
        h = 0x7BFFu;  // max finite FP16 (65504.0f)
    }
    out_scale_used = fp16_bits_to_float(h);
    return h;
}

inline int8_t quantize_one_rne(float x, float inv_s, uint64_t& saturated) noexcept {
    const float scaled = x * inv_s;
    const float r = std::rint(scaled);
    if (r >= 127.0f) {
        if (r > 127.0f) ++saturated;
        return 127;
    }
    if (r <= -127.0f) {
        if (r < -127.0f) ++saturated;
        return -127;
    }
    return static_cast<int8_t>(r);
}

inline void quantize_row_scalar(const float* src,
                                int8_t* dst_q,
                                uint16_t* dst_scale,
                                size_t row_len,
                                uint64_t* non_finite_count,
                                uint64_t* saturated_count) noexcept {
    float max_abs = 0.0f;
    uint64_t nf = 0;
    for (size_t i = 0; i < row_len; ++i) {
        const float v = src[i];
        if (!std::isfinite(v)) {
            ++nf;
            continue;
        }
        const float a = std::fabs(v);
        if (a > max_abs) max_abs = a;
    }
    if (non_finite_count) *non_finite_count += nf;

    float scale_used = 0.0f;
    *dst_scale = compute_row_scale_fp16(max_abs, scale_used);
    if (scale_used == 0.0f) {
        std::memset(dst_q, 0, row_len);
        return;
    }
    const float inv_s = 1.0f / scale_used;
    uint64_t sat = 0;
    for (size_t i = 0; i < row_len; ++i) {
        const float v = src[i];
        if (!std::isfinite(v)) {
            dst_q[i] = 0;
            continue;
        }
        dst_q[i] = quantize_one_rne(v, inv_s, sat);
    }
    if (saturated_count) *saturated_count += sat;
}

inline void dequantize_row_scalar(const int8_t* src_q,
                                  uint16_t scale_fp16,
                                  float* dst,
                                  size_t row_len) noexcept {
    const float s = fp16_bits_to_float(scale_fp16);
    if (s == 0.0f) {
        std::memset(dst, 0, row_len * sizeof(float));
        return;
    }
    for (size_t i = 0; i < row_len; ++i) {
        dst[i] = static_cast<float>(src_q[i]) * s;
    }
}

#if GDP_FORKTREE_X86_HOST && defined(__AVX2__)
inline float hmax_ps_avx2(__m256 v) noexcept {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    return _mm_cvtss_f32(m);
}

inline void quantize_row_avx2(const float* src,
                              int8_t* dst_q,
                              uint16_t* dst_scale,
                              size_t row_len,
                              uint64_t* non_finite_count,
                              uint64_t* saturated_count) noexcept {
    if (row_len < 8 || (row_len & 7u) != 0) {
        quantize_row_scalar(src, dst_q, dst_scale, row_len, non_finite_count,
                            saturated_count);
        return;
    }

    const __m256 v_abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256i v_exp_mask = _mm256_set1_epi32(0x7F800000);
    __m256 v_max = _mm256_setzero_ps();
    __m256i v_bad = _mm256_setzero_si256();

    for (size_t i = 0; i < row_len; i += 8) {
        const __m256 v = _mm256_loadu_ps(src + i);
        const __m256i vi = _mm256_castps_si256(v);
        v_bad = _mm256_or_si256(
            v_bad, _mm256_cmpeq_epi32(_mm256_and_si256(vi, v_exp_mask), v_exp_mask));
        v_max = _mm256_max_ps(v_max, _mm256_and_ps(v, v_abs_mask));
    }

    if (!_mm256_testz_si256(v_bad, v_bad)) {
        // Rare NaN/Inf row: exact scalar sanitization path.
        quantize_row_scalar(src, dst_q, dst_scale, row_len, non_finite_count,
                            saturated_count);
        return;
    }

    const float max_abs = hmax_ps_avx2(v_max);
    if (max_abs > 65504.0f * 127.0f) {
        // Astronomical magnitude overflows int32_t if scaled by 1/65504; use exact scalar clamp.
        quantize_row_scalar(src, dst_q, dst_scale, row_len, non_finite_count,
                            saturated_count);
        return;
    }
    float scale_used = 0.0f;
    *dst_scale = compute_row_scale_fp16(max_abs, scale_used);
    if (scale_used == 0.0f) {
        std::memset(dst_q, 0, row_len);
        return;
    }

    const __m256 v_inv_s = _mm256_set1_ps(1.0f / scale_used);
    const __m256i v_lo = _mm256_set1_epi32(-127);
    const __m256i v_hi = _mm256_set1_epi32(127);
    __m256i v_sat_mask = _mm256_setzero_si256();

    for (size_t i = 0; i < row_len; i += 8) {
        const __m256 v = _mm256_loadu_ps(src + i);
        const __m256 scaled = _mm256_mul_ps(v, v_inv_s);
        const __m256i q = _mm256_cvtps_epi32(scaled);
        if (saturated_count) {
            v_sat_mask = _mm256_or_si256(
                v_sat_mask, _mm256_or_si256(_mm256_cmpgt_epi32(q, v_hi),
                                            _mm256_cmpgt_epi32(v_lo, q)));
        }
        const __m256i qc = _mm256_min_epi32(_mm256_max_epi32(q, v_lo), v_hi);
        const __m128i lo16 = _mm256_castsi256_si128(qc);
        const __m128i hi16 = _mm256_extracti128_si256(qc, 1);
        const __m128i p16 = _mm_packs_epi32(lo16, hi16);
        const __m128i p8 = _mm_packs_epi16(p16, p16);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(dst_q + i), p8);
    }

    if (saturated_count && !_mm256_testz_si256(v_sat_mask, v_sat_mask)) {
        // Exact saturation count only when saturation actually occurred.
        const float inv_s = 1.0f / scale_used;
        uint64_t sat = 0;
        for (size_t i = 0; i < row_len; ++i) {
            const float r = std::rint(src[i] * inv_s);
            if (r > 127.0f || r < -127.0f) ++sat;
        }
        *saturated_count += sat;
    }
}

inline void dequantize_row_avx2(const int8_t* src_q,
                                uint16_t scale_fp16,
                                float* dst,
                                size_t row_len) noexcept {
    const float s = fp16_bits_to_float(scale_fp16);
    if (s == 0.0f) {
        std::memset(dst, 0, row_len * sizeof(float));
        return;
    }
    const __m256 v_s = _mm256_set1_ps(s);
    size_t i = 0;
    for (; i + 8 <= row_len; i += 8) {
        const __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src_q + i));
        const __m256i q32 = _mm256_cvtepi8_epi32(q8);
        const __m256 f = _mm256_mul_ps(_mm256_cvtepi32_ps(q32), v_s);
        _mm256_storeu_ps(dst + i, f);
    }
    for (; i < row_len; ++i) {
        dst[i] = static_cast<float>(src_q[i]) * s;
    }
}
#endif  // GDP_FORKTREE_X86_HOST && __AVX2__

#if GDP_FORKTREE_X86_HOST && defined(__AVX512F__)
inline void quantize_row_avx512(const float* src,
                                int8_t* dst_q,
                                uint16_t* dst_scale,
                                size_t row_len,
                                uint64_t* non_finite_count,
                                uint64_t* saturated_count) noexcept {
    if (row_len < 16 || (row_len & 15u) != 0) {
#if defined(__AVX2__)
        quantize_row_avx2(src, dst_q, dst_scale, row_len, non_finite_count,
                          saturated_count);
#else
        quantize_row_scalar(src, dst_q, dst_scale, row_len, non_finite_count,
                            saturated_count);
#endif
        return;
    }

    const __m512i v_abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
    const __m512i v_exp_mask = _mm512_set1_epi32(0x7F800000);
    __m512 v_max = _mm512_setzero_ps();
    __mmask16 bad_mask = 0;

    for (size_t i = 0; i < row_len; i += 16) {
        const __m512 v = _mm512_loadu_ps(src + i);
        const __m512i vi = _mm512_castps_si512(v);
        const __m512i vabs_i = _mm512_and_si512(vi, v_abs_mask);
        bad_mask |= _mm512_cmpeq_epi32_mask(_mm512_and_si512(vi, v_exp_mask),
                                            v_exp_mask);
        v_max = _mm512_max_ps(v_max, _mm512_castsi512_ps(vabs_i));
    }

    if (bad_mask != 0) {
        quantize_row_scalar(src, dst_q, dst_scale, row_len, non_finite_count,
                            saturated_count);
        return;
    }

    const float max_abs = _mm512_reduce_max_ps(v_max);
    if (max_abs > 65504.0f * 127.0f) {
        // Astronomical magnitude overflows int32_t if scaled by 1/65504; use exact scalar clamp.
        quantize_row_scalar(src, dst_q, dst_scale, row_len, non_finite_count,
                            saturated_count);
        return;
    }
    float scale_used = 0.0f;
    *dst_scale = compute_row_scale_fp16(max_abs, scale_used);
    if (scale_used == 0.0f) {
        std::memset(dst_q, 0, row_len);
        return;
    }

    const __m512 v_inv_s = _mm512_set1_ps(1.0f / scale_used);
    const __m512i v_lo = _mm512_set1_epi32(-127);
    const __m512i v_hi = _mm512_set1_epi32(127);
    uint64_t sat = 0;

    for (size_t i = 0; i < row_len; i += 16) {
        const __m512 v = _mm512_loadu_ps(src + i);
        const __m512 scaled = _mm512_mul_ps(v, v_inv_s);
        const __m512i q = _mm512_cvtps_epi32(scaled);
        if (saturated_count) {
            const __mmask16 sm =
                _mm512_cmpgt_epi32_mask(q, v_hi) | _mm512_cmpgt_epi32_mask(v_lo, q);
            if (sm != 0) {
                sat += static_cast<uint64_t>(__builtin_popcount(static_cast<unsigned>(sm)));
            }
        }
        const __m512i qc = _mm512_min_epi32(_mm512_max_epi32(q, v_lo), v_hi);
        const __m128i p8 = _mm512_cvtepi32_epi8(qc);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_q + i), p8);
    }
    if (saturated_count) *saturated_count += sat;
}

inline void dequantize_row_avx512(const int8_t* src_q,
                                  uint16_t scale_fp16,
                                  float* dst,
                                  size_t row_len) noexcept {
    const float s = fp16_bits_to_float(scale_fp16);
    if (s == 0.0f) {
        std::memset(dst, 0, row_len * sizeof(float));
        return;
    }
    const __m512 v_s = _mm512_set1_ps(s);
    size_t i = 0;
    for (; i + 16 <= row_len; i += 16) {
        const __m128i q8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_q + i));
        const __m512i q32 = _mm512_cvtepi8_epi32(q8);
        const __m512 f = _mm512_mul_ps(_mm512_cvtepi32_ps(q32), v_s);
        _mm512_storeu_ps(dst + i, f);
    }
    for (; i < row_len; ++i) {
        dst[i] = static_cast<float>(src_q[i]) * s;
    }
}
#endif  // GDP_FORKTREE_X86_HOST && __AVX512F__

}  // namespace detail

// Quantizes a contiguous [num_rows, row_len] FP32 GDP-H3 state tensor into
// symmetric per-row INT8 + FP16 scales.
inline QuantBackend quantize_state_rows_fp32(
    const float* src,
    int8_t* dst_q,
    uint16_t* dst_scales_fp16,
    size_t num_rows,
    size_t row_len,
    QuantBackend backend = QuantBackend::Auto,
    uint64_t* out_non_finite = nullptr,
    uint64_t* out_saturated = nullptr) noexcept {
    const QuantBackend active = resolve_backend(backend);
    if (out_non_finite) *out_non_finite = 0;
    if (out_saturated) *out_saturated = 0;
    if (!src || !dst_q || !dst_scales_fp16 || num_rows == 0 || row_len == 0) {
        return active;
    }

    for (size_t r = 0; r < num_rows; ++r) {
        const float* row_src = src + r * row_len;
        int8_t* row_q = dst_q + r * row_len;
        uint16_t* row_s = dst_scales_fp16 + r;
        switch (active) {
            case QuantBackend::Avx512:
#if GDP_FORKTREE_X86_HOST && defined(__AVX512F__)
                detail::quantize_row_avx512(row_src, row_q, row_s, row_len,
                                            out_non_finite, out_saturated);
                break;
#endif
            case QuantBackend::Avx2:
#if GDP_FORKTREE_X86_HOST && defined(__AVX2__)
                detail::quantize_row_avx2(row_src, row_q, row_s, row_len,
                                          out_non_finite, out_saturated);
                break;
#endif
            case QuantBackend::Scalar:
            case QuantBackend::Auto:
                detail::quantize_row_scalar(row_src, row_q, row_s, row_len,
                                            out_non_finite, out_saturated);
                break;
        }
    }
    return active;
}

// Dequantizes a contiguous [num_rows, row_len] INT8 + FP16-scale tensor back
// into an exact FP32 active GDP-H3 state buffer.
inline QuantBackend dequantize_state_rows_fp32(
    const int8_t* src_q,
    const uint16_t* src_scales_fp16,
    float* dst,
    size_t num_rows,
    size_t row_len,
    QuantBackend backend = QuantBackend::Auto) noexcept {
    const QuantBackend active = resolve_backend(backend);
    if (!src_q || !src_scales_fp16 || !dst || num_rows == 0 || row_len == 0) {
        return active;
    }

    for (size_t r = 0; r < num_rows; ++r) {
        const int8_t* row_q = src_q + r * row_len;
        const uint16_t s = src_scales_fp16[r];
        float* row_dst = dst + r * row_len;
        switch (active) {
            case QuantBackend::Avx512:
#if GDP_FORKTREE_X86_HOST && defined(__AVX512F__)
                detail::dequantize_row_avx512(row_q, s, row_dst, row_len);
                break;
#endif
            case QuantBackend::Avx2:
#if GDP_FORKTREE_X86_HOST && defined(__AVX2__)
                detail::dequantize_row_avx2(row_q, s, row_dst, row_len);
                break;
#endif
            case QuantBackend::Scalar:
            case QuantBackend::Auto:
                detail::dequantize_row_scalar(row_q, s, row_dst, row_len);
                break;
        }
    }
    return active;
}

// Direct BF16-active-state wrappers (widens row to FP32 scratch; never INT4).
inline QuantBackend quantize_state_rows_bf16(
    const uint16_t* src_bf16,
    int8_t* dst_q,
    uint16_t* dst_scales_fp16,
    size_t num_rows,
    size_t row_len,
    std::vector<float>& row_scratch,
    QuantBackend backend = QuantBackend::Auto,
    uint64_t* out_non_finite = nullptr,
    uint64_t* out_saturated = nullptr) noexcept {
    const QuantBackend active = resolve_backend(backend);
    if (out_non_finite) *out_non_finite = 0;
    if (out_saturated) *out_saturated = 0;
    if (!src_bf16 || !dst_q || !dst_scales_fp16 || num_rows == 0 || row_len == 0) {
        return active;
    }
    if (row_scratch.size() < row_len) {
        row_scratch.resize(row_len);
    }
    for (size_t r = 0; r < num_rows; ++r) {
        const uint16_t* srow = src_bf16 + r * row_len;
        for (size_t i = 0; i < row_len; ++i) {
            row_scratch[i] = bf16_bits_to_float(srow[i]);
        }
        uint64_t nf = 0;
        uint64_t sat = 0;
        quantize_state_rows_fp32(row_scratch.data(), dst_q + r * row_len,
                                 dst_scales_fp16 + r, 1, row_len, active, &nf,
                                 &sat);
        if (out_non_finite) *out_non_finite += nf;
        if (out_saturated) *out_saturated += sat;
    }
    return active;
}

inline QuantBackend dequantize_state_rows_bf16(
    const int8_t* src_q,
    const uint16_t* src_scales_fp16,
    uint16_t* dst_bf16,
    size_t num_rows,
    size_t row_len,
    std::vector<float>& row_scratch,
    QuantBackend backend = QuantBackend::Auto) noexcept {
    const QuantBackend active = resolve_backend(backend);
    if (!src_q || !src_scales_fp16 || !dst_bf16 || num_rows == 0 || row_len == 0) {
        return active;
    }
    if (row_scratch.size() < row_len) {
        row_scratch.resize(row_len);
    }
    for (size_t r = 0; r < num_rows; ++r) {
        dequantize_state_rows_fp32(src_q + r * row_len, src_scales_fp16 + r,
                                   row_scratch.data(), 1, row_len, active);
        uint16_t* drow = dst_bf16 + r * row_len;
        for (size_t i = 0; i < row_len; ++i) {
            drow[i] = float_to_bf16_bits(row_scratch[i]);
        }
    }
    return active;
}

// Exact round-trip error evaluator over a [num_rows, row_len] state tensor.
inline QuantErrorStats compute_quant_error_stats(const float* ref,
                                                 const int8_t* q,
                                                 const uint16_t* scales_fp16,
                                                 size_t num_rows,
                                                 size_t row_len) noexcept {
    QuantErrorStats st{};
    st.num_rows = num_rows;
    st.num_elems = num_rows * row_len;
    if (!ref || !q || !scales_fp16 || num_rows == 0 || row_len == 0) {
        return st;
    }

    double sum_ref_sq = 0.0;
    double sum_hat_sq = 0.0;
    double sum_dot = 0.0;
    double sum_err_sq = 0.0;
    double sum_abs_err = 0.0;
    double max_abs_err = 0.0;
    double max_row_rel_l2 = 0.0;

    for (size_t r = 0; r < num_rows; ++r) {
        const float s = fp16_bits_to_float(scales_fp16[r]);
        const float* rref = ref + r * row_len;
        const int8_t* rq = q + r * row_len;
        double row_ref_sq = 0.0;
        double row_err_sq = 0.0;
        for (size_t i = 0; i < row_len; ++i) {
            const float x = rref[i];
            if (!std::isfinite(x)) {
                ++st.non_finite_inputs;
                continue;
            }
            const float xhat = static_cast<float>(rq[i]) * s;
            const double dx = static_cast<double>(x);
            const double dhat = static_cast<double>(xhat);
            const double err = dhat - dx;
            const double aerr = std::fabs(err);
            row_ref_sq += dx * dx;
            row_err_sq += err * err;
            sum_ref_sq += dx * dx;
            sum_hat_sq += dhat * dhat;
            sum_dot += dx * dhat;
            sum_err_sq += err * err;
            sum_abs_err += aerr;
            if (aerr > max_abs_err) max_abs_err = aerr;
        }
        if (row_ref_sq > 0.0) {
            const double rl2 = std::sqrt(row_err_sq / row_ref_sq);
            if (rl2 > max_row_rel_l2) max_row_rel_l2 = rl2;
        }
    }

    const double ref_norm = std::sqrt(sum_ref_sq);
    const double hat_norm = std::sqrt(sum_hat_sq);
    st.max_abs_err = max_abs_err;
    st.mean_abs_err = sum_abs_err / static_cast<double>(st.num_elems);
    st.state_rms = std::sqrt(sum_ref_sq / static_cast<double>(st.num_elems));
    st.max_row_rel_l2 = max_row_rel_l2;
    if (ref_norm > 0.0) {
        st.rel_l2 = std::sqrt(sum_err_sq) / ref_norm;
        st.cosine_sim = (hat_norm > 0.0) ? (sum_dot / (ref_norm * hat_norm)) : 0.0;
    } else {
        st.rel_l2 = (hat_norm == 0.0) ? 0.0 : std::numeric_limits<double>::infinity();
        st.cosine_sim = (hat_norm == 0.0) ? 1.0 : 0.0;
    }
    return st;
}

// ----------------------------------------------------------------------------
// CoW DSA KV Handle (for the 8 NoPE-DSA layers)
// ----------------------------------------------------------------------------
struct DsaKvCowHandle {
    uint64_t kv_block_group_id = 0;  // opaque shared immutable prefix group id
    uint64_t dsa_kv_cow_len = 0;     // shared prefix length in tokens
    uint32_t cow_ref_count = 0;      // active references across tree nodes
    bool is_shared = false;          // true when forked / shared with parent
};

// ----------------------------------------------------------------------------
// Marconi Value-Based Eviction Policy Configuration
// ----------------------------------------------------------------------------
struct MarconiConfig {
    // Exponential recency half-life in pool logical clock steps.
    double recency_half_life_steps = 256.0;
    // Minimum forecasted reuse factor (keeps deep prefixes non-zero).
    double min_reuse_forecast = 1e-3;
    // Additive forecasted-reuse bonus per historical restore/fork hit.
    double reuse_hit_bonus = 0.75;
    // Linear prefill FLOPs coefficient per recomputed token.
    double prefill_flops_per_token = 1.0;
    // Optional quadratic DSA attention term: delta * dsa_quad_coeff * avg_ctx.
    double dsa_quad_coeff = 0.0;
    // Root token position excluded from prefill savings delta.
    uint64_t root_token_pos = 0;
    // Multiply reuse prior by positive confidence_score when true.
    bool use_confidence_as_reuse_prior = true;
};

inline double compute_marconi_prefill_flops(uint64_t token_pos,
                                            const MarconiConfig& cfg) noexcept {
    if (token_pos <= cfg.root_token_pos) {
        return 0.0;
    }
    const double delta = static_cast<double>(token_pos - cfg.root_token_pos);
    const double avg_ctx =
        0.5 * (static_cast<double>(cfg.root_token_pos) + static_cast<double>(token_pos));
    return delta * (cfg.prefill_flops_per_token + cfg.dsa_quad_coeff * avg_ctx);
}

inline double compute_marconi_forecasted_reuse(float confidence_score,
                                               float reuse_bias,
                                               uint32_t reuse_count,
                                               uint64_t age_steps,
                                               const MarconiConfig& cfg) noexcept {
    double conf_factor = 1.0;
    if (cfg.use_confidence_as_reuse_prior) {
        const double c = static_cast<double>(confidence_score);
        conf_factor = (std::isfinite(c) && c > 0.0) ? c : cfg.min_reuse_forecast;
    }
    const double bias = (std::isfinite(reuse_bias) && reuse_bias > 0.0f)
                            ? static_cast<double>(reuse_bias)
                            : 0.0;
    const double raw_prior =
        conf_factor * bias + static_cast<double>(reuse_count) * cfg.reuse_hit_bonus;

    double decay = 1.0;
    if (cfg.recency_half_life_steps > 0.0 && age_steps > 0) {
        const double lambda = kLn2 / cfg.recency_half_life_steps;
        decay = std::exp(-lambda * static_cast<double>(age_steps));
    }
    return std::max(cfg.min_reuse_forecast, raw_prior * decay);
}

inline double compute_marconi_score(double forecasted_reuse,
                                    double prefill_flops_saved,
                                    size_t size_bytes) noexcept {
    if (size_bytes == 0) {
        return 0.0;
    }
    return (forecasted_reuse * prefill_flops_saved) /
           static_cast<double>(size_bytes);
}

// ----------------------------------------------------------------------------
// Pool Configuration & Public Records
// ----------------------------------------------------------------------------
struct GdpForkTreeConfig {
    GdpStateShape shape = GdpStateShape::core_v7();
    uint32_t max_nodes = kDefaultMaxNodes;
    // Optional RAM/VRAM cap in bytes; 0 = unconstrained (use max_nodes).
    size_t memory_budget_bytes = 0;
    QuantBackend backend = QuantBackend::Auto;
    MarconiConfig marconi{};
    // Collect exact L2/max-abs telemetry on every snapshot when true (slower).
    bool compute_telemetry_on_snapshot = false;
};

struct SnapshotRequest {
    uint32_t parent_id = kInvalidNodeId;
    uint64_t token_pos = 0;
    uint64_t token_hash = 0;
    uint64_t dsa_kv_cow_len = 0;
    uint64_t kv_block_group_id = 0;  // 0 = auto-assign or inherit parent group
    const float* active_state_fp32 = nullptr;
    const uint16_t* active_state_bf16 = nullptr;
    const float* active_conv_fp32 = nullptr;
    const uint16_t* active_conv_fp16 = nullptr;
    float confidence_score = 1.0f;
    float reuse_bias = 1.0f;
    int32_t lora_id = -1;
    bool pinned = false;
    bool acquire_branch_ref = false;
    bool collect_telemetry = false;
};

struct RestoreMetadata {
    uint32_t node_id = kInvalidNodeId;
    uint32_t parent_id = kInvalidNodeId;
    uint64_t token_pos = 0;
    uint64_t token_hash = 0;
    DsaKvCowHandle dsa_kv{};
    float confidence_score = 0.0f;
    uint32_t ref_count = 0;
    uint32_t reuse_count = 0;
    int32_t lora_id = -1;
    double restore_us = 0.0;
};

struct BranchHandle {
    uint32_t branch_id = kInvalidBranchId;
    uint32_t node_id = kInvalidNodeId;
    uint64_t generation = 0;
    uint64_t dsa_kv_cow_len = 0;
    uint64_t kv_block_group_id = 0;
    int32_t lora_id = -1;
    bool valid = false;
};

struct EvictionRecord {
    uint32_t node_id = kInvalidNodeId;
    uint32_t parent_id = kInvalidNodeId;
    uint64_t token_pos = 0;
    uint64_t token_hash = 0;
    uint64_t dsa_kv_cow_len = 0;
    uint64_t kv_block_group_id = 0;
    double marconi_score = 0.0;
    size_t freed_bytes = 0;
    bool valid = false;
};

struct NodeView {
    uint32_t node_id = kInvalidNodeId;
    uint64_t generation = 0;
    uint32_t parent_id = kInvalidNodeId;
    uint64_t token_pos = 0;
    uint64_t token_hash = 0;
    DsaKvCowHandle dsa_kv{};
    float confidence_score = 0.0f;
    float reuse_bias = 1.0f;
    uint32_t ref_count = 0;
    uint32_t child_count = 0;
    uint32_t reuse_count = 0;
    uint64_t created_step = 0;
    uint64_t last_access_step = 0;
    int32_t lora_id = -1;
    bool occupied = false;
    bool pinned = false;
    bool evictable = false;
    size_t size_bytes = 0;
    double marconi_score = 0.0;
    const int8_t* state_q = nullptr;
    const uint16_t* state_scales_fp16 = nullptr;
    const void* conv_ring = nullptr;
};

struct PoolStats {
    uint32_t capacity = 0;
    uint32_t used_nodes = 0;
    uint32_t free_nodes = 0;
    uint32_t evictable_nodes = 0;
    uint32_t pinned_nodes = 0;
    uint32_t active_ref_nodes = 0;
    uint32_t active_branch_handles = 0;
    size_t bytes_per_node = 0;
    size_t state_bytes_per_node = 0;
    size_t conv_bytes_per_node = 0;
    size_t slab_allocated_bytes = 0;
    size_t budget_bytes = 0;
    size_t used_snapshot_bytes = 0;
    size_t active_fp32_equiv_bytes = 0;
    double state_compression_ratio = 0.0;
    double total_compression_ratio = 0.0;
    uint64_t logical_step = 0;
    uint64_t total_snapshots = 0;
    uint64_t total_restores = 0;
    uint64_t total_forks = 0;
    uint64_t total_releases = 0;
    uint64_t total_evictions = 0;
    double last_quantize_us = 0.0;
    double last_restore_us = 0.0;
    QuantBackend backend = QuantBackend::Scalar;
};

// ----------------------------------------------------------------------------
// GdpForkTreePool
// ----------------------------------------------------------------------------
class GdpForkTreePool {
public:
    GdpForkTreePool() = default;
    ~GdpForkTreePool() { reset(); }

    GdpForkTreePool(const GdpForkTreePool&) = delete;
    GdpForkTreePool& operator=(const GdpForkTreePool&) = delete;
    GdpForkTreePool(GdpForkTreePool&&) noexcept = default;
    GdpForkTreePool& operator=(GdpForkTreePool&&) noexcept = default;

    GdpForkStatus init(const GdpForkTreeConfig& cfg) {
        reset();
        if (!cfg.shape.validate() || cfg.max_nodes == 0) {
            return GdpForkStatus::InvalidArgument;
        }

        const size_t node_bytes = cfg.shape.total_node_bytes();
        if (node_bytes == 0) {
            return GdpForkStatus::ShapeOverflow;
        }

        uint32_t effective_cap = cfg.max_nodes;
        if (cfg.memory_budget_bytes > 0) {
            const size_t max_by_budget = cfg.memory_budget_bytes / node_bytes;
            if (max_by_budget == 0) {
                return GdpForkStatus::InvalidArgument;
            }
            if (max_by_budget < effective_cap) {
                effective_cap = static_cast<uint32_t>(max_by_budget);
            }
        }

        const size_t state_q_off = 0;
        const size_t state_q_bytes = cfg.shape.state_q_bytes();
        const size_t state_s_off = detail::align_up(state_q_bytes, sizeof(uint16_t));
        const size_t state_s_bytes = cfg.shape.state_scale_bytes();
        const size_t conv_off =
            detail::align_up(state_s_off + state_s_bytes,
                             cfg.shape.conv_storage == ConvStorageMode::ExactFp32
                                 ? sizeof(float)
                                 : sizeof(uint16_t));
        const size_t conv_b = cfg.shape.conv_bytes();
        const size_t slot_stride = detail::align_up(conv_off + conv_b, kSlabAlignment);
        if (slot_stride == 0) {
            return GdpForkStatus::ShapeOverflow;
        }

        size_t total_slab = 0;
        if (!detail::checked_mul(slot_stride, static_cast<size_t>(effective_cap),
                                 total_slab)) {
            return GdpForkStatus::ShapeOverflow;
        }

        uint8_t* raw = static_cast<uint8_t*>(
            ::operator new(total_slab, std::align_val_t{kSlabAlignment}, std::nothrow));
        if (!raw) {
            return GdpForkStatus::AllocationFailed;
        }
        std::memset(raw, 0, total_slab);

        slab_.reset(raw);
        slab_bytes_ = total_slab;
        slot_stride_ = slot_stride;
        state_q_off_ = state_q_off;
        state_s_off_ = state_s_off;
        conv_off_ = conv_off;

        cfg_ = cfg;
        cfg_.backend = resolve_backend(cfg.backend);
        capacity_ = effective_cap;
        nodes_.assign(capacity_, TreeNode{});
        for (uint32_t i = 0; i < capacity_; ++i) {
            uint8_t* base = slab_.get() + static_cast<size_t>(i) * slot_stride_;
            nodes_[i].node_id = i;
            nodes_[i].state_q = reinterpret_cast<int8_t*>(base + state_q_off_);
            nodes_[i].state_scales_fp16 =
                reinterpret_cast<uint16_t*>(base + state_s_off_);
            nodes_[i].conv_ring =
                (conv_b > 0) ? static_cast<void*>(base + conv_off_) : nullptr;
        }

        free_list_.clear();
        free_list_.reserve(capacity_);
        for (uint32_t i = capacity_; i > 0; --i) {
            free_list_.push_back(i - 1);
        }

        branches_.clear();
        branches_.reserve(static_cast<size_t>(capacity_) * 4u);
        row_scratch_.assign(cfg_.shape.row_len(), 0.0f);
        initialized_ = true;
        return GdpForkStatus::Ok;
    }

    void reset() noexcept {
        slab_.reset();
        slab_bytes_ = 0;
        slot_stride_ = 0;
        state_q_off_ = 0;
        state_s_off_ = 0;
        conv_off_ = 0;
        capacity_ = 0;
        nodes_.clear();
        free_list_.clear();
        branches_.clear();
        row_scratch_.clear();
        used_nodes_ = 0;
        logical_step_ = 0;
        next_generation_ = 1;
        next_kv_group_id_ = 1;
        total_snapshots_ = 0;
        total_restores_ = 0;
        total_forks_ = 0;
        total_releases_ = 0;
        total_evictions_ = 0;
        last_quantize_us_ = 0.0;
        last_restore_us_ = 0.0;
        last_eviction_ = EvictionRecord{};
        initialized_ = false;
    }

    bool initialized() const noexcept { return initialized_; }
    const GdpForkTreeConfig& config() const noexcept { return cfg_; }
    const GdpStateShape& shape() const noexcept { return cfg_.shape; }
    uint32_t capacity() const noexcept { return capacity_; }
    uint32_t used_nodes() const noexcept { return used_nodes_; }
    const EvictionRecord& last_eviction() const noexcept { return last_eviction_; }
    void set_marconi_config(const MarconiConfig& m) noexcept { cfg_.marconi = m; }

    // ------------------------------------------------------------------------
    // Snapshot an active FP32/BF16 GDP-H3 state + exact conv_k=4 ring
    // ------------------------------------------------------------------------
    GdpForkStatus snapshot(const SnapshotRequest& req,
                           uint32_t* out_node_id,
                           QuantErrorStats* out_telemetry = nullptr,
                           EvictionRecord* out_evicted = nullptr) {
        if (!initialized_) return GdpForkStatus::NotInitialized;
        if (!out_node_id) return GdpForkStatus::InvalidArgument;
        *out_node_id = kInvalidNodeId;
        if (out_evicted) *out_evicted = EvictionRecord{};

        const bool has_fp32_state = (req.active_state_fp32 != nullptr);
        const bool has_bf16_state = (req.active_state_bf16 != nullptr);
        if (has_fp32_state == has_bf16_state) {
            return GdpForkStatus::InvalidArgument;
        }
        const size_t conv_elems = cfg_.shape.conv_elems();
        if (conv_elems > 0) {
            const bool has_fp32_conv = (req.active_conv_fp32 != nullptr);
            const bool has_fp16_conv = (req.active_conv_fp16 != nullptr);
            if (has_fp32_conv == has_fp16_conv) {
                return GdpForkStatus::InvalidArgument;
            }
        }

        if (req.parent_id != kInvalidNodeId) {
            if (!is_valid_occupied(req.parent_id)) {
                return GdpForkStatus::InvalidNode;
            }
            const TreeNode& p = nodes_[req.parent_id];
            if (req.token_pos < p.token_pos ||
                req.dsa_kv_cow_len < p.dsa_kv.dsa_kv_cow_len) {
                return GdpForkStatus::InvalidArgument;
            }
        }

        // Evict one Marconi leaf if full, strictly protecting req.parent_id.
        if (free_list_.empty()) {
            EvictionRecord rec{};
            const GdpForkStatus es = evict_one_marconi(&rec, req.parent_id);
            if (es != GdpForkStatus::Ok) {
                return GdpForkStatus::PoolFullProtected;
            }
            if (out_evicted) *out_evicted = rec;
        }

        const uint32_t id = free_list_.back();
        free_list_.pop_back();
        TreeNode& node = nodes_[id];

        const double t0 = detail::now_us();
        uint64_t nf = 0;
        uint64_t sat = 0;
        QuantBackend used_backend = cfg_.backend;
        if (has_fp32_state) {
            used_backend = quantize_state_rows_fp32(
                req.active_state_fp32, node.state_q, node.state_scales_fp16,
                cfg_.shape.num_rows(), cfg_.shape.row_len(), cfg_.backend, &nf,
                &sat);
        } else {
            used_backend = quantize_state_rows_bf16(
                req.active_state_bf16, node.state_q, node.state_scales_fp16,
                cfg_.shape.num_rows(), cfg_.shape.row_len(), row_scratch_,
                cfg_.backend, &nf, &sat);
        }

        // Exact conv_k=4 ring preservation (never quantized to INT8/INT4).
        if (conv_elems > 0) {
            copy_conv_in(req, node.conv_ring, conv_elems);
        }
        const double quant_us = detail::now_us() - t0;

        ++logical_step_;
        node.occupied = true;
        node.generation = next_generation_++;
        node.parent_id = req.parent_id;
        node.token_pos = req.token_pos;
        node.token_hash = req.token_hash;
        node.confidence_score = req.confidence_score;
        node.reuse_bias = req.reuse_bias;
        node.ref_count = req.acquire_branch_ref ? 1u : 0u;
        node.child_count = 0u;
        node.reuse_count = 0u;
        node.created_step = logical_step_;
        node.last_access_step = logical_step_;
        node.lora_id = req.lora_id;
        node.pinned = req.pinned;
        node.size_bytes = cfg_.shape.total_node_bytes();

        // CoW DSA KV handle tracking.
        node.dsa_kv = DsaKvCowHandle{};
        node.dsa_kv.dsa_kv_cow_len = req.dsa_kv_cow_len;
        if (req.kv_block_group_id != 0) {
            node.dsa_kv.kv_block_group_id = req.kv_block_group_id;
            node.dsa_kv.is_shared = (req.parent_id != kInvalidNodeId);
        } else if (req.parent_id != kInvalidNodeId) {
            node.dsa_kv.kv_block_group_id =
                nodes_[req.parent_id].dsa_kv.kv_block_group_id;
            node.dsa_kv.is_shared = true;
        } else {
            node.dsa_kv.kv_block_group_id = next_kv_group_id_++;
            node.dsa_kv.is_shared = false;
        }
        node.dsa_kv.cow_ref_count = 1u;

        if (req.parent_id != kInvalidNodeId) {
            ++nodes_[req.parent_id].child_count;
            ++nodes_[req.parent_id].dsa_kv.cow_ref_count;
        }

        ++used_nodes_;
        ++total_snapshots_;
        last_quantize_us_ = quant_us;
        *out_node_id = id;

        if (out_telemetry && (req.collect_telemetry || cfg_.compute_telemetry_on_snapshot)) {
            if (has_fp32_state) {
                *out_telemetry = compute_quant_error_stats(
                    req.active_state_fp32, node.state_q, node.state_scales_fp16,
                    cfg_.shape.num_rows(), cfg_.shape.row_len());
            } else {
                *out_telemetry = compute_error_vs_bf16(
                    req.active_state_bf16, node.state_q, node.state_scales_fp16);
            }
            out_telemetry->non_finite_inputs = nf;
            out_telemetry->saturated_elems = sat;
            out_telemetry->quantize_us = quant_us;
            out_telemetry->backend_used = used_backend;
            if (conv_elems > 0 && req.active_conv_fp32) {
                eval_conv_error(req.active_conv_fp32, node.conv_ring, conv_elems,
                                out_telemetry->conv_max_abs_err,
                                out_telemetry->conv_rel_l2);
            }
        } else if (out_telemetry) {
            *out_telemetry = QuantErrorStats{};
            out_telemetry->non_finite_inputs = nf;
            out_telemetry->saturated_elems = sat;
            out_telemetry->num_rows = cfg_.shape.num_rows();
            out_telemetry->num_elems = cfg_.shape.state_elems();
            out_telemetry->quantize_us = quant_us;
            out_telemetry->backend_used = used_backend;
        }

        return GdpForkStatus::Ok;
    }

    // Convenience overload for active FP32 GDP-H3 state + exact FP32 conv ring.
    GdpForkStatus snapshot(uint32_t parent_id,
                           uint64_t token_pos,
                           uint64_t token_hash,
                           uint64_t dsa_kv_cow_len,
                           const float* active_state_fp32,
                           const float* active_conv_fp32,
                           float confidence_score,
                           bool pinned,
                           uint32_t* out_node_id,
                           QuantErrorStats* out_telemetry = nullptr,
                           EvictionRecord* out_evicted = nullptr) {
        SnapshotRequest req{};
        req.parent_id = parent_id;
        req.token_pos = token_pos;
        req.token_hash = token_hash;
        req.dsa_kv_cow_len = dsa_kv_cow_len;
        req.active_state_fp32 = active_state_fp32;
        req.active_conv_fp32 = active_conv_fp32;
        req.confidence_score = confidence_score;
        req.pinned = pinned;
        req.collect_telemetry = (out_telemetry != nullptr);
        return snapshot(req, out_node_id, out_telemetry, out_evicted);
    }

    // ------------------------------------------------------------------------
    // Restore a resting INT8 snapshot into an active FP32/BF16 running slot
    // ------------------------------------------------------------------------
    GdpForkStatus restore(uint32_t node_id,
                          float* out_state_fp32,
                          float* out_conv_fp32 = nullptr,
                          RestoreMetadata* out_meta = nullptr) {
        if (!initialized_) return GdpForkStatus::NotInitialized;
        if (!is_valid_occupied(node_id)) return GdpForkStatus::InvalidNode;
        if (!out_state_fp32) return GdpForkStatus::InvalidArgument;
        const size_t conv_elems = cfg_.shape.conv_elems();
        if (conv_elems > 0 && !out_conv_fp32) {
            return GdpForkStatus::InvalidArgument;
        }

        TreeNode& node = nodes_[node_id];
        const double t0 = detail::now_us();
        dequantize_state_rows_fp32(node.state_q, node.state_scales_fp16,
                                   out_state_fp32, cfg_.shape.num_rows(),
                                   cfg_.shape.row_len(), cfg_.backend);
        if (conv_elems > 0) {
            copy_conv_out_fp32(node.conv_ring, out_conv_fp32, conv_elems);
        }
        const double restore_us = detail::now_us() - t0;

        ++logical_step_;
        node.last_access_step = logical_step_;
        ++node.reuse_count;
        ++total_restores_;
        last_restore_us_ = restore_us;

        if (out_meta) {
            out_meta->node_id = node_id;
            out_meta->parent_id = node.parent_id;
            out_meta->token_pos = node.token_pos;
            out_meta->token_hash = node.token_hash;
            out_meta->dsa_kv = node.dsa_kv;
            out_meta->confidence_score = node.confidence_score;
            out_meta->ref_count = node.ref_count;
            out_meta->reuse_count = node.reuse_count;
            out_meta->lora_id = node.lora_id;
            out_meta->restore_us = restore_us;
        }
        return GdpForkStatus::Ok;
    }

    GdpForkStatus restore_bf16(uint32_t node_id,
                               uint16_t* out_state_bf16,
                               float* out_conv_fp32 = nullptr,
                               RestoreMetadata* out_meta = nullptr) {
        if (!initialized_) return GdpForkStatus::NotInitialized;
        if (!is_valid_occupied(node_id)) return GdpForkStatus::InvalidNode;
        if (!out_state_bf16) return GdpForkStatus::InvalidArgument;
        const size_t conv_elems = cfg_.shape.conv_elems();
        if (conv_elems > 0 && !out_conv_fp32) {
            return GdpForkStatus::InvalidArgument;
        }

        TreeNode& node = nodes_[node_id];
        const double t0 = detail::now_us();
        dequantize_state_rows_bf16(node.state_q, node.state_scales_fp16,
                                   out_state_bf16, cfg_.shape.num_rows(),
                                   cfg_.shape.row_len(), row_scratch_,
                                   cfg_.backend);
        if (conv_elems > 0) {
            copy_conv_out_fp32(node.conv_ring, out_conv_fp32, conv_elems);
        }
        const double restore_us = detail::now_us() - t0;

        ++logical_step_;
        node.last_access_step = logical_step_;
        ++node.reuse_count;
        ++total_restores_;
        last_restore_us_ = restore_us;

        if (out_meta) {
            out_meta->node_id = node_id;
            out_meta->parent_id = node.parent_id;
            out_meta->token_pos = node.token_pos;
            out_meta->token_hash = node.token_hash;
            out_meta->dsa_kv = node.dsa_kv;
            out_meta->confidence_score = node.confidence_score;
            out_meta->ref_count = node.ref_count;
            out_meta->reuse_count = node.reuse_count;
            out_meta->lora_id = node.lora_id;
            out_meta->restore_us = restore_us;
        }
        return GdpForkStatus::Ok;
    }

    // ------------------------------------------------------------------------
    // Branch Fork / Release (CoW reference tracking + ancestor protection)
    // ------------------------------------------------------------------------
    GdpForkStatus fork_branch(uint32_t node_id,
                              BranchHandle* out_handle = nullptr,
                              int32_t lora_id = -1) {
        if (!initialized_) return GdpForkStatus::NotInitialized;
        if (!is_valid_occupied(node_id)) return GdpForkStatus::InvalidNode;

        TreeNode& node = nodes_[node_id];
        ++logical_step_;
        ++node.ref_count;
        ++node.dsa_kv.cow_ref_count;
        node.dsa_kv.is_shared = true;
        ++node.reuse_count;
        node.last_access_step = logical_step_;
        ++total_forks_;

        if (out_handle) {
            uint32_t bid = static_cast<uint32_t>(branches_.size());
            for (uint32_t i = 0; i < branches_.size(); ++i) {
                if (!branches_[i].active) {
                    bid = i;
                    break;
                }
            }
            if (bid == branches_.size()) {
                branches_.push_back(BranchSlot{});
            }
            BranchSlot& slot = branches_[bid];
            slot.active = true;
            slot.node_id = node_id;
            slot.generation = node.generation;
            slot.lora_id = (lora_id >= 0) ? lora_id : node.lora_id;

            out_handle->branch_id = bid;
            out_handle->node_id = node_id;
            out_handle->generation = node.generation;
            out_handle->dsa_kv_cow_len = node.dsa_kv.dsa_kv_cow_len;
            out_handle->kv_block_group_id = node.dsa_kv.kv_block_group_id;
            out_handle->lora_id = slot.lora_id;
            out_handle->valid = true;
        }
        return GdpForkStatus::Ok;
    }

    GdpForkStatus release_branch(uint32_t node_id) {
        if (!initialized_) return GdpForkStatus::NotInitialized;
        if (!is_valid_occupied(node_id)) return GdpForkStatus::InvalidNode;
        TreeNode& node = nodes_[node_id];
        if (node.ref_count == 0) {
            return GdpForkStatus::RefCountUnderflow;
        }
        --node.ref_count;
        if (node.dsa_kv.cow_ref_count > 1) {
            --node.dsa_kv.cow_ref_count;
        }
        ++total_releases_;
        return GdpForkStatus::Ok;
    }

    GdpForkStatus release_branch(BranchHandle& handle) {
        if (!initialized_) return GdpForkStatus::NotInitialized;
        if (!handle.valid || handle.branch_id >= branches_.size()) {
            return GdpForkStatus::InvalidBranch;
        }
        BranchSlot& slot = branches_[handle.branch_id];
        if (!slot.active || slot.node_id != handle.node_id ||
            slot.generation != handle.generation) {
            return GdpForkStatus::InvalidBranch;
        }
        const GdpForkStatus rs = release_branch(slot.node_id);
        if (rs != GdpForkStatus::Ok) {
            return rs;
        }
        slot.active = false;
        handle.valid = false;
        return GdpForkStatus::Ok;
    }

    // ------------------------------------------------------------------------
    // Metadata Controls
    // ------------------------------------------------------------------------
    GdpForkStatus set_pinned(uint32_t node_id, bool pinned) noexcept {
        if (!initialized_) return GdpForkStatus::NotInitialized;
        if (!is_valid_occupied(node_id)) return GdpForkStatus::InvalidNode;
        nodes_[node_id].pinned = pinned;
        return GdpForkStatus::Ok;
    }

    GdpForkStatus update_confidence(uint32_t node_id,
                                    float confidence_score) noexcept {
        if (!initialized_) return GdpForkStatus::NotInitialized;
        if (!is_valid_occupied(node_id)) return GdpForkStatus::InvalidNode;
        nodes_[node_id].confidence_score = confidence_score;
        return GdpForkStatus::Ok;
    }

    GdpForkStatus update_reuse_bias(uint32_t node_id, float reuse_bias) noexcept {
        if (!initialized_) return GdpForkStatus::NotInitialized;
        if (!is_valid_occupied(node_id)) return GdpForkStatus::InvalidNode;
        nodes_[node_id].reuse_bias = reuse_bias;
        return GdpForkStatus::Ok;
    }

    // ------------------------------------------------------------------------
    // Marconi Eviction & Queries
    // ------------------------------------------------------------------------
    bool is_evictable(uint32_t node_id,
                      uint32_t protected_node_id = kInvalidNodeId) const noexcept {
        if (!initialized_ || !is_valid_occupied(node_id)) return false;
        if (node_id == protected_node_id) return false;
        const TreeNode& node = nodes_[node_id];
        if (node.pinned) return false;
        if (node.ref_count > 0) return false;
        if (node.child_count > 0) return false;
        return true;
    }

    // Explicit ancestry check (redundant with child_count > 0 for active
    // branches, exposed for invariant verification and diagnostics).
    bool is_ancestor_of_active_branch(uint32_t node_id) const noexcept {
        if (!initialized_ || !is_valid_occupied(node_id)) return false;
        for (uint32_t i = 0; i < capacity_; ++i) {
            if (!nodes_[i].occupied || (nodes_[i].ref_count == 0 && !nodes_[i].pinned)) {
                continue;
            }
            uint32_t cur = i;
            uint32_t steps = 0;
            while (cur != kInvalidNodeId && steps <= capacity_) {
                if (cur == node_id) {
                    return true;
                }
                cur = nodes_[cur].parent_id;
                ++steps;
            }
        }
        return false;
    }

    double marconi_score(uint32_t node_id) const noexcept {
        if (!initialized_ || !is_valid_occupied(node_id)) return 0.0;
        const TreeNode& n = nodes_[node_id];
        const uint64_t age =
            (logical_step_ > n.last_access_step) ? (logical_step_ - n.last_access_step)
                                                 : 0;
        const double reuse = compute_marconi_forecasted_reuse(
            n.confidence_score, n.reuse_bias, n.reuse_count, age, cfg_.marconi);
        const double flops = compute_marconi_prefill_flops(n.token_pos, cfg_.marconi);
        return compute_marconi_score(reuse, flops, n.size_bytes);
    }

    uint32_t find_eviction_victim(
        uint32_t protected_node_id = kInvalidNodeId) const noexcept {
        if (!initialized_) return kInvalidNodeId;
        uint32_t victim = kInvalidNodeId;
        double best_low_score = std::numeric_limits<double>::infinity();
        uint64_t oldest_access = std::numeric_limits<uint64_t>::max();
        for (uint32_t i = 0; i < capacity_; ++i) {
            if (!is_evictable(i, protected_node_id)) continue;
            const double s = marconi_score(i);
            const uint64_t acc = nodes_[i].last_access_step;
            if (victim == kInvalidNodeId || s < best_low_score ||
                (s == best_low_score && acc < oldest_access)) {
                victim = i;
                best_low_score = s;
                oldest_access = acc;
            }
        }
        return victim;
    }

    GdpForkStatus evict_node(uint32_t node_id, EvictionRecord* out_rec = nullptr) {
        if (!initialized_) return GdpForkStatus::NotInitialized;
        if (!is_valid_occupied(node_id)) return GdpForkStatus::InvalidNode;
        if (!is_evictable(node_id)) return GdpForkStatus::NodeProtected;

        TreeNode& node = nodes_[node_id];
        EvictionRecord rec{};
        rec.node_id = node_id;
        rec.parent_id = node.parent_id;
        rec.token_pos = node.token_pos;
        rec.token_hash = node.token_hash;
        rec.dsa_kv_cow_len = node.dsa_kv.dsa_kv_cow_len;
        rec.kv_block_group_id = node.dsa_kv.kv_block_group_id;
        rec.marconi_score = marconi_score(node_id);
        rec.freed_bytes = node.size_bytes;
        rec.valid = true;

        if (node.parent_id != kInvalidNodeId && is_valid_occupied(node.parent_id)) {
            TreeNode& p = nodes_[node.parent_id];
            if (p.child_count > 0) --p.child_count;
            if (p.dsa_kv.cow_ref_count > 1) --p.dsa_kv.cow_ref_count;
        }

        node.occupied = false;
        node.parent_id = kInvalidNodeId;
        node.token_pos = 0;
        node.token_hash = 0;
        node.dsa_kv = DsaKvCowHandle{};
        node.confidence_score = 0.0f;
        node.reuse_bias = 1.0f;
        node.ref_count = 0;
        node.child_count = 0;
        node.reuse_count = 0;
        node.pinned = false;
        node.lora_id = -1;
        node.size_bytes = 0;

        free_list_.push_back(node_id);
        --used_nodes_;
        ++total_evictions_;
        last_eviction_ = rec;
        if (out_rec) *out_rec = rec;
        return GdpForkStatus::Ok;
    }

    GdpForkStatus evict_one_marconi(EvictionRecord* out_rec = nullptr,
                                    uint32_t protected_node_id = kInvalidNodeId) {
        if (!initialized_) return GdpForkStatus::NotInitialized;
        const uint32_t victim = find_eviction_victim(protected_node_id);
        if (victim == kInvalidNodeId) {
            return GdpForkStatus::PoolFullProtected;
        }
        return evict_node(victim, out_rec);
    }

    uint32_t find_longest_prefix_match(uint64_t token_hash,
                                       uint64_t max_token_pos) const noexcept {
        if (!initialized_) return kInvalidNodeId;
        uint32_t best = kInvalidNodeId;
        uint64_t best_pos = 0;
        for (uint32_t i = 0; i < capacity_; ++i) {
            const TreeNode& n = nodes_[i];
            if (!n.occupied || n.token_hash != token_hash || n.token_pos > max_token_pos) {
                continue;
            }
            if (best == kInvalidNodeId || n.token_pos > best_pos) {
                best = i;
                best_pos = n.token_pos;
            }
        }
        return best;
    }

    std::vector<uint32_t> ancestor_chain(uint32_t node_id) const {
        std::vector<uint32_t> chain;
        if (!initialized_ || !is_valid_occupied(node_id)) return chain;
        uint32_t cur = node_id;
        uint32_t steps = 0;
        while (cur != kInvalidNodeId && is_valid_occupied(cur) && steps <= capacity_) {
            chain.push_back(cur);
            cur = nodes_[cur].parent_id;
            ++steps;
        }
        return chain;
    }

    bool get_node(uint32_t node_id, NodeView& out) const noexcept {
        if (!initialized_ || !is_valid_occupied(node_id)) return false;
        const TreeNode& n = nodes_[node_id];
        out.node_id = n.node_id;
        out.generation = n.generation;
        out.parent_id = n.parent_id;
        out.token_pos = n.token_pos;
        out.token_hash = n.token_hash;
        out.dsa_kv = n.dsa_kv;
        out.confidence_score = n.confidence_score;
        out.reuse_bias = n.reuse_bias;
        out.ref_count = n.ref_count;
        out.child_count = n.child_count;
        out.reuse_count = n.reuse_count;
        out.created_step = n.created_step;
        out.last_access_step = n.last_access_step;
        out.lora_id = n.lora_id;
        out.occupied = n.occupied;
        out.pinned = n.pinned;
        out.evictable = is_evictable(node_id);
        out.size_bytes = n.size_bytes;
        out.marconi_score = marconi_score(node_id);
        out.state_q = n.state_q;
        out.state_scales_fp16 = n.state_scales_fp16;
        out.conv_ring = n.conv_ring;
        return true;
    }

    PoolStats stats() const noexcept {
        PoolStats st{};
        if (!initialized_) return st;
        st.capacity = capacity_;
        st.used_nodes = used_nodes_;
        st.free_nodes = static_cast<uint32_t>(free_list_.size());
        for (uint32_t i = 0; i < capacity_; ++i) {
            if (!nodes_[i].occupied) continue;
            if (is_evictable(i)) ++st.evictable_nodes;
            if (nodes_[i].pinned) ++st.pinned_nodes;
            if (nodes_[i].ref_count > 0) ++st.active_ref_nodes;
            st.used_snapshot_bytes += nodes_[i].size_bytes;
        }
        for (const auto& b : branches_) {
            if (b.active) ++st.active_branch_handles;
        }
        st.bytes_per_node = cfg_.shape.total_node_bytes();
        st.state_bytes_per_node = cfg_.shape.state_snapshot_bytes();
        st.conv_bytes_per_node = cfg_.shape.conv_bytes();
        st.slab_allocated_bytes = slab_bytes_;
        st.budget_bytes = cfg_.memory_budget_bytes;
        st.active_fp32_equiv_bytes = cfg_.shape.total_active_fp32_bytes();
        st.state_compression_ratio = cfg_.shape.state_compression_ratio();
        st.total_compression_ratio = cfg_.shape.total_compression_ratio();
        st.logical_step = logical_step_;
        st.total_snapshots = total_snapshots_;
        st.total_restores = total_restores_;
        st.total_forks = total_forks_;
        st.total_releases = total_releases_;
        st.total_evictions = total_evictions_;
        st.last_quantize_us = last_quantize_us_;
        st.last_restore_us = last_restore_us_;
        st.backend = cfg_.backend;
        return st;
    }

private:
    struct AlignedDeleter {
        void operator()(uint8_t* p) const noexcept {
            if (p) {
                ::operator delete(p, std::align_val_t{kSlabAlignment});
            }
        }
    };

    struct TreeNode {
        uint32_t node_id = kInvalidNodeId;
        uint64_t generation = 0;
        uint32_t parent_id = kInvalidNodeId;
        uint64_t token_pos = 0;
        uint64_t token_hash = 0;
        DsaKvCowHandle dsa_kv{};
        float confidence_score = 1.0f;
        float reuse_bias = 1.0f;
        uint32_t ref_count = 0;
        uint32_t child_count = 0;
        uint32_t reuse_count = 0;
        uint64_t created_step = 0;
        uint64_t last_access_step = 0;
        int32_t lora_id = -1;
        bool occupied = false;
        bool pinned = false;
        size_t size_bytes = 0;
        int8_t* state_q = nullptr;
        uint16_t* state_scales_fp16 = nullptr;
        void* conv_ring = nullptr;
    };

    struct BranchSlot {
        bool active = false;
        uint32_t node_id = kInvalidNodeId;
        uint64_t generation = 0;
        int32_t lora_id = -1;
    };

    bool is_valid_occupied(uint32_t node_id) const noexcept {
        return node_id < capacity_ && nodes_[node_id].occupied;
    }

    void copy_conv_in(const SnapshotRequest& req,
                      void* dst_conv,
                      size_t conv_elems) const noexcept {
        if (!dst_conv || conv_elems == 0) return;
        if (cfg_.shape.conv_storage == ConvStorageMode::ExactFp32) {
            float* dst = static_cast<float*>(dst_conv);
            if (req.active_conv_fp32) {
                std::memcpy(dst, req.active_conv_fp32, conv_elems * sizeof(float));
            } else if (req.active_conv_fp16) {
                for (size_t i = 0; i < conv_elems; ++i) {
                    dst[i] = fp16_bits_to_float(req.active_conv_fp16[i]);
                }
            }
        } else {
            uint16_t* dst = static_cast<uint16_t*>(dst_conv);
            if (req.active_conv_fp16) {
                std::memcpy(dst, req.active_conv_fp16, conv_elems * sizeof(uint16_t));
            } else if (req.active_conv_fp32) {
                for (size_t i = 0; i < conv_elems; ++i) {
                    dst[i] = float_to_fp16_bits(req.active_conv_fp32[i]);
                }
            }
        }
    }

    void copy_conv_out_fp32(const void* src_conv,
                            float* dst_conv,
                            size_t conv_elems) const noexcept {
        if (!src_conv || !dst_conv || conv_elems == 0) return;
        if (cfg_.shape.conv_storage == ConvStorageMode::ExactFp32) {
            std::memcpy(dst_conv, src_conv, conv_elems * sizeof(float));
        } else {
            const uint16_t* src = static_cast<const uint16_t*>(src_conv);
            for (size_t i = 0; i < conv_elems; ++i) {
                dst_conv[i] = fp16_bits_to_float(src[i]);
            }
        }
    }

    void eval_conv_error(const float* ref_conv,
                         const void* stored_conv,
                         size_t conv_elems,
                         double& out_max_abs,
                         double& out_rel_l2) const noexcept {
        double sum_ref_sq = 0.0;
        double sum_err_sq = 0.0;
        double max_abs = 0.0;
        for (size_t i = 0; i < conv_elems; ++i) {
            const float x = ref_conv[i];
            const float y = (cfg_.shape.conv_storage == ConvStorageMode::ExactFp32)
                                ? static_cast<const float*>(stored_conv)[i]
                                : fp16_bits_to_float(
                                      static_cast<const uint16_t*>(stored_conv)[i]);
            const double dx = static_cast<double>(x);
            const double e = static_cast<double>(y) - dx;
            const double ae = std::fabs(e);
            sum_ref_sq += dx * dx;
            sum_err_sq += e * e;
            if (ae > max_abs) max_abs = ae;
        }
        out_max_abs = max_abs;
        out_rel_l2 = (sum_ref_sq > 0.0) ? std::sqrt(sum_err_sq / sum_ref_sq) : 0.0;
    }

    QuantErrorStats compute_error_vs_bf16(const uint16_t* ref_bf16,
                                          const int8_t* q,
                                          const uint16_t* scales_fp16) const noexcept {
        QuantErrorStats st{};
        const size_t num_rows = cfg_.shape.num_rows();
        const size_t row_len = cfg_.shape.row_len();
        st.num_rows = num_rows;
        st.num_elems = num_rows * row_len;
        double sum_ref_sq = 0.0;
        double sum_hat_sq = 0.0;
        double sum_dot = 0.0;
        double sum_err_sq = 0.0;
        double sum_abs_err = 0.0;
        double max_abs_err = 0.0;
        double max_row_rel_l2 = 0.0;
        for (size_t r = 0; r < num_rows; ++r) {
            const float s = fp16_bits_to_float(scales_fp16[r]);
            double row_ref_sq = 0.0;
            double row_err_sq = 0.0;
            for (size_t i = 0; i < row_len; ++i) {
                const float x = bf16_bits_to_float(ref_bf16[r * row_len + i]);
                if (!std::isfinite(x)) {
                    ++st.non_finite_inputs;
                    continue;
                }
                const float y = static_cast<float>(q[r * row_len + i]) * s;
                const double dx = static_cast<double>(x);
                const double dy = static_cast<double>(y);
                const double e = dy - dx;
                const double ae = std::fabs(e);
                row_ref_sq += dx * dx;
                row_err_sq += e * e;
                sum_ref_sq += dx * dx;
                sum_hat_sq += dy * dy;
                sum_dot += dx * dy;
                sum_err_sq += e * e;
                sum_abs_err += ae;
                if (ae > max_abs_err) max_abs_err = ae;
            }
            if (row_ref_sq > 0.0) {
                const double rl2 = std::sqrt(row_err_sq / row_ref_sq);
                if (rl2 > max_row_rel_l2) max_row_rel_l2 = rl2;
            }
        }
        const double rn = std::sqrt(sum_ref_sq);
        const double hn = std::sqrt(sum_hat_sq);
        st.max_abs_err = max_abs_err;
        st.mean_abs_err = (st.num_elems > 0)
                              ? (sum_abs_err / static_cast<double>(st.num_elems))
                              : 0.0;
        st.state_rms = (st.num_elems > 0)
                           ? std::sqrt(sum_ref_sq / static_cast<double>(st.num_elems))
                           : 0.0;
        st.max_row_rel_l2 = max_row_rel_l2;
        if (rn > 0.0) {
            st.rel_l2 = std::sqrt(sum_err_sq) / rn;
            st.cosine_sim = (hn > 0.0) ? (sum_dot / (rn * hn)) : 0.0;
        }
        return st;
    }

    bool initialized_ = false;
    GdpForkTreeConfig cfg_{};
    uint32_t capacity_ = 0;
    std::unique_ptr<uint8_t[], AlignedDeleter> slab_{};
    size_t slab_bytes_ = 0;
    size_t slot_stride_ = 0;
    size_t state_q_off_ = 0;
    size_t state_s_off_ = 0;
    size_t conv_off_ = 0;
    std::vector<TreeNode> nodes_{};
    std::vector<uint32_t> free_list_{};
    std::vector<BranchSlot> branches_{};
    std::vector<float> row_scratch_{};
    uint32_t used_nodes_ = 0;
    uint64_t logical_step_ = 0;
    uint64_t next_generation_ = 1;
    uint64_t next_kv_group_id_ = 1;
    uint64_t total_snapshots_ = 0;
    uint64_t total_restores_ = 0;
    uint64_t total_forks_ = 0;
    uint64_t total_releases_ = 0;
    uint64_t total_evictions_ = 0;
    double last_quantize_us_ = 0.0;
    double last_restore_us_ = 0.0;
    EvictionRecord last_eviction_{};
};

}  // namespace hf::nemochonk::gdp_forktree
