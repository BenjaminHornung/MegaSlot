#pragma once

// Wave-14 W14-3: IndexPool-4x Compressed Gated-DSA Indexer Keys Header
//
// Ported and hardened from Modell's dry-run generator:
//   nemochonk_torch/indexpool_4x_dsa.py
//   outputs/local_0cu_20261224/indexpool_4x_dryrun/nemochonk_indexpool_4x.hpp
//
// Transfer #2: tencent/Hy4.1-flash compressed_indexer_* -> NemoChonk-95B NoPE-DSA
//   - Exact 4x compression (compress_ratio=4, group_topk=512 -> candidate_topk=2048)
//   - FP8 shared indexer key layout (8x NoPE-DSA, D=128, 1 B/elem):
//       1024 B/tok -> 256 B/tok (4.00x, 75.0% reduction)
//       @ 1M (1,048,576 tok): 1024.0 MiB -> 256.0 MiB (-768.0 MiB saved, 4x faster scan!)
//   - WHT-128 INT4 packed row layout (interoperable with nemochonk_avx512_indexer.hpp):
//       72 B/tok -> 18 B/tok amortized (4.00x exact!)
//       8x DSA layers: 576 B/tok -> 144 B/tok
//   - MANDATORY max-pooling for certified 0-FN upper-bound safety:
//       * MaxAbs (4x exact, -768 MiB @ 1M): k_abs[d] = max_{j in G} |k_{j,d}|
//         Unconditional signed 0-FN bound:
//           sum_d |q_d| * k_abs[d] >= max_{j in G} |dot(q, k_j)| >= max_{j in G} dot(q, k_j)
//       * MaxElementwise (4x exact, -768 MiB @ 1M): k_max[d] = max_{j in G} k_{j,d}
//         Exact 0-FN bound for non-negative queries (q_d >= 0):
//           dot(q, k_max) >= max_{j in G} dot(q, k_j) >= dot(q, mean(G))
//       * MinMaxEnvelope (2x tighter signed bound, optional): stores (k_min, k_max).
//       * Mean / Gated / L2Weighted / MaxNorm are NOT certified 0-FN upper bounds and
//         are rejected by validate_config(..., require_zero_fn=true).
//
// Pure C++20 header-only: stdlib + env_compat.hpp only, hipcc-safe, zero
// JsonValue, zero heap allocations in decode hot loops.
//
// Env gate: NEFON_INDEXPOOL_4X (or MEGASLOT_INDEXPOOL_4X), default OFF.

#include "env_compat.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string_view>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define IDXPOOL4X_HD __host__ __device__
#else
#define IDXPOOL4X_HD
#endif

namespace hf::nemochonk::indexpool4x {

// ============================================================================
// Runtime Environment Gate (default OFF)
// ============================================================================

inline bool indexpool_4x_env_enabled(const char* value) noexcept {
    if (value == nullptr || value[0] == '\0') return false;
    char buf[16];
    std::size_t n = 0;
    for (const char* p = value; *p != '\0' && n < sizeof(buf) - 1; ++p, ++n) {
        char c = *p;
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        buf[n] = c;
    }
    buf[n] = '\0';
    const std::string_view sv(buf, n);
    return sv == "1" || sv == "on" || sv == "true" || sv == "yes";
}

inline bool indexpool_4x_enabled() noexcept {
    return indexpool_4x_env_enabled(hf::env::get("NEFON_INDEXPOOL_4X"));
}

// ============================================================================
// Exact Architectural Constants & Byte-Budget Static Assertions
// ============================================================================

inline constexpr std::uint64_t kMiB = 1024ull * 1024ull;

inline constexpr std::size_t kCompressRatio = 4u;
inline constexpr std::size_t kGroupTopK = 512u;
inline constexpr std::size_t kCandidateTopK = 2048u;
inline constexpr std::size_t kIndexNHeads = 16u;
inline constexpr std::size_t kIndexHeadDim = 128u;
inline constexpr std::size_t kNumDsaLayers = 8u;
inline constexpr std::size_t kIndexerDtypeBytes = 1u;  // FP8 E4M3 / INT8
inline constexpr bool kSkipFineSelect = true;
inline constexpr bool kSharedIndexerKey = true;
inline constexpr float kNormEps = 1.0e-6f;
inline constexpr std::size_t kMaxLocalRatio = 16u;

// Upward rounding safety margin for IEEE-754 FP32 dot-product upper bounds.
// Higham gamma_n = n*u / (1 - n*u) with conservative factor for multi-head sums.
inline constexpr double kUnitRoundoffF32 = 1.0 / 16777216.0;

// FP8 shared indexer key budget (matches indexpool_4x_report.json verbatim).
inline constexpr std::uint64_t kFullBytesPerTokLayer =
    (kSharedIndexerKey ? 1ull : kIndexNHeads) * kIndexHeadDim * kIndexerDtypeBytes;  // 128 B
inline constexpr std::uint64_t kFullBytesPerTokAllLayers =
    kFullBytesPerTokLayer * kNumDsaLayers;                                           // 1024 B
inline constexpr std::uint64_t kPooledBytesPerTokAllLayers =
    kFullBytesPerTokAllLayers / kCompressRatio;                                      // 256 B

inline constexpr std::uint64_t kSeq131K = 131072ull;
inline constexpr std::uint64_t kSeq1M = 1048576ull;
inline constexpr std::uint64_t kSeq4M = 4194304ull;
inline constexpr std::uint64_t kSeq8M = 8388608ull;

inline constexpr std::uint64_t kFullBytes131K = kSeq131K * kFullBytesPerTokAllLayers;
inline constexpr std::uint64_t kPooledBytes131K = (kSeq131K / kCompressRatio) * kFullBytesPerTokAllLayers;
inline constexpr std::uint64_t kSavedBytes131K = kFullBytes131K - kPooledBytes131K;

inline constexpr std::uint64_t kFullBytes1M = kSeq1M * kFullBytesPerTokAllLayers;
inline constexpr std::uint64_t kPooledBytes1M = (kSeq1M / kCompressRatio) * kFullBytesPerTokAllLayers;
inline constexpr std::uint64_t kSavedBytes1M = kFullBytes1M - kPooledBytes1M;

inline constexpr std::uint64_t kFullBytes4M = kSeq4M * kFullBytesPerTokAllLayers;
inline constexpr std::uint64_t kPooledBytes4M = (kSeq4M / kCompressRatio) * kFullBytesPerTokAllLayers;
inline constexpr std::uint64_t kSavedBytes4M = kFullBytes4M - kPooledBytes4M;

inline constexpr std::uint64_t kFullBytes8M = kSeq8M * kFullBytesPerTokAllLayers;
inline constexpr std::uint64_t kPooledBytes8M = (kSeq8M / kCompressRatio) * kFullBytesPerTokAllLayers;
inline constexpr std::uint64_t kSavedBytes8M = kFullBytes8M - kPooledBytes8M;

// WHT-128 INT4 packed row layout parity (nemochonk_avx512_indexer.hpp): 72 B -> 18 B/tok.
inline constexpr std::size_t kWht128I4PackedBytes = kIndexHeadDim / 2u;    // 64 B (128 nibbles)
inline constexpr std::size_t kWht128I4ScaleBytes = (kIndexHeadDim / 32u) * 2u;  // 8 B (4x FP16)
inline constexpr std::size_t kWht128I4RowBytes = kWht128I4PackedBytes + kWht128I4ScaleBytes;  // 72 B
inline constexpr std::size_t kWht128I4PooledBytesPerTok = kWht128I4RowBytes / kCompressRatio;  // 18 B
inline constexpr std::size_t kWht128I4Full8LBytesPerTok = kWht128I4RowBytes * kNumDsaLayers;   // 576 B
inline constexpr std::size_t kWht128I4Pooled8LBytesPerTok = kWht128I4PooledBytesPerTok * kNumDsaLayers;  // 144 B

static_assert(kCompressRatio == 4u, "IndexPool-4x requires exact compress_ratio == 4");
static_assert(kCandidateTopK == kGroupTopK * kCompressRatio,
              "candidate_topk must equal group_topk * compress_ratio");
static_assert(kFullBytesPerTokLayer == 128ull, "Shared FP8 D=128 key must be 128 B/tok/layer");
static_assert(kFullBytesPerTokAllLayers == 1024ull, "8x NoPE-DSA FP8 keys must be 1024 B/tok");
static_assert(kPooledBytesPerTokAllLayers == 256ull, "4x pooled FP8 keys must be 256 B/tok");
static_assert(kFullBytesPerTokAllLayers == kCompressRatio * kPooledBytesPerTokAllLayers,
              "FP8 indexer key reduction must be exact 4x");

static_assert(kFullBytes131K == 128ull * kMiB && kPooledBytes131K == 32ull * kMiB &&
                  kSavedBytes131K == 96ull * kMiB,
              "131K budget must be 128 -> 32 MiB (-96 MiB)");
static_assert(kFullBytes1M == 1024ull * kMiB && kPooledBytes1M == 256ull * kMiB &&
                  kSavedBytes1M == 768ull * kMiB,
              "1M budget must be 1024 -> 256 MiB (-768 MiB)");
static_assert(kFullBytes4M == 4096ull * kMiB && kPooledBytes4M == 1024ull * kMiB &&
                  kSavedBytes4M == 3072ull * kMiB,
              "4M budget must be 4096 -> 1024 MiB (-3072 MiB)");
static_assert(kFullBytes8M == 8192ull * kMiB && kPooledBytes8M == 2048ull * kMiB &&
                  kSavedBytes8M == 6144ull * kMiB,
              "8M budget must be 8192 -> 2048 MiB (-6144 MiB)");

static_assert(kWht128I4RowBytes == 72u, "WHT-128 INT4 row must be exactly 72 B/tok");
static_assert(kWht128I4PooledBytesPerTok == 18u, "4x pooled WHT-128 INT4 must be exactly 18 B/tok");
static_assert(kWht128I4PooledBytesPerTok * kCompressRatio == kWht128I4RowBytes,
              "WHT-128 INT4 4x compression must be exact (72 -> 18 B/tok)");
static_assert(kWht128I4Full8LBytesPerTok == 576u && kWht128I4Pooled8LBytesPerTok == 144u,
              "8x DSA WHT-128 INT4 must be exact 576 -> 144 B/tok");

// ============================================================================
// Pooling Modes & Mandatory 0-FN Upper-Bound Certification
// ============================================================================

enum class PoolingMode : std::uint8_t {
    Gated = 0,           // Distilled salience-gated heuristic (NOT certified 0-FN)
    MaxNorm = 1,         // Max-L2-norm representative token (NOT certified 0-FN)
    MaxElementwise = 2,  // 4x elementwise max (0-FN certified for q >= 0 ONLY)
    Mean = 3,            // Arithmetic mean (NOT certified 0-FN; drops isolated needles!)
    L2Weighted = 4,      // L2 softmax weighted average (NOT certified 0-FN)
    MaxAbs = 5,          // 4x elementwise max |k| (unconditional signed 0-FN upper bound!)
    MinMaxEnvelope = 6,  // 2x [min, max] envelope (tighter unconditional signed 0-FN bound!)
};

inline constexpr PoolingMode kDefaultCertifiedPoolingMode = PoolingMode::MaxAbs;
inline constexpr PoolingMode kDistilledHeuristicPoolingMode = PoolingMode::Gated;

IDXPOOL4X_HD inline constexpr bool is_max_pooling_mode(PoolingMode m) noexcept {
    return m == PoolingMode::MaxNorm ||
           m == PoolingMode::MaxElementwise ||
           m == PoolingMode::MaxAbs ||
           m == PoolingMode::MinMaxEnvelope;
}

IDXPOOL4X_HD inline constexpr bool has_unconditional_signed_0fn_bound(PoolingMode m) noexcept {
    return m == PoolingMode::MaxAbs || m == PoolingMode::MinMaxEnvelope;
}

IDXPOOL4X_HD inline constexpr bool is_certified_0fn_mode(
    PoolingMode m,
    bool non_negative_queries = false) noexcept {
    if (m == PoolingMode::MaxAbs || m == PoolingMode::MinMaxEnvelope) return true;
    if (m == PoolingMode::MaxElementwise && non_negative_queries) return true;
    return false;
}

IDXPOOL4X_HD inline constexpr bool is_exact_4x_storage(PoolingMode m) noexcept {
    return m != PoolingMode::MinMaxEnvelope;
}

static_assert(is_certified_0fn_mode(PoolingMode::MaxAbs, false), "MaxAbs must be unconditional 0-FN");
static_assert(is_certified_0fn_mode(PoolingMode::MinMaxEnvelope, false),
              "MinMaxEnvelope must be unconditional 0-FN");
static_assert(!is_certified_0fn_mode(PoolingMode::MaxElementwise, false),
              "MaxElementwise is only 0-FN for non-negative queries");
static_assert(is_certified_0fn_mode(PoolingMode::MaxElementwise, true),
              "MaxElementwise must be 0-FN for non-negative queries");
static_assert(!is_certified_0fn_mode(PoolingMode::Mean, true),
              "Mean pooling MUST NEVER be certified 0-FN");
static_assert(!is_certified_0fn_mode(PoolingMode::Gated, true),
              "Gated pooling MUST NEVER be certified 0-FN");
static_assert(!is_certified_0fn_mode(PoolingMode::L2Weighted, true),
              "L2Weighted pooling MUST NEVER be certified 0-FN");
static_assert(is_exact_4x_storage(PoolingMode::MaxAbs) &&
                  is_exact_4x_storage(PoolingMode::MaxElementwise),
              "MaxAbs and MaxElementwise must preserve exact 4x storage");

struct IndexPoolConfig {
    std::size_t compress_ratio = kCompressRatio;
    std::size_t group_topk = kGroupTopK;
    std::size_t index_n_heads = kIndexNHeads;
    std::size_t index_head_dim = kIndexHeadDim;
    std::size_t num_dsa_layers = kNumDsaLayers;
    PoolingMode pooling_mode = kDefaultCertifiedPoolingMode;
    bool skip_fine_select = kSkipFineSelect;
    bool require_zero_fn = true;
    bool non_negative_queries = false;
};

IDXPOOL4X_HD inline constexpr bool validate_config(const IndexPoolConfig& cfg) noexcept {
    if (cfg.compress_ratio == 0u || cfg.compress_ratio > kMaxLocalRatio) return false;
    if (cfg.group_topk == 0u || cfg.index_n_heads == 0u || cfg.index_head_dim == 0u) return false;
    if (cfg.num_dsa_layers == 0u) return false;
    if (cfg.require_zero_fn &&
        !is_certified_0fn_mode(cfg.pooling_mode, cfg.non_negative_queries)) {
        return false;
    }
    return true;
}

// Distilled GateParams from Modell's 80-step max-teacher run (indexpool_4x_report.json).
struct GateParams {
    float w_l2 = 0.94528544f;
    float w_linf = 0.76455241f;
    float w_rel = 0.96133488f;
    float inv_temp = 1.37043822f;
    const float* gate_proj = nullptr;  // Optional [head_dim] projection weights
};

alignas(64) inline constexpr float kGateProjDefault[kIndexHeadDim] = {
    0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
    0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
    0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
    0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
    0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
    0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
    0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
    0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
};

struct GroupScore {
    std::uint32_t group_idx = 0u;
    float score = -std::numeric_limits<float>::infinity();
};

struct ScoredToken {
    std::uint32_t token_idx = 0u;
    float score = -std::numeric_limits<float>::infinity();
};

IDXPOOL4X_HD inline constexpr std::size_t num_compressed_groups(
    std::size_t seq_len,
    std::size_t ratio = kCompressRatio) noexcept {
    return (seq_len == 0u || ratio == 0u) ? 0u : ((seq_len + ratio - 1u) / ratio);
}

IDXPOOL4X_HD inline constexpr std::size_t group_valid_count(
    std::size_t group_idx,
    std::size_t seq_len,
    std::size_t ratio = kCompressRatio) noexcept {
    if (ratio == 0u) return 0u;
    const std::size_t start = group_idx * ratio;
    if (start >= seq_len) return 0u;
    const std::size_t rem = seq_len - start;
    return (rem < ratio) ? rem : ratio;
}

// ============================================================================
// Exact FP32 Block Pooling Kernels (Zero Heap Allocations, NaN Fail-Closed)
// ============================================================================

IDXPOOL4X_HD inline void pool_block_mean_fp32(const float* block_keys,
                                              std::size_t valid_count,
                                              std::size_t head_dim,
                                              std::size_t token_stride,
                                              float* out_key) noexcept {
    if (out_key == nullptr) return;
    if (block_keys == nullptr || valid_count == 0u) {
        for (std::size_t d = 0u; d < head_dim; ++d) out_key[d] = 0.0f;
        return;
    }
    const double inv_n = 1.0 / static_cast<double>(valid_count);
    for (std::size_t d = 0u; d < head_dim; ++d) {
        double acc = 0.0;
        for (std::size_t j = 0u; j < valid_count; ++j) {
            acc += static_cast<double>(block_keys[j * token_stride + d]);
        }
        out_key[d] = static_cast<float>(acc * inv_n);
    }
}

IDXPOOL4X_HD inline std::uint32_t pool_block_max_norm_fp32(const float* block_keys,
                                                           std::size_t valid_count,
                                                           std::size_t head_dim,
                                                           std::size_t token_stride,
                                                           float* out_key) noexcept {
    if (out_key == nullptr) return 0u;
    if (block_keys == nullptr || valid_count == 0u) {
        for (std::size_t d = 0u; d < head_dim; ++d) out_key[d] = 0.0f;
        return 0u;
    }
    std::size_t best_j = 0u;
    double best_norm_sq = -1.0;
    for (std::size_t j = 0u; j < valid_count; ++j) {
        const float* row = block_keys + j * token_stride;
        double norm_sq = 0.0;
        for (std::size_t d = 0u; d < head_dim; ++d) {
            const double v = static_cast<double>(row[d]);
            norm_sq += v * v;
        }
        if (norm_sq > best_norm_sq) {
            best_norm_sq = norm_sq;
            best_j = j;
        }
    }
    const float* best_row = block_keys + best_j * token_stride;
    for (std::size_t d = 0u; d < head_dim; ++d) out_key[d] = best_row[d];
    return static_cast<std::uint32_t>(best_j);
}

// Elementwise max block pooling: certified 0-FN upper bound for q >= 0.
// Fail-closed: any non-finite input propagates +inf into that dimension.
IDXPOOL4X_HD inline void pool_block_max_elem_fp32(const float* block_keys,
                                                  std::size_t valid_count,
                                                  std::size_t head_dim,
                                                  std::size_t token_stride,
                                                  float* out_key) noexcept {
    if (out_key == nullptr) return;
    if (block_keys == nullptr || valid_count == 0u) {
        for (std::size_t d = 0u; d < head_dim; ++d) out_key[d] = 0.0f;
        return;
    }
    for (std::size_t d = 0u; d < head_dim; ++d) {
        float best = block_keys[d];
        bool bad = !std::isfinite(best);
        for (std::size_t j = 1u; j < valid_count; ++j) {
            const float v = block_keys[j * token_stride + d];
            if (!std::isfinite(v)) {
                bad = true;
                break;
            }
            if (v > best) best = v;
        }
        out_key[d] = bad ? std::numeric_limits<float>::infinity() : best;
    }
}

// Elementwise max-abs block pooling: exact 4x storage (-768 MiB @ 1M) AND
// unconditional signed 0-FN upper bound:
//   sum_d |q_d| * k_abs[d] >= max_{j in G} |dot(q, k_j)| >= max_{j in G} dot(q, k_j).
// Fail-closed: any non-finite input propagates +inf into that dimension.
IDXPOOL4X_HD inline void pool_block_max_abs_fp32(const float* block_keys,
                                                 std::size_t valid_count,
                                                 std::size_t head_dim,
                                                 std::size_t token_stride,
                                                 float* out_key) noexcept {
    if (out_key == nullptr) return;
    if (block_keys == nullptr || valid_count == 0u) {
        for (std::size_t d = 0u; d < head_dim; ++d) out_key[d] = 0.0f;
        return;
    }
    for (std::size_t d = 0u; d < head_dim; ++d) {
        float best = std::fabs(block_keys[d]);
        bool bad = !std::isfinite(best);
        for (std::size_t j = 1u; j < valid_count; ++j) {
            const float v = std::fabs(block_keys[j * token_stride + d]);
            if (!std::isfinite(v)) {
                bad = true;
                break;
            }
            if (v > best) best = v;
        }
        out_key[d] = bad ? std::numeric_limits<float>::infinity() : best;
    }
}

// Tight signed [min, max] envelope pooling (2x compression; unconditional 0-FN).
IDXPOOL4X_HD inline void pool_block_minmax_fp32(const float* block_keys,
                                                std::size_t valid_count,
                                                std::size_t head_dim,
                                                std::size_t token_stride,
                                                float* out_min,
                                                float* out_max) noexcept {
    if (out_min == nullptr || out_max == nullptr) return;
    if (block_keys == nullptr || valid_count == 0u) {
        for (std::size_t d = 0u; d < head_dim; ++d) {
            out_min[d] = 0.0f;
            out_max[d] = 0.0f;
        }
        return;
    }
    for (std::size_t d = 0u; d < head_dim; ++d) {
        float lo = block_keys[d];
        float hi = lo;
        bool bad = !std::isfinite(lo);
        for (std::size_t j = 1u; j < valid_count; ++j) {
            const float v = block_keys[j * token_stride + d];
            if (!std::isfinite(v)) {
                bad = true;
                break;
            }
            if (v < lo) lo = v;
            if (v > hi) hi = v;
        }
        if (bad) {
            out_min[d] = -std::numeric_limits<float>::infinity();
            out_max[d] = std::numeric_limits<float>::infinity();
        } else {
            out_min[d] = lo;
            out_max[d] = hi;
        }
    }
}

// L2-weighted softmax pooling (heuristic baseline matching indexpool_4x_dsa.py).
IDXPOOL4X_HD inline void pool_block_l2_weighted_fp32(const float* block_keys,
                                                     std::size_t valid_count,
                                                     std::size_t head_dim,
                                                     std::size_t token_stride,
                                                     float* out_key) noexcept {
    if (out_key == nullptr) return;
    if (block_keys == nullptr || valid_count == 0u) {
        for (std::size_t d = 0u; d < head_dim; ++d) out_key[d] = 0.0f;
        return;
    }
    const std::size_t n = (valid_count <= kMaxLocalRatio) ? valid_count : kMaxLocalRatio;
    float l2_buf[kMaxLocalRatio];
    float max_l2 = -std::numeric_limits<float>::infinity();
    for (std::size_t j = 0u; j < n; ++j) {
        const float* row = block_keys + j * token_stride;
        double norm_sq = 0.0;
        for (std::size_t d = 0u; d < head_dim; ++d) {
            const double v = static_cast<double>(row[d]);
            norm_sq += v * v;
        }
        const float l2 = static_cast<float>(std::sqrt(norm_sq + static_cast<double>(kNormEps)));
        l2_buf[j] = l2;
        if (l2 > max_l2) max_l2 = l2;
    }
    float weights[kMaxLocalRatio];
    double sum_w = 0.0;
    for (std::size_t j = 0u; j < n; ++j) {
        const double w = std::exp(static_cast<double>(l2_buf[j] - max_l2));
        weights[j] = static_cast<float>(w);
        sum_w += w;
    }
    const double inv_sum = (sum_w > 0.0) ? (1.0 / sum_w) : (1.0 / static_cast<double>(n));
    for (std::size_t d = 0u; d < head_dim; ++d) {
        double acc = 0.0;
        for (std::size_t j = 0u; j < n; ++j) {
            acc += (static_cast<double>(weights[j]) * inv_sum) *
                   static_cast<double>(block_keys[j * token_stride + d]);
        }
        out_key[d] = static_cast<float>(acc);
    }
}

// Learned content + salience softmax gated block pooling (distilled heuristic;
// NOT a certified 0-FN upper bound).
IDXPOOL4X_HD inline void pool_block_gated_fp32(const float* block_keys,
                                               std::size_t valid_count,
                                               std::size_t head_dim,
                                               std::size_t token_stride,
                                               const GateParams& gate,
                                               float* out_key) noexcept {
    if (out_key == nullptr) return;
    if (block_keys == nullptr || valid_count == 0u || head_dim == 0u) {
        for (std::size_t d = 0u; d < head_dim; ++d) out_key[d] = 0.0f;
        return;
    }
    const std::size_t n = (valid_count <= kMaxLocalRatio) ? valid_count : kMaxLocalRatio;
    float l2_buf[kMaxLocalRatio];
    float linf_buf[kMaxLocalRatio];
    float content_buf[kMaxLocalRatio];
    float mean_l2 = 0.0f;
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));

    for (std::size_t j = 0u; j < n; ++j) {
        const float* row = block_keys + j * token_stride;
        float norm_sq = 0.0f;
        float max_abs = 0.0f;
        float dot = 0.0f;
        for (std::size_t d = 0u; d < head_dim; ++d) {
            const float v = row[d];
            norm_sq += v * v;
            const float av = std::fabs(v);
            if (av > max_abs) max_abs = av;
            if (gate.gate_proj != nullptr) dot += gate.gate_proj[d] * v;
        }
        l2_buf[j] = std::sqrt(norm_sq + kNormEps) * inv_sqrt_d;
        linf_buf[j] = max_abs;
        content_buf[j] = dot;
        mean_l2 += l2_buf[j];
    }
    mean_l2 /= static_cast<float>(n);

    float logit_buf[kMaxLocalRatio];
    float max_logit = -std::numeric_limits<float>::infinity();
    for (std::size_t j = 0u; j < n; ++j) {
        const float rel_l2 = l2_buf[j] - mean_l2;
        const float logit = gate.inv_temp * (content_buf[j] +
                                             gate.w_l2 * std::log1p(l2_buf[j]) +
                                             gate.w_linf * linf_buf[j] +
                                             gate.w_rel * rel_l2);
        logit_buf[j] = logit;
        if (logit > max_logit) max_logit = logit;
    }

    float weights[kMaxLocalRatio];
    float sum_w = 0.0f;
    for (std::size_t j = 0u; j < n; ++j) {
        weights[j] = std::exp(logit_buf[j] - max_logit);
        sum_w += weights[j];
    }
    const float inv_sum_w = (sum_w > 0.0f) ? (1.0f / sum_w) : (1.0f / static_cast<float>(n));
    for (std::size_t j = 0u; j < n; ++j) weights[j] *= inv_sum_w;

    for (std::size_t d = 0u; d < head_dim; ++d) {
        float acc = 0.0f;
        for (std::size_t j = 0u; j < n; ++j) {
            acc += weights[j] * block_keys[j * token_stride + d];
        }
        out_key[d] = acc;
    }
}

// Compress [seq_len, n_heads, head_dim] row-major keys into [num_groups, n_heads, head_dim].
// Supports all exact 4x pooling modes. For MinMaxEnvelope, use compress_sequence_minmax_fp32.
inline std::size_t compress_sequence_fp32(const float* keys,
                                          std::size_t seq_len,
                                          std::size_t n_heads,
                                          std::size_t head_dim,
                                          PoolingMode mode,
                                          const GateParams& gate,
                                          float* out_compressed,
                                          std::size_t ratio = kCompressRatio) noexcept {
    if (keys == nullptr || out_compressed == nullptr || seq_len == 0u ||
        n_heads == 0u || head_dim == 0u || ratio == 0u) {
        return 0u;
    }
    const std::size_t num_groups = num_compressed_groups(seq_len, ratio);
    const std::size_t token_stride = n_heads * head_dim;
    for (std::size_t g = 0u; g < num_groups; ++g) {
        const std::size_t valid_n = group_valid_count(g, seq_len, ratio);
        const std::size_t start_tok = g * ratio;
        for (std::size_t h = 0u; h < n_heads; ++h) {
            const float* block_ptr = keys + start_tok * token_stride + h * head_dim;
            float* out_ptr = out_compressed + g * token_stride + h * head_dim;
            switch (mode) {
                case PoolingMode::MaxAbs:
                    pool_block_max_abs_fp32(block_ptr, valid_n, head_dim, token_stride, out_ptr);
                    break;
                case PoolingMode::MaxElementwise:
                    pool_block_max_elem_fp32(block_ptr, valid_n, head_dim, token_stride, out_ptr);
                    break;
                case PoolingMode::MaxNorm:
                    pool_block_max_norm_fp32(block_ptr, valid_n, head_dim, token_stride, out_ptr);
                    break;
                case PoolingMode::Gated:
                    pool_block_gated_fp32(block_ptr, valid_n, head_dim, token_stride, gate, out_ptr);
                    break;
                case PoolingMode::L2Weighted:
                    pool_block_l2_weighted_fp32(block_ptr, valid_n, head_dim, token_stride, out_ptr);
                    break;
                case PoolingMode::Mean:
                case PoolingMode::MinMaxEnvelope:
                default:
                    pool_block_mean_fp32(block_ptr, valid_n, head_dim, token_stride, out_ptr);
                    break;
            }
        }
    }
    return num_groups;
}

inline std::size_t compress_sequence_minmax_fp32(const float* keys,
                                                 std::size_t seq_len,
                                                 std::size_t n_heads,
                                                 std::size_t head_dim,
                                                 float* out_min,
                                                 float* out_max,
                                                 std::size_t ratio = kCompressRatio) noexcept {
    if (keys == nullptr || out_min == nullptr || out_max == nullptr ||
        seq_len == 0u || n_heads == 0u || head_dim == 0u || ratio == 0u) {
        return 0u;
    }
    const std::size_t num_groups = num_compressed_groups(seq_len, ratio);
    const std::size_t token_stride = n_heads * head_dim;
    for (std::size_t g = 0u; g < num_groups; ++g) {
        const std::size_t valid_n = group_valid_count(g, seq_len, ratio);
        const std::size_t start_tok = g * ratio;
        for (std::size_t h = 0u; h < n_heads; ++h) {
            const float* block_ptr = keys + start_tok * token_stride + h * head_dim;
            float* min_ptr = out_min + g * token_stride + h * head_dim;
            float* max_ptr = out_max + g * token_stride + h * head_dim;
            pool_block_minmax_fp32(block_ptr, valid_n, head_dim, token_stride, min_ptr, max_ptr);
        }
    }
    return num_groups;
}

// ============================================================================
// Exact Scoring & Certified 0-FN Upper-Bound Functions
// ============================================================================

namespace detail {

IDXPOOL4X_HD inline float ceil_ub_with_gamma(double val, double abs_sum, std::size_t dim) noexcept {
    if (!std::isfinite(val) || !std::isfinite(abs_sum)) {
        return std::numeric_limits<float>::infinity();
    }
    const double n = static_cast<double>(dim > 0u ? dim : 1u);
    const double gamma = (2.0 * n * kUnitRoundoffF32) / (1.0 - std::min(0.5, 2.0 * n * kUnitRoundoffF32));
    const double ub = val + gamma * abs_sum;
    if (!std::isfinite(ub)) return std::numeric_limits<float>::infinity();
    float f = static_cast<float>(ub);
    if (static_cast<double>(f) < ub) {
        f = std::nextafter(f, std::numeric_limits<float>::infinity());
    }
    return f;
}

}  // namespace detail

// Scaled dot-product score between query [n_heads, head_dim] and key [n_heads, head_dim].
IDXPOOL4X_HD inline float score_group_dot_fp32(const float* query,
                                               const float* group_key,
                                               std::size_t n_heads,
                                               std::size_t head_dim) noexcept {
    const std::size_t total_dim = n_heads * head_dim;
    if (query == nullptr || group_key == nullptr || total_dim == 0u) return 0.0f;
    double total = 0.0;
    for (std::size_t i = 0u; i < total_dim; ++i) {
        total += static_cast<double>(query[i]) * static_cast<double>(group_key[i]);
    }
    return static_cast<float>(total / std::sqrt(static_cast<double>(total_dim)));
}

// Unconditional signed 0-FN upper bound using exact 4x-compressed MaxAbs keys:
//   UB(q, G) = (sum_i |q_i| * k_abs[i]) / sqrt(H*D) + rounding_slack
// Fail-closed: returns +inf on any NaN/Inf.
IDXPOOL4X_HD inline float score_group_max_abs_ub_fp32(const float* query,
                                                      const float* group_max_abs,
                                                      std::size_t n_heads,
                                                      std::size_t head_dim) noexcept {
    const std::size_t total_dim = n_heads * head_dim;
    if (query == nullptr || group_max_abs == nullptr || total_dim == 0u) {
        return std::numeric_limits<float>::infinity();
    }
    double total = 0.0;
    for (std::size_t i = 0u; i < total_dim; ++i) {
        const double q = static_cast<double>(query[i]);
        const double k = static_cast<double>(group_max_abs[i]);
        if (!std::isfinite(q) || !std::isfinite(k) || k < 0.0) {
            return std::numeric_limits<float>::infinity();
        }
        total += std::fabs(q) * k;
    }
    const double inv_sqrt = 1.0 / std::sqrt(static_cast<double>(total_dim));
    return detail::ceil_ub_with_gamma(total * inv_sqrt, total * inv_sqrt, total_dim);
}

// 0-FN upper bound using exact 4x-compressed MaxElementwise keys.
// Precondition: q_i >= 0 for all i. Fail-closed: returns +inf if any q_i < 0 or non-finite.
IDXPOOL4X_HD inline float score_group_max_elem_ub_fp32(const float* query,
                                                       const float* group_max_elem,
                                                       std::size_t n_heads,
                                                       std::size_t head_dim) noexcept {
    const std::size_t total_dim = n_heads * head_dim;
    if (query == nullptr || group_max_elem == nullptr || total_dim == 0u) {
        return std::numeric_limits<float>::infinity();
    }
    double total = 0.0;
    double abs_sum = 0.0;
    for (std::size_t i = 0u; i < total_dim; ++i) {
        const double q = static_cast<double>(query[i]);
        const double k = static_cast<double>(group_max_elem[i]);
        if (!std::isfinite(q) || !std::isfinite(k) || q < 0.0) {
            return std::numeric_limits<float>::infinity();
        }
        const double prod = q * k;
        total += prod;
        abs_sum += std::fabs(prod);
    }
    const double inv_sqrt = 1.0 / std::sqrt(static_cast<double>(total_dim));
    return detail::ceil_ub_with_gamma(total * inv_sqrt, abs_sum * inv_sqrt, total_dim);
}

// Tight unconditional signed 0-FN upper bound using [min, max] group envelope.
// Fail-closed: returns +inf on any NaN/Inf.
IDXPOOL4X_HD inline float score_group_minmax_ub_fp32(const float* query,
                                                     const float* group_min,
                                                     const float* group_max,
                                                     std::size_t n_heads,
                                                     std::size_t head_dim) noexcept {
    const std::size_t total_dim = n_heads * head_dim;
    if (query == nullptr || group_min == nullptr || group_max == nullptr || total_dim == 0u) {
        return std::numeric_limits<float>::infinity();
    }
    double total = 0.0;
    double abs_sum = 0.0;
    for (std::size_t i = 0u; i < total_dim; ++i) {
        const double q = static_cast<double>(query[i]);
        const double lo = static_cast<double>(group_min[i]);
        const double hi = static_cast<double>(group_max[i]);
        if (!std::isfinite(q) || !std::isfinite(lo) || !std::isfinite(hi) || lo > hi) {
            return std::numeric_limits<float>::infinity();
        }
        const double prod = (q >= 0.0) ? (q * hi) : (q * lo);
        total += prod;
        abs_sum += std::fabs(prod);
    }
    const double inv_sqrt = 1.0 / std::sqrt(static_cast<double>(total_dim));
    return detail::ceil_ub_with_gamma(total * inv_sqrt, abs_sum * inv_sqrt, total_dim);
}

// Multi-head ReLU-DSA exact score: sum_h w_h * max(0, dot(q_h, k_h)) / sqrt(H*D).
IDXPOOL4X_HD inline float score_relu_dsa_fp32(const float* query,
                                              const float* key,
                                              const float* head_weights,
                                              std::size_t n_heads,
                                              std::size_t head_dim) noexcept {
    if (query == nullptr || key == nullptr || n_heads == 0u || head_dim == 0u) return 0.0f;
    const double inv_sqrt = 1.0 / std::sqrt(static_cast<double>(head_dim));
    const double inv_sqrt_h = 1.0 / std::sqrt(static_cast<double>(n_heads));
    double total = 0.0;
    for (std::size_t h = 0u; h < n_heads; ++h) {
        const double w = (head_weights != nullptr) ? static_cast<double>(head_weights[h]) : 1.0;
        double dot = 0.0;
        const std::size_t off = h * head_dim;
        for (std::size_t d = 0u; d < head_dim; ++d) {
            dot += static_cast<double>(query[off + d]) * static_cast<double>(key[off + d]);
        }
        const double pos = (dot > 0.0) ? (dot * inv_sqrt) : 0.0;
        total += w * pos;
    }
    return static_cast<float>(total * inv_sqrt_h);
}

// Certified 0-FN upper bound for multi-head ReLU-DSA using 4x MaxAbs keys (w_h >= 0).
IDXPOOL4X_HD inline float score_group_relu_dsa_max_abs_ub_fp32(const float* query,
                                                               const float* group_max_abs,
                                                               const float* head_weights,
                                                               std::size_t n_heads,
                                                               std::size_t head_dim) noexcept {
    if (query == nullptr || group_max_abs == nullptr || n_heads == 0u || head_dim == 0u) {
        return std::numeric_limits<float>::infinity();
    }
    const double inv_sqrt = 1.0 / std::sqrt(static_cast<double>(head_dim));
    const double inv_sqrt_h = 1.0 / std::sqrt(static_cast<double>(n_heads));
    double total = 0.0;
    for (std::size_t h = 0u; h < n_heads; ++h) {
        const double w = (head_weights != nullptr) ? static_cast<double>(head_weights[h]) : 1.0;
        if (!std::isfinite(w) || w < 0.0) return std::numeric_limits<float>::infinity();
        double dot_ub = 0.0;
        const std::size_t off = h * head_dim;
        for (std::size_t d = 0u; d < head_dim; ++d) {
            const double q = static_cast<double>(query[off + d]);
            const double k = static_cast<double>(group_max_abs[off + d]);
            if (!std::isfinite(q) || !std::isfinite(k) || k < 0.0) {
                return std::numeric_limits<float>::infinity();
            }
            dot_ub += std::fabs(q) * k;
        }
        total += w * (dot_ub * inv_sqrt);
    }
    const double val = total * inv_sqrt_h;
    return detail::ceil_ub_with_gamma(val, val, n_heads * head_dim);
}

// ============================================================================
// Exact Group -> Token Expansion & Zero-Allocation Selectors
// ============================================================================

inline std::size_t expand_groups_to_tokens(const std::uint32_t* top_groups,
                                           std::size_t num_groups_selected,
                                           std::size_t seq_len,
                                           std::uint32_t* out_tokens,
                                           std::size_t out_capacity,
                                           std::size_t ratio = kCompressRatio) noexcept {
    if (top_groups == nullptr || out_tokens == nullptr || seq_len == 0u ||
        out_capacity == 0u || num_groups_selected == 0u || ratio == 0u) {
        return 0u;
    }
    std::size_t written = 0u;
    for (std::size_t i = 0u; i < num_groups_selected && written < out_capacity; ++i) {
        const std::size_t start = static_cast<std::size_t>(top_groups[i]) * ratio;
        if (start >= seq_len) continue;
        const std::size_t end = std::min(start + ratio, seq_len);
        for (std::size_t tok = start; tok < end && written < out_capacity; ++tok) {
            out_tokens[written++] = static_cast<std::uint32_t>(tok);
        }
    }
    return written;
}

// Deterministic top-group direct expansion selector (matches Modell's header).
// Caller supplies scratch[num_groups]. Zero heap allocations.
inline std::size_t select_topk_tokens_fp32(const float* query,
                                           const float* compressed_keys,
                                           std::size_t seq_len,
                                           std::size_t n_heads,
                                           std::size_t head_dim,
                                           std::size_t group_topk,
                                           GroupScore* scratch,
                                           std::uint32_t* out_tokens,
                                           std::size_t out_capacity,
                                           std::size_t ratio = kCompressRatio) noexcept {
    if (query == nullptr || compressed_keys == nullptr || scratch == nullptr ||
        out_tokens == nullptr || seq_len == 0u || out_capacity == 0u || ratio == 0u) {
        return 0u;
    }
    const std::size_t num_groups = num_compressed_groups(seq_len, ratio);
    const std::size_t stride = n_heads * head_dim;
    for (std::size_t g = 0u; g < num_groups; ++g) {
        scratch[g].group_idx = static_cast<std::uint32_t>(g);
        scratch[g].score = score_group_dot_fp32(query, compressed_keys + g * stride, n_heads, head_dim);
    }
    const std::size_t k_sel = std::min(group_topk, num_groups);
    std::partial_sort(scratch,
                      scratch + k_sel,
                      scratch + num_groups,
                      [](const GroupScore& a, const GroupScore& b) noexcept {
                          if (a.score != b.score) return a.score > b.score;
                          return a.group_idx < b.group_idx;
                      });
    std::size_t written = 0u;
    for (std::size_t i = 0u; i < k_sel && written < out_capacity; ++i) {
        const std::size_t start = static_cast<std::size_t>(scratch[i].group_idx) * ratio;
        const std::size_t end = std::min(start + ratio, seq_len);
        for (std::size_t tok = start; tok < end && written < out_capacity; ++tok) {
            out_tokens[written++] = static_cast<std::uint32_t>(tok);
        }
    }
    return written;
}

// Certified 0-FN Two-Stage Top-K Token Selector (ZERO heap allocations).
//   Stage 1: Computes provable upper bound UB(q, G) for every 4x compressed group
//            and sorts groups descending by UB.
//   Stage 2: Expands groups in descending UB order, maintains an exact min-heap
//            top-K buffer `topk_scratch[token_topk]`, and terminates ONLY when
//            next_group_ub < tau_k (the K-th exact token score).
// Theorem: Every token skipped has exact_score <= UB(q, G) < tau_k, so the
//          returned top-K set is GUARANTEED to contain 0 false negatives vs
//          brute-force unpooled exact scan!
// Returns number of tokens written (min(token_topk, seq_len)).
inline std::size_t select_topk_certified_0fn_fp32(
    const float* query,
    const float* full_keys,             // [seq_len, n_heads, head_dim]
    const float* pooled_primary,        // MaxAbs / MaxElementwise / MinMax min
    const float* pooled_max_opt,        // Required only for MinMaxEnvelope (max buffer)
    PoolingMode mode,
    std::size_t seq_len,
    std::size_t n_heads,
    std::size_t head_dim,
    std::size_t token_topk,
    GroupScore* group_scratch,          // [num_groups]
    ScoredToken* topk_scratch,          // [token_topk]
    std::uint32_t* out_tokens,          // [token_topk]
    float* out_scores = nullptr,        // optional [token_topk]
    std::size_t* out_groups_scanned = nullptr,
    std::size_t ratio = kCompressRatio) noexcept {
    if (query == nullptr || full_keys == nullptr || pooled_primary == nullptr ||
        group_scratch == nullptr || topk_scratch == nullptr || out_tokens == nullptr ||
        seq_len == 0u || token_topk == 0u || n_heads == 0u || head_dim == 0u || ratio == 0u) {
        return 0u;
    }
    if (!has_unconditional_signed_0fn_bound(mode) && mode != PoolingMode::MaxElementwise) {
        return 0u;  // Reject non-max / non-certified modes (fail-closed!)
    }
    if (mode == PoolingMode::MinMaxEnvelope && pooled_max_opt == nullptr) return 0u;

    const std::size_t num_groups = num_compressed_groups(seq_len, ratio);
    const std::size_t stride = n_heads * head_dim;
    const std::size_t k_eff = std::min(token_topk, seq_len);

    // Stage 1: Exact upper bound per compressed group.
    for (std::size_t g = 0u; g < num_groups; ++g) {
        float ub = std::numeric_limits<float>::infinity();
        const float* gp = pooled_primary + g * stride;
        if (mode == PoolingMode::MaxAbs) {
            ub = score_group_max_abs_ub_fp32(query, gp, n_heads, head_dim);
        } else if (mode == PoolingMode::MaxElementwise) {
            ub = score_group_max_elem_ub_fp32(query, gp, n_heads, head_dim);
        } else {
            ub = score_group_minmax_ub_fp32(query, gp, pooled_max_opt + g * stride, n_heads, head_dim);
        }
        group_scratch[g] = GroupScore{static_cast<std::uint32_t>(g), ub};
    }

    std::sort(group_scratch,
              group_scratch + num_groups,
              [](const GroupScore& a, const GroupScore& b) noexcept {
                  if (a.score != b.score) return a.score > b.score;
                  return a.group_idx < b.group_idx;
              });

    // Deterministic comparator: (score DESC, token_idx ASC).
    // Worst-in-heap (min-heap root) puts the WORST token at index 0.
    auto worse_first = [](const ScoredToken& a, const ScoredToken& b) noexcept {
        if (a.score != b.score) return a.score > b.score;
        return a.token_idx < b.token_idx;
    };

    // Stage 2: Exact refine until provable UB termination.
    std::size_t heap_size = 0u;
    std::size_t groups_scanned = 0u;
    for (std::size_t gi = 0u; gi < num_groups; ++gi) {
        const float ub = group_scratch[gi].score;
        if (heap_size == k_eff && std::isfinite(ub) && ub < topk_scratch[0].score) {
            break;  // Provable 0-FN early exit!
        }
        ++groups_scanned;
        const std::size_t g = group_scratch[gi].group_idx;
        const std::size_t start = g * ratio;
        const std::size_t end = std::min(start + ratio, seq_len);
        for (std::size_t tok = start; tok < end; ++tok) {
            const float sc = score_group_dot_fp32(query, full_keys + tok * stride, n_heads, head_dim);
            const ScoredToken cand{static_cast<std::uint32_t>(tok), sc};
            if (heap_size < k_eff) {
                topk_scratch[heap_size++] = cand;
                if (heap_size == k_eff) {
                    std::make_heap(topk_scratch, topk_scratch + k_eff, worse_first);
                }
            } else if (worse_first(cand, topk_scratch[0])) {
                std::pop_heap(topk_scratch, topk_scratch + k_eff, worse_first);
                topk_scratch[k_eff - 1u] = cand;
                std::push_heap(topk_scratch, topk_scratch + k_eff, worse_first);
            }
        }
    }

    std::sort(topk_scratch, topk_scratch + heap_size, worse_first);
    for (std::size_t i = 0u; i < heap_size; ++i) {
        out_tokens[i] = topk_scratch[i].token_idx;
        if (out_scores != nullptr) out_scores[i] = topk_scratch[i].score;
    }
    if (out_groups_scanned != nullptr) *out_groups_scanned = groups_scanned;
    return heap_size;
}

}  // namespace hf::nemochonk::indexpool4x
