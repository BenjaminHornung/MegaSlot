#pragma once

// Wave-14 W14-3: DFly2.1-Lite Parallel Block-8 Speculative Drafter Header
//
// Ported and hardened from Modell's dry-run generator:
//   nemochonk_torch/dfly21_lite_drafter.py
//   outputs/local_0cu_20261224/dfly21_lite_dryrun/nemochonk_dfly21_lite.hpp
//
// Architecture (Transfer #1 from tencent/Hy4.1-flash dfly_* blueprint):
//   - Parallel Block-8 drafting in a single forward pass via [MASK] + slot pos
//     embeddings (or SoloSpec top-8 Prediction Carry soft embeddings, 0 B extra).
//   - 0 B own persistent KV cache (reuses external target NoPE-DSA layers 34, 39
//     sliced with top-2048 sparse indices + transient block-local GQA self-KV).
//   - 0 B own lm_head (shares target [147,456, 3072] lm_head).
//   - fuse012 target hidden fusion ([h_early, h_mid, h_final] -> d).
//   - Per-slot Rank-128 hidden-space residual logit correction for slots 1..7:
//       h_s' = h_s + U_s(SiLU(V_s(h_s)))  (576.0x smaller than 7 separate lm_heads)
//   - Built-in per-slot confidence head + exact dynamic K* selector.
//   - LiteTreeScorer (hidden=512, top-C <= 20) + causal best-first verifier tree
//     builder (<= 8 nodes, parent[0] == -1, 0 <= parent[i] < i).
//   - Exact INT8/FP8 budget: 163,833,228 B (156.24 MiB <= 165.00 MiB).
//
// Pure C++20 header-only: stdlib + env_compat.hpp only, hipcc-safe, zero
// JsonValue, zero heap allocations in decode hot loops.
//
// Env gate: NEFON_DFLY21_LITE (or MEGASLOT_DFLY21_LITE), default OFF.

#include "env_compat.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string_view>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define DFLY21_HD __host__ __device__
#else
#define DFLY21_HD
#endif

namespace hf::nemochonk::dfly21 {

// ============================================================================
// Runtime Environment Gate (default OFF)
// ============================================================================

inline bool dfly21_lite_env_enabled(const char* value) noexcept {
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

inline bool dfly21_lite_enabled() noexcept {
    return dfly21_lite_env_enabled(hf::env::get("NEFON_DFLY21_LITE"));
}

// ============================================================================
// Analytical Parameter & Byte-Budget Accounting (constexpr)
// ============================================================================

struct DFly21LiteConfig {
    std::uint32_t hidden_size = 3072u;
    std::uint32_t intermediate_size = 4096u;
    std::uint32_t num_hidden_layers = 2u;
    std::uint32_t num_attention_heads = 24u;
    std::uint32_t num_key_value_heads = 8u;
    std::uint32_t head_dim = 128u;
    std::uint32_t vocab_size = 147456u;
    std::uint32_t block_size = 8u;
    std::uint32_t target_index_topk = 2048u;
    std::uint32_t mask_token_id = 999u;
    std::uint32_t target_kv_layer_0 = 34u;
    std::uint32_t target_kv_layer_1 = 39u;
    bool has_own_lm_head = false;
    std::uint64_t own_kv_cache_bytes = 0ull;
    std::uint64_t own_lm_head_bytes = 0ull;
    bool enable_fuse012 = true;
    bool enable_block_self_kv = true;
    bool enable_logit_correction = true;
    std::uint32_t logit_correction_rank = 128u;
    std::uint32_t logit_correction_num_slots = 7u;
    bool enable_confidence_head = true;
    bool confidence_head_with_lc = true;
    std::uint32_t confidence_head_hidden_size = 128u;
    bool enable_prediction_carry = true;
    std::uint32_t prediction_carry_topk = 8u;
    bool enable_litetree_head = true;
    std::uint32_t litetree_hidden_dim = 512u;
    std::uint32_t litetree_top_candidates = 20u;
    std::uint32_t litetree_max_nodes = 8u;
    float rms_norm_eps = 1.0e-6f;
};

struct DFly21LiteVramEstimate {
    std::uint64_t fuse012_params = 0ull;
    std::uint64_t layers_quant_params = 0ull;
    std::uint64_t logit_correction_params = 0ull;
    std::uint64_t separate_lm_heads_params = 0ull;
    std::uint64_t confidence_head_quant_params = 0ull;
    std::uint64_t litetree_head_quant_params = 0ull;
    std::uint64_t quant_params = 0ull;
    std::uint64_t float_params = 0ull;
    std::uint64_t total_params = 0ull;
    std::uint64_t quant_bytes = 0ull;
    std::uint64_t float_bytes = 0ull;
    std::uint64_t scale_bytes = 0ull;
    std::uint64_t total_bytes = 0ull;
    std::uint64_t own_kv_cache_bytes = 0ull;
    std::uint64_t own_lm_head_bytes = 0ull;
    double logit_correction_savings_ratio = 0.0;
};

constexpr DFly21LiteVramEstimate compute_vram_estimate(
    const DFly21LiteConfig& cfg,
    std::uint32_t bytes_per_quant_elem) noexcept {
    DFly21LiteVramEstimate est{};
    const std::uint64_t d = cfg.hidden_size;
    const std::uint64_t inter = cfg.intermediate_size;
    const std::uint64_t kv_dim = static_cast<std::uint64_t>(cfg.num_key_value_heads) * cfg.head_dim;
    const std::uint64_t v = cfg.vocab_size;
    const std::uint64_t b = cfg.block_size;
    const std::uint64_t nl = cfg.num_hidden_layers;

    est.fuse012_params = cfg.enable_fuse012 ? (3ull * d * d) : 0ull;

    const std::uint64_t attn_q = d * d;
    const std::uint64_t attn_kv = cfg.enable_block_self_kv ? (2ull * d * kv_dim) : 0ull;
    const std::uint64_t attn_o = d * d;
    const std::uint64_t mlp = 3ull * d * inter;
    est.layers_quant_params = nl * (attn_q + attn_kv + attn_o + mlp);

    if (cfg.enable_logit_correction) {
        est.logit_correction_params =
            static_cast<std::uint64_t>(cfg.logit_correction_num_slots) * 2ull * d * cfg.logit_correction_rank;
        est.separate_lm_heads_params =
            static_cast<std::uint64_t>(cfg.logit_correction_num_slots) * v * d;
        est.logit_correction_savings_ratio =
            (est.logit_correction_params > 0ull)
                ? (static_cast<double>(est.separate_lm_heads_params) /
                   static_cast<double>(est.logit_correction_params))
                : 0.0;
    }

    std::uint64_t conf_float = 0ull;
    if (cfg.enable_confidence_head) {
        const std::uint64_t ch = cfg.confidence_head_hidden_size;
        est.confidence_head_quant_params = d * ch + ch;
        conf_float = ch + 1ull + b * ch;
    }

    std::uint64_t litetree_float = 0ull;
    if (cfg.enable_litetree_head) {
        const std::uint64_t lh = cfg.litetree_hidden_dim;
        est.litetree_head_quant_params = (2ull * d + 1ull) * lh + lh * lh + lh;
        litetree_float = 2ull * d + lh + lh + 1ull + b * lh;
    }

    std::uint64_t norm_params = nl * (2ull * d) + d;  // layer norms + final_norm
    if (cfg.enable_fuse012) norm_params += d;
    if (cfg.enable_confidence_head) norm_params += d;
    const std::uint64_t embed_params = d + b * d;  // mask_token_embed + slot_pos_embed

    est.quant_params = est.fuse012_params + est.layers_quant_params +
                       est.logit_correction_params + est.confidence_head_quant_params +
                       est.litetree_head_quant_params;
    est.float_params = norm_params + embed_params + conf_float + litetree_float;
    est.total_params = est.quant_params + est.float_params;

    est.quant_bytes = est.quant_params * static_cast<std::uint64_t>(bytes_per_quant_elem);
    const std::uint64_t float_bpe = (bytes_per_quant_elem <= 2u) ? 2ull : 4ull;
    est.float_bytes = est.float_params * float_bpe;

    if (bytes_per_quant_elem == 1u) {
        std::uint64_t scale_rows = 0ull;
        if (cfg.enable_fuse012) scale_rows += d;
        const std::uint64_t per_layer_rows =
            d + (cfg.enable_block_self_kv ? (2ull * kv_dim) : 0ull) + d + (2ull * inter + d);
        scale_rows += nl * per_layer_rows;
        if (cfg.enable_logit_correction) {
            scale_rows += static_cast<std::uint64_t>(cfg.logit_correction_num_slots) *
                          (cfg.logit_correction_rank + d);
        }
        if (cfg.enable_confidence_head) {
            scale_rows += static_cast<std::uint64_t>(cfg.confidence_head_hidden_size) + 1ull;
        }
        if (cfg.enable_litetree_head) {
            scale_rows += 2ull * static_cast<std::uint64_t>(cfg.litetree_hidden_dim) + 1ull;
        }
        est.scale_bytes = scale_rows * 4ull;
    }

    est.total_bytes = est.quant_bytes + est.float_bytes + est.scale_bytes;
    est.own_kv_cache_bytes = cfg.own_kv_cache_bytes;
    est.own_lm_head_bytes = cfg.own_lm_head_bytes;
    return est;
}

// ============================================================================
// Production Full NemoChonk-Nano-95B-A7B Constants & Byte-Budget Assertions
// ============================================================================

inline constexpr std::uint64_t kMiB = 1024ull * 1024ull;
inline constexpr std::uint64_t kMaxInt8BudgetBytes = 165ull * kMiB;  // hard cap <= 165 MiB

inline constexpr std::uint32_t kFormatVersion = 1u;
inline constexpr const char* kFormatName = "nemochonk_dfly21_lite_int8_v1";
inline constexpr const char* kWeightsFile = "dfly21_lite_int8.safetensors";
inline constexpr const char* kDryRunWeightsSha256 =
    "63dbea34c6df35dad12676d69171c9336e5abe04727c6843b5816df661f94d53";
inline constexpr std::size_t kDryRunWeightsFileBytes = 122400ull;

inline constexpr DFly21LiteConfig kProdConfig{};

inline constexpr std::uint32_t kHiddenSize = kProdConfig.hidden_size;
inline constexpr std::uint32_t kIntermediateSize = kProdConfig.intermediate_size;
inline constexpr std::uint32_t kNumHiddenLayers = kProdConfig.num_hidden_layers;
inline constexpr std::uint32_t kNumAttentionHeads = kProdConfig.num_attention_heads;
inline constexpr std::uint32_t kNumKeyValueHeads = kProdConfig.num_key_value_heads;
inline constexpr std::uint32_t kHeadDim = kProdConfig.head_dim;
inline constexpr std::uint32_t kVocabSize = kProdConfig.vocab_size;
inline constexpr std::uint32_t kBlockSize = kProdConfig.block_size;
inline constexpr std::uint32_t kTargetIndexTopK = kProdConfig.target_index_topk;
inline constexpr std::uint32_t kMaskTokenId = kProdConfig.mask_token_id;
inline constexpr std::array<std::uint32_t, 2> kTargetKvLayers = {
    kProdConfig.target_kv_layer_0,
    kProdConfig.target_kv_layer_1,
};

inline constexpr bool kHasOwnLmHead = false;
inline constexpr std::size_t kOwnKvCacheBytes = 0ull;
inline constexpr std::size_t kOwnLmHeadBytes = 0ull;
inline constexpr bool kEnableFuse012 = true;
inline constexpr bool kEnableBlockSelfKv = true;
inline constexpr bool kEnableLogitCorrection = true;
inline constexpr std::uint32_t kLogitCorrectionRank = 128u;
inline constexpr std::uint32_t kLogitCorrectionNumSlots = 7u;
inline constexpr bool kEnableConfidenceHead = true;
inline constexpr bool kConfidenceHeadWithLC = true;
inline constexpr std::uint32_t kConfidenceHeadHiddenSize = 128u;
inline constexpr bool kEnablePredictionCarry = true;
inline constexpr std::uint32_t kPredictionCarryTopK = 8u;
inline constexpr bool kEnableLiteTree = true;
inline constexpr std::uint32_t kLiteTreeHiddenDim = 512u;
inline constexpr std::uint32_t kLiteTreeTopCandidates = 20u;
inline constexpr std::uint32_t kLiteTreeMaxNodes = 8u;
inline constexpr float kDefaultRmsNormEps = 1.0e-6f;
inline constexpr double kDefaultGammaMoe = 0.7325;

// Hard scratch bounds for zero-heap hot-loop helpers.
inline constexpr std::size_t kMaxCarryTopK = 64u;
inline constexpr std::size_t kMaxTreeSlots = 8u;
inline constexpr std::size_t kMaxTreeCandidates = 20u;
inline constexpr std::size_t kMaxTreeNodes = 8u;
inline constexpr std::size_t kMaxTreeFrontier = kMaxTreeSlots * kMaxTreeCandidates;

inline constexpr DFly21LiteVramEstimate kProdInt8Estimate = compute_vram_estimate(kProdConfig, 1u);
inline constexpr DFly21LiteVramEstimate kProdFp8Estimate = compute_vram_estimate(kProdConfig, 1u);
inline constexpr DFly21LiteVramEstimate kProdBf16Estimate = compute_vram_estimate(kProdConfig, 2u);

inline constexpr std::uint64_t kTotalParams = kProdInt8Estimate.total_params;
inline constexpr std::uint64_t kQuantParams = kProdInt8Estimate.quant_params;
inline constexpr std::uint64_t kEstimatedInt8Bytes = kProdInt8Estimate.total_bytes;
inline constexpr std::uint64_t kEstimatedFp8Bytes = kProdFp8Estimate.total_bytes;
inline constexpr std::uint64_t kEstimatedBf16Bytes = kProdBf16Estimate.total_bytes;
inline constexpr double kLogitCorrectionSavingsRatio =
    kProdInt8Estimate.logit_correction_savings_ratio;

// Compile-time invariants matching dfly21_train_report.md exactly.
static_assert(kNumAttentionHeads * kHeadDim == kHiddenSize,
              "num_attention_heads * head_dim must equal hidden_size");
static_assert(kNumAttentionHeads % kNumKeyValueHeads == 0u,
              "num_attention_heads must be divisible by num_key_value_heads");
static_assert(!kHasOwnLmHead, "DFly2.1-Lite must share target lm_head (0 B own lm_head)");
static_assert(kOwnKvCacheBytes == 0ull, "DFly2.1-Lite must allocate 0 B own persistent KV cache");
static_assert(kOwnLmHeadBytes == 0ull, "DFly2.1-Lite must allocate 0 B own lm_head");
static_assert(kLogitCorrectionNumSlots < kBlockSize,
              "Logit correction slots (1..7) must be strictly less than block_size (8)");
static_assert(kPredictionCarryTopK >= 1u && kPredictionCarryTopK <= kMaxCarryTopK,
              "Prediction Carry top-k must be within stack bound");
static_assert(kLiteTreeTopCandidates >= 1u && kLiteTreeTopCandidates <= kMaxTreeCandidates,
              "LiteTree top candidates must be in [1, 20]");
static_assert(kLiteTreeMaxNodes >= 1u && kLiteTreeMaxNodes <= kMaxTreeNodes,
              "LiteTree max nodes must be in [1, 8]");

static_assert(kProdInt8Estimate.fuse012_params == 28311552ull, "fuse012 param count mismatch");
static_assert(kProdInt8Estimate.logit_correction_params == 5505024ull,
              "Rank-128 LC param count mismatch");
static_assert(kProdInt8Estimate.separate_lm_heads_params == 3170893824ull,
              "Separate 7 lm_head param count mismatch");
static_assert(kProdInt8Estimate.separate_lm_heads_params ==
                  576ull * kProdInt8Estimate.logit_correction_params,
              "Rank-128 LC savings ratio must be exact 576.0x");
static_assert(kProdInt8Estimate.litetree_head_quant_params == 3408896ull,
              "LiteTree scorer param count mismatch");
static_assert(kQuantParams == 163447936ull, "Quantized param count mismatch");
static_assert(kTotalParams == 163509506ull, "Total param count mismatch");
static_assert(kEstimatedInt8Bytes == 163833228ull, "Exact INT8 byte budget must be 163,833,228 B (156.24 MiB)");
static_assert(kEstimatedFp8Bytes == 163833228ull, "Exact FP8 byte budget must be 163,833,228 B (156.24 MiB)");
static_assert(kEstimatedBf16Bytes == 327019012ull, "Exact BF16 byte budget must be 327,019,012 B (311.87 MiB)");
static_assert(kEstimatedInt8Bytes <= kMaxInt8BudgetBytes, "INT8 drafter must fit within <= 165 MiB budget");

// Dry-run tiny config parity check (matches Modell's dfly21_lite_manifest.json).
inline constexpr DFly21LiteConfig make_dryrun_tiny_config() noexcept {
    DFly21LiteConfig c{};
    c.hidden_size = 64u;
    c.intermediate_size = 128u;
    c.num_hidden_layers = 2u;
    c.num_attention_heads = 4u;
    c.num_key_value_heads = 2u;
    c.head_dim = 16u;
    c.vocab_size = 256u;
    c.block_size = 8u;
    c.target_index_topk = 32u;
    c.logit_correction_rank = 8u;
    c.logit_correction_num_slots = 7u;
    c.confidence_head_hidden_size = 32u;
    c.prediction_carry_topk = 8u;
    c.litetree_hidden_dim = 32u;
    c.litetree_top_candidates = 20u;
    c.litetree_max_nodes = 8u;
    return c;
}
inline constexpr DFly21LiteVramEstimate kDryRunInt8Estimate =
    compute_vram_estimate(make_dryrun_tiny_config(), 1u);
static_assert(kDryRunInt8Estimate.total_params == 102210ull, "Dry-run tiny param count parity failed");
static_assert(kDryRunInt8Estimate.total_bytes == 110732ull, "Dry-run tiny INT8 byte parity failed");
static_assert(kDryRunInt8Estimate.separate_lm_heads_params ==
                  16ull * kDryRunInt8Estimate.logit_correction_params,
              "Dry-run tiny LC savings ratio must be exact 16.0x");

// ============================================================================
// Binary Header Descriptors (wire-compatible with Modell's emitter)
// ============================================================================

struct DFly21LiteQuantDesc {
    const char* name;
    std::uint32_t rows;
    std::uint32_t cols;
    std::uint8_t is_int8;
    std::uint8_t reserved[3];
};

inline constexpr std::uint32_t kFlagFuse012 = 1u << 0;
inline constexpr std::uint32_t kFlagLogitCorrection = 1u << 1;
inline constexpr std::uint32_t kFlagConfidenceHead = 1u << 2;
inline constexpr std::uint32_t kFlagConfidenceWithLC = 1u << 3;
inline constexpr std::uint32_t kFlagBlockSelfKv = 1u << 4;
inline constexpr std::uint32_t kFlagPredictionCarry = 1u << 5;
inline constexpr std::uint32_t kFlagLiteTree = 1u << 6;

struct DFly21LiteConfigHeader {
    std::uint32_t version;
    std::uint32_t hidden_size;
    std::uint32_t intermediate_size;
    std::uint32_t num_hidden_layers;
    std::uint32_t num_attention_heads;
    std::uint32_t num_key_value_heads;
    std::uint32_t head_dim;
    std::uint32_t block_size;
    std::uint32_t target_index_topk;
    std::uint32_t logit_correction_rank;
    std::uint32_t logit_correction_num_slots;
    std::uint32_t confidence_head_hidden_size;
    std::uint32_t mask_token_id;
    std::uint32_t flags;
};
static_assert(sizeof(DFly21LiteConfigHeader) == 56,
              "DFly21LiteConfigHeader wire size must be exactly 56 bytes");

constexpr DFly21LiteConfigHeader make_config_header(const DFly21LiteConfig& cfg) noexcept {
    std::uint32_t flags = 0u;
    if (cfg.enable_fuse012) flags |= kFlagFuse012;
    if (cfg.enable_logit_correction) flags |= kFlagLogitCorrection;
    if (cfg.enable_confidence_head) flags |= kFlagConfidenceHead;
    if (cfg.confidence_head_with_lc) flags |= kFlagConfidenceWithLC;
    if (cfg.enable_block_self_kv) flags |= kFlagBlockSelfKv;
    if (cfg.enable_prediction_carry) flags |= kFlagPredictionCarry;
    if (cfg.enable_litetree_head) flags |= kFlagLiteTree;
    return DFly21LiteConfigHeader{
        kFormatVersion,
        cfg.hidden_size,
        cfg.intermediate_size,
        cfg.num_hidden_layers,
        cfg.num_attention_heads,
        cfg.num_key_value_heads,
        cfg.head_dim,
        cfg.block_size,
        cfg.target_index_topk,
        cfg.logit_correction_rank,
        cfg.logit_correction_num_slots,
        cfg.confidence_head_hidden_size,
        cfg.mask_token_id,
        flags,
    };
}

inline constexpr DFly21LiteConfigHeader kDefaultConfig = make_config_header(kProdConfig);

constexpr bool validate_config(const DFly21LiteConfig& cfg,
                               std::uint64_t max_int8_bytes = kMaxInt8BudgetBytes) noexcept {
    if (cfg.hidden_size == 0u || cfg.intermediate_size == 0u || cfg.num_hidden_layers == 0u) {
        return false;
    }
    if (cfg.num_attention_heads == 0u || cfg.num_key_value_heads == 0u || cfg.head_dim == 0u) {
        return false;
    }
    if (cfg.num_attention_heads * cfg.head_dim != cfg.hidden_size) return false;
    if ((cfg.num_attention_heads % cfg.num_key_value_heads) != 0u) return false;
    if (cfg.block_size == 0u || cfg.block_size > kMaxTreeSlots) return false;
    if (cfg.has_own_lm_head || cfg.own_lm_head_bytes != 0ull || cfg.own_kv_cache_bytes != 0ull) {
        return false;
    }
    if (cfg.enable_logit_correction) {
        if (cfg.logit_correction_rank == 0u || cfg.logit_correction_num_slots == 0u) return false;
        if (cfg.logit_correction_num_slots > cfg.block_size) return false;
    }
    if (cfg.enable_confidence_head && cfg.confidence_head_hidden_size == 0u) return false;
    if (cfg.enable_prediction_carry &&
        (cfg.prediction_carry_topk == 0u || cfg.prediction_carry_topk > kMaxCarryTopK)) {
        return false;
    }
    if (cfg.enable_litetree_head) {
        if (cfg.litetree_hidden_dim == 0u) return false;
        if (cfg.litetree_top_candidates == 0u || cfg.litetree_top_candidates > kMaxTreeCandidates) {
            return false;
        }
        if (cfg.litetree_max_nodes == 0u || cfg.litetree_max_nodes > kMaxTreeNodes) return false;
    }
    if (!(cfg.rms_norm_eps > 0.0f) || !std::isfinite(cfg.rms_norm_eps)) return false;
    return compute_vram_estimate(cfg, 1u).total_bytes <= max_int8_bytes;
}

// ============================================================================
// Core Scalar / Zero-Allocation Primitives (hipcc-safe)
// ============================================================================

DFLY21_HD inline float silu_f32(float x) noexcept {
    const float ax = std::fabs(x);
    if (ax > 88.0f) return (x > 0.0f) ? x : 0.0f;
    return x / (1.0f + std::exp(-x));
}

DFLY21_HD inline float sigmoid_f32(float x) noexcept {
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

DFLY21_HD inline float log_sigmoid_f32(float x) noexcept {
    if (x >= 0.0f) {
        return -std::log1p(std::exp(-x));
    }
    return x - std::log1p(std::exp(x));
}

DFLY21_HD inline void rms_norm_f32(const float* x,
                                   const float* weight,
                                   std::uint32_t dim,
                                   float eps,
                                   float* out) noexcept {
    if (x == nullptr || out == nullptr || dim == 0u) return;
    double sum_sq = 0.0;
    for (std::uint32_t i = 0; i < dim; ++i) {
        const double v = static_cast<double>(x[i]);
        sum_sq += v * v;
    }
    const double inv_rms = 1.0 / std::sqrt(sum_sq / static_cast<double>(dim) + static_cast<double>(eps));
    for (std::uint32_t i = 0; i < dim; ++i) {
        const double w = (weight != nullptr) ? static_cast<double>(weight[i]) : 1.0;
        out[i] = static_cast<float>(static_cast<double>(x[i]) * inv_rms * w);
    }
}

// Row-major linear projection: out[rows] = W[rows, cols] * x[cols] + (bias ? bias[rows] : 0)
DFLY21_HD inline void linear_f32(const float* W,
                                 const float* bias,
                                 const float* x,
                                 std::uint32_t rows,
                                 std::uint32_t cols,
                                 float* out) noexcept {
    for (std::uint32_t r = 0; r < rows; ++r) {
        const float* row = W + static_cast<std::size_t>(r) * cols;
        double acc = (bias != nullptr) ? static_cast<double>(bias[r]) : 0.0;
        for (std::uint32_t c = 0; c < cols; ++c) {
            acc += static_cast<double>(row[c]) * static_cast<double>(x[c]);
        }
        out[r] = static_cast<float>(acc);
    }
}

// fuse012: project concat([h0, h1, h2]) in R^{3d} -> R^d followed by RMSNorm.
// Caller supplies scratch_d[d].
inline bool fuse012_f32(const float* h0,
                        const float* h1,
                        const float* h2,
                        const float* fuse_proj_w,   // [d, 3*d], row-major
                        const float* fuse_norm_w,   // [d]
                        std::uint32_t d,
                        float eps,
                        float* scratch_d,
                        float* out_fused) noexcept {
    if (h0 == nullptr || h1 == nullptr || h2 == nullptr || out_fused == nullptr || d == 0u) {
        return false;
    }
    if (fuse_proj_w == nullptr || fuse_norm_w == nullptr) {
        for (std::uint32_t i = 0; i < d; ++i) {
            out_fused[i] = (h0[i] + h1[i] + h2[i]) * (1.0f / 3.0f);
        }
        return true;
    }
    if (scratch_d == nullptr) return false;
    const std::uint32_t d3 = 3u * d;
    for (std::uint32_t r = 0; r < d; ++r) {
        const float* row = fuse_proj_w + static_cast<std::size_t>(r) * d3;
        double acc = 0.0;
        for (std::uint32_t c = 0; c < d; ++c) acc += static_cast<double>(row[c]) * static_cast<double>(h0[c]);
        for (std::uint32_t c = 0; c < d; ++c) acc += static_cast<double>(row[d + c]) * static_cast<double>(h1[c]);
        for (std::uint32_t c = 0; c < d; ++c) acc += static_cast<double>(row[2u * d + c]) * static_cast<double>(h2[c]);
        scratch_d[r] = static_cast<float>(acc);
    }
    rms_norm_f32(scratch_d, fuse_norm_w, d, eps, out_fused);
    return true;
}

// Per-slot Rank-r hidden-space residual logit correction:
//   For the trailing `num_corr_slots` slots (slots 1..7 for block_size=8, num_corr_slots=7):
//     h_s' = h_s + U_s(SiLU(V_s(h_s)))
//   Leading uncorrected slots (slot 0) are copied verbatim.
// Zero heap allocations; caller supplies scratch_r[rank].
inline bool apply_slot_logit_correction_f32(const float* slot_hiddens,  // [block_size, d]
                                            const float* v_weights,     // [num_corr_slots, rank, d]
                                            const float* u_weights,     // [num_corr_slots, d, rank]
                                            std::uint32_t block_size,
                                            std::uint32_t d,
                                            std::uint32_t rank,
                                            std::uint32_t num_corr_slots,
                                            float* scratch_r,           // [rank]
                                            float* out_corrected) noexcept {
    if (slot_hiddens == nullptr || out_corrected == nullptr || block_size == 0u || d == 0u) {
        return false;
    }
    const std::uint32_t n_corr = std::min(num_corr_slots, block_size);
    const std::uint32_t start = block_size - n_corr;

    // Copy uncorrected prefix slots verbatim (e.g. slot 0).
    for (std::uint32_t s = 0; s < start; ++s) {
        const float* src = slot_hiddens + static_cast<std::size_t>(s) * d;
        float* dst = out_corrected + static_cast<std::size_t>(s) * d;
        std::memcpy(dst, src, static_cast<std::size_t>(d) * sizeof(float));
    }

    if (n_corr == 0u) return true;
    if (v_weights == nullptr || u_weights == nullptr || scratch_r == nullptr || rank == 0u) {
        return false;
    }

    const std::size_t mat_stride = static_cast<std::size_t>(d) * rank;
    for (std::uint32_t k = 0; k < n_corr; ++k) {
        const std::uint32_t s = start + k;
        const float* h_s = slot_hiddens + static_cast<std::size_t>(s) * d;
        float* dst = out_corrected + static_cast<std::size_t>(s) * d;
        const float* V_k = v_weights + static_cast<std::size_t>(k) * mat_stride;
        const float* U_k = u_weights + static_cast<std::size_t>(k) * mat_stride;

        for (std::uint32_t r = 0; r < rank; ++r) {
            const float* v_row = V_k + static_cast<std::size_t>(r) * d;
            double acc = 0.0;
            for (std::uint32_t c = 0; c < d; ++c) {
                acc += static_cast<double>(v_row[c]) * static_cast<double>(h_s[c]);
            }
            scratch_r[r] = silu_f32(static_cast<float>(acc));
        }

        for (std::uint32_t i = 0; i < d; ++i) {
            const float* u_row = U_k + static_cast<std::size_t>(i) * rank;
            double delta = 0.0;
            for (std::uint32_t r = 0; r < rank; ++r) {
                delta += static_cast<double>(u_row[r]) * static_cast<double>(scratch_r[r]);
            }
            dst[i] = static_cast<float>(static_cast<double>(h_s[i]) + delta);
        }
    }
    return true;
}

// Per-slot confidence head predicting p_accept(slot_s) in (0, 1).
// Zero heap allocations; caller supplies scratch_d[d] and scratch_mid[mid_dim].
inline bool confidence_head_slot_f32(const float* h_s,          // [d]
                                     std::uint32_t slot_idx,
                                     const float* norm_w,       // [d]
                                     const float* in_proj_w,    // [mid_dim, d]
                                     const float* in_proj_b,    // [mid_dim]
                                     const float* slot_bias,    // [block_size, mid_dim]
                                     const float* out_proj_w,   // [mid_dim]
                                     float out_proj_b,
                                     std::uint32_t d,
                                     std::uint32_t mid_dim,
                                     float eps,
                                     float* scratch_d,
                                     float* scratch_mid,
                                     float* out_prob,
                                     float* out_logit = nullptr) noexcept {
    if (h_s == nullptr || norm_w == nullptr || in_proj_w == nullptr ||
        out_proj_w == nullptr || scratch_d == nullptr || scratch_mid == nullptr ||
        out_prob == nullptr || d == 0u || mid_dim == 0u) {
        return false;
    }
    rms_norm_f32(h_s, norm_w, d, eps, scratch_d);
    const float* sb = (slot_bias != nullptr) ? (slot_bias + static_cast<std::size_t>(slot_idx) * mid_dim) : nullptr;
    for (std::uint32_t m = 0; m < mid_dim; ++m) {
        const float* row = in_proj_w + static_cast<std::size_t>(m) * d;
        double acc = (in_proj_b != nullptr) ? static_cast<double>(in_proj_b[m]) : 0.0;
        if (sb != nullptr) acc += static_cast<double>(sb[m]);
        for (std::uint32_t c = 0; c < d; ++c) {
            acc += static_cast<double>(row[c]) * static_cast<double>(scratch_d[c]);
        }
        scratch_mid[m] = silu_f32(static_cast<float>(acc));
    }
    double logit_d = static_cast<double>(out_proj_b);
    for (std::uint32_t m = 0; m < mid_dim; ++m) {
        logit_d += static_cast<double>(out_proj_w[m]) * static_cast<double>(scratch_mid[m]);
    }
    const float logit = static_cast<float>(logit_d);
    if (!std::isfinite(logit)) return false;
    if (out_logit != nullptr) *out_logit = logit;
    *out_prob = sigmoid_f32(logit);
    return true;
}

// Exact dynamic K* selector maximizing E[emitted(K)] / T_verify(K), where
//   E[emitted(K)] = 1 + sum_{k=1..K} prod_{j=1..k} p_j
//   T_verify(K)   = verify_costs[K-1] (or 1.0 + max(0.01, (1-gamma)*0.3) * K).
// Returns K* in [1..block_size], or 0 on invalid inputs.
inline std::uint32_t select_optimal_k_f32(const float* slot_confidences,
                                          std::uint32_t block_size,
                                          double gamma = kDefaultGammaMoe,
                                          const double* verify_costs = nullptr,
                                          double* out_expected = nullptr,
                                          double* out_efficiency = nullptr) noexcept {
    if (slot_confidences == nullptr || block_size == 0u || !(gamma > 0.0 && gamma < 1.0)) {
        return 0u;
    }
    const double alpha = std::max(0.01, (1.0 - gamma) * 0.3);
    double survival = 1.0;
    double expected_emitted = 1.0;
    std::uint32_t best_k = 1u;
    double best_eff = -std::numeric_limits<double>::infinity();

    for (std::uint32_t k = 1u; k <= block_size; ++k) {
        const float raw_p = slot_confidences[k - 1u];
        if (!std::isfinite(raw_p)) return 0u;
        const double p = std::clamp(static_cast<double>(raw_p), 0.0, 1.0);
        survival *= p;
        expected_emitted += survival;
        const double cost = (verify_costs != nullptr) ? verify_costs[k - 1u] : (1.0 + alpha * static_cast<double>(k));
        if (!(cost > 0.0) || !std::isfinite(cost)) return 0u;
        const double eff = expected_emitted / cost;
        if (out_expected != nullptr) out_expected[k - 1u] = expected_emitted;
        if (out_efficiency != nullptr) out_efficiency[k - 1u] = eff;
        if (eff > best_eff) {
            best_eff = eff;
            best_k = k;
        }
    }
    return best_k;
}

// SoloSpec top-k Prediction Carry soft-embedding builder (0 B extra VRAM:
// reuses shared target token_embed_weight [vocab_size, d]).
// Zero heap allocations (fixed stack buffer for top-k up to kMaxCarryTopK = 64).
inline bool build_prediction_carry_embedding_f32(const float* prev_logits,        // [vocab_size]
                                                 std::uint32_t vocab_size,
                                                 const float* token_embed_weight, // [vocab_size, d]
                                                 std::uint32_t d,
                                                 std::uint32_t topk,
                                                 float temperature,
                                                 float* out_soft_embed) noexcept {
    if (prev_logits == nullptr || token_embed_weight == nullptr || out_soft_embed == nullptr) {
        return false;
    }
    if (vocab_size == 0u || d == 0u || topk == 0u || topk > kMaxCarryTopK) return false;
    if (!(temperature > 0.0f) || !std::isfinite(temperature)) return false;

    const std::uint32_t k = std::min(topk, vocab_size);
    std::array<float, kMaxCarryTopK> top_vals{};
    std::array<std::uint32_t, kMaxCarryTopK> top_idx{};
    std::uint32_t filled = 0u;

    for (std::uint32_t v = 0; v < vocab_size; ++v) {
        const float lv = prev_logits[v];
        if (!std::isfinite(lv)) return false;
        const float scaled = lv / temperature;
        if (!std::isfinite(scaled)) return false;
        if (filled < k) {
            top_vals[filled] = scaled;
            top_idx[filled] = v;
            ++filled;
            // Bubble into descending order.
            for (std::uint32_t i = filled - 1u; i > 0u; --i) {
                if (top_vals[i] > top_vals[i - 1u]) {
                    std::swap(top_vals[i], top_vals[i - 1u]);
                    std::swap(top_idx[i], top_idx[i - 1u]);
                } else {
                    break;
                }
            }
        } else if (scaled > top_vals[k - 1u]) {
            top_vals[k - 1u] = scaled;
            top_idx[k - 1u] = v;
            for (std::uint32_t i = k - 1u; i > 0u; --i) {
                if (top_vals[i] > top_vals[i - 1u]) {
                    std::swap(top_vals[i], top_vals[i - 1u]);
                    std::swap(top_idx[i], top_idx[i - 1u]);
                } else {
                    break;
                }
            }
        }
    }

    const double max_l = static_cast<double>(top_vals[0]);
    std::array<double, kMaxCarryTopK> probs{};
    double sum_e = 0.0;
    for (std::uint32_t i = 0; i < k; ++i) {
        const double e = std::exp(static_cast<double>(top_vals[i]) - max_l);
        probs[i] = e;
        sum_e += e;
    }
    if (!(sum_e > 0.0) || !std::isfinite(sum_e)) return false;
    const double inv_sum = 1.0 / sum_e;
    for (std::uint32_t i = 0; i < k; ++i) probs[i] *= inv_sum;

    for (std::uint32_t c = 0; c < d; ++c) {
        double acc = 0.0;
        for (std::uint32_t i = 0; i < k; ++i) {
            const float* emb = token_embed_weight + static_cast<std::size_t>(top_idx[i]) * d;
            acc += probs[i] * static_cast<double>(emb[c]);
        }
        const float out_v = static_cast<float>(acc);
        if (!std::isfinite(out_v)) return false;
        out_soft_embed[c] = out_v;
    }
    return true;
}

// ============================================================================
// LiteTreeScorer + Causal Best-First Verification Tree (<= 8 nodes, 0 heap)
// ============================================================================

struct LiteTreeWeightsView {
    const float* hidden_norm_w = nullptr;   // [d]
    const float* embed_norm_w = nullptr;    // [d]
    const float* in_proj_w = nullptr;       // [mid_dim, 2*d + 1]
    const float* in_proj_b = nullptr;       // [mid_dim]
    const float* slot_bias = nullptr;       // [block_size, mid_dim]
    const float* hidden_proj_w = nullptr;   // [mid_dim, mid_dim]
    const float* hidden_proj_b = nullptr;   // [mid_dim]
    const float* out_proj_w = nullptr;      // [mid_dim]
    float out_proj_b = 0.0f;
    std::uint32_t d = 0u;
    std::uint32_t mid_dim = 0u;
    float eps = kDefaultRmsNormEps;
};

// Scores one candidate (draft_logprob, aligned_hidden, candidate_embed) -> scalar logit.
// Caller supplies scratch_h[d], scratch_e[d], scratch_m0[mid_dim], scratch_m1[mid_dim].
inline bool litetree_score_candidate_f32(const LiteTreeWeightsView& w,
                                         std::uint32_t slot_idx,
                                         float draft_logprob,
                                         const float* aligned_hidden,
                                         const float* candidate_embed,
                                         float* scratch_h,
                                         float* scratch_e,
                                         float* scratch_m0,
                                         float* scratch_m1,
                                         float* out_score) noexcept {
    if (w.hidden_norm_w == nullptr || w.embed_norm_w == nullptr ||
        w.in_proj_w == nullptr || w.hidden_proj_w == nullptr || w.out_proj_w == nullptr ||
        aligned_hidden == nullptr || candidate_embed == nullptr ||
        scratch_h == nullptr || scratch_e == nullptr || scratch_m0 == nullptr ||
        scratch_m1 == nullptr || out_score == nullptr ||
        w.d == 0u || w.mid_dim == 0u || !std::isfinite(draft_logprob)) {
        return false;
    }

    rms_norm_f32(aligned_hidden, w.hidden_norm_w, w.d, w.eps, scratch_h);
    rms_norm_f32(candidate_embed, w.embed_norm_w, w.d, w.eps, scratch_e);

    const std::uint32_t in_cols = 2u * w.d + 1u;
    const float* sb = (w.slot_bias != nullptr)
                          ? (w.slot_bias + static_cast<std::size_t>(slot_idx) * w.mid_dim)
                          : nullptr;
    for (std::uint32_t m = 0; m < w.mid_dim; ++m) {
        const float* row = w.in_proj_w + static_cast<std::size_t>(m) * in_cols;
        double acc = (w.in_proj_b != nullptr) ? static_cast<double>(w.in_proj_b[m]) : 0.0;
        if (sb != nullptr) acc += static_cast<double>(sb[m]);
        acc += static_cast<double>(row[0]) * static_cast<double>(draft_logprob);
        for (std::uint32_t c = 0; c < w.d; ++c) {
            acc += static_cast<double>(row[1u + c]) * static_cast<double>(scratch_h[c]);
        }
        for (std::uint32_t c = 0; c < w.d; ++c) {
            acc += static_cast<double>(row[1u + w.d + c]) * static_cast<double>(scratch_e[c]);
        }
        scratch_m0[m] = silu_f32(static_cast<float>(acc));
    }

    for (std::uint32_t m = 0; m < w.mid_dim; ++m) {
        const float* row = w.hidden_proj_w + static_cast<std::size_t>(m) * w.mid_dim;
        double acc = (w.hidden_proj_b != nullptr) ? static_cast<double>(w.hidden_proj_b[m]) : 0.0;
        for (std::uint32_t c = 0; c < w.mid_dim; ++c) {
            acc += static_cast<double>(row[c]) * static_cast<double>(scratch_m0[c]);
        }
        scratch_m1[m] = silu_f32(static_cast<float>(acc));
    }

    double score_d = static_cast<double>(w.out_proj_b);
    for (std::uint32_t m = 0; m < w.mid_dim; ++m) {
        score_d += static_cast<double>(w.out_proj_w[m]) * static_cast<double>(scratch_m1[m]);
    }
    const float score = static_cast<float>(score_d);
    if (!std::isfinite(score)) return false;
    *out_score = score;
    return true;
}

struct CausalDraftTree {
    std::uint32_t num_nodes = 0u;
    std::array<std::int32_t, kMaxTreeNodes> token_ids{};
    std::array<std::int32_t, kMaxTreeNodes> parent_indices{};
    std::array<std::uint8_t, kMaxTreeNodes> depths{};

    constexpr bool is_valid_causal(std::uint32_t max_nodes = kMaxTreeNodes) const noexcept {
        if (num_nodes == 0u || num_nodes > max_nodes || num_nodes > kMaxTreeNodes) return false;
        if (parent_indices[0] != -1 || depths[0] != 0u) return false;
        for (std::uint32_t i = 1u; i < num_nodes; ++i) {
            const std::int32_t p = parent_indices[i];
            if (p < 0 || static_cast<std::uint32_t>(p) >= i) return false;
            if (depths[i] != static_cast<std::uint8_t>(depths[static_cast<std::size_t>(p)] + 1u)) {
                return false;
            }
            // No duplicate token IDs under the same parent.
            for (std::uint32_t j = 1u; j < i; ++j) {
                if (parent_indices[j] == p && token_ids[j] == token_ids[i]) return false;
            }
        }
        return true;
    }
};

namespace detail {

struct TreeFrontierEntry {
    float path_log_prob = -std::numeric_limits<float>::infinity();
    float raw_score = -std::numeric_limits<float>::infinity();
    std::uint8_t depth = 0u;
    std::uint8_t rank = 0u;
    std::int32_t parent_idx = -1;
    std::int32_t tok_id = 0;

    // Higher priority iff better than `other` (matches Python negated min-heap tie-breaking).
    bool is_better_than(const TreeFrontierEntry& other) const noexcept {
        if (path_log_prob != other.path_log_prob) return path_log_prob > other.path_log_prob;
        if (raw_score != other.raw_score) return raw_score > other.raw_score;
        if (depth != other.depth) return depth < other.depth;
        return rank < other.rank;
    }
};

inline bool parent_has_child_token(const CausalDraftTree& tree,
                                   std::int32_t parent_idx,
                                   std::int32_t tok_id) noexcept {
    for (std::uint32_t i = 1u; i < tree.num_nodes; ++i) {
        if (tree.parent_indices[i] == parent_idx && tree.token_ids[i] == tok_id) return true;
    }
    return false;
}

inline bool frontier_has_entry(const std::array<TreeFrontierEntry, kMaxTreeFrontier>& frontier,
                               std::size_t frontier_len,
                               std::int32_t parent_idx,
                               std::int32_t tok_id) noexcept {
    for (std::size_t i = 0; i < frontier_len; ++i) {
        if (frontier[i].parent_idx == parent_idx && frontier[i].tok_id == tok_id) return true;
    }
    return false;
}

}  // namespace detail

// Construct a valid rooted best-first verification tree of <= max_nodes nodes
// from per-slot candidates [num_slots, num_cands] with zero heap allocations.
// Mirrors _build_single_best_first_tree in dfly21_lite_drafter.py verbatim.
inline bool build_best_first_verifier_tree(const std::int32_t* slot_cand_ids,   // [num_slots, num_cands]
                                           const float* slot_cand_scores,       // [num_slots, num_cands]
                                           std::uint32_t num_slots,
                                           std::uint32_t num_cands,
                                           std::uint32_t max_nodes,
                                           CausalDraftTree& out_tree) noexcept {
    out_tree = CausalDraftTree{};
    if (slot_cand_ids == nullptr || slot_cand_scores == nullptr) return false;
    if (num_slots == 0u || num_slots > kMaxTreeSlots) return false;
    if (num_cands == 0u || num_cands > kMaxTreeCandidates) return false;
    if (max_nodes == 0u || max_nodes > kMaxTreeNodes) return false;

    for (std::uint32_t i = 0u; i < num_slots * num_cands; ++i) {
        if (!std::isfinite(slot_cand_scores[i])) return false;
    }

    // Best root from slot 0.
    std::uint32_t best_c = 0u;
    float best_lp = log_sigmoid_f32(slot_cand_scores[0]);
    float best_raw = slot_cand_scores[0];
    for (std::uint32_t c = 1u; c < num_cands; ++c) {
        const float raw = slot_cand_scores[c];
        const float lp = log_sigmoid_f32(raw);
        if (lp > best_lp || (lp == best_lp && raw > best_raw)) {
            best_lp = lp;
            best_raw = raw;
            best_c = c;
        }
    }

    out_tree.token_ids[0] = slot_cand_ids[best_c];
    out_tree.parent_indices[0] = -1;
    out_tree.depths[0] = 0u;
    out_tree.num_nodes = 1u;

    if (max_nodes == 1u || num_slots == 1u) return true;

    std::array<detail::TreeFrontierEntry, kMaxTreeFrontier> frontier{};
    std::size_t frontier_len = 0u;

    auto push_children = [&](std::int32_t parent_idx, std::uint32_t depth, float parent_lp) noexcept {
        if (depth >= num_slots) return;
        const std::size_t row_off = static_cast<std::size_t>(depth) * num_cands;
        for (std::uint32_t c = 0u; c < num_cands; ++c) {
            const std::int32_t tok = slot_cand_ids[row_off + c];
            if (detail::parent_has_child_token(out_tree, parent_idx, tok)) continue;
            if (detail::frontier_has_entry(frontier, frontier_len, parent_idx, tok)) continue;
            if (frontier_len >= kMaxTreeFrontier) break;
            const float raw = slot_cand_scores[row_off + c];
            frontier[frontier_len++] = detail::TreeFrontierEntry{
                parent_lp + log_sigmoid_f32(raw),
                raw,
                static_cast<std::uint8_t>(depth),
                static_cast<std::uint8_t>(c),
                parent_idx,
                tok,
            };
        }
    };

    push_children(0, 1u, best_lp);

    while (frontier_len > 0u && out_tree.num_nodes < max_nodes) {
        std::size_t best_pos = 0u;
        for (std::size_t i = 1u; i < frontier_len; ++i) {
            if (frontier[i].is_better_than(frontier[best_pos])) best_pos = i;
        }
        const detail::TreeFrontierEntry chosen = frontier[best_pos];
        frontier[best_pos] = frontier[--frontier_len];

        const std::uint32_t cur_idx = out_tree.num_nodes++;
        out_tree.token_ids[cur_idx] = chosen.tok_id;
        out_tree.parent_indices[cur_idx] = chosen.parent_idx;
        out_tree.depths[cur_idx] = chosen.depth;

        if (out_tree.num_nodes < max_nodes && static_cast<std::uint32_t>(chosen.depth) + 1u < num_slots) {
            push_children(static_cast<std::int32_t>(cur_idx),
                          static_cast<std::uint32_t>(chosen.depth) + 1u,
                          chosen.path_log_prob);
        }
    }

    return out_tree.is_valid_causal(max_nodes);
}

// ============================================================================
// Reference Block-8 Forward Pass (CPU parity verification, zero heap allocs)
// ============================================================================

struct DFly21BlockLayerWeightsView {
    const float* attn_norm_w = nullptr;   // [d]
    const float* q_proj_w = nullptr;      // [d, d]
    const float* k_proj_w = nullptr;      // [kv_dim, d] (optional if !enable_block_self_kv)
    const float* v_proj_w = nullptr;      // [kv_dim, d]
    const float* o_proj_w = nullptr;      // [d, d]
    const float* mlp_norm_w = nullptr;    // [d]
    const float* gate_proj_w = nullptr;   // [inter, d]
    const float* up_proj_w = nullptr;     // [inter, d]
    const float* down_proj_w = nullptr;   // [d, inter]
    // External sparse target KV cache view for this layer (0 B owned by drafter).
    const float* target_k = nullptr;      // [target_kv_heads, target_seq_len, head_dim]
    const float* target_v = nullptr;      // [target_kv_heads, target_seq_len, head_dim]
    const std::int32_t* sparse_indices = nullptr;  // optional [num_sparse] (-1 = masked pad)
    std::uint32_t target_kv_heads = 0u;
    std::uint32_t target_seq_len = 0u;
    std::uint32_t num_sparse = 0u;
};

struct DFly21DrafterWeightsView {
    const float* mask_token_embed = nullptr;      // [d]
    const float* slot_pos_embed = nullptr;        // [block_size, d]
    const float* input_norm_w = nullptr;          // [d]
    const DFly21BlockLayerWeightsView* layers = nullptr;  // [num_hidden_layers]
    const float* final_norm_w = nullptr;          // [d]
    const float* lc_v_weights = nullptr;          // [lc_slots, lc_rank, d]
    const float* lc_u_weights = nullptr;          // [lc_slots, d, lc_rank]
    const float* conf_norm_w = nullptr;           // [d]
    const float* conf_in_proj_w = nullptr;        // [conf_mid, d]
    const float* conf_in_proj_b = nullptr;        // [conf_mid]
    const float* conf_slot_bias = nullptr;        // [block_size, conf_mid]
    const float* conf_out_proj_w = nullptr;       // [conf_mid]
    float conf_out_proj_b = 0.0f;
    const float* shared_lm_head_w = nullptr;      // optional [vocab_size, d] (0 B owned!)
};

// Scratch sizing helper for dfly21_block_forward_ref_f32 (caller owns buffer).
inline std::size_t dfly21_ref_scratch_floats(const DFly21LiteConfig& cfg,
                                             std::uint32_t max_kv_len) noexcept {
    const std::size_t b = cfg.block_size;
    const std::size_t d = cfg.hidden_size;
    const std::size_t inter = cfg.intermediate_size;
    const std::size_t kv_dim = static_cast<std::size_t>(cfg.num_key_value_heads) * cfg.head_dim;
    return b * d                 // tok_embeds
         + b * d                 // x
         + b * d                 // h_norm
         + b * d                 // q
         + b * kv_dim            // k_blk
         + b * kv_dim            // v_blk
         + b * d                 // attn_out
         + d                     // proj_tmp
         + inter                 // gate_tmp
         + inter                 // up_tmp
         + max_kv_len            // scores_tmp
         + cfg.logit_correction_rank
         + cfg.confidence_head_hidden_size;
}

// Single-sequence (B=1) zero-allocation reference forward pass of DFly2.1-Lite.
// Matches DFly21LiteDrafter.forward() in dfly21_lite_drafter.py.
inline bool dfly21_block_forward_ref_f32(const DFly21LiteConfig& cfg,
                                         const DFly21DrafterWeightsView& w,
                                         const float* anchor_embed,       // [d]
                                         const float* fused_hidden,       // [d] (broadcast to all slots)
                                         const float* carry_embeds,       // optional [num_carry, d] for slots 1..
                                         std::uint32_t num_carry,
                                         float* scratch,
                                         std::size_t scratch_floats,
                                         float* out_slot_hiddens,         // [block_size, d]
                                         float* out_corrected_hiddens,    // [block_size, d]
                                         float* out_slot_logits,          // optional [block_size, vocab_size]
                                         float* out_slot_confidences,     // optional [block_size]
                                         std::uint32_t* out_optimal_k = nullptr) noexcept {
    if (w.mask_token_embed == nullptr || w.slot_pos_embed == nullptr ||
        w.input_norm_w == nullptr || w.layers == nullptr || w.final_norm_w == nullptr ||
        anchor_embed == nullptr || fused_hidden == nullptr || scratch == nullptr ||
        out_slot_hiddens == nullptr || out_corrected_hiddens == nullptr) {
        return false;
    }
    if (cfg.block_size == 0u || cfg.hidden_size == 0u || cfg.num_hidden_layers == 0u) return false;
    if (cfg.num_attention_heads * cfg.head_dim != cfg.hidden_size) return false;
    if ((cfg.num_attention_heads % cfg.num_key_value_heads) != 0u) return false;

    std::uint32_t max_kv_len = cfg.block_size;
    for (std::uint32_t li = 0u; li < cfg.num_hidden_layers; ++li) {
        const auto& lw = w.layers[li];
        const std::uint32_t ext_len = (lw.target_k != nullptr && lw.target_v != nullptr)
                                          ? ((lw.sparse_indices != nullptr)
                                                 ? std::min(lw.num_sparse, cfg.target_index_topk)
                                                 : std::min(lw.target_seq_len, cfg.target_index_topk))
                                          : 0u;
        max_kv_len = std::max(max_kv_len, ext_len + cfg.block_size);
    }
    if (scratch_floats < dfly21_ref_scratch_floats(cfg, max_kv_len)) return false;

    const std::uint32_t b = cfg.block_size;
    const std::uint32_t d = cfg.hidden_size;
    const std::uint32_t inter = cfg.intermediate_size;
    const std::uint32_t nh = cfg.num_attention_heads;
    const std::uint32_t nkv = cfg.num_key_value_heads;
    const std::uint32_t hd = cfg.head_dim;
    const std::uint32_t kv_dim = nkv * hd;

    float* p = scratch;
    float* tok_embeds = p; p += static_cast<std::size_t>(b) * d;
    float* x = p;          p += static_cast<std::size_t>(b) * d;
    float* h_norm = p;     p += static_cast<std::size_t>(b) * d;
    float* q = p;          p += static_cast<std::size_t>(b) * d;
    float* k_blk = p;      p += static_cast<std::size_t>(b) * kv_dim;
    float* v_blk = p;      p += static_cast<std::size_t>(b) * kv_dim;
    float* attn_out = p;   p += static_cast<std::size_t>(b) * d;
    float* proj_tmp = p;   p += d;
    float* gate_tmp = p;   p += inter;
    float* up_tmp = p;     p += inter;
    float* scores_tmp = p; p += max_kv_len;
    float* lc_tmp = p;     p += cfg.logit_correction_rank;
    float* conf_tmp = p;   // [confidence_head_hidden_size]

    // 1. Seed slot 0 with anchor_embed and slots 1..b-1 with carry or [MASK].
    std::memcpy(tok_embeds, anchor_embed, static_cast<std::size_t>(d) * sizeof(float));
    for (std::uint32_t s = 1u; s < b; ++s) {
        float* dst = tok_embeds + static_cast<std::size_t>(s) * d;
        const bool use_carry = cfg.enable_prediction_carry && carry_embeds != nullptr && (s - 1u) < num_carry;
        const float* src = use_carry ? (carry_embeds + static_cast<std::size_t>(s - 1u) * d) : w.mask_token_embed;
        std::memcpy(dst, src, static_cast<std::size_t>(d) * sizeof(float));
    }

    // 2. x = RMSNorm(tok_embeds) + fused_hidden + slot_pos_embed.
    for (std::uint32_t s = 0u; s < b; ++s) {
        const float* te = tok_embeds + static_cast<std::size_t>(s) * d;
        const float* pe = w.slot_pos_embed + static_cast<std::size_t>(s) * d;
        float* xs = x + static_cast<std::size_t>(s) * d;
        rms_norm_f32(te, w.input_norm_w, d, cfg.rms_norm_eps, xs);
        for (std::uint32_t c = 0u; c < d; ++c) {
            xs[c] += fused_hidden[c] + pe[c];
        }
    }

    // 3. Transformer block layers reusing sparse external target KV + transient block KV.
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));
    for (std::uint32_t li = 0u; li < cfg.num_hidden_layers; ++li) {
        const auto& lw = w.layers[li];
        if (lw.attn_norm_w == nullptr || lw.q_proj_w == nullptr || lw.o_proj_w == nullptr ||
            lw.mlp_norm_w == nullptr || lw.gate_proj_w == nullptr ||
            lw.up_proj_w == nullptr || lw.down_proj_w == nullptr) {
            return false;
        }

        const bool has_target_kv = (lw.target_k != nullptr && lw.target_v != nullptr && lw.target_seq_len > 0u);
        const bool has_block_kv = (cfg.enable_block_self_kv && lw.k_proj_w != nullptr && lw.v_proj_w != nullptr);
        if (!has_target_kv && !has_block_kv) return false;
        if (has_target_kv && (lw.target_kv_heads == 0u || (nh % lw.target_kv_heads) != 0u)) return false;

        for (std::uint32_t s = 0u; s < b; ++s) {
            float* xs = x + static_cast<std::size_t>(s) * d;
            float* hs = h_norm + static_cast<std::size_t>(s) * d;
            rms_norm_f32(xs, lw.attn_norm_w, d, cfg.rms_norm_eps, hs);
            linear_f32(lw.q_proj_w, nullptr, hs, d, d, q + static_cast<std::size_t>(s) * d);
            if (has_block_kv) {
                linear_f32(lw.k_proj_w, nullptr, hs, kv_dim, d, k_blk + static_cast<std::size_t>(s) * kv_dim);
                linear_f32(lw.v_proj_w, nullptr, hs, kv_dim, d, v_blk + static_cast<std::size_t>(s) * kv_dim);
            }
        }

        std::uint32_t ext_len = 0u;
        std::uint32_t ext_start = 0u;
        if (has_target_kv) {
            if (lw.sparse_indices != nullptr) {
                ext_len = std::min(lw.num_sparse, cfg.target_index_topk);
            } else if (lw.target_seq_len > cfg.target_index_topk) {
                ext_len = cfg.target_index_topk;
                ext_start = lw.target_seq_len - cfg.target_index_topk;
            } else {
                ext_len = lw.target_seq_len;
            }
        }
        const std::uint32_t blk_len = has_block_kv ? b : 0u;
        const std::uint32_t total_kv_len = ext_len + blk_len;

        const std::uint32_t tgt_group = has_target_kv ? (nh / lw.target_kv_heads) : 1u;
        const std::uint32_t blk_group = nh / nkv;

        for (std::uint32_t s = 0u; s < b; ++s) {
            const float* q_s = q + static_cast<std::size_t>(s) * d;
            float* ao_s = attn_out + static_cast<std::size_t>(s) * d;
            for (std::uint32_t h = 0u; h < nh; ++h) {
                const float* q_h = q_s + static_cast<std::size_t>(h) * hd;
                float max_sc = -std::numeric_limits<float>::infinity();

                // External target KV scores.
                if (has_target_kv) {
                    const std::uint32_t tkvh = h / tgt_group;
                    const std::size_t head_base =
                        static_cast<std::size_t>(tkvh) * lw.target_seq_len * hd;
                    for (std::uint32_t i = 0u; i < ext_len; ++i) {
                        const std::int32_t idx = (lw.sparse_indices != nullptr)
                                                     ? lw.sparse_indices[i]
                                                     : static_cast<std::int32_t>(ext_start + i);
                        if (idx < 0 || static_cast<std::uint32_t>(idx) >= lw.target_seq_len) {
                            scores_tmp[i] = -1.0e9f;
                        } else {
                            const float* k_row = lw.target_k + head_base + static_cast<std::size_t>(idx) * hd;
                            double dot = 0.0;
                            for (std::uint32_t c = 0u; c < hd; ++c) {
                                dot += static_cast<double>(q_h[c]) * static_cast<double>(k_row[c]);
                            }
                            scores_tmp[i] = static_cast<float>(dot * static_cast<double>(attn_scale));
                        }
                        if (scores_tmp[i] > max_sc) max_sc = scores_tmp[i];
                    }
                }

                // Transient block-local KV scores.
                if (has_block_kv) {
                    const std::uint32_t bkvh = h / blk_group;
                    for (std::uint32_t j = 0u; j < blk_len; ++j) {
                        const float* k_row = k_blk + static_cast<std::size_t>(j) * kv_dim +
                                             static_cast<std::size_t>(bkvh) * hd;
                        double dot = 0.0;
                        for (std::uint32_t c = 0u; c < hd; ++c) {
                            dot += static_cast<double>(q_h[c]) * static_cast<double>(k_row[c]);
                        }
                        const float sc = static_cast<float>(dot * static_cast<double>(attn_scale));
                        scores_tmp[ext_len + j] = sc;
                        if (sc > max_sc) max_sc = sc;
                    }
                }

                double sum_e = 0.0;
                for (std::uint32_t i = 0u; i < total_kv_len; ++i) {
                    const double e = std::exp(static_cast<double>(scores_tmp[i]) - static_cast<double>(max_sc));
                    scores_tmp[i] = static_cast<float>(e);
                    sum_e += e;
                }
                const double inv_sum = (sum_e > 0.0) ? (1.0 / sum_e) : 0.0;
                float* ao_h = ao_s + static_cast<std::size_t>(h) * hd;
                for (std::uint32_t c = 0u; c < hd; ++c) {
                    double acc = 0.0;
                    if (has_target_kv) {
                        const std::uint32_t tkvh = h / tgt_group;
                        const std::size_t head_base =
                            static_cast<std::size_t>(tkvh) * lw.target_seq_len * hd;
                        for (std::uint32_t i = 0u; i < ext_len; ++i) {
                            const std::int32_t idx = (lw.sparse_indices != nullptr)
                                                         ? lw.sparse_indices[i]
                                                         : static_cast<std::int32_t>(ext_start + i);
                            if (idx >= 0 && static_cast<std::uint32_t>(idx) < lw.target_seq_len) {
                                const float* v_row = lw.target_v + head_base + static_cast<std::size_t>(idx) * hd;
                                acc += (static_cast<double>(scores_tmp[i]) * inv_sum) *
                                       static_cast<double>(v_row[c]);
                            }
                        }
                    }
                    if (has_block_kv) {
                        const std::uint32_t bkvh = h / blk_group;
                        for (std::uint32_t j = 0u; j < blk_len; ++j) {
                            const float* v_row = v_blk + static_cast<std::size_t>(j) * kv_dim +
                                                 static_cast<std::size_t>(bkvh) * hd;
                            acc += (static_cast<double>(scores_tmp[ext_len + j]) * inv_sum) *
                                   static_cast<double>(v_row[c]);
                        }
                    }
                    ao_h[c] = static_cast<float>(acc);
                }
            }
        }

        // O projection + residual + SwiGLU MLP + residual.
        for (std::uint32_t s = 0u; s < b; ++s) {
            float* xs = x + static_cast<std::size_t>(s) * d;
            linear_f32(lw.o_proj_w, nullptr, attn_out + static_cast<std::size_t>(s) * d, d, d, proj_tmp);
            for (std::uint32_t c = 0u; c < d; ++c) xs[c] += proj_tmp[c];

            rms_norm_f32(xs, lw.mlp_norm_w, d, cfg.rms_norm_eps, h_norm);
            linear_f32(lw.gate_proj_w, nullptr, h_norm, inter, d, gate_tmp);
            linear_f32(lw.up_proj_w, nullptr, h_norm, inter, d, up_tmp);
            for (std::uint32_t c = 0u; c < inter; ++c) {
                gate_tmp[c] = silu_f32(gate_tmp[c]) * up_tmp[c];
            }
            linear_f32(lw.down_proj_w, nullptr, gate_tmp, d, inter, proj_tmp);
            for (std::uint32_t c = 0u; c < d; ++c) xs[c] += proj_tmp[c];
        }
    }

    // 4. Final RMSNorm.
    for (std::uint32_t s = 0u; s < b; ++s) {
        rms_norm_f32(x + static_cast<std::size_t>(s) * d,
                     w.final_norm_w,
                     d,
                     cfg.rms_norm_eps,
                     out_slot_hiddens + static_cast<std::size_t>(s) * d);
    }

    // 5. Per-slot Rank-r logit correction (slots 1..7).
    if (cfg.enable_logit_correction && w.lc_v_weights != nullptr && w.lc_u_weights != nullptr) {
        if (!apply_slot_logit_correction_f32(out_slot_hiddens,
                                             w.lc_v_weights,
                                             w.lc_u_weights,
                                             b,
                                             d,
                                             cfg.logit_correction_rank,
                                             cfg.logit_correction_num_slots,
                                             lc_tmp,
                                             out_corrected_hiddens)) {
            return false;
        }
    } else {
        std::memcpy(out_corrected_hiddens,
                    out_slot_hiddens,
                    static_cast<std::size_t>(b) * d * sizeof(float));
    }

    // 6. Optional shared target lm_head projection (0 B own lm_head).
    if (out_slot_logits != nullptr && w.shared_lm_head_w != nullptr) {
        for (std::uint32_t s = 0u; s < b; ++s) {
            linear_f32(w.shared_lm_head_w,
                       nullptr,
                       out_corrected_hiddens + static_cast<std::size_t>(s) * d,
                       cfg.vocab_size,
                       d,
                       out_slot_logits + static_cast<std::size_t>(s) * cfg.vocab_size);
        }
    }

    // 7. Optional per-slot confidence head + dynamic K*.
    if (out_slot_confidences != nullptr && cfg.enable_confidence_head &&
        w.conf_norm_w != nullptr && w.conf_in_proj_w != nullptr && w.conf_out_proj_w != nullptr) {
        const float* conf_base = cfg.confidence_head_with_lc ? out_corrected_hiddens : out_slot_hiddens;
        for (std::uint32_t s = 0u; s < b; ++s) {
            if (!confidence_head_slot_f32(conf_base + static_cast<std::size_t>(s) * d,
                                          s,
                                          w.conf_norm_w,
                                          w.conf_in_proj_w,
                                          w.conf_in_proj_b,
                                          w.conf_slot_bias,
                                          w.conf_out_proj_w,
                                          w.conf_out_proj_b,
                                          d,
                                          cfg.confidence_head_hidden_size,
                                          cfg.rms_norm_eps,
                                          proj_tmp,
                                          conf_tmp,
                                          &out_slot_confidences[s])) {
                return false;
            }
        }
        if (out_optimal_k != nullptr) {
            *out_optimal_k = select_optimal_k_f32(out_slot_confidences, b, kDefaultGammaMoe);
        }
    }

    return true;
}

}  // namespace hf::nemochonk::dfly21
