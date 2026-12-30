#pragma once

// ============================================================================
// Wave-97 Track 3 (Invention AU): OpticPak Group-128 Symmetric INT8
// (nemochonk_vision_mmproj_v2_quant) Schema, Validator, Byte-Budget Planner &
// CPU Mode-A / Mode-B Reference Helpers
//
// Grounded verbatim in:
//   nemochonk-lab/docs/research/wave_n20_neon3_opticpak_fp8_and_visual_diff_au_av.md
//   nemochonk-lab/scripts/verify_wave_n20_opticpak_au_av.py
//
// Verified v2_quant layout:
//   __metadata__:
//     format             = "nemochonk_vision_mmproj_v2_quant"
//     quant_scheme       = "int8_sym_g128"
//     group_size         = "128"
//     scale_dtype        = "F16"
//     bf16_pinned_layers = "" (Flagship, 486 tensors) or e.g. "19,29" (472 tensors)
//     nonlayer_dtype     = "BF16"
//     total_tensors      = "486" (30*16 + 6) or exact mixed/pinned count
//
// Contiguous per quantized layer (ALL intra-layer offsets 64-B aligned;
// total slice & attn/ffn split 256-B DMA-aligned):
//   Layer total = 55,386,112 B (52.820 MiB) = Attn (17,043,456 B) + FFN (38,342,656 B)
//   Payload (30L INT8 + 6 BF16 core/projector) = 1,729,011,712 B (1.610 GiB, -48.22%)
//   Double-buffer layer scratch = 2 * 55,386,112 B = 110,772,224 B (105.641 MiB)
//   Sub-layer ping-pong scratch = 2 * 38,342,656 B =  76,685,312 B ( 73.133 MiB)
//   Permanent VRAM              = 0 B
//
// Also declares the host-callable GPU launcher ABI implemented in:
//   nefon/csrc/nemochonk/nemochonk_opticpak_au_int8.cu
// (opaque void* stream keeps this header 100% pure C++20 host-safe!).
// ============================================================================

#include "nemochonk_opticpak_reentry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace hf {
namespace nemochonk {
namespace opticpak {

// ----------------------------------------------------------------------------
// 1. Exact v2_quant Format Constants & Verified Byte Identities
// ----------------------------------------------------------------------------
inline constexpr std::string_view kVitV2QuantFormat = "nemochonk_vision_mmproj_v2_quant";
inline constexpr std::string_view kAuQuantScheme    = "int8_sym_g128";
inline constexpr std::string_view kAuScaleDtype     = "F16";
inline constexpr std::string_view kAuNonLayerDtype  = "BF16";

inline constexpr uint32_t kAuGroupSize                = 128u;
inline constexpr uint32_t kAuIntermediateDim          = 6144u;
inline constexpr uint32_t kAuLinearMatricesPerLayer   = 7u;   // wk, wo, wq, wv, w1, w2, w3
inline constexpr uint32_t kAuAttnLinearMatrices       = 4u;   // wk, wo, wq, wv
inline constexpr uint32_t kAuTensorsPerQuantLayer     = 16u;  // 7*2 + 2 norms
inline constexpr uint32_t kAuTensorsPerBf16Layer      = 9u;   // 7 + 2 norms
inline constexpr uint32_t kAuNonLayerTensors          = 6u;
inline constexpr uint32_t kAuTotalTensorsFlagship     = 486u; // 30*16 + 6
inline constexpr uint32_t kAuTotalTensorsPinL19L29    = 472u; // 28*16 + 2*9 + 6

inline constexpr uint64_t kAuTensorAlignBytes         = 64ULL;
inline constexpr uint64_t kAuLayerAlignBytes          = 256ULL;

inline constexpr uint64_t kVitLayerAttnChunkInt8G128  = 17043456ULL;   // 16.254 MiB
inline constexpr uint64_t kVitLayerFfnChunkInt8G128   = 38342656ULL;   // 36.566 MiB
inline constexpr uint64_t kVitLayerBytesInt8G128      = 55386112ULL;   // 52.820 MiB
inline constexpr uint64_t kStreamPingPongBytesG128    = 2ULL * kVitLayerBytesInt8G128;      // 105.641 MiB
inline constexpr uint64_t kVitSubLayerSlotBytesG128   = kVitLayerFfnChunkInt8G128;          // 36.566 MiB
inline constexpr uint64_t kVitSubLayerPingPongG128    = 2ULL * kVitSubLayerSlotBytesG128;   // 73.133 MiB

inline constexpr uint64_t kVitV1PayloadBytes          =
    static_cast<uint64_t>(kNumVitLayers) * kVitLayerBytesBf16 + kVitNonLayerBytesBf16;       // 3,339,231,232 B
inline constexpr uint64_t kVitV2FlagshipPayloadBytes  =
    static_cast<uint64_t>(kNumVitLayers) * kVitLayerBytesInt8G128 + kVitNonLayerBytesBf16;   // 1,729,011,712 B
inline constexpr uint64_t kVitV2PinL19L29PayloadBytes =
    28ULL * kVitLayerBytesInt8G128 + 2ULL * kVitLayerBytesBf16 + kVitNonLayerBytesBf16;      // 1,836,359,680 B

static_assert(kVitLayerAttnChunkInt8G128 ==
              4ULL * (2048ULL * 2048ULL * 1ULL + 2048ULL * 16ULL * 2ULL) + 2048ULL * 2ULL,
              "AU-G128 attn chunk byte identity mismatch");
static_assert(kVitLayerFfnChunkInt8G128 ==
              2ULL * (6144ULL * 2048ULL * 1ULL + 6144ULL * 16ULL * 2ULL) +
              (2048ULL * 6144ULL * 1ULL + 2048ULL * 48ULL * 2ULL) + 2048ULL * 2ULL,
              "AU-G128 ffn chunk byte identity mismatch");
static_assert(kVitLayerAttnChunkInt8G128 + kVitLayerFfnChunkInt8G128 == kVitLayerBytesInt8G128,
              "AU-G128 attn+ffn chunks must equal layer bytes");
static_assert((kVitLayerAttnChunkInt8G128 % kAuLayerAlignBytes) == 0ULL &&
              (kVitLayerFfnChunkInt8G128 % kAuLayerAlignBytes) == 0ULL &&
              (kVitLayerBytesInt8G128 % kAuLayerAlignBytes) == 0ULL,
              "AU-G128 layer slices must be 256-B DMA aligned");
static_assert(kVitV2FlagshipPayloadBytes == 1729011712ULL, "AU-G128 flagship payload bytes mismatch");
static_assert(kVitV2PinL19L29PayloadBytes == 1836359680ULL, "AU-G128 L19/L29 pinned payload bytes mismatch");
static_assert(kVitV1PayloadBytes == 3339231232ULL, "v1 BF16 payload bytes mismatch");
static_assert(kAuTotalTensorsFlagship == kNumVitLayers * kAuTensorsPerQuantLayer + kAuNonLayerTensors,
              "AU-G128 flagship tensor count mismatch");
static_assert(kAuTotalTensorsPinL19L29 ==
              28u * kAuTensorsPerQuantLayer + 2u * kAuTensorsPerBf16Layer + kAuNonLayerTensors,
              "AU-G128 L19/L29 pinned tensor count mismatch");

// ----------------------------------------------------------------------------
// 2. Pure Host FP16 Helpers (zero dependency on header ordering)
// ----------------------------------------------------------------------------
inline bool au_fp16_is_finite_nonneg(uint16_t h) noexcept {
    if ((h & 0x7C00u) == 0x7C00u) return false;                     // NaN or +/-Inf
    if ((h & 0x8000u) != 0u && (h & 0x7FFFu) != 0u) return false;   // strictly negative (< 0)
    return true;
}

inline float au_fp16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = static_cast<uint32_t>(h & 0x7C00u) >> 10;
    const uint32_t man  = static_cast<uint32_t>(h & 0x03FFu);
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (man == 0u) {
            bits = sign;
        } else {
            uint32_t e = 0u;
            uint32_t m = man;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                ++e;
            }
            bits = sign | ((127u - 15u - e + 1u) << 23) | ((m & 0x03FFu) << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp - 15u + 127u) << 23) | (man << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline uint16_t au_f32_to_fp16_rne(float f) noexcept {
    uint32_t x = 0u;
    std::memcpy(&x, &f, sizeof(x));
    const uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
    const int32_t exp   = static_cast<int32_t>((x >> 23) & 0xFFu);
    const uint32_t man  = x & 0x007FFFFFu;
    if (exp == 0xFF) {
        return static_cast<uint16_t>(sign | 0x7C00u | (man ? 0x0200u : 0u));
    }
    const int32_t e10 = exp - 127 + 15;
    if (e10 >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (e10 <= 0) {
        if (e10 < -10) return sign;
        const uint32_t m = man | 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - e10);
        const uint32_t half = 1u << (shift - 1u);
        const uint32_t rem = m & ((1u << shift) - 1u);
        uint32_t sub = m >> shift;
        if (rem > half || (rem == half && (sub & 1u))) ++sub;
        return static_cast<uint16_t>(sign | static_cast<uint16_t>(sub));
    }
    const uint32_t m16 = man >> 13;
    const uint32_t rem = man & 0x1FFFu;
    uint32_t out = (static_cast<uint32_t>(e10) << 10) | m16;
    if (rem > 0x1000u || (rem == 0x1000u && (out & 1u))) ++out;
    return static_cast<uint16_t>(sign | static_cast<uint16_t>(out));
}

// ----------------------------------------------------------------------------
// 3. Per-Matrix / Per-Layer v2_quant Layout Descriptors
// ----------------------------------------------------------------------------
enum class AuMatrixId : uint8_t {
    Wk = 0,
    Wo = 1,
    Wq = 2,
    Wv = 3,
    W1 = 4,
    W2 = 5,
    W3 = 6,
    Count = 7,
};

struct AuMatrixSpec {
    std::string_view prefix;
    uint32_t rows;
    uint32_t cols;
    bool in_ffn_chunk;
};

// Canonical lexicographical order inside each layer's Attn and FFN chunks.
inline constexpr std::array<AuMatrixSpec, kAuLinearMatricesPerLayer> kAuMatrixSpecs = {{
    {"attention.wk",    kHiddenDim,         kHiddenDim,         false},
    {"attention.wo",    kHiddenDim,         kHiddenDim,         false},
    {"attention.wq",    kHiddenDim,         kHiddenDim,         false},
    {"attention.wv",    kHiddenDim,         kHiddenDim,         false},
    {"feed_forward.w1", kAuIntermediateDim, kHiddenDim,         true},
    {"feed_forward.w2", kHiddenDim,         kAuIntermediateDim, true},
    {"feed_forward.w3", kAuIntermediateDim, kHiddenDim,         true},
}};

struct AuMatrixLayout {
    bool is_quant_int8        = false;
    uint32_t rows             = 0;
    uint32_t cols             = 0;
    uint32_t num_groups       = 0;    // cols / 128 when is_quant_int8
    uint64_t weight_rel_off   = 0;    // relative to Attn chunk (Wk..Wv) or FFN chunk (W1..W3)
    uint64_t weight_bytes     = 0;    // I8: rows*cols; BF16: rows*cols*2
    uint64_t scales_rel_off   = 0;    // relative to sub-chunk start; 0 if BF16
    uint64_t scales_bytes     = 0;    // F16: rows*num_groups*2; 0 if BF16
    uint64_t data_off_weight  = 0;    // relative to safetensors payload start
    uint64_t data_off_scales  = 0;    // relative to safetensors payload start
    uint64_t file_off_weight  = 0;    // absolute byte offset inside file
    uint64_t file_off_scales  = 0;    // absolute byte offset inside file
};

struct AuLayerLayout {
    uint32_t layer_idx         = 0;
    bool pinned_bf16_meta      = false;
    bool all_quant_int8        = false;
    bool all_bf16              = false;
    uint64_t data_offset_begin = 0;   // relative to safetensors payload start
    uint64_t file_offset_begin = 0;
    uint64_t file_offset_end   = 0;
    uint64_t byte_size         = 0;
    uint64_t attn_chunk_bytes  = 0;
    uint64_t ffn_chunk_offset  = 0;   // == attn_chunk_bytes (relative to layer start)
    uint64_t ffn_chunk_bytes   = 0;   // == byte_size - attn_chunk_bytes
    uint64_t attn_norm_rel_off = 0;   // relative to Attn chunk start (offset 0)
    uint64_t ffn_norm_rel_off  = 0;   // relative to FFN chunk start
    std::array<AuMatrixLayout, kAuLinearMatricesPerLayer> matrices{};

    const AuMatrixLayout& matrix(AuMatrixId id) const noexcept {
        return matrices[static_cast<size_t>(id)];
    }
};

struct AuQuantManifestMeta {
    bool active                    = false;
    uint32_t group_size            = kAuGroupSize;
    uint32_t bf16_pinned_mask      = 0u;    // bit l set if l listed in bf16_pinned_layers
    uint32_t quant_layer_count     = 0u;    // layers with all 7 matrices INT8
    uint32_t bf16_layer_count      = 0u;    // layers with all 7 matrices BF16
    uint32_t mixed_layer_count     = 0u;    // layers mixing INT8 and BF16 matrices
    uint32_t quant_matrix_count    = 0u;    // out of 210
    uint32_t bf16_matrix_count     = 0u;    // out of 210
    uint64_t max_layer_bytes       = 0ULL;
    uint64_t max_attn_chunk_bytes  = 0ULL;
    uint64_t max_ffn_chunk_bytes   = 0ULL;
    uint64_t payload_bytes         = 0ULL;
    uint64_t total_scale_bytes     = 0ULL;
    double byte_savings_pct        = 0.0;   // vs v1 BF16 payload (3,339,231,232 B)
    bool all_tensors_64b_aligned   = false;
    bool all_layers_256b_aligned   = false;
    bool payload_256b_aligned      = false;
    std::string quant_scheme;
    std::string scale_dtype;
    std::string nonlayer_dtype;
    std::string bf16_pinned_layers_raw;
    std::array<AuLayerLayout, kNumVitLayers> layers{};

    uint64_t ping_pong_layer_bytes() const noexcept {
        return 2ULL * max_layer_bytes;
    }
    uint64_t ping_pong_sublayer_bytes() const noexcept {
        return 2ULL * std::max(max_attn_chunk_bytes, max_ffn_chunk_bytes);
    }
    void clear() noexcept { *this = AuQuantManifestMeta{}; }
};

// ----------------------------------------------------------------------------
// 4. Metadata & Header Parsing Helpers (Strict Fail-Closed)
// ----------------------------------------------------------------------------
namespace au_detail {

inline bool is_fp8_dtype(std::string_view dt) noexcept {
    return dt == "F8_E4M3" || dt == "F8_E5M2" || dt == "F8_E4M3FN" ||
           dt == "F8_E4M3FNUZ" || dt == "F8_E5M2FNUZ" ||
           dt.rfind("F8", 0) == 0;
}

inline bool parse_u32_strict(std::string_view s, uint32_t& out) noexcept {
    if (s.empty()) return false;
    uint64_t v = 0;
    for (char c : s) {
        if (c < '0' || c > '9') return false;
        v = v * 10ULL + static_cast<uint64_t>(c - '0');
        if (v > std::numeric_limits<uint32_t>::max()) return false;
    }
    out = static_cast<uint32_t>(v);
    return true;
}

inline bool parse_bf16_pinned_layers(std::string_view raw, uint32_t& out_mask, std::string& err) {
    out_mask = 0u;
    if (raw.empty()) return true;
    size_t pos = 0;
    while (pos <= raw.size()) {
        const size_t comma = raw.find(',', pos);
        const std::string_view tok = (comma == std::string_view::npos)
                                         ? raw.substr(pos)
                                         : raw.substr(pos, comma - pos);
        uint32_t layer_idx = 0u;
        if (!parse_u32_strict(tok, layer_idx) || layer_idx >= kNumVitLayers) {
            err = "invalid layer index in __metadata__.bf16_pinned_layers: '" + std::string(tok) + "'";
            return false;
        }
        const uint32_t bit = (1u << layer_idx);
        if ((out_mask & bit) != 0u) {
            err = "duplicate layer index in __metadata__.bf16_pinned_layers: " + std::to_string(layer_idx);
            return false;
        }
        out_mask |= bit;
        if (comma == std::string_view::npos) break;
        pos = comma + 1u;
    }
    return true;
}

inline bool check_tensor_entry_strict(
    const detail::JsonTensorEntry& t,
    std::string_view name,
    std::string_view expected_dtype,
    const std::vector<int64_t>& expected_shape,
    uint64_t elem_size,
    uint64_t payload_size,
    bool check_64b_align,
    std::string& err) {
    if (!t.has_dtype || !t.has_shape || !t.has_offsets) {
        err = "v2_quant tensor missing dtype/shape/data_offsets: " + std::string(name);
        return false;
    }
    if (is_fp8_dtype(t.dtype)) {
        err = "FP8 dtype '" + t.dtype + "' rejected for tensor '" + std::string(name) +
              "' (unsupported on gfx1100; AU requires I8 + F16 group-128 scales or BF16)";
        return false;
    }
    if (t.dtype != expected_dtype) {
        err = "v2_quant tensor '" + std::string(name) + "' has dtype '" + t.dtype +
              "' (expected '" + std::string(expected_dtype) + "')";
        return false;
    }
    if (t.shape != expected_shape) {
        err = "v2_quant shape mismatch for tensor: " + std::string(name);
        return false;
    }
    uint64_t elems = 1ULL;
    for (int64_t d : expected_shape) {
        if (d <= 0 || elems > std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(d)) {
            err = "v2_quant invalid shape for tensor: " + std::string(name);
            return false;
        }
        elems *= static_cast<uint64_t>(d);
    }
    if (elems > std::numeric_limits<uint64_t>::max() / elem_size) {
        err = "v2_quant byte size overflow for tensor: " + std::string(name);
        return false;
    }
    const uint64_t expected_bytes = elems * elem_size;
    if (t.offset_end < t.offset_begin || t.offset_end > payload_size) {
        err = "v2_quant data_offsets out of bounds for tensor: " + std::string(name);
        return false;
    }
    if (t.offset_end - t.offset_begin != expected_bytes) {
        err = "v2_quant byte size mismatch for tensor: " + std::string(name);
        return false;
    }
    if (check_64b_align && (t.offset_begin % kAuTensorAlignBytes) != 0ULL) {
        err = "v2_quant tensor offset not 64-B aligned: " + std::string(name) +
              " (off=" + std::to_string(t.offset_begin) + ")";
        return false;
    }
    return true;
}

}  // namespace au_detail

// Validates all F16 scale tensors inside a mapped v2_quant safetensors buffer.
// Rejects NaN, +/-Inf, and strictly negative scale values fail-closed.
inline LoadResult validate_au_v2_quant_scales(
    const uint8_t* mapped_base,
    size_t mapped_bytes,
    const AuQuantManifestMeta& meta) {
    if (!meta.active) return {true, ""};
    if (!mapped_base || mapped_bytes == 0u) {
        return {false, "AU v2_quant scale validation received null/empty mapped buffer"};
    }
    for (uint32_t l = 0u; l < kNumVitLayers; ++l) {
        const AuLayerLayout& ll = meta.layers[l];
        for (size_t m = 0u; m < kAuLinearMatricesPerLayer; ++m) {
            const AuMatrixLayout& ml = ll.matrices[m];
            if (!ml.is_quant_int8) continue;
            if (ml.file_off_scales > mapped_bytes ||
                ml.scales_bytes > mapped_bytes - ml.file_off_scales ||
                (ml.scales_bytes % sizeof(uint16_t)) != 0ULL) {
                return {false, "AU v2_quant scale tensor out of mapped bounds at layer " +
                                   std::to_string(l) + " matrix " + std::string(kAuMatrixSpecs[m].prefix)};
            }
            const size_t n_elems = static_cast<size_t>(ml.scales_bytes / sizeof(uint16_t));
            const uint8_t* sp = mapped_base + ml.file_off_scales;
            for (size_t i = 0u; i < n_elems; ++i) {
                uint16_t h = 0u;
                std::memcpy(&h, sp + i * sizeof(uint16_t), sizeof(uint16_t));
                if (!au_fp16_is_finite_nonneg(h)) {
                    return {false, "AU v2_quant invalid (non-finite or negative) F16 scale at layer " +
                                       std::to_string(l) + " " + std::string(kAuMatrixSpecs[m].prefix) +
                                       " idx=" + std::to_string(i)};
                }
            }
        }
    }
    return {true, ""};
}

// ----------------------------------------------------------------------------
// 5. Pure C++20 Reference Quantizers & Mode-A / Mode-B GEMM Kernels
//    (Exact mirrors of nemochonk_opticpak_au_int8.cu for CPU verification)
// ----------------------------------------------------------------------------
inline void au_quantize_row_i8_g128_f16(
    const float* src,
    int8_t* q_dst,
    uint16_t* s_dst_f16,
    uint32_t K) noexcept {
    const uint32_t num_groups = K / kAuGroupSize;
    for (uint32_t g = 0u; g < num_groups; ++g) {
        const float* sg = src + static_cast<size_t>(g) * kAuGroupSize;
        int8_t* qg = q_dst + static_cast<size_t>(g) * kAuGroupSize;
        float max_abs = 0.0f;
        for (uint32_t i = 0u; i < kAuGroupSize; ++i) {
            const float a = std::fabs(sg[i]);
            if (a > max_abs) max_abs = a;
        }
        const float scale_f32 = (max_abs > 1e-12f) ? (max_abs / 127.0f) : 0.0f;
        const uint16_t scale_h = au_f32_to_fp16_rne(scale_f32);
        const float scale_q = au_fp16_to_f32(scale_h);
        s_dst_f16[g] = scale_h;
        if (scale_q > 0.0f) {
            const float inv = 1.0f / scale_q;
            for (uint32_t i = 0u; i < kAuGroupSize; ++i) {
                const float r = std::rint(sg[i] * inv);
                const float c = std::clamp(r, -127.0f, 127.0f);
                qg[i] = static_cast<int8_t>(c);
            }
        } else {
            std::memset(qg, 0, kAuGroupSize);
        }
    }
}

// Mirrors opticpak_au_quant_bf16_to_i8_g128_kernel bit-for-bit.
inline void au_quantize_bf16_to_i8_g128_f32(
    const uint16_t* X_bf16,
    int8_t* X_i8,
    float* X_scale_f32,
    uint32_t M,
    uint32_t K) noexcept {
    const uint32_t num_groups = K / kAuGroupSize;
    for (uint32_t m = 0u; m < M; ++m) {
        const uint16_t* xrow = X_bf16 + static_cast<size_t>(m) * K;
        int8_t* qrow = X_i8 + static_cast<size_t>(m) * K;
        float* srow = X_scale_f32 + static_cast<size_t>(m) * num_groups;
        for (uint32_t g = 0u; g < num_groups; ++g) {
            const uint32_t k0 = g * kAuGroupSize;
            float max_abs = 0.0f;
            bool all_finite = true;
            for (uint32_t i = 0u; i < kAuGroupSize; ++i) {
                const float v = bf16_to_f32(xrow[k0 + i]);
                if (!std::isfinite(v)) {
                    all_finite = false;
                } else {
                    const float a = std::fabs(v);
                    if (a > max_abs) max_abs = a;
                }
            }
            const float scale = (all_finite && max_abs > 1e-12f) ? (max_abs / 127.0f) : 0.0f;
            const float inv = (all_finite && max_abs > 1e-12f) ? (127.0f / max_abs) : 0.0f;
            srow[g] = scale;
            for (uint32_t i = 0u; i < kAuGroupSize; ++i) {
                if (inv > 0.0f) {
                    const float v = bf16_to_f32(xrow[k0 + i]);
                    const float c = std::clamp(std::rint(v * inv), -127.0f, 127.0f);
                    qrow[k0 + i] = static_cast<int8_t>(c);
                } else {
                    qrow[k0 + i] = 0;
                }
            }
        }
    }
}

// Mirrors Mode A kernel (dequant W_i8 * S_f16 -> BF16 RNE, FP32 acc, BF16 RNE epilogue).
inline void au_gemm_mode_a_cpu_ref(
    const int8_t* W_i8,
    const uint16_t* S_f16,
    const uint16_t* X_bf16,
    uint16_t* Y_bf16,
    int M,
    int N,
    int K,
    float alpha = 1.0f,
    float beta = 0.0f) noexcept {
    const int num_groups = K / static_cast<int>(kAuGroupSize);
    for (int m = 0; m < M; ++m) {
        const uint16_t* xr = X_bf16 + static_cast<size_t>(m) * static_cast<size_t>(K);
        uint16_t* yr = Y_bf16 + static_cast<size_t>(m) * static_cast<size_t>(N);
        for (int n = 0; n < N; ++n) {
            const int8_t* wr = W_i8 + static_cast<size_t>(n) * static_cast<size_t>(K);
            const uint16_t* sr = S_f16 + static_cast<size_t>(n) * static_cast<size_t>(num_groups);
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                const float sc = au_fp16_to_f32(sr[k >> 7]);
                const float w_bf = bf16_to_f32(f32_to_bf16_rne(static_cast<float>(wr[k]) * sc));
                const float x_bf = bf16_to_f32(xr[k]);
                acc += x_bf * w_bf;
            }
            const float out = (beta == 0.0f && alpha == 1.0f)
                                  ? acc
                                  : ((beta == 1.0f && alpha == 1.0f)
                                         ? (acc + bf16_to_f32(yr[n]))
                                         : (alpha * acc + ((beta != 0.0f) ? (beta * bf16_to_f32(yr[n])) : 0.0f)));
            yr[n] = f32_to_bf16_rne(out);
        }
    }
}

// Mirrors Mode B kernel (native INT8xINT8 -> INT32 per group-128, fused sx*sw FP32 acc).
inline void au_gemm_mode_b_cpu_ref(
    const int8_t* W_i8,
    const uint16_t* S_f16,
    const int8_t* X_i8,
    const float* X_scale_f32,
    uint16_t* Y_bf16,
    int M,
    int N,
    int K,
    float alpha = 1.0f,
    float beta = 0.0f) noexcept {
    const int num_groups = K / static_cast<int>(kAuGroupSize);
    for (int m = 0; m < M; ++m) {
        const int8_t* xr = X_i8 + static_cast<size_t>(m) * static_cast<size_t>(K);
        const float* xsr = X_scale_f32 + static_cast<size_t>(m) * static_cast<size_t>(num_groups);
        uint16_t* yr = Y_bf16 + static_cast<size_t>(m) * static_cast<size_t>(N);
        for (int n = 0; n < N; ++n) {
            const int8_t* wr = W_i8 + static_cast<size_t>(n) * static_cast<size_t>(K);
            const uint16_t* wsr = S_f16 + static_cast<size_t>(n) * static_cast<size_t>(num_groups);
            float facc = 0.0f;
            for (int g = 0; g < num_groups; ++g) {
                const int k0 = g * static_cast<int>(kAuGroupSize);
                int32_t iacc = 0;
                for (int i = 0; i < static_cast<int>(kAuGroupSize); ++i) {
                    iacc += static_cast<int32_t>(xr[k0 + i]) * static_cast<int32_t>(wr[k0 + i]);
                }
                const float w_sc = au_fp16_to_f32(wsr[g]);
                const float x_sc = xsr[g];
                facc = std::fma(static_cast<float>(iacc), x_sc * w_sc, facc);
            }
            const float out = (beta == 0.0f && alpha == 1.0f)
                                  ? facc
                                  : ((beta == 1.0f && alpha == 1.0f)
                                         ? (facc + bf16_to_f32(yr[n]))
                                         : (alpha * facc + ((beta != 0.0f) ? (beta * bf16_to_f32(yr[n])) : 0.0f)));
            yr[n] = f32_to_bf16_rne(out);
        }
    }
}

// ----------------------------------------------------------------------------
// 6. GPU Launcher Declarations (implemented in nemochonk_opticpak_au_int8.cu)
// ----------------------------------------------------------------------------
// Returns 0 on success, non-zero error code on failure.
int au_launch_g128_i8_bf16_wmma_gemm(
    const int8_t* W_i8,
    const uint16_t* S_f16,
    const uint16_t* X_bf16,
    uint16_t* Y_bf16,
    int M,
    int N,
    int K,
    float alpha,
    float beta,
    void* opaque_stream) noexcept;

int au_launch_quant_bf16_to_i8_g128(
    const uint16_t* X_bf16,
    int8_t* X_i8,
    float* X_scale_f32,
    int M,
    int K,
    void* opaque_stream) noexcept;

int au_launch_g128_i8_iu8_wmma_gemm(
    const int8_t* W_i8,
    const uint16_t* S_f16,
    const int8_t* X_i8,
    const float* X_scale_f32,
    uint16_t* Y_bf16,
    int M,
    int N,
    int K,
    float alpha,
    float beta,
    void* opaque_stream) noexcept;

}  // namespace opticpak
}  // namespace nemochonk
}  // namespace hf
