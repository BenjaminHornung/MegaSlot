#pragma once

// ============================================================================
// OpticPak 756x756 (nemochonk_vision_mmproj_v1, 276 BF16 tensors)
// Zero-Copy Safetensors Manifest Validator, Pre-Encoder PDF Patch Pruner
// (Opus Packet-#8 2x2 Stroke Guard), and Tiny-Dim FP32 Reference Forward
//
// Grounded in verified on-disk artifacts under:
//   companion/opticpak_c2b_756/vision_mmproj_ema_bf16.safetensors
//     file_size      : 3,339,268,144 bytes (header_len = 36,904 bytes)
//     __metadata__   : format = "nemochonk_vision_mmproj_v1",
//                      mode = "detached_on_demand", ema_decay = "0.99",
//                      trained_steps = "174"
//     tensors        : 276 BF16 tensors (contiguous, 0 gaps, 0 overlaps)
//       30 layers x 9 = 270 tensors (109,060,096 B = 104.01 MiB / layer)
//         attention.{wk,wo,wq,wv}.weight   BF16 [2048, 2048]
//         attention_norm.weight            BF16 [2048]
//         feed_forward.{w1,w3}.weight      BF16 [6144, 2048]
//         feed_forward.w2.weight           BF16 [2048, 6144]
//         ffn_norm.weight                  BF16 [2048]
//       4 core non-layer tensors:
//         patch_merger.merging_layer.weight      BF16 [2048, 8192]
//         pre_mm_projector_norm.weight           BF16 [2048]
//         vision_encoder.ln_pre.weight           BF16 [2048]
//         vision_encoder.patch_conv.weight       BF16 [2048, 3, 14, 14]
//       2 spliced adapter tensors:
//         vision_language_adapter.w_in.weight    BF16 [3072, 2048]
//         vision_language_adapter.w_out.weight   BF16 [3072, 3072]
//
// Vision encoder params verified from params.json:
//   hidden_size = 2048, intermediate_size = 6144, num_hidden_layers = 30,
//   num_attention_heads = 16 (head_dim = 128), patch_size = 14,
//   num_channels = 3, spatial_merge_size = 2, rope_theta = 10000.0,
//   add_pre_mm_projector_layer_norm = true, adapter_bias = false,
//   projector_gelu_tanh_approximate = true.
//
// Pure C++20 header-only, zero GPU/CUDA dependency (host-safe).
// ============================================================================

#include "nemochonk_opticpak_au_int8.hpp"
#include "nemochonk_opticpak_reentry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace hf {
namespace nemochonk {
namespace opticpak {

// ----------------------------------------------------------------------------
// Verified OpticPak ViT & Adapter Constants
// ----------------------------------------------------------------------------
inline constexpr std::string_view kVitExpectedFormat = "nemochonk_vision_mmproj_v1";

inline constexpr uint32_t kVitIntermediateDim        = 6144u;
inline constexpr uint32_t kVitNumHeads               = 16u;
inline constexpr uint32_t kVitHeadDim                = 128u;
inline constexpr uint32_t kVitPatchSize              = 14u;
inline constexpr uint32_t kVitNumChannels            = 3u;
inline constexpr uint32_t kVitSpatialMergeSize       = 2u;
inline constexpr uint32_t kVitMergedInputDim         = 8192u;  // 4 * 2048
inline constexpr uint32_t kVitAdapterHiddenDim       = 3072u;
inline constexpr uint32_t kVitDefaultImageSize       = 756u;   // 54x54 patches -> 27x27 merged
inline constexpr uint32_t kVitTensorsPerLayer        = 9u;
inline constexpr uint32_t kVitNonLayerCoreTensors    = 4u;
inline constexpr uint32_t kVitNonLayerAdapterTensors = 2u;
inline constexpr uint64_t kVitExpectedFileSize       = 3339268144ULL;
inline constexpr float    kVitDefaultRopeTheta       = 10000.0f;
inline constexpr float    kVitDefaultRmsEps          = 1e-5f;

// Canonical per-layer tensor suffix order (matches lexicographical order in file).
inline constexpr std::array<std::string_view, kVitTensorsPerLayer> kVitLayerSuffixes = {{
    "attention.wk.weight",
    "attention.wo.weight",
    "attention.wq.weight",
    "attention.wv.weight",
    "attention_norm.weight",
    "feed_forward.w1.weight",
    "feed_forward.w2.weight",
    "feed_forward.w3.weight",
    "ffn_norm.weight",
}};

inline constexpr std::string_view kNamePatchMerger     = "patch_merger.merging_layer.weight";
inline constexpr std::string_view kNamePreProjNorm     = "pre_mm_projector_norm.weight";
inline constexpr std::string_view kNameLnPre           = "vision_encoder.ln_pre.weight";
inline constexpr std::string_view kNamePatchConv       = "vision_encoder.patch_conv.weight";
inline constexpr std::string_view kNameAdapterWIn      = "vision_language_adapter.w_in.weight";
inline constexpr std::string_view kNameAdapterWOut     = "vision_language_adapter.w_out.weight";

// ----------------------------------------------------------------------------
// Zero-Copy Safetensors Manifest & Per-Layer Streaming Slice
// ----------------------------------------------------------------------------
struct VitTensorSpan {
    std::string name;
    std::vector<int64_t> shape;
    uint64_t data_offset_begin = 0;  // relative to payload start
    uint64_t data_offset_end   = 0;
    uint64_t file_offset_begin = 0;  // payload_offset + data_offset_begin
    uint64_t byte_size         = 0;
};

struct VitLayerStreamSlice {
    uint32_t layer_idx         = 0;
    uint64_t file_offset_begin = 0;
    uint64_t file_offset_end   = 0;
    uint64_t byte_size         = 0;
    bool contiguous            = false;
    std::array<VitTensorSpan, kVitTensorsPerLayer> tensors;
};

struct VitManifestOptions {
    bool require_format_tag     = true;
    bool require_contiguous     = true;
    bool require_exact_filesize = false;  // optional pin to kVitExpectedFileSize
    bool enable_reentry_plan    = false;
    bool allow_au_int8          = false;  // Wave-97 (Invention AU): opt-in v2_quant INT8-G128 loader
    uint64_t vram_cap_bytes     = kStreamVramCapBytes;
};

struct OpticPakVitManifest {
    bool valid              = false;
    uint64_t file_size      = 0;
    uint64_t header_len     = 0;
    uint64_t payload_offset = 0;
    uint64_t payload_size   = 0;
    uint64_t trained_steps  = 0;
    double ema_decay        = 0.0;
    std::string format;
    std::string mode;
    std::string source_path;

    std::array<VitLayerStreamSlice, kNumVitLayers> layers;
    VitTensorSpan patch_merger;
    VitTensorSpan pre_mm_projector_norm;
    VitTensorSpan ln_pre;
    VitTensorSpan patch_conv;
    VitTensorSpan adapter_w_in;
    VitTensorSpan adapter_w_out;
    std::vector<VitTensorSpan> all_tensors;  // sorted by payload offset

    OpticPakStreamPlan stream_plan;
    AuQuantManifestMeta au_quant;  // Wave-97 (Invention AU): populated iff format == v2_quant

    bool is_au_int8() const noexcept { return au_quant.active; }

    uint64_t layer_bytes(uint32_t layer_idx) const noexcept {
        if (au_quant.active && layer_idx < kNumVitLayers) {
            return au_quant.layers[layer_idx].byte_size;
        }
        return kVitLayerBytesBf16;
    }

    uint64_t max_layer_bytes() const noexcept {
        return au_quant.active ? au_quant.max_layer_bytes : kVitLayerBytesBf16;
    }

    uint64_t max_attn_chunk_bytes() const noexcept {
        return au_quant.active ? au_quant.max_attn_chunk_bytes : 33558528ULL;
    }

    uint64_t max_ffn_chunk_bytes() const noexcept {
        return au_quant.active ? au_quant.max_ffn_chunk_bytes : 75501568ULL;
    }

    uint64_t total_tensor_count() const noexcept {
        return static_cast<uint64_t>(all_tensors.size());
    }

    uint64_t non_layer_bytes() const noexcept {
        return patch_merger.byte_size + pre_mm_projector_norm.byte_size +
               ln_pre.byte_size + patch_conv.byte_size +
               adapter_w_in.byte_size + adapter_w_out.byte_size;
    }

    void clear() noexcept {
        valid = false;
        file_size = 0;
        header_len = 0;
        payload_offset = 0;
        payload_size = 0;
        trained_steps = 0;
        ema_decay = 0.0;
        format.clear();
        mode.clear();
        source_path.clear();
        layers = {};
        patch_merger = {};
        pre_mm_projector_norm = {};
        ln_pre = {};
        patch_conv = {};
        adapter_w_in = {};
        adapter_w_out = {};
        all_tensors.clear();
        stream_plan = {};
        au_quant.clear();
    }
};

namespace detail {

inline bool check_shape_eq(const std::vector<int64_t>& actual,
                           const std::vector<int64_t>& expected) noexcept {
    return actual == expected;
}

inline uint64_t shape_num_elems_u64(const std::vector<int64_t>& shape, bool& ok) noexcept {
    ok = true;
    if (shape.empty()) {
        ok = false;
        return 0;
    }
    uint64_t total = 1;
    for (int64_t d : shape) {
        if (d <= 0) {
            ok = false;
            return 0;
        }
        const uint64_t ud = static_cast<uint64_t>(d);
        if (total > std::numeric_limits<uint64_t>::max() / ud) {
            ok = false;
            return 0;
        }
        total *= ud;
    }
    return total;
}

inline std::vector<int64_t> expected_vit_layer_shape(size_t suffix_idx) {
    switch (suffix_idx) {
        case 0:  // attention.wk.weight
        case 1:  // attention.wo.weight
        case 2:  // attention.wq.weight
        case 3:  // attention.wv.weight
            return {static_cast<int64_t>(kHiddenDim), static_cast<int64_t>(kHiddenDim)};
        case 4:  // attention_norm.weight
        case 8:  // ffn_norm.weight
            return {static_cast<int64_t>(kHiddenDim)};
        case 5:  // feed_forward.w1.weight
        case 7:  // feed_forward.w3.weight
            return {static_cast<int64_t>(kVitIntermediateDim), static_cast<int64_t>(kHiddenDim)};
        case 6:  // feed_forward.w2.weight
            return {static_cast<int64_t>(kHiddenDim), static_cast<int64_t>(kVitIntermediateDim)};
        default:
            return {};
    }
}

inline bool validate_and_build_span(
    const detail::JsonHeader& hdr,
    std::string_view name,
    const std::vector<int64_t>& expected_shape,
    uint64_t payload_offset,
    uint64_t payload_size,
    VitTensorSpan& out,
    std::string& err) {
    const auto it = hdr.tensors.find(std::string(name));
    if (it == hdr.tensors.end()) {
        err = "missing required tensor: " + std::string(name);
        return false;
    }
    const detail::JsonTensorEntry& t = it->second;
    if (!t.has_dtype || !t.has_shape || !t.has_offsets) {
        err = "tensor missing dtype/shape/data_offsets: " + std::string(name);
        return false;
    }
    if (t.dtype != "BF16") {
        err = "tensor '" + std::string(name) + "' has dtype '" + t.dtype +
              "' (expected 'BF16')";
        return false;
    }
    if (!check_shape_eq(t.shape, expected_shape)) {
        err = "shape mismatch for tensor: " + std::string(name);
        return false;
    }
    bool elem_ok = false;
    const uint64_t elems = shape_num_elems_u64(expected_shape, elem_ok);
    if (!elem_ok || elems > std::numeric_limits<uint64_t>::max() / sizeof(uint16_t)) {
        err = "invalid element count for tensor: " + std::string(name);
        return false;
    }
    const uint64_t expected_bytes = elems * sizeof(uint16_t);
    if (t.offset_end < t.offset_begin) {
        err = "inverted data_offsets for tensor: " + std::string(name);
        return false;
    }
    if (t.offset_end > payload_size) {
        err = "data_offsets out of bounds for tensor: " + std::string(name);
        return false;
    }
    if (t.offset_end - t.offset_begin != expected_bytes) {
        err = "byte size mismatch for tensor: " + std::string(name);
        return false;
    }
    if (payload_offset > std::numeric_limits<uint64_t>::max() - t.offset_begin) {
        err = "file offset overflow for tensor: " + std::string(name);
        return false;
    }

    out.name = std::string(name);
    out.shape = t.shape;
    out.data_offset_begin = t.offset_begin;
    out.data_offset_end = t.offset_end;
    out.file_offset_begin = payload_offset + t.offset_begin;
    out.byte_size = expected_bytes;
    return true;
}

inline LoadResult parse_au_v2_quant_from_json_header(
    const detail::JsonHeader& hdr,
    uint64_t header_len,
    uint64_t total_file_size,
    uint64_t payload_offset,
    uint64_t payload_size,
    OpticPakVitManifest& out,
    const VitManifestOptions& opts,
    std::string_view source_label) {
    LoadResult res;
    if (!opts.allow_au_int8) {
        res.error = "v2_quant checkpoint ('" + std::string(kVitV2QuantFormat) +
                    "') requires NEFON_OPTICPAK_AU_INT8=1";
        return res;
    }
    if (opts.require_exact_filesize &&
        payload_size != kVitV2FlagshipPayloadBytes &&
        payload_size != kVitV2PinL19L29PayloadBytes) {
        res.error = "unexpected payload size for nemochonk_vision_mmproj_v2_quant";
        return res;
    }

    // Strict check of all required / optional AU v2_quant metadata tags.
    auto qs_it = hdr.metadata.find("quant_scheme");
    if (qs_it == hdr.metadata.end() || qs_it->second != kAuQuantScheme) {
        res.error = "missing or invalid __metadata__.quant_scheme (expected '" +
                    std::string(kAuQuantScheme) + "')";
        return res;
    }
    auto gs_it = hdr.metadata.find("group_size");
    if (gs_it == hdr.metadata.end() || gs_it->second != "128") {
        res.error = "missing or invalid __metadata__.group_size (expected '128')";
        return res;
    }
    auto sd_it = hdr.metadata.find("scale_dtype");
    if (sd_it == hdr.metadata.end() || sd_it->second != kAuScaleDtype) {
        res.error = "missing or invalid __metadata__.scale_dtype (expected '" +
                    std::string(kAuScaleDtype) + "')";
        return res;
    }
    std::string nonlayer_dtype = std::string(kAuNonLayerDtype);
    if (auto nl_it = hdr.metadata.find("nonlayer_dtype"); nl_it != hdr.metadata.end()) {
        if (nl_it->second != kAuNonLayerDtype) {
            res.error = "invalid __metadata__.nonlayer_dtype: '" + nl_it->second +
                        "' (expected 'BF16')";
            return res;
        }
        nonlayer_dtype = nl_it->second;
    }
    std::string pinned_raw;
    uint32_t pinned_mask = 0u;
    if (auto pin_it = hdr.metadata.find("bf16_pinned_layers"); pin_it != hdr.metadata.end()) {
        pinned_raw = pin_it->second;
        if (!au_detail::parse_bf16_pinned_layers(pinned_raw, pinned_mask, res.error)) {
            return res;
        }
    }
    if (auto tt_it = hdr.metadata.find("total_tensors"); tt_it != hdr.metadata.end()) {
        uint32_t declared_total = 0u;
        if (!au_detail::parse_u32_strict(tt_it->second, declared_total) ||
            static_cast<size_t>(declared_total) != hdr.tensors.size()) {
            res.error = "__metadata__.total_tensors mismatch: declared='" + tt_it->second +
                        "', actual=" + std::to_string(hdr.tensors.size());
            return res;
        }
    }

    // Fail-closed early scan rejecting any FP8 tensor anywhere in the file.
    for (const auto& kv : hdr.tensors) {
        if (au_detail::is_fp8_dtype(kv.second.dtype)) {
            res.error = "FP8 dtype '" + kv.second.dtype + "' rejected for tensor '" + kv.first +
                        "' (unsupported on gfx1100; AU requires I8 + F16 group-128 scales or BF16)";
            return res;
        }
    }

    OpticPakVitManifest tmp;
    tmp.file_size = total_file_size;
    tmp.header_len = header_len;
    tmp.payload_offset = payload_offset;
    tmp.payload_size = payload_size;
    tmp.format = std::string(kVitV2QuantFormat);
    tmp.source_path = std::string(source_label);

    if (auto it = hdr.metadata.find("mode"); it != hdr.metadata.end()) tmp.mode = it->second;
    if (auto it = hdr.metadata.find("trained_steps"); it != hdr.metadata.end()) {
        char* endp = nullptr;
        unsigned long long v = std::strtoull(it->second.c_str(), &endp, 10);
        if (endp && *endp == '\0') tmp.trained_steps = static_cast<uint64_t>(v);
    }
    if (auto it = hdr.metadata.find("ema_decay"); it != hdr.metadata.end()) {
        char* endp = nullptr;
        double v = std::strtod(it->second.c_str(), &endp);
        if (endp && *endp == '\0' && std::isfinite(v)) tmp.ema_decay = v;
    }

    AuQuantManifestMeta au;
    au.active = true;
    au.group_size = kAuGroupSize;
    au.bf16_pinned_mask = pinned_mask;
    au.payload_bytes = payload_size;
    au.payload_256b_aligned = ((payload_offset % kAuLayerAlignBytes) == 0ULL);
    au.all_tensors_64b_aligned = true;
    au.all_layers_256b_aligned = true;
    au.quant_scheme = qs_it->second;
    au.scale_dtype = sd_it->second;
    au.nonlayer_dtype = nonlayer_dtype;
    au.bf16_pinned_layers_raw = pinned_raw;

    tmp.all_tensors.reserve(hdr.tensors.size());

    auto push_checked_bf16 = [&](std::string_view name,
                                 const std::vector<int64_t>& shape,
                                 VitTensorSpan& dst) -> bool {
        if (!validate_and_build_span(hdr, name, shape, payload_offset, payload_size, dst, res.error)) {
            return false;
        }
        if ((dst.data_offset_begin % kAuTensorAlignBytes) != 0ULL) {
            res.error = "v2_quant BF16 tensor offset not 64-B aligned: " + std::string(name) +
                        " (off=" + std::to_string(dst.data_offset_begin) + ")";
            return false;
        }
        tmp.all_tensors.push_back(dst);
        return true;
    };

    if (!push_checked_bf16(kNamePatchMerger,
                           {static_cast<int64_t>(kHiddenDim), static_cast<int64_t>(kVitMergedInputDim)},
                           tmp.patch_merger) ||
        !push_checked_bf16(kNamePreProjNorm,
                           {static_cast<int64_t>(kHiddenDim)},
                           tmp.pre_mm_projector_norm) ||
        !push_checked_bf16(kNameLnPre,
                           {static_cast<int64_t>(kHiddenDim)},
                           tmp.ln_pre) ||
        !push_checked_bf16(kNamePatchConv,
                           {static_cast<int64_t>(kHiddenDim), static_cast<int64_t>(kVitNumChannels),
                            static_cast<int64_t>(kVitPatchSize), static_cast<int64_t>(kVitPatchSize)},
                           tmp.patch_conv) ||
        !push_checked_bf16(kNameAdapterWIn,
                           {static_cast<int64_t>(kVitAdapterHiddenDim), static_cast<int64_t>(kHiddenDim)},
                           tmp.adapter_w_in) ||
        !push_checked_bf16(kNameAdapterWOut,
                           {static_cast<int64_t>(kVitAdapterHiddenDim), static_cast<int64_t>(kVitAdapterHiddenDim)},
                           tmp.adapter_w_out)) {
        return res;
    }

    auto make_span = [&](const std::string& name, const JsonTensorEntry& t) -> VitTensorSpan {
        VitTensorSpan sp;
        sp.name = name;
        sp.shape = t.shape;
        sp.data_offset_begin = t.offset_begin;
        sp.data_offset_end = t.offset_end;
        sp.file_offset_begin = payload_offset + t.offset_begin;
        sp.byte_size = t.offset_end - t.offset_begin;
        return sp;
    };

    for (uint32_t l = 0u; l < kNumVitLayers; ++l) {
        const std::string lprefix = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
        const bool is_pinned_layer = ((pinned_mask & (1u << l)) != 0u);
        AuLayerLayout& ll = au.layers[l];
        ll.layer_idx = l;
        ll.pinned_bf16_meta = is_pinned_layer;

        uint64_t layer_min_data = std::numeric_limits<uint64_t>::max();
        uint64_t layer_max_data = 0ULL;
        uint64_t attn_min_data = std::numeric_limits<uint64_t>::max();
        uint64_t attn_max_data = 0ULL;
        uint64_t ffn_min_data = std::numeric_limits<uint64_t>::max();
        uint64_t ffn_max_data = 0ULL;
        uint64_t attn_bytes_sum = 0ULL;
        uint64_t ffn_bytes_sum = 0ULL;
        uint32_t l_quant = 0u;
        uint32_t l_bf16 = 0u;

        auto track_range = [&](uint64_t db, uint64_t de, bool in_ffn) {
            layer_min_data = std::min(layer_min_data, db);
            layer_max_data = std::max(layer_max_data, de);
            if (in_ffn) {
                ffn_min_data = std::min(ffn_min_data, db);
                ffn_max_data = std::max(ffn_max_data, de);
                ffn_bytes_sum += (de - db);
            } else {
                attn_min_data = std::min(attn_min_data, db);
                attn_max_data = std::max(attn_max_data, de);
                attn_bytes_sum += (de - db);
            }
        };

        auto parse_linear = [&](size_t m_idx, uint64_t chunk_base_cursor, uint64_t& out_next_cursor) -> bool {
            const AuMatrixSpec& spec = kAuMatrixSpecs[m_idx];
            const std::string mat_prefix = lprefix + std::string(spec.prefix);
            const std::string k_qw = mat_prefix + ".qweight";
            const std::string k_sc = mat_prefix + ".scales";
            const std::string k_bf = mat_prefix + ".weight";
            const auto it_qw = hdr.tensors.find(k_qw);
            const auto it_sc = hdr.tensors.find(k_sc);
            const auto it_bf = hdr.tensors.find(k_bf);
            const bool has_qw = (it_qw != hdr.tensors.end());
            const bool has_sc = (it_sc != hdr.tensors.end());
            const bool has_bf = (it_bf != hdr.tensors.end());

            if ((has_qw || has_sc) && has_bf) {
                res.error = "v2_quant conflicting qweight/scales and BF16 weight for: " + mat_prefix;
                return false;
            }
            if (has_qw && !has_sc) {
                res.error = "v2_quant missing scales tensor for quantized weight: " + k_qw;
                return false;
            }
            if (!has_qw && has_sc) {
                res.error = "v2_quant orphan scales tensor without qweight: " + k_sc;
                return false;
            }
            if (!has_qw && !has_bf) {
                res.error = "v2_quant missing required matrix tensor: " + mat_prefix;
                return false;
            }

            AuMatrixLayout& ml = ll.matrices[m_idx];
            ml.rows = spec.rows;
            ml.cols = spec.cols;

            if (has_qw) {
                if (is_pinned_layer) {
                    res.error = "v2_quant layer " + std::to_string(l) +
                                " is in bf16_pinned_layers but contains quantized matrix: " + k_qw;
                    return false;
                }
                if ((spec.cols % kAuGroupSize) != 0u) {
                    res.error = "v2_quant matrix K not divisible by 128: " + k_qw;
                    return false;
                }
                const uint32_t ng = spec.cols / kAuGroupSize;
                if (!au_detail::check_tensor_entry_strict(
                        it_qw->second, k_qw, "I8",
                        {static_cast<int64_t>(spec.rows), static_cast<int64_t>(spec.cols)},
                        sizeof(int8_t), payload_size, true, res.error) ||
                    !au_detail::check_tensor_entry_strict(
                        it_sc->second, k_sc, kAuScaleDtype,
                        {static_cast<int64_t>(spec.rows), static_cast<int64_t>(ng)},
                        sizeof(uint16_t), payload_size, true, res.error)) {
                    return false;
                }
                const uint64_t qw_b = it_qw->second.offset_begin;
                const uint64_t qw_e = it_qw->second.offset_end;
                const uint64_t sc_b = it_sc->second.offset_begin;
                const uint64_t sc_e = it_sc->second.offset_end;
                if (opts.require_contiguous && (qw_b != chunk_base_cursor || sc_b != qw_e)) {
                    res.error = "v2_quant non-canonical offset order for quantized matrix: " + mat_prefix;
                    return false;
                }
                ml.is_quant_int8 = true;
                ml.num_groups = ng;
                ml.data_off_weight = qw_b;
                ml.data_off_scales = sc_b;
                ml.file_off_weight = payload_offset + qw_b;
                ml.file_off_scales = payload_offset + sc_b;
                ml.weight_bytes = qw_e - qw_b;
                ml.scales_bytes = sc_e - sc_b;
                au.total_scale_bytes += ml.scales_bytes;
                track_range(qw_b, qw_e, spec.in_ffn_chunk);
                track_range(sc_b, sc_e, spec.in_ffn_chunk);
                tmp.all_tensors.push_back(make_span(k_qw, it_qw->second));
                tmp.all_tensors.push_back(make_span(k_sc, it_sc->second));
                out_next_cursor = sc_e;
                ++l_quant;
                ++au.quant_matrix_count;
            } else {
                if (!au_detail::check_tensor_entry_strict(
                        it_bf->second, k_bf, "BF16",
                        {static_cast<int64_t>(spec.rows), static_cast<int64_t>(spec.cols)},
                        sizeof(uint16_t), payload_size, true, res.error)) {
                    return false;
                }
                const uint64_t bf_b = it_bf->second.offset_begin;
                const uint64_t bf_e = it_bf->second.offset_end;
                if (opts.require_contiguous && bf_b != chunk_base_cursor) {
                    res.error = "v2_quant non-canonical offset order for BF16 matrix: " + mat_prefix;
                    return false;
                }
                ml.is_quant_int8 = false;
                ml.num_groups = 0u;
                ml.data_off_weight = bf_b;
                ml.file_off_weight = payload_offset + bf_b;
                ml.weight_bytes = bf_e - bf_b;
                track_range(bf_b, bf_e, spec.in_ffn_chunk);
                tmp.all_tensors.push_back(make_span(k_bf, it_bf->second));
                out_next_cursor = bf_e;
                ++l_bf16;
                ++au.bf16_matrix_count;
            }
            return true;
        };

        auto parse_norm = [&](const char* suffix, bool in_ffn, uint64_t expected_off,
                              uint64_t& out_data_off, uint64_t& out_next_cursor) -> bool {
            const std::string nm = lprefix + suffix;
            const auto it = hdr.tensors.find(nm);
            if (it == hdr.tensors.end()) {
                res.error = "v2_quant missing norm tensor: " + nm;
                return false;
            }
            if (!au_detail::check_tensor_entry_strict(
                    it->second, nm, "BF16", {static_cast<int64_t>(kHiddenDim)},
                    sizeof(uint16_t), payload_size, true, res.error)) {
                return false;
            }
            if (opts.require_contiguous && it->second.offset_begin != expected_off) {
                res.error = "v2_quant non-canonical offset for norm tensor: " + nm;
                return false;
            }
            out_data_off = it->second.offset_begin;
            out_next_cursor = it->second.offset_end;
            track_range(it->second.offset_begin, it->second.offset_end, in_ffn);
            tmp.all_tensors.push_back(make_span(nm, it->second));
            return true;
        };

        // Determine layer attn chunk start from wk (qweight or weight).
        const auto it_wk_q  = hdr.tensors.find(lprefix + "attention.wk.qweight");
        const auto it_wk_sc = hdr.tensors.find(lprefix + "attention.wk.scales");
        const auto it_wk_b  = hdr.tensors.find(lprefix + "attention.wk.weight");
        uint64_t cursor = 0ULL;
        if (it_wk_q != hdr.tensors.end()) cursor = it_wk_q->second.offset_begin;
        else if (it_wk_b != hdr.tensors.end()) cursor = it_wk_b->second.offset_begin;
        else if (it_wk_sc != hdr.tensors.end()) {
            res.error = "v2_quant orphan scales tensor without qweight: " + lprefix + "attention.wk.scales";
            return res;
        } else {
            res.error = "v2_quant missing layer " + std::to_string(l) + " attention.wk tensor";
            return res;
        }
        const uint64_t layer_base_data = cursor;

        for (size_t m = 0u; m < kAuAttnLinearMatrices; ++m) {
            if (!parse_linear(m, cursor, cursor)) return res;
        }
        uint64_t attn_norm_data = 0ULL;
        if (!parse_norm("attention_norm.weight", false, cursor, attn_norm_data, cursor)) return res;
        const uint64_t ffn_base_data = cursor;

        for (size_t m = kAuAttnLinearMatrices; m < kAuLinearMatricesPerLayer; ++m) {
            if (!parse_linear(m, cursor, cursor)) return res;
        }
        uint64_t ffn_norm_data = 0ULL;
        if (!parse_norm("ffn_norm.weight", true, cursor, ffn_norm_data, cursor)) return res;

        // Compute exact chunk-relative offsets for SubLayer & FullLayer streaming.
        ll.data_offset_begin = layer_min_data;
        ll.file_offset_begin = payload_offset + layer_min_data;
        ll.file_offset_end   = payload_offset + layer_max_data;
        ll.byte_size         = attn_bytes_sum + ffn_bytes_sum;
        ll.attn_chunk_bytes  = attn_bytes_sum;
        ll.ffn_chunk_offset  = ffn_base_data - layer_base_data;
        ll.ffn_chunk_bytes   = ffn_bytes_sum;
        ll.attn_norm_rel_off = attn_norm_data - layer_base_data;
        ll.ffn_norm_rel_off  = ffn_norm_data - ffn_base_data;

        for (size_t m = 0u; m < kAuLinearMatricesPerLayer; ++m) {
            AuMatrixLayout& ml = ll.matrices[m];
            const uint64_t chunk_base = kAuMatrixSpecs[m].in_ffn_chunk ? ffn_base_data : layer_base_data;
            ml.weight_rel_off = ml.data_off_weight - chunk_base;
            if (ml.is_quant_int8) {
                ml.scales_rel_off = ml.data_off_scales - chunk_base;
            }
        }

        const bool layer_contig =
            (layer_max_data - layer_min_data == ll.byte_size) &&
            (attn_max_data - attn_min_data == ll.attn_chunk_bytes) &&
            (ffn_max_data - ffn_min_data == ll.ffn_chunk_bytes) &&
            (ffn_min_data == attn_max_data);
        if (opts.require_contiguous && !layer_contig) {
            res.error = "v2_quant layer " + std::to_string(l) + " chunks are not contiguous";
            return res;
        }
        if ((ll.data_offset_begin % kAuLayerAlignBytes) != 0ULL ||
            (ll.attn_chunk_bytes % kAuLayerAlignBytes) != 0ULL ||
            (ll.ffn_chunk_bytes % kAuLayerAlignBytes) != 0ULL ||
            (ll.byte_size % kAuLayerAlignBytes) != 0ULL) {
            res.error = "v2_quant layer " + std::to_string(l) + " slices are not 256-B DMA aligned";
            return res;
        }

        ll.all_quant_int8 = (l_quant == kAuLinearMatricesPerLayer);
        ll.all_bf16 = (l_bf16 == kAuLinearMatricesPerLayer);
        if (ll.all_quant_int8) ++au.quant_layer_count;
        else if (ll.all_bf16) ++au.bf16_layer_count;
        else ++au.mixed_layer_count;

        au.max_layer_bytes = std::max(au.max_layer_bytes, ll.byte_size);
        au.max_attn_chunk_bytes = std::max(au.max_attn_chunk_bytes, ll.attn_chunk_bytes);
        au.max_ffn_chunk_bytes = std::max(au.max_ffn_chunk_bytes, ll.ffn_chunk_bytes);

        VitLayerStreamSlice& sl = tmp.layers[l];
        sl.layer_idx = l;
        sl.file_offset_begin = ll.file_offset_begin;
        sl.file_offset_end = ll.file_offset_end;
        sl.byte_size = ll.byte_size;
        sl.contiguous = layer_contig;
    }

    // Reject any unexpected / extra tensor key (e.g. orphan scales or bogus tensors).
    if (tmp.all_tensors.size() != hdr.tensors.size()) {
        res.error = "v2_quant contains unexpected extra tensor(s): parsed=" +
                    std::to_string(tmp.all_tensors.size()) +
                    ", header=" + std::to_string(hdr.tensors.size());
        return res;
    }

    // Global non-overlap and contiguity check across all tensors.
    std::sort(tmp.all_tensors.begin(), tmp.all_tensors.end(),
              [](const VitTensorSpan& a, const VitTensorSpan& b) {
                  return a.data_offset_begin < b.data_offset_begin;
              });
    uint64_t expected_cursor = 0ULL;
    for (const VitTensorSpan& sp : tmp.all_tensors) {
        if (sp.data_offset_begin < expected_cursor) {
            res.error = "v2_quant overlapping data_offsets at tensor: " + sp.name;
            return res;
        }
        if (opts.require_contiguous && sp.data_offset_begin != expected_cursor) {
            res.error = "v2_quant gap in data_offsets before tensor: " + sp.name;
            return res;
        }
        expected_cursor = sp.data_offset_end;
    }
    if (opts.require_contiguous && expected_cursor != payload_size) {
        res.error = "v2_quant trailing unreferenced bytes in safetensors payload";
        return res;
    }

    au.byte_savings_pct = 100.0 * (1.0 - static_cast<double>(payload_size) /
                                             static_cast<double>(kVitV1PayloadBytes));
    tmp.stream_plan = build_stream_plan(
        kNumVitLayers,
        au.max_layer_bytes,
        kStreamPingPongSlots,
        opts.vram_cap_bytes,
        opts.enable_reentry_plan,
        kReentryTargetLayer);
    tmp.au_quant = std::move(au);
    tmp.valid = true;

    out = std::move(tmp);
    res.ok = true;
    return res;
}

}  // namespace detail

// Parses and validates a safetensors header buffer WITHOUT reading the 3.34 GB
// tensor payload. Fail-closed on any missing/extra tensor, dtype mismatch,
// shape mismatch, out-of-bounds offset, overlap, or gap.
inline LoadResult parse_vit_manifest_from_header_bytes(
    const uint8_t* header_prefix,
    size_t prefix_size,
    uint64_t total_file_size,
    OpticPakVitManifest& out,
    const VitManifestOptions& opts = {},
    std::string_view source_label = "<memory>") {
    out.clear();
    LoadResult res;

    if (!header_prefix || prefix_size < 8u) {
        res.error = "safetensors header prefix too small (< 8 bytes)";
        return res;
    }

    uint64_t header_len = 0;
    std::memcpy(&header_len, header_prefix, sizeof(header_len));
    if (header_len == 0u || header_len > kMaxSafetensorsHeader) {
        res.error = "invalid safetensors header length";
        return res;
    }
    if (header_len > total_file_size - 8u) {
        res.error = "safetensors header exceeds total file size (truncated file)";
        return res;
    }
    if (header_len > prefix_size - 8u) {
        res.error = "safetensors header prefix buffer shorter than declared header_len";
        return res;
    }

    const uint64_t payload_offset = 8ULL + header_len;
    const uint64_t payload_size = total_file_size - payload_offset;

    detail::JsonHeader hdr;
    detail::MiniJsonParser parser(std::string_view(
        reinterpret_cast<const char*>(header_prefix + 8u),
        static_cast<size_t>(header_len)));
    if (!parser.parse_header(hdr, res.error)) {
        return res;
    }

    // Format tag check (supports opt-in Wave-97 v2_quant INT8-G128 alongside default v1 BF16).
    auto fmt_it = hdr.metadata.find("format");
    if (fmt_it != hdr.metadata.end() && fmt_it->second == kVitV2QuantFormat) {
        return detail::parse_au_v2_quant_from_json_header(
            hdr, header_len, total_file_size, payload_offset, payload_size,
            out, opts, source_label);
    }
    if (opts.require_exact_filesize && total_file_size != kVitExpectedFileSize) {
        res.error = "unexpected file size for vision_mmproj_ema_bf16.safetensors";
        return res;
    }
    if (fmt_it != hdr.metadata.end()) {
        if (fmt_it->second != kVitExpectedFormat) {
            res.error = "unexpected format metadata: '" + fmt_it->second +
                        "' (expected '" + std::string(kVitExpectedFormat) + "')";
            return res;
        }
    } else if (opts.require_format_tag) {
        res.error = "missing required __metadata__.format tag";
        return res;
    }

    // Exact 276-tensor count check.
    if (hdr.tensors.size() != kVitTotalTensors) {
        res.error = "expected exactly " + std::to_string(kVitTotalTensors) +
                    " tensors, got " + std::to_string(hdr.tensors.size());
        return res;
    }

    OpticPakVitManifest tmp;
    tmp.file_size = total_file_size;
    tmp.header_len = header_len;
    tmp.payload_offset = payload_offset;
    tmp.payload_size = payload_size;
    tmp.format = (fmt_it != hdr.metadata.end()) ? fmt_it->second : "";
    tmp.source_path = std::string(source_label);

    if (auto it = hdr.metadata.find("mode"); it != hdr.metadata.end()) {
        tmp.mode = it->second;
    }
    if (auto it = hdr.metadata.find("trained_steps"); it != hdr.metadata.end()) {
        char* endp = nullptr;
        unsigned long long v = std::strtoull(it->second.c_str(), &endp, 10);
        if (endp && *endp == '\0') tmp.trained_steps = static_cast<uint64_t>(v);
    }
    if (auto it = hdr.metadata.find("ema_decay"); it != hdr.metadata.end()) {
        char* endp = nullptr;
        double v = std::strtod(it->second.c_str(), &endp);
        if (endp && *endp == '\0' && std::isfinite(v)) tmp.ema_decay = v;
    }

    tmp.all_tensors.reserve(kVitTotalTensors);

    // Validate 4 core non-layer + 2 adapter tensors.
    if (!detail::validate_and_build_span(
            hdr, kNamePatchMerger,
            {static_cast<int64_t>(kHiddenDim), static_cast<int64_t>(kVitMergedInputDim)},
            payload_offset, payload_size, tmp.patch_merger, res.error) ||
        !detail::validate_and_build_span(
            hdr, kNamePreProjNorm,
            {static_cast<int64_t>(kHiddenDim)},
            payload_offset, payload_size, tmp.pre_mm_projector_norm, res.error) ||
        !detail::validate_and_build_span(
            hdr, kNameLnPre,
            {static_cast<int64_t>(kHiddenDim)},
            payload_offset, payload_size, tmp.ln_pre, res.error) ||
        !detail::validate_and_build_span(
            hdr, kNamePatchConv,
            {static_cast<int64_t>(kHiddenDim), static_cast<int64_t>(kVitNumChannels),
             static_cast<int64_t>(kVitPatchSize), static_cast<int64_t>(kVitPatchSize)},
            payload_offset, payload_size, tmp.patch_conv, res.error) ||
        !detail::validate_and_build_span(
            hdr, kNameAdapterWIn,
            {static_cast<int64_t>(kVitAdapterHiddenDim), static_cast<int64_t>(kHiddenDim)},
            payload_offset, payload_size, tmp.adapter_w_in, res.error) ||
        !detail::validate_and_build_span(
            hdr, kNameAdapterWOut,
            {static_cast<int64_t>(kVitAdapterHiddenDim), static_cast<int64_t>(kVitAdapterHiddenDim)},
            payload_offset, payload_size, tmp.adapter_w_out, res.error)) {
        return res;
    }
    tmp.all_tensors.push_back(tmp.patch_merger);
    tmp.all_tensors.push_back(tmp.pre_mm_projector_norm);
    tmp.all_tensors.push_back(tmp.ln_pre);
    tmp.all_tensors.push_back(tmp.patch_conv);
    tmp.all_tensors.push_back(tmp.adapter_w_in);
    tmp.all_tensors.push_back(tmp.adapter_w_out);

    // Validate 30 layers x 9 tensors = 270 tensors.
    for (uint32_t l = 0; l < kNumVitLayers; ++l) {
        VitLayerStreamSlice& slice = tmp.layers[l];
        slice.layer_idx = l;
        uint64_t layer_bytes = 0;
        uint64_t min_file_off = std::numeric_limits<uint64_t>::max();
        uint64_t max_file_off = 0;

        for (size_t s = 0; s < kVitTensorsPerLayer; ++s) {
            std::string name = "vision_encoder.transformer.layers." +
                               std::to_string(l) + "." +
                               std::string(kVitLayerSuffixes[s]);
            if (!detail::validate_and_build_span(
                    hdr, name, detail::expected_vit_layer_shape(s),
                    payload_offset, payload_size, slice.tensors[s], res.error)) {
                return res;
            }
            const VitTensorSpan& sp = slice.tensors[s];
            layer_bytes += sp.byte_size;
            min_file_off = std::min(min_file_off, sp.file_offset_begin);
            max_file_off = std::max(max_file_off, sp.file_offset_begin + sp.byte_size);
            tmp.all_tensors.push_back(sp);
        }

        if (layer_bytes != kVitLayerBytesBf16) {
            res.error = "layer " + std::to_string(l) + " byte total mismatch: got " +
                        std::to_string(layer_bytes) + ", expected " +
                        std::to_string(kVitLayerBytesBf16);
            return res;
        }
        slice.file_offset_begin = min_file_off;
        slice.file_offset_end = max_file_off;
        slice.byte_size = layer_bytes;
        slice.contiguous = (max_file_off - min_file_off == layer_bytes);
        if (opts.require_contiguous && !slice.contiguous) {
            res.error = "layer " + std::to_string(l) + " tensors are not contiguous on disk";
            return res;
        }
    }

    // Global non-overlap and contiguity check across all 276 tensors.
    std::sort(tmp.all_tensors.begin(), tmp.all_tensors.end(),
              [](const VitTensorSpan& a, const VitTensorSpan& b) {
                  return a.data_offset_begin < b.data_offset_begin;
              });

    uint64_t expected_cursor = 0;
    for (size_t i = 0; i < tmp.all_tensors.size(); ++i) {
        const VitTensorSpan& sp = tmp.all_tensors[i];
        if (sp.data_offset_begin < expected_cursor) {
            res.error = "overlapping data_offsets at tensor: " + sp.name;
            return res;
        }
        if (opts.require_contiguous && sp.data_offset_begin != expected_cursor) {
            res.error = "gap in data_offsets before tensor: " + sp.name;
            return res;
        }
        expected_cursor = sp.data_offset_end;
    }
    if (opts.require_contiguous && expected_cursor != payload_size) {
        res.error = "trailing unreferenced bytes in safetensors payload";
        return res;
    }

    tmp.stream_plan = build_stream_plan(
        kNumVitLayers,
        kVitLayerBytesBf16,
        kStreamPingPongSlots,
        opts.vram_cap_bytes,
        opts.enable_reentry_plan,
        kReentryTargetLayer);
    tmp.valid = true;

    out = std::move(tmp);
    res.ok = true;
    return res;
}

// Reads ONLY the 8-byte header size + JSON header from disk (zero payload read).
inline LoadResult validate_vit_safetensors_header(
    const std::string& path,
    OpticPakVitManifest& out,
    const VitManifestOptions& opts = {}) {
    out.clear();
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) {
        return {false, "failed to open safetensors file: " + path};
    }
    const std::streampos end_pos = f.tellg();
    if (end_pos < 8) {
        return {false, "file too small (< 8 bytes): " + path};
    }
    const uint64_t file_size = static_cast<uint64_t>(end_pos);
    f.seekg(0, std::ios::beg);

    uint8_t len_buf[8] = {};
    if (!f.read(reinterpret_cast<char*>(len_buf), 8)) {
        return {false, "failed to read 8-byte safetensors header length: " + path};
    }
    uint64_t header_len = 0;
    std::memcpy(&header_len, len_buf, sizeof(header_len));
    if (header_len == 0u || header_len > kMaxSafetensorsHeader) {
        return {false, "invalid safetensors header length: " + std::to_string(header_len)};
    }
    if (header_len > file_size - 8ULL) {
        return {false, "safetensors header exceeds file size (truncated): " + path};
    }

    std::vector<uint8_t> prefix(static_cast<size_t>(8ULL + header_len));
    std::memcpy(prefix.data(), len_buf, 8u);
    if (!f.read(reinterpret_cast<char*>(prefix.data() + 8u),
                static_cast<std::streamsize>(header_len))) {
        return {false, "failed to read safetensors JSON header: " + path};
    }

    return parse_vit_manifest_from_header_bytes(
        prefix.data(), prefix.size(), file_size, out, opts, path);
}

// ----------------------------------------------------------------------------
// Opus Packet-#8 Pre-Encoder PDF Patch Pruner (2x2 Stroke & Dot Guard)
//
// Operates on raw 14x14 RGB patches BEFORE the ViT encoder.
// Uses a 2x2 matched-filter maximum-stroke / high-contrast-dot guard so thin
// strokes, punctuation, and isolated 2x2 decimal points ('.', ',') are kept
// even though their patch-mean luminance is near pure white, while blank
// margin/background patches are pruned. Exact original (row, col) coordinates
// are preserved for 2D RoPE on kept patches.
// ----------------------------------------------------------------------------
struct PatchCoord {
    uint32_t row          = 0;
    uint32_t col          = 0;
    uint32_t orig_index   = 0;
    float    stroke_score = 0.0f;
    bool     kept_by_dot_guard = false;
};

struct PdfPruneConfig {
    uint32_t patch_size             = kVitPatchSize;
    uint32_t channels               = kVitNumChannels;
    float    bg_luma_min            = 0.90f;   // reference white floor
    float    stroke_contrast_thresh = 0.12f;   // peak pixel contrast vs local bg
    float    matched_2x2_thresh     = 0.10f;   // 2x2 matched-filter mean darkness
    float    patch_std_thresh       = 0.015f;  // subtle shading / gray text guard
    uint32_t min_keep_patches       = 1u;      // never emit 0 patches if image non-empty
    bool     align_to_2x2_merge     = false;   // optional 2x2 merger tile alignment
};

struct PdfPruneResult {
    uint32_t grid_h          = 0;
    uint32_t grid_w          = 0;
    uint32_t total_patches   = 0;
    uint32_t kept_patches    = 0;
    uint32_t pruned_patches  = 0;
    uint32_t dot_guard_kept  = 0;
    float    prune_ratio     = 0.0f;

    std::vector<PatchCoord> kept_coords;       // length == kept_patches, original (row, col)
    std::vector<uint8_t>    keep_mask;         // length == grid_h * grid_w
    std::vector<float>      kept_patches_rgb;  // [kept_patches, C, P, P] CHW
};

inline bool prune_pdf_patches_2x2_stroke_guard(
    const float* image_chw,
    uint32_t channels,
    uint32_t height,
    uint32_t width,
    PdfPruneResult& out,
    const PdfPruneConfig& cfg = {}) {
    out = {};
    if (!image_chw || channels == 0u || cfg.patch_size == 0u) return false;
    if (height == 0u || width == 0u) return false;
    if ((height % cfg.patch_size) != 0u || (width % cfg.patch_size) != 0u) return false;

    const uint32_t P = cfg.patch_size;
    const uint32_t grid_h = height / P;
    const uint32_t grid_w = width / P;
    const uint32_t total = grid_h * grid_w;
    const size_t plane_elems = static_cast<size_t>(height) * static_cast<size_t>(width);

    auto luma_at = [&](uint32_t y, uint32_t x) -> float {
        const size_t idx = static_cast<size_t>(y) * width + x;
        if (channels >= 3u) {
            return 0.299f * image_chw[idx] +
                   0.587f * image_chw[plane_elems + idx] +
                   0.114f * image_chw[2u * plane_elems + idx];
        }
        return image_chw[idx];
    };

    out.grid_h = grid_h;
    out.grid_w = grid_w;
    out.total_patches = total;
    out.keep_mask.assign(total, 0u);
    std::vector<float> scores(total, 0.0f);
    std::vector<uint8_t> dot_hits(total, 0u);

    for (uint32_t pr = 0; pr < grid_h; ++pr) {
        const uint32_t y0 = pr * P;
        for (uint32_t pc = 0; pc < grid_w; ++pc) {
            const uint32_t x0 = pc * P;
            const uint32_t idx = pr * grid_w + pc;

            double sum = 0.0;
            double sum_sq = 0.0;
            float min_l = 1.0f;
            float max_l = 0.0f;

            for (uint32_t dy = 0; dy < P; ++dy) {
                for (uint32_t dx = 0; dx < P; ++dx) {
                    const float l = luma_at(y0 + dy, x0 + dx);
                    sum += static_cast<double>(l);
                    sum_sq += static_cast<double>(l) * static_cast<double>(l);
                    if (l < min_l) min_l = l;
                    if (l > max_l) max_l = l;
                }
            }

            const double n = static_cast<double>(P) * static_cast<double>(P);
            const double mean = sum / n;
            const double var = std::max(0.0, (sum_sq / n) - (mean * mean));
            const float std_l = static_cast<float>(std::sqrt(var));

            const float local_bg = std::max(max_l, cfg.bg_luma_min);
            const float max_contrast = max_l - min_l;

            // 2x2 matched-filter maximum darkness (catches thin strokes & 2x2 dots
            // even when patch mean luminance is ~0.98).
            float max_d_2x2 = 0.0f;
            if (P >= 2u) {
                for (uint32_t dy = 0; dy + 1u < P; ++dy) {
                    for (uint32_t dx = 0; dx + 1u < P; ++dx) {
                        const float l00 = luma_at(y0 + dy,      x0 + dx);
                        const float l01 = luma_at(y0 + dy,      x0 + dx + 1u);
                        const float l10 = luma_at(y0 + dy + 1u, x0 + dx);
                        const float l11 = luma_at(y0 + dy + 1u, x0 + dx + 1u);
                        const float m2 = 0.25f * (l00 + l01 + l10 + l11);
                        const float d2 = local_bg - m2;
                        if (d2 > max_d_2x2) max_d_2x2 = d2;
                    }
                }
            } else {
                max_d_2x2 = local_bg - min_l;
            }

            const bool dot_guard = (max_d_2x2 >= cfg.matched_2x2_thresh) ||
                                   (max_contrast >= cfg.stroke_contrast_thresh);
            const bool keep = dot_guard || (std_l >= cfg.patch_std_thresh);

            scores[idx] = std::max(max_d_2x2, max_contrast);
            dot_hits[idx] = dot_guard ? 1u : 0u;
            out.keep_mask[idx] = keep ? 1u : 0u;
        }
    }

    // Optional alignment to 2x2 spatial patch-merger groups.
    if (cfg.align_to_2x2_merge) {
        const uint32_t mg_h = grid_h / 2u;
        const uint32_t mg_w = grid_w / 2u;
        for (uint32_t mr = 0; mr < mg_h; ++mr) {
            for (uint32_t mc = 0; mc < mg_w; ++mc) {
                const uint32_t i00 = (mr * 2u)      * grid_w + (mc * 2u);
                const uint32_t i01 = (mr * 2u)      * grid_w + (mc * 2u + 1u);
                const uint32_t i10 = (mr * 2u + 1u) * grid_w + (mc * 2u);
                const uint32_t i11 = (mr * 2u + 1u) * grid_w + (mc * 2u + 1u);
                if (out.keep_mask[i00] || out.keep_mask[i01] ||
                    out.keep_mask[i10] || out.keep_mask[i11]) {
                    out.keep_mask[i00] = 1u;
                    out.keep_mask[i01] = 1u;
                    out.keep_mask[i10] = 1u;
                    out.keep_mask[i11] = 1u;
                }
            }
        }
    }

    // Enforce minimum keep floor (picks highest stroke_score patches if needed).
    uint32_t kept_count = 0;
    for (uint8_t m : out.keep_mask) kept_count += m ? 1u : 0u;
    const uint32_t floor_k = std::min(cfg.min_keep_patches, total);
    if (kept_count < floor_k) {
        std::vector<uint32_t> order(total);
        for (uint32_t i = 0; i < total; ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            return scores[a] > scores[b];
        });
        for (uint32_t i : order) {
            if (kept_count >= floor_k) break;
            if (!out.keep_mask[i]) {
                out.keep_mask[i] = 1u;
                ++kept_count;
            }
        }
    }

    // Pack kept patches while preserving exact original (row, col) coordinates.
    const size_t patch_elems = static_cast<size_t>(channels) * P * P;
    out.kept_coords.reserve(kept_count);
    out.kept_patches_rgb.reserve(static_cast<size_t>(kept_count) * patch_elems);

    uint32_t dot_kept = 0;
    for (uint32_t pr = 0; pr < grid_h; ++pr) {
        const uint32_t y0 = pr * P;
        for (uint32_t pc = 0; pc < grid_w; ++pc) {
            const uint32_t x0 = pc * P;
            const uint32_t idx = pr * grid_w + pc;
            if (!out.keep_mask[idx]) continue;

            PatchCoord coord;
            coord.row = pr;
            coord.col = pc;
            coord.orig_index = idx;
            coord.stroke_score = scores[idx];
            coord.kept_by_dot_guard = (dot_hits[idx] != 0u);
            if (coord.kept_by_dot_guard) ++dot_kept;
            out.kept_coords.push_back(coord);

            for (uint32_t c = 0; c < channels; ++c) {
                const float* plane = image_chw + static_cast<size_t>(c) * plane_elems;
                for (uint32_t dy = 0; dy < P; ++dy) {
                    const float* row_ptr = plane + static_cast<size_t>(y0 + dy) * width + x0;
                    out.kept_patches_rgb.insert(
                        out.kept_patches_rgb.end(), row_ptr, row_ptr + P);
                }
            }
        }
    }

    out.kept_patches = static_cast<uint32_t>(out.kept_coords.size());
    out.pruned_patches = out.total_patches - out.kept_patches;
    out.dot_guard_kept = dot_kept;
    out.prune_ratio = static_cast<float>(out.pruned_patches) /
                      static_cast<float>(out.total_patches);
    return true;
}

// ----------------------------------------------------------------------------
// Tiny-Dim FP32 Reference Forward Pass
//   - Single Pixtral/NemoChonk ViT block (RMSNorm, QKV + 2D RoPE, SDPA, SwiGLU)
//   - Optional OpticPakReentry (Layer 30 -> 22) hook on raw patches
//   - 2x2 Spatial Patch Merger -> pre_mm_projector_norm -> vision_language_adapter
//     (GELU tanh-approximate, verified from params.json)
// ----------------------------------------------------------------------------
struct VitRefConfig {
    uint32_t hidden_dim         = kHiddenDim;
    uint32_t intermediate_dim   = kVitIntermediateDim;
    uint32_t num_heads          = kVitNumHeads;
    uint32_t head_dim           = kVitHeadDim;
    uint32_t spatial_merge_size = kVitSpatialMergeSize;
    uint32_t adapter_hidden_dim = kVitAdapterHiddenDim;
    float    rope_theta         = kVitDefaultRopeTheta;
    float    rms_eps            = kVitDefaultRmsEps;
    bool     gelu_tanh_approx   = true;  // params.json: projector_gelu_tanh_approximate=true
};

struct VitBlockWeightsF32 {
    std::vector<float> attn_norm;  // [H]
    std::vector<float> wq;         // [H, H]
    std::vector<float> wk;         // [H, H]
    std::vector<float> wv;         // [H, H]
    std::vector<float> wo;         // [H, H]
    std::vector<float> ffn_norm;   // [H]
    std::vector<float> w1;         // [I, H]
    std::vector<float> w2;         // [H, I]
    std::vector<float> w3;         // [I, H]
};

struct ProjectorWeightsF32 {
    std::vector<float> merging_layer;          // [H, H * merge * merge]
    std::vector<float> pre_mm_projector_norm;  // [H]
    std::vector<float> adapter_w_in;           // [A, H]
    std::vector<float> adapter_w_out;          // [A, A]
};

namespace detail {

inline float silu_f32(float x) noexcept {
    return x / (1.0f + std::exp(-x));
}

inline float gelu_tanh_f32(float x) noexcept {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;  // sqrt(2 / pi)
    const float inner = kSqrt2OverPi * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + std::tanh(inner));
}

inline float gelu_exact_f32(float x) noexcept {
    constexpr float kInvSqrt2 = 0.7071067811865475f;
    return 0.5f * x * (1.0f + std::erf(x * kInvSqrt2));
}

inline void rmsnorm_vec_f32(
    const float* x,
    const float* w,
    float* out,
    uint32_t dim,
    float eps) noexcept {
    double ss = 0.0;
    for (uint32_t i = 0; i < dim; ++i) {
        const double v = static_cast<double>(x[i]);
        ss += v * v;
    }
    const float inv_rms = 1.0f / std::sqrt(static_cast<float>(ss / dim) + eps);
    for (uint32_t i = 0; i < dim; ++i) {
        out[i] = x[i] * inv_rms * w[i];
    }
}

inline void matvec_f32(
    const float* W,  // [out_dim, in_dim] row-major
    const float* x,  // [in_dim]
    float* y,        // [out_dim]
    uint32_t out_dim,
    uint32_t in_dim) noexcept {
    for (uint32_t o = 0; o < out_dim; ++o) {
        const float* row = W + static_cast<size_t>(o) * in_dim;
        double acc = 0.0;
        for (uint32_t i = 0; i < in_dim; ++i) {
            acc += static_cast<double>(row[i]) * static_cast<double>(x[i]);
        }
        y[o] = static_cast<float>(acc);
    }
}

// 2D RoPE on a single head vector [head_dim], using original (row, col).
// First half of head_dim encodes row position; second half encodes col position.
inline void apply_2d_rope_head_f32(
    float* vec,
    uint32_t head_dim,
    uint32_t row,
    uint32_t col,
    float rope_theta) noexcept {
    const uint32_t half = head_dim / 2u;
    const uint32_t quarter = half / 2u;
    // Row rotation on [0 .. half)
    for (uint32_t i = 0; i < quarter; ++i) {
        const float freq = std::pow(rope_theta, -static_cast<float>(2u * i) / static_cast<float>(half));
        const float angle = static_cast<float>(row) * freq;
        const float c = std::cos(angle);
        const float s = std::sin(angle);
        const float x0 = vec[2u * i];
        const float x1 = vec[2u * i + 1u];
        vec[2u * i]      = x0 * c - x1 * s;
        vec[2u * i + 1u] = x0 * s + x1 * c;
    }
    // Col rotation on [half .. head_dim) using freqs[1::2] = theta^(-(4*i + 2) / head_dim).
    for (uint32_t i = 0; i < quarter; ++i) {
        const float freq = std::pow(
            rope_theta, -static_cast<float>(4u * i + 2u) / static_cast<float>(head_dim));
        const float angle = static_cast<float>(col) * freq;
        const float c = std::cos(angle);
        const float s = std::sin(angle);
        const uint32_t base = half + 2u * i;
        const float x0 = vec[base];
        const float x1 = vec[base + 1u];
        vec[base]      = x0 * c - x1 * s;
        vec[base + 1u] = x0 * s + x1 * c;
    }
}

}  // namespace detail

inline bool run_vit_block_cpu_ref(
    const VitRefConfig& cfg,
    const VitBlockWeightsF32& w,
    const float* x_in,              // [n_tokens, H]
    const PatchCoord* coords,       // [n_tokens] (original (row, col) for 2D RoPE)
    size_t n_tokens,
    float* x_out) {                 // [n_tokens, H]
    if (!x_in || !x_out || !coords || n_tokens == 0u) return false;
    const uint32_t H = cfg.hidden_dim;
    const uint32_t I = cfg.intermediate_dim;
    const uint32_t n_heads = cfg.num_heads;
    const uint32_t D = cfg.head_dim;
    if (H == 0u || I == 0u || n_heads == 0u || D == 0u) return false;
    if (n_heads * D != H || (D % 4u) != 0u) return false;

    if (w.attn_norm.size() != H || w.ffn_norm.size() != H ||
        w.wq.size() != static_cast<size_t>(H) * H ||
        w.wk.size() != static_cast<size_t>(H) * H ||
        w.wv.size() != static_cast<size_t>(H) * H ||
        w.wo.size() != static_cast<size_t>(H) * H ||
        w.w1.size() != static_cast<size_t>(I) * H ||
        w.w2.size() != static_cast<size_t>(H) * I ||
        w.w3.size() != static_cast<size_t>(I) * H) {
        return false;
    }

    // 1) Pre-attention RMSNorm + Q, K, V projections + 2D RoPE.
    std::vector<float> q(n_tokens * H, 0.0f);
    std::vector<float> k(n_tokens * H, 0.0f);
    std::vector<float> v(n_tokens * H, 0.0f);
    std::vector<float> norm(H, 0.0f);

    for (size_t t = 0; t < n_tokens; ++t) {
        detail::rmsnorm_vec_f32(x_in + t * H, w.attn_norm.data(), norm.data(), H, cfg.rms_eps);
        float* qt = q.data() + t * H;
        float* kt = k.data() + t * H;
        float* vt = v.data() + t * H;
        detail::matvec_f32(w.wq.data(), norm.data(), qt, H, H);
        detail::matvec_f32(w.wk.data(), norm.data(), kt, H, H);
        detail::matvec_f32(w.wv.data(), norm.data(), vt, H, H);

        for (uint32_t h = 0; h < n_heads; ++h) {
            detail::apply_2d_rope_head_f32(
                qt + h * D, D, coords[t].row, coords[t].col, cfg.rope_theta);
            detail::apply_2d_rope_head_f32(
                kt + h * D, D, coords[t].row, coords[t].col, cfg.rope_theta);
        }
    }

    // 2) Bidirectional multi-head scaled dot-product attention.
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    std::vector<float> attn_ctx(n_tokens * H, 0.0f);
    std::vector<float> scores(n_tokens, 0.0f);

    for (uint32_t h = 0; h < n_heads; ++h) {
        for (size_t t = 0; t < n_tokens; ++t) {
            const float* qth = q.data() + t * H + h * D;
            float max_s = -std::numeric_limits<float>::infinity();
            for (size_t s = 0; s < n_tokens; ++s) {
                const float* ksh = k.data() + s * H + h * D;
                double dot = 0.0;
                for (uint32_t d = 0; d < D; ++d) {
                    dot += static_cast<double>(qth[d]) * static_cast<double>(ksh[d]);
                }
                const float sc = static_cast<float>(dot) * scale;
                scores[s] = sc;
                if (sc > max_s) max_s = sc;
            }
            double denom = 0.0;
            for (size_t s = 0; s < n_tokens; ++s) {
                const float e = std::exp(scores[s] - max_s);
                scores[s] = e;
                denom += static_cast<double>(e);
            }
            const float inv_denom = static_cast<float>(1.0 / denom);
            float* oth = attn_ctx.data() + t * H + h * D;
            for (uint32_t d = 0; d < D; ++d) {
                double acc = 0.0;
                for (size_t s = 0; s < n_tokens; ++s) {
                    acc += static_cast<double>(scores[s] * inv_denom) *
                           static_cast<double>(v[s * H + h * D + d]);
                }
                oth[d] = static_cast<float>(acc);
            }
        }
    }

    // 3) Output projection + residual, then pre-FFN RMSNorm + SwiGLU MLP + residual.
    std::vector<float> proj(H, 0.0f);
    std::vector<float> x_mid(H, 0.0f);
    std::vector<float> gate(I, 0.0f);
    std::vector<float> up(I, 0.0f);
    std::vector<float> ffn_h(I, 0.0f);
    std::vector<float> ffn_out(H, 0.0f);

    for (size_t t = 0; t < n_tokens; ++t) {
        const float* xt = x_in + t * H;
        detail::matvec_f32(w.wo.data(), attn_ctx.data() + t * H, proj.data(), H, H);
        for (uint32_t i = 0; i < H; ++i) {
            x_mid[i] = xt[i] + proj[i];
        }

        detail::rmsnorm_vec_f32(x_mid.data(), w.ffn_norm.data(), norm.data(), H, cfg.rms_eps);
        detail::matvec_f32(w.w1.data(), norm.data(), gate.data(), I, H);
        detail::matvec_f32(w.w3.data(), norm.data(), up.data(), I, H);
        for (uint32_t i = 0; i < I; ++i) {
            ffn_h[i] = detail::silu_f32(gate[i]) * up[i];
        }
        detail::matvec_f32(w.w2.data(), ffn_h.data(), ffn_out.data(), H, I);

        float* yt = x_out + t * H;
        for (uint32_t i = 0; i < H; ++i) {
            const float val = x_mid[i] + ffn_out[i];
            if (!std::isfinite(val)) return false;
            yt[i] = val;
        }
    }
    return true;
}

// Runs optional OpticPak Layer 30->22 anchored re-entry on raw patch tokens,
// then 2x2 spatial patch merger -> pre_mm_projector_norm -> vision_language_adapter
// (w_in -> GELU tanh -> w_out).
inline bool run_patch_merger_projector_cpu_ref(
    const VitRefConfig& cfg,
    const ProjectorWeightsF32& proj,
    const float* raw_patches,                 // [grid_h * grid_w, H]
    uint32_t grid_h,
    uint32_t grid_w,
    std::vector<float>& out_tokens,           // [merged_h * merged_w, adapter_hidden_dim]
    uint32_t& out_merged_h,
    uint32_t& out_merged_w,
    const OpticPakReentryWeights* reentry = nullptr,
    float reentry_alpha = 1.0f) {
    out_tokens.clear();
    out_merged_h = 0;
    out_merged_w = 0;

    const uint32_t H = cfg.hidden_dim;
    const uint32_t M = cfg.spatial_merge_size;
    const uint32_t A = cfg.adapter_hidden_dim;
    const uint32_t merged_in = H * M * M;

    if (!raw_patches || H == 0u || M == 0u || A == 0u) return false;
    if (grid_h == 0u || grid_w == 0u || (grid_h % M) != 0u || (grid_w % M) != 0u) return false;

    if (proj.merging_layer.size() != static_cast<size_t>(H) * merged_in ||
        proj.pre_mm_projector_norm.size() != H ||
        proj.adapter_w_in.size() != static_cast<size_t>(A) * H ||
        proj.adapter_w_out.size() != static_cast<size_t>(A) * A) {
        return false;
    }

    const size_t n_raw = static_cast<size_t>(grid_h) * grid_w;
    std::vector<float> patch_buf(n_raw * H, 0.0f);
    if (reentry && reentry->is_active()) {
        if (reentry->hidden_dim != H) return false;
        if (!apply_anchored_reentry(*reentry, raw_patches, patch_buf.data(), n_raw, reentry_alpha)) {
            return false;
        }
    } else {
        std::memcpy(patch_buf.data(), raw_patches, n_raw * H * sizeof(float));
    }

    out_merged_h = grid_h / M;
    out_merged_w = grid_w / M;
    const size_t n_merged = static_cast<size_t>(out_merged_h) * out_merged_w;
    out_tokens.assign(n_merged * A, 0.0f);

    std::vector<float> concat(merged_in, 0.0f);
    std::vector<float> merged(H, 0.0f);
    std::vector<float> normed(H, 0.0f);
    std::vector<float> hidden(A, 0.0f);

    for (uint32_t mr = 0; mr < out_merged_h; ++mr) {
        for (uint32_t mc = 0; mc < out_merged_w; ++mc) {
            for (uint32_t dy = 0; dy < M; ++dy) {
                for (uint32_t dx = 0; dx < M; ++dx) {
                    const uint32_t r = mr * M + dy;
                    const uint32_t c = mc * M + dx;
                    const size_t src_tok = static_cast<size_t>(r) * grid_w + c;
                    const size_t dst_off = static_cast<size_t>(dy * M + dx) * H;
                    std::memcpy(concat.data() + dst_off,
                                patch_buf.data() + src_tok * H,
                                H * sizeof(float));
                }
            }

            detail::matvec_f32(proj.merging_layer.data(), concat.data(), merged.data(), H, merged_in);
            detail::rmsnorm_vec_f32(
                merged.data(), proj.pre_mm_projector_norm.data(), normed.data(), H, cfg.rms_eps);
            detail::matvec_f32(proj.adapter_w_in.data(), normed.data(), hidden.data(), A, H);
            for (uint32_t i = 0; i < A; ++i) {
                hidden[i] = cfg.gelu_tanh_approx
                                ? detail::gelu_tanh_f32(hidden[i])
                                : detail::gelu_exact_f32(hidden[i]);
            }
            const size_t out_idx = (static_cast<size_t>(mr) * out_merged_w + mc) * A;
            float* dst = out_tokens.data() + out_idx;
            detail::matvec_f32(proj.adapter_w_out.data(), hidden.data(), dst, A, A);
            for (uint32_t i = 0; i < A; ++i) {
                if (!std::isfinite(dst[i])) return false;
            }
        }
    }

    return true;
}

}  // namespace opticpak
}  // namespace nemochonk
}  // namespace hf
