#pragma once

// ============================================================================
// OpticPak 756x756 Rank-64 Anchored Manifold Re-Entry (Layer 30 -> 22)
// Loader, CPU Reference Module & BF16 Layer-Streaming Double-Buffer Planner
//
// Grounded in verified downloaded artifacts under:
//   companion/opticpak_c2b_756/
//     - opticpak_anchored_reentry_ema_bf16.safetensors (528,712 bytes, BF16)
//         __metadata__: format="opticpak_anchored_reentry_v1",
//                       trained_steps="174", ema_decay="0.99"
//         down.weight : BF16 [64, 2048]  (262,144 bytes)
//         mu          : BF16 [2048]      (  4,096 bytes)
//         up.weight   : BF16 [2048, 64]  (262,144 bytes)
//     - vision_mmproj_ema_bf16.safetensors (3,339,268,144 bytes, 276 BF16 tensors)
//         format="nemochonk_vision_mmproj_v1"
//         30 ViT layers x 9 tensors = 270 tensors, 109,060,096 bytes/layer (104.01 MiB)
//         6 non-layer tensors (67,428,352 bytes = 64.30 MiB):
//           vision_encoder.patch_conv.weight         BF16 [2048, 3, 14, 14]
//           vision_encoder.ln_pre.weight             BF16 [2048]
//           patch_merger.merging_layer.weight        BF16 [2048, 8192]
//           pre_mm_projector_norm.weight             BF16 [2048]
//           vision_language_adapter.w_in.weight      BF16 [3072, 2048]
//           vision_language_adapter.w_out.weight     BF16 [3072, 3072]
//         (274 core ViT tensors + 2 vision_language_adapter tensors = 276)
//     - ey_gate/rank64_ey_gate.json
//         source_state: "output of layer 30 (final), raw patches"
//         target_state: "input of 0-indexed layer 22, raw patches"
//
// Transform:
//   z = W_down @ (x - mu)              (W_down: [R, H])
//   y = mu + W_up @ z                  (W_up  : [H, R])
// With optional residual blend alpha in [0, 1]:
//   y = (1 - alpha) * x + alpha * (mu + W_up @ (W_down @ (x - mu)))
//
// Pure C++20 header-only, zero GPU/CUDA dependency (host-safe).
// ============================================================================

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
#include <unordered_map>
#include <vector>

namespace hf {
namespace nemochonk {
namespace opticpak {

// ----------------------------------------------------------------------------
// Verified Architecture & Streaming Constants
// ----------------------------------------------------------------------------
inline constexpr uint32_t kHiddenDim              = 2048u;
inline constexpr uint32_t kRank                   = 64u;
inline constexpr uint32_t kNumVitLayers           = 30u;
inline constexpr uint32_t kReentrySourceLayer     = 30u;  // 1-based / output of final layer 29
inline constexpr uint32_t kReentryTargetLayer     = 22u;  // 0-indexed input of layer 22

inline constexpr uint64_t kVitLayerBytesBf16      = 109060096ULL;  // 104.01 MiB per layer
inline constexpr uint64_t kVitNonLayerBytesBf16   = 67428352ULL;   // 64.30 MiB non-layer
inline constexpr uint64_t kVitCoreTensors         = 274ULL;
inline constexpr uint64_t kVitAdapterTensors      = 2ULL;          // w_in, w_out
inline constexpr uint64_t kVitTotalTensors        = 276ULL;        // 274 + 2

inline constexpr uint32_t kStreamPingPongSlots    = 2u;
inline constexpr uint64_t kStreamPingPongBytes    = kStreamPingPongSlots * kVitLayerBytesBf16;  // 218,120,192 B (208.02 MiB)
inline constexpr uint64_t kStreamVramCapBytes     = 212ULL << 20;  // 212 MiB hard VRAM cap

inline constexpr uint64_t kMaxSafetensorsHeader   = 16ULL << 20;   // 16 MiB sanity limit
inline constexpr std::string_view kExpectedFormat = "opticpak_anchored_reentry_v1";

inline constexpr std::string_view kTensorDown     = "down.weight";
inline constexpr std::string_view kTensorUp       = "up.weight";
inline constexpr std::string_view kTensorMu       = "mu";

// ----------------------------------------------------------------------------
// BF16 <-> FP32 Conversion Helpers (strictly UB-free)
// ----------------------------------------------------------------------------
inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16_rne(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t exp = (u >> 23) & 0xFFu;
    if (exp == 0xFFu) {
        // Preserve Inf/NaN; force quiet bit if payload is non-zero.
        const uint32_t mant = u & 0x007FFFFFu;
        if (mant != 0u) {
            return static_cast<uint16_t>((u >> 16) | 0x0040u);
        }
        return static_cast<uint16_t>(u >> 16);
    }
    // Round-to-nearest-even.
    const uint32_t rounding_bias = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

inline bool bf16_is_finite(uint16_t b) noexcept {
    return (b & 0x7F80u) != 0x7F80u;
}

// ----------------------------------------------------------------------------
// Minimal Strict JSON Parser (only what safetensors headers need)
// ----------------------------------------------------------------------------
namespace detail {

struct JsonTensorEntry {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t offset_begin = 0;
    uint64_t offset_end = 0;
    bool has_dtype = false;
    bool has_shape = false;
    bool has_offsets = false;
};

struct JsonHeader {
    std::unordered_map<std::string, std::string> metadata;
    std::unordered_map<std::string, JsonTensorEntry> tensors;
};

class MiniJsonParser {
public:
    explicit MiniJsonParser(std::string_view src) noexcept : src_(src) {}

    bool parse_header(JsonHeader& out, std::string& err) {
        skip_ws();
        if (!consume('{')) {
            err = "safetensors header must be a JSON object";
            return false;
        }
        skip_ws();
        if (peek('}')) {
            ++pos_;
            skip_ws();
            if (pos_ != src_.size()) {
                err = "trailing bytes after JSON header object";
                return false;
            }
            return true;
        }
        while (true) {
            skip_ws();
            std::string key;
            if (!parse_string(key, err)) return false;
            skip_ws();
            if (!consume(':')) {
                err = "expected ':' after JSON object key";
                return false;
            }
            skip_ws();
            if (key == "__metadata__") {
                if (!parse_metadata_obj(out.metadata, err)) return false;
            } else {
                JsonTensorEntry entry;
                if (!parse_tensor_entry(entry, err)) return false;
                auto [it, inserted] = out.tensors.emplace(std::move(key), std::move(entry));
                if (!inserted) {
                    err = "duplicate tensor key in safetensors header: " + it->first;
                    return false;
                }
            }
            skip_ws();
            if (consume(',')) continue;
            if (consume('}')) break;
            err = "expected ',' or '}' in safetensors header object";
            return false;
        }
        skip_ws();
        if (pos_ != src_.size()) {
            err = "trailing characters after safetensors JSON header";
            return false;
        }
        return true;
    }

private:
    std::string_view src_;
    size_t pos_ = 0;

    void skip_ws() noexcept {
        while (pos_ < src_.size()) {
            const char c = src_[pos_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    bool peek(char c) const noexcept {
        return pos_ < src_.size() && src_[pos_] == c;
    }

    bool consume(char c) noexcept {
        if (peek(c)) {
            ++pos_;
            return true;
        }
        return false;
    }

    bool parse_string(std::string& out, std::string& err) {
        if (!consume('"')) {
            err = "expected '\"' starting JSON string";
            return false;
        }
        out.clear();
        while (pos_ < src_.size()) {
            const char c = src_[pos_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= src_.size()) {
                    err = "unterminated escape sequence in JSON string";
                    return false;
                }
                const char e = src_[pos_++];
                switch (e) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 > src_.size()) {
                            err = "truncated \\uXXXX escape in JSON string";
                            return false;
                        }
                        uint32_t cp = 0;
                        for (int i = 0; i < 4; ++i) {
                            const char h = src_[pos_++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= static_cast<uint32_t>(h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= static_cast<uint32_t>(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= static_cast<uint32_t>(h - 'A' + 10);
                            else {
                                err = "invalid hex digit in \\uXXXX escape";
                                return false;
                            }
                        }
                        if (cp < 0x80u) {
                            out.push_back(static_cast<char>(cp));
                        } else if (cp < 0x800u) {
                            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        } else {
                            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        }
                        break;
                    }
                    default:
                        err = "unsupported escape character in JSON string";
                        return false;
                }
            } else if (static_cast<unsigned char>(c) < 0x20u) {
                err = "unescaped control character in JSON string";
                return false;
            } else {
                out.push_back(c);
            }
        }
        err = "unterminated JSON string";
        return false;
    }

    bool parse_uint64(uint64_t& out, std::string& err) {
        if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') {
            err = "expected unsigned integer in JSON";
            return false;
        }
        uint64_t v = 0;
        const size_t start = pos_;
        while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') {
            const uint64_t d = static_cast<uint64_t>(src_[pos_++] - '0');
            if (v > (std::numeric_limits<uint64_t>::max() - d) / 10ULL) {
                err = "integer overflow in JSON header";
                return false;
            }
            v = v * 10ULL + d;
        }
        if (pos_ == start) {
            err = "empty integer in JSON header";
            return false;
        }
        out = v;
        return true;
    }

    bool parse_metadata_obj(std::unordered_map<std::string, std::string>& meta, std::string& err) {
        if (!consume('{')) {
            err = "__metadata__ must be a JSON object";
            return false;
        }
        skip_ws();
        if (consume('}')) return true;
        while (true) {
            skip_ws();
            std::string k, v;
            if (!parse_string(k, err)) return false;
            skip_ws();
            if (!consume(':')) {
                err = "expected ':' in __metadata__";
                return false;
            }
            skip_ws();
            if (!parse_string(v, err)) return false;
            meta[std::move(k)] = std::move(v);
            skip_ws();
            if (consume(',')) continue;
            if (consume('}')) return true;
            err = "expected ',' or '}' in __metadata__";
            return false;
        }
    }

    bool parse_tensor_entry(JsonTensorEntry& entry, std::string& err) {
        if (!consume('{')) {
            err = "tensor entry must be a JSON object";
            return false;
        }
        skip_ws();
        if (consume('}')) {
            err = "empty tensor entry in safetensors header";
            return false;
        }
        while (true) {
            skip_ws();
            std::string field;
            if (!parse_string(field, err)) return false;
            skip_ws();
            if (!consume(':')) {
                err = "expected ':' after tensor field name";
                return false;
            }
            skip_ws();
            if (field == "dtype") {
                if (!parse_string(entry.dtype, err)) return false;
                entry.has_dtype = true;
            } else if (field == "shape") {
                if (!consume('[')) {
                    err = "tensor shape must be a JSON array";
                    return false;
                }
                skip_ws();
                if (!consume(']')) {
                    while (true) {
                        skip_ws();
                        uint64_t dim = 0;
                        if (!parse_uint64(dim, err)) return false;
                        if (dim > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                            err = "tensor dimension exceeds int64 max";
                            return false;
                        }
                        entry.shape.push_back(static_cast<int64_t>(dim));
                        skip_ws();
                        if (consume(',')) continue;
                        if (consume(']')) break;
                        err = "expected ',' or ']' in tensor shape array";
                        return false;
                    }
                }
                entry.has_shape = true;
            } else if (field == "data_offsets") {
                if (!consume('[')) {
                    err = "tensor data_offsets must be a JSON array";
                    return false;
                }
                skip_ws();
                uint64_t b = 0, e = 0;
                if (!parse_uint64(b, err)) return false;
                skip_ws();
                if (!consume(',')) {
                    err = "expected ',' in data_offsets";
                    return false;
                }
                skip_ws();
                if (!parse_uint64(e, err)) return false;
                skip_ws();
                if (!consume(']')) {
                    err = "expected ']' closing data_offsets";
                    return false;
                }
                entry.offset_begin = b;
                entry.offset_end = e;
                entry.has_offsets = true;
            } else {
                err = "unknown tensor entry field: " + field;
                return false;
            }
            skip_ws();
            if (consume(',')) continue;
            if (consume('}')) return true;
            err = "expected ',' or '}' in tensor entry";
            return false;
        }
    }
};

}  // namespace detail

// ----------------------------------------------------------------------------
// Re-Entry Weights (Dormant by default: 0-overhead when loaded == false)
// ----------------------------------------------------------------------------
struct OpticPakReentryWeights {
    bool loaded = false;
    uint32_t hidden_dim = kHiddenDim;
    uint32_t rank = kRank;
    uint32_t source_layer = kReentrySourceLayer;
    uint32_t target_layer = kReentryTargetLayer;
    uint64_t trained_steps = 0;
    double ema_decay = 0.0;
    std::string format;
    std::string source_path;

    // GPU-ready contiguous BF16 buffers:
    std::vector<uint16_t> down_bf16;  // [rank, hidden_dim] row-major
    std::vector<uint16_t> up_bf16;    // [hidden_dim, rank] row-major
    std::vector<uint16_t> mu_bf16;    // [hidden_dim]

    // Host FP32 materialized buffers (for CPU reference & parity checks):
    std::vector<float> down_f32;      // [rank, hidden_dim] row-major
    std::vector<float> up_f32;        // [hidden_dim, rank] row-major
    std::vector<float> mu_f32;        // [hidden_dim]

    bool is_active() const noexcept { return loaded; }

    size_t payload_bytes_bf16() const noexcept {
        return (down_bf16.size() + up_bf16.size() + mu_bf16.size()) * sizeof(uint16_t);
    }

    void clear() noexcept {
        loaded = false;
        hidden_dim = kHiddenDim;
        rank = kRank;
        source_layer = kReentrySourceLayer;
        target_layer = kReentryTargetLayer;
        trained_steps = 0;
        ema_decay = 0.0;
        format.clear();
        source_path.clear();
        down_bf16.clear();
        up_bf16.clear();
        mu_bf16.clear();
        down_f32.clear();
        up_f32.clear();
        mu_f32.clear();
    }
};

struct LoadOptions {
    uint32_t expected_hidden_dim = kHiddenDim;  // 0 = allow any positive H matching all tensors
    uint32_t expected_rank = kRank;             // 0 = allow any positive R matching all tensors
    bool strict_exact_keys = true;
    bool require_format_tag = true;
};

struct LoadResult {
    bool ok = false;
    std::string error;
};

// ----------------------------------------------------------------------------
// Fail-Closed Safetensors Loader (memory buffer & file path entry points)
// ----------------------------------------------------------------------------
inline LoadResult load_reentry_from_bytes(
    const uint8_t* data,
    size_t size,
    OpticPakReentryWeights& out,
    const LoadOptions& opts = {},
    std::string_view source_label = "<memory>") {
    out.clear();
    LoadResult res;

    if (!data || size < 8u) {
        res.error = "safetensors buffer too small (< 8 bytes)";
        return res;
    }

    uint64_t header_len = 0;
    std::memcpy(&header_len, data, sizeof(header_len));
    if (header_len == 0u || header_len > kMaxSafetensorsHeader) {
        res.error = "invalid safetensors header length";
        return res;
    }
    if (header_len > size - 8u) {
        res.error = "truncated safetensors header";
        return res;
    }

    const char* header_ptr = reinterpret_cast<const char*>(data + 8u);
    const size_t payload_offset = 8u + static_cast<size_t>(header_len);
    const size_t payload_size = size - payload_offset;

    detail::JsonHeader hdr;
    detail::MiniJsonParser parser(std::string_view(header_ptr, static_cast<size_t>(header_len)));
    if (!parser.parse_header(hdr, res.error)) {
        return res;
    }

    // Format tag check.
    auto fmt_it = hdr.metadata.find("format");
    if (fmt_it != hdr.metadata.end()) {
        if (fmt_it->second != kExpectedFormat) {
            res.error = "unexpected format metadata: '" + fmt_it->second +
                        "' (expected '" + std::string(kExpectedFormat) + "')";
            return res;
        }
    } else if (opts.require_format_tag) {
        res.error = "missing required __metadata__.format tag";
        return res;
    }

    // Exact key set check.
    if (opts.strict_exact_keys && hdr.tensors.size() != 3u) {
        res.error = "expected exactly 3 tensors (down.weight, up.weight, mu), got " +
                    std::to_string(hdr.tensors.size());
        return res;
    }

    auto find_tensor = [&](std::string_view name) -> const detail::JsonTensorEntry* {
        auto it = hdr.tensors.find(std::string(name));
        return (it == hdr.tensors.end()) ? nullptr : &it->second;
    };

    const auto* t_down = find_tensor(kTensorDown);
    const auto* t_up   = find_tensor(kTensorUp);
    const auto* t_mu   = find_tensor(kTensorMu);
    if (!t_down || !t_up || !t_mu) {
        res.error = "missing required tensor(s): need down.weight, up.weight, mu";
        return res;
    }

    // Strict dtype + metadata presence checks.
    const std::array<std::pair<std::string_view, const detail::JsonTensorEntry*>, 3> items = {{
        {kTensorDown, t_down},
        {kTensorUp, t_up},
        {kTensorMu, t_mu},
    }};
    for (const auto& [name, t] : items) {
        if (!t->has_dtype || !t->has_shape || !t->has_offsets) {
            res.error = "tensor '" + std::string(name) + "' missing dtype/shape/data_offsets";
            return res;
        }
        if (t->dtype != "BF16") {
            res.error = "tensor '" + std::string(name) + "' has dtype '" + t->dtype +
                        "' (expected 'BF16')";
            return res;
        }
    }

    // Strict shape checks.
    if (t_down->shape.size() != 2u || t_up->shape.size() != 2u || t_mu->shape.size() != 1u) {
        res.error = "invalid tensor rank (expected down 2D, up 2D, mu 1D)";
        return res;
    }
    const int64_t down_r = t_down->shape[0];
    const int64_t down_h = t_down->shape[1];
    const int64_t up_h   = t_up->shape[0];
    const int64_t up_r   = t_up->shape[1];
    const int64_t mu_h   = t_mu->shape[0];
    if (down_r <= 0 || down_h <= 0 || up_h != down_h || up_r != down_r || mu_h != down_h) {
        res.error = "inconsistent tensor shapes across down.weight, up.weight, mu";
        return res;
    }
    if (down_r > std::numeric_limits<uint32_t>::max() ||
        down_h > std::numeric_limits<uint32_t>::max()) {
        res.error = "tensor dimension exceeds uint32 max";
        return res;
    }
    const uint32_t rank = static_cast<uint32_t>(down_r);
    const uint32_t hidden = static_cast<uint32_t>(down_h);
    if (opts.expected_rank != 0u && rank != opts.expected_rank) {
        res.error = "rank mismatch: got " + std::to_string(rank) +
                    ", expected " + std::to_string(opts.expected_rank);
        return res;
    }
    if (opts.expected_hidden_dim != 0u && hidden != opts.expected_hidden_dim) {
        res.error = "hidden_dim mismatch: got " + std::to_string(hidden) +
                    ", expected " + std::to_string(opts.expected_hidden_dim);
        return res;
    }

    // Strict offset bounds, exact byte size, and non-overlap checks.
    const uint64_t expected_mat_elems = static_cast<uint64_t>(rank) * static_cast<uint64_t>(hidden);
    const uint64_t expected_mat_bytes = expected_mat_elems * sizeof(uint16_t);
    const uint64_t expected_mu_bytes  = static_cast<uint64_t>(hidden) * sizeof(uint16_t);

    auto check_offsets = [&](std::string_view name, const detail::JsonTensorEntry* t,
                             uint64_t expected_bytes) -> bool {
        if (t->offset_end < t->offset_begin) {
            res.error = "inverted data_offsets for '" + std::string(name) + "'";
            return false;
        }
        if (t->offset_end > payload_size) {
            res.error = "data_offsets out of bounds for '" + std::string(name) + "'";
            return false;
        }
        if (t->offset_end - t->offset_begin != expected_bytes) {
            res.error = "byte length mismatch for '" + std::string(name) + "'";
            return false;
        }
        return true;
    };

    if (!check_offsets(kTensorDown, t_down, expected_mat_bytes) ||
        !check_offsets(kTensorUp, t_up, expected_mat_bytes) ||
        !check_offsets(kTensorMu, t_mu, expected_mu_bytes)) {
        return res;
    }

    struct Range { uint64_t b, e; };
    std::array<Range, 3> ranges = {{
        {t_down->offset_begin, t_down->offset_end},
        {t_up->offset_begin, t_up->offset_end},
        {t_mu->offset_begin, t_mu->offset_end},
    }};
    std::sort(ranges.begin(), ranges.end(), [](const Range& a, const Range& b) {
        return a.b < b.b;
    });
    if (ranges[0].e > ranges[1].b || ranges[1].e > ranges[2].b) {
        res.error = "overlapping tensor data_offsets in safetensors file";
        return res;
    }

    // Load & validate every BF16 element for NaN/Inf (fail-closed!).
    auto load_bf16_checked = [&](std::string_view name, const detail::JsonTensorEntry* t,
                                 size_t count,
                                 std::vector<uint16_t>& dst_bf16,
                                 std::vector<float>& dst_f32) -> bool {
        dst_bf16.resize(count);
        dst_f32.resize(count);
        const uint8_t* src = data + payload_offset + static_cast<size_t>(t->offset_begin);
        std::memcpy(dst_bf16.data(), src, count * sizeof(uint16_t));
        for (size_t i = 0; i < count; ++i) {
            const uint16_t b = dst_bf16[i];
            if (!bf16_is_finite(b)) {
                res.error = "non-finite BF16 value (NaN/Inf) in tensor '" + std::string(name) +
                            "' at element " + std::to_string(i);
                return false;
            }
            dst_f32[i] = bf16_to_f32(b);
        }
        return true;
    };

    OpticPakReentryWeights tmp;
    tmp.hidden_dim = hidden;
    tmp.rank = rank;
    tmp.source_layer = kReentrySourceLayer;
    tmp.target_layer = kReentryTargetLayer;
    tmp.format = (fmt_it != hdr.metadata.end()) ? fmt_it->second : "";
    tmp.source_path = std::string(source_label);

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

    if (!load_bf16_checked(kTensorDown, t_down, static_cast<size_t>(expected_mat_elems),
                           tmp.down_bf16, tmp.down_f32) ||
        !load_bf16_checked(kTensorUp, t_up, static_cast<size_t>(expected_mat_elems),
                           tmp.up_bf16, tmp.up_f32) ||
        !load_bf16_checked(kTensorMu, t_mu, static_cast<size_t>(hidden),
                           tmp.mu_bf16, tmp.mu_f32)) {
        out.clear();
        return res;
    }

    tmp.loaded = true;
    out = std::move(tmp);
    res.ok = true;
    return res;
}

inline LoadResult load_reentry_safetensors(
    const std::string& path,
    OpticPakReentryWeights& out,
    const LoadOptions& opts = {}) {
    out.clear();
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) {
        return {false, "failed to open safetensors file: " + path};
    }
    const std::streampos end_pos = f.tellg();
    if (end_pos <= 0) {
        return {false, "empty or unreadable safetensors file: " + path};
    }
    const size_t file_size = static_cast<size_t>(end_pos);
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(file_size);
    if (!f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(file_size))) {
        return {false, "failed to read safetensors file: " + path};
    }
    return load_reentry_from_bytes(buf.data(), buf.size(), out, opts, path);
}

// ----------------------------------------------------------------------------
// CPU FP32 Rank-64 Anchored Manifold Re-Entry Forward Transform
//   z = W_down @ (x - mu)
//   h = mu + W_up @ z
//   y = (1 - alpha) * x + alpha * h
// Dormant fast path: when !w.loaded or alpha == 0, copies only if x != y.
// ----------------------------------------------------------------------------
inline bool apply_anchored_reentry(
    const OpticPakReentryWeights& w,
    const float* x,
    float* y,
    size_t n_tokens,
    float alpha = 1.0f) noexcept {
    if (!x || !y) return false;
    if (n_tokens == 0u) return true;

    const size_t H = static_cast<size_t>(w.hidden_dim);
    if (!w.loaded || alpha == 0.0f) {
        if (x != y) {
            std::memcpy(y, x, n_tokens * H * sizeof(float));
        }
        return true;
    }
    if (!std::isfinite(alpha)) return false;

    const size_t R = static_cast<size_t>(w.rank);
    if (w.down_f32.size() != R * H || w.up_f32.size() != H * R || w.mu_f32.size() != H) {
        return false;
    }

    std::vector<float> z(R, 0.0f);
    std::vector<float> x_in(H, 0.0f);  // safe for x == y aliasing

    for (size_t t = 0; t < n_tokens; ++t) {
        const float* xt = x + t * H;
        float* yt = y + t * H;
        std::memcpy(x_in.data(), xt, H * sizeof(float));

        for (size_t j = 0; j < H; ++j) {
            if (!std::isfinite(x_in[j])) return false;
        }

        // z[r] = sum_j down[r, j] * (x[j] - mu[j])
        for (size_t r = 0; r < R; ++r) {
            const float* dr = w.down_f32.data() + r * H;
            double acc = 0.0;
            for (size_t j = 0; j < H; ++j) {
                acc += static_cast<double>(dr[j]) *
                       (static_cast<double>(x_in[j]) - static_cast<double>(w.mu_f32[j]));
            }
            z[r] = static_cast<float>(acc);
        }

        // h[i] = mu[i] + sum_r up[i, r] * z[r]
        const double one_m_a = 1.0 - static_cast<double>(alpha);
        const double a = static_cast<double>(alpha);
        for (size_t i = 0; i < H; ++i) {
            const float* ui = w.up_f32.data() + i * R;
            double acc = static_cast<double>(w.mu_f32[i]);
            for (size_t r = 0; r < R; ++r) {
                acc += static_cast<double>(ui[r]) * static_cast<double>(z[r]);
            }
            const double val = (alpha == 1.0f) ? acc : (one_m_a * static_cast<double>(x_in[i]) + a * acc);
            const float out_v = static_cast<float>(val);
            if (!std::isfinite(out_v)) return false;
            yt[i] = out_v;
        }
    }
    return true;
}

// Explicit dense reference M = W_up @ W_down in [H, H] row-major for parity checks.
inline bool build_dense_matrix(
    const OpticPakReentryWeights& w,
    std::vector<float>& m_out) noexcept {
    if (!w.loaded) return false;
    const size_t H = static_cast<size_t>(w.hidden_dim);
    const size_t R = static_cast<size_t>(w.rank);
    m_out.assign(H * H, 0.0f);
    for (size_t i = 0; i < H; ++i) {
        const float* ui = w.up_f32.data() + i * R;
        float* mi = m_out.data() + i * H;
        for (size_t j = 0; j < H; ++j) {
            double acc = 0.0;
            for (size_t r = 0; r < R; ++r) {
                acc += static_cast<double>(ui[r]) * static_cast<double>(w.down_f32[r * H + j]);
            }
            mi[j] = static_cast<float>(acc);
        }
    }
    return true;
}

inline bool apply_dense_reference(
    const OpticPakReentryWeights& w,
    const float* x,
    float* y,
    size_t n_tokens) noexcept {
    if (!w.loaded || !x || !y) return false;
    std::vector<float> M;
    if (!build_dense_matrix(w, M)) return false;
    const size_t H = static_cast<size_t>(w.hidden_dim);
    std::vector<float> x_in(H, 0.0f);
    for (size_t t = 0; t < n_tokens; ++t) {
        std::memcpy(x_in.data(), x + t * H, H * sizeof(float));
        float* yt = y + t * H;
        for (size_t i = 0; i < H; ++i) {
            const float* mi = M.data() + i * H;
            double acc = static_cast<double>(w.mu_f32[i]);
            for (size_t j = 0; j < H; ++j) {
                acc += static_cast<double>(mi[j]) *
                       (static_cast<double>(x_in[j]) - static_cast<double>(w.mu_f32[j]));
            }
            const float out_v = static_cast<float>(acc);
            if (!std::isfinite(out_v)) return false;
            yt[i] = out_v;
        }
    }
    return true;
}

// ----------------------------------------------------------------------------
// BF16 Layer-Streaming Double-Buffer Planner (OpticPakStreamPlan)
//
// Models 2-slot ping-pong staging from pinned host RAM into GPU VRAM for the
// 30-layer ViT (104.01 MiB/layer -> 208.02 MiB double buffer <= 212 MiB cap).
// ----------------------------------------------------------------------------
struct StreamSlotEvent {
    uint32_t layer_idx = 0;
    uint32_t slot = 0;
    uint32_t prefetch_layer = 0;
    bool has_prefetch = false;
    bool apply_reentry_after = false;
    uint64_t layer_bytes = 0;
};

struct OpticPakStreamPlan {
    uint32_t num_layers = kNumVitLayers;
    uint32_t num_slots = kStreamPingPongSlots;
    uint32_t source_layer = kReentrySourceLayer;
    uint32_t target_layer = kReentryTargetLayer;
    uint64_t layer_bytes = kVitLayerBytesBf16;
    uint64_t slot_buffer_bytes = kStreamPingPongBytes;
    uint64_t vram_cap_bytes = kStreamVramCapBytes;
    uint64_t peak_vram_bytes = kStreamPingPongBytes;
    bool enable_reentry = false;
    bool within_vram_cap = true;
    std::vector<StreamSlotEvent> schedule;
};

inline OpticPakStreamPlan build_stream_plan(
    uint32_t num_layers = kNumVitLayers,
    uint64_t layer_bytes = kVitLayerBytesBf16,
    uint32_t num_slots = kStreamPingPongSlots,
    uint64_t vram_cap_bytes = kStreamVramCapBytes,
    bool enable_reentry = false,
    uint32_t reentry_target_layer = kReentryTargetLayer) {
    OpticPakStreamPlan plan;
    plan.num_layers = num_layers;
    plan.num_slots = num_slots;
    plan.source_layer = num_layers;
    plan.target_layer = reentry_target_layer;
    plan.layer_bytes = layer_bytes;
    plan.vram_cap_bytes = vram_cap_bytes;
    plan.enable_reentry = enable_reentry;

    if (num_slots == 0u || num_layers == 0u ||
        layer_bytes > std::numeric_limits<uint64_t>::max() / num_slots) {
        plan.slot_buffer_bytes = std::numeric_limits<uint64_t>::max();
        plan.peak_vram_bytes = plan.slot_buffer_bytes;
        plan.within_vram_cap = false;
        return plan;
    }

    plan.slot_buffer_bytes = static_cast<uint64_t>(num_slots) * layer_bytes;
    plan.peak_vram_bytes = plan.slot_buffer_bytes;
    plan.within_vram_cap = (plan.slot_buffer_bytes <= vram_cap_bytes);

    plan.schedule.reserve(num_layers);
    for (uint32_t i = 0; i < num_layers; ++i) {
        StreamSlotEvent ev;
        ev.layer_idx = i;
        ev.slot = i % num_slots;
        ev.layer_bytes = layer_bytes;
        if (i + 1u < num_layers && num_slots >= 2u) {
            ev.has_prefetch = true;
            ev.prefetch_layer = i + 1u;
        }
        if (enable_reentry && i + 1u == num_layers) {
            ev.apply_reentry_after = true;
        }
        plan.schedule.push_back(ev);
    }
    return plan;
}

inline bool is_valid_mmproj_tensor_count(uint64_t count) noexcept {
    // Accepts either core ViT (274) or spliced ViT + vision_language_adapter (276).
    return count == kVitCoreTensors || count == kVitTotalTensors;
}

}  // namespace opticpak
}  // namespace nemochonk
}  // namespace hf
