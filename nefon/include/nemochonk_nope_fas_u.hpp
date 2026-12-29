#pragma once
// ============================================================================
// Wave-83 Track 6 (Modell WP#18 Gem M18-2): NoPE-FAS-KV 4 KiB u_l Vector Store
//
// Standalone, zero-dependency C++20 header providing:
//   - NopeFasUStore: fail-closed safetensors loader for NoPE-DSA layer direction
//     vectors emitted by scripts/export_nope_fas_u_v75s.py
//     (nope_fas_u_v75s.safetensors):
//       * u_attn_*_bf16    : [8, 256] BF16 = exact 4,096 B (1x 4 KiB page)
//       * u_attn_*_fp32    : [8, 256] FP32 = 8,192 B
//       * u_indexer_*_bf16 : [8, 128] BF16 = exact 2,048 B (optional)
//       * u_indexer_*_fp32 : [8, 128] FP32 = 4,096 B (optional)
//       * layer_indices    : [8] int32 (optional, e.g. [3,7,12,17,22,27,32,36])
//       * nefon_sublayer_indices : [8] int32 (optional, e.g. [5,12,21,30,39,48,57,64])
//     Also accepts minimal standalone single-tensor [num_dsa_layers, 256]
//     BF16 or FP32 safetensors files.
//   - Normalizes every loaded attention u_l vector to exact unit L2 norm in FP32
//     and packs an aligned 4 KiB BF16 page (for direct GPU constant/page upload).
//   - Pure-C++ dot-product affinity & 4-way Priority-CLOCK victim-selection
//     helpers designed for zero-conflict integration with mFlashKV-GPU
//     (nefon/include/nemochonk_mflashkv_gpu.cuh) in Track 3 / Wave 84.
//
// No CUDA/HIP/JSON/external dependencies; 0 B permanent GPU VRAM.
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace hf {
namespace nemochonk {
namespace nope_fas {

// ----------------------------------------------------------------------------
// Contract constants (aligned with export_nope_fas_u_v75s.py & mflashkv_gpu)
// ----------------------------------------------------------------------------
inline constexpr uint32_t kDefaultDsaLayers       = 8u;
inline constexpr uint32_t kMaxDsaLayers           = 16u;
inline constexpr uint32_t kAttnHeadDim            = 256u;
inline constexpr uint32_t kIndexerHeadDim         = 128u;
inline constexpr uint32_t kPriorityClockWays      = 4u;
inline constexpr uint64_t kContractBf16Bytes      =
    static_cast<uint64_t>(kDefaultDsaLayers) * kAttnHeadDim * sizeof(uint16_t);
inline constexpr uint64_t kIndexerContractBf16Bytes =
    static_cast<uint64_t>(kDefaultDsaLayers) * kIndexerHeadDim * sizeof(uint16_t);
inline constexpr uint64_t kMaxSafetensorsBytes    = 16ULL << 20;  // 16 MiB cap (real file ~70 KiB)
inline constexpr uint64_t kMaxHeaderBytes         = 1ULL << 20;   // 1 MiB header cap

static_assert(kContractBf16Bytes == 4096ULL,
              "8 NoPE-DSA layers x 256 BF16 must fit exactly in 4,096 B (1x 4 KiB page)");
static_assert(kIndexerContractBf16Bytes == 2048ULL,
              "8 NoPE-DSA layers x 128 BF16 indexer u_l must equal 2,048 B");

// Bit-layout constants mirroring mflashkv_gpu::meta encoding (decoupled header).
inline constexpr uint32_t kMetaRefBit     = 0x00000001u;
inline constexpr uint32_t kMetaStepShift  = 1u;
inline constexpr uint32_t kMetaStepMask   = 0x000001FFu;
inline constexpr uint32_t kMetaEpochShift = 10u;
inline constexpr uint32_t kMetaEpochMask  = 0x003FFFFFu;

// ----------------------------------------------------------------------------
// Portable BF16 / FP32 bit helpers (strict IEEE RNE, zero UB)
// ----------------------------------------------------------------------------
inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16_rne(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return 0x7FC0u;  // canonical quiet NaN
    }
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x00007FFFu + lsb) >> 16);
}

inline uint32_t pack_meta(uint32_t epoch, uint32_t step_stamp, uint32_t ref_bit) noexcept {
    return ((epoch & kMetaEpochMask) << kMetaEpochShift)
         | ((step_stamp & kMetaStepMask) << kMetaStepShift)
         | (ref_bit & kMetaRefBit);
}

inline uint32_t meta_epoch(uint32_t m) noexcept { return (m >> kMetaEpochShift) & kMetaEpochMask; }
inline uint32_t meta_step(uint32_t m) noexcept  { return (m >> kMetaStepShift) & kMetaStepMask; }
inline uint32_t meta_ref(uint32_t m) noexcept   { return m & kMetaRefBit; }

// ----------------------------------------------------------------------------
// Minimal strict safetensors JSON header parser (zero external deps)
// ----------------------------------------------------------------------------
namespace detail {

enum class StDtype : uint8_t {
    Unknown = 0,
    BF16    = 1,
    F32     = 2,
    I32     = 3,
    F16     = 4,
};

struct StTensorInfo {
    std::string name;
    StDtype dtype = StDtype::Unknown;
    std::vector<uint64_t> shape;
    uint64_t data_begin = 0;  // relative to start of payload
    uint64_t data_end = 0;
};

struct StMiniJson {
    const char* p = nullptr;
    const char* end = nullptr;

    void skip_ws() noexcept {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p;
    }

    bool consume(char c) noexcept {
        skip_ws();
        if (p < end && *p == c) {
            ++p;
            return true;
        }
        return false;
    }

    bool parse_hex4(uint32_t& out) noexcept {
        if (end - p < 4) return false;
        out = 0u;
        for (int i = 0; i < 4; ++i) {
            const char ch = *p++;
            uint32_t d = 0u;
            if (ch >= '0' && ch <= '9') d = static_cast<uint32_t>(ch - '0');
            else if (ch >= 'a' && ch <= 'f') d = static_cast<uint32_t>(10 + (ch - 'a'));
            else if (ch >= 'A' && ch <= 'F') d = static_cast<uint32_t>(10 + (ch - 'A'));
            else return false;
            out = (out << 4) | d;
        }
        return true;
    }

    bool parse_string(std::string& out) {
        out.clear();
        skip_ws();
        if (p >= end || *p != '"') return false;
        ++p;
        while (p < end) {
            const unsigned char c = static_cast<unsigned char>(*p++);
            if (c == '"') return true;
            if (c == '\\') {
                if (p >= end) return false;
                const char esc = *p++;
                switch (esc) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0u;
                        if (!parse_hex4(cp)) return false;
                        if (cp < 0x80u) out.push_back(static_cast<char>(cp));
                        else out.push_back('?');
                        break;
                    }
                    default: return false;
                }
            } else if (c < 0x20u) {
                return false;
            } else {
                out.push_back(static_cast<char>(c));
            }
        }
        return false;
    }

    bool parse_u64(uint64_t& out) noexcept {
        skip_ws();
        if (p >= end || *p < '0' || *p > '9') return false;
        uint64_t v = 0ULL;
        const char* start = p;
        while (p < end && *p >= '0' && *p <= '9') {
            const uint64_t digit = static_cast<uint64_t>(*p - '0');
            if (v > (std::numeric_limits<uint64_t>::max() - digit) / 10ULL) return false;
            v = v * 10ULL + digit;
            ++p;
        }
        if (p == start) return false;
        out = v;
        return true;
    }

    bool skip_value(int depth = 0) {
        if (depth > 32) return false;
        skip_ws();
        if (p >= end) return false;
        const char c = *p;
        if (c == '"') {
            std::string tmp;
            return parse_string(tmp);
        }
        if (c == '{') {
            ++p;
            if (consume('}')) return true;
            while (true) {
                std::string k;
                if (!parse_string(k) || !consume(':') || !skip_value(depth + 1)) return false;
                if (consume('}')) return true;
                if (!consume(',')) return false;
            }
        }
        if (c == '[') {
            ++p;
            if (consume(']')) return true;
            while (true) {
                if (!skip_value(depth + 1)) return false;
                if (consume(']')) return true;
                if (!consume(',')) return false;
            }
        }
        if (c == 't' && end - p >= 4 && std::memcmp(p, "true", 4) == 0) { p += 4; return true; }
        if (c == 'f' && end - p >= 5 && std::memcmp(p, "false", 5) == 0) { p += 5; return true; }
        if (c == 'n' && end - p >= 4 && std::memcmp(p, "null", 4) == 0) { p += 4; return true; }
        if (c == '-' || (c >= '0' && c <= '9')) {
            if (*p == '-') ++p;
            if (p >= end || *p < '0' || *p > '9') return false;
            while (p < end && *p >= '0' && *p <= '9') ++p;
            if (p < end && *p == '.') {
                ++p;
                if (p >= end || *p < '0' || *p > '9') return false;
                while (p < end && *p >= '0' && *p <= '9') ++p;
            }
            if (p < end && (*p == 'e' || *p == 'E')) {
                ++p;
                if (p < end && (*p == '+' || *p == '-')) ++p;
                if (p >= end || *p < '0' || *p > '9') return false;
                while (p < end && *p >= '0' && *p <= '9') ++p;
            }
            return true;
        }
        return false;
    }
};

inline StDtype parse_st_dtype(std::string_view s) noexcept {
    if (s == "BF16") return StDtype::BF16;
    if (s == "F32")  return StDtype::F32;
    if (s == "I32")  return StDtype::I32;
    if (s == "F16")  return StDtype::F16;
    return StDtype::Unknown;
}

inline size_t st_dtype_bytes(StDtype d) noexcept {
    switch (d) {
        case StDtype::BF16: return 2u;
        case StDtype::F16:  return 2u;
        case StDtype::F32:  return 4u;
        case StDtype::I32:  return 4u;
        default:            return 0u;
    }
}

inline bool parse_safetensors_header(
    const uint8_t* data,
    size_t size,
    uint64_t& out_payload_off,
    std::vector<StTensorInfo>& out_tensors,
    std::string& err) {
    out_tensors.clear();
    out_payload_off = 0ULL;
    if (!data || size < 10u) {
        err = "NopeFasUStore: safetensors buffer too small";
        return false;
    }
    if (size > kMaxSafetensorsBytes) {
        err = "NopeFasUStore: safetensors file exceeds 16 MiB safety limit";
        return false;
    }
    uint64_t hdr_len = 0ULL;
    std::memcpy(&hdr_len, data, sizeof(uint64_t));
    // Safetensors header length is strictly little-endian uint64.
    if (hdr_len == 0ULL || hdr_len > kMaxHeaderBytes || hdr_len > static_cast<uint64_t>(size) - 8ULL) {
        err = "NopeFasUStore: invalid safetensors header length";
        return false;
    }
    const uint64_t payload_off = 8ULL + hdr_len;
    const uint64_t payload_size = static_cast<uint64_t>(size) - payload_off;

    StMiniJson js{
        reinterpret_cast<const char*>(data + 8u),
        reinterpret_cast<const char*>(data + 8u + hdr_len)
    };
    if (!js.consume('{')) {
        err = "NopeFasUStore: safetensors header must be a JSON object";
        return false;
    }
    if (!js.consume('}')) {
        while (true) {
            std::string key;
            if (!js.parse_string(key) || !js.consume(':')) {
                err = "NopeFasUStore: malformed JSON key in safetensors header";
                return false;
            }
            if (key == "__metadata__") {
                if (!js.skip_value(1)) {
                    err = "NopeFasUStore: malformed __metadata__ in safetensors header";
                    return false;
                }
            } else {
                if (!js.consume('{')) {
                    err = "NopeFasUStore: tensor entry must be a JSON object: " + key;
                    return false;
                }
                StTensorInfo info;
                info.name = key;
                bool has_dtype = false, has_shape = false, has_offsets = false;
                if (!js.consume('}')) {
                    while (true) {
                        std::string fk;
                        if (!js.parse_string(fk) || !js.consume(':')) {
                            err = "NopeFasUStore: malformed field in tensor entry: " + key;
                            return false;
                        }
                        if (fk == "dtype") {
                            std::string ds;
                            if (!js.parse_string(ds)) {
                                err = "NopeFasUStore: invalid dtype field for tensor: " + key;
                                return false;
                            }
                            info.dtype = parse_st_dtype(ds);
                            has_dtype = true;
                        } else if (fk == "shape") {
                            if (!js.consume('[')) {
                                err = "NopeFasUStore: invalid shape array for tensor: " + key;
                                return false;
                            }
                            if (!js.consume(']')) {
                                while (true) {
                                    uint64_t dim = 0ULL;
                                    if (!js.parse_u64(dim)) {
                                        err = "NopeFasUStore: invalid shape dim for tensor: " + key;
                                        return false;
                                    }
                                    info.shape.push_back(dim);
                                    if (js.consume(']')) break;
                                    if (!js.consume(',')) {
                                        err = "NopeFasUStore: expected ',' or ']' in shape for: " + key;
                                        return false;
                                    }
                                }
                            }
                            has_shape = true;
                        } else if (fk == "data_offsets") {
                            uint64_t b = 0ULL, e = 0ULL;
                            if (!js.consume('[') || !js.parse_u64(b) || !js.consume(',') ||
                                !js.parse_u64(e) || !js.consume(']')) {
                                err = "NopeFasUStore: invalid data_offsets for tensor: " + key;
                                return false;
                            }
                            info.data_begin = b;
                            info.data_end = e;
                            has_offsets = true;
                        } else {
                            if (!js.skip_value(2)) {
                                err = "NopeFasUStore: malformed extra field in tensor: " + key;
                                return false;
                            }
                        }
                        if (js.consume('}')) break;
                        if (!js.consume(',')) {
                            err = "NopeFasUStore: expected ',' or '}' in tensor entry: " + key;
                            return false;
                        }
                    }
                }
                if (!has_dtype || !has_shape || !has_offsets || info.data_end < info.data_begin ||
                    info.data_end > payload_size) {
                    err = "NopeFasUStore: incomplete or out-of-bounds tensor entry: " + key;
                    return false;
                }
                out_tensors.push_back(std::move(info));
            }
            if (js.consume('}')) break;
            if (!js.consume(',')) {
                err = "NopeFasUStore: expected ',' or '}' in safetensors header";
                return false;
            }
        }
    }
    js.skip_ws();
    if (js.p != js.end) {
        err = "NopeFasUStore: trailing garbage in safetensors header";
        return false;
    }
    out_payload_off = payload_off;
    return true;
}

inline bool read_u32_le(const uint8_t* p, uint32_t& out) noexcept {
    std::memcpy(&out, p, sizeof(uint32_t));
    return true;
}

inline float load_elem_as_f32(const uint8_t* p, StDtype dt) noexcept {
    if (dt == StDtype::F32) {
        float v = 0.0f;
        std::memcpy(&v, p, sizeof(float));
        return v;
    }
    uint16_t b = 0u;
    std::memcpy(&b, p, sizeof(uint16_t));
    return bf16_to_f32(b);
}

inline bool validate_tensor_span(
    const StTensorInfo& info,
    uint64_t expected_elems,
    std::string& err) {
    const size_t elem_sz = st_dtype_bytes(info.dtype);
    if (elem_sz == 0u) {
        err = "NopeFasUStore: unsupported dtype for tensor " + info.name;
        return false;
    }
    if (expected_elems > (std::numeric_limits<uint64_t>::max() / elem_sz)) {
        err = "NopeFasUStore: byte size overflow for tensor " + info.name;
        return false;
    }
    const uint64_t expected_bytes = expected_elems * elem_sz;
    if ((info.data_end - info.data_begin) != expected_bytes) {
        err = "NopeFasUStore: byte size mismatch for tensor " + info.name;
        return false;
    }
    return true;
}

}  // namespace detail

// ----------------------------------------------------------------------------
// NopeFasUStore: Normalized FP32 + 4 KiB BF16 page store for NoPE-FAS-KV u_l
// ----------------------------------------------------------------------------
struct NopeFasULoadOptions {
    std::string preferred_tensor;          // empty => auto priority order
    uint32_t expected_layers = 0u;         // 0 => accept [1..kMaxDsaLayers]
    float min_input_norm = 1e-6f;          // reject zero / degenerate rows
    float max_input_norm_deviation = 0.0f; // 0 => normalize freely; >0 => enforce |norm-1| <= tol
    bool check_exact_4kib_contract = false;// enforce 8 x 256 BF16 == 4,096 B
};

class NopeFasUStore {
public:
    using LoadOptions = NopeFasULoadOptions;

    NopeFasUStore() = default;

    void clear() noexcept {
        loaded_ = false;
        num_layers_ = 0u;
        head_dim_ = 0u;
        indexer_head_dim_ = 0u;
        source_tensor_name_.clear();
        source_indexer_tensor_name_.clear();
        source_dtype_ = detail::StDtype::Unknown;
        u_f32_.clear();
        u_bf16_.clear();
        u_idx_f32_.clear();
        u_idx_bf16_.clear();
        raw_norms_f32_.clear();
        layer_indices_.clear();
        nefon_sublayer_indices_.clear();
    }

    bool load_from_file(const std::string& path, std::string& err, const LoadOptions& opts = {}) {
        clear();
        if (path.empty()) {
            err = "NopeFasUStore: empty safetensors path";
            return false;
        }
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f.is_open()) {
            err = "NopeFasUStore: failed to open '" + path + "'";
            return false;
        }
        const std::streamoff sz = f.tellg();
        if (sz <= 0 || static_cast<uint64_t>(sz) > kMaxSafetensorsBytes) {
            err = "NopeFasUStore: invalid file size for '" + path + "'";
            return false;
        }
        std::vector<uint8_t> buf(static_cast<size_t>(sz));
        f.seekg(0, std::ios::beg);
        if (!f.read(reinterpret_cast<char*>(buf.data()), sz)) {
            err = "NopeFasUStore: failed to read '" + path + "'";
            return false;
        }
        return load_from_bytes(buf.data(), buf.size(), err, opts);
    }

    bool load_from_bytes(const uint8_t* data, size_t size, std::string& err, const LoadOptions& opts = {}) {
        clear();
        uint64_t payload_off = 0ULL;
        std::vector<detail::StTensorInfo> tensors;
        if (!detail::parse_safetensors_header(data, size, payload_off, tensors, err)) {
            return false;
        }
        const uint8_t* payload = data + payload_off;

        auto find_tensor = [&](std::string_view name) -> const detail::StTensorInfo* {
            for (const auto& t : tensors) {
                if (t.name == name) return &t;
            }
            return nullptr;
        };

        const detail::StTensorInfo* chosen = nullptr;
        if (!opts.preferred_tensor.empty()) {
            chosen = find_tensor(opts.preferred_tensor);
            if (!chosen) {
                err = "NopeFasUStore: preferred tensor not found: " + opts.preferred_tensor;
                return false;
            }
        } else {
            static constexpr std::array<std::string_view, 8> kPriority = {{
                "u_attn_svd1_fp32",
                "u_attn_svd1_bf16",
                "nope_fas.u_l",
                "u_attn_clip_mean_fp32",
                "u_attn_clip_mean_bf16",
                "u_attn_mean_fp32",
                "u_attn_mean_bf16",
                "u_l",
            }};
            for (std::string_view nm : kPriority) {
                if (const auto* t = find_tensor(nm)) {
                    chosen = t;
                    break;
                }
            }
            // Fallback for standalone single-tensor [L, 256] BF16/F32 safetensors files.
            if (!chosen) {
                for (const auto& t : tensors) {
                    if (t.shape.size() == 2u && t.shape[1] == kAttnHeadDim &&
                        (t.dtype == detail::StDtype::BF16 || t.dtype == detail::StDtype::F32)) {
                        chosen = &t;
                        break;
                    }
                }
            }
            if (!chosen) {
                err = "NopeFasUStore: no compatible [num_dsa_layers, 256] BF16/F32 u_l tensor found";
                return false;
            }
        }

        if (chosen->dtype != detail::StDtype::BF16 && chosen->dtype != detail::StDtype::F32) {
            err = "NopeFasUStore: tensor '" + chosen->name + "' must have dtype BF16 or F32";
            return false;
        }
        if (chosen->shape.size() != 2u || chosen->shape[1] != kAttnHeadDim) {
            err = "NopeFasUStore: tensor '" + chosen->name + "' must have shape [num_dsa_layers, 256]";
            return false;
        }
        const uint64_t nl_u64 = chosen->shape[0];
        if (nl_u64 == 0ULL || nl_u64 > kMaxDsaLayers) {
            err = "NopeFasUStore: num_dsa_layers must be in [1, 16]";
            return false;
        }
        const uint32_t nl = static_cast<uint32_t>(nl_u64);
        if (opts.expected_layers > 0u && nl != opts.expected_layers) {
            err = "NopeFasUStore: layer count mismatch (got " + std::to_string(nl) +
                  ", expected " + std::to_string(opts.expected_layers) + ")";
            return false;
        }
        if (opts.check_exact_4kib_contract && nl != kDefaultDsaLayers) {
            err = "NopeFasUStore: 4 KiB contract requires exactly 8 NoPE-DSA layers";
            return false;
        }
        const uint64_t total_elems = nl_u64 * kAttnHeadDim;
        if (!detail::validate_tensor_span(*chosen, total_elems, err)) {
            return false;
        }

        const size_t elem_sz = detail::st_dtype_bytes(chosen->dtype);
        const uint8_t* t_ptr = payload + chosen->data_begin;
        std::vector<float> norm_f32(static_cast<size_t>(total_elems), 0.0f);
        std::vector<uint16_t> norm_bf16(static_cast<size_t>(total_elems), 0u);
        std::vector<float> raw_norms(nl, 0.0f);

        for (uint32_t l = 0u; l < nl; ++l) {
            double ss = 0.0;
            const size_t row_off = static_cast<size_t>(l) * kAttnHeadDim;
            for (uint32_t d = 0u; d < kAttnHeadDim; ++d) {
                const float v = detail::load_elem_as_f32(
                    t_ptr + (row_off + d) * elem_sz, chosen->dtype);
                if (!std::isfinite(v)) {
                    err = "NopeFasUStore: non-finite element in tensor '" + chosen->name +
                          "' at layer " + std::to_string(l);
                    return false;
                }
                norm_f32[row_off + d] = v;
                ss += static_cast<double>(v) * static_cast<double>(v);
            }
            const double raw_n = std::sqrt(ss);
            if (!std::isfinite(raw_n) || raw_n < static_cast<double>(opts.min_input_norm)) {
                err = "NopeFasUStore: zero or degenerate u_l norm at layer " + std::to_string(l);
                return false;
            }
            if (opts.max_input_norm_deviation > 0.0f &&
                std::fabs(raw_n - 1.0) > static_cast<double>(opts.max_input_norm_deviation)) {
                err = "NopeFasUStore: u_l input norm out of tolerance at layer " + std::to_string(l);
                return false;
            }
            raw_norms[l] = static_cast<float>(raw_n);
            const double inv_n = 1.0 / raw_n;
            for (uint32_t d = 0u; d < kAttnHeadDim; ++d) {
                const float unit_v = static_cast<float>(static_cast<double>(norm_f32[row_off + d]) * inv_n);
                norm_f32[row_off + d] = unit_v;
                norm_bf16[row_off + d] = f32_to_bf16_rne(unit_v);
            }
        }

        // Preserve exact exported BF16 page bytes if a canonical BF16 tensor was loaded and
        // matches unit norm closely; otherwise store normalized BF16 RNE conversion.
        if (chosen->dtype == detail::StDtype::BF16) {
            bool all_unit = true;
            for (uint32_t l = 0u; l < nl; ++l) {
                if (std::fabs(raw_norms[l] - 1.0f) > 2e-3f) {
                    all_unit = false;
                    break;
                }
            }
            if (all_unit) {
                std::memcpy(norm_bf16.data(), t_ptr, static_cast<size_t>(total_elems) * sizeof(uint16_t));
            }
        }

        // Optional indexer direction vectors [nl, 128] BF16/F32.
        std::vector<float> idx_f32;
        std::vector<uint16_t> idx_bf16;
        uint32_t idx_dim = 0u;
        std::string idx_name;
        static constexpr std::array<std::string_view, 6> kIdxPriority = {{
            "u_indexer_svd1_fp32",
            "u_indexer_svd1_bf16",
            "u_indexer_clip_mean_fp32",
            "u_indexer_clip_mean_bf16",
            "u_indexer_mean_fp32",
            "u_indexer_mean_bf16",
        }};
        for (std::string_view nm : kIdxPriority) {
            const auto* ti = find_tensor(nm);
            if (!ti) continue;
            if ((ti->dtype != detail::StDtype::BF16 && ti->dtype != detail::StDtype::F32) ||
                ti->shape.size() != 2u || ti->shape[0] != nl_u64 || ti->shape[1] != kIndexerHeadDim) {
                err = "NopeFasUStore: malformed optional indexer tensor: " + ti->name;
                return false;
            }
            const uint64_t idx_elems = nl_u64 * kIndexerHeadDim;
            if (!detail::validate_tensor_span(*ti, idx_elems, err)) return false;
            const size_t ie_sz = detail::st_dtype_bytes(ti->dtype);
            const uint8_t* i_ptr = payload + ti->data_begin;
            idx_f32.resize(static_cast<size_t>(idx_elems));
            idx_bf16.resize(static_cast<size_t>(idx_elems));
            for (uint32_t l = 0u; l < nl; ++l) {
                double ss = 0.0;
                const size_t row_off = static_cast<size_t>(l) * kIndexerHeadDim;
                for (uint32_t d = 0u; d < kIndexerHeadDim; ++d) {
                    const float v = detail::load_elem_as_f32(i_ptr + (row_off + d) * ie_sz, ti->dtype);
                    if (!std::isfinite(v)) {
                        err = "NopeFasUStore: non-finite element in indexer tensor '" + ti->name + "'";
                        return false;
                    }
                    idx_f32[row_off + d] = v;
                    ss += static_cast<double>(v) * static_cast<double>(v);
                }
                const double rn = std::sqrt(ss);
                if (!std::isfinite(rn) || rn < static_cast<double>(opts.min_input_norm)) {
                    err = "NopeFasUStore: degenerate indexer vector at layer " + std::to_string(l);
                    return false;
                }
                const double inv = 1.0 / rn;
                for (uint32_t d = 0u; d < kIndexerHeadDim; ++d) {
                    const float uv = static_cast<float>(static_cast<double>(idx_f32[row_off + d]) * inv);
                    idx_f32[row_off + d] = uv;
                    idx_bf16[row_off + d] = f32_to_bf16_rne(uv);
                }
            }
            idx_dim = kIndexerHeadDim;
            idx_name = ti->name;
            break;
        }

        auto load_opt_i32 = [&](std::string_view nm, std::vector<int32_t>& dst) -> bool {
            const auto* t = find_tensor(nm);
            if (!t) return true;
            if (t->dtype != detail::StDtype::I32 || t->shape.size() != 1u || t->shape[0] != nl_u64) {
                err = "NopeFasUStore: malformed int32 index tensor: " + std::string(nm);
                return false;
            }
            if (!detail::validate_tensor_span(*t, nl_u64, err)) return false;
            dst.resize(nl);
            std::memcpy(dst.data(), payload + t->data_begin, static_cast<size_t>(nl) * sizeof(int32_t));
            return true;
        };

        std::vector<int32_t> blk_idx, sub_idx;
        if (!load_opt_i32("layer_indices", blk_idx) ||
            !load_opt_i32("nefon_sublayer_indices", sub_idx)) {
            return false;
        }

        loaded_ = true;
        num_layers_ = nl;
        head_dim_ = kAttnHeadDim;
        indexer_head_dim_ = idx_dim;
        source_tensor_name_ = chosen->name;
        source_indexer_tensor_name_ = std::move(idx_name);
        source_dtype_ = chosen->dtype;
        u_f32_ = std::move(norm_f32);
        u_bf16_ = std::move(norm_bf16);
        u_idx_f32_ = std::move(idx_f32);
        u_idx_bf16_ = std::move(idx_bf16);
        raw_norms_f32_ = std::move(raw_norms);
        layer_indices_ = std::move(blk_idx);
        nefon_sublayer_indices_ = std::move(sub_idx);
        return true;
    }

    // Accessors
    bool is_loaded() const noexcept { return loaded_; }
    uint32_t num_layers() const noexcept { return num_layers_; }
    uint32_t head_dim() const noexcept { return head_dim_; }
    bool has_indexer_vectors() const noexcept { return indexer_head_dim_ == kIndexerHeadDim; }
    const std::string& source_tensor_name() const noexcept { return source_tensor_name_; }
    const std::string& source_indexer_tensor_name() const noexcept { return source_indexer_tensor_name_; }
    size_t bf16_table_bytes() const noexcept { return u_bf16_.size() * sizeof(uint16_t); }
    size_t f32_table_bytes() const noexcept { return u_f32_.size() * sizeof(float); }
    bool fits_single_4kib_page() const noexcept { return bf16_table_bytes() > 0u && bf16_table_bytes() <= 4096u; }

    const float* u_f32(uint32_t layer_ordinal) const noexcept {
        if (!loaded_ || layer_ordinal >= num_layers_) return nullptr;
        return u_f32_.data() + static_cast<size_t>(layer_ordinal) * kAttnHeadDim;
    }
    const uint16_t* u_bf16(uint32_t layer_ordinal) const noexcept {
        if (!loaded_ || layer_ordinal >= num_layers_) return nullptr;
        return u_bf16_.data() + static_cast<size_t>(layer_ordinal) * kAttnHeadDim;
    }
    const uint16_t* u_bf16_page_data() const noexcept {
        return loaded_ ? u_bf16_.data() : nullptr;
    }
    const float* u_indexer_f32(uint32_t layer_ordinal) const noexcept {
        if (!loaded_ || !has_indexer_vectors() || layer_ordinal >= num_layers_) return nullptr;
        return u_idx_f32_.data() + static_cast<size_t>(layer_ordinal) * kIndexerHeadDim;
    }
    const std::vector<float>& raw_norms() const noexcept { return raw_norms_f32_; }
    const std::vector<int32_t>& layer_indices() const noexcept { return layer_indices_; }
    const std::vector<int32_t>& nefon_sublayer_indices() const noexcept { return nefon_sublayer_indices_; }

    int32_t resolve_block_ordinal(int32_t block_idx) const noexcept {
        for (size_t i = 0u; i < layer_indices_.size(); ++i) {
            if (layer_indices_[i] == block_idx) return static_cast<int32_t>(i);
        }
        return -1;
    }

    int32_t resolve_sublayer_ordinal(int32_t sublayer_idx) const noexcept {
        for (size_t i = 0u; i < nefon_sublayer_indices_.size(); ++i) {
            if (nefon_sublayer_indices_[i] == sublayer_idx) return static_cast<int32_t>(i);
        }
        return -1;
    }

    // Pure-C++ dot-product affinity scoring (0 extra KV bandwidth).
    float dot_k_f32(uint32_t layer_ordinal, const float* k_256) const noexcept {
        const float* u = u_f32(layer_ordinal);
        if (!u || !k_256) return 0.0f;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (uint32_t d = 0u; d < kAttnHeadDim; d += 4u) {
            s0 += u[d + 0u] * k_256[d + 0u];
            s1 += u[d + 1u] * k_256[d + 1u];
            s2 += u[d + 2u] * k_256[d + 2u];
            s3 += u[d + 3u] * k_256[d + 3u];
        }
        return (s0 + s1) + (s2 + s3);
    }

    float dot_k_bf16(uint32_t layer_ordinal, const uint16_t* k_bf16_256) const noexcept {
        const float* u = u_f32(layer_ordinal);
        if (!u || !k_bf16_256) return 0.0f;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (uint32_t d = 0u; d < kAttnHeadDim; d += 4u) {
            s0 += u[d + 0u] * bf16_to_f32(k_bf16_256[d + 0u]);
            s1 += u[d + 1u] * bf16_to_f32(k_bf16_256[d + 1u]);
            s2 += u[d + 2u] * bf16_to_f32(k_bf16_256[d + 2u]);
            s3 += u[d + 3u] * bf16_to_f32(k_bf16_256[d + 3u]);
        }
        return (s0 + s1) + (s2 + s3);
    }

    float score_k_f32(uint32_t layer_ordinal, const float* k_256, bool use_abs = false) const noexcept {
        const float dot = dot_k_f32(layer_ordinal, k_256);
        return use_abs ? std::fabs(dot) : dot;
    }

    float score_k_bf16(uint32_t layer_ordinal, const uint16_t* k_bf16_256, bool use_abs = false) const noexcept {
        const float dot = dot_k_bf16(layer_ordinal, k_bf16_256);
        return use_abs ? std::fabs(dot) : dot;
    }

    float score_indexer_k_f32(uint32_t layer_ordinal, const float* k_idx_128, bool use_abs = false) const noexcept {
        const float* u = u_indexer_f32(layer_ordinal);
        if (!u || !k_idx_128) return 0.0f;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (uint32_t d = 0u; d < kIndexerHeadDim; d += 4u) {
            s0 += u[d + 0u] * k_idx_128[d + 0u];
            s1 += u[d + 1u] * k_idx_128[d + 1u];
            s2 += u[d + 2u] * k_idx_128[d + 2u];
            s3 += u[d + 3u] * k_idx_128[d + 3u];
        }
        const float dot = (s0 + s1) + (s2 + s3);
        return use_abs ? std::fabs(dot) : dot;
    }

    float score_indexer_k_bf16(uint32_t layer_ordinal, const uint16_t* k_idx_bf16_128, bool use_abs = false) const noexcept {
        const float* u = u_indexer_f32(layer_ordinal);
        if (!u || !k_idx_bf16_128) return 0.0f;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (uint32_t d = 0u; d < kIndexerHeadDim; d += 4u) {
            s0 += u[d + 0u] * bf16_to_f32(k_idx_bf16_128[d + 0u]);
            s1 += u[d + 1u] * bf16_to_f32(k_idx_bf16_128[d + 1u]);
            s2 += u[d + 2u] * bf16_to_f32(k_idx_bf16_128[d + 2u]);
            s3 += u[d + 3u] * bf16_to_f32(k_idx_bf16_128[d + 3u]);
        }
        const float dot = (s0 + s1) + (s2 + s3);
        return use_abs ? std::fabs(dot) : dot;
    }

    // Quantize an FP32 affinity score into a 16-bit unsigned priority key (higher = hotter/keep).
    static uint16_t quantize_priority_u16(float score, float scale = 1024.0f) noexcept {
        if (!std::isfinite(score)) return 0u;
        const float clamped = std::clamp(score * scale, 0.0f, 65535.0f);
        return static_cast<uint16_t>(clamped + 0.5f);
    }

    // 4-way Priority-CLOCK victim selector matching mflashkv_gpu::clock_select_victim
    // semantics (duplicate suppression, empty/stale take, same-step shield, and
    // lowest-NoPE-FAS-score eviction among unreferenced ways -> pins attention hubs!).
    static uint32_t priority_clock_select_victim(
        const uint32_t tags4[kPriorityClockWays],
        uint32_t meta4[kPriorityClockWays],
        const float scores4[kPriorityClockWays],
        uint32_t& hand,
        uint32_t expected_tag,
        uint32_t cur_epoch,
        uint32_t cur_step_stamp,
        bool& already_present) noexcept {
        already_present = false;
        const uint32_t stamp = cur_step_stamp & kMetaStepMask;

        // 1. Duplicate suppression: refresh matching tag in current epoch.
        for (uint32_t w = 0u; w < kPriorityClockWays; ++w) {
            if (tags4[w] == expected_tag && meta_epoch(meta4[w]) == cur_epoch) {
                meta4[w] = pack_meta(cur_epoch, stamp, 1u);
                already_present = true;
                return w;
            }
        }
        // 2. Empty or stale-epoch way: claim immediately.
        for (uint32_t w = 0u; w < kPriorityClockWays; ++w) {
            if (tags4[w] == 0u || meta_epoch(meta4[w]) != cur_epoch) {
                return w;
            }
        }
        // 3. Priority-CLOCK sweep: clear ref bits on non-shielded ways (single pass)
        //    and evict the lowest-score unreferenced, non-shielded way (tie-break by CLOCK hand).
        const uint32_t start = hand & 3u;
        const uint32_t cleared_m = pack_meta(cur_epoch, 0u, 0u);
        bool found_unref = false;
        uint32_t best_unref = start;
        float best_unref_score = std::numeric_limits<float>::infinity();

        bool found_any = false;
        uint32_t best_any = start;
        float best_any_score = std::numeric_limits<float>::infinity();

        for (uint32_t off = 0u; off < kPriorityClockWays; ++off) {
            const uint32_t w = (start + off) & 3u;
            const uint32_t m = meta4[w];
            const uint32_t ref = meta_ref(m);
            const bool shielded = (ref != 0u) && (meta_step(m) == stamp);
            const float sc = std::isfinite(scores4[w]) ? scores4[w] : -std::numeric_limits<float>::infinity();
            if (!shielded) {
                if (ref == 0u) {
                    if (!found_unref || sc < best_unref_score) {
                        found_unref = true;
                        best_unref = w;
                        best_unref_score = sc;
                    }
                } else {
                    meta4[w] = cleared_m;
                    if (!found_any || sc < best_any_score) {
                        found_any = true;
                        best_any = w;
                        best_any_score = sc;
                    }
                }
            }
        }
        if (found_unref) {
            hand = (best_unref + 1u) & 3u;
            return best_unref;
        }
        if (found_any) {
            hand = (best_any + 1u) & 3u;
            return best_any;
        }
        // 4. All 4 ways shielded in the exact same step: evict lowest-score way deterministically.
        uint32_t best_fb = start;
        float best_fb_score = std::numeric_limits<float>::infinity();
        for (uint32_t off = 0u; off < kPriorityClockWays; ++off) {
            const uint32_t w = (start + off) & 3u;
            const float sc = std::isfinite(scores4[w]) ? scores4[w] : -std::numeric_limits<float>::infinity();
            if (sc < best_fb_score) {
                best_fb_score = sc;
                best_fb = w;
            }
        }
        hand = (best_fb + 1u) & 3u;
        return best_fb;
    }

private:
    bool loaded_ = false;
    uint32_t num_layers_ = 0u;
    uint32_t head_dim_ = 0u;
    uint32_t indexer_head_dim_ = 0u;
    std::string source_tensor_name_;
    std::string source_indexer_tensor_name_;
    detail::StDtype source_dtype_ = detail::StDtype::Unknown;
    std::vector<float> u_f32_;
    std::vector<uint16_t> u_bf16_;
    std::vector<float> u_idx_f32_;
    std::vector<uint16_t> u_idx_bf16_;
    std::vector<float> raw_norms_f32_;
    std::vector<int32_t> layer_indices_;
    std::vector<int32_t> nefon_sublayer_indices_;
};

}  // namespace nope_fas
}  // namespace nemochonk
}  // namespace hf
