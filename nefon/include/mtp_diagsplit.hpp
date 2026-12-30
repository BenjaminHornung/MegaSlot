#pragma once

// ============================================================================
// Wave-88 T1: MTP-DiagSplit (+6 KiB FP16 Diagonal Skip on mtp_linear)
// ============================================================================
// Implements Modell Wave-N3 Invention L (CoreV8Wave3InventionsProofs.lean T16-T20):
//   mtp_linear = [W_e | W_h] in R^{H x 2H} (Core v7++: H=3072, [3072, 6144]).
//   W_h hides an identity diagonal d_h = diag(W_h) (~ +1.97, 3072 values = 6 KiB FP16)
//   carrying 53.09% of ||W_h||_F^2 and inflating WHT-128 block kurtosis 147.7x.
//
//   Subtracting diag(d_h) prior to 4-bit EXL3 quantization and restoring at serve time:
//     y[m, i] = (W_core @ cat_in[m])[i] + d_h[i] * cat_in[m, H + i]
//   is an exact algebraic identity (T16), freeing -4.494 MiB (-33.25% per draft step)
//   vs 6-bit mtp_linear while improving dense core fidelity above 6-bit.
//
// Stdlib-only C++20, hipcc-safe, zero external dependencies.
// Accepted tensor keys (priority order; >1 distinct key in one file fails closed):
//   1. "mtp_linear.diag_h"       (primary: matches mtp_linear.{weight,trellis,suh,svh})
//   2. "mtp_linear.diag_h_fp16"  (Session-2 safetensors exporter key alias)
//   3. "mtp.mtp_linear.diag_h"   (nested alias)
//   4. "diag_h"                  (standalone sidecar tensor)
//   5. "mtp_linear.d_h"          (short alias)
//   6. "d_h"                     (short standalone alias)
//
// Accepted dtypes: F16 (6,144 B at H=3072), BF16 (6,144 B), F32 (12,288 B).
// Losslessly promoted to FP32 host/device vector (12 KiB at H=3072) so all three
// input dtypes preserve exact 0-ULP values without BF16/F32 -> F16 rounding loss.
// ============================================================================

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace hf::nemochonk::mtp_diagsplit {

inline constexpr const char* kEnvEnable = "NEFON_MTP_DIAGSPLIT_ENABLE";
inline constexpr const char* kEnvPath = "NEFON_MTP_DIAGSPLIT_PATH";
inline constexpr const char* kPrimaryTensorKey = "mtp_linear.diag_h";

inline constexpr std::array<std::string_view, 6> kAcceptedTensorKeys = {{
    "mtp_linear.diag_h",
    "mtp_linear.diag_h_fp16",
    "mtp.mtp_linear.diag_h",
    "diag_h",
    "mtp_linear.d_h",
    "d_h",
}};

inline constexpr uint64_t kMaxSafetensorsHeaderBytes = 64ULL << 20;

inline float f16_bits_to_f32(uint16_t h) noexcept {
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
        return std::bit_cast<float>(sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13));
    }
    if (exp == 31u) {
        if (mant == 0u) return std::bit_cast<float>(sign | 0x7F800000u);
        return std::bit_cast<float>(sign | 0x7FC00000u | (mant << 13));
    }
    return std::bit_cast<float>(sign | ((exp + 112u) << 23) | (mant << 13));
}

inline float bf16_bits_to_f32(uint16_t b) noexcept {
    return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

inline uint64_t read_le_u64(const uint8_t* p) noexcept {
    uint64_t v = 0u;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[i]) << (8 * i);
    return v;
}

inline uint16_t read_le_u16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t read_le_u32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline bool is_accepted_key(std::string_view key) noexcept {
    for (std::string_view cand : kAcceptedTensorKeys) {
        if (key == cand) return true;
    }
    return false;
}

inline int key_priority(std::string_view key) noexcept {
    for (size_t i = 0; i < kAcceptedTensorKeys.size(); ++i) {
        if (key == kAcceptedTensorKeys[i]) return static_cast<int>(i);
    }
    return -1;
}

inline size_t dtype_elem_bytes(std::string_view dtype) noexcept {
    if (dtype == "F16" || dtype == "BF16") return 2u;
    if (dtype == "F32") return 4u;
    return 0u;
}

// Strict lossless decoder from raw F16/BF16/F32 bytes into validated finite FP32 [expected_H].
// Fails closed on unsupported dtype, byte mismatch, expected_H == 0, or any NaN/Inf.
inline bool decode_diag_h_bytes(
    const void* raw,
    size_t nbytes,
    std::string_view dtype,
    uint32_t expected_H,
    std::vector<float>& out_f32,
    std::string* err = nullptr) noexcept
{
    auto fail = [&](std::string msg) -> bool {
        if (err != nullptr) *err = std::move(msg);
        return false;
    };
    if (raw == nullptr || expected_H == 0u) {
        return fail("mtp_diagsplit: null buffer or zero hidden_dim");
    }
    const size_t elem_bytes = dtype_elem_bytes(dtype);
    if (elem_bytes == 0u) {
        return fail("mtp_diagsplit: unsupported dtype '" + std::string(dtype) +
                    "' (expected F16, BF16, or F32)");
    }
    const size_t need_bytes = static_cast<size_t>(expected_H) * elem_bytes;
    if (nbytes != need_bytes) {
        return fail("mtp_diagsplit: byte size mismatch (got " + std::to_string(nbytes) +
                    ", expected " + std::to_string(need_bytes) + ")");
    }
    try {
        std::vector<float> tmp(expected_H, 0.0f);
        const auto* bytes = static_cast<const uint8_t*>(raw);
        for (uint32_t i = 0u; i < expected_H; ++i) {
            float v = 0.0f;
            if (dtype == "F16") {
                v = f16_bits_to_f32(read_le_u16(bytes + static_cast<size_t>(i) * 2u));
            } else if (dtype == "BF16") {
                v = bf16_bits_to_f32(read_le_u16(bytes + static_cast<size_t>(i) * 2u));
            } else {
                v = std::bit_cast<float>(read_le_u32(bytes + static_cast<size_t>(i) * 4u));
            }
            if (!std::isfinite(v)) {
                return fail("mtp_diagsplit: non-finite diag_h value at index " + std::to_string(i));
            }
            tmp[i] = v;
        }
        out_f32 = std::move(tmp);
        return true;
    } catch (const std::exception& ex) {
        return fail(std::string("mtp_diagsplit: ") + ex.what());
    }
}

namespace detail {

inline bool parse_strict_u64(std::string_view sv, uint64_t& out) noexcept {
    if (sv.empty()) return false;
    uint64_t v = 0u;
    for (char ch : sv) {
        if (ch < '0' || ch > '9') return false;
        const uint64_t d = static_cast<uint64_t>(ch - '0');
        if (v > (std::numeric_limits<uint64_t>::max() - d) / 10u) return false;
        v = v * 10u + d;
    }
    out = v;
    return true;
}

struct TensorDesc {
    std::string key;
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t begin = 0u;
    uint64_t end = 0u;
};

class ShardHeaderScanner {
public:
    explicit ShardHeaderScanner(std::string_view src) noexcept : s_(src) {}

    bool scan(std::vector<TensorDesc>& matched,
              bool allow_extra_tensors,
              bool& has_meta_hidden_dim,
              uint64_t& meta_hidden_dim,
              std::string& err) {
        matched.clear();
        has_meta_hidden_dim = false;
        meta_hidden_dim = 0u;
        skip_ws();
        if (!consume('{')) {
            err = "mtp_diagsplit: expected '{' at start of safetensors header";
            return false;
        }
        skip_ws();
        if (peek() == '}') {
            consume('}');
            err = "mtp_diagsplit: empty safetensors header";
            return false;
        }
        bool seen_meta = false;
        for (;;) {
            std::string key;
            if (!parse_string(key, err)) return false;
            skip_ws();
            if (!consume(':')) {
                err = "mtp_diagsplit: expected ':' after key '" + key + "'";
                return false;
            }
            skip_ws();
            if (key == "__metadata__") {
                if (seen_meta) {
                    err = "mtp_diagsplit: duplicate __metadata__ object";
                    return false;
                }
                seen_meta = true;
                if (!parse_metadata(has_meta_hidden_dim, meta_hidden_dim, err)) return false;
            } else if (is_accepted_key(key)) {
                TensorDesc td;
                td.key = key;
                if (!parse_tensor_desc(td, err)) return false;
                matched.push_back(std::move(td));
            } else {
                if (!allow_extra_tensors) {
                    err = "mtp_diagsplit: unexpected tensor '" + key + "' in sidecar safetensors";
                    return false;
                }
                if (!skip_json_value(0, err)) return false;
            }
            skip_ws();
            if (consume(',')) {
                skip_ws();
                continue;
            }
            if (consume('}')) break;
            err = "mtp_diagsplit: expected ',' or '}' in safetensors root object";
            return false;
        }
        skip_ws();
        if (pos_ != s_.size()) {
            err = "mtp_diagsplit: trailing bytes in safetensors header";
            return false;
        }
        return true;
    }

private:
    void skip_ws() noexcept {
        while (pos_ < s_.size()) {
            const char c = s_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') ++pos_;
            else break;
        }
    }
    char peek() const noexcept { return pos_ < s_.size() ? s_[pos_] : '\0'; }
    bool consume(char ch) noexcept {
        if (pos_ < s_.size() && s_[pos_] == ch) {
            ++pos_;
            return true;
        }
        return false;
    }
    bool parse_string(std::string& out, std::string& err) {
        out.clear();
        if (!consume('"')) {
            err = "mtp_diagsplit: expected '\"' in JSON header";
            return false;
        }
        while (pos_ < s_.size()) {
            const unsigned char c = static_cast<unsigned char>(s_[pos_++]);
            if (c == '"') return true;
            if (c < 0x20u) {
                err = "mtp_diagsplit: control character in JSON string";
                return false;
            }
            if (c != '\\') {
                out.push_back(static_cast<char>(c));
                continue;
            }
            if (pos_ >= s_.size()) {
                err = "mtp_diagsplit: truncated escape in JSON string";
                return false;
            }
            const char esc = s_[pos_++];
            switch (esc) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u':
                    if (pos_ + 4u > s_.size()) {
                        err = "mtp_diagsplit: truncated \\u escape";
                        return false;
                    }
                    pos_ += 4u;
                    out.push_back('?');
                    break;
                default:
                    err = "mtp_diagsplit: invalid escape in JSON string";
                    return false;
            }
        }
        err = "mtp_diagsplit: unterminated JSON string";
        return false;
    }
    bool parse_u64(uint64_t& out, std::string& err) {
        skip_ws();
        const size_t start = pos_;
        if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') {
            err = "mtp_diagsplit: expected unsigned integer in JSON header";
            return false;
        }
        if (s_[pos_] == '0' && pos_ + 1u < s_.size() && s_[pos_ + 1u] >= '0' && s_[pos_ + 1u] <= '9') {
            err = "mtp_diagsplit: leading zero in JSON integer";
            return false;
        }
        while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        if (pos_ < s_.size() && (s_[pos_] == '.' || s_[pos_] == 'e' || s_[pos_] == 'E')) {
            err = "mtp_diagsplit: non-integer number in JSON header";
            return false;
        }
        if (!parse_strict_u64(s_.substr(start, pos_ - start), out)) {
            err = "mtp_diagsplit: integer overflow in JSON header";
            return false;
        }
        return true;
    }
    bool parse_u64_array(std::vector<uint64_t>& out, std::string& err) {
        out.clear();
        if (!consume('[')) {
            err = "mtp_diagsplit: expected '[' in JSON header";
            return false;
        }
        skip_ws();
        if (consume(']')) return true;
        for (;;) {
            uint64_t v = 0u;
            if (!parse_u64(v, err)) return false;
            out.push_back(v);
            skip_ws();
            if (consume(',')) {
                skip_ws();
                continue;
            }
            if (consume(']')) return true;
            err = "mtp_diagsplit: expected ',' or ']' in JSON array";
            return false;
        }
    }
    bool skip_json_value(int depth, std::string& err) {
        if (depth > 16) {
            err = "mtp_diagsplit: JSON nesting too deep";
            return false;
        }
        skip_ws();
        const char c = peek();
        if (c == '"') {
            std::string dummy;
            return parse_string(dummy, err);
        }
        if (c == '{') {
            consume('{');
            skip_ws();
            if (consume('}')) return true;
            for (;;) {
                std::string k;
                if (!parse_string(k, err)) return false;
                skip_ws();
                if (!consume(':')) {
                    err = "mtp_diagsplit: expected ':' in skipped object";
                    return false;
                }
                if (!skip_json_value(depth + 1, err)) return false;
                skip_ws();
                if (consume(',')) {
                    skip_ws();
                    continue;
                }
                if (consume('}')) return true;
                err = "mtp_diagsplit: expected ',' or '}' in skipped object";
                return false;
            }
        }
        if (c == '[') {
            consume('[');
            skip_ws();
            if (consume(']')) return true;
            for (;;) {
                if (!skip_json_value(depth + 1, err)) return false;
                skip_ws();
                if (consume(',')) {
                    skip_ws();
                    continue;
                }
                if (consume(']')) return true;
                err = "mtp_diagsplit: expected ',' or ']' in skipped array";
                return false;
            }
        }
        if (c >= '0' && c <= '9') {
            uint64_t dummy = 0u;
            return parse_u64(dummy, err);
        }
        err = "mtp_diagsplit: unexpected token while skipping JSON field";
        return false;
    }
    bool parse_metadata(bool& has_hd, uint64_t& hd_val, std::string& err) {
        if (!consume('{')) {
            err = "mtp_diagsplit: expected '{' for __metadata__";
            return false;
        }
        skip_ws();
        if (consume('}')) return true;
        for (;;) {
            std::string k, v;
            if (!parse_string(k, err)) return false;
            skip_ws();
            if (!consume(':')) {
                err = "mtp_diagsplit: expected ':' in __metadata__";
                return false;
            }
            skip_ws();
            if (!parse_string(v, err)) return false;
            if (k == "hidden_dim") {
                if (has_hd) {
                    err = "mtp_diagsplit: duplicate __metadata__.hidden_dim";
                    return false;
                }
                if (!parse_strict_u64(v, hd_val)) {
                    err = "mtp_diagsplit: invalid __metadata__.hidden_dim '" + v + "'";
                    return false;
                }
                has_hd = true;
            }
            skip_ws();
            if (consume(',')) {
                skip_ws();
                continue;
            }
            if (consume('}')) return true;
            err = "mtp_diagsplit: expected ',' or '}' in __metadata__";
            return false;
        }
    }
    bool parse_tensor_desc(TensorDesc& td, std::string& err) {
        if (!consume('{')) {
            err = "mtp_diagsplit: expected '{' for tensor '" + td.key + "'";
            return false;
        }
        bool got_dtype = false, got_shape = false, got_offs = false;
        skip_ws();
        if (peek() == '}') {
            err = "mtp_diagsplit: empty tensor descriptor for '" + td.key + "'";
            return false;
        }
        for (;;) {
            std::string k;
            if (!parse_string(k, err)) return false;
            skip_ws();
            if (!consume(':')) {
                err = "mtp_diagsplit: expected ':' in tensor descriptor '" + td.key + "'";
                return false;
            }
            skip_ws();
            if (k == "dtype") {
                if (got_dtype || !parse_string(td.dtype, err)) {
                    if (got_dtype) err = "mtp_diagsplit: duplicate dtype for '" + td.key + "'";
                    return false;
                }
                got_dtype = true;
            } else if (k == "shape") {
                if (got_shape || !parse_u64_array(td.shape, err)) {
                    if (got_shape) err = "mtp_diagsplit: duplicate shape for '" + td.key + "'";
                    return false;
                }
                got_shape = true;
            } else if (k == "data_offsets") {
                if (got_offs) {
                    err = "mtp_diagsplit: duplicate data_offsets for '" + td.key + "'";
                    return false;
                }
                std::vector<uint64_t> offs;
                if (!parse_u64_array(offs, err)) return false;
                if (offs.size() != 2u) {
                    err = "mtp_diagsplit: data_offsets must have length 2 for '" + td.key + "'";
                    return false;
                }
                td.begin = offs[0];
                td.end = offs[1];
                got_offs = true;
            } else {
                err = "mtp_diagsplit: unexpected field '" + k + "' in tensor '" + td.key + "'";
                return false;
            }
            skip_ws();
            if (consume(',')) {
                skip_ws();
                continue;
            }
            if (consume('}')) break;
            err = "mtp_diagsplit: expected ',' or '}' in tensor '" + td.key + "'";
            return false;
        }
        if (!got_dtype || !got_shape || !got_offs) {
            err = "mtp_diagsplit: missing required field(s) in tensor '" + td.key + "'";
            return false;
        }
        return true;
    }

    std::string_view s_;
    size_t pos_ = 0u;
};

}  // namespace detail

struct LoadedDiagSplit {
    std::vector<float> diag_h;   // [H] lossless FP32 values
    std::string tensor_key;      // resolved key name
    std::string source_dtype;    // "F16", "BF16", or "F32"
};

// Loads diag_h [expected_H] from either a standalone sidecar safetensors file
// (allow_extra_tensors=false) or a full MTP model shard (allow_extra_tensors=true).
// Reads only the header and the 6-12 KiB diag_h slice (never maps the entire shard).
// If the file is valid but contains no accepted diag_h key, returns true with found_out=false
// (caller decides whether absence is fatal). All format/shape/dtype/NaN/ambiguity errors
// return false with *err populated.
inline bool load_mtp_diagsplit_safetensors(
    const std::string& path,
    uint32_t expected_H,
    LoadedDiagSplit& out,
    bool* found_out = nullptr,
    std::string* err = nullptr,
    bool allow_extra_tensors = true) noexcept
{
    if (found_out != nullptr) *found_out = false;
    if (err != nullptr) err->clear();
    auto fail = [&](std::string msg) -> bool {
        if (err != nullptr) *err = std::move(msg);
        return false;
    };
    if (path.empty() || expected_H == 0u) {
        return fail("mtp_diagsplit: empty path or zero expected_H");
    }
    try {
        std::ifstream f(std::filesystem::path(path), std::ios::binary);
        if (!f) return fail("mtp_diagsplit: cannot open '" + path + "'");
        f.seekg(0, std::ios::end);
        const std::streamoff fsize_off = f.tellg();
        if (fsize_off < 8) {
            return fail("mtp_diagsplit: safetensors file too small: '" + path + "'");
        }
        const uint64_t fsize = static_cast<uint64_t>(fsize_off);
        f.seekg(0, std::ios::beg);
        uint8_t hdr_len_bytes[8]{};
        f.read(reinterpret_cast<char*>(hdr_len_bytes), 8);
        if (f.gcount() != 8) {
            return fail("mtp_diagsplit: short read of safetensors header length");
        }
        const uint64_t hdr_len = read_le_u64(hdr_len_bytes);
        if (hdr_len == 0u || hdr_len > kMaxSafetensorsHeaderBytes || hdr_len > fsize - 8u) {
            return fail("mtp_diagsplit: invalid safetensors header length " + std::to_string(hdr_len));
        }
        std::string hdr_json(static_cast<size_t>(hdr_len), '\0');
        f.read(hdr_json.data(), static_cast<std::streamsize>(hdr_len));
        if (static_cast<uint64_t>(f.gcount()) != hdr_len) {
            return fail("mtp_diagsplit: truncated safetensors header JSON");
        }

        const uint64_t data_base = 8u + hdr_len;
        const uint64_t data_size = fsize - data_base;

        std::vector<detail::TensorDesc> matched;
        bool has_meta_hd = false;
        uint64_t meta_hd = 0u;
        std::string perr;
        detail::ShardHeaderScanner scanner(hdr_json);
        if (!scanner.scan(matched, allow_extra_tensors, has_meta_hd, meta_hd, perr)) {
            return fail(std::move(perr));
        }
        if (has_meta_hd && meta_hd != static_cast<uint64_t>(expected_H)) {
            return fail("mtp_diagsplit: __metadata__.hidden_dim mismatch (got " +
                        std::to_string(meta_hd) + ", expected " + std::to_string(expected_H) + ")");
        }
        if (matched.empty()) {
            return true;  // Valid safetensors, no diag_h tensor present.
        }
        if (matched.size() > 1u) {
            return fail("mtp_diagsplit: ambiguous multiple diag_h tensors in '" + path + "'");
        }

        const auto& td = matched[0];
        if (td.shape.size() != 1u || td.shape[0] != static_cast<uint64_t>(expected_H)) {
            return fail("mtp_diagsplit: tensor '" + td.key + "' must have shape [" +
                        std::to_string(expected_H) + "]");
        }
        const size_t elem_bytes = dtype_elem_bytes(td.dtype);
        if (elem_bytes == 0u) {
            return fail("mtp_diagsplit: tensor '" + td.key + "' has unsupported dtype '" +
                        td.dtype + "' (expected F16, BF16, or F32)");
        }
        if (td.begin > td.end || td.end > data_size) {
            return fail("mtp_diagsplit: tensor '" + td.key + "' data_offsets out of bounds");
        }
        const uint64_t need_bytes = static_cast<uint64_t>(expected_H) * static_cast<uint64_t>(elem_bytes);
        if ((td.end - td.begin) != need_bytes) {
            return fail("mtp_diagsplit: tensor '" + td.key + "' byte size mismatch");
        }

        std::vector<uint8_t> raw(static_cast<size_t>(need_bytes));
        f.seekg(static_cast<std::streamoff>(data_base + td.begin), std::ios::beg);
        if (!f) return fail("mtp_diagsplit: seek failed for '" + td.key + "'");
        f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(need_bytes));
        if (static_cast<uint64_t>(f.gcount()) != need_bytes) {
            return fail("mtp_diagsplit: truncated data for '" + td.key + "'");
        }

        LoadedDiagSplit tmp;
        if (!decode_diag_h_bytes(raw.data(), raw.size(), td.dtype, expected_H, tmp.diag_h, err)) {
            return false;
        }
        tmp.tensor_key = td.key;
        tmp.source_dtype = td.dtype;
        out = std::move(tmp);
        if (found_out != nullptr) *found_out = true;
        return true;
    } catch (const std::exception& ex) {
        return fail(std::string("mtp_diagsplit: ") + ex.what());
    }
}

// Pure C++20 reference matching nemochonk_mtp_diagsplit_add_kernel (0-ULP fmaf order):
//   y[m, i] = fma(diag_h[i], cat_in[m, H + i], y[m, i]) for m in [0, M), i in [0, H).
inline bool mtp_diagsplit_add_cpu(
    float* y,
    const float* cat_in,
    const float* diag_h,
    int M,
    int H,
    const int32_t* early_stop = nullptr) noexcept
{
    if (!y || !cat_in || !diag_h || M <= 0 || H <= 0) return false;
    if (early_stop != nullptr && *early_stop != 0) return true;
    const size_t h_sz = static_cast<size_t>(H);
    for (int m = 0; m < M; ++m) {
        float* ym = y + static_cast<size_t>(m) * h_sz;
        const float* hm = cat_in + static_cast<size_t>(m) * (2u * h_sz) + h_sz;
        for (int i = 0; i < H; ++i) {
            ym[i] = std::fmaf(diag_h[i], hm[i], ym[i]);
        }
    }
    return true;
}

}  // namespace hf::nemochonk::mtp_diagsplit
