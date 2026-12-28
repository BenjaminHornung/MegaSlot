#pragma once

// ============================================================================
// Wave-7C #1: INT8 LoRA Loader + K1s_int8 Reference & Gauge-Balanced Quantizer
// Pure C++20 header (stdlib only, zero CUDA/HIP or external dependencies).
//
// Matches:
//   - C:\AI\nemochonk-lab\scripts\quantize_lora_adapters_int8.py
//     (schema_version = "nemochonk_lora_int8_v1")
//   - Paket #5 K1s_int8.cl (gfx1100 Wave32, 2-accumulator OP-Diag/svh invariant,
//     R=160 = 64 + 32 + 64 = 5 x 32-element rank groups, live alpha_0 in [0, 1.15])
//
// Unlocks -161 MiB VRAM (per-32-group pure INT8) vs BF16 for Core v6/v7 3-slot LoRA!
// ============================================================================

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace hf {
namespace nemochonk {
namespace lora_int8 {

// ----------------------------------------------------------------------------
// Schema & K1s_int8 Constants
// ----------------------------------------------------------------------------
inline constexpr std::string_view kSchemaVersion      = "nemochonk_lora_int8_v1";
inline constexpr std::string_view kOrthoCleanFileName = "adapter_model_ortho_clean.safetensors";
inline constexpr std::string_view kSourceFileName     = "adapter_model.safetensors";
inline constexpr std::string_view kPackedFileName     = "adapter_model.int8.safetensors";
inline constexpr std::string_view kManifestFile       = "quant_manifest.json";

inline constexpr int      kQMax                  = 127;
inline constexpr int      kI4Max                 = 7;
inline constexpr int      kDefaultProtectRanks   = 16;
inline constexpr uint64_t kMiB                   = 1024ULL * 1024ULL;
inline constexpr size_t   kDefaultMaxHeaderBytes = 64ULL * 1024ULL * 1024ULL;

// Paket #5 K1s_int8 geometry: R = 160 = 64 (Slot 0) + 32 (Slot 1) + 64 (Slot 2)
inline constexpr int   kK1sTotalRank     = 160;
inline constexpr int   kK1sGroupSize     = 32;
inline constexpr int   kK1sNumGroups     = 5;
inline constexpr int   kK1sSlot0Groups   = 2;    // groups 0..1 -> ranks 0..63
inline constexpr int   kK1sSlot1Groups   = 1;    // group  2    -> ranks 64..95
inline constexpr int   kK1sSlot2Groups   = 2;    // groups 3..4 -> ranks 96..159
inline constexpr float kK1sWht128InvSqrt = 0.08838834764831845f; // 1/sqrt(128)
inline constexpr float kK1sWht32InvSqrt  = 0.17677669529663689f; // 1/sqrt(32)
inline constexpr float kGaugeEps         = 1e-12f;

// ----------------------------------------------------------------------------
// Portable IEEE-754 F16 / BF16 <-> F32 Conversions
// ----------------------------------------------------------------------------
inline float bf16_bits_to_f32(uint16_t b) noexcept {
    return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

inline uint16_t f32_to_bf16_bits(float v) noexcept {
    const uint32_t x = std::bit_cast<uint32_t>(v);
    if ((x & 0x7F800000u) == 0x7F800000u && (x & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((x >> 16) | 0x0040u); // quiet NaN
    }
    const uint32_t lsb = (x >> 16) & 1u;
    const uint32_t rounding_bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((x + rounding_bias) >> 16);
}

inline float f16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) {
            return std::bit_cast<float>(sign);
        }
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
        if (mant == 0u) {
            return std::bit_cast<float>(sign | 0x7F800000u);
        }
        return std::bit_cast<float>(sign | 0x7FC00000u | (mant << 13));
    }
    return std::bit_cast<float>(sign | ((exp + 112u) << 23) | (mant << 13));
}

inline uint16_t f32_to_f16_bits(float v) noexcept {
    const uint32_t x    = std::bit_cast<uint32_t>(v);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t  exp  = static_cast<int32_t>((x >> 23) & 0xFFu) - 127;
    uint32_t       mant = x & 0x007FFFFFu;

    if (exp == 128) {
        // Inf or NaN
        return static_cast<uint16_t>(sign | 0x7C00u | (mant != 0u ? 0x0200u : 0u));
    }
    if (exp > 15) {
        return static_cast<uint16_t>(sign | 0x7C00u); // Inf
    }
    if (exp >= -14) {
        // Normal F16 with round-to-nearest-even
        const uint32_t h_exp  = static_cast<uint32_t>(exp + 15);
        const uint32_t round  = (mant >> 13) & 1u;
        const uint32_t bias   = 0x0FFFu + round;
        uint32_t       sum    = mant + bias;
        uint32_t       h_mant = sum >> 13;
        if (h_mant == 0x0400u) {
            h_mant = 0u;
            const uint32_t ne = h_exp + 1u;
            if (ne >= 31u) return static_cast<uint16_t>(sign | 0x7C00u);
            return static_cast<uint16_t>(sign | (ne << 10));
        }
        return static_cast<uint16_t>(sign | (h_exp << 10) | h_mant);
    }
    if (exp >= -25) {
        // Subnormal F16 (including rounding up to smallest normal)
        mant |= 0x00800000u;
        const int      shift = -1 - exp; // 14..24
        const uint32_t lo_mask = (1u << shift) - 1u;
        const uint32_t half    = 1u << (shift - 1);
        const uint32_t rem     = mant & lo_mask;
        uint32_t       h_mant  = mant >> shift;
        if (rem > half || (rem == half && (h_mant & 1u) != 0u)) {
            ++h_mant;
        }
        return static_cast<uint16_t>(sign | h_mant);
    }
    return static_cast<uint16_t>(sign);
}

inline uint16_t f32_to_f16_bits_clamped(float v) noexcept {
    if (!std::isfinite(v)) {
        return std::signbit(v) ? 0xFBFFu : 0x7BFFu;
    }
    if (v > 65504.0f)  return 0x7BFFu;
    if (v < -65504.0f) return 0xFBFFu;
    return f32_to_f16_bits(v);
}

// ----------------------------------------------------------------------------
// DTypes & Schema Enums
// ----------------------------------------------------------------------------
enum class TensorDType : uint8_t {
    Unknown = 0,
    F32,
    F16,
    BF16,
    I8,
    U8,
    I16,
    I32,
    I64,
    F64,
    Bool,
};

inline constexpr size_t dtype_nbytes(TensorDType dt) noexcept {
    switch (dt) {
        case TensorDType::Bool:
        case TensorDType::I8:
        case TensorDType::U8:   return 1u;
        case TensorDType::F16:
        case TensorDType::BF16:
        case TensorDType::I16:  return 2u;
        case TensorDType::F32:
        case TensorDType::I32:  return 4u;
        case TensorDType::F64:
        case TensorDType::I64:  return 8u;
        default:                return 0u;
    }
}

inline constexpr std::string_view dtype_name(TensorDType dt) noexcept {
    switch (dt) {
        case TensorDType::F32:  return "F32";
        case TensorDType::F16:  return "F16";
        case TensorDType::BF16: return "BF16";
        case TensorDType::I8:   return "I8";
        case TensorDType::U8:   return "U8";
        case TensorDType::I16:  return "I16";
        case TensorDType::I32:  return "I32";
        case TensorDType::I64:  return "I64";
        case TensorDType::F64:  return "F64";
        case TensorDType::Bool: return "BOOL";
        default:                return "UNKNOWN";
    }
}

inline TensorDType parse_dtype(std::string_view s) noexcept {
    if (s == "F32")  return TensorDType::F32;
    if (s == "F16")  return TensorDType::F16;
    if (s == "BF16") return TensorDType::BF16;
    if (s == "I8")   return TensorDType::I8;
    if (s == "U8")   return TensorDType::U8;
    if (s == "I16")  return TensorDType::I16;
    if (s == "I32")  return TensorDType::I32;
    if (s == "I64")  return TensorDType::I64;
    if (s == "F64")  return TensorDType::F64;
    if (s == "BOOL") return TensorDType::Bool;
    return TensorDType::Unknown;
}

inline constexpr bool is_scale_dtype(TensorDType dt, bool allow_lowp_scales) noexcept {
    if (dt == TensorDType::F32) return true;
    return allow_lowp_scales && (dt == TensorDType::F16 || dt == TensorDType::BF16);
}

enum class QuantScheme : uint8_t {
    Int8PerRank = 0,
    SensitivitySlicedInt8 = 1,
};

enum class BScaleAxis : uint8_t {
    Rank = 0,
    Row  = 1,
};

inline constexpr std::string_view scheme_name(QuantScheme s) noexcept {
    return (s == QuantScheme::SensitivitySlicedInt8) ? "sensitivity_sliced_int8" : "int8_per_rank";
}

inline constexpr std::string_view b_scale_axis_name(BScaleAxis a) noexcept {
    return (a == BScaleAxis::Row) ? "row" : "rank";
}

// ----------------------------------------------------------------------------
// Minimal Strict JSON Value Parser (stdlib only)
// ----------------------------------------------------------------------------
namespace detail {

inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a == 0u || b == 0u) {
        out = 0u;
        return true;
    }
    if (a > std::numeric_limits<uint64_t>::max() / b) {
        return false;
    }
    out = a * b;
    return true;
}

inline bool set_err(std::string* err, std::string msg) {
    if (err != nullptr) {
        *err = std::move(msg);
    }
    return false;
}

inline uint64_t read_u64_le(const uint8_t* p) noexcept {
    return static_cast<uint64_t>(p[0])
         | (static_cast<uint64_t>(p[1]) << 8)
         | (static_cast<uint64_t>(p[2]) << 16)
         | (static_cast<uint64_t>(p[3]) << 24)
         | (static_cast<uint64_t>(p[4]) << 32)
         | (static_cast<uint64_t>(p[5]) << 40)
         | (static_cast<uint64_t>(p[6]) << 48)
         | (static_cast<uint64_t>(p[7]) << 56);
}

inline void write_u64_le(uint8_t* p, uint64_t v) noexcept {
    for (int i = 0; i < 8; ++i) {
        p[i] = static_cast<uint8_t>((v >> (i * 8)) & 0xFFu);
    }
}

struct JsonMember;

struct JsonValue {
    enum class Kind : uint8_t { Null, Bool, Int, Double, String, Array, Object };
    Kind kind = Kind::Null;
    bool bval = false;
    int64_t ival = 0;
    double dval = 0.0;
    std::string sval;
    std::vector<JsonValue> arr;
    std::vector<JsonMember> obj;

    JsonValue() = default;
    ~JsonValue();
    JsonValue(const JsonValue&);
    JsonValue(JsonValue&&) noexcept;
    JsonValue& operator=(const JsonValue&);
    JsonValue& operator=(JsonValue&&) noexcept;

    const JsonValue* find(std::string_view key) const noexcept;

    bool is_number() const noexcept { return kind == Kind::Int || kind == Kind::Double; }
    double as_double() const noexcept { return kind == Kind::Int ? static_cast<double>(ival) : dval; }
};

struct JsonMember {
    std::string first;
    JsonValue second;
    JsonMember() = default;
    JsonMember(std::string k, JsonValue v) : first(std::move(k)), second(std::move(v)) {}
};

inline JsonValue::~JsonValue() = default;
inline JsonValue::JsonValue(const JsonValue&) = default;
inline JsonValue::JsonValue(JsonValue&&) noexcept = default;
inline JsonValue& JsonValue::operator=(const JsonValue&) = default;
inline JsonValue& JsonValue::operator=(JsonValue&&) noexcept = default;

inline const JsonValue* JsonValue::find(std::string_view key) const noexcept {
    if (kind != Kind::Object) return nullptr;
    for (const auto& kv : obj) {
        if (kv.first == key) return &kv.second;
    }
    return nullptr;
}

class JsonParser {
public:
    explicit JsonParser(std::string_view s) : s_(s) {}

    bool parse(JsonValue& out, std::string* err) {
        skip_ws();
        if (!parse_value(out, 0, err)) return false;
        skip_ws();
        if (pos_ != s_.size()) {
            return set_err(err, "JSON: trailing characters at offset " + std::to_string(pos_));
        }
        return true;
    }

private:
    static constexpr int kMaxDepth = 64;

    void skip_ws() noexcept {
        while (pos_ < s_.size()) {
            const char c = s_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    static bool parse_hex4(std::string_view s, size_t pos, uint32_t& out) noexcept {
        if (pos + 4 > s.size()) return false;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = s[pos + static_cast<size_t>(i)];
            v <<= 4;
            if (c >= '0' && c <= '9')      v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
            else return false;
        }
        out = v;
        return true;
    }

    static void append_utf8(std::string& dst, uint32_t cp) {
        if (cp <= 0x7Fu) {
            dst.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            dst.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            dst.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            dst.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            dst.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            dst.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            dst.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    bool parse_string(std::string& out, std::string* err) {
        if (pos_ >= s_.size() || s_[pos_] != '"') {
            return set_err(err, "JSON: expected '\"'");
        }
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            const unsigned char uc = static_cast<unsigned char>(s_[pos_++]);
            if (uc == '"') return true;
            if (uc < 0x20u) return set_err(err, "JSON: unescaped control character in string");
            if (uc != '\\') {
                out.push_back(static_cast<char>(uc));
                continue;
            }
            if (pos_ >= s_.size()) return set_err(err, "JSON: truncated escape sequence");
            const char esc = s_[pos_++];
            switch (esc) {
                case '"':  out.push_back('"');  break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/');  break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0;
                    if (!parse_hex4(s_, pos_, cp)) return set_err(err, "JSON: invalid \\u escape");
                    pos_ += 4;
                    if (cp >= 0xD800u && cp <= 0xDBFFu && pos_ + 6 <= s_.size() &&
                        s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                        uint32_t lo = 0;
                        if (parse_hex4(s_, pos_ + 2, lo) && lo >= 0xDC00u && lo <= 0xDFFFu) {
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                            pos_ += 6;
                        }
                    }
                    append_utf8(out, cp);
                    break;
                }
                default:
                    return set_err(err, std::string("JSON: invalid escape \\") + esc);
            }
        }
        return set_err(err, "JSON: unterminated string");
    }

    bool parse_number(JsonValue& out, std::string* err) {
        const size_t start = pos_;
        if (pos_ < s_.size() && s_[pos_] == '-') ++pos_;
        if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
            return set_err(err, "JSON: invalid number at offset " + std::to_string(start));
        }
        if (s_[pos_] == '0') {
            ++pos_;
        } else {
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        bool is_float = false;
        if (pos_ < s_.size() && s_[pos_] == '.') {
            is_float = true;
            ++pos_;
            if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                return set_err(err, "JSON: invalid fractional part");
            }
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                return set_err(err, "JSON: invalid exponent");
            }
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        const std::string tok(s_.substr(start, pos_ - start));
        char* endp = nullptr;
        if (!is_float) {
            const long long iv = std::strtoll(tok.c_str(), &endp, 10);
            if (endp == tok.c_str() + tok.size() &&
                !(iv == std::numeric_limits<long long>::max() && tok.size() > 18) &&
                !(iv == std::numeric_limits<long long>::min() && tok.size() > 19)) {
                out.kind = JsonValue::Kind::Int;
                out.ival = static_cast<int64_t>(iv);
                return true;
            }
        }
        const double dv = std::strtod(tok.c_str(), &endp);
        if (endp != tok.c_str() + tok.size() || !std::isfinite(dv)) {
            return set_err(err, "JSON: invalid or non-finite number '" + tok + "'");
        }
        out.kind = JsonValue::Kind::Double;
        out.dval = dv;
        return true;
    }

    bool parse_value(JsonValue& out, int depth, std::string* err) {
        if (depth > kMaxDepth) return set_err(err, "JSON: max nesting depth exceeded");
        skip_ws();
        if (pos_ >= s_.size()) return set_err(err, "JSON: unexpected EOF");
        const char c = s_[pos_];
        if (c == '"') {
            out.kind = JsonValue::Kind::String;
            return parse_string(out.sval, err);
        }
        if (c == '{') {
            ++pos_;
            out.kind = JsonValue::Kind::Object;
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == '}') {
                ++pos_;
                return true;
            }
            while (true) {
                skip_ws();
                std::string k;
                if (!parse_string(k, err)) return false;
                skip_ws();
                if (pos_ >= s_.size() || s_[pos_] != ':') return set_err(err, "JSON: expected ':'");
                ++pos_;
                JsonValue v;
                if (!parse_value(v, depth + 1, err)) return false;
                out.obj.emplace_back(std::move(k), std::move(v));
                skip_ws();
                if (pos_ < s_.size() && s_[pos_] == ',') {
                    ++pos_;
                    continue;
                }
                if (pos_ < s_.size() && s_[pos_] == '}') {
                    ++pos_;
                    return true;
                }
                return set_err(err, "JSON: expected ',' or '}'");
            }
        }
        if (c == '[') {
            ++pos_;
            out.kind = JsonValue::Kind::Array;
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == ']') {
                ++pos_;
                return true;
            }
            while (true) {
                JsonValue v;
                if (!parse_value(v, depth + 1, err)) return false;
                out.arr.push_back(std::move(v));
                skip_ws();
                if (pos_ < s_.size() && s_[pos_] == ',') {
                    ++pos_;
                    continue;
                }
                if (pos_ < s_.size() && s_[pos_] == ']') {
                    ++pos_;
                    return true;
                }
                return set_err(err, "JSON: expected ',' or ']'");
            }
        }
        if (s_.substr(pos_, 4) == "true")  { pos_ += 4; out.kind = JsonValue::Kind::Bool; out.bval = true;  return true; }
        if (s_.substr(pos_, 5) == "false") { pos_ += 5; out.kind = JsonValue::Kind::Bool; out.bval = false; return true; }
        if (s_.substr(pos_, 4) == "null")  { pos_ += 4; out.kind = JsonValue::Kind::Null; return true; }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            return parse_number(out, err);
        }
        return set_err(err, std::string("JSON: unexpected token '") + c + "'");
    }

    std::string_view s_;
    size_t pos_ = 0;
};

inline std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:   out.push_back(c); break;
        }
    }
    return out;
}

inline int64_t round_nearest_even_i64(double x) noexcept {
    return static_cast<int64_t>(std::rint(x));
}

} // namespace detail

// ----------------------------------------------------------------------------
// Zero-Copy Safetensors Header Parser
// ----------------------------------------------------------------------------
struct SafetensorsTensorView {
    std::string name;
    TensorDType dtype = TensorDType::Unknown;
    std::vector<int64_t> shape;
    uint64_t data_begin = 0;
    uint64_t data_end   = 0;
    const uint8_t* data = nullptr; // points into caller buffer (zero-copy)

    uint64_t nbytes() const noexcept { return data_end - data_begin; }

    bool numel(uint64_t& out) const noexcept {
        uint64_t n = 1u;
        for (int64_t d : shape) {
            if (d < 0) return false;
            if (!detail::checked_mul_u64(n, static_cast<uint64_t>(d), n)) return false;
        }
        out = n;
        return true;
    }
};

struct SafetensorsHeaderView {
    uint64_t header_len     = 0;
    uint64_t payload_offset = 0;
    uint64_t payload_size   = 0;
    std::unordered_map<std::string, std::string> metadata;
    std::vector<SafetensorsTensorView> tensors;
    std::unordered_map<std::string, size_t> index_by_name;

    const SafetensorsTensorView* find(const std::string& name) const noexcept {
        const auto it = index_by_name.find(name);
        return (it == index_by_name.end()) ? nullptr : &tensors[it->second];
    }
};

inline bool parse_safetensors_header(
    const uint8_t* data,
    size_t size,
    SafetensorsHeaderView& out,
    std::string* err = nullptr,
    size_t max_header_bytes = kDefaultMaxHeaderBytes)
{
    out = {};
    if (data == nullptr || size < 8u) {
        return detail::set_err(err, "safetensors: buffer shorter than 8-byte header length");
    }
    const uint64_t hdr_len = detail::read_u64_le(data);
    if (hdr_len == 0u || hdr_len > max_header_bytes) {
        return detail::set_err(err, "safetensors: invalid header length " + std::to_string(hdr_len));
    }
    if (hdr_len > static_cast<uint64_t>(size - 8u)) {
        return detail::set_err(err, "safetensors: truncated header");
    }

    const uint64_t payload_off  = 8u + hdr_len;
    const uint64_t payload_size = static_cast<uint64_t>(size) - payload_off;
    const std::string_view hdr_json(reinterpret_cast<const char*>(data + 8u), static_cast<size_t>(hdr_len));

    detail::JsonValue root;
    detail::JsonParser parser(hdr_json);
    if (!parser.parse(root, err)) return false;
    if (root.kind != detail::JsonValue::Kind::Object) {
        return detail::set_err(err, "safetensors: header root is not a JSON object");
    }

    out.header_len     = hdr_len;
    out.payload_offset = payload_off;
    out.payload_size   = payload_size;
    out.tensors.reserve(root.obj.size());

    for (const auto& kv : root.obj) {
        if (kv.first == "__metadata__") {
            if (kv.second.kind != detail::JsonValue::Kind::Object) {
                return detail::set_err(err, "safetensors: __metadata__ must be an object");
            }
            for (const auto& mkv : kv.second.obj) {
                if (mkv.second.kind == detail::JsonValue::Kind::String) {
                    out.metadata[mkv.first] = mkv.second.sval;
                }
            }
            continue;
        }
        if (out.index_by_name.contains(kv.first)) {
            return detail::set_err(err, "safetensors: duplicate tensor key '" + kv.first + "'");
        }
        if (kv.second.kind != detail::JsonValue::Kind::Object) {
            return detail::set_err(err, "safetensors: tensor entry '" + kv.first + "' must be an object");
        }
        const auto* j_dtype = kv.second.find("dtype");
        const auto* j_shape = kv.second.find("shape");
        const auto* j_offs  = kv.second.find("data_offsets");
        if (!j_dtype || j_dtype->kind != detail::JsonValue::Kind::String ||
            !j_shape || j_shape->kind != detail::JsonValue::Kind::Array ||
            !j_offs  || j_offs->kind  != detail::JsonValue::Kind::Array || j_offs->arr.size() != 2u) {
            return detail::set_err(err, "safetensors: malformed entry for '" + kv.first + "'");
        }

        SafetensorsTensorView tv;
        tv.name  = kv.first;
        tv.dtype = parse_dtype(j_dtype->sval);
        if (tv.dtype == TensorDType::Unknown) {
            return detail::set_err(err, "safetensors: unsupported dtype '" + j_dtype->sval + "' for '" + kv.first + "'");
        }
        tv.shape.reserve(j_shape->arr.size());
        uint64_t nel = 1u;
        for (const auto& d : j_shape->arr) {
            if (d.kind != detail::JsonValue::Kind::Int || d.ival < 0) {
                return detail::set_err(err, "safetensors: invalid shape dim for '" + kv.first + "'");
            }
            tv.shape.push_back(d.ival);
            if (!detail::checked_mul_u64(nel, static_cast<uint64_t>(d.ival), nel)) {
                return detail::set_err(err, "safetensors: shape overflow for '" + kv.first + "'");
            }
        }
        if (j_offs->arr[0].kind != detail::JsonValue::Kind::Int ||
            j_offs->arr[1].kind != detail::JsonValue::Kind::Int ||
            j_offs->arr[0].ival < 0 || j_offs->arr[1].ival < j_offs->arr[0].ival) {
            return detail::set_err(err, "safetensors: invalid data_offsets for '" + kv.first + "'");
        }
        tv.data_begin = static_cast<uint64_t>(j_offs->arr[0].ival);
        tv.data_end   = static_cast<uint64_t>(j_offs->arr[1].ival);
        if (tv.data_end > payload_size) {
            return detail::set_err(err, "safetensors: data_offsets out of bounds for '" + kv.first + "'");
        }
        uint64_t expected_bytes = 0u;
        if (!detail::checked_mul_u64(nel, dtype_nbytes(tv.dtype), expected_bytes)) {
            return detail::set_err(err, "safetensors: byte size overflow for '" + kv.first + "'");
        }
        if (tv.nbytes() != expected_bytes) {
            return detail::set_err(
                err,
                "safetensors: byte size mismatch for '" + kv.first + "': got " +
                std::to_string(tv.nbytes()) + ", expected " + std::to_string(expected_bytes));
        }
        tv.data = data + payload_off + tv.data_begin;
        out.index_by_name.emplace(tv.name, out.tensors.size());
        out.tensors.push_back(std::move(tv));
    }

    return true;
}

// Minimal deterministic safetensors serializer for round-trip tests and CPU tooling.
struct SafetensorsWriteEntry {
    std::string name;
    TensorDType dtype = TensorDType::Unknown;
    std::vector<int64_t> shape;
    const uint8_t* data = nullptr;
    size_t nbytes = 0;
};

inline bool serialize_safetensors(
    const std::vector<SafetensorsWriteEntry>& entries,
    const std::vector<std::pair<std::string, std::string>>& metadata,
    std::vector<uint8_t>& out,
    std::string* err = nullptr)
{
    out.clear();
    std::string hdr = "{";
    bool first = true;
    if (!metadata.empty()) {
        hdr += "\"__metadata__\":{";
        for (size_t i = 0; i < metadata.size(); ++i) {
            if (i > 0) hdr.push_back(',');
            hdr += "\"" + detail::json_escape(metadata[i].first) + "\":\"" +
                   detail::json_escape(metadata[i].second) + "\"";
        }
        hdr.push_back('}');
        first = false;
    }

    uint64_t offset = 0u;
    for (const auto& e : entries) {
        if (e.dtype == TensorDType::Unknown) {
            return detail::set_err(err, "serialize_safetensors: unknown dtype for '" + e.name + "'");
        }
        uint64_t nel = 1u;
        for (int64_t d : e.shape) {
            if (d < 0 || !detail::checked_mul_u64(nel, static_cast<uint64_t>(d), nel)) {
                return detail::set_err(err, "serialize_safetensors: invalid shape for '" + e.name + "'");
            }
        }
        uint64_t need = 0u;
        if (!detail::checked_mul_u64(nel, dtype_nbytes(e.dtype), need) || need != e.nbytes) {
            return detail::set_err(err, "serialize_safetensors: nbytes mismatch for '" + e.name + "'");
        }
        if (!first) hdr.push_back(',');
        first = false;
        hdr += "\"" + detail::json_escape(e.name) + "\":{\"dtype\":\"";
        hdr += dtype_name(e.dtype);
        hdr += "\",\"shape\":[";
        for (size_t i = 0; i < e.shape.size(); ++i) {
            if (i > 0) hdr.push_back(',');
            hdr += std::to_string(e.shape[i]);
        }
        hdr += "],\"data_offsets\":[";
        hdr += std::to_string(offset) + "," + std::to_string(offset + need) + "]}";
        offset += need;
    }
    hdr.push_back('}');

    out.resize(8u + hdr.size() + static_cast<size_t>(offset));
    detail::write_u64_le(out.data(), static_cast<uint64_t>(hdr.size()));
    std::memcpy(out.data() + 8u, hdr.data(), hdr.size());
    uint8_t* dst = out.data() + 8u + hdr.size();
    for (const auto& e : entries) {
        if (e.nbytes > 0u) {
            std::memcpy(dst, e.data, e.nbytes);
            dst += e.nbytes;
        }
    }
    return true;
}

// ----------------------------------------------------------------------------
// VRAM Byte Accounting (Exact match to quantize_lora_adapters_int8.py)
// ----------------------------------------------------------------------------
struct VramSavingsReport {
    uint64_t bf16_reference_bytes = 0;
    uint64_t int8_payload_bytes   = 0;
    uint64_t bf16_hot_bytes       = 0;
    uint64_t scale_bytes          = 0;
    uint64_t rank_order_bytes     = 0;
    uint64_t packed_total_bytes   = 0;

    uint64_t saved_bytes() const noexcept {
        return (bf16_reference_bytes >= packed_total_bytes)
            ? (bf16_reference_bytes - packed_total_bytes)
            : 0u;
    }
    double bf16_reference_mib() const noexcept { return static_cast<double>(bf16_reference_bytes) / static_cast<double>(kMiB); }
    double packed_total_mib()   const noexcept { return static_cast<double>(packed_total_bytes) / static_cast<double>(kMiB); }
    double saved_mib() const noexcept {
        return (static_cast<double>(bf16_reference_bytes) - static_cast<double>(packed_total_bytes)) / static_cast<double>(kMiB);
    }
    double payload_reduction() const noexcept {
        if (bf16_reference_bytes == 0u) return 0.0;
        const uint64_t payload = int8_payload_bytes + bf16_hot_bytes;
        return 1.0 - static_cast<double>(payload) / static_cast<double>(bf16_reference_bytes);
    }
    double total_reduction() const noexcept {
        if (bf16_reference_bytes == 0u) return 0.0;
        return 1.0 - static_cast<double>(packed_total_bytes) / static_cast<double>(bf16_reference_bytes);
    }
};

inline VramSavingsReport compute_pair_bytes(
    int64_t d_in,
    int64_t d_out,
    int64_t r,
    QuantScheme scheme = QuantScheme::Int8PerRank,
    int64_t protect_ranks = 0,
    BScaleAxis b_scale_axis = BScaleAxis::Rank,
    size_t scale_elem_bytes = 4u,
    int64_t b_group_size = 0) noexcept
{
    VramSavingsReport rep;
    const int64_t k = (scheme == QuantScheme::SensitivitySlicedInt8)
        ? std::min<int64_t>(std::max<int64_t>(protect_ranks, 0), r)
        : 0;
    const int64_t cold = r - k;
    int64_t b_scales = 0;
    if (cold > 0) {
        if (b_group_size > 0 && cold % b_group_size == 0) {
            b_scales = d_out * (cold / b_group_size);
        } else {
            b_scales = (b_scale_axis == BScaleAxis::Rank) ? cold : d_out;
        }
    }
    const int64_t a_scales = cold;
    rep.bf16_reference_bytes = static_cast<uint64_t>(2 * r * (d_in + d_out));
    rep.int8_payload_bytes   = static_cast<uint64_t>(cold * (d_in + d_out));
    rep.bf16_hot_bytes       = static_cast<uint64_t>(2 * k * (d_in + d_out));
    rep.scale_bytes          = static_cast<uint64_t>(scale_elem_bytes) * static_cast<uint64_t>(a_scales + b_scales);
    rep.rank_order_bytes     = k > 0 ? static_cast<uint64_t>(4 * r) : 0u;
    rep.packed_total_bytes   = rep.int8_payload_bytes + rep.bf16_hot_bytes + rep.scale_bytes + rep.rank_order_bytes;
    return rep;
}

inline void accumulate_savings(VramSavingsReport& dst, const VramSavingsReport& add) noexcept {
    dst.bf16_reference_bytes += add.bf16_reference_bytes;
    dst.int8_payload_bytes   += add.int8_payload_bytes;
    dst.bf16_hot_bytes       += add.bf16_hot_bytes;
    dst.scale_bytes          += add.scale_bytes;
    dst.rank_order_bytes     += add.rank_order_bytes;
    dst.packed_total_bytes   += add.packed_total_bytes;
}

// Exact 152 Core-v6 target shapes from quantize_lora_adapters_int8.py
struct CoreV6TargetShape {
    std::string_view name;
    int count;
    int64_t d_in;
    int64_t d_out;
};

inline constexpr std::array<CoreV6TargetShape, 10> kCoreV6Targets = {{
    {"dsa.wq",                  8,  3072,  4096},
    {"dsa.wk",                  8,  3072,   256},
    {"dsa.wv",                  8,  3072,   256},
    {"dsa.wo",                  8,  4096,  3072},
    {"shared_experts.w1",      28,  3072,  4096},
    {"shared_experts.w2",      28,  4096,  3072},
    {"routed_expert_down_proj",28,  3072,   768},
    {"routed_expert_up_proj",  28,   768,  3072},
    {"dense_ffn.w1",            4,  3072, 12288},
    {"dense_ffn.w2",            4, 12288,  3072},
}};

inline VramSavingsReport compute_core_v6_footprint(
    int64_t rank = 192,
    QuantScheme scheme = QuantScheme::Int8PerRank,
    int64_t protect_ranks = 0,
    BScaleAxis b_scale_axis = BScaleAxis::Rank,
    size_t scale_elem_bytes = 4u,
    int64_t b_group_size = 0) noexcept
{
    VramSavingsReport total;
    for (const auto& t : kCoreV6Targets) {
        const auto single = compute_pair_bytes(
            t.d_in, t.d_out, rank, scheme, protect_ranks, b_scale_axis, scale_elem_bytes, b_group_size);
        for (int i = 0; i < t.count; ++i) {
            accumulate_savings(total, single);
        }
    }
    return total;
}

// ----------------------------------------------------------------------------
// Packed INT8 Adapter Schema Parser & Validator
// ----------------------------------------------------------------------------
struct SchemaValidationOptions {
    bool require_schema_metadata = false; // If true, requires __metadata__["schema"] == "nemochonk_lora_int8_v1"
    bool allow_lowp_scales       = false; // False = strict F32 (quantize_lora_adapters_int8.py); True = allow F16/BF16 (K1s)
    bool allow_group_scales      = false; // False = strict 1D rank/row scale; True = allow 2D [d_out, n_groups]
    bool allow_passthrough       = true;  // Allow non-LoRA passthrough tensors (matching quantize_lora_adapters_int8.py)
    std::optional<BScaleAxis> expected_b_scale_axis = std::nullopt;
};

struct PackedLoraModuleView {
    std::string stem;
    std::string suffix;
    std::string module_name; // stem + suffix
    std::string a_source_key;
    std::string b_source_key;

    int64_t rank       = 0;
    int64_t d_in       = 0;
    int64_t d_out      = 0;
    int64_t bf16_ranks = 0;
    int64_t int8_ranks = 0;

    BScaleAxis  b_scale_axis = BScaleAxis::Rank;
    TensorDType a_scale_dtype = TensorDType::Unknown;
    TensorDType b_scale_dtype = TensorDType::Unknown;
    int64_t     b_scale_groups = 0; // 0 for 1D rank/row scale, >0 for 2D per-group scale

    const SafetensorsTensorView* rank_order = nullptr; // I32 [rank]
    const SafetensorsTensorView* a_bf16     = nullptr; // BF16 [bf16_ranks, d_in]
    const SafetensorsTensorView* b_bf16     = nullptr; // BF16 [d_out, bf16_ranks]
    const SafetensorsTensorView* a_int8     = nullptr; // I8 [int8_ranks, d_in]
    const SafetensorsTensorView* a_scale    = nullptr; // F32 (or F16/BF16) [int8_ranks]
    const SafetensorsTensorView* b_int8     = nullptr; // I8 [d_out, int8_ranks]
    const SafetensorsTensorView* b_scale    = nullptr; // F32 (or F16/BF16) [int8_ranks] or [d_out] or [d_out, n_groups]

    VramSavingsReport savings;
};

struct ParsedInt8Adapter {
    std::string schema_version;
    QuantScheme scheme        = QuantScheme::Int8PerRank;
    BScaleAxis  b_scale_axis  = BScaleAxis::Rank;
    int64_t     protect_ranks = 0;
    std::vector<PackedLoraModuleView> modules;
    std::vector<std::string> passthrough_keys;
    VramSavingsReport savings;

    const PackedLoraModuleView* find_module(std::string_view name) const noexcept {
        for (const auto& m : modules) {
            if (m.module_name == name) return &m;
        }
        return nullptr;
    }
};

namespace detail {

// Matches quantize_lora_adapters_int8.py:
//   _LORA_KEY = re.compile(r"^(?P<stem>.+)\.lora_(?P<side>[AB])(?P<suffix>(?:\.[^.]+)*)$")
// plus packed part suffix: ".int8" | ".scale" | ".bf16", or ".lora_rank_order<suffix>".
struct ClassifiedPackedKey {
    enum class Kind : uint8_t { Passthrough, RankOrder, ABf16, BBf16, AInt8, AScale, BInt8, BScale };
    Kind kind = Kind::Passthrough;
    std::string stem;
    std::string suffix;
    std::string a_key;
    std::string b_key;
};

inline bool valid_dotted_suffix(std::string_view s) noexcept {
    if (s.empty()) return true;
    if (s.front() != '.') return false;
    size_t i = 0;
    while (i < s.size()) {
        if (s[i] != '.') return false;
        ++i;
        const size_t start = i;
        while (i < s.size() && s[i] != '.') ++i;
        if (i == start) return false;
    }
    return true;
}

inline ClassifiedPackedKey classify_packed_key(const std::string& key) {
    ClassifiedPackedKey ck;

    // Check ".lora_rank_order<suffix>"
    constexpr std::string_view kRankOrderTok = ".lora_rank_order";
    if (const size_t pos = key.rfind(kRankOrderTok); pos != std::string::npos && pos > 0) {
        const std::string_view suf(key.data() + pos + kRankOrderTok.size(),
                                   key.size() - pos - kRankOrderTok.size());
        if (valid_dotted_suffix(suf)) {
            ck.kind   = ClassifiedPackedKey::Kind::RankOrder;
            ck.stem   = key.substr(0, pos);
            ck.suffix = std::string(suf);
            ck.a_key  = ck.stem + ".lora_A" + ck.suffix;
            ck.b_key  = ck.stem + ".lora_B" + ck.suffix;
            return ck;
        }
    }

    // Check trailing ".int8", ".scale", ".bf16"
    std::string_view base = key;
    std::string_view part;
    if (base.ends_with(".int8")) {
        part = ".int8";
        base.remove_suffix(5);
    } else if (base.ends_with(".scale")) {
        part = ".scale";
        base.remove_suffix(6);
    } else if (base.ends_with(".bf16")) {
        part = ".bf16";
        base.remove_suffix(5);
    } else {
        return ck;
    }

    // Match "^(?P<stem>.+)\.lora_(?P<side>[AB])(?P<suffix>(?:\.[^.]+)*)$" (use last ".lora_A" / ".lora_B")
    size_t best_pos = std::string_view::npos;
    char best_side = '\0';
    for (std::string_view tok : {std::string_view(".lora_A"), std::string_view(".lora_B")}) {
        const size_t p = base.rfind(tok);
        if (p != std::string_view::npos && p > 0) {
            const std::string_view suf = base.substr(p + tok.size());
            if (valid_dotted_suffix(suf) && (best_pos == std::string_view::npos || p > best_pos)) {
                best_pos  = p;
                best_side = tok.back();
            }
        }
    }
    if (best_pos == std::string_view::npos) {
        return ck;
    }

    ck.stem   = std::string(base.substr(0, best_pos));
    ck.suffix = std::string(base.substr(best_pos + 7));
    ck.a_key  = ck.stem + ".lora_A" + ck.suffix;
    ck.b_key  = ck.stem + ".lora_B" + ck.suffix;
    if (best_side == 'A') {
        if (part == ".int8")       ck.kind = ClassifiedPackedKey::Kind::AInt8;
        else if (part == ".scale") ck.kind = ClassifiedPackedKey::Kind::AScale;
        else                       ck.kind = ClassifiedPackedKey::Kind::ABf16;
    } else {
        if (part == ".int8")       ck.kind = ClassifiedPackedKey::Kind::BInt8;
        else if (part == ".scale") ck.kind = ClassifiedPackedKey::Kind::BScale;
        else                       ck.kind = ClassifiedPackedKey::Kind::BBf16;
    }
    return ck;
}

} // namespace detail

inline bool validate_int8_adapter_header(
    const SafetensorsHeaderView& header,
    ParsedInt8Adapter& out,
    const SchemaValidationOptions& opts = {},
    std::string* err = nullptr)
{
    out = {};

    const auto meta_it = header.metadata.find("schema");
    if (meta_it != header.metadata.end()) {
        out.schema_version = meta_it->second;
        if (out.schema_version != kSchemaVersion) {
            return detail::set_err(err, "lora_int8: unsupported schema '" + out.schema_version + "'");
        }
    } else if (opts.require_schema_metadata) {
        return detail::set_err(err, "lora_int8: missing __metadata__.schema == 'nemochonk_lora_int8_v1'");
    }

    std::vector<std::string> mod_order;
    std::unordered_map<std::string, PackedLoraModuleView> mod_map;

    for (const auto& tv : header.tensors) {
        const auto ck = detail::classify_packed_key(tv.name);
        if (ck.kind == detail::ClassifiedPackedKey::Kind::Passthrough) {
            if (!opts.allow_passthrough) {
                return detail::set_err(err, "lora_int8: unexpected non-LoRA tensor '" + tv.name + "'");
            }
            out.passthrough_keys.push_back(tv.name);
            continue;
        }
        const std::string mod_name = ck.stem + ck.suffix;
        auto it = mod_map.find(mod_name);
        if (it == mod_map.end()) {
            PackedLoraModuleView mv;
            mv.stem         = ck.stem;
            mv.suffix       = ck.suffix;
            mv.module_name  = mod_name;
            mv.a_source_key = ck.a_key;
            mv.b_source_key = ck.b_key;
            it = mod_map.emplace(mod_name, std::move(mv)).first;
            mod_order.push_back(mod_name);
        }
        auto& mv = it->second;
        const SafetensorsTensorView** slot = nullptr;
        switch (ck.kind) {
            case detail::ClassifiedPackedKey::Kind::RankOrder: slot = &mv.rank_order; break;
            case detail::ClassifiedPackedKey::Kind::ABf16:     slot = &mv.a_bf16;     break;
            case detail::ClassifiedPackedKey::Kind::BBf16:     slot = &mv.b_bf16;     break;
            case detail::ClassifiedPackedKey::Kind::AInt8:     slot = &mv.a_int8;     break;
            case detail::ClassifiedPackedKey::Kind::AScale:    slot = &mv.a_scale;    break;
            case detail::ClassifiedPackedKey::Kind::BInt8:     slot = &mv.b_int8;     break;
            case detail::ClassifiedPackedKey::Kind::BScale:    slot = &mv.b_scale;    break;
            default: break;
        }
        if (*slot != nullptr) {
            return detail::set_err(err, "lora_int8: duplicate part for '" + tv.name + "'");
        }
        *slot = &tv;
    }

    if (mod_order.empty()) {
        return detail::set_err(err, "lora_int8: no packed LoRA modules found");
    }

    std::sort(mod_order.begin(), mod_order.end());
    std::sort(out.passthrough_keys.begin(), out.passthrough_keys.end());

    bool saw_bf16_hot = false;
    bool saw_axis     = false;
    BScaleAxis global_axis = opts.expected_b_scale_axis.value_or(BScaleAxis::Rank);

    out.modules.reserve(mod_order.size());
    for (const auto& name : mod_order) {
        auto& mv = mod_map.at(name);

        const bool has_any_bf16 = (mv.a_bf16 != nullptr) || (mv.b_bf16 != nullptr) || (mv.rank_order != nullptr);
        const bool has_all_bf16 = (mv.a_bf16 != nullptr) && (mv.b_bf16 != nullptr) && (mv.rank_order != nullptr);
        if (has_any_bf16 && !has_all_bf16) {
            return detail::set_err(err, "lora_int8: incomplete BF16 hot-rank triplet for '" + name + "'");
        }

        const bool has_any_int8 = (mv.a_int8 != nullptr) || (mv.a_scale != nullptr) ||
                                  (mv.b_int8 != nullptr) || (mv.b_scale != nullptr);
        const bool has_all_int8 = (mv.a_int8 != nullptr) && (mv.a_scale != nullptr) &&
                                  (mv.b_int8 != nullptr) && (mv.b_scale != nullptr);
        if (has_any_int8 && !has_all_int8) {
            return detail::set_err(err, "lora_int8: incomplete INT8 quartet for '" + name + "'");
        }
        if (!has_all_bf16 && !has_all_int8) {
            return detail::set_err(err, "lora_int8: empty module '" + name + "'");
        }

        int64_t k = 0, cold = 0, d_in = 0, d_out = 0;

        if (has_all_bf16) {
            saw_bf16_hot = true;
            if (mv.a_bf16->dtype != TensorDType::BF16 || mv.b_bf16->dtype != TensorDType::BF16) {
                return detail::set_err(err, "lora_int8: hot tensors must be BF16 for '" + name + "'");
            }
            if (mv.rank_order->dtype != TensorDType::I32 || mv.rank_order->shape.size() != 1u) {
                return detail::set_err(err, "lora_int8: rank_order must be 1D I32 for '" + name + "'");
            }
            if (mv.a_bf16->shape.size() != 2u || mv.b_bf16->shape.size() != 2u) {
                return detail::set_err(err, "lora_int8: hot A/B must be 2D for '" + name + "'");
            }
            k     = mv.a_bf16->shape[0];
            d_in  = mv.a_bf16->shape[1];
            d_out = mv.b_bf16->shape[0];
            if (k < 1 || d_in < 1 || d_out < 1 || mv.b_bf16->shape[1] != k) {
                return detail::set_err(err, "lora_int8: hot A/B shape mismatch for '" + name + "'");
            }
        }

        if (has_all_int8) {
            if (mv.a_int8->dtype != TensorDType::I8 || mv.b_int8->dtype != TensorDType::I8) {
                return detail::set_err(err, "lora_int8: packed A/B tensors must be I8 for '" + name + "'");
            }
            if (!is_scale_dtype(mv.a_scale->dtype, opts.allow_lowp_scales) ||
                !is_scale_dtype(mv.b_scale->dtype, opts.allow_lowp_scales)) {
                return detail::set_err(err, "lora_int8: invalid scale dtype for '" + name + "'");
            }
            if (mv.a_int8->shape.size() != 2u || mv.b_int8->shape.size() != 2u) {
                return detail::set_err(err, "lora_int8: A.int8/B.int8 must be 2D for '" + name + "'");
            }
            cold = mv.a_int8->shape[0];
            const int64_t cold_b = mv.b_int8->shape[1];
            const int64_t in_i8  = mv.a_int8->shape[1];
            const int64_t out_i8 = mv.b_int8->shape[0];
            if (cold < 1 || in_i8 < 1 || out_i8 < 1 || cold_b != cold) {
                return detail::set_err(err, "lora_int8: A.int8/B.int8 shape mismatch for '" + name + "'");
            }
            if (has_all_bf16) {
                if (in_i8 != d_in || out_i8 != d_out) {
                    return detail::set_err(err, "lora_int8: BF16/INT8 dimension mismatch for '" + name + "'");
                }
            } else {
                d_in  = in_i8;
                d_out = out_i8;
            }
            if (mv.a_scale->shape.size() != 1u || mv.a_scale->shape[0] != cold) {
                return detail::set_err(err, "lora_int8: A.scale must have shape [cold] for '" + name + "'");
            }

            if (mv.b_scale->shape.size() == 1u) {
                const int64_t sl = mv.b_scale->shape[0];
                if (opts.expected_b_scale_axis.has_value()) {
                    const int64_t need = (*opts.expected_b_scale_axis == BScaleAxis::Rank) ? cold : d_out;
                    if (sl != need) {
                        return detail::set_err(err, "lora_int8: B.scale length mismatch for '" + name + "'");
                    }
                    mv.b_scale_axis = *opts.expected_b_scale_axis;
                } else if (sl == cold) {
                    mv.b_scale_axis = BScaleAxis::Rank;
                } else if (sl == d_out) {
                    mv.b_scale_axis = BScaleAxis::Row;
                } else {
                    return detail::set_err(err, "lora_int8: B.scale length matches neither rank nor d_out for '" + name + "'");
                }
                if (!saw_axis) {
                    global_axis = mv.b_scale_axis;
                    saw_axis = true;
                }
            } else if (opts.allow_group_scales && mv.b_scale->shape.size() == 2u) {
                const int64_t sr = mv.b_scale->shape[0];
                const int64_t ng = mv.b_scale->shape[1];
                if (sr != d_out || ng < 1 || (cold % ng) != 0) {
                    return detail::set_err(err, "lora_int8: invalid 2D per-group B.scale shape for '" + name + "'");
                }
                mv.b_scale_axis   = BScaleAxis::Row;
                mv.b_scale_groups = ng;
            } else {
                return detail::set_err(err, "lora_int8: B.scale must be 1D for '" + name + "'");
            }

            mv.a_scale_dtype = mv.a_scale->dtype;
            mv.b_scale_dtype = mv.b_scale->dtype;
        }

        const int64_t r = k + cold;
        if (has_all_bf16) {
            if (mv.rank_order->shape[0] != r) {
                return detail::set_err(err, "lora_int8: rank_order length != r for '" + name + "'");
            }
            // Validate rank_order is a permutation of [0, r)
            std::vector<uint8_t> seen(static_cast<size_t>(r), 0u);
            for (int64_t i = 0; i < r; ++i) {
                int32_t idx = 0;
                std::memcpy(&idx, mv.rank_order->data + static_cast<size_t>(i) * 4u, 4u);
                if (idx < 0 || idx >= r || seen[static_cast<size_t>(idx)] != 0u) {
                    return detail::set_err(err, "lora_int8: rank_order is not a valid permutation for '" + name + "'");
                }
                seen[static_cast<size_t>(idx)] = 1u;
            }
        }

        mv.rank       = r;
        mv.d_in       = d_in;
        mv.d_out      = d_out;
        mv.bf16_ranks = k;
        mv.int8_ranks = cold;

        mv.savings.bf16_reference_bytes = static_cast<uint64_t>(2 * r * (d_in + d_out));
        mv.savings.bf16_hot_bytes       = (mv.a_bf16 ? mv.a_bf16->nbytes() : 0u) +
                                          (mv.b_bf16 ? mv.b_bf16->nbytes() : 0u);
        mv.savings.int8_payload_bytes   = (mv.a_int8 ? mv.a_int8->nbytes() : 0u) +
                                          (mv.b_int8 ? mv.b_int8->nbytes() : 0u);
        mv.savings.scale_bytes          = (mv.a_scale ? mv.a_scale->nbytes() : 0u) +
                                          (mv.b_scale ? mv.b_scale->nbytes() : 0u);
        mv.savings.rank_order_bytes     = mv.rank_order ? mv.rank_order->nbytes() : 0u;
        mv.savings.packed_total_bytes   = mv.savings.bf16_hot_bytes +
                                          mv.savings.int8_payload_bytes +
                                          mv.savings.scale_bytes +
                                          mv.savings.rank_order_bytes;

        accumulate_savings(out.savings, mv.savings);
        if (has_all_bf16) {
            out.protect_ranks = std::max(out.protect_ranks, k);
        }
        out.modules.push_back(std::move(mv));
    }

    out.scheme       = saw_bf16_hot ? QuantScheme::SensitivitySlicedInt8 : QuantScheme::Int8PerRank;
    out.b_scale_axis = global_axis;
    return true;
}

inline bool validate_int8_manifest_json(
    std::string_view manifest_json,
    const SafetensorsHeaderView& header,
    ParsedInt8Adapter& out,
    std::string* err = nullptr)
{
    detail::JsonValue root;
    detail::JsonParser parser(manifest_json);
    if (!parser.parse(root, err)) return false;
    if (root.kind != detail::JsonValue::Kind::Object) {
        return detail::set_err(err, "quant_manifest: root must be a JSON object");
    }

    const auto* j_ver = root.find("schema_version");
    if (!j_ver || j_ver->kind != detail::JsonValue::Kind::String || j_ver->sval != kSchemaVersion) {
        return detail::set_err(err, "quant_manifest: unsupported or missing schema_version");
    }

    const auto* j_q = root.find("quantization");
    if (!j_q || j_q->kind != detail::JsonValue::Kind::Object) {
        return detail::set_err(err, "quant_manifest: missing quantization block");
    }
    const auto* j_scheme = j_q->find("scheme");
    const auto* j_baxis  = j_q->find("b_scale_axis");
    const auto* j_aaxis  = j_q->find("a_scale_axis");
    const auto* j_prot   = j_q->find("protect_ranks");
    const auto* j_qmin   = j_q->find("qmin");
    const auto* j_qmax   = j_q->find("qmax");
    const auto* j_zp     = j_q->find("zero_point");
    if (!j_scheme || j_scheme->kind != detail::JsonValue::Kind::String ||
        !j_baxis  || j_baxis->kind  != detail::JsonValue::Kind::String ||
        !j_aaxis  || j_aaxis->kind  != detail::JsonValue::Kind::String ||
        !j_prot   || j_prot->kind   != detail::JsonValue::Kind::Int    ||
        !j_qmin   || j_qmin->kind   != detail::JsonValue::Kind::Int    ||
        !j_qmax   || j_qmax->kind   != detail::JsonValue::Kind::Int    ||
        !j_zp     || j_zp->kind     != detail::JsonValue::Kind::Int) {
        return detail::set_err(err, "quant_manifest: incomplete quantization block");
    }
    if (j_aaxis->sval != "rank" || j_qmin->ival != -kQMax || j_qmax->ival != kQMax || j_zp->ival != 0) {
        return detail::set_err(err, "quant_manifest: unexpected symmetric INT8 quantization parameters");
    }

    SchemaValidationOptions opts;
    if (j_baxis->sval == "rank")      opts.expected_b_scale_axis = BScaleAxis::Rank;
    else if (j_baxis->sval == "row")  opts.expected_b_scale_axis = BScaleAxis::Row;
    else return detail::set_err(err, "quant_manifest: invalid b_scale_axis '" + j_baxis->sval + "'");

    QuantScheme expected_scheme = QuantScheme::Int8PerRank;
    if (j_scheme->sval == "int8_per_rank") {
        expected_scheme = QuantScheme::Int8PerRank;
    } else if (j_scheme->sval == "sensitivity_sliced_int8") {
        expected_scheme = QuantScheme::SensitivitySlicedInt8;
    } else {
        return detail::set_err(err, "quant_manifest: unknown scheme '" + j_scheme->sval + "'");
    }

    if (!validate_int8_adapter_header(header, out, opts, err)) return false;
    if (out.scheme != expected_scheme) {
        return detail::set_err(err, "quant_manifest: scheme mismatch between manifest and safetensors");
    }
    out.schema_version = j_ver->sval;
    out.protect_ranks  = j_prot->ival;

    // Cross-check manifest["tensors"] against header tensors (keys, dtypes, shapes, nbytes)
    const auto* j_tensors = root.find("tensors");
    if (!j_tensors || j_tensors->kind != detail::JsonValue::Kind::Object) {
        return detail::set_err(err, "quant_manifest: missing tensors block");
    }
    if (j_tensors->obj.size() != header.tensors.size()) {
        return detail::set_err(err, "quant_manifest: tensor count mismatch vs safetensors header");
    }
    for (const auto& tkv : j_tensors->obj) {
        const auto* tv = header.find(tkv.first);
        if (!tv) {
            return detail::set_err(err, "quant_manifest: tensor '" + tkv.first + "' missing from safetensors");
        }
        const auto* jd = tkv.second.find("dtype");
        const auto* js = tkv.second.find("shape");
        const auto* jn = tkv.second.find("nbytes");
        if (!jd || jd->kind != detail::JsonValue::Kind::String ||
            !js || js->kind != detail::JsonValue::Kind::Array ||
            !jn || jn->kind != detail::JsonValue::Kind::Int) {
            return detail::set_err(err, "quant_manifest: malformed tensor spec for '" + tkv.first + "'");
        }
        if (parse_dtype(jd->sval) != tv->dtype) {
            return detail::set_err(err, "quant_manifest: dtype mismatch for '" + tkv.first + "'");
        }
        if (static_cast<uint64_t>(jn->ival) != tv->nbytes()) {
            return detail::set_err(err, "quant_manifest: nbytes mismatch for '" + tkv.first + "'");
        }
        if (js->arr.size() != tv->shape.size()) {
            return detail::set_err(err, "quant_manifest: rank mismatch for '" + tkv.first + "'");
        }
        for (size_t i = 0; i < tv->shape.size(); ++i) {
            if (js->arr[i].kind != detail::JsonValue::Kind::Int || js->arr[i].ival != tv->shape[i]) {
                return detail::set_err(err, "quant_manifest: shape mismatch for '" + tkv.first + "'");
            }
        }
    }

    // Cross-check manifest["modules"]
    const auto* j_mods = root.find("modules");
    if (!j_mods || j_mods->kind != detail::JsonValue::Kind::Object) {
        return detail::set_err(err, "quant_manifest: missing modules block");
    }
    if (j_mods->obj.size() != out.modules.size()) {
        return detail::set_err(err, "quant_manifest: module count mismatch");
    }
    for (const auto& mkv : j_mods->obj) {
        const auto* mv = out.find_module(mkv.first);
        if (!mv) {
            return detail::set_err(err, "quant_manifest: module '" + mkv.first + "' missing from safetensors");
        }
        const auto* jr = mkv.second.find("rank");
        const auto* ji = mkv.second.find("d_in");
        const auto* jo = mkv.second.find("d_out");
        const auto* jb = mkv.second.find("bf16_ranks");
        if (!jr || jr->ival != mv->rank ||
            !ji || ji->ival != mv->d_in ||
            !jo || jo->ival != mv->d_out ||
            !jb || jb->ival != mv->bf16_ranks) {
            return detail::set_err(err, "quant_manifest: module dims mismatch for '" + mkv.first + "'");
        }
    }

    // Cross-check manifest["bytes"] if present
    if (const auto* j_bytes = root.find("bytes"); j_bytes && j_bytes->kind == detail::JsonValue::Kind::Object) {
        auto check_u64 = [&](std::string_view key, uint64_t actual) -> bool {
            const auto* jv = j_bytes->find(key);
            if (!jv) return true;
            if (jv->kind != detail::JsonValue::Kind::Int || static_cast<uint64_t>(jv->ival) != actual) {
                return detail::set_err(err, "quant_manifest: bytes." + std::string(key) + " mismatch");
            }
            return true;
        };
        if (!check_u64("bf16_reference", out.savings.bf16_reference_bytes) ||
            !check_u64("int8_payload",   out.savings.int8_payload_bytes)   ||
            !check_u64("bf16_hot",       out.savings.bf16_hot_bytes)       ||
            !check_u64("scales",         out.savings.scale_bytes)          ||
            !check_u64("rank_order",     out.savings.rank_order_bytes)     ||
            !check_u64("packed_total",   out.savings.packed_total_bytes)) {
            return false;
        }
    }

    return true;
}

inline bool parse_and_validate_int8_adapter_buffer(
    const uint8_t* data,
    size_t size,
    ParsedInt8Adapter& out,
    SafetensorsHeaderView& header_out,
    const SchemaValidationOptions& opts = {},
    std::string* err = nullptr)
{
    if (!parse_safetensors_header(data, size, header_out, err)) return false;
    return validate_int8_adapter_header(header_out, out, opts, err);
}

// ----------------------------------------------------------------------------
// Fast Normalized Walsh-Hadamard Transforms (WHT-32 & WHT-128)
// ----------------------------------------------------------------------------
inline void wht32_inplace(float* x) noexcept {
    // 5-stage butterfly on 32 floats (exact involution with 1/sqrt(32))
    for (int len = 1; len < 32; len <<= 1) {
        const int step = len << 1;
        for (int i = 0; i < 32; i += step) {
            for (int j = 0; j < len; ++j) {
                const float u = x[i + j];
                const float v = x[i + j + len];
                x[i + j]       = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    for (int i = 0; i < 32; ++i) {
        x[i] *= kK1sWht32InvSqrt;
    }
}

// Exact CPU mirror of K1s_int8.cl::wht128_wave32 (32 lanes x 4 floats = 128)
inline void wht128_inplace(float* x) noexcept {
    // Stage 1: per-lane 4-element Hadamard butterfly (bits 0..1)
    for (int lane = 0; lane < 32; ++lane) {
        float* v = x + lane * 4;
        const float a0 = v[0] + v[1], a1 = v[0] - v[1];
        const float a2 = v[2] + v[3], a3 = v[2] - v[3];
        v[0] = a0 + a2; v[2] = a0 - a2;
        v[1] = a1 + a3; v[3] = a1 - a3;
    }
    // Stage 2: ds_swizzle butterfly across 32 lanes (XOR 1, 2, 4, 8, 16)
    for (int bit = 1; bit < 32; bit <<= 1) {
        for (int lane = 0; lane < 32; ++lane) {
            const int partner = lane ^ bit;
            if (partner > lane) {
                for (int k = 0; k < 4; ++k) {
                    const float a = x[lane * 4 + k];
                    const float b = x[partner * 4 + k];
                    x[lane * 4 + k]    = a + b;
                    x[partner * 4 + k] = a - b;
                }
            }
        }
    }
    for (int i = 0; i < 128; ++i) {
        x[i] *= kK1sWht128InvSqrt;
    }
}

// ----------------------------------------------------------------------------
// Gauge-Balanced + WHT-32 INT8 (and optional 12-bit INT8+INT4) Quantizer
// ----------------------------------------------------------------------------
enum class QuantMode : uint8_t {
    PlainPerRowInt8 = 0,         // 1 scale per row of A [r, d_in] and per row of B [d_out, r]
    PlainPerRankInt8,            // Matches quantize_lora_adapters_int8.py: per row A, per col B
    PlainPerGroupInt8,           // Per row A, per-group_size along rank dim of B
    GaugeBalancedPerGroupInt8,   // Gauge-balanced (0B extra) + per-group_size INT8 on B
    GaugeBalancedWht32Int8,      // Gauge-balanced + WHT-32 (0B extra!) + per-32-group INT8 on B
    GaugeBalancedWht32Int12,     // Gauge-balanced + WHT-32 + INT8 + INT4 residual (12 bpw)
};

struct QuantizeOptions {
    QuantMode mode             = QuantMode::GaugeBalancedWht32Int8;
    int       group_size       = kK1sGroupSize; // Used by per-group / WHT-32 / INT12 modes
    bool      enable_dual_hi   = false;         // Optional Dual-INT8 residual on group 0 (top 32 ranks)
    bool      use_f16_b_scales = true;          // Store FP16 scales alongside FP32 for K1s_int8 match
};

struct QuantizedLoraPair {
    int64_t r          = 0;
    int64_t d_in       = 0;
    int64_t d_out      = 0;
    int64_t group_size = 0;
    int64_t n_groups   = 0;
    QuantMode mode     = QuantMode::PlainPerRankInt8;
    bool wht32_applied = false;
    bool has_int4_res  = false;
    bool has_dual_hi   = false;

    // Gauge balancing factor per rank (offline metadata for dequantize back to original A, B;
    // NOT needed at inference time -> 0 bytes runtime VRAM overhead!)
    std::vector<float> gauge_scales; // [r]

    // Transformed A factors (ready to compute s = A_eff @ x)
    std::vector<float>    a_eff_f32;    // [r, d_in] (gauge-balanced + WHT-32 if enabled)
    std::vector<int8_t>   a_q8;         // [r, d_in] per-row INT8
    std::vector<float>    a_scales_f32; // [r]

    // Packed B factors
    std::vector<int8_t>   b_q8;          // [d_out, r]
    std::vector<float>    b_scales_f32;  // [d_out * n_groups] (or [r] for PlainPerRank, [d_out] for PlainPerRow)
    std::vector<uint16_t> b_scales_f16;  // Same shape as b_scales_f32 (when use_f16_b_scales)

    // Optional INT4 signed residual refinement ([-7, 7], 2 nibbles/byte, low nibble = even col)
    std::vector<uint8_t>  b_res_i4_packed;   // [d_out, r / 2]
    std::vector<float>    b_res_scales_f32;  // [d_out * n_groups]
    std::vector<uint16_t> b_res_scales_f16;  // [d_out * n_groups]

    // Optional Dual-INT8 low residual for group 0 (ranks 0..group_size-1)
    std::vector<int8_t>   b_lo_q8;      // [d_out, group_size]
    std::vector<float>    b_lo_sc_f32;  // [d_out]
    std::vector<uint16_t> b_lo_sc_f16;  // [d_out]

    VramSavingsReport runtime_savings(bool f16_b_scales = true) const noexcept {
        VramSavingsReport rep;
        rep.bf16_reference_bytes = static_cast<uint64_t>(2 * r * (d_in + d_out));
        rep.int8_payload_bytes   = static_cast<uint64_t>(r * (d_in + d_out));
        if (has_int4_res) {
            rep.int8_payload_bytes += static_cast<uint64_t>(b_res_i4_packed.size());
        }
        if (has_dual_hi) {
            rep.int8_payload_bytes += static_cast<uint64_t>(b_lo_q8.size());
        }
        const uint64_t b_sc_elem = f16_b_scales ? 2u : 4u;
        rep.scale_bytes = static_cast<uint64_t>(a_scales_f32.size()) * 4u
                        + static_cast<uint64_t>(b_scales_f32.size()) * b_sc_elem
                        + (has_int4_res ? static_cast<uint64_t>(b_res_scales_f32.size()) * b_sc_elem : 0u)
                        + (has_dual_hi  ? static_cast<uint64_t>(b_lo_sc_f32.size()) * b_sc_elem : 0u);
        rep.packed_total_bytes = rep.int8_payload_bytes + rep.scale_bytes;
        return rep;
    }
};

inline int8_t pack_i4_signed(int q) noexcept {
    if (q < -kI4Max) q = -kI4Max;
    if (q >  kI4Max) q =  kI4Max;
    return static_cast<int8_t>(q);
}

inline int8_t unpack_i4_nibble(uint8_t byte, bool high_nibble) noexcept {
    const uint8_t n = high_nibble ? ((byte >> 4) & 0x0Fu) : (byte & 0x0Fu);
    return (n & 0x08u) ? static_cast<int8_t>(static_cast<int>(n) - 16) : static_cast<int8_t>(n);
}

inline uint8_t pack_two_i4(int q0, int q1) noexcept {
    const uint8_t n0 = static_cast<uint8_t>(pack_i4_signed(q0) & 0x0F);
    const uint8_t n1 = static_cast<uint8_t>(pack_i4_signed(q1) & 0x0F);
    return static_cast<uint8_t>(n0 | (n1 << 4));
}

inline int32_t pack_i8x4_le(int8_t b0, int8_t b1, int8_t b2, int8_t b3) noexcept {
    const uint32_t u = static_cast<uint32_t>(static_cast<uint8_t>(b0))
                     | (static_cast<uint32_t>(static_cast<uint8_t>(b1)) << 8)
                     | (static_cast<uint32_t>(static_cast<uint8_t>(b2)) << 16)
                     | (static_cast<uint32_t>(static_cast<uint8_t>(b3)) << 24);
    return std::bit_cast<int32_t>(u);
}

inline int32_t sudot4_i8x4(int32_t a, int32_t b, int32_t acc) noexcept {
    const int8_t a0 = static_cast<int8_t>(a & 0xFF);
    const int8_t a1 = static_cast<int8_t>((a >> 8) & 0xFF);
    const int8_t a2 = static_cast<int8_t>((a >> 16) & 0xFF);
    const int8_t a3 = static_cast<int8_t>((a >> 24) & 0xFF);
    const int8_t b0 = static_cast<int8_t>(b & 0xFF);
    const int8_t b1 = static_cast<int8_t>((b >> 8) & 0xFF);
    const int8_t b2 = static_cast<int8_t>((b >> 16) & 0xFF);
    const int8_t b3 = static_cast<int8_t>((b >> 24) & 0xFF);
    return acc + static_cast<int32_t>(a0) * static_cast<int32_t>(b0)
               + static_cast<int32_t>(a1) * static_cast<int32_t>(b1)
               + static_cast<int32_t>(a2) * static_cast<int32_t>(b2)
               + static_cast<int32_t>(a3) * static_cast<int32_t>(b3);
}

// Quantizes a 1D slice [len] symmetrically to INT8 [-127, 127]. Returns FP32 scale (>0).
inline float quantize_slice_sym_i8(const float* src, int8_t* dst, int64_t len) noexcept {
    double peak = 0.0;
    for (int64_t i = 0; i < len; ++i) {
        const double av = std::fabs(static_cast<double>(src[i]));
        if (av > peak) peak = av;
    }
    float sc = static_cast<float>(peak / static_cast<double>(kQMax));
    if (!(sc > 0.0f) || !std::isfinite(sc)) {
        sc = 1.0f;
        for (int64_t i = 0; i < len; ++i) dst[i] = 0;
        return sc;
    }
    const double inv = 1.0 / static_cast<double>(sc);
    for (int64_t i = 0; i < len; ++i) {
        int64_t q = detail::round_nearest_even_i64(static_cast<double>(src[i]) * inv);
        if (q < -kQMax) q = -kQMax;
        if (q >  kQMax) q =  kQMax;
        dst[i] = static_cast<int8_t>(q);
    }
    return sc;
}

// Quantizes LoRA intermediate s[M, r] per-group (default group_size=32) for K1s_int8 sudot4.
inline void quantize_s_group_int8(
    const float* s_f32,
    int64_t M,
    int64_t r,
    int64_t group_size,
    std::vector<int8_t>& s_q8,
    std::vector<float>& s_scales)
{
    const int64_t ng = r / group_size;
    s_q8.assign(static_cast<size_t>(M * r), 0);
    s_scales.assign(static_cast<size_t>(M * ng), 1.0f);
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t g = 0; g < ng; ++g) {
            const int64_t off = m * r + g * group_size;
            s_scales[static_cast<size_t>(m * ng + g)] =
                quantize_slice_sym_i8(s_f32 + off, s_q8.data() + off, group_size);
        }
    }
}

// Quantizes one LoRA pair: A is [r, d_in] row-major, B is [d_out, r] row-major.
inline bool quantize_adapter_pair_int8(
    const float* a_f32,
    const float* b_f32,
    int64_t r,
    int64_t d_in,
    int64_t d_out,
    const QuantizeOptions& opts,
    QuantizedLoraPair& out,
    std::string* err = nullptr)
{
    out = {};
    if (!a_f32 || !b_f32 || r < 1 || d_in < 1 || d_out < 1) {
        return detail::set_err(err, "quantize_adapter_pair_int8: invalid input pointers or dims");
    }
    const bool use_group = (opts.mode == QuantMode::PlainPerGroupInt8 ||
                            opts.mode == QuantMode::GaugeBalancedPerGroupInt8 ||
                            opts.mode == QuantMode::GaugeBalancedWht32Int8 ||
                            opts.mode == QuantMode::GaugeBalancedWht32Int12);
    const bool use_gauge = (opts.mode == QuantMode::GaugeBalancedPerGroupInt8 ||
                            opts.mode == QuantMode::GaugeBalancedWht32Int8 ||
                            opts.mode == QuantMode::GaugeBalancedWht32Int12);
    const bool use_wht32 = (opts.mode == QuantMode::GaugeBalancedWht32Int8 ||
                            opts.mode == QuantMode::GaugeBalancedWht32Int12);
    const bool use_int12 = (opts.mode == QuantMode::GaugeBalancedWht32Int12);

    if (use_group) {
        if (opts.group_size < 1 || (r % opts.group_size) != 0) {
            return detail::set_err(err, "quantize_adapter_pair_int8: rank must be divisible by group_size");
        }
    }
    if (use_wht32 && opts.group_size != 32) {
        return detail::set_err(err, "quantize_adapter_pair_int8: WHT-32 mode requires group_size == 32");
    }
    if (use_int12 && (r % 2) != 0) {
        return detail::set_err(err, "quantize_adapter_pair_int8: INT12 packed nibble mode requires even rank");
    }

    // Check finiteness
    const int64_t a_n = r * d_in;
    const int64_t b_n = d_out * r;
    for (int64_t i = 0; i < a_n; ++i) {
        if (!std::isfinite(a_f32[i])) return detail::set_err(err, "quantize_adapter_pair_int8: NaN/Inf in A");
    }
    for (int64_t i = 0; i < b_n; ++i) {
        if (!std::isfinite(b_f32[i])) return detail::set_err(err, "quantize_adapter_pair_int8: NaN/Inf in B");
    }

    out.r             = r;
    out.d_in          = d_in;
    out.d_out         = d_out;
    out.mode          = opts.mode;
    out.group_size    = use_group ? opts.group_size : r;
    out.n_groups      = use_group ? (r / opts.group_size) : 1;
    out.wht32_applied = use_wht32;
    out.has_int4_res  = use_int12;
    out.has_dual_hi   = opts.enable_dual_hi && use_group;

    // Step 1: Gauge balancing (0B extra at runtime: baked offline into A and B)
    out.gauge_scales.assign(static_cast<size_t>(r), 1.0f);
    if (use_gauge) {
        for (int64_t j = 0; j < r; ++j) {
            float a_inf = 0.0f;
            for (int64_t i = 0; i < d_in; ++i) {
                a_inf = std::max(a_inf, std::fabs(a_f32[j * d_in + i]));
            }
            float b_inf = 0.0f;
            for (int64_t o = 0; o < d_out; ++o) {
                b_inf = std::max(b_inf, std::fabs(b_f32[o * r + j]));
            }
            const double g = std::sqrt((static_cast<double>(a_inf) + kGaugeEps) /
                                       (static_cast<double>(b_inf) + kGaugeEps));
            out.gauge_scales[static_cast<size_t>(j)] = static_cast<float>(g);
        }
    }

    out.a_eff_f32.resize(static_cast<size_t>(a_n));
    std::vector<float> b_work(static_cast<size_t>(b_n));
    for (int64_t j = 0; j < r; ++j) {
        const float g    = out.gauge_scales[static_cast<size_t>(j)];
        const float invg = 1.0f / g;
        for (int64_t i = 0; i < d_in; ++i) {
            out.a_eff_f32[static_cast<size_t>(j * d_in + i)] = a_f32[j * d_in + i] * invg;
        }
    }
    for (int64_t o = 0; o < d_out; ++o) {
        for (int64_t j = 0; j < r; ++j) {
            b_work[static_cast<size_t>(o * r + j)] = b_f32[o * r + j] * out.gauge_scales[static_cast<size_t>(j)];
        }
    }

    // Step 2: Optional per-32-group orthogonal WHT-32 rotation (0B extra!)
    if (use_wht32) {
        std::array<float, 32> tmp{};
        for (int64_t g = 0; g < out.n_groups; ++g) {
            const int64_t j0 = g * 32;
            for (int64_t i = 0; i < d_in; ++i) {
                for (int k = 0; k < 32; ++k) tmp[k] = out.a_eff_f32[static_cast<size_t>((j0 + k) * d_in + i)];
                wht32_inplace(tmp.data());
                for (int k = 0; k < 32; ++k) out.a_eff_f32[static_cast<size_t>((j0 + k) * d_in + i)] = tmp[k];
            }
            for (int64_t o = 0; o < d_out; ++o) {
                wht32_inplace(b_work.data() + o * r + j0);
            }
        }
    }

    // Step 3: Per-row INT8 quantization of A_eff [r, d_in]
    out.a_q8.resize(static_cast<size_t>(a_n));
    out.a_scales_f32.resize(static_cast<size_t>(r));
    for (int64_t j = 0; j < r; ++j) {
        out.a_scales_f32[static_cast<size_t>(j)] =
            quantize_slice_sym_i8(out.a_eff_f32.data() + j * d_in, out.a_q8.data() + j * d_in, d_in);
    }

    // Step 4: Quantize B_work [d_out, r]
    out.b_q8.resize(static_cast<size_t>(b_n));
    if (opts.mode == QuantMode::PlainPerRankInt8) {
        out.b_scales_f32.resize(static_cast<size_t>(r));
        std::vector<float> col_f(static_cast<size_t>(d_out));
        std::vector<int8_t> col_q(static_cast<size_t>(d_out));
        for (int64_t j = 0; j < r; ++j) {
            for (int64_t o = 0; o < d_out; ++o) col_f[static_cast<size_t>(o)] = b_work[static_cast<size_t>(o * r + j)];
            out.b_scales_f32[static_cast<size_t>(j)] = quantize_slice_sym_i8(col_f.data(), col_q.data(), d_out);
            for (int64_t o = 0; o < d_out; ++o) out.b_q8[static_cast<size_t>(o * r + j)] = col_q[static_cast<size_t>(o)];
        }
    } else if (opts.mode == QuantMode::PlainPerRowInt8) {
        out.b_scales_f32.resize(static_cast<size_t>(d_out));
        for (int64_t o = 0; o < d_out; ++o) {
            out.b_scales_f32[static_cast<size_t>(o)] =
                quantize_slice_sym_i8(b_work.data() + o * r, out.b_q8.data() + o * r, r);
        }
    } else {
        // Per-group INT8 on B [d_out, n_groups, group_size]
        const int64_t gs = out.group_size;
        const int64_t ng = out.n_groups;
        out.b_scales_f32.resize(static_cast<size_t>(d_out * ng));
        if (use_int12) {
            out.b_res_i4_packed.resize(static_cast<size_t>(d_out * (r / 2)));
            out.b_res_scales_f32.resize(static_cast<size_t>(d_out * ng));
        }
        if (out.has_dual_hi) {
            out.b_lo_q8.resize(static_cast<size_t>(d_out * gs));
            out.b_lo_sc_f32.resize(static_cast<size_t>(d_out));
        }
        std::vector<float> rem(static_cast<size_t>(gs));
        for (int64_t o = 0; o < d_out; ++o) {
            for (int64_t g = 0; g < ng; ++g) {
                const int64_t off = o * r + g * gs;
                const float sc1 = quantize_slice_sym_i8(b_work.data() + off, out.b_q8.data() + off, gs);
                out.b_scales_f32[static_cast<size_t>(o * ng + g)] = sc1;

                if (use_int12 || (out.has_dual_hi && g == 0)) {
                    double peak_rem = 0.0;
                    for (int64_t k = 0; k < gs; ++k) {
                        const float d = b_work[static_cast<size_t>(off + k)] -
                                        static_cast<float>(out.b_q8[static_cast<size_t>(off + k)]) * sc1;
                        rem[static_cast<size_t>(k)] = d;
                        const double av = std::fabs(static_cast<double>(d));
                        if (av > peak_rem) peak_rem = av;
                    }
                    if (use_int12) {
                        float sc2 = static_cast<float>(peak_rem / static_cast<double>(kI4Max));
                        if (!(sc2 > 0.0f) || !std::isfinite(sc2)) sc2 = 1.0f;
                        out.b_res_scales_f32[static_cast<size_t>(o * ng + g)] = sc2;
                        const double inv2 = 1.0 / static_cast<double>(sc2);
                        for (int64_t k = 0; k < gs; k += 2) {
                            const int q0 = static_cast<int>(detail::round_nearest_even_i64(static_cast<double>(rem[static_cast<size_t>(k)]) * inv2));
                            const int q1 = static_cast<int>(detail::round_nearest_even_i64(static_cast<double>(rem[static_cast<size_t>(k + 1)]) * inv2));
                            out.b_res_i4_packed[static_cast<size_t>(o * (r / 2) + (g * gs + k) / 2)] = pack_two_i4(q0, q1);
                        }
                    }
                    if (out.has_dual_hi && g == 0) {
                        out.b_lo_sc_f32[static_cast<size_t>(o)] =
                            quantize_slice_sym_i8(rem.data(), out.b_lo_q8.data() + o * gs, gs);
                    }
                }
            }
        }
    }

    if (opts.use_f16_b_scales) {
        out.b_scales_f16.resize(out.b_scales_f32.size());
        for (size_t i = 0; i < out.b_scales_f32.size(); ++i) {
            out.b_scales_f16[i] = f32_to_f16_bits_clamped(out.b_scales_f32[i]);
        }
        if (use_int12) {
            out.b_res_scales_f16.resize(out.b_res_scales_f32.size());
            for (size_t i = 0; i < out.b_res_scales_f32.size(); ++i) {
                out.b_res_scales_f16[i] = f32_to_f16_bits_clamped(out.b_res_scales_f32[i]);
            }
        }
        if (out.has_dual_hi) {
            out.b_lo_sc_f16.resize(out.b_lo_sc_f32.size());
            for (size_t i = 0; i < out.b_lo_sc_f32.size(); ++i) {
                out.b_lo_sc_f16[i] = f32_to_f16_bits_clamped(out.b_lo_sc_f32[i]);
            }
        }
    }
    return true;
}

// Dequantizes back to the original (un-gauged, un-rotated) FP32 (A, B) factors.
inline void dequantize_adapter_pair_int8(
    const QuantizedLoraPair& q,
    std::vector<float>& a_out,
    std::vector<float>& b_out,
    bool use_f16_b_scales = false)
{
    const int64_t r     = q.r;
    const int64_t d_in  = q.d_in;
    const int64_t d_out = q.d_out;
    a_out.assign(static_cast<size_t>(r * d_in), 0.0f);
    b_out.assign(static_cast<size_t>(d_out * r), 0.0f);

    // Dequantize A
    for (int64_t j = 0; j < r; ++j) {
        const float sc = q.a_scales_f32[static_cast<size_t>(j)];
        for (int64_t i = 0; i < d_in; ++i) {
            a_out[static_cast<size_t>(j * d_in + i)] =
                static_cast<float>(q.a_q8[static_cast<size_t>(j * d_in + i)]) * sc;
        }
    }

    // Dequantize B
    auto read_sc = [&](const std::vector<float>& f32, const std::vector<uint16_t>& f16, size_t idx) -> float {
        return (use_f16_b_scales && idx < f16.size()) ? f16_bits_to_f32(f16[idx]) : f32[idx];
    };

    if (q.mode == QuantMode::PlainPerRankInt8) {
        for (int64_t o = 0; o < d_out; ++o) {
            for (int64_t j = 0; j < r; ++j) {
                const float sc = read_sc(q.b_scales_f32, q.b_scales_f16, static_cast<size_t>(j));
                b_out[static_cast<size_t>(o * r + j)] =
                    static_cast<float>(q.b_q8[static_cast<size_t>(o * r + j)]) * sc;
            }
        }
    } else if (q.mode == QuantMode::PlainPerRowInt8) {
        for (int64_t o = 0; o < d_out; ++o) {
            const float sc = read_sc(q.b_scales_f32, q.b_scales_f16, static_cast<size_t>(o));
            for (int64_t j = 0; j < r; ++j) {
                b_out[static_cast<size_t>(o * r + j)] =
                    static_cast<float>(q.b_q8[static_cast<size_t>(o * r + j)]) * sc;
            }
        }
    } else {
        const int64_t gs = q.group_size;
        const int64_t ng = q.n_groups;
        for (int64_t o = 0; o < d_out; ++o) {
            for (int64_t g = 0; g < ng; ++g) {
                const float sc1 = read_sc(q.b_scales_f32, q.b_scales_f16, static_cast<size_t>(o * ng + g));
                const float sc2 = q.has_int4_res
                    ? read_sc(q.b_res_scales_f32, q.b_res_scales_f16, static_cast<size_t>(o * ng + g))
                    : 0.0f;
                const float scl = (q.has_dual_hi && g == 0)
                    ? read_sc(q.b_lo_sc_f32, q.b_lo_sc_f16, static_cast<size_t>(o))
                    : 0.0f;
                const int64_t off = o * r + g * gs;
                for (int64_t k = 0; k < gs; ++k) {
                    float val = static_cast<float>(q.b_q8[static_cast<size_t>(off + k)]) * sc1;
                    if (q.has_int4_res) {
                        const uint8_t byte = q.b_res_i4_packed[static_cast<size_t>(o * (r / 2) + (g * gs + k) / 2)];
                        val += static_cast<float>(unpack_i4_nibble(byte, (k & 1) != 0)) * sc2;
                    }
                    if (q.has_dual_hi && g == 0) {
                        val += static_cast<float>(q.b_lo_q8[static_cast<size_t>(o * gs + k)]) * scl;
                    }
                    b_out[static_cast<size_t>(off + k)] = val;
                }
            }
        }
    }

    // Undo WHT-32 (involution)
    if (q.wht32_applied) {
        std::array<float, 32> tmp{};
        for (int64_t g = 0; g < q.n_groups; ++g) {
            const int64_t j0 = g * 32;
            for (int64_t i = 0; i < d_in; ++i) {
                for (int k = 0; k < 32; ++k) tmp[k] = a_out[static_cast<size_t>((j0 + k) * d_in + i)];
                wht32_inplace(tmp.data());
                for (int k = 0; k < 32; ++k) a_out[static_cast<size_t>((j0 + k) * d_in + i)] = tmp[k];
            }
            for (int64_t o = 0; o < d_out; ++o) {
                wht32_inplace(b_out.data() + o * r + j0);
            }
        }
    }

    // Undo gauge balancing
    for (int64_t j = 0; j < r; ++j) {
        const float g    = q.gauge_scales[static_cast<size_t>(j)];
        const float invg = 1.0f / g;
        for (int64_t i = 0; i < d_in; ++i) a_out[static_cast<size_t>(j * d_in + i)] *= g;
        for (int64_t o = 0; o < d_out; ++o) b_out[static_cast<size_t>(o * r + j)] *= invg;
    }
}

// ----------------------------------------------------------------------------
// Bit-Accurate CPU Reference for Paket #5 K1s_int8.cl::k1s_int8_sudot4
//
// Computes for each row n in [0, n_out):
//   y_out[n] = fma(WHT128(acc_base_in)[n], f32(svh_f16[n]), acc_lora[n])
// where:
//   acc_lora[n] = sum_{g=0..4} fma(float(idot_g), f32(B_scales[n, g]) * sg[g], acc)
//   sg[g]       = s_scales[g] * ((g < 2) ? alpha_0 : 1.0f)
//   (+ optional Dual-INT8 low residual for group 0 when use_dual_hi != 0)
//   (+ optional INT4 residual refinement when b_res_i4_packed != nullptr)
//
// Invariants:
//   - R = 160 = 5 groups x 32 elements (Slot 0: g=0..1, Slot 1: g=2, Slot 2: g=3..4)
//   - Live alpha_0 in [0, 1.15] costs 0 us (group scale multiply only)
//   - 2-Accumulator separation: acc_lora is 100% independent of svh / OP-Diag!
// ----------------------------------------------------------------------------
inline bool k1s_int8_fused_3slot_cpu_ref(
    const float*    acc_base_in,     // [n_out] pre-WHT base accumulator (n_out % 128 == 0)
    const uint16_t* svh_f16,         // [n_out] OP-Diag / output Hadamard scale (FP16 bits)
    const int8_t*   s_q8,            // [160] quantized s[160] (5 groups x 32)
    const float*    s_scales,        // [5] per-32-group FP32 scales of s
    const int8_t*   b_q8,            // [n_out, 160] quantized B_cat (per-32-group)
    const uint16_t* b_scales_f16,    // [n_out, 5] FP16 per-32-group scales of B_cat
    int64_t         n_out,
    float           alpha_0,         // live Slot-0 gain in [0, 1.15]
    float*          y_out,           // [n_out] output FP32
    bool            use_dual_hi = false,
    const int8_t*   b_lo_q8 = nullptr,        // [n_out, 32] optional Dual-INT8 low residual for group 0
    const uint16_t* b_lo_sc_f16 = nullptr,    // [n_out] FP16 scale for group-0 low residual
    const uint8_t*  b_res_i4_packed = nullptr,// [n_out, 80] optional INT4 residual (12-bit mode)
    const uint16_t* b_res_sc_f16 = nullptr,   // [n_out, 5] optional FP16 scales for INT4 residual
    float*          lora_only_out = nullptr)  // optional [n_out] diagnostic output for OP-Diag leak checks
{
    if (!acc_base_in || !svh_f16 || !s_q8 || !s_scales || !b_q8 || !b_scales_f16 || !y_out) {
        return false;
    }
    if (n_out < 0 || (n_out % 128) != 0) return false;
    if (use_dual_hi && (!b_lo_q8 || !b_lo_sc_f16)) return false;
    if (b_res_i4_packed && !b_res_sc_f16) return false;

    // Pre-pack s_q8 into 40 int32 (matching s_lds[40] in K1s_int8.cl)
    std::array<int32_t, 40> s_packed{};
    for (int w = 0; w < 40; ++w) {
        s_packed[w] = pack_i8x4_le(s_q8[w * 4 + 0], s_q8[w * 4 + 1],
                                   s_q8[w * 4 + 2], s_q8[w * 4 + 3]);
    }
    std::array<float, kK1sNumGroups> sg{};
    for (int g = 0; g < kK1sNumGroups; ++g) {
        const float gmul = (g < kK1sSlot0Groups) ? alpha_0 : 1.0f;
        sg[g] = s_scales[g] * gmul;
    }

    // Accumulator 1: WHT-128 in 128-element Wave32 blocks
    std::array<float, 128> base_blk{};
    for (int64_t n_base = 0; n_base < n_out; n_base += 128) {
        for (int i = 0; i < 128; ++i) base_blk[i] = acc_base_in[n_base + i];
        wht128_inplace(base_blk.data());

        // Accumulator 2: 3-Slot LoRA INT8 via exact int32 dot4 (completely independent of svh!)
        for (int i = 0; i < 128; ++i) {
            const int64_t row = n_base + i;
            const int8_t*   brow = b_q8 + row * kK1sTotalRank;
            const uint16_t* bsc  = b_scales_f16 + row * kK1sNumGroups;

            float lora_acc = 0.0f;
            for (int g = 0; g < kK1sNumGroups; ++g) {
                int32_t idot = 0;
                for (int w = 0; w < 8; ++w) {
                    const int off = g * 32 + w * 4;
                    const int32_t bw = pack_i8x4_le(brow[off + 0], brow[off + 1],
                                                    brow[off + 2], brow[off + 3]);
                    idot = sudot4_i8x4(bw, s_packed[g * 8 + w], idot);
                }
                lora_acc = std::fma(static_cast<float>(idot), f16_bits_to_f32(bsc[g]) * sg[g], lora_acc);

                if (b_res_i4_packed) {
                    int32_t idot_r = 0;
                    const uint8_t* rrow = b_res_i4_packed + row * (kK1sTotalRank / 2);
                    for (int k = 0; k < 32; ++k) {
                        const int idx = g * 32 + k;
                        const int8_t q4 = unpack_i4_nibble(rrow[idx / 2], (k & 1) != 0);
                        idot_r += static_cast<int32_t>(q4) * static_cast<int32_t>(s_q8[idx]);
                    }
                    const float rsc = f16_bits_to_f32(b_res_sc_f16[row * kK1sNumGroups + g]);
                    lora_acc = std::fma(static_cast<float>(idot_r), rsc * sg[g], lora_acc);
                }
            }

            if (use_dual_hi) {
                int32_t idot_lo = 0;
                const int8_t* blr = b_lo_q8 + row * 32;
                for (int w = 0; w < 8; ++w) {
                    const int32_t bw = pack_i8x4_le(blr[w * 4 + 0], blr[w * 4 + 1],
                                                    blr[w * 4 + 2], blr[w * 4 + 3]);
                    idot_lo = sudot4_i8x4(bw, s_packed[w], idot_lo);
                }
                lora_acc = std::fma(static_cast<float>(idot_lo), f16_bits_to_f32(b_lo_sc_f16[row]) * sg[0], lora_acc);
            }

            if (lora_only_out) {
                lora_only_out[row] = lora_acc;
            }
            y_out[row] = std::fma(base_blk[i], f16_bits_to_f32(svh_f16[row]), lora_acc);
        }
    }
    return true;
}

// CPU reference for K1s_int8.cl::k1s_int8_wmma_f16 (exact FP16 s, zero s-quant error)
inline bool k1s_int8_fused_3slot_fp16s_cpu_ref(
    const float*    acc_base_in,     // [n_out] pre-WHT base accumulator (n_out % 128 == 0)
    const uint16_t* svh_f16,         // [n_out] OP-Diag / output Hadamard scale (FP16 bits)
    const uint16_t* s_f16,           // [160] exact FP16 LoRA intermediate s
    const int8_t*   b_q8,            // [n_out, 160] quantized B_cat (per-32-group)
    const uint16_t* b_scales_f16,    // [n_out, 5] FP16 per-32-group scales of B_cat
    int64_t         n_out,
    float           alpha_0,
    float*          y_out,           // [n_out]
    const uint8_t*  b_res_i4_packed = nullptr,
    const uint16_t* b_res_sc_f16 = nullptr,
    float*          lora_only_out = nullptr)
{
    if (!acc_base_in || !svh_f16 || !s_f16 || !b_q8 || !b_scales_f16 || !y_out) {
        return false;
    }
    if (n_out < 0 || (n_out % 128) != 0) return false;
    if (b_res_i4_packed && !b_res_sc_f16) return false;

    std::array<float, 128> base_blk{};
    for (int64_t n_base = 0; n_base < n_out; n_base += 128) {
        for (int i = 0; i < 128; ++i) base_blk[i] = acc_base_in[n_base + i];
        wht128_inplace(base_blk.data());

        for (int i = 0; i < 128; ++i) {
            const int64_t row = n_base + i;
            const int8_t*   brow = b_q8 + row * kK1sTotalRank;
            const uint16_t* bsc  = b_scales_f16 + row * kK1sNumGroups;
            float lora_acc = 0.0f;

            for (int g = 0; g < kK1sNumGroups; ++g) {
                const float gmul = (g < kK1sSlot0Groups) ? alpha_0 : 1.0f;
                const float sc1  = f16_bits_to_f32(bsc[g]) * gmul;
                const float sc2  = b_res_i4_packed
                    ? f16_bits_to_f32(b_res_sc_f16[row * kK1sNumGroups + g]) * gmul
                    : 0.0f;
                for (int k = 0; k < 32; ++k) {
                    const int idx = g * 32 + k;
                    const float sv = f16_bits_to_f32(s_f16[idx]);
                    float bv = static_cast<float>(brow[idx]) * sc1;
                    if (b_res_i4_packed) {
                        const uint8_t byte = b_res_i4_packed[row * (kK1sTotalRank / 2) + idx / 2];
                        bv = std::fma(static_cast<float>(unpack_i4_nibble(byte, (k & 1) != 0)), sc2, bv);
                    }
                    lora_acc = std::fma(bv, sv, lora_acc);
                }
            }

            if (lora_only_out) {
                lora_only_out[row] = lora_acc;
            }
            y_out[row] = std::fma(base_blk[i], f16_bits_to_f32(svh_f16[row]), lora_acc);
        }
    }
    return true;
}

// ----------------------------------------------------------------------------
// Phase-1 Loader Helpers (Header Detection, Path Resolution, Dequantization)
// ----------------------------------------------------------------------------
inline bool parse_prefer_int8_env_value(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') {
        return false;
    }
    auto ieq_char = [](char a, char b) noexcept {
        if (a >= 'A' && a <= 'Z') a = static_cast<char>(a - 'A' + 'a');
        return a == b;
    };
    if (v[0] == '1' && v[1] == '\0') return true;
    if (ieq_char(v[0], 't') && ieq_char(v[1], 'r') && ieq_char(v[2], 'u') &&
        ieq_char(v[3], 'e') && v[4] == '\0') return true;
    if (ieq_char(v[0], 'o') && ieq_char(v[1], 'n') && v[2] == '\0') return true;
    if (ieq_char(v[0], 'y') && ieq_char(v[1], 'e') && ieq_char(v[2], 's') && v[3] == '\0') return true;
    return false;
}

struct ResolvedAdapterPaths {
    std::filesystem::path config_dir;
    std::filesystem::path weights_path;
    bool is_explicit_file = false;
    bool is_int8_filename = false;
};

inline bool resolve_adapter_weights_path(
    const std::filesystem::path& input_path,
    bool prefer_int8,
    ResolvedAdapterPaths& out,
    std::string* err = nullptr)
{
    out = {};
    namespace fs = std::filesystem;
    if (fs::is_regular_file(input_path)) {
        out.weights_path = input_path;
        out.config_dir = input_path.has_parent_path() && !input_path.parent_path().empty()
            ? input_path.parent_path()
            : fs::path(".");
        out.is_explicit_file = true;
        out.is_int8_filename = input_path.filename().string().ends_with(".int8.safetensors");
        return true;
    }
    if (fs::is_directory(input_path)) {
        const fs::path ortho_path = input_path / std::string(kOrthoCleanFileName);
        const fs::path bf16_path  = input_path / std::string(kSourceFileName);
        const fs::path int8_path  = input_path / std::string(kPackedFileName);
        const bool has_ortho = fs::is_regular_file(ortho_path);
        const bool has_bf16  = fs::is_regular_file(bf16_path);
        const bool has_int8  = fs::is_regular_file(int8_path);
        out.config_dir = input_path;
        out.is_explicit_file = false;

        if (prefer_int8) {
            if (has_int8) {
                out.weights_path = int8_path;
                out.is_int8_filename = true;
                return true;
            }
            if (has_ortho) {
                out.weights_path = ortho_path;
                out.is_int8_filename = false;
                return true;
            }
            if (has_bf16) {
                out.weights_path = bf16_path;
                out.is_int8_filename = false;
                return true;
            }
        } else {
            if (has_ortho) {
                out.weights_path = ortho_path;
                out.is_int8_filename = false;
                return true;
            }
            if (has_bf16) {
                out.weights_path = bf16_path;
                out.is_int8_filename = false;
                return true;
            }
            if (has_int8) {
                out.weights_path = int8_path;
                out.is_int8_filename = true;
                return true;
            }
        }
        return detail::set_err(
            err,
            "none of " + std::string(kOrthoCleanFileName) + ", " +
            std::string(kSourceFileName) + ", or " + std::string(kPackedFileName) +
            " found in '" + input_path.string() + "'");
    }
    return detail::set_err(
        err,
        "adapter path does not exist or is neither a directory nor a regular file: '" +
        input_path.string() + "'");
}

inline bool is_int8_adapter_header(const SafetensorsHeaderView& header) noexcept {
    if (const auto it = header.metadata.find("schema");
        it != header.metadata.end() && it->second == kSchemaVersion) {
        return true;
    }
    bool has_a_int8 = false;
    bool has_a_scale = false;
    bool has_b_int8 = false;
    bool has_b_scale = false;
    bool has_rank_order = false;
    for (const auto& tv : header.tensors) {
        const auto ck = detail::classify_packed_key(tv.name);
        switch (ck.kind) {
            case detail::ClassifiedPackedKey::Kind::AInt8:     has_a_int8 = true; break;
            case detail::ClassifiedPackedKey::Kind::AScale:    has_a_scale = true; break;
            case detail::ClassifiedPackedKey::Kind::BInt8:     has_b_int8 = true; break;
            case detail::ClassifiedPackedKey::Kind::BScale:    has_b_scale = true; break;
            case detail::ClassifiedPackedKey::Kind::RankOrder: has_rank_order = true; break;
            default: break;
        }
    }
    return (has_a_int8 && has_a_scale) || has_a_int8 || has_b_int8 || has_a_scale || has_b_scale || has_rank_order;
}

inline bool read_scale_elem_f32(
    const SafetensorsTensorView& tv,
    size_t idx,
    float& out,
    std::string* err = nullptr)
{
    const size_t elem_bytes = dtype_nbytes(tv.dtype);
    if (elem_bytes == 0u || (idx + 1u) * elem_bytes > tv.nbytes()) {
        return detail::set_err(err, "lora_int8: scale index out of bounds for '" + tv.name + "'");
    }
    const uint8_t* ptr = tv.data + idx * elem_bytes;
    if (tv.dtype == TensorDType::F32) {
        std::memcpy(&out, ptr, 4u);
    } else if (tv.dtype == TensorDType::F16) {
        uint16_t h = 0;
        std::memcpy(&h, ptr, 2u);
        out = f16_bits_to_f32(h);
    } else if (tv.dtype == TensorDType::BF16) {
        uint16_t b = 0;
        std::memcpy(&b, ptr, 2u);
        out = bf16_bits_to_f32(b);
    } else {
        return detail::set_err(err, "lora_int8: unsupported scale dtype for '" + tv.name + "'");
    }
    if (!std::isfinite(out)) {
        return detail::set_err(err, "lora_int8: non-finite scale value in '" + tv.name + "'");
    }
    return true;
}

// Reconstructs full FP32 (A [r, d_in], B [d_out, r]) in the ORIGINAL rank order
// for both int8_per_rank and sensitivity_sliced_int8 modules.
inline bool dequantize_packed_module(
    const PackedLoraModuleView& mv,
    std::vector<float>& a_out,
    std::vector<float>& b_out,
    std::string* err = nullptr)
{
    a_out.clear();
    b_out.clear();
    const int64_t r     = mv.rank;
    const int64_t d_in  = mv.d_in;
    const int64_t d_out = mv.d_out;
    const int64_t k_hot = mv.bf16_ranks;
    const int64_t cold  = mv.int8_ranks;
    if (r < 1 || d_in < 1 || d_out < 1 || k_hot < 0 || cold < 0 || k_hot + cold != r) {
        return detail::set_err(err, "lora_int8: invalid module dimensions for '" + mv.module_name + "'");
    }

    const bool has_bf16 = (k_hot > 0);
    const bool has_int8 = (cold > 0);
    if (has_bf16 && (!mv.a_bf16 || !mv.b_bf16 || !mv.rank_order)) {
        return detail::set_err(err, "lora_int8: missing BF16 hot-rank tensors for '" + mv.module_name + "'");
    }
    if (has_int8 && (!mv.a_int8 || !mv.a_scale || !mv.b_int8 || !mv.b_scale)) {
        return detail::set_err(err, "lora_int8: missing INT8 cold-rank tensors for '" + mv.module_name + "'");
    }

    std::vector<int32_t> order(static_cast<size_t>(r));
    if (mv.rank_order != nullptr) {
        if (mv.rank_order->dtype != TensorDType::I32 || mv.rank_order->shape.size() != 1u ||
            mv.rank_order->shape[0] != r || mv.rank_order->nbytes() != static_cast<uint64_t>(r) * 4u) {
            return detail::set_err(err, "lora_int8: invalid rank_order tensor for '" + mv.module_name + "'");
        }
        std::vector<uint8_t> seen(static_cast<size_t>(r), 0u);
        for (int64_t p = 0; p < r; ++p) {
            int32_t orig_k = 0;
            std::memcpy(&orig_k, mv.rank_order->data + static_cast<size_t>(p) * 4u, 4u);
            if (orig_k < 0 || orig_k >= r || seen[static_cast<size_t>(orig_k)] != 0u) {
                return detail::set_err(err, "lora_int8: rank_order is not a valid permutation for '" + mv.module_name + "'");
            }
            seen[static_cast<size_t>(orig_k)] = 1u;
            order[static_cast<size_t>(p)] = orig_k;
        }
    } else {
        for (int64_t p = 0; p < r; ++p) {
            order[static_cast<size_t>(p)] = static_cast<int32_t>(p);
        }
    }

    a_out.assign(static_cast<size_t>(r) * static_cast<size_t>(d_in), 0.0f);
    b_out.assign(static_cast<size_t>(d_out) * static_cast<size_t>(r), 0.0f);

    if (has_bf16) {
        if (mv.a_bf16->dtype != TensorDType::BF16 || mv.b_bf16->dtype != TensorDType::BF16 ||
            mv.a_bf16->shape.size() != 2u || mv.b_bf16->shape.size() != 2u ||
            mv.a_bf16->shape[0] != k_hot || mv.a_bf16->shape[1] != d_in ||
            mv.b_bf16->shape[0] != d_out || mv.b_bf16->shape[1] != k_hot) {
            return detail::set_err(err, "lora_int8: hot BF16 tensor mismatch for '" + mv.module_name + "'");
        }
        for (int64_t p = 0; p < k_hot; ++p) {
            const size_t orig_k = static_cast<size_t>(order[static_cast<size_t>(p)]);
            const uint8_t* a_src = mv.a_bf16->data + static_cast<size_t>(p) * static_cast<size_t>(d_in) * 2u;
            float* a_dst = a_out.data() + orig_k * static_cast<size_t>(d_in);
            for (int64_t i = 0; i < d_in; ++i) {
                uint16_t bits = 0;
                std::memcpy(&bits, a_src + static_cast<size_t>(i) * 2u, 2u);
                a_dst[static_cast<size_t>(i)] = bf16_bits_to_f32(bits);
            }
        }
        for (int64_t o = 0; o < d_out; ++o) {
            const uint8_t* b_src = mv.b_bf16->data + static_cast<size_t>(o) * static_cast<size_t>(k_hot) * 2u;
            float* b_dst = b_out.data() + static_cast<size_t>(o) * static_cast<size_t>(r);
            for (int64_t p = 0; p < k_hot; ++p) {
                const size_t orig_k = static_cast<size_t>(order[static_cast<size_t>(p)]);
                uint16_t bits = 0;
                std::memcpy(&bits, b_src + static_cast<size_t>(p) * 2u, 2u);
                b_dst[orig_k] = bf16_bits_to_f32(bits);
            }
        }
    }

    if (has_int8) {
        if (mv.a_int8->dtype != TensorDType::I8 || mv.b_int8->dtype != TensorDType::I8 ||
            mv.a_int8->shape.size() != 2u || mv.b_int8->shape.size() != 2u ||
            mv.a_int8->shape[0] != cold || mv.a_int8->shape[1] != d_in ||
            mv.b_int8->shape[0] != d_out || mv.b_int8->shape[1] != cold) {
            return detail::set_err(err, "lora_int8: cold INT8 tensor mismatch for '" + mv.module_name + "'");
        }
        const int8_t* a_i8 = reinterpret_cast<const int8_t*>(mv.a_int8->data);
        const int8_t* b_i8 = reinterpret_cast<const int8_t*>(mv.b_int8->data);

        for (int64_t c = 0; c < cold; ++c) {
            float a_sc = 0.0f;
            if (!read_scale_elem_f32(*mv.a_scale, static_cast<size_t>(c), a_sc, err)) {
                return false;
            }
            const size_t orig_k = static_cast<size_t>(order[static_cast<size_t>(k_hot + c)]);
            const int8_t* a_src = a_i8 + static_cast<size_t>(c) * static_cast<size_t>(d_in);
            float* a_dst = a_out.data() + orig_k * static_cast<size_t>(d_in);
            for (int64_t i = 0; i < d_in; ++i) {
                a_dst[static_cast<size_t>(i)] = static_cast<float>(a_src[static_cast<size_t>(i)]) * a_sc;
            }
        }

        if (mv.b_scale_groups > 0) {
            if ((cold % mv.b_scale_groups) != 0) {
                return detail::set_err(err, "lora_int8: invalid group count for '" + mv.module_name + "'");
            }
            const int64_t gs = cold / mv.b_scale_groups;
            for (int64_t o = 0; o < d_out; ++o) {
                const int8_t* b_src = b_i8 + static_cast<size_t>(o) * static_cast<size_t>(cold);
                float* b_dst = b_out.data() + static_cast<size_t>(o) * static_cast<size_t>(r);
                for (int64_t g = 0; g < mv.b_scale_groups; ++g) {
                    float b_sc = 0.0f;
                    const size_t sc_idx = static_cast<size_t>(o * mv.b_scale_groups + g);
                    if (!read_scale_elem_f32(*mv.b_scale, sc_idx, b_sc, err)) {
                        return false;
                    }
                    const int64_t c0 = g * gs;
                    for (int64_t j = 0; j < gs; ++j) {
                        const int64_t c = c0 + j;
                        const size_t orig_k = static_cast<size_t>(order[static_cast<size_t>(k_hot + c)]);
                        b_dst[orig_k] = static_cast<float>(b_src[static_cast<size_t>(c)]) * b_sc;
                    }
                }
            }
        } else if (mv.b_scale_axis == BScaleAxis::Rank) {
            std::vector<float> b_scales(static_cast<size_t>(cold));
            for (int64_t c = 0; c < cold; ++c) {
                if (!read_scale_elem_f32(*mv.b_scale, static_cast<size_t>(c), b_scales[static_cast<size_t>(c)], err)) {
                    return false;
                }
            }
            for (int64_t o = 0; o < d_out; ++o) {
                const int8_t* b_src = b_i8 + static_cast<size_t>(o) * static_cast<size_t>(cold);
                float* b_dst = b_out.data() + static_cast<size_t>(o) * static_cast<size_t>(r);
                for (int64_t c = 0; c < cold; ++c) {
                    const size_t orig_k = static_cast<size_t>(order[static_cast<size_t>(k_hot + c)]);
                    b_dst[orig_k] = static_cast<float>(b_src[static_cast<size_t>(c)]) * b_scales[static_cast<size_t>(c)];
                }
            }
        } else {
            for (int64_t o = 0; o < d_out; ++o) {
                float b_sc = 0.0f;
                if (!read_scale_elem_f32(*mv.b_scale, static_cast<size_t>(o), b_sc, err)) {
                    return false;
                }
                const int8_t* b_src = b_i8 + static_cast<size_t>(o) * static_cast<size_t>(cold);
                float* b_dst = b_out.data() + static_cast<size_t>(o) * static_cast<size_t>(r);
                for (int64_t c = 0; c < cold; ++c) {
                    const size_t orig_k = static_cast<size_t>(order[static_cast<size_t>(k_hot + c)]);
                    b_dst[orig_k] = static_cast<float>(b_src[static_cast<size_t>(c)]) * b_sc;
                }
            }
        }
    }

    return true;
}

// ----------------------------------------------------------------------------
// W7-16: Native K1s_int8 Device-Ready 3-Slot Packer (Pure C++20, Zero HIP/CUDA)
//
// Matches nefon/include/nemochonk_v7_rdna3_kernels.cuh exact layouts for both
//   - launch_k1s_int8_sudot4   (M = 1..4, v_dot4_i32_iu8)
//   - launch_k1s_int8_wmma_iu8 (M = 8..16, v_wmma_i32_16x16x16_iu8)
//
// Unified R = 160 = 5 x 32-element rank groups:
//   Slot 0: groups 0..1 (ranks   0..63, cap = 64)
//   Slot 1: group  2    (ranks  64..95, cap = 32)
//   Slot 2: groups 3..4 (ranks  96..159, cap = 64)
//
// B_q8 is stored row-major [N_out, 160] (reinterpretable as [N_out, 40] LE int32).
// scale_b_f16 is stored row-major [N_out, 5] IEEE FP16 bits, absorbing each slot's
// effective_scale cleanly into its rank-group scales.
// Optional Dual-INT8 top-32 residual (Slot 0, group 0):
//   b_hi_q8[N_out, 32] (LE int32 [N_out, 8]) + b_hi_scales_f16[N_out]
//   (maps to K1sSudot4Params::B_lo_q8 / B_lo_sc_f16).
// ----------------------------------------------------------------------------
inline constexpr int kK1sSlotRankCaps[3]    = {64, 32, 64};
inline constexpr int kK1sSlotGroupOffs[3]   = {0,  2,  3};
inline constexpr int kK1sSlotGroupCounts[3] = {2,  1,  2};

struct K1sSlotInput {
    int64_t rank = 0;               // 0 = empty slot; else 1..slot_cap (64, 32, 64)
    int64_t n_out = 0;              // Must match target n_out when rank > 0
    int64_t in_dim = 0;             // Optional input dim (used for full A+B VRAM accounting)
    float   effective_scale = 1.0f; // Absorbed cleanly into this slot's rank-group scales

    // Source A: already-quantized INT8 B [n_out, rank] row-major
    const int8_t*   b_q8 = nullptr;
    const uint16_t* b_scales_f16 = nullptr; // optional IEEE FP16 scales
    const float*    b_scales_f32 = nullptr; // optional exact FP32 scales (preferred when non-null)
    uint8_t         b_scale_mode = 0u;      // 0=PerRank [rank], 1=PerRow [n_out], 2=PerGroup [n_out, rank/gs]
    int64_t         b_group_size = 0;       // required when b_scale_mode == 2

    // Source B: FP32 B ([n_out, rank] when !b_f32_transposed, else [rank, n_out])
    const float* b_f32 = nullptr;
    bool         b_f32_transposed = false;

    // Optional Dual-INT8 low residual for Slot 0 group 0 ([n_out, 32] + [n_out])
    const int8_t*   b_hi_q8 = nullptr;
    const uint16_t* b_hi_scales_f16 = nullptr;
};

// Duck-typed adapter from SwiftLoRAAdapter::TargetPair (no header coupling!).
template <typename TargetPairT>
inline K1sSlotInput k1s_slot_from_target_pair(const TargetPairT& tp, float effective_scale) noexcept {
    K1sSlotInput in;
    in.rank = static_cast<int64_t>(tp.rank);
    in.n_out = static_cast<int64_t>(tp.out_dim);
    in.in_dim = static_cast<int64_t>(tp.in_dim);
    in.effective_scale = effective_scale;
    if (tp.int8_payload.valid() && tp.int8_payload.bf16_ranks == 0) {
        in.b_q8 = tp.int8_payload.b_q8.data();
        in.b_scales_f16 = tp.int8_payload.b_scales_f16.data();
        in.b_scales_f32 = tp.int8_payload.b_scales_f32.empty()
            ? nullptr
            : tp.int8_payload.b_scales_f32.data();
        in.b_scale_mode = static_cast<uint8_t>(tp.int8_payload.b_scale_mode);
        in.b_group_size = static_cast<int64_t>(tp.int8_payload.rank_group_size);
        if (!tp.int8_payload.b_hi_q8.empty() && !tp.int8_payload.b_hi_scales_f16.empty()) {
            in.b_hi_q8 = tp.int8_payload.b_hi_q8.data();
            in.b_hi_scales_f16 = tp.int8_payload.b_hi_scales_f16.data();
        }
    } else if (!tp.b.empty()) {
        in.b_f32 = tp.b.data();
        in.b_f32_transposed = tp.b_transposed;
    }
    return in;
}

struct K1sInt8Packed3SlotTarget {
    int64_t n_out = 0;
    std::array<int64_t, 3> slot_ranks = {0, 0, 0};
    std::array<int64_t, 3> slot_in_dims = {0, 0, 0};
    std::array<float, 3>   slot_effective_scales = {0.0f, 0.0f, 0.0f};
    bool has_dual_hi = false;

    // Unified device-ready buffers (matching K1sSudot4Params / K1sWmmaIu8Params):
    std::vector<int8_t>   b_q8;        // [n_out * 160] row-major (40 int32/row)
    std::vector<uint16_t> scale_b_f16; // [n_out * 5]   row-major IEEE FP16 bits

    // Optional Dual-INT8 residual on Slot 0 group 0 (top-32 modes):
    std::vector<int8_t>   b_hi_q8;         // [n_out * 32] (8 int32/row)
    std::vector<uint16_t> b_hi_scales_f16; // [n_out] IEEE FP16 bits

    // Companion A-side byte accounting for full 3-slot VRAM reporting
    uint64_t a_int8_bytes  = 0u;
    uint64_t a_scale_bytes = 0u;

    const int32_t* b_q8_as_i32() const noexcept {
        return b_q8.empty() ? nullptr : reinterpret_cast<const int32_t*>(b_q8.data());
    }
    const int32_t* b_hi_q8_as_i32() const noexcept {
        return b_hi_q8.empty() ? nullptr : reinterpret_cast<const int32_t*>(b_hi_q8.data());
    }

    uint64_t b_vram_bytes() const noexcept {
        return static_cast<uint64_t>(b_q8.size())
             + static_cast<uint64_t>(scale_b_f16.size()) * sizeof(uint16_t)
             + static_cast<uint64_t>(b_hi_q8.size())
             + static_cast<uint64_t>(b_hi_scales_f16.size()) * sizeof(uint16_t);
    }

    // Total device VRAM bytes for this packed 3-slot target (B + companion INT8 A + F16 A scales).
    uint64_t vram_bytes() const noexcept {
        return b_vram_bytes() + a_int8_bytes + a_scale_bytes;
    }

    // BF16 3-slot baseline for the same active target shapes (or explicit total_baseline_rank,
    // e.g. 192 for 3 x r=64 Core-v6 adapters packed into unified R=160).
    uint64_t bf16_3slot_baseline_bytes(int64_t override_total_rank = 0) const noexcept {
        uint64_t total = 0u;
        if (override_total_rank > 0) {
            int64_t ref_in = 0;
            for (int s = 0; s < 3; ++s) {
                if (slot_in_dims[s] > 0) { ref_in = slot_in_dims[s]; break; }
            }
            return static_cast<uint64_t>(2 * override_total_rank * (ref_in + n_out));
        }
        for (int s = 0; s < 3; ++s) {
            if (slot_ranks[s] <= 0) continue;
            total += static_cast<uint64_t>(2 * slot_ranks[s] * (slot_in_dims[s] + n_out));
        }
        return total;
    }

    double vram_savings_ratio(int64_t override_total_rank = 0) const noexcept {
        const uint64_t base = bf16_3slot_baseline_bytes(override_total_rank);
        if (base == 0u) return 0.0;
        const uint64_t packed = vram_bytes();
        return (packed <= base) ? (1.0 - static_cast<double>(packed) / static_cast<double>(base)) : 0.0;
    }

    // Packs up to 3 TargetPair slots into unified R=160 (64 + 32 + 64) K1s_int8 layout.
    static bool build(
        int64_t target_n_out,
        const std::array<K1sSlotInput, 3>& slots,
        K1sInt8Packed3SlotTarget& out,
        std::string* err = nullptr)
    {
        out = {};
        if (target_n_out <= 0) {
            return detail::set_err(err, "K1sInt8Packed3SlotTarget: n_out must be > 0");
        }
        out.n_out = target_n_out;
        out.b_q8.assign(static_cast<size_t>(target_n_out) * static_cast<size_t>(kK1sTotalRank), 0);
        out.scale_b_f16.assign(static_cast<size_t>(target_n_out) * static_cast<size_t>(kK1sNumGroups), 0u);

        for (int s = 0; s < 3; ++s) {
            const K1sSlotInput& sl = slots[static_cast<size_t>(s)];
            if (sl.rank == 0) {
                continue;
            }
            if (sl.rank < 0 || sl.rank > kK1sSlotRankCaps[s]) {
                return detail::set_err(
                    err,
                    "K1sInt8Packed3SlotTarget: slot " + std::to_string(s) +
                    " rank " + std::to_string(sl.rank) + " exceeds cap " +
                    std::to_string(kK1sSlotRankCaps[s]));
            }
            if (sl.n_out != target_n_out) {
                return detail::set_err(
                    err,
                    "K1sInt8Packed3SlotTarget: slot " + std::to_string(s) +
                    " n_out mismatch (got " + std::to_string(sl.n_out) +
                    ", expected " + std::to_string(target_n_out) + ")");
            }
            if (!std::isfinite(sl.effective_scale)) {
                return detail::set_err(
                    err,
                    "K1sInt8Packed3SlotTarget: slot " + std::to_string(s) +
                    " has non-finite effective_scale");
            }
            const bool has_i8 = (sl.b_q8 != nullptr);
            const bool has_f32 = (sl.b_f32 != nullptr);
            if (!has_i8 && !has_f32) {
                return detail::set_err(
                    err,
                    "K1sInt8Packed3SlotTarget: slot " + std::to_string(s) +
                    " has neither b_q8 nor b_f32 source data");
            }
            if (has_i8) {
                if (!sl.b_scales_f16 && !sl.b_scales_f32) {
                    return detail::set_err(
                        err,
                        "K1sInt8Packed3SlotTarget: slot " + std::to_string(s) +
                        " b_q8 requires b_scales_f16 or b_scales_f32");
                }
                if (sl.b_scale_mode == 2u) {
                    if (sl.b_group_size <= 0 || (sl.rank % sl.b_group_size) != 0) {
                        return detail::set_err(
                            err,
                            "K1sInt8Packed3SlotTarget: slot " + std::to_string(s) +
                            " invalid PerGroup b_group_size=" + std::to_string(sl.b_group_size));
                    }
                } else if (sl.b_scale_mode > 2u) {
                    return detail::set_err(
                        err,
                        "K1sInt8Packed3SlotTarget: slot " + std::to_string(s) +
                        " unsupported b_scale_mode");
                }
            }

            out.slot_ranks[static_cast<size_t>(s)] = sl.rank;
            out.slot_in_dims[static_cast<size_t>(s)] = std::max<int64_t>(0, sl.in_dim);
            out.slot_effective_scales[static_cast<size_t>(s)] = sl.effective_scale;
            if (sl.in_dim > 0) {
                out.a_int8_bytes += static_cast<uint64_t>(sl.rank * sl.in_dim);
                out.a_scale_bytes += static_cast<uint64_t>(sl.rank) * sizeof(uint16_t);
            }

            const int g_off = kK1sSlotGroupOffs[s];
            const int g_cnt = kK1sSlotGroupCounts[s];
            const bool direct_group32 =
                has_i8 && (sl.b_scale_mode == 2u) && (sl.b_group_size == kK1sGroupSize);

            auto read_slot_scale = [&](int64_t o, int64_t k, int64_t lg) -> float {
                size_t idx = 0u;
                if (sl.b_scale_mode == 0u) {
                    idx = static_cast<size_t>(k);
                } else if (sl.b_scale_mode == 1u) {
                    idx = static_cast<size_t>(o);
                } else {
                    const int64_t ng = sl.rank / sl.b_group_size;
                    const int64_t sg = (sl.b_group_size == kK1sGroupSize) ? lg : (k / sl.b_group_size);
                    idx = static_cast<size_t>(o * ng + sg);
                }
                return sl.b_scales_f32 ? sl.b_scales_f32[idx] : f16_bits_to_f32(sl.b_scales_f16[idx]);
            };

            std::array<float, kK1sGroupSize> grp_f32{};
            for (int64_t o = 0; o < target_n_out; ++o) {
                for (int lg = 0; lg < g_cnt; ++lg) {
                    const int g = g_off + lg;
                    const int64_t k0 = static_cast<int64_t>(lg) * kK1sGroupSize;
                    if (k0 >= sl.rank) {
                        // Entire 32-rank group is unused -> remains zero-padded
                        continue;
                    }
                    const int64_t k_cnt = std::min<int64_t>(kK1sGroupSize, sl.rank - k0);
                    int8_t* dst_q = out.b_q8.data()
                        + static_cast<size_t>(o) * static_cast<size_t>(kK1sTotalRank)
                        + static_cast<size_t>(g) * static_cast<size_t>(kK1sGroupSize);
                    uint16_t& dst_sc = out.scale_b_f16[
                        static_cast<size_t>(o) * static_cast<size_t>(kK1sNumGroups) + static_cast<size_t>(g)];

                    if (direct_group32 && k_cnt == kK1sGroupSize) {
                        // Zero-requant exact copy of INT8 payload, absorbing effective_scale into FP16 group scale
                        const int8_t* src_q = sl.b_q8
                            + static_cast<size_t>(o) * static_cast<size_t>(sl.rank)
                            + static_cast<size_t>(k0);
                        std::memcpy(dst_q, src_q, static_cast<size_t>(kK1sGroupSize));
                        const float raw_sc = read_slot_scale(o, k0, lg);
                        if (!std::isfinite(raw_sc)) {
                            return detail::set_err(err, "K1sInt8Packed3SlotTarget: non-finite B scale");
                        }
                        dst_sc = f32_to_f16_bits_clamped(raw_sc * sl.effective_scale);
                    } else {
                        grp_f32.fill(0.0f);
                        for (int64_t j = 0; j < k_cnt; ++j) {
                            const int64_t k = k0 + j;
                            float val = 0.0f;
                            if (has_i8) {
                                const int8_t q = sl.b_q8[static_cast<size_t>(o * sl.rank + k)];
                                const float raw_sc = read_slot_scale(o, k, lg);
                                if (!std::isfinite(raw_sc)) {
                                    return detail::set_err(err, "K1sInt8Packed3SlotTarget: non-finite B scale");
                                }
                                val = static_cast<float>(q) * raw_sc * sl.effective_scale;
                            } else {
                                const float raw_b = sl.b_f32_transposed
                                    ? sl.b_f32[static_cast<size_t>(k * target_n_out + o)]
                                    : sl.b_f32[static_cast<size_t>(o * sl.rank + k)];
                                if (!std::isfinite(raw_b)) {
                                    return detail::set_err(err, "K1sInt8Packed3SlotTarget: non-finite B weight");
                                }
                                val = raw_b * sl.effective_scale;
                            }
                            grp_f32[static_cast<size_t>(j)] = val;
                        }
                        const float qsc = quantize_slice_sym_i8(grp_f32.data(), dst_q, kK1sGroupSize);
                        dst_sc = f32_to_f16_bits_clamped(qsc);
                        // Ensure exact zero scale when slice is identically zero
                        bool all_zero = true;
                        for (int j = 0; j < kK1sGroupSize; ++j) {
                            if (dst_q[j] != 0) { all_zero = false; break; }
                        }
                        if (all_zero) dst_sc = 0u;
                    }
                }
            }

            // Optional Dual-INT8 top-32 residual on Slot 0, group 0
            if (s == 0 && (sl.b_hi_q8 != nullptr || sl.b_hi_scales_f16 != nullptr)) {
                if (!sl.b_hi_q8 || !sl.b_hi_scales_f16) {
                    return detail::set_err(
                        err,
                        "K1sInt8Packed3SlotTarget: slot 0 Dual-INT8 requires both b_hi_q8 and b_hi_scales_f16");
                }
                out.has_dual_hi = true;
                out.b_hi_q8.resize(static_cast<size_t>(target_n_out) * static_cast<size_t>(kK1sGroupSize));
                out.b_hi_scales_f16.resize(static_cast<size_t>(target_n_out));
                std::memcpy(
                    out.b_hi_q8.data(),
                    sl.b_hi_q8,
                    static_cast<size_t>(target_n_out) * static_cast<size_t>(kK1sGroupSize));
                for (int64_t o = 0; o < target_n_out; ++o) {
                    const float hi_sc = f16_bits_to_f32(sl.b_hi_scales_f16[static_cast<size_t>(o)]);
                    out.b_hi_scales_f16[static_cast<size_t>(o)] =
                        f32_to_f16_bits_clamped(hi_sc * sl.effective_scale);
                }
            }
        }

        return true;
    }
};

} // namespace lora_int8
} // namespace nemochonk
} // namespace hf
