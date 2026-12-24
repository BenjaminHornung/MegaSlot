#pragma once

// W12-3: MoE Router Thermodynamics overlay loader, validator, specialist
// Cosine-Gate protection (Packet #15 T10-T11), and zero-overhead boot-time
// router weight-folding helpers.
//
// Modell Gap-C production schema: moe_router_thermo_v1
//   - 28 MoE layers x E in {352, 512} experts (top-k=10)
//   - router.thermo.bias_bf16    : [28, E] BF16  (28,672 B for E=512; 19,712 B for E=352)
//   - router.thermo.inv_tau_fp32 : [28]    F32   (112 B)
//   - Exact payload budget       : 28,784 B for E=512 (19,824 B for E=352)
//
// Exact runtime epilogue:
//   z_out[e] = (z_raw[e] + b_e) * inv_tau_l
//
// Zero-overhead boot-time weight fold:
//   W'[e, d] = inv_tau_l * W[e, d]
//   b'[e]    = (b_orig[e] + b_e) * inv_tau_l
//   -> 0.000 ms runtime overhead in router GEMV.
//
// Packet #15 T10-T11 Specialist Cosine-Gate protection:
//   Exact MSE-optimal weight for hot generalist (var v1, offset delta from
//   specialist target) vs cold specialist (var v2) is
//     w* = (v1 + delta^2) / (v1 + v2 + delta^2).
//   Pure reliability bias hurts rare specialists whenever |delta| > 0.2148
//   (clamped cap kSpecialistDeltaMax = 0.215). Experts exceeding |delta| > 0.215
//   (or below the equivalent cosine similarity threshold) have b_e gated to 0.
//
// Packet #15 Post-Top-k Wiener Gate (Opus 5.6 verified theorem `wiener_gate_optimal`):
//   Exact Bayes-optimal shrinkage of the Top-k MIXING weights (c = 1, v_0 = ||f_e||^2):
//     w_e' = w_e * (1.0f / (1.0f + v_e / f_norm2_e))  ==  w_e * f_norm2_e / (f_norm2_e + v_e)
//   Applied STRICTLY AFTER Top-k selection, on the mixing weights only. Biasing the
//   selection key / logits instead hurts specialist experts (+15.8% to +39.4% error)!
//
// Header-only C++20, stdlib + env_compat.hpp, hipcc-safe, zero JsonValue.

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

#include "env_compat.hpp"

// Host + device annotation for the Post-Top-k Wiener gate helpers (same inline body is
// called from CUDA/HIP router kernels and from the CPU unit test, see q4_0_planar.hpp).
#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__HIP__)
#define ROUTER_THERMO_HD __host__ __device__
#else
#define ROUTER_THERMO_HD
#endif

namespace hf::nemochonk::router_thermo {

// =============================================================================
// Schema & Exact Byte-Budget Constants
// =============================================================================

inline constexpr std::string_view kSchemaId = "moe_router_thermo_v1";
inline constexpr std::string_view kBiasTensorKey = "router.thermo.bias_bf16";
inline constexpr std::string_view kInvTauTensorKey = "router.thermo.inv_tau_fp32";

inline constexpr std::size_t kNumMoeLayers = 28u;
inline constexpr std::size_t kNumExpertsCompact = 352u;
inline constexpr std::size_t kNumExpertsDefault = 512u;
inline constexpr std::size_t kTopK = 10u;

inline constexpr std::size_t kInvTauFp32Bytes = kNumMoeLayers * sizeof(float);  // 112 B

inline constexpr std::size_t kCompactBiasElements = kNumMoeLayers * kNumExpertsCompact;       // 9,856
inline constexpr std::size_t kCompactBiasBf16Bytes = kCompactBiasElements * sizeof(uint16_t); // 19,712 B
inline constexpr std::size_t kCompactTotalPayloadBytes =
    kCompactBiasBf16Bytes + kInvTauFp32Bytes;                                                 // 19,824 B

inline constexpr std::size_t kDefaultBiasElements = kNumMoeLayers * kNumExpertsDefault;       // 14,336
inline constexpr std::size_t kDefaultBiasBf16Bytes = kDefaultBiasElements * sizeof(uint16_t); // 28,672 B
inline constexpr std::size_t kDefaultTotalPayloadBytes =
    kDefaultBiasBf16Bytes + kInvTauFp32Bytes;                                                 // 28,784 B

static_assert(kInvTauFp32Bytes == 112u, "inv_tau FP32 byte budget must be 112 B");
static_assert(kDefaultBiasBf16Bytes == 28672u, "E=512 BF16 bias byte budget must be 28,672 B");
static_assert(kDefaultTotalPayloadBytes == 28784u, "E=512 total payload byte budget must be 28,784 B");
static_assert(kCompactBiasBf16Bytes == 19712u, "E=352 BF16 bias byte budget must be 19,712 B");
static_assert(kCompactTotalPayloadBytes == 19824u, "E=352 total payload byte budget must be 19,824 B");

// Hard safety bounds matching Modell's MoERouterThermoConfig.
inline constexpr float kInvTauMinDefault = 0.5f;
inline constexpr float kInvTauMaxDefault = 2.0f;
inline constexpr float kCBiasMaxDefault = 1.5f;
inline constexpr double kHighConfMarginDefault = 9.0;       // nats; exp(9) ~= 8103:1
inline constexpr double kHighConfShiftMaxPpDefault = 0.2;   // percentage points

// Packet #15 T10-T11 Specialist Cosine-Gate protection cap.
inline constexpr float kSpecialistDeltaExactCrossover = 0.2148f;
inline constexpr float kSpecialistDeltaMax = 0.215f;
inline constexpr float kSpecialistMinCosSim =
    1.0f - 0.5f * kSpecialistDeltaMax * kSpecialistDeltaMax;  // ~= 0.9768875f

inline constexpr std::size_t kMaxSafetensorsHeaderBytes = 64u * 1024u * 1024u;
inline constexpr std::size_t kMaxOverlayFileBytes =
    8u + kMaxSafetensorsHeaderBytes + kDefaultTotalPayloadBytes;

// =============================================================================
// BF16 / FP32 Conversion & Bit Validation Helpers
// =============================================================================

inline bool is_supported_expert_count(std::size_t num_experts) noexcept {
    return num_experts == kNumExpertsCompact || num_experts == kNumExpertsDefault;
}

inline std::size_t expected_bias_bytes(std::size_t num_experts) noexcept {
    return kNumMoeLayers * num_experts * sizeof(uint16_t);
}

inline std::size_t expected_payload_bytes(std::size_t num_experts) noexcept {
    return expected_bias_bytes(num_experts) + kInvTauFp32Bytes;
}

inline bool bf16_is_finite(uint16_t bits) noexcept {
    // IEEE-754 BF16 shares FP32's 8-bit exponent at bits [14:7].
    return (bits & 0x7F80u) != 0x7F80u;
}

inline float bf16_to_f32(uint16_t bits) noexcept {
    const uint32_t fbits = static_cast<uint32_t>(bits) << 16;
    float out = 0.0f;
    std::memcpy(&out, &fbits, sizeof(float));
    return out;
}

inline uint16_t f32_to_bf16_rne(float v) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(uint32_t));
    // Preserve NaN as canonical quiet BF16 NaN.
    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u) {
        return 0x7FC0u;
    }
    const uint32_t lsb = (bits >> 16) & 1u;
    const uint32_t rounding_bias = 0x00007FFFu + lsb;
    return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}

inline uint16_t read_u16_le(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t read_u32_le(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline uint64_t read_u64_le(const uint8_t* p) noexcept {
    uint64_t v = 0u;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(p[i]) << (8 * i);
    }
    return v;
}

inline float read_f32_le(const uint8_t* p) noexcept {
    const uint32_t bits = read_u32_le(p);
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

inline void append_u16_le(std::vector<uint8_t>& out, uint16_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}

inline void append_f32_le(std::vector<uint8_t>& out, float v) {
    uint32_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(uint32_t));
    for (int i = 0; i < 4; ++i) {
        out.push_back(static_cast<uint8_t>((bits >> (8 * i)) & 0xFFu));
    }
}

// =============================================================================
// Data Structures & Validation Policy
// =============================================================================

struct ValidationPolicy {
    float inv_tau_min = kInvTauMinDefault;
    float inv_tau_max = kInvTauMaxDefault;
    double high_conf_margin = kHighConfMarginDefault;
    double high_conf_shift_max_pp = kHighConfShiftMaxPpDefault;
    float specialist_delta_max = kSpecialistDeltaMax;
    bool require_non_positive_bias = true;
    // When true, validator also fails closed if any |bias_bf16| > specialist_delta_max.
    bool enforce_bias_delta_cap = false;
};

struct RouterThermoOverlay {
    std::size_t num_layers = kNumMoeLayers;
    std::size_t num_experts = kNumExpertsDefault;
    std::vector<uint16_t> bias_bf16;                  // [num_layers * num_experts]
    std::array<float, kNumMoeLayers> inv_tau_fp32{};  // [28]
    double high_conf_specialist_shift_pp = 0.0;
    std::size_t specialist_gated_count = 0u;

    std::size_t bias_bytes() const noexcept {
        return bias_bf16.size() * sizeof(uint16_t);
    }

    std::size_t inv_tau_bytes() const noexcept {
        return inv_tau_fp32.size() * sizeof(float);
    }

    std::size_t payload_bytes() const noexcept {
        return bias_bytes() + inv_tau_bytes();
    }

    const uint16_t* bias_row(std::size_t layer) const noexcept {
        if (layer >= num_layers || bias_bf16.size() != num_layers * num_experts) {
            return nullptr;
        }
        return bias_bf16.data() + layer * num_experts;
    }

    uint16_t* bias_row_mut(std::size_t layer) noexcept {
        if (layer >= num_layers || bias_bf16.size() != num_layers * num_experts) {
            return nullptr;
        }
        return bias_bf16.data() + layer * num_experts;
    }

    float inv_tau(std::size_t layer) const noexcept {
        return (layer < kNumMoeLayers) ? inv_tau_fp32[layer] : 1.0f;
    }
};

// =============================================================================
// Opt-in Environment Toggle (default OFF, MEGASLOT_* overrides NEFON_*)
// =============================================================================

struct RouterThermoEnvConfig {
    bool enabled = false;
    bool valid = true;
    std::string path{};
    std::string error{};
};

namespace detail {

inline char ascii_lower(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

inline bool iequals_sv(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (ascii_lower(a[i]) != ascii_lower(b[i])) return false;
    }
    return true;
}

inline std::string_view trim_ascii_ws(std::string_view s) noexcept {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n')) {
        s.remove_prefix(1);
    }
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) {
        s.remove_suffix(1);
    }
    return s;
}

inline bool ends_with_ci(std::string_view s, std::string_view suffix) noexcept {
    if (s.size() < suffix.size()) return false;
    return iequals_sv(s.substr(s.size() - suffix.size()), suffix);
}

inline void set_err(std::string* err, std::string_view msg) {
    if (err != nullptr) {
        err->assign(msg.data(), msg.size());
    }
}

// Numerically stable FP64 sigmoid matching torch.sigmoid.
inline double sigmoid_f64(double x) noexcept {
    if (x >= 0.0) {
        const double z = std::exp(-x);
        return 1.0 / (1.0 + z);
    }
    const double z = std::exp(x);
    return z / (1.0 + z);
}

// Strict, zero-dependency JSON parser tailored for safetensors headers.
// Avoids JsonValue completely so this header stays hipcc-safe.
class SafetensorsHeaderParser {
public:
    struct TensorEntry {
        bool seen = false;
        std::string dtype{};
        std::vector<uint64_t> shape{};
        bool has_offsets = false;
        uint64_t begin = 0u;
        uint64_t end = 0u;
    };

    struct ParsedHeader {
        TensorEntry bias{};
        TensorEntry inv_tau{};
        std::vector<std::string> extra_keys{};
    };

    explicit SafetensorsHeaderParser(std::string_view json) noexcept : src_(json) {}

    bool parse(ParsedHeader& out, std::string* err) {
        skip_ws();
        if (!consume('{')) {
            set_err(err, "safetensors header must start with '{'");
            return false;
        }
        skip_ws();
        if (consume('}')) {
            skip_ws();
            if (pos_ != src_.size()) {
                set_err(err, "safetensors header has trailing bytes");
                return false;
            }
            return true;
        }

        std::vector<std::string> seen_keys;
        for (;;) {
            skip_ws();
            std::string key;
            if (!parse_string(key, err)) return false;
            if (std::find(seen_keys.begin(), seen_keys.end(), key) != seen_keys.end()) {
                set_err(err, "safetensors header has duplicate top-level key");
                return false;
            }
            seen_keys.push_back(key);

            skip_ws();
            if (!consume(':')) {
                set_err(err, "safetensors header missing ':' after key");
                return false;
            }
            skip_ws();

            if (key == "__metadata__") {
                if (!skip_value(0, err)) return false;
            } else if (key == kBiasTensorKey) {
                if (!parse_tensor_entry(out.bias, err)) return false;
            } else if (key == kInvTauTensorKey) {
                if (!parse_tensor_entry(out.inv_tau, err)) return false;
            } else {
                out.extra_keys.push_back(key);
                if (!skip_value(0, err)) return false;
            }

            skip_ws();
            if (consume(',')) continue;
            if (consume('}')) break;
            set_err(err, "safetensors header expected ',' or '}'");
            return false;
        }

        skip_ws();
        if (pos_ != src_.size()) {
            set_err(err, "safetensors header has trailing bytes after '}'");
            return false;
        }
        return true;
    }

private:
    static constexpr int kMaxDepth = 16;

    std::string_view src_;
    std::size_t pos_ = 0u;

    void skip_ws() noexcept {
        while (pos_ < src_.size()) {
            const char c = src_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    bool consume(char expected) noexcept {
        if (pos_ < src_.size() && src_[pos_] == expected) {
            ++pos_;
            return true;
        }
        return false;
    }

    static bool is_hex_digit(char c) noexcept {
        return (c >= '0' && c <= '9') ||
               (c >= 'a' && c <= 'f') ||
               (c >= 'A' && c <= 'F');
    }

    bool parse_string(std::string& out, std::string* err) {
        out.clear();
        if (!consume('"')) {
            set_err(err, "safetensors header expected JSON string");
            return false;
        }
        while (pos_ < src_.size()) {
            const unsigned char uc = static_cast<unsigned char>(src_[pos_++]);
            if (uc == '"') return true;
            if (uc < 0x20u) {
                set_err(err, "safetensors header string contains unescaped control character");
                return false;
            }
            if (uc == '\\') {
                if (pos_ >= src_.size()) {
                    set_err(err, "safetensors header truncated escape sequence");
                    return false;
                }
                const char esc = src_[pos_++];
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
                        if (pos_ + 4u > src_.size()) {
                            set_err(err, "safetensors header truncated unicode escape");
                            return false;
                        }
                        uint32_t code = 0u;
                        for (int i = 0; i < 4; ++i) {
                            const char h = src_[pos_++];
                            if (!is_hex_digit(h)) {
                                set_err(err, "safetensors header invalid unicode escape");
                                return false;
                            }
                            code <<= 4;
                            if (h >= '0' && h <= '9') code |= static_cast<uint32_t>(h - '0');
                            else if (h >= 'a' && h <= 'f') code |= static_cast<uint32_t>(10 + h - 'a');
                            else code |= static_cast<uint32_t>(10 + h - 'A');
                        }
                        if (code < 0x80u) {
                            out.push_back(static_cast<char>(code));
                        } else if (code < 0x800u) {
                            out.push_back(static_cast<char>(0xC0u | (code >> 6)));
                            out.push_back(static_cast<char>(0x80u | (code & 0x3Fu)));
                        } else {
                            out.push_back(static_cast<char>(0xE0u | (code >> 12)));
                            out.push_back(static_cast<char>(0x80u | ((code >> 6) & 0x3Fu)));
                            out.push_back(static_cast<char>(0x80u | (code & 0x3Fu)));
                        }
                        break;
                    }
                    default:
                        set_err(err, "safetensors header invalid JSON escape sequence");
                        return false;
                }
            } else {
                out.push_back(static_cast<char>(uc));
            }
        }
        set_err(err, "safetensors header unterminated JSON string");
        return false;
    }

    bool parse_u64(uint64_t& out, std::string* err) {
        if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') {
            set_err(err, "safetensors header expected non-negative integer");
            return false;
        }
        if (src_[pos_] == '0') {
            ++pos_;
            if (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') {
                set_err(err, "safetensors header integer has leading zero");
                return false;
            }
            out = 0u;
            return true;
        }
        uint64_t val = 0u;
        while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') {
            const uint64_t digit = static_cast<uint64_t>(src_[pos_++] - '0');
            if (val > (std::numeric_limits<uint64_t>::max() - digit) / 10u) {
                set_err(err, "safetensors header integer overflow");
                return false;
            }
            val = val * 10u + digit;
        }
        out = val;
        return true;
    }

    bool parse_u64_array(std::vector<uint64_t>& out, std::string* err) {
        out.clear();
        if (!consume('[')) {
            set_err(err, "safetensors header expected '['");
            return false;
        }
        skip_ws();
        if (consume(']')) return true;
        for (;;) {
            skip_ws();
            uint64_t v = 0u;
            if (!parse_u64(v, err)) return false;
            out.push_back(v);
            skip_ws();
            if (consume(',')) continue;
            if (consume(']')) return true;
            set_err(err, "safetensors header expected ',' or ']' in integer array");
            return false;
        }
    }

    bool parse_tensor_entry(TensorEntry& entry, std::string* err) {
        entry.seen = true;
        if (!consume('{')) {
            set_err(err, "safetensors tensor entry must be an object");
            return false;
        }
        skip_ws();
        if (consume('}')) return true;
        std::vector<std::string> fields;
        for (;;) {
            skip_ws();
            std::string field;
            if (!parse_string(field, err)) return false;
            if (std::find(fields.begin(), fields.end(), field) != fields.end()) {
                set_err(err, "safetensors tensor entry has duplicate field");
                return false;
            }
            fields.push_back(field);
            skip_ws();
            if (!consume(':')) {
                set_err(err, "safetensors tensor entry missing ':'");
                return false;
            }
            skip_ws();
            if (field == "dtype") {
                if (!parse_string(entry.dtype, err)) return false;
            } else if (field == "shape") {
                if (!parse_u64_array(entry.shape, err)) return false;
            } else if (field == "data_offsets") {
                std::vector<uint64_t> offsets;
                if (!parse_u64_array(offsets, err)) return false;
                if (offsets.size() != 2u || offsets[1] < offsets[0]) {
                    set_err(err, "safetensors tensor entry has invalid data_offsets");
                    return false;
                }
                entry.has_offsets = true;
                entry.begin = offsets[0];
                entry.end = offsets[1];
            } else {
                if (!skip_value(1, err)) return false;
            }
            skip_ws();
            if (consume(',')) continue;
            if (consume('}')) return true;
            set_err(err, "safetensors tensor entry expected ',' or '}'");
            return false;
        }
    }

    bool skip_number(std::string* err) {
        if (pos_ < src_.size() && src_[pos_] == '-') ++pos_;
        if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') {
            set_err(err, "safetensors header invalid JSON number");
            return false;
        }
        if (src_[pos_] == '0') {
            ++pos_;
        } else {
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        }
        if (pos_ < src_.size() && src_[pos_] == '.') {
            ++pos_;
            if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') {
                set_err(err, "safetensors header invalid fractional number");
                return false;
            }
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        }
        if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) ++pos_;
            if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') {
                set_err(err, "safetensors header invalid exponent");
                return false;
            }
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        }
        return true;
    }

    bool skip_literal(std::string_view lit, std::string* err) {
        if (pos_ + lit.size() > src_.size() || src_.substr(pos_, lit.size()) != lit) {
            set_err(err, "safetensors header invalid JSON literal");
            return false;
        }
        pos_ += lit.size();
        return true;
    }

    bool skip_value(int depth, std::string* err) {
        if (depth > kMaxDepth) {
            set_err(err, "safetensors header nesting exceeds limit");
            return false;
        }
        skip_ws();
        if (pos_ >= src_.size()) {
            set_err(err, "safetensors header unexpected EOF");
            return false;
        }
        const char c = src_[pos_];
        if (c == '"') {
            std::string tmp;
            return parse_string(tmp, err);
        }
        if (c == '{') {
            ++pos_;
            skip_ws();
            if (consume('}')) return true;
            for (;;) {
                skip_ws();
                std::string k;
                if (!parse_string(k, err)) return false;
                skip_ws();
                if (!consume(':')) {
                    set_err(err, "safetensors header missing ':' in nested object");
                    return false;
                }
                if (!skip_value(depth + 1, err)) return false;
                skip_ws();
                if (consume(',')) continue;
                if (consume('}')) return true;
                set_err(err, "safetensors header expected ',' or '}' in nested object");
                return false;
            }
        }
        if (c == '[') {
            ++pos_;
            skip_ws();
            if (consume(']')) return true;
            for (;;) {
                if (!skip_value(depth + 1, err)) return false;
                skip_ws();
                if (consume(',')) continue;
                if (consume(']')) return true;
                set_err(err, "safetensors header expected ',' or ']' in nested array");
                return false;
            }
        }
        if (c == 't') return skip_literal("true", err);
        if (c == 'f') return skip_literal("false", err);
        if (c == 'n') return skip_literal("null", err);
        if (c == '-' || (c >= '0' && c <= '9')) return skip_number(err);
        set_err(err, "safetensors header unexpected JSON token");
        return false;
    }
};

}  // namespace detail

inline RouterThermoEnvConfig parse_router_thermo_env() {
    RouterThermoEnvConfig cfg;
    const char* raw_path = hf::env::get("NEFON_ROUTER_THERMO_PATH");
    if (raw_path != nullptr) {
        const std::string_view p = detail::trim_ascii_ws(raw_path);
        if (!p.empty()) {
            cfg.path.assign(p.data(), p.size());
        }
    }

    const char* raw_toggle = hf::env::get("NEFON_ROUTER_THERMO");
    if (raw_toggle == nullptr) {
        cfg.enabled = false;
        return cfg;
    }
    const std::string_view tok = detail::trim_ascii_ws(raw_toggle);
    if (tok.empty()) {
        cfg.enabled = false;
        return cfg;
    }

    if (tok == "0" || detail::iequals_sv(tok, "false") ||
        detail::iequals_sv(tok, "off") || detail::iequals_sv(tok, "no")) {
        cfg.enabled = false;
        return cfg;
    }
    if (tok == "1" || detail::iequals_sv(tok, "true") ||
        detail::iequals_sv(tok, "on") || detail::iequals_sv(tok, "yes")) {
        if (cfg.path.empty()) {
            cfg.enabled = false;
            cfg.valid = false;
            cfg.error = "NEFON_ROUTER_THERMO=1 requires NEFON_ROUTER_THERMO_PATH to be set";
            return cfg;
        }
        cfg.enabled = true;
        return cfg;
    }

    cfg.enabled = false;
    cfg.valid = false;
    cfg.error = "invalid NEFON_ROUTER_THERMO value (expected 0/1/off/on/false/true)";
    return cfg;
}

// =============================================================================
// Packet #15 T10-T11 Specialist Cosine-Gate Protection (|delta| <= 0.215)
// =============================================================================

inline float specialist_min_cosine_for_delta(float max_delta = kSpecialistDeltaMax) noexcept {
    if (!std::isfinite(max_delta) || max_delta <= 0.0f) return 1.0f;
    if (max_delta >= 2.0f) return -1.0f;
    return 1.0f - 0.5f * max_delta * max_delta;
}

inline float cosine_to_delta_norm(float cos_sim) noexcept {
    if (!std::isfinite(cos_sim)) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    const float c = std::clamp(cos_sim, -1.0f, 1.0f);
    return std::sqrt(std::max(0.0f, 2.0f * (1.0f - c)));
}

inline bool is_specialist_protected_delta(
    float delta, float max_delta = kSpecialistDeltaMax) noexcept {
    if (!std::isfinite(delta) || !std::isfinite(max_delta) || max_delta < 0.0f) {
        return true;  // fail closed: protect expert
    }
    return std::fabs(delta) > max_delta;
}

inline bool is_specialist_protected_cosine(
    float cos_sim, float max_delta = kSpecialistDeltaMax) noexcept {
    if (!std::isfinite(cos_sim) || cos_sim < -1.0f || cos_sim > 1.0f) {
        return true;  // fail closed: protect expert
    }
    return is_specialist_protected_delta(cosine_to_delta_norm(cos_sim), max_delta);
}

// Symmetric clamp of a bias delta into [-max_delta, +max_delta] (0 on NaN/Inf).
inline float clamp_specialist_delta_f32(
    float value, float max_delta = kSpecialistDeltaMax) noexcept {
    if (!std::isfinite(value) || !std::isfinite(max_delta) || max_delta < 0.0f) {
        return 0.0f;
    }
    return std::clamp(value, -max_delta, max_delta);
}

// Clamp reliability bias b_e into [-max_delta, 0.0] (0 on NaN/Inf or positive).
inline float clamp_reliability_bias_f32(
    float bias_f32, float max_delta = kSpecialistDeltaMax) noexcept {
    if (!std::isfinite(bias_f32) || !std::isfinite(max_delta) || max_delta < 0.0f) {
        return 0.0f;
    }
    if (bias_f32 >= 0.0f) return 0.0f;
    return std::max(bias_f32, -max_delta);
}

// Packet #15 T11 gate: zero out reliability bias for rare specialists (|delta| > 0.215).
inline float gate_bias_by_specialist_delta(
    float bias_f32, float delta, float max_delta = kSpecialistDeltaMax) noexcept {
    if (!std::isfinite(bias_f32) || is_specialist_protected_delta(delta, max_delta)) {
        return 0.0f;
    }
    return bias_f32;
}

// Equivalent cosine-similarity gate against the hot cluster.
inline float gate_bias_by_cosine_sim(
    float bias_f32, float cos_sim, float max_delta = kSpecialistDeltaMax) noexcept {
    if (!std::isfinite(bias_f32) || is_specialist_protected_cosine(cos_sim, max_delta)) {
        return 0.0f;
    }
    return bias_f32;
}

// Exact Packet #15 T10 MSE formula for hot generalist (var v1, offset delta)
// vs cold specialist (var v2) with weight w assigned to the specialist.
inline double moe_specialist_mse(double v1, double v2, double delta, double w) noexcept {
    const double bias_term = (1.0 - w) * delta;
    return bias_term * bias_term + (1.0 - w) * (1.0 - w) * v1 + w * w * v2;
}

inline double moe_specialist_optimal_weight(double v1, double v2, double delta) noexcept {
    const double denom = v1 + v2 + delta * delta;
    if (!(denom > 0.0) || !std::isfinite(denom)) return 0.5;
    return (v1 + delta * delta) / denom;
}

// =============================================================================
// Packet #15 Post-Top-k Wiener Gate (Opus 5.6 verified theorem `wiener_gate_optimal`)
// =============================================================================
//
// Exact Bayes-optimal shrinkage of the Top-k mixing weights (c = 1, v_0 = ||f_e||^2):
//     w_e' = w_e * (1.0f / (1.0f + v_e / f_norm2_e))  ==  w_e * f_norm2_e / (f_norm2_e + v_e)
// Applied STRICTLY AFTER Top-k selection, on the mixing weights only. Biasing the
// selection key / logits instead hurts specialist experts (+15.8% to +39.4% error)!
// =============================================================================

// Lower bound on ||f_e||^2 for a well-posed shrinkage ratio.
inline constexpr float kWienerMinSignalNorm2 = 1e-12f;

// IEEE-754 finiteness test on the raw bit pattern: no libm, host + device safe.
ROUTER_THERMO_HD inline bool wiener_f32_is_finite(float v) noexcept {
    union { float f; uint32_t u; } c;
    c.f = v;
    return (c.u & 0x7F800000u) != 0x7F800000u;
}

// Exact Bayes-optimal Wiener shrinkage multiplier for one selected expert:
//     s_e = f_norm2_e / (f_norm2_e + v_e)  ==  1 / (1 + v_e / f_norm2_e)
// In (0, 1] for finite v_e > 0 and f_norm2_e > kWienerMinSignalNorm2 (an unrepresentably
// small optimum underflows to +0). Fails closed to exactly 1.0f (identity) for v_e <= 0,
// NaN/Inf v_e, or NaN/Inf/non-positive/too-small f_norm2_e. Overflow-safe: a norm2 + v_e
// that would round to +Inf falls back to the ratio form, so s_e never collapses to 0.
ROUTER_THERMO_HD inline float post_topk_wiener_multiplier(float v_e, float f_norm2_e) noexcept {
    if (!(v_e > 0.0f) || !wiener_f32_is_finite(v_e)) return 1.0f;
    if (!(f_norm2_e > kWienerMinSignalNorm2) || !wiener_f32_is_finite(f_norm2_e)) return 1.0f;
    const float denom = f_norm2_e + v_e;
    if (wiener_f32_is_finite(denom)) {
        return f_norm2_e / denom;
    }
    // f_norm2_e + v_e overflowed to +Inf: evaluate 1 / (1 + r) with r = min/max ratio in (0, 1].
    if (v_e > f_norm2_e) {
        const float r = f_norm2_e / v_e;
        return r / (1.0f + r);
    }
    return 1.0f / (1.0f + v_e / f_norm2_e);
}

// Packet #15 Post-Top-k Wiener Gate. MUST be applied strictly AFTER Top-k selection,
// on the mixing weights only -- NEVER on the selection logits / keys.
//
// For each selected slot i in [0, k): e = topk_ids[i],
//     topk_weights[i] *= post_topk_wiener_multiplier(v_e, ||f_e||^2)
// The selection (topk_ids contents and slot order) is never touched.
//
// topk_weights          : [k] in/out mixing weights of the selected experts.
// topk_ids              : [k] selected expert ids (read only).
// expert_noise_var      : [num_experts] v_e, or nullptr (=> v_e = 0 => exact identity).
// expert_signal_norm2   : [num_experts] ||f_e||^2, or nullptr (=> fails closed, identity).
// renormalize           : divide the k shrunk weights by their sum (sum -> 1). Skipped
//                         unless that sum is finite and > 0. With the default (false)
//                         the exact Bayes-optimal shrinkage mass is preserved.
// num_experts           : exclusive upper bound for valid topk_ids (E = 352 or 512).
//                         <= 0 selects the largest supported expert count (512).
// Fail closed (multiplier exactly 1.0f, weight left unchanged) for any out-of-range id
// and any NaN/Inf/negative weight, v_e or ||f_e||^2.
//
// Returns the number of slots whose weight was shrunk (multiplier < 1.0f applied to a
// positive weight), or -1 when the arguments are invalid (null topk_weights / topk_ids or
// k <= 0; nothing is touched).
ROUTER_THERMO_HD inline int apply_post_topk_wiener_weights(
    float* topk_weights,
    const int32_t* topk_ids,
    int k,
    const float* expert_noise_var,
    const float* expert_signal_norm2,
    bool renormalize = false,
    int num_experts = 0) noexcept
{
    if (topk_weights == nullptr || topk_ids == nullptr || k <= 0) {
        return -1;
    }
    // Both statistics are required: any missing table fails closed (exact identity).
    const bool have_stats = (expert_noise_var != nullptr && expert_signal_norm2 != nullptr);
    const int e_cap = (num_experts > 0) ? num_experts : static_cast<int>(kNumExpertsDefault);
    int shrunk = 0;
    for (int i = 0; i < k; ++i) {
        const int32_t e = topk_ids[i];
        const float w = topk_weights[i];
        if (!have_stats || e < 0 || e >= e_cap || !wiener_f32_is_finite(w) || w < 0.0f) {
            continue;  // fail closed: multiplier 1.0f
        }
        const float mult = post_topk_wiener_multiplier(expert_noise_var[e], expert_signal_norm2[e]);
        if (mult < 1.0f && w > 0.0f) {
            topk_weights[i] = w * mult;
            ++shrunk;
        }
    }
    if (renormalize) {
        float sum = 0.0f;
        for (int i = 0; i < k; ++i) {
            sum += topk_weights[i];
        }
        if (sum > 0.0f && wiener_f32_is_finite(sum)) {
            for (int i = 0; i < k; ++i) {
                topk_weights[i] = topk_weights[i] / sum;
            }
        }
    }
    return shrunk;
}

// Applies the Packet #15 T11 Cosine-Gate in place across all [28 * E] entries.
// Returns the number of protected (zeroed) experts.
inline std::size_t apply_specialist_cosine_gate(
    RouterThermoOverlay& overlay,
    const float* expert_delta,
    std::size_t count,
    float max_delta = kSpecialistDeltaMax) noexcept {
    if (expert_delta == nullptr || count != overlay.bias_bf16.size()) {
        return 0u;
    }
    std::size_t gated = 0u;
    for (std::size_t i = 0u; i < count; ++i) {
        if (is_specialist_protected_delta(expert_delta[i], max_delta)) {
            if (overlay.bias_bf16[i] != 0u) {
                ++gated;
            }
            overlay.bias_bf16[i] = 0u;  // +0.0 BF16
        }
    }
    overlay.specialist_gated_count += gated;
    return gated;
}

inline std::size_t apply_specialist_cosine_gate_from_cos(
    RouterThermoOverlay& overlay,
    const float* expert_cos_sim,
    std::size_t count,
    float max_delta = kSpecialistDeltaMax) noexcept {
    if (expert_cos_sim == nullptr || count != overlay.bias_bf16.size()) {
        return 0u;
    }
    std::size_t gated = 0u;
    for (std::size_t i = 0u; i < count; ++i) {
        if (is_specialist_protected_cosine(expert_cos_sim[i], max_delta)) {
            if (overlay.bias_bf16[i] != 0u) {
                ++gated;
            }
            overlay.bias_bf16[i] = 0u;  // +0.0 BF16
        }
    }
    overlay.specialist_gated_count += gated;
    return gated;
}

// =============================================================================
// High-Confidence Specialist Preservation & Full Overlay Validator
// =============================================================================

inline bool compute_high_conf_specialist_shift_pp(
    const uint16_t* bias_bf16,
    std::size_t count,
    double high_conf_margin,
    double& out_shift_pp,
    std::string* err = nullptr) {
    if (bias_bf16 == nullptr || count == 0u) {
        detail::set_err(err, "bias_bf16 buffer must be non-empty");
        return false;
    }
    if (!std::isfinite(high_conf_margin) || high_conf_margin <= 0.0) {
        detail::set_err(err, "high_conf_margin must be finite and > 0");
        return false;
    }
    double min_bias = 0.0;
    for (std::size_t i = 0u; i < count; ++i) {
        if (!bf16_is_finite(bias_bf16[i])) {
            detail::set_err(err, "bias_bf16 contains NaN or Inf");
            return false;
        }
        const double b = static_cast<double>(bf16_to_f32(bias_bf16[i]));
        if (b > 0.0) {
            detail::set_err(err, "reliability bias must be <= 0");
            return false;
        }
        if (b < min_bias) {
            min_bias = b;
        }
    }
    const double penalty = std::max(0.0, -min_bias);
    const double raw_prob = detail::sigmoid_f64(high_conf_margin);
    const double biased_prob = detail::sigmoid_f64(high_conf_margin - penalty);
    out_shift_pp = std::fabs(raw_prob - biased_prob) * 100.0;
    return true;
}

inline bool validate_router_thermo_overlay(
    RouterThermoOverlay& overlay,
    const ValidationPolicy& policy = {},
    std::string* err = nullptr) {
    if (overlay.num_layers != kNumMoeLayers) {
        detail::set_err(err, "num_layers must equal 28");
        return false;
    }
    if (!is_supported_expert_count(overlay.num_experts)) {
        detail::set_err(err, "num_experts must be 352 or 512");
        return false;
    }
    const std::size_t expected_elems = kNumMoeLayers * overlay.num_experts;
    if (overlay.bias_bf16.size() != expected_elems) {
        detail::set_err(err, "bias_bf16 element count mismatch");
        return false;
    }
    if (overlay.payload_bytes() != expected_payload_bytes(overlay.num_experts)) {
        detail::set_err(err, "overlay payload byte budget mismatch");
        return false;
    }
    if (!std::isfinite(policy.inv_tau_min) || !std::isfinite(policy.inv_tau_max) ||
        !(0.0f < policy.inv_tau_min && policy.inv_tau_min <= 1.0f && 1.0f <= policy.inv_tau_max)) {
        detail::set_err(err, "invalid inv_tau policy bounds");
        return false;
    }
    if (!std::isfinite(policy.specialist_delta_max) || policy.specialist_delta_max < 0.0f) {
        detail::set_err(err, "invalid specialist_delta_max policy");
        return false;
    }

    for (std::size_t l = 0u; l < kNumMoeLayers; ++l) {
        const float it = overlay.inv_tau_fp32[l];
        if (!std::isfinite(it)) {
            detail::set_err(err, "inv_tau_fp32 contains NaN or Inf");
            return false;
        }
        if (it < policy.inv_tau_min || it > policy.inv_tau_max) {
            detail::set_err(err, "inv_tau_fp32 outside hard safety bounds");
            return false;
        }
    }

    double min_bias = 0.0;
    for (std::size_t i = 0u; i < expected_elems; ++i) {
        const uint16_t raw = overlay.bias_bf16[i];
        if (!bf16_is_finite(raw)) {
            detail::set_err(err, "bias_bf16 contains NaN or Inf");
            return false;
        }
        const float b = bf16_to_f32(raw);
        if (policy.require_non_positive_bias && b > 0.0f) {
            detail::set_err(err, "bias_bf16 must be <= 0");
            return false;
        }
        if (policy.enforce_bias_delta_cap && std::fabs(b) > policy.specialist_delta_max) {
            detail::set_err(err, "bias_bf16 exceeds Packet #15 |delta| <= 0.215 specialist cap");
            return false;
        }
        if (static_cast<double>(b) < min_bias) {
            min_bias = static_cast<double>(b);
        }
    }

    if (!std::isfinite(policy.high_conf_margin) || policy.high_conf_margin <= 0.0 ||
        !std::isfinite(policy.high_conf_shift_max_pp) || policy.high_conf_shift_max_pp <= 0.0) {
        detail::set_err(err, "invalid high-confidence specialist policy");
        return false;
    }
    const double penalty = std::max(0.0, -min_bias);
    const double raw_prob = detail::sigmoid_f64(policy.high_conf_margin);
    const double biased_prob = detail::sigmoid_f64(policy.high_conf_margin - penalty);
    const double shift_pp = std::fabs(raw_prob - biased_prob) * 100.0;
    if (shift_pp >= policy.high_conf_shift_max_pp) {
        detail::set_err(err, "high-confidence specialist shift exceeds 0.2 pp cap");
        return false;
    }
    overlay.high_conf_specialist_shift_pp = shift_pp;
    return true;
}

// =============================================================================
// Raw & Safetensors Serialization / Loaders (Fail-Closed)
// =============================================================================

// Raw layout: [bias_bf16: 28 * E * 2 B] followed by [inv_tau_fp32: 28 * 4 B].
// Exact sizes: 28,784 B (E=512) or 19,824 B (E=352).
inline bool load_router_thermo_raw_bytes(
    const uint8_t* data,
    std::size_t size,
    RouterThermoOverlay& out,
    std::string* err = nullptr,
    std::size_t expected_num_experts = 0u,
    const ValidationPolicy& policy = {}) {
    if (data == nullptr) {
        detail::set_err(err, "raw overlay buffer is null");
        return false;
    }
    std::size_t n_exp = 0u;
    if (size == kDefaultTotalPayloadBytes) {
        n_exp = kNumExpertsDefault;
    } else if (size == kCompactTotalPayloadBytes) {
        n_exp = kNumExpertsCompact;
    } else {
        detail::set_err(err, "raw overlay byte size must be 28784 (E=512) or 19824 (E=352)");
        return false;
    }
    if (expected_num_experts != 0u && n_exp != expected_num_experts) {
        detail::set_err(err, "raw overlay expert count does not match expected_num_experts");
        return false;
    }

    RouterThermoOverlay candidate;
    candidate.num_layers = kNumMoeLayers;
    candidate.num_experts = n_exp;
    const std::size_t bias_elems = kNumMoeLayers * n_exp;
    const std::size_t bias_bytes = bias_elems * sizeof(uint16_t);
    candidate.bias_bf16.resize(bias_elems);
    for (std::size_t i = 0u; i < bias_elems; ++i) {
        candidate.bias_bf16[i] = read_u16_le(data + i * 2u);
    }
    const uint8_t* inv_ptr = data + bias_bytes;
    for (std::size_t l = 0u; l < kNumMoeLayers; ++l) {
        candidate.inv_tau_fp32[l] = read_f32_le(inv_ptr + l * 4u);
    }
    if (!validate_router_thermo_overlay(candidate, policy, err)) {
        return false;
    }
    out = std::move(candidate);
    return true;
}

inline bool serialize_router_thermo_raw_bytes(
    const RouterThermoOverlay& overlay,
    std::vector<uint8_t>& out,
    std::string* err = nullptr,
    const ValidationPolicy& policy = {}) {
    RouterThermoOverlay copy = overlay;
    if (!validate_router_thermo_overlay(copy, policy, err)) {
        return false;
    }
    out.clear();
    out.reserve(copy.payload_bytes());
    for (uint16_t b : copy.bias_bf16) {
        append_u16_le(out, b);
    }
    for (float it : copy.inv_tau_fp32) {
        append_f32_le(out, it);
    }
    return true;
}

// Fail-closed safetensors loader for Modell's router_thermo_bias.safetensors.
// Accepts arbitrary tensor ordering inside payload, enforces exact keys,
// dtypes (BF16 / F32), shapes ([28, E] / [28] with E in {352, 512}), contiguous
// non-overlapping [0, payload_bytes] span, and exact file size.
inline bool load_router_thermo_safetensors_bytes(
    const uint8_t* data,
    std::size_t size,
    RouterThermoOverlay& out,
    std::string* err = nullptr,
    std::size_t expected_num_experts = 0u,
    const ValidationPolicy& policy = {}) {
    if (data == nullptr || size < 8u) {
        detail::set_err(err, "safetensors buffer truncated (< 8 B header length prefix)");
        return false;
    }
    const uint64_t header_len64 = read_u64_le(data);
    if (header_len64 == 0u || header_len64 > kMaxSafetensorsHeaderBytes) {
        detail::set_err(err, "safetensors header length is invalid or exceeds limit");
        return false;
    }
    if (header_len64 > size - 8u) {
        detail::set_err(err, "safetensors header truncated past EOF");
        return false;
    }
    const std::size_t header_len = static_cast<std::size_t>(header_len64);
    const std::size_t payload_offset = 8u + header_len;
    const std::size_t payload_size = size - payload_offset;

    const std::string_view header_json(
        reinterpret_cast<const char*>(data + 8u), header_len);
    detail::SafetensorsHeaderParser parser(header_json);
    detail::SafetensorsHeaderParser::ParsedHeader parsed;
    if (!parser.parse(parsed, err)) {
        return false;
    }

    if (!parsed.extra_keys.empty()) {
        detail::set_err(err, "safetensors contains unexpected extra tensors");
        return false;
    }
    if (!parsed.bias.seen || !parsed.inv_tau.seen) {
        detail::set_err(err, "safetensors missing required router.thermo tensors");
        return false;
    }
    if (parsed.bias.dtype != "BF16") {
        detail::set_err(err, "router.thermo.bias_bf16 dtype must be BF16");
        return false;
    }
    if (parsed.inv_tau.dtype != "F32") {
        detail::set_err(err, "router.thermo.inv_tau_fp32 dtype must be F32");
        return false;
    }
    if (parsed.bias.shape.size() != 2u || parsed.bias.shape[0] != kNumMoeLayers) {
        detail::set_err(err, "router.thermo.bias_bf16 shape must be [28, E]");
        return false;
    }
    const std::size_t n_exp = static_cast<std::size_t>(parsed.bias.shape[1]);
    if (static_cast<uint64_t>(n_exp) != parsed.bias.shape[1] || !is_supported_expert_count(n_exp)) {
        detail::set_err(err, "router.thermo.bias_bf16 expert dim must be 352 or 512");
        return false;
    }
    if (expected_num_experts != 0u && n_exp != expected_num_experts) {
        detail::set_err(err, "safetensors expert count does not match expected_num_experts");
        return false;
    }
    if (parsed.inv_tau.shape.size() != 1u || parsed.inv_tau.shape[0] != kNumMoeLayers) {
        detail::set_err(err, "router.thermo.inv_tau_fp32 shape must be [28]");
        return false;
    }
    if (!parsed.bias.has_offsets || !parsed.inv_tau.has_offsets) {
        detail::set_err(err, "safetensors tensor missing data_offsets");
        return false;
    }

    const uint64_t bias_bytes64 = static_cast<uint64_t>(expected_bias_bytes(n_exp));
    const uint64_t inv_bytes64 = static_cast<uint64_t>(kInvTauFp32Bytes);
    const uint64_t total_expected64 = bias_bytes64 + inv_bytes64;

    if (parsed.bias.end - parsed.bias.begin != bias_bytes64) {
        detail::set_err(err, "router.thermo.bias_bf16 data_offsets span mismatch");
        return false;
    }
    if (parsed.inv_tau.end - parsed.inv_tau.begin != inv_bytes64) {
        detail::set_err(err, "router.thermo.inv_tau_fp32 data_offsets span mismatch");
        return false;
    }
    if (payload_size != total_expected64) {
        detail::set_err(err, "safetensors payload byte budget mismatch");
        return false;
    }

    const uint64_t min_start = std::min(parsed.bias.begin, parsed.inv_tau.begin);
    const uint64_t max_end = std::max(parsed.bias.end, parsed.inv_tau.end);
    const bool non_overlapping =
        (parsed.bias.end <= parsed.inv_tau.begin) ||
        (parsed.inv_tau.end <= parsed.bias.begin);
    if (min_start != 0u || max_end != total_expected64 || !non_overlapping) {
        detail::set_err(err, "safetensors tensor data_offsets overlap or have gaps");
        return false;
    }

    const uint8_t* payload = data + payload_offset;
    RouterThermoOverlay candidate;
    candidate.num_layers = kNumMoeLayers;
    candidate.num_experts = n_exp;
    const std::size_t bias_elems = kNumMoeLayers * n_exp;
    candidate.bias_bf16.resize(bias_elems);
    const uint8_t* bias_ptr = payload + static_cast<std::size_t>(parsed.bias.begin);
    for (std::size_t i = 0u; i < bias_elems; ++i) {
        candidate.bias_bf16[i] = read_u16_le(bias_ptr + i * 2u);
    }
    const uint8_t* inv_ptr = payload + static_cast<std::size_t>(parsed.inv_tau.begin);
    for (std::size_t l = 0u; l < kNumMoeLayers; ++l) {
        candidate.inv_tau_fp32[l] = read_f32_le(inv_ptr + l * 4u);
    }

    if (!validate_router_thermo_overlay(candidate, policy, err)) {
        return false;
    }
    out = std::move(candidate);
    return true;
}

namespace detail {

inline bool read_file_bounded(
    const std::string& path,
    std::vector<uint8_t>& bytes,
    std::size_t max_bytes,
    std::string* err) {
    bytes.clear();
    if (path.empty()) {
        set_err(err, "overlay path is empty");
        return false;
    }
    std::ifstream fh(path, std::ios::binary | std::ios::ate);
    if (!fh.is_open()) {
        set_err(err, "failed to open router thermo overlay file");
        return false;
    }
    const std::streampos end_pos = fh.tellg();
    if (end_pos < 0) {
        set_err(err, "failed to stat router thermo overlay file");
        return false;
    }
    const uint64_t fsize64 = static_cast<uint64_t>(end_pos);
    if (fsize64 == 0u || fsize64 > static_cast<uint64_t>(max_bytes)) {
        set_err(err, "router thermo overlay file size is zero or exceeds limit");
        return false;
    }
    const std::size_t fsize = static_cast<std::size_t>(fsize64);
    fh.seekg(0, std::ios::beg);
    bytes.resize(fsize);
    if (!fh.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(fsize))) {
        bytes.clear();
        set_err(err, "failed to read router thermo overlay file");
        return false;
    }
    return true;
}

}  // namespace detail

inline bool load_router_thermo_safetensors_file(
    const std::string& path,
    RouterThermoOverlay& out,
    std::string* err = nullptr,
    std::size_t expected_num_experts = 0u,
    const ValidationPolicy& policy = {}) {
    std::vector<uint8_t> bytes;
    if (!detail::read_file_bounded(path, bytes, kMaxOverlayFileBytes, err)) {
        return false;
    }
    return load_router_thermo_safetensors_bytes(
        bytes.data(), bytes.size(), out, err, expected_num_experts, policy);
}

inline bool load_router_thermo_raw_file(
    const std::string& path,
    RouterThermoOverlay& out,
    std::string* err = nullptr,
    std::size_t expected_num_experts = 0u,
    const ValidationPolicy& policy = {}) {
    std::vector<uint8_t> bytes;
    if (!detail::read_file_bounded(path, bytes, kDefaultTotalPayloadBytes, err)) {
        return false;
    }
    return load_router_thermo_raw_bytes(
        bytes.data(), bytes.size(), out, err, expected_num_experts, policy);
}

// Auto-selects safetensors vs raw based on extension and exact raw payload size.
inline bool load_router_thermo_file(
    const std::string& path,
    RouterThermoOverlay& out,
    std::string* err = nullptr,
    std::size_t expected_num_experts = 0u,
    const ValidationPolicy& policy = {}) {
    std::vector<uint8_t> bytes;
    if (!detail::read_file_bounded(path, bytes, kMaxOverlayFileBytes, err)) {
        return false;
    }
    if (detail::ends_with_ci(path, ".safetensors")) {
        return load_router_thermo_safetensors_bytes(
            bytes.data(), bytes.size(), out, err, expected_num_experts, policy);
    }
    if (bytes.size() == kDefaultTotalPayloadBytes || bytes.size() == kCompactTotalPayloadBytes) {
        return load_router_thermo_raw_bytes(
            bytes.data(), bytes.size(), out, err, expected_num_experts, policy);
    }
    return load_router_thermo_safetensors_bytes(
        bytes.data(), bytes.size(), out, err, expected_num_experts, policy);
}

// =============================================================================
// Pure CPU Reference & Zero-Overhead Boot-Time Router Weight Folding
// =============================================================================

// In-place pure CPU reference matching Modell's fused router-GEMV epilogue:
//   logits[e] = (logits[e] + bf16_to_f32(bias_bf16[e])) * inv_tau
inline void apply_router_thermo_f32(
    float* logits,
    const uint16_t* bias_bf16,
    float inv_tau,
    std::size_t num_experts) noexcept {
    if (logits == nullptr || bias_bf16 == nullptr) return;
    for (std::size_t e = 0u; e < num_experts; ++e) {
        logits[e] = (logits[e] + bf16_to_f32(bias_bf16[e])) * inv_tau;
    }
}

// Out-of-place overload.
inline void apply_router_thermo_f32(
    const float* z_raw,
    const uint16_t* bias_bf16,
    float inv_tau,
    std::size_t num_experts,
    float* z_out) noexcept {
    if (z_raw == nullptr || bias_bf16 == nullptr || z_out == nullptr) return;
    for (std::size_t e = 0u; e < num_experts; ++e) {
        z_out[e] = (z_raw[e] + bf16_to_f32(bias_bf16[e])) * inv_tau;
    }
}

// Exact zero-overhead boot-time weight-fold helper (0.000 ms runtime overhead):
//   z_out[e] = (W[e] . x + b_orig[e] + b_e) * inv_tau_l
//            = (inv_tau_l * W[e]) . x + (b_orig[e] + b_e) * inv_tau_l
//
// Validates all inputs fail-closed before mutating any element.
// Safe when orig_gate_bias == gate_bias_out (in-place aliasing).
inline bool fold_router_thermo_into_gate_weights(
    float* gate_weight_row_major,
    float* gate_bias_out,
    const float* orig_gate_bias,
    const uint16_t* bias_bf16,
    float inv_tau_l,
    std::size_t num_experts,
    std::size_t hidden_dim,
    std::string* err = nullptr,
    const ValidationPolicy& policy = {}) {
    if (gate_weight_row_major == nullptr || gate_bias_out == nullptr || bias_bf16 == nullptr) {
        detail::set_err(err, "fold_router_thermo_into_gate_weights: null buffer pointer");
        return false;
    }
    if (num_experts == 0u || hidden_dim == 0u) {
        detail::set_err(err, "fold_router_thermo_into_gate_weights: zero dimension");
        return false;
    }
    if (num_experts > std::numeric_limits<std::size_t>::max() / hidden_dim) {
        detail::set_err(err, "fold_router_thermo_into_gate_weights: matrix size overflow");
        return false;
    }
    // Policy bounds must be sane, else the range test below is vacuous (NaN compares false).
    if (!std::isfinite(policy.inv_tau_min) || !std::isfinite(policy.inv_tau_max) ||
        !(0.0f < policy.inv_tau_min && policy.inv_tau_min <= 1.0f && 1.0f <= policy.inv_tau_max)) {
        detail::set_err(err, "fold_router_thermo_into_gate_weights: invalid inv_tau policy bounds");
        return false;
    }
    if (!std::isfinite(policy.specialist_delta_max) || policy.specialist_delta_max < 0.0f) {
        detail::set_err(err, "fold_router_thermo_into_gate_weights: invalid specialist_delta_max policy");
        return false;
    }
    if (!std::isfinite(inv_tau_l) ||
        inv_tau_l < policy.inv_tau_min || inv_tau_l > policy.inv_tau_max) {
        detail::set_err(err, "fold_router_thermo_into_gate_weights: invalid inv_tau_l");
        return false;
    }

    // Fail-closed pre-validation pass before touching caller buffers.
    for (std::size_t e = 0u; e < num_experts; ++e) {
        const uint16_t raw = bias_bf16[e];
        if (!bf16_is_finite(raw)) {
            detail::set_err(err, "fold_router_thermo_into_gate_weights: bias_bf16 contains NaN/Inf");
            return false;
        }
        const float b_e = bf16_to_f32(raw);
        if (policy.require_non_positive_bias && b_e > 0.0f) {
            detail::set_err(err, "fold_router_thermo_into_gate_weights: bias_bf16 must be <= 0");
            return false;
        }
        if (policy.enforce_bias_delta_cap && std::fabs(b_e) > policy.specialist_delta_max) {
            detail::set_err(err, "fold_router_thermo_into_gate_weights: bias_bf16 exceeds |delta| <= 0.215");
            return false;
        }
        if (orig_gate_bias != nullptr && !std::isfinite(orig_gate_bias[e])) {
            detail::set_err(err, "fold_router_thermo_into_gate_weights: orig_gate_bias contains NaN/Inf");
            return false;
        }
    }
    const std::size_t w_elems = num_experts * hidden_dim;
    for (std::size_t i = 0u; i < w_elems; ++i) {
        if (!std::isfinite(gate_weight_row_major[i])) {
            detail::set_err(err, "fold_router_thermo_into_gate_weights: gate weight contains NaN/Inf");
            return false;
        }
    }

    for (std::size_t e = 0u; e < num_experts; ++e) {
        float* row = gate_weight_row_major + e * hidden_dim;
        for (std::size_t d = 0u; d < hidden_dim; ++d) {
            row[d] *= inv_tau_l;
        }
        const float b0 = (orig_gate_bias != nullptr) ? orig_gate_bias[e] : 0.0f;
        gate_bias_out[e] = (b0 + bf16_to_f32(bias_bf16[e])) * inv_tau_l;
    }
    return true;
}

// Convenience wrapper folding one layer from a validated RouterThermoOverlay.
inline bool fold_router_thermo_layer_into_gate_weights(
    const RouterThermoOverlay& overlay,
    std::size_t layer,
    float* gate_weight_row_major,
    float* gate_bias_out,
    const float* orig_gate_bias,
    std::size_t hidden_dim,
    std::string* err = nullptr,
    const ValidationPolicy& policy = {}) {
    const uint16_t* row = overlay.bias_row(layer);
    if (row == nullptr) {
        detail::set_err(err, "fold_router_thermo_layer_into_gate_weights: invalid layer or overlay");
        return false;
    }
    return fold_router_thermo_into_gate_weights(
        gate_weight_row_major,
        gate_bias_out,
        orig_gate_bias,
        row,
        overlay.inv_tau(layer),
        overlay.num_experts,
        hidden_dim,
        err,
        policy);
}

}  // namespace hf::nemochonk::router_thermo
