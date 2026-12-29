#pragma once
// EAGLE-3 WideRes-Tap MTP-v5 contract header (header-only, pure C++20, zero CUDA/HIP dependency).
//
// Matches nemochonk-lab:
//   - docs/audits/overnight_inventions_2026_12_29/n1_2_eagle3_wideres_mtp_v5_spec.md
//   - scripts/train_eagle3_wideres_mtp_v5.py (schema_version = "eagle3_wideres_h39_shard_v1")
//
// Tensor contract (eagle3_wideres_tap_bf16.safetensors):
//   - eagle3_tap.w_down.weight : BF16 [rank, in_streams * dim]
//       * wideres3                : [s_0, s_1, s_2] of block 39          (in_streams = num_residuals = 3)
//       * multitap_12_27_39       : [h_12, h_27, h_39] (0-indexed)       (in_streams = 3)
//       * hybrid_wideres_multitap : [s_0, s_1, s_2, h_12, h_27]          (in_streams = num_residuals + 2 = 5)
//   - eagle3_tap.w_up.weight   : BF16 [dim, rank] (exact zero-init at step 0)
//
// Activation (parameter-free per-stream RMSNorm, no affine weight, no bias):
//   norm_s     = RMSNorm_no_affine(stream_s, eps)
//   feats      = concat([norm_0, ..., norm_{in_streams-1}])
//   delta      = w_up @ SiLU(w_down @ feats)
//   h_in^(d)   = h_prev^(d) + depth_scale(d) * delta
//
// Where depth_scale(d) is:
//   - step0_only    : (d == 0) ? 1.0f : 0.0f
//   - persist_decay : pow(tap_decay, d)  (default tap_decay = 0.5f)
//   - persist_all   : 1.0f
//
// Production RX 7900 XTX MALL / VRAM footprint (dim=3072, num_residuals=3, rank=64, max_verify_rows=8):
//   - wideres3          : 1,572,864 B weights +  61,696 B scratch = 1,634,560 B (1.5588 MiB)
//   - multitap_12_27_39 : 1,572,864 B weights + 258,304 B scratch = 1,831,168 B (1.7463 MiB)
//   - hybrid (5-stream) : 2,359,296 B weights + 282,880 B scratch = 2,642,176 B (2.5198 MiB)
//
// Zero-overhead-when-off invariant:
//   Active iff NEFON_MTP_WIDERES_TAP_ENABLE=1 AND NEFON_MTP_WIDERES_TAP_PATH is non-empty.
//   When OFF: 0 B VRAM, 0 files opened, 0 extra kernel launches, 0 graph nodes added.

#include <algorithm>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace hf::nemochonk::mtp_wideres_tap {

inline constexpr std::string_view kSchemaVersion = "eagle3_wideres_h39_shard_v1";
inline constexpr std::string_view kTrainerName   = "train_eagle3_wideres_mtp_v5";
inline constexpr std::string_view kArtifactName  = "eagle3_wideres_tap";
inline constexpr std::string_view kKeyWDown      = "eagle3_tap.w_down.weight";
inline constexpr std::string_view kKeyWUp        = "eagle3_tap.w_up.weight";

// 0-indexed transformer block indices matching MegaSlot blocks_[0..39] and nemochonk_torch backbone.layers[0..39].
// Also matches kPairDsaBlocks = {3, 7, 12, 17, 22, 27, 32, 36} in nemochonk_v4_nested_adapter.cuh.
inline constexpr int kHubBlockA = 12;
inline constexpr int kHubBlockB = 27;
inline constexpr int kHubBlockC = 39;

inline constexpr uint64_t kTapMallCapBytes           = 1572864ULL;          // exact 1.500000 MiB BF16 weights
inline constexpr uint64_t kMaxVramBudget3StreamBytes = 2ULL * 1024ULL * 1024ULL; // 2.000000 MiB cap for 3-stream
inline constexpr uint64_t kMaxHeaderBytes            = 16ULL * 1024ULL * 1024ULL;
inline constexpr int      kMaxRank                   = 256;

enum class TapMode : uint8_t {
    None                  = 0,
    Wideres3              = 1,
    Multitap12_27_39      = 2,
    HybridWideresMultitap = 3,
};

enum class TapApplyMode : uint8_t {
    Step0Only    = 0,
    PersistDecay = 1,
    PersistAll   = 2,
};

inline const char* tap_mode_name(TapMode m) noexcept {
    switch (m) {
        case TapMode::None:                  return "none";
        case TapMode::Wideres3:              return "wideres3";
        case TapMode::Multitap12_27_39:      return "multitap_12_27_39";
        case TapMode::HybridWideresMultitap: return "hybrid_wideres_multitap";
    }
    return "unknown";
}

inline const char* tap_apply_mode_name(TapApplyMode m) noexcept {
    switch (m) {
        case TapApplyMode::Step0Only:    return "step0_only";
        case TapApplyMode::PersistDecay: return "persist_decay";
        case TapApplyMode::PersistAll:   return "persist_all";
    }
    return "unknown";
}

inline bool parse_tap_mode(std::string_view s, TapMode& out) noexcept {
    if (s == "wideres3")                { out = TapMode::Wideres3; return true; }
    if (s == "multitap_12_27_39")       { out = TapMode::Multitap12_27_39; return true; }
    if (s == "hybrid_wideres_multitap") { out = TapMode::HybridWideresMultitap; return true; }
    return false;
}

inline bool parse_tap_apply_mode(std::string_view s, TapApplyMode& out) noexcept {
    if (s == "step0_only")    { out = TapApplyMode::Step0Only; return true; }
    if (s == "persist_decay") { out = TapApplyMode::PersistDecay; return true; }
    if (s == "persist_all")   { out = TapApplyMode::PersistAll; return true; }
    return false;
}

inline constexpr bool needs_mid_hiddens(TapMode m) noexcept {
    return m == TapMode::Multitap12_27_39 || m == TapMode::HybridWideresMultitap;
}

inline constexpr bool needs_wideres_streams(TapMode m) noexcept {
    return m == TapMode::Wideres3 || m == TapMode::HybridWideresMultitap;
}

inline constexpr int in_streams_for_mode(TapMode m, int num_residuals) noexcept {
    switch (m) {
        case TapMode::Wideres3:              return num_residuals;
        case TapMode::Multitap12_27_39:      return 3;
        case TapMode::HybridWideresMultitap: return num_residuals + 2;
        case TapMode::None:                  return 0;
    }
    return 0;
}

inline float depth_scale(TapApplyMode mode, float decay, int depth) noexcept {
    if (depth < 0) return 0.0f;
    switch (mode) {
        case TapApplyMode::Step0Only:
            return (depth == 0) ? 1.0f : 0.0f;
        case TapApplyMode::PersistAll:
            return 1.0f;
        case TapApplyMode::PersistDecay: {
            if (depth == 0) return 1.0f;
            float s = 1.0f;
            for (int i = 0; i < depth; ++i) s *= decay;
            return s;
        }
    }
    return 0.0f;
}

inline bool needs_depth_graph_key(TapMode mode, TapApplyMode apply_mode, float decay) noexcept {
    if (mode == TapMode::None) return false;
    if (apply_mode == TapApplyMode::PersistAll) return false;
    if (apply_mode == TapApplyMode::Step0Only) return true; // d=0 vs d>=1 differs
    return (decay > 0.0f && decay < 1.0f);
}

inline float bf16_to_f32(uint16_t b) noexcept {
    return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

inline uint16_t f32_to_bf16_rne(float v) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(v);
    if ((bits & 0x7F800000u) == 0x7F800000u) {
        const uint16_t hi = static_cast<uint16_t>(bits >> 16);
        // Preserve quiet NaN payload if non-zero mantissa bits were only in the low 16 bits.
        return ((bits & 0x007FFFFFu) != 0u && (hi & 0x007Fu) == 0u) ? static_cast<uint16_t>(hi | 0x0040u) : hi;
    }
    const uint32_t lsb = (bits >> 16) & 1u;
    return static_cast<uint16_t>((bits + 0x7FFFu + lsb) >> 16);
}

// Fail-closed activation policy for (NEFON_MTP_WIDERES_TAP_ENABLE, NEFON_MTP_WIDERES_TAP_PATH).
// Returns true iff tap must be loaded and activated.
// Sets *err (non-empty) on invalid config (enable=1 with empty path).
// Sets *warn (non-empty) when disabled with non-empty path (still returns false, 0 VRAM).
inline bool should_activate(
    bool enable_env,
    std::string_view path_env,
    std::string* err = nullptr,
    std::string* warn = nullptr)
{
    if (err) err->clear();
    if (warn) warn->clear();
    if (!enable_env) {
        if (!path_env.empty() && warn) {
            *warn = "NEFON_MTP_WIDERES_TAP_PATH is set while NEFON_MTP_WIDERES_TAP_ENABLE=0; tap stays OFF (0 B VRAM)";
        }
        return false;
    }
    if (path_env.empty()) {
        if (err) {
            *err = "NEFON_MTP_WIDERES_TAP_ENABLE=1 requires a non-empty NEFON_MTP_WIDERES_TAP_PATH";
        }
        return false;
    }
    return true;
}

struct TapConfig {
    TapMode mode = TapMode::None;
    TapApplyMode apply_mode = TapApplyMode::PersistDecay;
    float tap_decay = 0.5f;
    int dim = 0;
    int num_residuals = 3;
    int rank = 0;
    int in_streams = 0;
    int k_mtp = 0;
    int k_steps = 0;
    bool enable_pass2_loop = false;

    float depth_scale(int depth) const noexcept {
        return ::hf::nemochonk::mtp_wideres_tap::depth_scale(apply_mode, tap_decay, depth);
    }

    bool needs_mid_hiddens() const noexcept {
        return ::hf::nemochonk::mtp_wideres_tap::needs_mid_hiddens(mode);
    }

    bool needs_wideres_streams() const noexcept {
        return ::hf::nemochonk::mtp_wideres_tap::needs_wideres_streams(mode);
    }

    bool needs_depth_graph_key() const noexcept {
        return ::hf::nemochonk::mtp_wideres_tap::needs_depth_graph_key(mode, apply_mode, tap_decay);
    }
};

struct TapVramBudget {
    uint64_t w_down_bytes = 0;
    uint64_t w_up_bytes = 0;
    uint64_t weight_bytes = 0;
    uint64_t verify_h12_bytes = 0;
    uint64_t verify_h27_bytes = 0;
    uint64_t last_tap_bytes = 0;
    uint64_t z_bytes = 0;
    uint64_t delta_bytes = 0;
    uint64_t out_bytes = 0;
    uint64_t scratch_bytes = 0;
    uint64_t total_bytes = 0;
    bool weights_within_mall_cap = false;
    bool total_within_2mib_cap = false;
};

inline TapVramBudget compute_vram_budget(
    TapMode mode,
    int dim,
    int num_residuals,
    int rank,
    int max_verify_rows) noexcept
{
    TapVramBudget b{};
    if (mode == TapMode::None || dim <= 0 || num_residuals <= 0 || rank <= 0 || max_verify_rows <= 0) {
        return b;
    }
    const int in_s = in_streams_for_mode(mode, num_residuals);
    const uint64_t h = static_cast<uint64_t>(dim);
    const uint64_t r = static_cast<uint64_t>(rank);
    const uint64_t s = static_cast<uint64_t>(in_s);
    const uint64_t m = static_cast<uint64_t>(max_verify_rows);

    b.w_down_bytes = r * s * h * sizeof(uint16_t);
    b.w_up_bytes   = h * r * sizeof(uint16_t);
    b.weight_bytes = b.w_down_bytes + b.w_up_bytes;
    if (needs_mid_hiddens(mode)) {
        b.verify_h12_bytes = m * h * sizeof(float);
        b.verify_h27_bytes = m * h * sizeof(float);
    }
    b.last_tap_bytes = s * h * sizeof(float);
    b.z_bytes        = r * sizeof(float);
    b.delta_bytes    = h * sizeof(float);
    b.out_bytes      = h * sizeof(float);
    b.scratch_bytes  = b.verify_h12_bytes + b.verify_h27_bytes +
                       b.last_tap_bytes + b.z_bytes + b.delta_bytes + b.out_bytes;
    b.total_bytes    = b.weight_bytes + b.scratch_bytes;
    b.weights_within_mall_cap = (b.weight_bytes <= kTapMallCapBytes);
    b.total_within_2mib_cap   = (b.total_bytes <= kMaxVramBudget3StreamBytes);
    return b;
}

struct TapWeights {
    TapConfig cfg{};
    std::vector<uint16_t> w_down_bf16; // [rank, in_streams * dim]
    std::vector<uint16_t> w_up_bf16;   // [dim, rank]
    std::unordered_map<std::string, std::string> metadata;

    uint64_t weight_bytes() const noexcept {
        return (static_cast<uint64_t>(w_down_bf16.size()) +
                static_cast<uint64_t>(w_up_bf16.size())) * sizeof(uint16_t);
    }
};

namespace detail {

struct ParsedTensorEntry {
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t off_begin = 0;
    uint64_t off_end = 0;
    bool has_dtype = false;
    bool has_shape = false;
    bool has_offsets = false;
};

class StrictJsonCursor {
public:
    explicit StrictJsonCursor(std::string_view src) noexcept : s_(src) {}

    void skip_ws() noexcept {
        while (pos_ < s_.size() &&
               (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\r' || s_[pos_] == '\n')) {
            ++pos_;
        }
    }

    bool eof() noexcept {
        skip_ws();
        return pos_ >= s_.size();
    }

    char peek() noexcept {
        skip_ws();
        return (pos_ < s_.size()) ? s_[pos_] : '\0';
    }

    bool consume(char ch) noexcept {
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ch) {
            ++pos_;
            return true;
        }
        return false;
    }

    bool parse_hex4(uint32_t& out) noexcept {
        if (pos_ + 4 > s_.size()) return false;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = s_[pos_ + i];
            uint32_t d = 0;
            if (c >= '0' && c <= '9') d = static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') d = static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') d = static_cast<uint32_t>(c - 'A' + 10);
            else return false;
            v = (v << 4) | d;
        }
        pos_ += 4;
        out = v;
        return true;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7Fu) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    bool parse_string(std::string& out, std::string* err) {
        out.clear();
        if (!consume('"')) {
            if (err) *err = "expected '\"' in safetensors JSON header";
            return false;
        }
        while (pos_ < s_.size()) {
            const unsigned char uc = static_cast<unsigned char>(s_[pos_++]);
            if (uc == '"') return true;
            if (uc < 0x20u) {
                if (err) *err = "unescaped control character in safetensors JSON string";
                return false;
            }
            if (uc != '\\') {
                out.push_back(static_cast<char>(uc));
                continue;
            }
            if (pos_ >= s_.size()) {
                if (err) *err = "unterminated escape in safetensors JSON string";
                return false;
            }
            const char esc = s_[pos_++];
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
                    uint32_t cp = 0;
                    if (!parse_hex4(cp)) {
                        if (err) *err = "invalid \\uXXXX escape in safetensors JSON header";
                        return false;
                    }
                    if (cp >= 0xD800u && cp <= 0xDBFFu) {
                        if (pos_ + 2 > s_.size() || s_[pos_] != '\\' || s_[pos_ + 1] != 'u') {
                            if (err) *err = "lone high surrogate in safetensors JSON string";
                            return false;
                        }
                        pos_ += 2;
                        uint32_t lo = 0;
                        if (!parse_hex4(lo) || lo < 0xDC00u || lo > 0xDFFFu) {
                            if (err) *err = "invalid low surrogate in safetensors JSON string";
                            return false;
                        }
                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                    } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                        if (err) *err = "lone low surrogate in safetensors JSON string";
                        return false;
                    }
                    append_utf8(out, cp);
                    break;
                }
                default:
                    if (err) *err = "unsupported escape sequence in safetensors JSON string";
                    return false;
            }
        }
        if (err) *err = "unterminated string in safetensors JSON header";
        return false;
    }

    bool parse_u64(uint64_t& out, std::string* err) {
        skip_ws();
        if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') {
            if (err) *err = "expected unsigned integer in safetensors JSON header";
            return false;
        }
        const size_t start = pos_;
        uint64_t v = 0;
        while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') {
            const uint64_t d = static_cast<uint64_t>(s_[pos_] - '0');
            if (v > (std::numeric_limits<uint64_t>::max() - d) / 10u) {
                if (err) *err = "unsigned integer overflow in safetensors JSON header";
                return false;
            }
            v = v * 10u + d;
            ++pos_;
        }
        if (pos_ - start > 1 && s_[start] == '0') {
            if (err) *err = "leading zero in integer in safetensors JSON header";
            return false;
        }
        out = v;
        return true;
    }

private:
    std::string_view s_;
    size_t pos_ = 0;
};

inline bool parse_header_json(
    std::string_view json,
    std::unordered_map<std::string, std::string>& meta_out,
    std::unordered_map<std::string, ParsedTensorEntry>& tensors_out,
    std::string* err)
{
    meta_out.clear();
    tensors_out.clear();
    StrictJsonCursor cur(json);
    if (!cur.consume('{')) {
        if (err) *err = "safetensors header must be a JSON object";
        return false;
    }
    bool first = true;
    bool saw_metadata = false;
    while (!cur.consume('}')) {
        if (!first && !cur.consume(',')) {
            if (err) *err = "expected ',' or '}' in safetensors JSON header";
            return false;
        }
        first = false;
        std::string key;
        if (!cur.parse_string(key, err)) return false;
        if (!cur.consume(':')) {
            if (err) *err = "expected ':' after key in safetensors JSON header";
            return false;
        }
        if (key == "__metadata__") {
            if (saw_metadata) {
                if (err) *err = "duplicate __metadata__ key in safetensors header";
                return false;
            }
            saw_metadata = true;
            if (!cur.consume('{')) {
                if (err) *err = "__metadata__ must be a JSON object";
                return false;
            }
            bool mfirst = true;
            while (!cur.consume('}')) {
                if (!mfirst && !cur.consume(',')) {
                    if (err) *err = "expected ',' or '}' in __metadata__";
                    return false;
                }
                mfirst = false;
                std::string mk, mv;
                if (!cur.parse_string(mk, err)) return false;
                if (!cur.consume(':')) {
                    if (err) *err = "expected ':' in __metadata__";
                    return false;
                }
                if (!cur.parse_string(mv, err)) return false;
                if (!meta_out.emplace(std::move(mk), std::move(mv)).second) {
                    if (err) *err = "duplicate key inside __metadata__";
                    return false;
                }
            }
            continue;
        }
        if (tensors_out.find(key) != tensors_out.end()) {
            if (err) *err = "duplicate tensor key in safetensors header: " + key;
            return false;
        }
        if (!cur.consume('{')) {
            if (err) *err = "tensor entry must be a JSON object: " + key;
            return false;
        }
        ParsedTensorEntry entry{};
        bool efirst = true;
        while (!cur.consume('}')) {
            if (!efirst && !cur.consume(',')) {
                if (err) *err = "expected ',' or '}' in tensor entry: " + key;
                return false;
            }
            efirst = false;
            std::string fk;
            if (!cur.parse_string(fk, err)) return false;
            if (!cur.consume(':')) {
                if (err) *err = "expected ':' in tensor entry: " + key;
                return false;
            }
            if (fk == "dtype") {
                if (entry.has_dtype) {
                    if (err) *err = "duplicate dtype field in tensor entry: " + key;
                    return false;
                }
                if (!cur.parse_string(entry.dtype, err)) return false;
                entry.has_dtype = true;
            } else if (fk == "shape") {
                if (entry.has_shape) {
                    if (err) *err = "duplicate shape field in tensor entry: " + key;
                    return false;
                }
                if (!cur.consume('[')) {
                    if (err) *err = "shape must be a JSON array in tensor entry: " + key;
                    return false;
                }
                bool sfirst = true;
                while (!cur.consume(']')) {
                    if (!sfirst && !cur.consume(',')) {
                        if (err) *err = "expected ',' or ']' in shape array: " + key;
                        return false;
                    }
                    sfirst = false;
                    uint64_t dim = 0;
                    if (!cur.parse_u64(dim, err)) return false;
                    entry.shape.push_back(dim);
                }
                entry.has_shape = true;
            } else if (fk == "data_offsets") {
                if (entry.has_offsets) {
                    if (err) *err = "duplicate data_offsets field in tensor entry: " + key;
                    return false;
                }
                if (!cur.consume('[')) {
                    if (err) *err = "data_offsets must be a JSON array in tensor entry: " + key;
                    return false;
                }
                uint64_t a = 0, b = 0;
                if (!cur.parse_u64(a, err) || !cur.consume(',') ||
                    !cur.parse_u64(b, err) || !cur.consume(']')) {
                    if (err && err->empty()) *err = "data_offsets must have exactly 2 unsigned integers: " + key;
                    return false;
                }
                entry.off_begin = a;
                entry.off_end = b;
                entry.has_offsets = true;
            } else {
                if (err) *err = "unexpected field '" + fk + "' in tensor entry: " + key;
                return false;
            }
        }
        if (!entry.has_dtype || !entry.has_shape || !entry.has_offsets) {
            if (err) *err = "incomplete tensor entry (need dtype, shape, data_offsets): " + key;
            return false;
        }
        tensors_out.emplace(std::move(key), std::move(entry));
    }
    if (!cur.eof()) {
        if (err) *err = "trailing bytes in safetensors JSON header";
        return false;
    }
    return true;
}

inline bool parse_strict_int(std::string_view s, int& out) noexcept {
    if (s.empty()) return false;
    size_t i = 0;
    bool neg = false;
    if (s[0] == '-') {
        neg = true;
        i = 1;
        if (i >= s.size()) return false;
    }
    int64_t v = 0;
    for (; i < s.size(); ++i) {
        if (s[i] < '0' || s[i] > '9') return false;
        v = v * 10 + static_cast<int64_t>(s[i] - '0');
        if (v > static_cast<int64_t>(std::numeric_limits<int>::max()) + 1LL) return false;
    }
    if (neg) v = -v;
    if (v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max()) return false;
    out = static_cast<int>(v);
    return true;
}

inline bool parse_strict_float(const std::string& s, float& out) noexcept {
    if (s.empty()) return false;
    for (unsigned char c : s) {
        if (std::isspace(c)) return false;
    }
    char* end = nullptr;
    const float v = std::strtof(s.c_str(), &end);
    if (end != s.c_str() + s.size() || !std::isfinite(v)) return false;
    out = v;
    return true;
}

} // namespace detail

// Load and strictly validate eagle3_wideres_tap_bf16.safetensors.
// Pass expected_dim > 0 and/or expected_num_residuals > 0 to enforce exact model dimensions.
inline bool load_safetensors_buffer(
    const uint8_t* data,
    size_t size,
    TapWeights& out,
    int expected_dim = 0,
    int expected_num_residuals = 3,
    std::string* err = nullptr)
{
    out = {};
    auto fail = [&](const std::string& msg) {
        out = {};
        if (err) *err = msg;
        return false;
    };
    if (!data || size < 8u) {
        return fail("safetensors buffer truncated (< 8 bytes)");
    }
    uint64_t header_len = 0;
    for (int i = 0; i < 8; ++i) {
        header_len |= static_cast<uint64_t>(data[i]) << (8 * i);
    }
    if (header_len == 0u || header_len > kMaxHeaderBytes || header_len > size - 8u) {
        return fail("invalid safetensors header length");
    }
    const std::string_view header_json(reinterpret_cast<const char*>(data + 8u), static_cast<size_t>(header_len));
    const uint64_t data_base = 8u + header_len;
    const uint64_t payload_bytes = static_cast<uint64_t>(size) - data_base;

    std::unordered_map<std::string, detail::ParsedTensorEntry> tensors;
    if (!detail::parse_header_json(header_json, out.metadata, tensors, err)) {
        return false;
    }

    // Strict metadata validation matching train_eagle3_wideres_mtp_v5.py export_mtp_v5_bundle().
    auto meta_it = out.metadata.find("schema_version");
    if (meta_it == out.metadata.end() || meta_it->second != kSchemaVersion) {
        return fail("missing or mismatched schema_version (expected '" + std::string(kSchemaVersion) + "')");
    }
    if (auto ait = out.metadata.find("artifact"); ait != out.metadata.end() && ait->second != kArtifactName) {
        return fail("unexpected artifact metadata: '" + ait->second + "'");
    }
    auto mode_it = out.metadata.find("tap_mode");
    if (mode_it == out.metadata.end()) {
        return fail("missing required metadata key 'tap_mode'");
    }
    TapMode mode = TapMode::None;
    if (!parse_tap_mode(mode_it->second, mode)) {
        return fail("invalid tap_mode '" + mode_it->second + "'");
    }

    TapApplyMode apply_mode = TapApplyMode::PersistDecay;
    if (auto it = out.metadata.find("tap_apply_mode"); it != out.metadata.end()) {
        if (!parse_tap_apply_mode(it->second, apply_mode)) {
            return fail("invalid tap_apply_mode '" + it->second + "'");
        }
    }
    float tap_decay = 0.5f;
    if (auto it = out.metadata.find("tap_decay"); it != out.metadata.end()) {
        if (!detail::parse_strict_float(it->second, tap_decay) || tap_decay < 0.0f || tap_decay > 1.0f) {
            return fail("invalid tap_decay '" + it->second + "' (must be finite in [0, 1])");
        }
    }
    int k_mtp = 0;
    if (auto it = out.metadata.find("k_mtp"); it != out.metadata.end()) {
        if (!detail::parse_strict_int(it->second, k_mtp) || k_mtp < 1) {
            return fail("invalid k_mtp metadata '" + it->second + "'");
        }
    }
    int k_steps = 0;
    if (auto it = out.metadata.find("k_steps"); it != out.metadata.end()) {
        if (!detail::parse_strict_int(it->second, k_steps) || k_steps < 1) {
            return fail("invalid k_steps metadata '" + it->second + "'");
        }
    }
    bool enable_pass2 = false;
    if (auto it = out.metadata.find("enable_pass2_loop"); it != out.metadata.end()) {
        if (it->second == "1") enable_pass2 = true;
        else if (it->second == "0") enable_pass2 = false;
        else return fail("invalid enable_pass2_loop metadata '" + it->second + "'");
    }

    // Require exact 2 tensors: eagle3_tap.w_down.weight and eagle3_tap.w_up.weight.
    if (tensors.size() != 2u) {
        return fail("expected exactly 2 tensors in eagle3_wideres_tap safetensors, got " +
                    std::to_string(tensors.size()));
    }
    auto wd_it = tensors.find(std::string(kKeyWDown));
    auto wu_it = tensors.find(std::string(kKeyWUp));
    if (wd_it == tensors.end()) return fail("missing tensor '" + std::string(kKeyWDown) + "'");
    if (wu_it == tensors.end()) return fail("missing tensor '" + std::string(kKeyWUp) + "'");

    const auto& wd = wd_it->second;
    const auto& wu = wu_it->second;
    if (wd.dtype != "BF16") return fail("eagle3_tap.w_down.weight must be BF16, got '" + wd.dtype + "'");
    if (wu.dtype != "BF16") return fail("eagle3_tap.w_up.weight must be BF16, got '" + wu.dtype + "'");
    if (wd.shape.size() != 2u) return fail("eagle3_tap.w_down.weight must be rank-2 [rank, in_streams * dim]");
    if (wu.shape.size() != 2u) return fail("eagle3_tap.w_up.weight must be rank-2 [dim, rank]");

    const uint64_t rank_d = wd.shape[0];
    const uint64_t in_dim = wd.shape[1];
    const uint64_t dim_u  = wu.shape[0];
    const uint64_t rank_u = wu.shape[1];
    if (rank_d == 0u || rank_d != rank_u || rank_d > static_cast<uint64_t>(kMaxRank)) {
        return fail("invalid or mismatched tap rank (must be equal and in [1, 256])");
    }
    if (dim_u == 0u || dim_u > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
        return fail("invalid tap dim");
    }
    if (expected_dim > 0 && dim_u != static_cast<uint64_t>(expected_dim)) {
        return fail("tap dim mismatch: file has " + std::to_string(dim_u) +
                    ", model expects " + std::to_string(expected_dim));
    }
    if (expected_num_residuals <= 0) {
        return fail("expected_num_residuals must be >= 1");
    }
    const int in_streams = in_streams_for_mode(mode, expected_num_residuals);
    const uint64_t expected_in_dim = static_cast<uint64_t>(in_streams) * dim_u;
    if (in_dim != expected_in_dim) {
        return fail("w_down input dim mismatch for tap_mode=" + std::string(tap_mode_name(mode)) +
                    ": got " + std::to_string(in_dim) + ", expected " + std::to_string(expected_in_dim));
    }
    if (auto it = out.metadata.find("tap_rank"); it != out.metadata.end()) {
        int meta_rank = 0;
        if (!detail::parse_strict_int(it->second, meta_rank) ||
            static_cast<uint64_t>(meta_rank) != rank_d) {
            return fail("metadata tap_rank '" + it->second + "' disagrees with tensor rank " +
                        std::to_string(rank_d));
        }
    }

    // Validate exact byte sizes, bounds, no overlap, and full payload coverage.
    auto check_range = [&](const char* name, const detail::ParsedTensorEntry& e, uint64_t elems) -> bool {
        if (e.off_end < e.off_begin) {
            return fail(std::string("negative byte range for ") + name);
        }
        const uint64_t expected_bytes = elems * sizeof(uint16_t);
        if (e.off_end - e.off_begin != expected_bytes) {
            return fail(std::string("byte size mismatch for ") + name);
        }
        if (e.off_end > payload_bytes) {
            return fail(std::string("data_offsets out of bounds for ") + name);
        }
        if ((e.off_begin & 1u) != 0u) {
            return fail(std::string("unaligned BF16 offset for ") + name);
        }
        return true;
    };
    const uint64_t wd_elems = rank_d * in_dim;
    const uint64_t wu_elems = dim_u * rank_u;
    if (!check_range("eagle3_tap.w_down.weight", wd, wd_elems)) return false;
    if (!check_range("eagle3_tap.w_up.weight", wu, wu_elems)) return false;

    std::pair<uint64_t, uint64_t> r0{wd.off_begin, wd.off_end};
    std::pair<uint64_t, uint64_t> r1{wu.off_begin, wu.off_end};
    if (r1.first < r0.first) std::swap(r0, r1);
    if (r0.second > r1.first) {
        return fail("overlapping tensor byte ranges in safetensors payload");
    }
    if (r0.first != 0u || r0.second != r1.first || r1.second != payload_bytes) {
        return fail("safetensors payload contains unreferenced gap or trailing bytes");
    }

    // Copy raw little-endian BF16 payloads and reject NaN/Inf.
    out.w_down_bf16.resize(static_cast<size_t>(wd_elems));
    out.w_up_bf16.resize(static_cast<size_t>(wu_elems));
    std::memcpy(out.w_down_bf16.data(), data + data_base + wd.off_begin, static_cast<size_t>(wd_elems * sizeof(uint16_t)));
    std::memcpy(out.w_up_bf16.data(), data + data_base + wu.off_begin, static_cast<size_t>(wu_elems * sizeof(uint16_t)));
    for (uint16_t b : out.w_down_bf16) {
        if (!std::isfinite(bf16_to_f32(b))) {
            return fail("non-finite BF16 value in eagle3_tap.w_down.weight");
        }
    }
    for (uint16_t b : out.w_up_bf16) {
        if (!std::isfinite(bf16_to_f32(b))) {
            return fail("non-finite BF16 value in eagle3_tap.w_up.weight");
        }
    }

    out.cfg.mode = mode;
    out.cfg.apply_mode = apply_mode;
    out.cfg.tap_decay = tap_decay;
    out.cfg.dim = static_cast<int>(dim_u);
    out.cfg.num_residuals = expected_num_residuals;
    out.cfg.rank = static_cast<int>(rank_d);
    out.cfg.in_streams = in_streams;
    out.cfg.k_mtp = k_mtp;
    out.cfg.k_steps = k_steps;
    out.cfg.enable_pass2_loop = enable_pass2;
    return true;
}

inline bool load_safetensors_file(
    const std::string& path,
    TapWeights& out,
    int expected_dim = 0,
    int expected_num_residuals = 3,
    std::string* err = nullptr)
{
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        out = {};
        if (err) *err = "cannot open eagle3_wideres_tap safetensors file '" + path + "'";
        return false;
    }
    const std::streamoff file_size = ifs.tellg();
    if (file_size < 8 || static_cast<uint64_t>(file_size) > (64ULL << 20)) {
        out = {};
        if (err) *err = "invalid file size for eagle3_wideres_tap safetensors '" + path + "'";
        return false;
    }
    std::vector<uint8_t> buf(static_cast<size_t>(file_size));
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), file_size)) {
        out = {};
        if (err) *err = "failed reading eagle3_wideres_tap safetensors '" + path + "'";
        return false;
    }
    return load_safetensors_buffer(buf.data(), buf.size(), out, expected_dim, expected_num_residuals, err);
}

// Parameter-free per-stream RMSNorm matching train_eagle3_wideres_mtp_v5.py _rms_norm_no_affine().
inline void rms_norm_no_affine_cpu(const float* src, float* dst, int dim, float eps = 1e-5f) noexcept {
    if (!src || !dst || dim <= 0) return;
    double sq = 0.0;
    for (int i = 0; i < dim; ++i) {
        const double v = static_cast<double>(src[i]);
        sq += v * v;
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(sq / static_cast<double>(dim)) + eps);
    for (int i = 0; i < dim; ++i) {
        dst[i] = src[i] * inv;
    }
}

inline float silu_safe_f32(float x) noexcept {
    if (x >= 0.0f) {
        return x / (1.0f + std::exp(-x));
    }
    const float e = std::exp(x);
    return x * (e / (1.0f + e));
}

// CPU reference matching EAGLE3WideResTap.forward():
//   delta = w_up @ SiLU(w_down @ cat([RMSNorm_no_affine(stream_ptrs[s], eps) for s in 0..in_streams-1]))
// If quantize_feats_bf16 is true, rounds intermediate feats and z to BF16 to match pure-BF16 PyTorch eval.
inline void forward_delta_cpu(
    const TapWeights& w,
    const float* const* stream_ptrs,
    float eps,
    float* delta_out,
    bool quantize_feats_bf16 = false)
{
    const int H = w.cfg.dim;
    const int S = w.cfg.in_streams;
    const int R = w.cfg.rank;
    const int in_dim = S * H;
    std::vector<float> feats(static_cast<size_t>(in_dim));
    for (int s = 0; s < S; ++s) {
        float* dst = feats.data() + static_cast<size_t>(s) * static_cast<size_t>(H);
        rms_norm_no_affine_cpu(stream_ptrs[s], dst, H, eps);
        if (quantize_feats_bf16) {
            for (int i = 0; i < H; ++i) dst[i] = bf16_to_f32(f32_to_bf16_rne(dst[i]));
        }
    }
    std::vector<float> z(static_cast<size_t>(R));
    for (int k = 0; k < R; ++k) {
        const uint16_t* row = w.w_down_bf16.data() + static_cast<size_t>(k) * static_cast<size_t>(in_dim);
        float acc = 0.0f;
        for (int j = 0; j < in_dim; ++j) {
            acc = std::fma(bf16_to_f32(row[j]), feats[static_cast<size_t>(j)], acc);
        }
        float zk = silu_safe_f32(acc);
        if (quantize_feats_bf16) zk = bf16_to_f32(f32_to_bf16_rne(zk));
        z[static_cast<size_t>(k)] = zk;
    }
    for (int h = 0; h < H; ++h) {
        const uint16_t* row = w.w_up_bf16.data() + static_cast<size_t>(h) * static_cast<size_t>(R);
        float acc = 0.0f;
        for (int k = 0; k < R; ++k) {
            acc = std::fma(bf16_to_f32(row[k]), z[static_cast<size_t>(k)], acc);
        }
        delta_out[h] = acc;
    }
}

inline void apply_residual_cpu(
    const float* h_prev,
    const float* delta,
    float scale,
    int dim,
    float* h_out) noexcept
{
    for (int i = 0; i < dim; ++i) {
        h_out[i] = std::fma(scale, delta[i], h_prev[i]);
    }
}

// Convenience wrapper matching train_eagle3_wideres_mtp_v5.py stream ordering for all 3 tap modes.
inline bool forward_delta_from_sources_cpu(
    const TapWeights& w,
    const float* wideres_39,   // [num_residuals, dim] (required for wideres3 / hybrid)
    const float* h_12,         // [dim] (required for multitap_12_27_39 / hybrid)
    const float* h_27,         // [dim] (required for multitap_12_27_39 / hybrid)
    const float* h_39,         // [dim] (required for multitap_12_27_39)
    float eps,
    float* delta_out,
    bool quantize_feats_bf16 = false)
{
    if (!delta_out || w.cfg.mode == TapMode::None || w.cfg.in_streams <= 0) return false;
    std::vector<const float*> ptrs;
    ptrs.reserve(static_cast<size_t>(w.cfg.in_streams));
    const int H = w.cfg.dim;
    if (needs_wideres_streams(w.cfg.mode)) {
        if (!wideres_39) return false;
        for (int s = 0; s < w.cfg.num_residuals; ++s) {
            ptrs.push_back(wideres_39 + static_cast<size_t>(s) * static_cast<size_t>(H));
        }
    }
    if (needs_mid_hiddens(w.cfg.mode)) {
        if (!h_12 || !h_27) return false;
        ptrs.push_back(h_12);
        ptrs.push_back(h_27);
        if (w.cfg.mode == TapMode::Multitap12_27_39) {
            if (!h_39) return false;
            ptrs.push_back(h_39);
        }
    }
    if (static_cast<int>(ptrs.size()) != w.cfg.in_streams) return false;
    forward_delta_cpu(w, ptrs.data(), eps, delta_out, quantize_feats_bf16);
    return true;
}

// Callback-based device upload helper so this header stays 100% free of CUDA/HIP headers.
template <typename AllocFn, typename CopyH2DFn, typename RegisterRegionFn>
inline bool upload_weights_via_callbacks(
    const TapWeights& weights,
    int max_verify_rows,
    uint16_t*& d_w_down,
    uint16_t*& d_w_up,
    float*& d_verify_h12,
    float*& d_verify_h27,
    float*& d_last_tap,
    float*& d_z,
    float*& d_delta,
    float*& d_out,
    TapVramBudget& out_budget,
    AllocFn&& alloc_fn,
    CopyH2DFn&& copy_h2d_fn,
    RegisterRegionFn&& reg_fn)
{
    out_budget = compute_vram_budget(
        weights.cfg.mode, weights.cfg.dim, weights.cfg.num_residuals,
        weights.cfg.rank, max_verify_rows);
    if (out_budget.total_bytes == 0u) return false;
    if (!alloc_fn(reinterpret_cast<void**>(&d_w_down), static_cast<size_t>(out_budget.w_down_bytes))) return false;
    if (!alloc_fn(reinterpret_cast<void**>(&d_w_up), static_cast<size_t>(out_budget.w_up_bytes))) return false;
    if (!copy_h2d_fn(d_w_down, weights.w_down_bf16.data(), static_cast<size_t>(out_budget.w_down_bytes))) return false;
    if (!copy_h2d_fn(d_w_up, weights.w_up_bf16.data(), static_cast<size_t>(out_budget.w_up_bytes))) return false;
    reg_fn(d_w_down, static_cast<size_t>(out_budget.w_down_bytes));
    reg_fn(d_w_up, static_cast<size_t>(out_budget.w_up_bytes));
    if (out_budget.verify_h12_bytes > 0u) {
        if (!alloc_fn(reinterpret_cast<void**>(&d_verify_h12), static_cast<size_t>(out_budget.verify_h12_bytes))) return false;
        reg_fn(d_verify_h12, static_cast<size_t>(out_budget.verify_h12_bytes));
    }
    if (out_budget.verify_h27_bytes > 0u) {
        if (!alloc_fn(reinterpret_cast<void**>(&d_verify_h27), static_cast<size_t>(out_budget.verify_h27_bytes))) return false;
        reg_fn(d_verify_h27, static_cast<size_t>(out_budget.verify_h27_bytes));
    }
    if (!alloc_fn(reinterpret_cast<void**>(&d_last_tap), static_cast<size_t>(out_budget.last_tap_bytes))) return false;
    if (!alloc_fn(reinterpret_cast<void**>(&d_z), static_cast<size_t>(out_budget.z_bytes))) return false;
    if (!alloc_fn(reinterpret_cast<void**>(&d_delta), static_cast<size_t>(out_budget.delta_bytes))) return false;
    if (!alloc_fn(reinterpret_cast<void**>(&d_out), static_cast<size_t>(out_budget.out_bytes))) return false;
    reg_fn(d_last_tap, static_cast<size_t>(out_budget.last_tap_bytes));
    reg_fn(d_z, static_cast<size_t>(out_budget.z_bytes));
    reg_fn(d_delta, static_cast<size_t>(out_budget.delta_bytes));
    reg_fn(d_out, static_cast<size_t>(out_budget.out_bytes));
    return true;
}

} // namespace hf::nemochonk::mtp_wideres_tap
