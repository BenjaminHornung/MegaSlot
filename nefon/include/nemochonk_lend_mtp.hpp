#pragma once
// Wave-108: LEND-DSA-MTP (lend_dsa_mtp_v1) Pure C++20 Loader, Certifier & Math Header
// (Zero CUDA/HIP/OpenSSL dependency — compiles cleanly under g++ -std=c++20 -Wall -Wextra -Werror -fsanitize=address,undefined)
//
// Contract: /home/hornung/AI/scratch/w106_prefill/lend_tkm_mtp_engine_spec.md
// Verified real artifact:
//   lend_dsa_mtp_v1_step0.safetensors (459,488 B, SHA-256 f18cf1879b2ceab41a292398ba3cc5291f259673aa25375dbae13d1f2d436604)
//   __metadata__:
//     schema_version       = "lend_dsa_mtp_v1"
//     donor_qo             = "7"
//     donor_megatron_layer = "64"
//     donor_mixer_block    = "36"
//     near_window          = "128"
//     merge_mode           = "lse" | "alpha_blend"
//     q_far_mode           = "frozen_trunk_wq" | "frozen_trunk_wq_lora" | "dedicated_wq_far"
//     reader_head_mask     = "0xFFFF"
//     base_mtp_compat      = "core_v75s_exl3_4b_or_v8"
//   Required tensors:
//     lend.far_lse_bias            : F32 [16]
//     lend.merge_alpha_logit       : F32 [16]
//   Optional tensors (frozen_trunk_wq_lora):
//     lend.q_far_lora_a.weight     : BF16 [r, 3072]
//     lend.q_far_lora_b.weight     : BF16 [4096, r]
//   Optional value-subspace alignment:
//     lend.o_far_lora_a.weight     : BF16 [r_o, 4096]
//     lend.o_far_lora_b.weight     : BF16 [3072, r_o]
//
// Zero-overhead-when-off invariant:
//   Active iff NEFON_MTP_LEND_NEAR_WINDOW > 0 OR NEFON_MTP_LEND_PATH is non-empty.
//   When OFF: 0 B VRAM, 0 files opened, 0 extra launches, bit-identical DIG-MTP / MTP-4b.

#include <algorithm>
#include <array>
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

namespace hf::nemochonk::lend_mtp {

inline constexpr std::string_view kSchemaVersion        = "lend_dsa_mtp_v1";
inline constexpr std::string_view kKeyFarLseBias        = "lend.far_lse_bias";
inline constexpr std::string_view kKeyMergeAlphaLogit   = "lend.merge_alpha_logit";
inline constexpr std::string_view kKeyQFarLoraA         = "lend.q_far_lora_a.weight";
inline constexpr std::string_view kKeyQFarLoraB         = "lend.q_far_lora_b.weight";
inline constexpr std::string_view kKeyOFarLoraA         = "lend.o_far_lora_a.weight";
inline constexpr std::string_view kKeyOFarLoraB         = "lend.o_far_lora_b.weight";

inline constexpr int      kDonorLayerCount     = 8;
inline constexpr int      kMtpEdenLayerIdx     = 8;       // cfg_.num_dsa_layers
inline constexpr int      kModelDim            = 3072;
inline constexpr int      kQDim                = 4096;
inline constexpr int      kNumHeads            = 16;
inline constexpr int      kHeadDim             = 256;
inline constexpr int      kNearWindowMin       = 64;
inline constexpr int      kNearWindowMax       = 1024;
inline constexpr int      kDefaultNearWindow   = 128;
inline constexpr int      kGuardDraftTail      = 8;
inline constexpr int      kMaxLoraRank         = 256;
inline constexpr size_t   kK4V2RowBytes        = 256ULL;
inline constexpr size_t   kBf16KvRowBytes      = size_t(kHeadDim) * 2ULL * sizeof(uint16_t); // 1024 B/tok (K+V)
inline constexpr uint64_t kMaxHeaderBytes      = 16ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kMaxOverlayFileBytes = 64ULL * 1024ULL * 1024ULL;

// Exact Core v7.5-S / Core v8 params.json mappings (verified against params.json).
inline constexpr std::array<int, kDonorLayerCount> kDonorMegatronLayers = {
    5, 12, 21, 30, 39, 48, 57, 64
};
inline constexpr std::array<int, kDonorLayerCount> kDonorMixerBlocks = {
    3, 7, 12, 17, 22, 27, 32, 36
};

// Exact EDEN Rademacher constants matching nefon/csrc/nemochonk/nemochonk_kernels.cu:17944-17946.
inline constexpr uint32_t kEdenRoleKey     = 0x4B455931u; // "KEY1"
inline constexpr uint32_t kEdenRoleValue   = 0x56414C31u; // "VAL1"
inline constexpr uint64_t kEdenDefaultSeed = 0x4544454E5F4B5631ULL; // "EDEN_KV1"

enum class MergeMode : uint8_t {
    Lse        = 0,
    AlphaBlend = 1,
};

enum class QFarMode : uint8_t {
    FrozenTrunkWq     = 0,
    FrozenTrunkWqLora = 1,
    DedicatedWqFar    = 2,
};

inline const char* merge_mode_name(MergeMode m) noexcept {
    switch (m) {
        case MergeMode::Lse:        return "lse";
        case MergeMode::AlphaBlend: return "alpha_blend";
    }
    return "unknown";
}

inline const char* q_far_mode_name(QFarMode m) noexcept {
    switch (m) {
        case QFarMode::FrozenTrunkWq:     return "frozen_trunk_wq";
        case QFarMode::FrozenTrunkWqLora: return "frozen_trunk_wq_lora";
        case QFarMode::DedicatedWqFar:    return "dedicated_wq_far";
    }
    return "unknown";
}

inline bool parse_merge_mode(std::string_view s, MergeMode& out) noexcept {
    if (s == "lse")         { out = MergeMode::Lse; return true; }
    if (s == "alpha_blend") { out = MergeMode::AlphaBlend; return true; }
    return false;
}

inline bool parse_q_far_mode(std::string_view s, QFarMode& out) noexcept {
    if (s == "frozen_trunk_wq")      { out = QFarMode::FrozenTrunkWq; return true; }
    if (s == "frozen_trunk_wq_lora") { out = QFarMode::FrozenTrunkWqLora; return true; }
    if (s == "dedicated_wq_far")     { out = QFarMode::DedicatedWqFar; return true; }
    return false;
}

inline float bf16_to_f32(uint16_t b) noexcept {
    return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

inline constexpr int lend_prefill_skip_before(int end, int near_window) noexcept {
    if (end <= 1 || near_window <= 0 || (end - 1) <= near_window) return 0;
    return end - 1 - near_window;
}

inline constexpr size_t lend_near_ring_bytes(int near_window, bool bf16_ring) noexcept {
    if (near_window <= 0) return 0ULL;
    const size_t slots = static_cast<size_t>(near_window + kGuardDraftTail);
    return slots * (bf16_ring ? kBf16KvRowBytes : kK4V2RowBytes);
}

// ============================================================================
// Pure C++20 SHA-256 (FIPS 180-4, zero external dependencies)
// ============================================================================
namespace detail {

inline constexpr uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
}

inline std::string sha256_hex_bytes(const uint8_t* data, size_t len) {
    static constexpr uint32_t K[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u,
    };
    uint32_t h[8] = {
        0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
        0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u,
    };
    auto process_block = [&](const uint8_t blk[64]) noexcept {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(blk[i * 4 + 0]) << 24) |
                   (uint32_t(blk[i * 4 + 1]) << 16) |
                   (uint32_t(blk[i * 4 + 2]) <<  8) |
                    uint32_t(blk[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a=h[0], b=h[1], c=h[2], d=h[3], e=h[4], f=h[5], g=h[6], hh=h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0]+=a; h[1]+=b; h[2]+=c; h[3]+=d; h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=hh;
    };

    size_t pos = 0;
    while (len - pos >= 64) {
        process_block(data + pos);
        pos += 64;
    }
    uint8_t tail[128]{};
    const size_t rem = len - pos;
    if (rem > 0) std::memcpy(tail, data + pos, rem);
    tail[rem] = 0x80u;
    const size_t pad_blocks = (rem + 1 + 8 > 64) ? 2u : 1u;
    const uint64_t bit_len = static_cast<uint64_t>(len) * 8ULL;
    const size_t len_off = pad_blocks * 64u - 8u;
    for (int i = 0; i < 8; ++i) {
        tail[len_off + size_t(i)] = static_cast<uint8_t>((bit_len >> (56 - 8 * i)) & 0xFFu);
    }
    process_block(tail);
    if (pad_blocks == 2u) process_block(tail + 64);

    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            out[size_t(i * 8 + j)] = kHex[(h[i] >> (28 - 4 * j)) & 0xFu];
        }
    }
    return out;
}

inline bool set_err(std::string* err, std::string msg) {
    if (err) *err = std::move(msg);
    return false;
}

inline bool parse_strict_int(std::string_view sv, int& out) noexcept {
    if (sv.empty()) return false;
    std::string s(sv);
    char* endp = nullptr;
    const long long v = std::strtoll(s.c_str(), &endp, 10);
    if (endp != s.c_str() + s.size()) return false;
    if (v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max()) return false;
    out = static_cast<int>(v);
    return true;
}

inline bool parse_u16_mask(std::string_view sv, uint16_t& out) noexcept {
    if (sv.empty()) return false;
    std::string s(sv);
    char* endp = nullptr;
    const unsigned long long v = std::strtoull(s.c_str(), &endp, 0);
    if (endp != s.c_str() + s.size()) return false;
    if (v == 0ULL || v > 0xFFFFULL) return false;
    out = static_cast<uint16_t>(v);
    return true;
}

struct TensorEntry {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t begin = 0;
    uint64_t end = 0;
};

struct JsonCursor {
    const char* p = nullptr;
    const char* end = nullptr;

    void skip_ws() noexcept {
        while (p < end && std::isspace(static_cast<unsigned char>(*p))) ++p;
    }

    bool consume(char ch) noexcept {
        skip_ws();
        if (p < end && *p == ch) { ++p; return true; }
        return false;
    }

    bool parse_string(std::string& out) {
        skip_ws();
        if (p >= end || *p != '"') return false;
        ++p;
        out.clear();
        while (p < end) {
            char c = *p++;
            if (c == '"') return true;
            if (c == '\\') {
                if (p >= end) return false;
                char esc = *p++;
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
                        if (end - p < 4) return false;
                        uint32_t cp = 0;
                        for (int i = 0; i < 4; ++i) {
                            char h = *p++;
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= uint32_t(h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= uint32_t(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= uint32_t(h - 'A' + 10);
                            else return false;
                        }
                        if (cp < 0x80u) out.push_back(static_cast<char>(cp));
                        else out.push_back('?');
                        break;
                    }
                    default: return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_u64(uint64_t& out) noexcept {
        skip_ws();
        if (p >= end || !std::isdigit(static_cast<unsigned char>(*p))) return false;
        uint64_t v = 0;
        while (p < end && std::isdigit(static_cast<unsigned char>(*p))) {
            const uint64_t d = static_cast<uint64_t>(*p++ - '0');
            if (v > (std::numeric_limits<uint64_t>::max() - d) / 10ULL) return false;
            v = v * 10ULL + d;
        }
        out = v;
        return true;
    }

    bool parse_i64(int64_t& out) noexcept {
        skip_ws();
        if (p >= end) return false;
        bool neg = false;
        if (*p == '-') { neg = true; ++p; }
        uint64_t mag = 0;
        if (!parse_u64(mag)) return false;
        if (neg) {
            if (mag > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1ULL) return false;
            out = (mag == static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1ULL)
                ? std::numeric_limits<int64_t>::min()
                : -static_cast<int64_t>(mag);
        } else {
            if (mag > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) return false;
            out = static_cast<int64_t>(mag);
        }
        return true;
    }

    bool skip_value() {
        skip_ws();
        if (p >= end) return false;
        if (*p == '"') { std::string tmp; return parse_string(tmp); }
        if (*p == '{') {
            ++p;
            if (consume('}')) return true;
            for (;;) {
                std::string k;
                if (!parse_string(k) || !consume(':') || !skip_value()) return false;
                if (consume('}')) return true;
                if (!consume(',')) return false;
            }
        }
        if (*p == '[') {
            ++p;
            if (consume(']')) return true;
            for (;;) {
                if (!skip_value()) return false;
                if (consume(']')) return true;
                if (!consume(',')) return false;
            }
        }
        while (p < end && *p != ',' && *p != '}' && *p != ']' &&
               !std::isspace(static_cast<unsigned char>(*p))) {
            ++p;
        }
        return true;
    }
};

inline bool parse_safetensors_header(
    const char* hdr_json,
    size_t hdr_len,
    std::unordered_map<std::string, std::string>& metadata,
    std::unordered_map<std::string, TensorEntry>& tensors,
    std::string* err)
{
    metadata.clear();
    tensors.clear();
    JsonCursor cur{hdr_json, hdr_json + hdr_len};
    if (!cur.consume('{')) return set_err(err, "safetensors header must start with '{'");
    if (cur.consume('}')) {
        cur.skip_ws();
        return (cur.p == cur.end) ? true : set_err(err, "trailing bytes after header object");
    }
    for (;;) {
        std::string key;
        if (!cur.parse_string(key)) return set_err(err, "failed to parse header key");
        if (!cur.consume(':')) return set_err(err, "expected ':' after header key");
        if (key == "__metadata__") {
            if (!cur.consume('{')) return set_err(err, "__metadata__ must be an object");
            if (!cur.consume('}')) {
                for (;;) {
                    std::string mk, mv;
                    if (!cur.parse_string(mk) || !cur.consume(':') || !cur.parse_string(mv)) {
                        return set_err(err, "invalid __metadata__ string entry");
                    }
                    metadata[std::move(mk)] = std::move(mv);
                    if (cur.consume('}')) break;
                    if (!cur.consume(',')) return set_err(err, "expected ',' or '}' in __metadata__");
                }
            }
        } else {
            TensorEntry te{};
            bool has_dtype = false, has_shape = false, has_offsets = false;
            if (!cur.consume('{')) return set_err(err, "tensor entry must be an object: " + key);
            if (!cur.consume('}')) {
                for (;;) {
                    std::string tk;
                    if (!cur.parse_string(tk) || !cur.consume(':')) {
                        return set_err(err, "invalid tensor field in " + key);
                    }
                    if (tk == "dtype") {
                        if (!cur.parse_string(te.dtype)) return set_err(err, "invalid dtype in " + key);
                        has_dtype = true;
                    } else if (tk == "shape") {
                        if (!cur.consume('[')) return set_err(err, "shape must be array in " + key);
                        if (!cur.consume(']')) {
                            for (;;) {
                                int64_t dim = 0;
                                if (!cur.parse_i64(dim) || dim < 0) {
                                    return set_err(err, "invalid negative/non-int shape dim in " + key);
                                }
                                te.shape.push_back(dim);
                                if (cur.consume(']')) break;
                                if (!cur.consume(',')) return set_err(err, "expected ',' or ']' in shape of " + key);
                            }
                        }
                        has_shape = true;
                    } else if (tk == "data_offsets") {
                        if (!cur.consume('[') || !cur.parse_u64(te.begin) ||
                            !cur.consume(',') || !cur.parse_u64(te.end) || !cur.consume(']')) {
                            return set_err(err, "invalid data_offsets in " + key);
                        }
                        has_offsets = true;
                    } else {
                        if (!cur.skip_value()) return set_err(err, "failed to skip unknown field in " + key);
                    }
                    if (cur.consume('}')) break;
                    if (!cur.consume(',')) return set_err(err, "expected ',' or '}' in tensor " + key);
                }
            }
            if (!has_dtype || !has_shape || !has_offsets) {
                return set_err(err, "tensor missing dtype/shape/data_offsets: " + key);
            }
            if (te.end < te.begin) return set_err(err, "data_offsets reversed for " + key);
            if (!tensors.emplace(std::move(key), std::move(te)).second) {
                return set_err(err, "duplicate tensor entry in header");
            }
        }
        if (cur.consume('}')) break;
        if (!cur.consume(',')) return set_err(err, "expected ',' or '}' in safetensors header");
    }
    cur.skip_ws();
    if (cur.p != cur.end) return set_err(err, "trailing garbage in safetensors header");
    return true;
}

inline bool is_forbidden_duplicated_trunk_tensor(std::string_view name) noexcept {
    // Zero-copy invariant: donor wq, K/V caches, and indexer weights MUST NOT be duplicated in overlay.
    if (name.rfind("layers.", 0) == 0) return true;
    if (name.find("attention.wq.") != std::string_view::npos) return true;
    if (name.find("attention.indexer.") != std::string_view::npos) return true;
    if (name.find("kv_cache") != std::string_view::npos) return true;
    return false;
}

inline uint64_t read_u64_le(const uint8_t* p) noexcept {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= (uint64_t(p[i]) << (8 * i));
    return v;
}

inline uint16_t read_u16_le(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(uint16_t(p[0]) | (uint16_t(p[1]) << 8));
}

inline float read_f32_le(const uint8_t* p) noexcept {
    const uint32_t u = uint32_t(p[0]) | (uint32_t(p[1]) << 8) |
                       (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
    return std::bit_cast<float>(u);
}

} // namespace detail

// ============================================================================
// Pure C++20 EDEN Rademacher + Orthonormal WHT-256 + Exact Online LSE Merge
// ============================================================================

inline uint64_t eden_splitmix64(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline uint8_t eden_rademacher_byte(uint32_t layer_idx, uint32_t role_tag, int lane) noexcept {
    uint64_t state = kEdenDefaultSeed
                   ^ (static_cast<uint64_t>(layer_idx) * 0xD1B54A32D192ED03ULL)
                   ^ (static_cast<uint64_t>(role_tag) * 0x94D049BB133111EBULL);
    const int target_chunk = lane >> 3;
    uint64_t chosen = 0ULL;
    for (int c = 0; c < 4; ++c) {
        const uint64_t bits = eden_splitmix64(state);
        if (c == target_chunk) chosen = bits;
    }
    return static_cast<uint8_t>((chosen >> ((lane & 7) << 3)) & 0xFFULL);
}

inline void eden_apply_signs_256(float vec[kHeadDim], uint32_t layer_idx, uint32_t role_tag) noexcept {
    for (int lane = 0; lane < 32; ++lane) {
        const uint8_t sb = eden_rademacher_byte(layer_idx, role_tag, lane);
        const int base = lane * 8;
        for (int j = 0; j < 8; ++j) {
            vec[base + j] *= ((sb >> j) & 1u) ? 1.0f : -1.0f;
        }
    }
}

inline void wht256_orthonormal_inplace(float vec[kHeadDim]) noexcept {
    for (int step = 1; step < kHeadDim; step <<= 1) {
        for (int i = 0; i < kHeadDim; i += step * 2) {
            for (int j = 0; j < step; ++j) {
                const float a = vec[i + j];
                const float b = vec[i + j + step];
                vec[i + j]        = a + b;
                vec[i + j + step] = a - b;
            }
        }
    }
    constexpr float kInvSqrt256 = 1.0f / 16.0f;
    for (int i = 0; i < kHeadDim; ++i) vec[i] *= kInvSqrt256;
}

// Forward EDEN rotation (raw -> rotated donor/MTP space): sign -> WHT256.
inline void eden_rotate_256(float vec[kHeadDim], uint32_t layer_idx, uint32_t role_tag) noexcept {
    eden_apply_signs_256(vec, layer_idx, role_tag);
    wht256_orthonormal_inplace(vec);
}

// Inverse EDEN rotation (rotated donor/MTP space -> raw): WHT256 -> sign.
// Exact involution with eden_rotate_256 because both WHT256 and +/-1 diag are self-inverse.
inline void eden_unrotate_256(float vec[kHeadDim], uint32_t layer_idx, uint32_t role_tag) noexcept {
    wht256_orthonormal_inplace(vec);
    eden_apply_signs_256(vec, layer_idx, role_tag);
}

// Exact double-safe online LSE merge matching lend_tkm_mtp_engine_spec.md §2.3.
// Requires BOTH o_near and o_far to already be unrotated into raw space!
inline void lse_merge_head_256(
    const float o_near[kHeadDim],
    float lse_near,
    const float o_far[kHeadDim],
    float lse_far,
    float delta_h,
    float o_out[kHeadDim],
    float& lse_out) noexcept
{
    constexpr float kNegInfCutoff = -1e30f;
    const bool e_n = !std::isfinite(lse_near) || lse_near <= kNegInfCutoff;
    const bool e_f = !std::isfinite(lse_far)  || lse_far  <= kNegInfCutoff;
    if (e_n && e_f) {
        std::memset(o_out, 0, sizeof(float) * kHeadDim);
        lse_out = -std::numeric_limits<float>::infinity();
        return;
    }
    if (e_f) {
        std::memcpy(o_out, o_near, sizeof(float) * kHeadDim);
        lse_out = lse_near;
        return;
    }
    if (e_n) {
        std::memcpy(o_out, o_far, sizeof(float) * kHeadDim);
        lse_out = lse_far + delta_h;
        return;
    }
    const double lf = static_cast<double>(lse_far) + static_cast<double>(delta_h);
    const double ln = static_cast<double>(lse_near);
    const double m  = (ln >= lf) ? ln : lf;
    const double wn = std::exp(ln - m);
    const double wf = std::exp(lf - m);
    const double inv = 1.0 / (wn + wf);
    for (int d = 0; d < kHeadDim; ++d) {
        o_out[d] = static_cast<float>(
            (wn * static_cast<double>(o_near[d]) + wf * static_cast<double>(o_far[d])) * inv);
    }
    lse_out = static_cast<float>(m + std::log(wn + wf));
}

// End-to-end EDEN-safe merge: unrotates rotated far output (donor_qo) and optional rotated
// near output (MTP layer 8) into raw space BEFORE applying exact online LSE merge (or alpha_blend).
inline void eden_unrotate_and_merge_head_256(
    const float o_near_in[kHeadDim],
    float lse_near,
    bool near_is_k4v2_rotated,
    uint32_t near_eden_layer,
    const float o_far_rotated[kHeadDim],
    float lse_far,
    uint32_t donor_qo,
    MergeMode merge_mode,
    float far_lse_bias,
    float merge_alpha_logit,
    float o_out[kHeadDim],
    float& lse_out) noexcept
{
    float n_raw[kHeadDim];
    float f_raw[kHeadDim];
    std::memcpy(n_raw, o_near_in, sizeof(n_raw));
    std::memcpy(f_raw, o_far_rotated, sizeof(f_raw));
    if (near_is_k4v2_rotated) {
        eden_unrotate_256(n_raw, near_eden_layer, kEdenRoleValue);
    }
    eden_unrotate_256(f_raw, donor_qo, kEdenRoleValue);
    if (merge_mode == MergeMode::AlphaBlend) {
        const float g = 1.0f / (1.0f + std::exp(-merge_alpha_logit));
        const float gn = 1.0f - g;
        for (int d = 0; d < kHeadDim; ++d) {
            o_out[d] = gn * n_raw[d] + g * f_raw[d];
        }
        lse_out = lse_near;
        return;
    }
    lse_merge_head_256(n_raw, lse_near, f_raw, lse_far, far_lse_bias, o_out, lse_out);
}

// ============================================================================
// Overlay Metadata & Loaded Weights (Certified)
// ============================================================================

struct LendMtpMetadata {
    std::string schema_version;
    int donor_qo = -1;
    int donor_megatron_layer = -1;
    int donor_mixer_block = -1;
    int near_window = 0;
    MergeMode merge_mode = MergeMode::Lse;
    QFarMode q_far_mode = QFarMode::FrozenTrunkWq;
    uint16_t reader_head_mask = 0xFFFFu;
    std::string base_mtp_compat;
};

struct LendMtpOverlay {
    bool loaded = false;
    bool zero_copy_verified = false;
    bool step0_zero_perturbation = false;
    uint64_t file_bytes = 0;
    std::string sha256_hex;
    LendMtpMetadata meta{};

    std::array<float, kNumHeads> far_lse_bias{};
    std::array<float, kNumHeads> merge_alpha_logit{};

    int q_far_lora_rank = 0;
    std::vector<uint16_t> q_far_lora_a_bf16; // [rank, 3072]
    std::vector<uint16_t> q_far_lora_b_bf16; // [4096, rank]

    int o_far_lora_rank = 0;
    std::vector<uint16_t> o_far_lora_a_bf16; // [rank, 4096]
    std::vector<uint16_t> o_far_lora_b_bf16; // [3072, rank]

    size_t tensor_count = 0;

    void clear() noexcept {
        loaded = false;
        zero_copy_verified = false;
        step0_zero_perturbation = false;
        file_bytes = 0;
        sha256_hex.clear();
        meta = LendMtpMetadata{};
        far_lse_bias.fill(0.0f);
        merge_alpha_logit.fill(0.0f);
        q_far_lora_rank = 0;
        q_far_lora_a_bf16.clear();
        q_far_lora_b_bf16.clear();
        o_far_lora_rank = 0;
        o_far_lora_a_bf16.clear();
        o_far_lora_b_bf16.clear();
        tensor_count = 0;
    }

    uint64_t overlay_weight_bytes() const noexcept {
        return static_cast<uint64_t>(
            far_lse_bias.size() * sizeof(float) +
            merge_alpha_logit.size() * sizeof(float) +
            q_far_lora_a_bf16.size() * sizeof(uint16_t) +
            q_far_lora_b_bf16.size() * sizeof(uint16_t) +
            o_far_lora_a_bf16.size() * sizeof(uint16_t) +
            o_far_lora_b_bf16.size() * sizeof(uint16_t));
    }
};

// Loads, parses, and strictly certifies a lend_dsa_mtp_v1 safetensors overlay file.
inline bool load_and_certify_lend_overlay(
    const std::string& path,
    LendMtpOverlay& out,
    std::string* err = nullptr)
{
    out.clear();
    if (path.empty()) return detail::set_err(err, "empty LEND overlay path");

    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return detail::set_err(err, "failed to open LEND overlay file: " + path);
    const std::streamoff fsize_off = ifs.tellg();
    if (fsize_off < 8) return detail::set_err(err, "LEND overlay file too small (<8 B)");
    const uint64_t fsize = static_cast<uint64_t>(fsize_off);
    if (fsize > kMaxOverlayFileBytes) return detail::set_err(err, "LEND overlay file exceeds 64 MiB cap");

    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(fsize));
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(fsize))) {
        return detail::set_err(err, "failed to read LEND overlay file: " + path);
    }

    const uint64_t hdr_len = detail::read_u64_le(buf.data());
    if (hdr_len == 0 || hdr_len > kMaxHeaderBytes || hdr_len > fsize - 8ULL) {
        return detail::set_err(err, "invalid safetensors header length");
    }
    const uint64_t data_base = 8ULL + hdr_len;
    const uint64_t data_size = fsize - data_base;

    std::unordered_map<std::string, std::string> raw_meta;
    std::unordered_map<std::string, detail::TensorEntry> tensors;
    if (!detail::parse_safetensors_header(
            reinterpret_cast<const char*>(buf.data() + 8),
            static_cast<size_t>(hdr_len),
            raw_meta, tensors, err)) {
        return false;
    }

    // 1. Validate __metadata__
    auto req_meta = [&](std::string_view key, std::string& val) -> bool {
        auto it = raw_meta.find(std::string(key));
        if (it == raw_meta.end() || it->second.empty()) {
            return detail::set_err(err, "missing __metadata__ key: " + std::string(key));
        }
        val = it->second;
        return true;
    };

    LendMtpMetadata meta{};
    std::string tmp;
    if (!req_meta("schema_version", meta.schema_version)) return false;
    if (meta.schema_version != kSchemaVersion) {
        return detail::set_err(err, "unsupported schema_version: " + meta.schema_version);
    }
    if (!req_meta("donor_qo", tmp) || !detail::parse_strict_int(tmp, meta.donor_qo) ||
        meta.donor_qo < 0 || meta.donor_qo >= kDonorLayerCount) {
        return detail::set_err(err, "invalid donor_qo (expected 0..7)");
    }
    if (!req_meta("donor_megatron_layer", tmp) || !detail::parse_strict_int(tmp, meta.donor_megatron_layer) ||
        meta.donor_megatron_layer != kDonorMegatronLayers[size_t(meta.donor_qo)]) {
        return detail::set_err(err, "donor_megatron_layer mismatch for donor_qo=" + std::to_string(meta.donor_qo));
    }
    if (!req_meta("donor_mixer_block", tmp) || !detail::parse_strict_int(tmp, meta.donor_mixer_block) ||
        meta.donor_mixer_block != kDonorMixerBlocks[size_t(meta.donor_qo)]) {
        return detail::set_err(err, "donor_mixer_block mismatch for donor_qo=" + std::to_string(meta.donor_qo));
    }
    if (!req_meta("near_window", tmp) || !detail::parse_strict_int(tmp, meta.near_window) ||
        meta.near_window < kNearWindowMin || meta.near_window > kNearWindowMax) {
        return detail::set_err(err, "invalid near_window (expected 64..1024)");
    }
    if (!req_meta("merge_mode", tmp) || !parse_merge_mode(tmp, meta.merge_mode)) {
        return detail::set_err(err, "invalid merge_mode: " + tmp);
    }
    if (!req_meta("q_far_mode", tmp) || !parse_q_far_mode(tmp, meta.q_far_mode)) {
        return detail::set_err(err, "invalid q_far_mode: " + tmp);
    }
    if (!req_meta("reader_head_mask", tmp) || !detail::parse_u16_mask(tmp, meta.reader_head_mask)) {
        return detail::set_err(err, "invalid reader_head_mask (expected non-zero u16)");
    }
    if (!req_meta("base_mtp_compat", meta.base_mtp_compat)) return false;

    // 2. Verify zero-copy invariant (no duplicated trunk weights) and disjoint in-bounds spans.
    std::vector<std::pair<uint64_t, uint64_t>> spans;
    spans.reserve(tensors.size());
    for (const auto& [name, te] : tensors) {
        if (detail::is_forbidden_duplicated_trunk_tensor(name)) {
            return detail::set_err(err, "zero_copy violation: forbidden duplicated trunk tensor " + name);
        }
        if (te.end > data_size || te.begin > te.end) {
            return detail::set_err(err, "tensor data_offsets out of bounds: " + name);
        }
        spans.emplace_back(te.begin, te.end);
    }
    std::sort(spans.begin(), spans.end());
    for (size_t i = 1; i < spans.size(); ++i) {
        if (spans[i].first < spans[i - 1].second) {
            return detail::set_err(err, "overlapping tensor data_offsets in LEND overlay");
        }
    }

    auto read_f32_16 = [&](std::string_view key, std::array<float, kNumHeads>& dst) -> bool {
        auto it = tensors.find(std::string(key));
        if (it == tensors.end()) return detail::set_err(err, "missing required tensor: " + std::string(key));
        const auto& te = it->second;
        if (te.dtype != "F32") return detail::set_err(err, "expected F32 dtype for " + std::string(key));
        if (te.shape.size() != 1 || te.shape[0] != kNumHeads) {
            return detail::set_err(err, "expected shape [16] for " + std::string(key));
        }
        if (te.end - te.begin != size_t(kNumHeads) * sizeof(float)) {
            return detail::set_err(err, "byte size mismatch for " + std::string(key));
        }
        const uint8_t* ptr = buf.data() + data_base + te.begin;
        for (int h = 0; h < kNumHeads; ++h) {
            const float v = detail::read_f32_le(ptr + size_t(h) * sizeof(float));
            if (!std::isfinite(v)) return detail::set_err(err, "non-finite value in " + std::string(key));
            dst[size_t(h)] = v;
        }
        return true;
    };

    if (!read_f32_16(kKeyFarLseBias, out.far_lse_bias)) return false;
    if (!read_f32_16(kKeyMergeAlphaLogit, out.merge_alpha_logit)) return false;

    auto read_bf16_2d = [&](std::string_view key, const detail::TensorEntry& te,
                            std::vector<uint16_t>& dst) -> bool {
        if (te.dtype != "BF16") return detail::set_err(err, "expected BF16 dtype for " + std::string(key));
        if (te.shape.size() != 2 || te.shape[0] <= 0 || te.shape[1] <= 0) {
            return detail::set_err(err, "expected rank-2 positive shape for " + std::string(key));
        }
        const uint64_t r = static_cast<uint64_t>(te.shape[0]);
        const uint64_t c = static_cast<uint64_t>(te.shape[1]);
        if (r > (std::numeric_limits<uint64_t>::max() / 2ULL) / c) {
            return detail::set_err(err, "shape overflow for " + std::string(key));
        }
        const uint64_t elems = r * c;
        const uint64_t need_bytes = elems * sizeof(uint16_t);
        if (te.end - te.begin != need_bytes) {
            return detail::set_err(err, "byte size mismatch for " + std::string(key));
        }
        dst.resize(static_cast<size_t>(elems));
        const uint8_t* ptr = buf.data() + data_base + te.begin;
        for (size_t i = 0; i < dst.size(); ++i) {
            const uint16_t b = detail::read_u16_le(ptr + i * 2u);
            if (!std::isfinite(bf16_to_f32(b))) {
                return detail::set_err(err, "non-finite BF16 value in " + std::string(key));
            }
            dst[i] = b;
        }
        return true;
    };

    // 3. Optional q_far_lora_{a,b}
    const auto qa_it = tensors.find(std::string(kKeyQFarLoraA));
    const auto qb_it = tensors.find(std::string(kKeyQFarLoraB));
    if (meta.q_far_mode == QFarMode::FrozenTrunkWqLora) {
        if (qa_it == tensors.end() || qb_it == tensors.end()) {
            return detail::set_err(err, "frozen_trunk_wq_lora requires both q_far_lora_a and q_far_lora_b");
        }
        if (qa_it->second.shape.size() != 2 || qb_it->second.shape.size() != 2 ||
            qa_it->second.shape[1] != kModelDim || qb_it->second.shape[0] != kQDim ||
            qa_it->second.shape[0] != qb_it->second.shape[1] ||
            qa_it->second.shape[0] <= 0 || qa_it->second.shape[0] > kMaxLoraRank) {
            return detail::set_err(err, "invalid q_far_lora shapes (expected A=[r,3072], B=[4096,r])");
        }
        if (!read_bf16_2d(kKeyQFarLoraA, qa_it->second, out.q_far_lora_a_bf16)) return false;
        if (!read_bf16_2d(kKeyQFarLoraB, qb_it->second, out.q_far_lora_b_bf16)) return false;
        out.q_far_lora_rank = static_cast<int>(qa_it->second.shape[0]);
    } else if (qa_it != tensors.end() || qb_it != tensors.end()) {
        return detail::set_err(err, "unexpected q_far_lora tensors for q_far_mode=" + std::string(q_far_mode_name(meta.q_far_mode)));
    }

    // 4. Optional o_far_lora_{a,b}
    const auto oa_it = tensors.find(std::string(kKeyOFarLoraA));
    const auto ob_it = tensors.find(std::string(kKeyOFarLoraB));
    if (oa_it != tensors.end() || ob_it != tensors.end()) {
        if (oa_it == tensors.end() || ob_it == tensors.end()) {
            return detail::set_err(err, "incomplete o_far_lora pair");
        }
        if (oa_it->second.shape.size() != 2 || ob_it->second.shape.size() != 2 ||
            oa_it->second.shape[1] != kQDim || ob_it->second.shape[0] != kModelDim ||
            oa_it->second.shape[0] != ob_it->second.shape[1] ||
            oa_it->second.shape[0] <= 0 || oa_it->second.shape[0] > kMaxLoraRank) {
            return detail::set_err(err, "invalid o_far_lora shapes (expected A=[r,4096], B=[3072,r])");
        }
        if (!read_bf16_2d(kKeyOFarLoraA, oa_it->second, out.o_far_lora_a_bf16)) return false;
        if (!read_bf16_2d(kKeyOFarLoraB, ob_it->second, out.o_far_lora_b_bf16)) return false;
        out.o_far_lora_rank = static_cast<int>(oa_it->second.shape[0]);
    }

    // 5. Certify step-0 zero-perturbation parity
    bool zero_bias = true;
    for (float v : out.far_lse_bias) {
        if (v != 0.0f) { zero_bias = false; break; }
    }
    bool zero_q_b = true;
    for (uint16_t b : out.q_far_lora_b_bf16) {
        if (bf16_to_f32(b) != 0.0f) { zero_q_b = false; break; }
    }
    bool zero_o_b = true;
    for (uint16_t b : out.o_far_lora_b_bf16) {
        if (bf16_to_f32(b) != 0.0f) { zero_o_b = false; break; }
    }

    out.loaded = true;
    out.zero_copy_verified = true;
    out.step0_zero_perturbation = zero_bias && zero_q_b && zero_o_b;
    out.file_bytes = fsize;
    out.sha256_hex = detail::sha256_hex_bytes(buf.data(), buf.size());
    out.meta = std::move(meta);
    out.tensor_count = tensors.size();
    return true;
}

inline int resolve_near_window(const char* env_val, const LendMtpOverlay& overlay) noexcept {
    if (env_val && env_val[0] != '\0') {
        char* endp = nullptr;
        const long long v = std::strtoll(env_val, &endp, 10);
        if (endp != env_val && *endp == '\0') {
            if (v <= 0) return 0;
            return static_cast<int>(std::clamp<long long>(v, kNearWindowMin, kNearWindowMax));
        }
        return 0;
    }
    return overlay.loaded ? overlay.meta.near_window : 0;
}

} // namespace hf::nemochonk::lend_mtp
