#pragma once
// Wave-108K: WSP 2.0 (wsp2_surgery_pack_v1) Pure C++20 Safetensors Loader,
// Bounds-Checked Parser, FIPS 180-4 SHA-256 Verifier, & S1/S2/S4 Certifier.
//
// Zero CUDA/HIP/OpenSSL dependency — compiles cleanly under:
//   g++ -std=c++20 -Wall -Wextra -Werror -fsanitize=address,undefined
//
// Contract: /home/hornung/AI/scratch/w106_prefill/wsp2_surgery_pack_v1/engine_contract_wsp2_v1.json
// Real pack: wsp2_surgery_pack_v1.safetensors (422,892 B)
//   SHA-256: 899e26ad2ca0fc69b8b4ac4e48831db71cb913339b77c9254553bdc9399e2ccc
//
// Budget & placement invariants:
//   - S1 Thinkingless 2.0: 8 DSA sublayers [5,12,21,30,39,48,57,64], rank-1 wo
//     lora_A [1,4096] F32 + lora_B [3072,1] F32 = 229,376 B (224.00 KiB MALL).
//   - S2 Anti-Sycophancy: 12 hotspot blocks [15..26], epistemic_directions_delta
//     [12,1,3072] F32 = 147,456 B (144.00 KiB MALL) + 144 B aux = 147,600 B.
//   - S1 + S2 total MALL: 376,976 B (368.140625 KiB) <= 409,600 B contract cap.
//   - S4 dead-token rescue: 7 Tekken control tokens [14,15,16,19,24,25,33]
//     rescue_vectors [7,3072] BF16 (43,008 B) + target_token_ids [7] I32 (28 B)
//     = 43,036 B host RAM patch (0 B MALL); other 147,449 vocab rows untouched!
//   - Total pack tensor payload: 420,012 B; permanent trunk VRAM growth: 0 B.
//
// Zero-overhead-when-off invariant:
//   Gated by opt-in NEFON_WSP2_SURGERY_PATH (string, default "").
//   When empty/unset: 0 files opened, 0 B MALL/VRAM, 0 runtime changes.

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace hf::nemochonk::wsp2 {

// ---------------------------------------------------------------------------
// 1. Contract Constants & Exact Budgets (engine_contract_wsp2_v1)
// ---------------------------------------------------------------------------

inline constexpr std::string_view kSchemaVersion   = "wsp2_surgery_pack_v1";
inline constexpr std::string_view kExpectedMode    = "real_checkpoint";
inline constexpr std::string_view kCanonicalPackSha256 =
    "899e26ad2ca0fc69b8b4ac4e48831db71cb913339b77c9254553bdc9399e2ccc";

inline constexpr size_t kHiddenDim       = 3072u;
inline constexpr size_t kQDim            = 4096u;
inline constexpr size_t kVocabSize       = 147456u;
inline constexpr size_t kNumDsaSublayers = 8u;
inline constexpr size_t kNumHotspots     = 12u;
inline constexpr size_t kNumDeadTokens   = 7u;
inline constexpr size_t kNumOutlierCh    = 6u;
inline constexpr size_t kExpectedUntouchedVocabRows = kVocabSize - kNumDeadTokens; // 147,449
inline constexpr size_t kExpectedTensorCount = (kNumDsaSublayers * 2u) + 4u + 2u;  // 22

inline constexpr std::array<int32_t, kNumDsaSublayers> kDsaSublayers = {
    5, 12, 21, 30, 39, 48, 57, 64
};
inline constexpr std::array<int32_t, kNumHotspots> kS2HotspotBlocks = {
    15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26
};
inline constexpr std::array<int32_t, kNumDeadTokens> kDeadControlTokens = {
    14, 15, 16, 19, 24, 25, 33
};
inline constexpr std::array<std::string_view, kNumDeadTokens> kDeadControlNames = {
    "[PREFIX]",
    "[MIDDLE]",
    "[SUFFIX]",
    "[TOOL_CONTENT]",
    "[AUDIO]",
    "[BEGIN_AUDIO]",
    "[CALL_ID]",
};
inline constexpr std::array<size_t, kNumOutlierCh> kOutlierChannels = {
    47u, 568u, 1455u, 1688u, 1750u, 2389u
};

inline constexpr uint64_t kS1LoraABytesPerLayer = uint64_t{kQDim} * sizeof(float);       // 16,384 B
inline constexpr uint64_t kS1LoraBBytesPerLayer = uint64_t{kHiddenDim} * sizeof(float);  // 12,288 B
inline constexpr uint64_t kS1MallBytesExact     = kNumDsaSublayers * (kS1LoraABytesPerLayer + kS1LoraBBytesPerLayer); // 229,376 B (224 KiB)
inline constexpr uint64_t kS1MallCapBytes       = 229376ull;

inline constexpr uint64_t kS2DirectionsBytesExact = uint64_t{kNumHotspots} * uint64_t{kHiddenDim} * sizeof(float); // 147,456 B (144 KiB)
inline constexpr uint64_t kS2DirectionsCapBytes   = 147456ull;
inline constexpr uint64_t kS2ThresholdsBytesExact = uint64_t{kNumHotspots} * sizeof(float);   // 48 B
inline constexpr uint64_t kS2LayerIdxBytesExact   = uint64_t{kNumHotspots} * sizeof(int32_t); // 48 B
inline constexpr uint64_t kS2LayerWtBytesExact    = uint64_t{kNumHotspots} * sizeof(float);   // 48 B
inline constexpr uint64_t kS2AuxMallBytesExact    = kS2ThresholdsBytesExact + kS2LayerIdxBytesExact + kS2LayerWtBytesExact; // 144 B
inline constexpr uint64_t kS2TotalMallBytesExact  = kS2DirectionsBytesExact + kS2AuxMallBytesExact; // 147,600 B

inline constexpr uint64_t kS4RescueVecBytesExact  = uint64_t{kNumDeadTokens} * uint64_t{kHiddenDim} * sizeof(uint16_t); // 43,008 B
inline constexpr uint64_t kS4TargetIdsBytesExact  = uint64_t{kNumDeadTokens} * sizeof(int32_t); // 28 B
inline constexpr uint64_t kS4HostRamBytesExact    = kS4RescueVecBytesExact + kS4TargetIdsBytesExact; // 43,036 B
inline constexpr uint64_t kS4MallBytesExact       = 0ull;

inline constexpr uint64_t kTotalMallBytesExact    = kS1MallBytesExact + kS2TotalMallBytesExact; // 376,976 B (368.140625 KiB)
inline constexpr uint64_t kTotalMallCapBytes      = 409600ull; // 400 KiB contract cap
inline constexpr uint64_t kTotalTensorBytesExact  = kTotalMallBytesExact + kS4HostRamBytesExact; // 420,012 B
inline constexpr uint64_t kPermTrunkVramGrowth    = 0ull;

inline constexpr uint64_t kMaxHeaderBytes         = 1u << 20;  // 1 MiB
inline constexpr uint64_t kMaxPackFileBytes       = 16u << 20; // 16 MiB

// KL trust-region limits & numerical certification tolerances.
inline constexpr double kKlTrustLogitRmsMax       = 0.05;
inline constexpr double kKlTrustMaxNats           = 0.002;
inline constexpr double kOutlierAbsTol            = 1e-6;
inline constexpr double kS2UnitNormTol            = 1e-4;
inline constexpr double kS4PairwiseCosTol         = 1e-3;  // BF16 rounding of orthogonal FP32 vectors (~7.9e-5 actual)
inline constexpr double kS4MinNorm                = 0.5;
inline constexpr double kS4MaxNorm                = 2.0;

static_assert(kS1MallBytesExact == 229376ull, "S1 must be exactly 224 KiB");
static_assert(kS2DirectionsBytesExact == 147456ull, "S2 directions must be exactly 144 KiB");
static_assert(kS2AuxMallBytesExact == 144ull, "S2 aux must be exactly 144 B");
static_assert(kTotalMallBytesExact == 376976ull, "S1+S2 MALL must be exactly 376,976 B (368.14 KiB)");
static_assert(kTotalMallBytesExact <= kTotalMallCapBytes, "S1+S2 must fit 409,600 B cap");
static_assert(kS4HostRamBytesExact == 43036ull, "S4 host patch must be exactly 43,036 B");
static_assert(kTotalTensorBytesExact == 420012ull, "Total tensor payload must be exactly 420,012 B");
static_assert(kExpectedUntouchedVocabRows == 147449u, "147,449 vocab rows must remain untouched");

inline constexpr std::array<std::string_view, 5> kForbiddenNaiveEdits = {
    "KILL_1_lm_head_de_en_rank1_shift",
    "KILL_2_tok_embeddings_de_en_shift",
    "KILL_3_wideres_read_logit_direct_edit",
    "KILL_4_l05_write_logit_direct_boost",
    "KILL_5_large_alpha_steering_or_l68_h16_o_norm_clip",
};

inline bool is_wsp2_enabled(const char* path) noexcept {
    return path != nullptr && path[0] != '\0';
}

inline float bf16_to_f32(uint16_t b) noexcept {
    return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

inline const char* dead_control_token_name(int32_t token_id) noexcept {
    for (size_t i = 0; i < kNumDeadTokens; ++i) {
        if (kDeadControlTokens[i] == token_id) {
            return kDeadControlNames[i].data();
        }
    }
    return nullptr;
}

// ---------------------------------------------------------------------------
// 2. Pure C++20 Streaming FIPS 180-4 SHA-256 (zero external deps)
// ---------------------------------------------------------------------------
namespace detail {

inline constexpr uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
}

class Sha256 {
public:
    Sha256() noexcept { reset(); }

    void reset() noexcept {
        h_ = {
            0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
            0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
        };
        bit_len_ = 0u;
        buf_len_ = 0u;
    }

    void update(const uint8_t* data, size_t len) noexcept {
        if (len == 0u) return;
        bit_len_ += static_cast<uint64_t>(len) * 8ull;
        size_t pos = 0u;
        if (buf_len_ > 0u) {
            const size_t take = std::min(size_t{64u} - buf_len_, len);
            std::memcpy(buf_ + buf_len_, data, take);
            buf_len_ += take;
            pos += take;
            if (buf_len_ == 64u) {
                compress(buf_);
                buf_len_ = 0u;
            }
        }
        while (pos + 64u <= len) {
            compress(data + pos);
            pos += 64u;
        }
        if (pos < len) {
            buf_len_ = len - pos;
            std::memcpy(buf_, data + pos, buf_len_);
        }
    }

    std::array<uint8_t, 32> finalize() noexcept {
        buf_[buf_len_++] = 0x80u;
        if (buf_len_ > 56u) {
            std::memset(buf_ + buf_len_, 0, 64u - buf_len_);
            compress(buf_);
            buf_len_ = 0u;
        }
        std::memset(buf_ + buf_len_, 0, 56u - buf_len_);
        for (int i = 0; i < 8; ++i) {
            buf_[56 + i] = static_cast<uint8_t>((bit_len_ >> (56 - i * 8)) & 0xFFu);
        }
        compress(buf_);
        std::array<uint8_t, 32> out{};
        for (size_t i = 0; i < 8u; ++i) {
            out[i * 4u + 0u] = static_cast<uint8_t>((h_[i] >> 24) & 0xFFu);
            out[i * 4u + 1u] = static_cast<uint8_t>((h_[i] >> 16) & 0xFFu);
            out[i * 4u + 2u] = static_cast<uint8_t>((h_[i] >>  8) & 0xFFu);
            out[i * 4u + 3u] = static_cast<uint8_t>( h_[i]        & 0xFFu);
        }
        return out;
    }

private:
    void compress(const uint8_t blk[64]) noexcept {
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
        uint32_t w[64];
        for (size_t i = 0; i < 16u; ++i) {
            w[i] = (uint32_t{blk[i * 4u + 0u]} << 24)
                 | (uint32_t{blk[i * 4u + 1u]} << 16)
                 | (uint32_t{blk[i * 4u + 2u]} <<  8)
                 |  uint32_t{blk[i * 4u + 3u]};
        }
        for (size_t i = 16u; i < 64u; ++i) {
            const uint32_t s0 = rotr32(w[i - 15u], 7u) ^ rotr32(w[i - 15u], 18u) ^ (w[i - 15u] >> 3);
            const uint32_t s1 = rotr32(w[i - 2u], 17u) ^ rotr32(w[i - 2u], 19u) ^ (w[i - 2u] >> 10);
            w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], hh = h_[7];
        for (size_t i = 0; i < 64u; ++i) {
            const uint32_t S1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += hh;
    }

    std::array<uint32_t, 8> h_{};
    uint64_t bit_len_ = 0u;
    uint8_t buf_[64]{};
    size_t buf_len_ = 0u;
};

inline std::string to_hex_lower(const std::array<uint8_t, 32>& d) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64u, '0');
    for (size_t i = 0; i < 32u; ++i) {
        out[i * 2u + 0u] = kHex[(d[i] >> 4) & 0xFu];
        out[i * 2u + 1u] = kHex[d[i] & 0xFu];
    }
    return out;
}

inline std::string sha256_hex(const uint8_t* data, size_t len) {
    Sha256 s;
    s.update(data, len);
    return to_hex_lower(s.finalize());
}

// Strict little-endian reads (alignment- and strict-aliasing-safe).
inline uint16_t read_u16_le(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(uint16_t{p[0]} | (uint16_t{p[1]} << 8));
}

inline uint32_t read_u32_le(const uint8_t* p) noexcept {
    return uint32_t{p[0]} | (uint32_t{p[1]} << 8)
         | (uint32_t{p[2]} << 16) | (uint32_t{p[3]} << 24);
}

inline int32_t read_i32_le(const uint8_t* p) noexcept {
    return std::bit_cast<int32_t>(read_u32_le(p));
}

inline uint64_t read_u64_le(const uint8_t* p) noexcept {
    uint64_t v = 0u;
    for (size_t i = 0; i < 8u; ++i) {
        v |= uint64_t{p[i]} << (i * 8u);
    }
    return v;
}

inline float read_f32_le(const uint8_t* p) noexcept {
    return std::bit_cast<float>(read_u32_le(p));
}

inline bool dtype_elem_size(std::string_view dt, size_t& out) noexcept {
    if (dt == "F32" || dt == "I32" || dt == "U32") { out = 4u; return true; }
    if (dt == "BF16" || dt == "F16" || dt == "I16" || dt == "U16") { out = 2u; return true; }
    if (dt == "F64" || dt == "I64" || dt == "U64") { out = 8u; return true; }
    if (dt == "I8" || dt == "U8" || dt == "BOOL") { out = 1u; return true; }
    return false;
}

// ---------------------------------------------------------------------------
// Minimal strict JSON parser tailored for safetensors headers
// ---------------------------------------------------------------------------
struct ParsedTensorMeta {
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t begin = 0u;
    uint64_t end   = 0u;
};

struct ParsedHeader {
    std::unordered_map<std::string, std::string> metadata;
    std::unordered_map<std::string, ParsedTensorMeta> tensors;
};

class JsonCursor {
public:
    explicit JsonCursor(std::string_view s) noexcept : s_(s) {}

    void skip_ws() noexcept {
        while (pos_ < s_.size() &&
               (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\r' || s_[pos_] == '\n')) {
            ++pos_;
        }
    }

    bool at_end() const noexcept { return pos_ >= s_.size(); }

    bool consume(char c) noexcept {
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == c) {
            ++pos_;
            return true;
        }
        return false;
    }

    bool parse_string(std::string& out, std::string& err) {
        skip_ws();
        if (pos_ >= s_.size() || s_[pos_] != '"') {
            err = "expected JSON string";
            return false;
        }
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            const char ch = s_[pos_++];
            if (ch == '"') return true;
            if (static_cast<unsigned char>(ch) < 0x20u) {
                err = "unescaped control character in JSON string";
                return false;
            }
            if (ch != '\\') {
                out.push_back(ch);
                continue;
            }
            if (pos_ >= s_.size()) {
                err = "truncated JSON escape";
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
                    if (pos_ + 4u > s_.size()) {
                        err = "truncated \\u escape";
                        return false;
                    }
                    uint32_t cp = 0u;
                    for (size_t i = 0; i < 4u; ++i) {
                        const char hc = s_[pos_++];
                        cp <<= 4;
                        if (hc >= '0' && hc <= '9') cp |= uint32_t(hc - '0');
                        else if (hc >= 'a' && hc <= 'f') cp |= uint32_t(hc - 'a' + 10);
                        else if (hc >= 'A' && hc <= 'F') cp |= uint32_t(hc - 'A' + 10);
                        else { err = "invalid hex digit in \\u escape"; return false; }
                    }
                    if (cp <= 0x7Fu) {
                        out.push_back(static_cast<char>(cp));
                    } else if (cp <= 0x7FFu) {
                        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                    } else if (cp >= 0xD800u && cp <= 0xDFFFu) {
                        err = "unsupported surrogate codepoint in header JSON";
                        return false;
                    } else {
                        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
                        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                    }
                    break;
                }
                default:
                    err = "unknown JSON escape sequence";
                    return false;
            }
        }
        err = "unterminated JSON string";
        return false;
    }

    bool parse_u64(uint64_t& out, std::string& err) {
        skip_ws();
        if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
            err = "expected unsigned integer in JSON";
            return false;
        }
        if (s_[pos_] == '0' && pos_ + 1u < s_.size() &&
            std::isdigit(static_cast<unsigned char>(s_[pos_ + 1u]))) {
            err = "leading zero in JSON integer";
            return false;
        }
        uint64_t v = 0u;
        while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
            const uint64_t d = static_cast<uint64_t>(s_[pos_++] - '0');
            if (v > (std::numeric_limits<uint64_t>::max() - d) / 10ull) {
                err = "JSON integer overflow";
                return false;
            }
            v = v * 10ull + d;
        }
        out = v;
        return true;
    }

private:
    std::string_view s_;
    size_t pos_ = 0u;
};

inline bool parse_safetensors_header(std::string_view json, ParsedHeader& out, std::string& err) {
    JsonCursor cur(json);
    if (!cur.consume('{')) { err = "header must be a JSON object"; return false; }
    if (cur.consume('}')) {
        cur.skip_ws();
        if (!cur.at_end()) { err = "trailing data after header JSON"; return false; }
        return true;
    }
    while (true) {
        std::string key;
        if (!cur.parse_string(key, err)) return false;
        if (!cur.consume(':')) { err = "expected ':' after key"; return false; }
        if (key == "__metadata__") {
            if (!out.metadata.empty()) { err = "duplicate __metadata__ key"; return false; }
            if (!cur.consume('{')) { err = "__metadata__ must be an object"; return false; }
            if (!cur.consume('}')) {
                while (true) {
                    std::string mk, mv;
                    if (!cur.parse_string(mk, err)) return false;
                    if (!cur.consume(':')) { err = "expected ':' in __metadata__"; return false; }
                    if (!cur.parse_string(mv, err)) return false;
                    if (!out.metadata.emplace(std::move(mk), std::move(mv)).second) {
                        err = "duplicate key in __metadata__";
                        return false;
                    }
                    if (cur.consume('}')) break;
                    if (!cur.consume(',')) { err = "expected ',' or '}' in __metadata__"; return false; }
                }
            }
        } else {
            if (out.tensors.find(key) != out.tensors.end()) {
                err = "duplicate tensor key: " + key;
                return false;
            }
            ParsedTensorMeta meta;
            bool seen_dtype = false, seen_shape = false, seen_offsets = false;
            if (!cur.consume('{')) { err = "tensor entry must be an object"; return false; }
            while (true) {
                std::string fk;
                if (!cur.parse_string(fk, err)) return false;
                if (!cur.consume(':')) { err = "expected ':' in tensor entry"; return false; }
                if (fk == "dtype") {
                    if (seen_dtype || !cur.parse_string(meta.dtype, err)) return false;
                    seen_dtype = true;
                } else if (fk == "shape") {
                    if (seen_shape || !cur.consume('[')) { err = "invalid shape field"; return false; }
                    if (!cur.consume(']')) {
                        while (true) {
                            uint64_t dim = 0u;
                            if (!cur.parse_u64(dim, err)) return false;
                            meta.shape.push_back(dim);
                            if (meta.shape.size() > 8u) { err = "tensor rank exceeds 8"; return false; }
                            if (cur.consume(']')) break;
                            if (!cur.consume(',')) { err = "expected ',' or ']' in shape"; return false; }
                        }
                    }
                    seen_shape = true;
                } else if (fk == "data_offsets") {
                    if (seen_offsets || !cur.consume('[')) { err = "invalid data_offsets field"; return false; }
                    if (!cur.parse_u64(meta.begin, err)) return false;
                    if (!cur.consume(',')) { err = "expected ',' in data_offsets"; return false; }
                    if (!cur.parse_u64(meta.end, err)) return false;
                    if (!cur.consume(']')) { err = "expected ']' in data_offsets"; return false; }
                    seen_offsets = true;
                } else {
                    err = "unexpected field in tensor entry: " + fk;
                    return false;
                }
                if (cur.consume('}')) break;
                if (!cur.consume(',')) { err = "expected ',' or '}' in tensor entry"; return false; }
            }
            if (!seen_dtype || !seen_shape || !seen_offsets) {
                err = "missing required tensor field for: " + key;
                return false;
            }
            out.tensors.emplace(std::move(key), std::move(meta));
        }
        if (cur.consume('}')) break;
        if (!cur.consume(',')) { err = "expected ',' or '}' in header object"; return false; }
    }
    cur.skip_ws();
    if (!cur.at_end()) { err = "trailing data after header JSON"; return false; }
    return true;
}

inline bool parse_i32_csv(std::string_view sv, std::vector<int32_t>& out) {
    out.clear();
    if (sv.empty()) return false;
    size_t pos = 0u;
    while (pos < sv.size()) {
        const size_t comma = sv.find(',', pos);
        const std::string_view tok = (comma == std::string_view::npos)
                                         ? sv.substr(pos)
                                         : sv.substr(pos, comma - pos);
        if (tok.empty() || tok.size() > 10u) return false;
        int64_t v = 0;
        for (char ch : tok) {
            if (ch < '0' || ch > '9') return false;
            v = v * 10 + (ch - '0');
            if (v > std::numeric_limits<int32_t>::max()) return false;
        }
        out.push_back(static_cast<int32_t>(v));
        if (comma == std::string_view::npos) break;
        pos = comma + 1u;
        if (pos == sv.size()) return false;
    }
    return true;
}

inline bool parse_u64_exact(std::string_view sv, uint64_t& out) noexcept {
    if (sv.empty() || sv.size() > 20u) return false;
    uint64_t v = 0u;
    for (char ch : sv) {
        if (ch < '0' || ch > '9') return false;
        const uint64_t d = static_cast<uint64_t>(ch - '0');
        if (v > (std::numeric_limits<uint64_t>::max() - d) / 10ull) return false;
        v = v * 10ull + d;
    }
    out = v;
    return true;
}

inline bool check_tensor_bytes(const ParsedTensorMeta& m,
                               std::string_view expected_dtype,
                               const std::vector<uint64_t>& expected_shape,
                               uint64_t data_size,
                               std::string& err,
                               const std::string& name) {
    if (m.dtype != expected_dtype) {
        err = "dtype mismatch for " + name + ": got " + m.dtype;
        return false;
    }
    if (m.shape != expected_shape) {
        err = "shape mismatch for " + name;
        return false;
    }
    size_t elem_b = 0u;
    if (!dtype_elem_size(m.dtype, elem_b)) {
        err = "unsupported dtype for " + name;
        return false;
    }
    uint64_t expected_b = elem_b;
    for (uint64_t d : m.shape) {
        if (d > 0u && expected_b > std::numeric_limits<uint64_t>::max() / d) {
            err = "byte size overflow for " + name;
            return false;
        }
        expected_b *= d;
    }
    if (m.end < m.begin || m.end > data_size || (m.end - m.begin) != expected_b) {
        err = "data_offsets mismatch for " + name;
        return false;
    }
    return true;
}

} // namespace detail

// ---------------------------------------------------------------------------
// 3. Loaded & Certified WSP 2.0 Structures
// ---------------------------------------------------------------------------

struct Wsp2S1Layer {
    int32_t megatron_layer = -1;
    std::vector<float> lora_a; // [1, 4096] F32 (16,384 B)
    std::vector<float> lora_b; // [3072, 1] F32 (12,288 B)
    double norm_a = 0.0;
    double norm_b = 0.0;
    double max_outlier_b = 0.0;
};

struct Wsp2S2Payload {
    std::array<int32_t, kNumHotspots> layer_indices{};
    std::array<float, kNumHotspots> layer_weights{};
    std::array<float, kNumHotspots> thresholds_delta{};
    std::vector<float> directions_delta; // [12, 1, 3072] F32 (147,456 B)
    double min_dir_norm = 0.0;
    double max_dir_norm = 0.0;
    double max_outlier = 0.0;
};

struct Wsp2S4Payload {
    std::array<int32_t, kNumDeadTokens> target_token_ids{};
    std::vector<uint16_t> rescue_vectors_bf16; // [7, 3072] BF16 (43,008 B)
    std::array<double, kNumDeadTokens> l2_norms{};
    double max_outlier = 0.0;
    double max_pairwise_cos = 0.0;
};

struct Wsp2BudgetReport {
    uint64_t s1_mall_bytes = 0u;
    uint64_t s2_dir_mall_bytes = 0u;
    uint64_t s2_aux_mall_bytes = 0u;
    uint64_t s2_total_mall_bytes = 0u;
    uint64_t s4_host_ram_bytes = 0u;
    uint64_t s4_mall_bytes = 0u;
    uint64_t total_mall_bytes = 0u;
    uint64_t total_tensor_bytes = 0u;
    uint64_t permanent_trunk_vram_growth_bytes = 0u;
    size_t tensor_count = 0u;
    size_t s4_untouched_vocab_rows = 0u;
};

struct Wsp2Pack {
    bool certified = false;
    std::string schema_version;
    std::string mode;
    std::string file_sha256;
    uint64_t file_bytes = 0u;
    std::array<Wsp2S1Layer, kNumDsaSublayers> s1{};
    Wsp2S2Payload s2{};
    Wsp2S4Payload s4{};
    Wsp2BudgetReport budget{};
    std::unordered_map<std::string, std::string> tensor_sha256;
};

struct Wsp2S4Audit {
    bool ok = false;
    size_t target_rows_written = 0u;
    size_t untouched_rows_verified = 0u;
    size_t untouched_bytes_mutated = 0u;
    double max_abs_diff_untouched = 0.0;
    std::string untouched_sha256_before;
    std::string untouched_sha256_after;
    std::string error;
};

// ---------------------------------------------------------------------------
// 4. Loader + Strict Bounds, Schema, Budget, & Mathematical Certifier
// ---------------------------------------------------------------------------

inline bool load_wsp2_pack_from_bytes(
    const uint8_t* bytes,
    size_t byte_len,
    Wsp2Pack& out,
    std::string& err,
    std::string_view expected_sha256 = {})
{
    out = Wsp2Pack{};
    err.clear();
    if (!bytes || byte_len < 8u) {
        err = "buffer too small for safetensors header length";
        return false;
    }
    if (byte_len > kMaxPackFileBytes) {
        err = "pack exceeds max allowed file size";
        return false;
    }

    const std::string file_hash = detail::sha256_hex(bytes, byte_len);
    if (!expected_sha256.empty() && file_hash != expected_sha256) {
        err = "pack SHA-256 mismatch: got " + file_hash;
        return false;
    }

    const uint64_t hdr_len = detail::read_u64_le(bytes);
    if (hdr_len == 0u || hdr_len > kMaxHeaderBytes || hdr_len > byte_len - 8u) {
        err = "invalid safetensors header length";
        return false;
    }
    const std::string_view hdr_json(reinterpret_cast<const char*>(bytes + 8u), hdr_len);
    const uint8_t* data_base = bytes + 8u + hdr_len;
    const uint64_t data_size = static_cast<uint64_t>(byte_len) - 8ull - hdr_len;

    detail::ParsedHeader hdr;
    if (!detail::parse_safetensors_header(hdr_json, hdr, err)) {
        return false;
    }

    // Validate __metadata__ strictly against engine_contract_wsp2_v1.
    auto req_meta = [&](const char* key, std::string_view want) -> bool {
        const auto it = hdr.metadata.find(key);
        if (it == hdr.metadata.end() || it->second != want) {
            err = std::string("metadata mismatch for ") + key;
            return false;
        }
        return true;
    };
    auto req_meta_u64 = [&](const char* key, uint64_t want) -> bool {
        const auto it = hdr.metadata.find(key);
        uint64_t got = 0u;
        if (it == hdr.metadata.end() || !detail::parse_u64_exact(it->second, got) || got != want) {
            err = std::string("metadata integer mismatch for ") + key;
            return false;
        }
        return true;
    };
    auto req_meta_csv = [&](const char* key, const auto& want_arr) -> bool {
        const auto it = hdr.metadata.find(key);
        if (it == hdr.metadata.end()) {
            err = std::string("missing metadata key ") + key;
            return false;
        }
        std::vector<int32_t> got;
        if (!detail::parse_i32_csv(it->second, got) || got.size() != want_arr.size()) {
            err = std::string("invalid CSV metadata for ") + key;
            return false;
        }
        for (size_t i = 0; i < want_arr.size(); ++i) {
            if (static_cast<int64_t>(got[i]) != static_cast<int64_t>(want_arr[i])) {
                err = std::string("CSV value mismatch for ") + key;
                return false;
            }
        }
        return true;
    };

    if (!req_meta("schema_version", kSchemaVersion)) return false;
    if (!req_meta("mode", kExpectedMode)) return false;
    if (!req_meta_u64("hidden_dim", kHiddenDim)) return false;
    if (!req_meta_u64("q_dim", kQDim)) return false;
    if (!req_meta_u64("vocab_size", kVocabSize)) return false;
    if (!req_meta_u64("num_hotspots", kNumHotspots)) return false;
    if (!req_meta_u64("permanent_trunk_vram_growth_bytes", kPermTrunkVramGrowth)) return false;
    if (!req_meta_u64("s1_mall_bytes", kS1MallBytesExact)) return false;
    if (!req_meta_u64("s2_directions_mall_bytes", kS2DirectionsBytesExact)) return false;
    if (!req_meta_u64("s4_host_ram_patch_bytes", kS4HostRamBytesExact)) return false;
    if (!req_meta_u64("total_mall_bytes", kTotalMallBytesExact)) return false;
    if (!req_meta_csv("dsa_sublayers", kDsaSublayers)) return false;
    if (!req_meta_csv("dead_control_tokens", kDeadControlTokens)) return false;
    if (!req_meta_csv("outlier_channels", kOutlierChannels)) return false;

    if (hdr.tensors.size() != kExpectedTensorCount) {
        err = "unexpected tensor count: got " + std::to_string(hdr.tensors.size());
        return false;
    }

    // Verify contiguous non-overlapping coverage of [0, data_size].
    struct Span { uint64_t begin; uint64_t end; };
    std::vector<Span> spans;
    spans.reserve(hdr.tensors.size());
    for (const auto& [name, m] : hdr.tensors) {
        if (m.end < m.begin || m.end > data_size) {
            err = "tensor offset out of bounds: " + name;
            return false;
        }
        spans.push_back({m.begin, m.end});
    }
    std::sort(spans.begin(), spans.end(), [](const Span& a, const Span& b) {
        return a.begin < b.begin || (a.begin == b.begin && a.end < b.end);
    });
    uint64_t cursor = 0u;
    for (const Span& sp : spans) {
        if (sp.begin != cursor) {
            err = "gap or overlap in safetensors data_offsets";
            return false;
        }
        cursor = sp.end;
    }
    if (cursor != data_size || data_size != kTotalTensorBytesExact) {
        err = "total tensor payload size mismatch";
        return false;
    }

    auto find_and_check = [&](const std::string& name,
                              std::string_view dtype,
                              const std::vector<uint64_t>& shape,
                              const detail::ParsedTensorMeta*& out_meta) -> bool {
        const auto it = hdr.tensors.find(name);
        if (it == hdr.tensors.end()) {
            err = "missing required tensor: " + name;
            return false;
        }
        if (!detail::check_tensor_bytes(it->second, dtype, shape, data_size, err, name)) {
            return false;
        }
        out_meta = &it->second;
        out.tensor_sha256.emplace(
            name, detail::sha256_hex(data_base + it->second.begin,
                                     static_cast<size_t>(it->second.end - it->second.begin)));
        return true;
    };

    // --- Load & certify S1 Thinkingless 2.0 (8 x rank-1 wo overlays, 224 KiB) ---
    uint64_t s1_bytes = 0u;
    for (size_t i = 0; i < kNumDsaSublayers; ++i) {
        const int32_t layer = kDsaSublayers[i];
        const std::string key_a = "s1.layers." + std::to_string(layer) + ".attention.wo.weight.lora_A";
        const std::string key_b = "s1.layers." + std::to_string(layer) + ".attention.wo.weight.lora_B";
        const detail::ParsedTensorMeta* ma = nullptr;
        const detail::ParsedTensorMeta* mb = nullptr;
        if (!find_and_check(key_a, "F32", {1u, kQDim}, ma)) return false;
        if (!find_and_check(key_b, "F32", {kHiddenDim, 1u}, mb)) return false;

        Wsp2S1Layer& dst = out.s1[i];
        dst.megatron_layer = layer;
        dst.lora_a.resize(kQDim);
        dst.lora_b.resize(kHiddenDim);
        double sq_a = 0.0;
        for (size_t j = 0; j < kQDim; ++j) {
            const float v = detail::read_f32_le(data_base + ma->begin + j * 4u);
            if (!std::isfinite(v)) { err = "non-finite value in " + key_a; return false; }
            dst.lora_a[j] = v;
            sq_a += double{v} * double{v};
        }
        double sq_b = 0.0;
        for (size_t j = 0; j < kHiddenDim; ++j) {
            const float v = detail::read_f32_le(data_base + mb->begin + j * 4u);
            if (!std::isfinite(v)) { err = "non-finite value in " + key_b; return false; }
            dst.lora_b[j] = v;
            sq_b += double{v} * double{v};
        }
        dst.norm_a = std::sqrt(sq_a);
        dst.norm_b = std::sqrt(sq_b);
        if (!(dst.norm_a > 0.0) || !(dst.norm_b > 0.0)) {
            err = "zero-norm S1 overlay at layer " + std::to_string(layer);
            return false;
        }
        double max_out = 0.0;
        for (size_t ch : kOutlierChannels) {
            max_out = std::max(max_out, std::abs(static_cast<double>(dst.lora_b[ch])));
        }
        dst.max_outlier_b = max_out;
        if (max_out > kOutlierAbsTol) {
            err = "S1 outlier channel violation at layer " + std::to_string(layer);
            return false;
        }
        s1_bytes += (ma->end - ma->begin) + (mb->end - mb->begin);
    }

    // --- Load & certify S2 Anti-Sycophancy (144 KiB directions + 144 B aux) ---
    const detail::ParsedTensorMeta* m_dir = nullptr;
    const detail::ParsedTensorMeta* m_thr = nullptr;
    const detail::ParsedTensorMeta* m_idx = nullptr;
    const detail::ParsedTensorMeta* m_wt  = nullptr;
    if (!find_and_check("s2.decensor.epistemic_directions_delta", "F32",
                        {kNumHotspots, 1u, kHiddenDim}, m_dir)) return false;
    if (!find_and_check("s2.decensor.epistemic_thresholds_delta", "F32",
                        {kNumHotspots, 1u}, m_thr)) return false;
    if (!find_and_check("s2.decensor.layer_indices", "I32",
                        {kNumHotspots}, m_idx)) return false;
    if (!find_and_check("s2.decensor.layer_weights", "F32",
                        {kNumHotspots}, m_wt)) return false;

    out.s2.directions_delta.resize(kNumHotspots * kHiddenDim);
    double min_n = std::numeric_limits<double>::infinity();
    double max_n = 0.0;
    double s2_max_out = 0.0;
    for (size_t h = 0; h < kNumHotspots; ++h) {
        const int32_t li = detail::read_i32_le(data_base + m_idx->begin + h * 4u);
        if (li != kS2HotspotBlocks[h]) {
            err = "S2 hotspot layer index mismatch at slot " + std::to_string(h);
            return false;
        }
        const float lw = detail::read_f32_le(data_base + m_wt->begin + h * 4u);
        const float th = detail::read_f32_le(data_base + m_thr->begin + h * 4u);
        if (!std::isfinite(lw) || lw <= 0.0f || lw > 1.0f || !std::isfinite(th)) {
            err = "invalid S2 weight/threshold at slot " + std::to_string(h);
            return false;
        }
        out.s2.layer_indices[h] = li;
        out.s2.layer_weights[h] = lw;
        out.s2.thresholds_delta[h] = th;

        double sq = 0.0;
        const size_t base = h * kHiddenDim;
        for (size_t d = 0; d < kHiddenDim; ++d) {
            const float v = detail::read_f32_le(data_base + m_dir->begin + (base + d) * 4u);
            if (!std::isfinite(v)) { err = "non-finite S2 direction value"; return false; }
            out.s2.directions_delta[base + d] = v;
            sq += double{v} * double{v};
        }
        const double n = std::sqrt(sq);
        if (std::abs(n - 1.0) > kS2UnitNormTol) {
            err = "S2 direction not unit-norm at slot " + std::to_string(h);
            return false;
        }
        min_n = std::min(min_n, n);
        max_n = std::max(max_n, n);
        for (size_t ch : kOutlierChannels) {
            s2_max_out = std::max(s2_max_out, std::abs(static_cast<double>(out.s2.directions_delta[base + ch])));
        }
    }
    if (s2_max_out > kOutlierAbsTol) {
        err = "S2 outlier channel violation";
        return false;
    }
    out.s2.min_dir_norm = min_n;
    out.s2.max_dir_norm = max_n;
    out.s2.max_outlier = s2_max_out;

    // --- Load & certify S4 dead-token rescue (7 Tekken control tokens, 43,036 B host RAM) ---
    const detail::ParsedTensorMeta* m_rv = nullptr;
    const detail::ParsedTensorMeta* m_ti = nullptr;
    if (!find_and_check("s4.tok_embeddings.rescue_vectors", "BF16",
                        {kNumDeadTokens, kHiddenDim}, m_rv)) return false;
    if (!find_and_check("s4.tok_embeddings.target_token_ids", "I32",
                        {kNumDeadTokens}, m_ti)) return false;

    for (size_t i = 0; i < kNumDeadTokens; ++i) {
        const int32_t tid = detail::read_i32_le(data_base + m_ti->begin + i * 4u);
        if (tid != kDeadControlTokens[i] || tid < 0 || static_cast<size_t>(tid) >= kVocabSize) {
            err = "S4 target token id mismatch at slot " + std::to_string(i);
            return false;
        }
        out.s4.target_token_ids[i] = tid;
    }

    out.s4.rescue_vectors_bf16.resize(kNumDeadTokens * kHiddenDim);
    double s4_max_out = 0.0;
    for (size_t i = 0; i < kNumDeadTokens; ++i) {
        double sq = 0.0;
        const size_t base = i * kHiddenDim;
        for (size_t d = 0; d < kHiddenDim; ++d) {
            const uint16_t raw_bf16 = detail::read_u16_le(data_base + m_rv->begin + (base + d) * 2u);
            const float f = bf16_to_f32(raw_bf16);
            if (!std::isfinite(f)) { err = "non-finite S4 rescue vector value"; return false; }
            out.s4.rescue_vectors_bf16[base + d] = raw_bf16;
            sq += double{f} * double{f};
        }
        const double n = std::sqrt(sq);
        if (n < kS4MinNorm || n > kS4MaxNorm) {
            err = "S4 rescue vector norm out of bounds at slot " + std::to_string(i);
            return false;
        }
        out.s4.l2_norms[i] = n;
        for (size_t ch : kOutlierChannels) {
            const double val = std::abs(static_cast<double>(bf16_to_f32(out.s4.rescue_vectors_bf16[base + ch])));
            s4_max_out = std::max(s4_max_out, val);
        }
    }
    if (s4_max_out > kOutlierAbsTol) {
        err = "S4 outlier channel violation";
        return false;
    }
    double max_cos = 0.0;
    for (size_t i = 0; i < kNumDeadTokens; ++i) {
        for (size_t j = i + 1u; j < kNumDeadTokens; ++j) {
            double dp = 0.0;
            for (size_t d = 0; d < kHiddenDim; ++d) {
                const double a = static_cast<double>(bf16_to_f32(out.s4.rescue_vectors_bf16[i * kHiddenDim + d]));
                const double b = static_cast<double>(bf16_to_f32(out.s4.rescue_vectors_bf16[j * kHiddenDim + d]));
                dp += a * b;
            }
            const double c = std::abs(dp / (out.s4.l2_norms[i] * out.s4.l2_norms[j]));
            max_cos = std::max(max_cos, c);
        }
    }
    if (max_cos > kS4PairwiseCosTol) {
        err = "S4 rescue vectors violate pairwise orthogonality";
        return false;
    }
    out.s4.max_outlier = s4_max_out;
    out.s4.max_pairwise_cos = max_cos;

    // --- Enforce exact budgets ---
    const uint64_t s2_dir_b = m_dir->end - m_dir->begin;
    const uint64_t s2_aux_b = (m_thr->end - m_thr->begin) + (m_idx->end - m_idx->begin) + (m_wt->end - m_wt->begin);
    const uint64_t s4_b = (m_rv->end - m_rv->begin) + (m_ti->end - m_ti->begin);
    const uint64_t mall_b = s1_bytes + s2_dir_b + s2_aux_b;
    if (s1_bytes != kS1MallBytesExact || s1_bytes > kS1MallCapBytes ||
        s2_dir_b != kS2DirectionsBytesExact || s2_dir_b > kS2DirectionsCapBytes ||
        s2_aux_b != kS2AuxMallBytesExact || s4_b != kS4HostRamBytesExact ||
        mall_b != kTotalMallBytesExact || mall_b > kTotalMallCapBytes) {
        err = "WSP 2.0 budget mismatch";
        return false;
    }

    out.budget.s1_mall_bytes = s1_bytes;
    out.budget.s2_dir_mall_bytes = s2_dir_b;
    out.budget.s2_aux_mall_bytes = s2_aux_b;
    out.budget.s2_total_mall_bytes = s2_dir_b + s2_aux_b;
    out.budget.s4_host_ram_bytes = s4_b;
    out.budget.s4_mall_bytes = 0u;
    out.budget.total_mall_bytes = mall_b;
    out.budget.total_tensor_bytes = mall_b + s4_b;
    out.budget.permanent_trunk_vram_growth_bytes = kPermTrunkVramGrowth;
    out.budget.tensor_count = hdr.tensors.size();
    out.budget.s4_untouched_vocab_rows = kExpectedUntouchedVocabRows;

    out.schema_version = std::string(kSchemaVersion);
    out.mode = std::string(kExpectedMode);
    out.file_sha256 = file_hash;
    out.file_bytes = byte_len;
    out.certified = true;
    return true;
}

inline bool load_wsp2_pack_file(
    const char* path,
    Wsp2Pack& out,
    std::string& err,
    std::string_view expected_sha256 = {})
{
    out = Wsp2Pack{};
    err.clear();
    if (!is_wsp2_enabled(path)) {
        err = "NEFON_WSP2_SURGERY_PATH is empty";
        return false;
    }
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        err = std::string("failed to open WSP 2.0 pack: ") + path;
        return false;
    }
    const std::streamoff sz = ifs.tellg();
    if (sz < 8 || static_cast<uint64_t>(sz) > kMaxPackFileBytes) {
        err = "invalid WSP 2.0 pack file size";
        return false;
    }
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), sz)) {
        err = "failed to read WSP 2.0 pack bytes";
        return false;
    }
    return load_wsp2_pack_from_bytes(buf.data(), buf.size(), out, err, expected_sha256);
}

// ---------------------------------------------------------------------------
// 5. Certified S4 Host-RAM Patch & S1 Rank-1 Reference Evaluation
// ---------------------------------------------------------------------------

// Applies ONLY the 7 rescued control token rows [14,15,16,19,24,25,33] in-place
// in host RAM and proves via streaming FIPS 180-4 SHA-256 that the remaining
// 147,449 vocab rows have 0 mutated bytes (bit-exact zero drift).
inline bool apply_s4_inplace_and_verify(
    uint16_t* tok_embeddings_bf16,
    size_t vocab_size,
    size_t hidden_dim,
    const Wsp2Pack& pack,
    Wsp2S4Audit& audit)
{
    audit = Wsp2S4Audit{};
    if (!pack.certified) {
        audit.error = "WSP 2.0 pack is not certified";
        return false;
    }
    if (!tok_embeddings_bf16 || vocab_size != kVocabSize || hidden_dim != kHiddenDim) {
        audit.error = "invalid tok_embeddings buffer or dimensions (expected 147456 x 3072 BF16)";
        return false;
    }
    if (pack.s4.rescue_vectors_bf16.size() != kNumDeadTokens * kHiddenDim) {
        audit.error = "invalid S4 rescue tensor length";
        return false;
    }

    auto is_target_row = [&](size_t row) noexcept -> bool {
        for (int32_t tid : pack.s4.target_token_ids) {
            if (static_cast<size_t>(tid) == row) return true;
        }
        return false;
    };

    auto hash_untouched_rows = [&](size_t& row_count) -> std::string {
        detail::Sha256 h;
        row_count = 0u;
        const size_t row_bytes = hidden_dim * sizeof(uint16_t);
        for (size_t r = 0; r < vocab_size; ++r) {
            if (is_target_row(r)) continue;
            h.update(reinterpret_cast<const uint8_t*>(tok_embeddings_bf16 + r * hidden_dim), row_bytes);
            ++row_count;
        }
        return detail::to_hex_lower(h.finalize());
    };

    size_t rows_before = 0u;
    audit.untouched_sha256_before = hash_untouched_rows(rows_before);

    for (size_t i = 0; i < kNumDeadTokens; ++i) {
        const size_t row = static_cast<size_t>(pack.s4.target_token_ids[i]);
        std::memcpy(tok_embeddings_bf16 + row * hidden_dim,
                    pack.s4.rescue_vectors_bf16.data() + i * hidden_dim,
                    hidden_dim * sizeof(uint16_t));
        ++audit.target_rows_written;
    }

    size_t rows_after = 0u;
    audit.untouched_sha256_after = hash_untouched_rows(rows_after);

    if (rows_before != kExpectedUntouchedVocabRows ||
        rows_after != kExpectedUntouchedVocabRows ||
        audit.untouched_sha256_before != audit.untouched_sha256_after) {
        audit.error = "untouched vocab row verification failed";
        return false;
    }
    audit.untouched_rows_verified = rows_after;
    audit.untouched_bytes_mutated = 0u;
    audit.max_abs_diff_untouched = 0.0;
    audit.ok = true;
    return true;
}

// Pure-CPU rank-1 S1 orthogonal overlay reference:
//   y_out[h] = y_base[h] + alpha * B[h] * dot(A, x_q)
inline bool eval_s1_rank1_delta(
    const Wsp2S1Layer& layer,
    const float* x_q_4096,
    float alpha,
    float* y_out_3072) noexcept
{
    if (!x_q_4096 || !y_out_3072 || !std::isfinite(alpha) ||
        layer.lora_a.size() != kQDim || layer.lora_b.size() != kHiddenDim) {
        return false;
    }
    double proj = 0.0;
    for (size_t j = 0; j < kQDim; ++j) {
        proj += static_cast<double>(layer.lora_a[j]) * static_cast<double>(x_q_4096[j]);
    }
    const double scale = static_cast<double>(alpha) * proj;
    for (size_t i = 0; i < kHiddenDim; ++i) {
        y_out_3072[i] += static_cast<float>(scale * static_cast<double>(layer.lora_b[i]));
    }
    return true;
}

} // namespace hf::nemochonk::wsp2
