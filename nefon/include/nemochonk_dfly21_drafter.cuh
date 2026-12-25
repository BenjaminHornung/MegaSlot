#pragma once

// ============================================================================
// Wave-31B Lane 2: Production DFly2.1-Lite INT8 Parallel Block-8 Drafter
// ============================================================================
// Architecture (matches dfly21_lite_drafter.py & dfly21_lite_manifest.json):
//   - hidden_size=3072, intermediate_size=4096, layers=2, Q=12, KV=1, head_dim=256
//   - block_size=8, target_kv_layers={57, 64}, target_index_topk=2048
//   - fuse012 (3*3072 -> 3072), mask_token_embed, slot_pos_embed, prediction_carry
//   - Per-slot Rank-128 logit_correction (slots 0..7 in trained v3.1-G4 artifact)
//   - Per-slot confidence_head (with LC input -> calibrated p_slot[0..7], ECE=0.79%)
//   - Optional litetree_scorer (in_proj [512, 6145], hidden [512, 512], out [1, 512])
//   - 0 B own persistent KV cache (reuses target EDEN K4V2 240 B/tok cache)
//   - 0 B own lm_head (outputs corrected_hiddens [M, 3072] for shared 16K/654 head)
//   - Post-arena cudaMalloc/hipMalloc (~148.1 MiB weights + <4 MiB scratch; 0 .mslot v3 impact!)
//
// Self-contained C++20 header: compiles cleanly under both ROCm HIP (clang++ -x hip)
// and plain g++ -std=c++20 -Wall -Wextra -Werror (0% GPU CPU loader & ref tests).
// Strictly NO __global__ / __device__ definitions in this header.
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <string>
#include <vector>

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__HIP__)
#include <hip/hip_runtime.h>
#define NEFON_DFLY21_HAS_HIP 1
#else
#define NEFON_DFLY21_HAS_HIP 0
#endif

namespace hf {
namespace nemochonk {
namespace dfly21_rt {

#if NEFON_DFLY21_HAS_HIP
using StreamHandle = hipStream_t;
#else
using StreamHandle = void*;
#endif

// ----------------------------------------------------------------------------
// Canonical v3.1-G4 Geometry & Artifact Constants (dfly21_lite_manifest.json)
// ----------------------------------------------------------------------------
inline constexpr uint32_t kFormatVersion = 1u;
inline constexpr const char* kFormatName = "nemochonk_dfly21_lite_int8_v1";
inline constexpr const char* kDefaultWeightsSha256 =
    "9ec7fdd7f9b66eb13ba06c60890579c6d256bcf303c6a32791eaa346ec311366";
inline constexpr size_t kDefaultWeightsFileBytes = 155327280ull;
inline constexpr size_t kExpectedNumTensors = 91ull;

inline constexpr uint32_t kHiddenSize = 3072u;
inline constexpr uint32_t kIntermediateSize = 4096u;
inline constexpr uint32_t kNumHiddenLayers = 2u;
inline constexpr uint32_t kNumAttentionHeads = 12u;
inline constexpr uint32_t kNumKvHeads = 1u;
inline constexpr uint32_t kHeadDim = 256u;
inline constexpr uint32_t kKvDim = kNumKvHeads * kHeadDim; // 256
inline constexpr uint32_t kQkvDim = kHiddenSize + 2u * kKvDim; // 3584
inline constexpr uint32_t kAttnSplitK = 4u;
inline constexpr uint32_t kVocabSize = 147456u;
inline constexpr uint32_t kBlockSize = 8u;
inline constexpr uint32_t kTargetIndexTopK = 2048u;
inline constexpr uint32_t kMaskTokenId = 999u;
inline constexpr std::array<uint32_t, kNumHiddenLayers> kTargetKvLayers = {57u, 64u};

inline constexpr uint32_t kLcRank = 128u;
inline constexpr uint32_t kLcNumSlots = 8u;
inline constexpr uint32_t kConfHiddenSize = 128u;
inline constexpr uint32_t kLiteTreeHiddenDim = 512u;
inline constexpr uint32_t kLiteTreeMaxCandidates = 20u;
inline constexpr uint32_t kLiteTreeInDim = 2u * kHiddenSize + 1u; // 6145
inline constexpr float kRmsNormEps = 1e-6f;
inline constexpr size_t kK4V2RowBytes = 240ull;

static_assert(kNumAttentionHeads * kHeadDim == kHiddenSize, "12 * 256 must equal 3072");
static_assert(kNumAttentionHeads % kNumKvHeads == 0u, "GQA head ratio must divide evenly");
static_assert(kLcNumSlots <= kBlockSize, "LC slots must not exceed block_size");

// ----------------------------------------------------------------------------
// Target KV Cache View (Zero own persistent KV cache!)
// ----------------------------------------------------------------------------
enum class TargetKvFormat : int {
    kEdenK4V2 = 0,   // Core v7 EDEN WHT-256 Lloyd-Max K4V2 (240 B/tok, exact nemochonk_kernels.cu layout)
    kPlainK4V2 = 1,  // Standard group-32 uniform K4V2 (240 B/tok)
    kFloat32 = 2     // Unpacked [seq_len, 256] FP32 K and V pointers
};

struct DFly21TargetKvView {
    // Packed 240 B/tok buffers for layers {57, 64} (used when format != kFloat32).
    const void* kv_bytes[kNumHiddenLayers] = {nullptr, nullptr};
    // Unpacked FP32 [kv_rows, 256] buffers for layers {57, 64} (used when format == kFloat32).
    const float* k_f32[kNumHiddenLayers] = {nullptr, nullptr};
    const float* v_f32[kNumHiddenLayers] = {nullptr, nullptr};
    // Optional sparse top-k token indices per layer. If nullptr, attends to the last
    // min(seq_len, topk_cap) contiguous positions. Layout: [topk_cap] shared across slots
    // (per_slot_topk == false) or [M, topk_cap] (per_slot_topk == true).
    const int32_t* topk_idx[kNumHiddenLayers] = {nullptr, nullptr};
    // Optional device count(s): [1] when !per_slot_topk, else [M].
    const int32_t* topk_count[kNumHiddenLayers] = {nullptr, nullptr};
    // Optional device scalar holding past_len for CUDA/HIP graph capture.
    const int32_t* d_past_len = nullptr;
    int past_len = 0;
    int topk_cap = static_cast<int>(kTargetIndexTopK);
    int kv_row_cap = 0; // 0 = no extra bounds clamp beyond past_len
    std::array<uint32_t, kNumHiddenLayers> target_layer_idx = kTargetKvLayers;
    TargetKvFormat format = TargetKvFormat::kEdenK4V2;
    bool per_slot_topk = false;
};

// ----------------------------------------------------------------------------
// CPU Weight Containers & Pure C++20 Safetensors Loader + SHA-256
// ----------------------------------------------------------------------------
struct DFly21QuantTensorCPU {
    std::string name;
    int64_t rows = 0;
    int64_t cols = 0;
    std::vector<int8_t> data;
    std::vector<float> scale; // [rows] FP32 symmetric per-output-channel scale
};

struct DFly21FloatTensorCPU {
    std::string name;
    std::vector<int64_t> shape;
    std::vector<float> data;
};

struct DFly21CpuWeights {
    size_t file_bytes = 0;
    size_t num_tensors = 0;
    std::string sha256_hex;

    // Quantized I8 linear weights (36 tensors + 36 FP32 scales = 72 entries)
    DFly21QuantTensorCPU fuse_proj; // [3072, 9216]
    struct Layer {
        DFly21QuantTensorCPU q_proj;    // [3072, 3072]
        DFly21QuantTensorCPU k_proj;    // [256, 3072]
        DFly21QuantTensorCPU v_proj;    // [256, 3072]
        DFly21QuantTensorCPU o_proj;    // [3072, 3072]
        DFly21QuantTensorCPU gate_proj; // [4096, 3072]
        DFly21QuantTensorCPU up_proj;   // [4096, 3072]
        DFly21QuantTensorCPU down_proj; // [3072, 4096]
        DFly21FloatTensorCPU attn_norm; // [3072]
        DFly21FloatTensorCPU mlp_norm;  // [3072]
    };
    std::array<Layer, kNumHiddenLayers> layers;
    std::array<DFly21QuantTensorCPU, kLcNumSlots> lc_v_proj; // [128, 3072]
    std::array<DFly21QuantTensorCPU, kLcNumSlots> lc_u_proj; // [3072, 128]
    DFly21QuantTensorCPU conf_in_proj;     // [128, 3072]
    DFly21QuantTensorCPU conf_out_proj;    // [1, 128]
    DFly21QuantTensorCPU lt_in_proj;       // [512, 6145]
    DFly21QuantTensorCPU lt_hidden_proj;   // [512, 512]
    DFly21QuantTensorCPU lt_out_proj;      // [1, 512]

    // Float F32 tensors (19 entries)
    DFly21FloatTensorCPU mask_token_embed; // [1, 3072]
    DFly21FloatTensorCPU slot_pos_embed;   // [8, 3072]
    DFly21FloatTensorCPU fuse_norm;        // [3072]
    DFly21FloatTensorCPU input_norm;       // [3072]
    DFly21FloatTensorCPU final_norm;       // [3072]
    DFly21FloatTensorCPU conf_norm;        // [3072]
    DFly21FloatTensorCPU conf_slot_bias;   // [8, 128]
    DFly21FloatTensorCPU conf_in_bias;     // [128]
    DFly21FloatTensorCPU conf_out_bias;    // [1]
    DFly21FloatTensorCPU lt_hidden_norm;   // [3072]
    DFly21FloatTensorCPU lt_embed_norm;    // [3072]
    DFly21FloatTensorCPU lt_slot_bias;     // [8, 512]
    DFly21FloatTensorCPU lt_in_bias;       // [512]
    DFly21FloatTensorCPU lt_hidden_bias;   // [512]
    DFly21FloatTensorCPU lt_out_bias;      // [1]
};

namespace detail {

inline uint32_t sha256_rotr(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
}

struct Sha256Ctx {
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint8_t buf[64]{};
    size_t buf_len = 0;
    uint64_t total_bits = 0;

    static void compress(uint32_t h[8], const uint8_t block[64]) noexcept {
        static constexpr uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(block[i * 4 + 0]) << 24) |
                   (uint32_t(block[i * 4 + 1]) << 16) |
                   (uint32_t(block[i * 4 + 2]) << 8) |
                   uint32_t(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = sha256_rotr(w[i - 15], 7u) ^ sha256_rotr(w[i - 15], 18u) ^ (w[i - 15] >> 3u);
            const uint32_t s1 = sha256_rotr(w[i - 2], 17u) ^ sha256_rotr(w[i - 2], 19u) ^ (w[i - 2] >> 10u);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = sha256_rotr(e, 6u) ^ sha256_rotr(e, 11u) ^ sha256_rotr(e, 25u);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + S1 + ch + k[i] + w[i];
            const uint32_t S0 = sha256_rotr(a, 2u) ^ sha256_rotr(a, 13u) ^ sha256_rotr(a, 22u);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const uint8_t* data, size_t len) noexcept {
        total_bits += uint64_t(len) * 8ULL;
        while (len > 0) {
            const size_t take = std::min(len, size_t(64) - buf_len);
            std::memcpy(buf + buf_len, data, take);
            buf_len += take;
            data += take;
            len -= take;
            if (buf_len == 64) {
                compress(h, buf);
                buf_len = 0;
            }
        }
    }

    std::string finalize_hex() noexcept {
        buf[buf_len++] = 0x80u;
        if (buf_len > 56) {
            while (buf_len < 64) buf[buf_len++] = 0u;
            compress(h, buf);
            buf_len = 0;
        }
        while (buf_len < 56) buf[buf_len++] = 0u;
        for (int i = 7; i >= 0; --i) {
            buf[buf_len++] = static_cast<uint8_t>((total_bits >> (i * 8)) & 0xFFu);
        }
        compress(h, buf);
        static constexpr char kHex[] = "0123456789abcdef";
        std::string out(64, '0');
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) {
                out[size_t(i * 8 + j)] = kHex[(h[i] >> ((7 - j) * 4)) & 0xFu];
            }
        }
        return out;
    }
};

struct SafetensorsEntry {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t off0 = 0;
    uint64_t off1 = 0;
};

inline void skip_ws(const std::string& s, size_t& pos) noexcept {
    while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) {
        ++pos;
    }
}

inline bool parse_json_string(const std::string& s, size_t& pos, std::string& out) {
    skip_ws(s, pos);
    if (pos >= s.size() || s[pos] != '"') return false;
    ++pos;
    out.clear();
    while (pos < s.size()) {
        const char ch = s[pos++];
        if (ch == '"') return true;
        if (ch == '\\') {
            if (pos >= s.size()) return false;
            const char esc = s[pos++];
            switch (esc) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                default: out.push_back(esc); break;
            }
        } else {
            out.push_back(ch);
        }
    }
    return false;
}

inline bool parse_json_uint64(const std::string& s, size_t& pos, uint64_t& out) {
    skip_ws(s, pos);
    if (pos >= s.size() || s[pos] < '0' || s[pos] > '9') return false;
    uint64_t v = 0;
    while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') {
        v = v * 10u + uint64_t(s[pos] - '0');
        ++pos;
    }
    out = v;
    return true;
}

inline bool skip_json_value(const std::string& s, size_t& pos) {
    skip_ws(s, pos);
    if (pos >= s.size()) return false;
    if (s[pos] == '"') {
        std::string tmp;
        return parse_json_string(s, pos, tmp);
    }
    if (s[pos] == '{' || s[pos] == '[') {
        const char close_c = (s[pos] == '{') ? '}' : ']';
        int depth = 1;
        ++pos;
        while (pos < s.size() && depth > 0) {
            if (s[pos] == '"') {
                std::string tmp;
                if (!parse_json_string(s, pos, tmp)) return false;
                continue;
            }
            if (s[pos] == '{' || s[pos] == '[') ++depth;
            else if (s[pos] == '}' || s[pos] == ']') {
                --depth;
                if (depth == 0 && s[pos] != close_c) return false;
            }
            ++pos;
        }
        return depth == 0;
    }
    while (pos < s.size() && s[pos] != ',' && s[pos] != '}' && s[pos] != ']') ++pos;
    return true;
}

inline bool parse_safetensors_header(
    const std::string& json,
    std::map<std::string, SafetensorsEntry>& out,
    std::string* err_out)
{
    auto fail = [&](const char* msg) -> bool {
        if (err_out) *err_out = msg;
        return false;
    };
    out.clear();
    size_t pos = 0;
    skip_ws(json, pos);
    if (pos >= json.size() || json[pos++] != '{') return fail("safetensors header missing '{'");
    skip_ws(json, pos);
    if (pos < json.size() && json[pos] == '}') return true;
    while (pos < json.size()) {
        std::string key;
        if (!parse_json_string(json, pos, key)) return fail("invalid tensor name in header");
        skip_ws(json, pos);
        if (pos >= json.size() || json[pos++] != ':') return fail("missing ':' after tensor name");
        skip_ws(json, pos);
        if (key == "__metadata__") {
            if (!skip_json_value(json, pos)) return fail("invalid __metadata__ value");
        } else {
            if (pos >= json.size() || json[pos++] != '{') return fail("tensor entry missing '{'");
            SafetensorsEntry e;
            bool has_dt = false, has_sh = false, has_off = false;
            skip_ws(json, pos);
            while (pos < json.size() && json[pos] != '}') {
                std::string fkey;
                if (!parse_json_string(json, pos, fkey)) return fail("invalid field key in tensor entry");
                skip_ws(json, pos);
                if (pos >= json.size() || json[pos++] != ':') return fail("missing ':' after field key");
                if (fkey == "dtype") {
                    if (!parse_json_string(json, pos, e.dtype)) return fail("invalid dtype");
                    has_dt = true;
                } else if (fkey == "shape") {
                    skip_ws(json, pos);
                    if (pos >= json.size() || json[pos++] != '[') return fail("shape missing '['");
                    skip_ws(json, pos);
                    while (pos < json.size() && json[pos] != ']') {
                        uint64_t dim = 0;
                        if (!parse_json_uint64(json, pos, dim)) return fail("invalid shape dim");
                        e.shape.push_back(static_cast<int64_t>(dim));
                        skip_ws(json, pos);
                        if (pos < json.size() && json[pos] == ',') ++pos;
                    }
                    if (pos >= json.size() || json[pos++] != ']') return fail("shape missing ']'");
                    has_sh = true;
                } else if (fkey == "data_offsets") {
                    skip_ws(json, pos);
                    if (pos >= json.size() || json[pos++] != '[') return fail("data_offsets missing '['");
                    if (!parse_json_uint64(json, pos, e.off0)) return fail("invalid data_offsets[0]");
                    skip_ws(json, pos);
                    if (pos >= json.size() || json[pos++] != ',') return fail("data_offsets missing ','");
                    if (!parse_json_uint64(json, pos, e.off1)) return fail("invalid data_offsets[1]");
                    skip_ws(json, pos);
                    if (pos >= json.size() || json[pos++] != ']') return fail("data_offsets missing ']'");
                    has_off = true;
                } else {
                    if (!skip_json_value(json, pos)) return fail("invalid unknown tensor field");
                }
                skip_ws(json, pos);
                if (pos < json.size() && json[pos] == ',') ++pos;
                skip_ws(json, pos);
            }
            if (pos >= json.size() || json[pos++] != '}') return fail("tensor entry missing '}'");
            if (!has_dt || !has_sh || !has_off) return fail("tensor entry missing dtype/shape/data_offsets");
            out[key] = std::move(e);
        }
        skip_ws(json, pos);
        if (pos < json.size() && json[pos] == ',') {
            ++pos;
            continue;
        }
        if (pos < json.size() && json[pos] == '}') {
            return true;
        }
        return fail("malformed safetensors header delimiter");
    }
    return fail("unterminated safetensors header");
}

inline uint64_t eden_splitmix64_host(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline uint8_t eden_rademacher_byte_host(uint32_t layer_idx, uint32_t role_tag, int lane) noexcept {
    static constexpr uint64_t kSeed = 0x4544454E5F4B5631ULL;
    uint64_t state = kSeed
                   ^ (static_cast<uint64_t>(layer_idx) * 0xD1B54A32D192ED03ULL)
                   ^ (static_cast<uint64_t>(role_tag) * 0x94D049BB133111EBULL);
    const int target_chunk = lane >> 3;
    uint64_t chosen = 0ULL;
    for (int c = 0; c < 4; ++c) {
        const uint64_t bits = eden_splitmix64_host(state);
        if (c == target_chunk) chosen = bits;
    }
    return static_cast<uint8_t>((chosen >> ((lane & 7) << 3)) & 0xFFULL);
}

inline float fp16_bits_to_f32_host(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            exp = 1u;
            while ((mant & 0x0400u) == 0u) { mant <<= 1; --exp; }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline void wht256_host(float v[256]) noexcept {
    for (int len = 1; len < 256; len <<= 1) {
        for (int i = 0; i < 256; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    constexpr float kInv = 0.0625f;
    for (int i = 0; i < 256; ++i) v[i] *= kInv;
}

inline void rmsnorm_cpu(const float* x, const float* w, float* out, int M, int D, float eps) noexcept {
    for (int m = 0; m < M; ++m) {
        const float* xm = x + size_t(m) * size_t(D);
        float* om = out + size_t(m) * size_t(D);
        double ss = 0.0;
        for (int d = 0; d < D; ++d) ss += double(xm[d]) * double(xm[d]);
        const float inv = 1.0f / std::sqrt(static_cast<float>(ss / double(D)) + eps);
        for (int d = 0; d < D; ++d) om[d] = xm[d] * inv * w[d];
    }
}

inline float silu_cpu(float x) noexcept {
    return x / (1.0f + std::exp(-x));
}

inline void i8_linear_cpu(
    const float* x,
    const DFly21QuantTensorCPU& w,
    float* y,
    int M,
    const float* bias = nullptr,
    bool add_resid = false,
    bool silu_out = false) noexcept
{
    const int N = static_cast<int>(w.rows);
    const int K = static_cast<int>(w.cols);
    for (int m = 0; m < M; ++m) {
        const float* xm = x + size_t(m) * size_t(K);
        float* ym = y + size_t(m) * size_t(N);
        for (int n = 0; n < N; ++n) {
            const int8_t* wn = w.data.data() + size_t(n) * size_t(K);
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                acc = std::fma(xm[k], static_cast<float>(wn[k]), acc);
            }
            float v = acc * w.scale[size_t(n)];
            if (bias) v += bias[n];
            if (silu_out) v = silu_cpu(v);
            ym[n] = add_resid ? (ym[n] + v) : v;
        }
    }
}

inline void decode_target_kv_row_cpu(
    const DFly21TargetKvView& kv,
    int layer_idx,
    int phys_pos,
    float k_out[kHeadDim],
    float v_out[kHeadDim]) noexcept
{
    static constexpr float kEden2b[4] = {-1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f};
    static constexpr float kEden4b[16] = {
        -2.7325896f, -2.0690172f, -1.6180464f, -1.2562312f,
        -0.9423405f, -0.6567591f, -0.3880483f, -0.1283950f,
         0.1283950f,  0.3880483f,  0.6567591f,  0.9423405f,
         1.2562312f,  1.6180464f,  2.0690172f,  2.7325896f
    };
    if (kv.format == TargetKvFormat::kFloat32) {
        std::memcpy(k_out, kv.k_f32[layer_idx] + size_t(phys_pos) * kHeadDim, kHeadDim * sizeof(float));
        std::memcpy(v_out, kv.v_f32[layer_idx] + size_t(phys_pos) * kHeadDim, kHeadDim * sizeof(float));
        return;
    }
    const uint8_t* row = static_cast<const uint8_t*>(kv.kv_bytes[layer_idx]) + size_t(phys_pos) * kK4V2RowBytes;
    if (kv.format == TargetKvFormat::kEdenK4V2) {
        uint16_t ks_bits = 0, vs_bits = 0;
        std::memcpy(&ks_bits, row + 192, 2);
        std::memcpy(&vs_bits, row + 208, 2);
        float ks = fp16_bits_to_f32_host(ks_bits);
        float vs = fp16_bits_to_f32_host(vs_bits);
        if (!std::isfinite(ks)) ks = 0.0f;
        if (!std::isfinite(vs)) vs = 0.0f;
        for (int lane = 0; lane < 32; ++lane) {
            uint32_t k_raw = 0;
            uint16_t v_raw = 0;
            std::memcpy(&k_raw, row + lane * 4, 4);
            std::memcpy(&v_raw, row + 128 + lane * 2, 2);
            for (int i = 0; i < 8; ++i) {
                k_out[lane * 8 + i] = kEden4b[(k_raw >> (i * 4)) & 0xFu] * ks;
                v_out[lane * 8 + i] = kEden2b[(v_raw >> (i * 2)) & 3u] * vs;
            }
        }
        wht256_host(k_out);
        wht256_host(v_out);
        const uint32_t lid = kv.target_layer_idx[size_t(layer_idx)];
        for (int lane = 0; lane < 32; ++lane) {
            const uint8_t kb = eden_rademacher_byte_host(lid, 0x4B455931u, lane);
            const uint8_t vb = eden_rademacher_byte_host(lid, 0x56414C31u, lane);
            for (int i = 0; i < 8; ++i) {
                k_out[lane * 8 + i] *= ((kb >> i) & 1u) ? 1.0f : -1.0f;
                v_out[lane * 8 + i] *= ((vb >> i) & 1u) ? 1.0f : -1.0f;
            }
        }
    } else {
        for (int lane = 0; lane < 32; ++lane) {
            const int g = lane >> 2;
            uint16_t ks_bits = 0, vs_bits = 0, vz_bits = 0;
            std::memcpy(&ks_bits, row + 192 + g * 2, 2);
            std::memcpy(&vs_bits, row + 208 + g * 2, 2);
            std::memcpy(&vz_bits, row + 224 + g * 2, 2);
            const float ks = fp16_bits_to_f32_host(ks_bits);
            const float vs = fp16_bits_to_f32_host(vs_bits);
            const float vz = fp16_bits_to_f32_host(vz_bits);
            uint32_t k_raw = 0;
            uint16_t v_raw = 0;
            std::memcpy(&k_raw, row + lane * 4, 4);
            std::memcpy(&v_raw, row + 128 + lane * 2, 2);
            for (int i = 0; i < 8; ++i) {
                const int qk = static_cast<int>((k_raw >> (i * 4)) & 0xFu) - 8;
                const uint32_t qv = (v_raw >> (i * 2)) & 3u;
                k_out[lane * 8 + i] = static_cast<float>(qk) * ks;
                v_out[lane * 8 + i] = vz + static_cast<float>(qv) * vs;
            }
        }
    }
}

}  // namespace detail

inline std::string sha256_file_hex(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return {};
    detail::Sha256Ctx ctx;
    std::vector<uint8_t> buf(1u << 20);
    while (ifs) {
        ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        const auto got = ifs.gcount();
        if (got > 0) ctx.update(buf.data(), static_cast<size_t>(got));
    }
    return ctx.finalize_hex();
}

inline bool load_dfly21_safetensors_cpu(
    const std::string& path,
    DFly21CpuWeights& out,
    std::string* err_out = nullptr,
    bool verify_sha256 = true)
{
    auto fail = [&](const std::string& msg) -> bool {
        if (err_out) *err_out = msg;
        return false;
    };
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return fail("failed to open safetensors file: " + path);
    const auto end_pos = ifs.tellg();
    if (end_pos < 8) return fail("safetensors file too small");
    const size_t file_bytes = static_cast<size_t>(end_pos);
    ifs.seekg(0, std::ios::beg);

    uint64_t hdr_len = 0;
    ifs.read(reinterpret_cast<char*>(&hdr_len), 8);
    if (!ifs || hdr_len == 0 || hdr_len > (16ULL << 20) || (8ULL + hdr_len) > file_bytes) {
        return fail("invalid safetensors header length");
    }
    std::string hdr_json(static_cast<size_t>(hdr_len), '\0');
    ifs.read(hdr_json.data(), static_cast<std::streamsize>(hdr_len));
    if (!ifs) return fail("failed to read safetensors header JSON");

    std::map<std::string, detail::SafetensorsEntry> entries;
    std::string parse_err;
    if (!detail::parse_safetensors_header(hdr_json, entries, &parse_err)) {
        return fail("safetensors header parse error: " + parse_err);
    }
    if (entries.size() != kExpectedNumTensors) {
        return fail("expected 91 tensors, got " + std::to_string(entries.size()));
    }

    const size_t data_start = 8u + static_cast<size_t>(hdr_len);
    const size_t data_bytes = file_bytes - data_start;
    std::vector<uint8_t> blob(data_bytes);
    ifs.read(reinterpret_cast<char*>(blob.data()), static_cast<std::streamsize>(data_bytes));
    if (!ifs) return fail("failed to read safetensors payload");

    if (verify_sha256) {
        detail::Sha256Ctx ctx;
        uint8_t len_le[8];
        std::memcpy(len_le, &hdr_len, 8);
        ctx.update(len_le, 8);
        ctx.update(reinterpret_cast<const uint8_t*>(hdr_json.data()), hdr_json.size());
        ctx.update(blob.data(), blob.size());
        out.sha256_hex = ctx.finalize_hex();
        if (out.sha256_hex != kDefaultWeightsSha256) {
            return fail("SHA-256 mismatch: got " + out.sha256_hex);
        }
    }

    auto read_quant = [&](const std::string& name, int64_t rows, int64_t cols, DFly21QuantTensorCPU& dst) -> bool {
        auto it_w = entries.find(name);
        auto it_s = entries.find(name + ".scale");
        if (it_w == entries.end() || it_s == entries.end()) return fail("missing quantized tensor: " + name);
        const auto& ew = it_w->second;
        const auto& es = it_s->second;
        if (ew.dtype != "I8" || ew.shape.size() != 2 || ew.shape[0] != rows || ew.shape[1] != cols) {
            return fail("dtype/shape mismatch for " + name);
        }
        if (es.dtype != "F32" || es.shape.size() != 1 || es.shape[0] != rows) {
            return fail("dtype/shape mismatch for " + name + ".scale");
        }
        const size_t wn = static_cast<size_t>(rows) * static_cast<size_t>(cols);
        const size_t sn = static_cast<size_t>(rows) * sizeof(float);
        if (ew.off1 < ew.off0 || (ew.off1 - ew.off0) != wn || ew.off1 > data_bytes) {
            return fail("offset bounds error for " + name);
        }
        if (es.off1 < es.off0 || (es.off1 - es.off0) != sn || es.off1 > data_bytes) {
            return fail("offset bounds error for " + name + ".scale");
        }
        dst.name = name;
        dst.rows = rows;
        dst.cols = cols;
        dst.data.resize(wn);
        dst.scale.resize(static_cast<size_t>(rows));
        std::memcpy(dst.data.data(), blob.data() + ew.off0, wn);
        std::memcpy(dst.scale.data(), blob.data() + es.off0, sn);
        for (float sv : dst.scale) {
            if (!std::isfinite(sv) || sv < 0.0f) return fail("invalid scale in " + name);
        }
        return true;
    };

    auto read_float = [&](const std::string& name, const std::vector<int64_t>& shape, DFly21FloatTensorCPU& dst) -> bool {
        auto it = entries.find(name);
        if (it == entries.end()) return fail("missing float tensor: " + name);
        const auto& e = it->second;
        if (e.dtype != "F32" || e.shape != shape) return fail("dtype/shape mismatch for " + name);
        size_t nelem = 1;
        for (int64_t d : shape) nelem *= static_cast<size_t>(d);
        const size_t nbytes = nelem * sizeof(float);
        if (e.off1 < e.off0 || (e.off1 - e.off0) != nbytes || e.off1 > data_bytes) {
            return fail("offset bounds error for " + name);
        }
        dst.name = name;
        dst.shape = shape;
        dst.data.resize(nelem);
        std::memcpy(dst.data.data(), blob.data() + e.off0, nbytes);
        for (float v : dst.data) {
            if (!std::isfinite(v)) return fail("non-finite value in " + name);
        }
        return true;
    };

    const int64_t D = kHiddenSize;
    const int64_t I = kIntermediateSize;
    const int64_t KV = kKvDim;
    const int64_t R = kLcRank;
    const int64_t CH = kConfHiddenSize;
    const int64_t LH = kLiteTreeHiddenDim;
    const int64_t B = kBlockSize;

    if (!read_quant("fuse_proj.weight", D, 3 * D, out.fuse_proj)) return false;
    for (uint32_t l = 0; l < kNumHiddenLayers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        auto& ly = out.layers[l];
        if (!read_quant(p + "q_proj.weight", D, D, ly.q_proj)) return false;
        if (!read_quant(p + "k_proj.weight", KV, D, ly.k_proj)) return false;
        if (!read_quant(p + "v_proj.weight", KV, D, ly.v_proj)) return false;
        if (!read_quant(p + "o_proj.weight", D, D, ly.o_proj)) return false;
        if (!read_quant(p + "gate_proj.weight", I, D, ly.gate_proj)) return false;
        if (!read_quant(p + "up_proj.weight", I, D, ly.up_proj)) return false;
        if (!read_quant(p + "down_proj.weight", D, I, ly.down_proj)) return false;
        if (!read_float(p + "attn_norm.weight", {D}, ly.attn_norm)) return false;
        if (!read_float(p + "mlp_norm.weight", {D}, ly.mlp_norm)) return false;
    }
    for (uint32_t s = 0; s < kLcNumSlots; ++s) {
        const std::string si = std::to_string(s);
        if (!read_quant("logit_correction.v_proj." + si + ".weight", R, D, out.lc_v_proj[s])) return false;
        if (!read_quant("logit_correction.u_proj." + si + ".weight", D, R, out.lc_u_proj[s])) return false;
    }
    if (!read_quant("confidence_head.in_proj.weight", CH, D, out.conf_in_proj)) return false;
    if (!read_quant("confidence_head.out_proj.weight", 1, CH, out.conf_out_proj)) return false;
    if (!read_quant("litetree_scorer.in_proj.weight", LH, 2 * D + 1, out.lt_in_proj)) return false;
    if (!read_quant("litetree_scorer.hidden_proj.weight", LH, LH, out.lt_hidden_proj)) return false;
    if (!read_quant("litetree_scorer.out_proj.weight", 1, LH, out.lt_out_proj)) return false;

    if (!read_float("mask_token_embed", {1, D}, out.mask_token_embed)) return false;
    if (!read_float("slot_pos_embed", {B, D}, out.slot_pos_embed)) return false;
    if (!read_float("fuse_norm.weight", {D}, out.fuse_norm)) return false;
    if (!read_float("input_norm.weight", {D}, out.input_norm)) return false;
    if (!read_float("final_norm.weight", {D}, out.final_norm)) return false;
    if (!read_float("confidence_head.norm.weight", {D}, out.conf_norm)) return false;
    if (!read_float("confidence_head.slot_bias", {B, CH}, out.conf_slot_bias)) return false;
    if (!read_float("confidence_head.in_proj.bias", {CH}, out.conf_in_bias)) return false;
    if (!read_float("confidence_head.out_proj.bias", {1}, out.conf_out_bias)) return false;
    if (!read_float("litetree_scorer.hidden_norm.weight", {D}, out.lt_hidden_norm)) return false;
    if (!read_float("litetree_scorer.embed_norm.weight", {D}, out.lt_embed_norm)) return false;
    if (!read_float("litetree_scorer.slot_bias", {B, LH}, out.lt_slot_bias)) return false;
    if (!read_float("litetree_scorer.in_proj.bias", {LH}, out.lt_in_bias)) return false;
    if (!read_float("litetree_scorer.hidden_proj.bias", {LH}, out.lt_hidden_bias)) return false;
    if (!read_float("litetree_scorer.out_proj.bias", {1}, out.lt_out_bias)) return false;

    out.file_bytes = file_bytes;
    out.num_tensors = entries.size();
    return true;
}

// Exact CPU reference matching dfly21_lite_drafter.py forward() (M in [1..8]).
inline void dfly21_cpu_forward(
    const DFly21CpuWeights& w,
    const float* anchor_embed,          // [3072]
    const float* h0,                    // [3072]
    const float* h1,                    // [3072]
    const float* h2,                    // [3072]
    const DFly21TargetKvView* kv,       // optional target KV (nullptr = block self-KV only)
    int M,
    float* corrected_hiddens_out,       // [M, 3072]
    float* slot_confidences_out,        // [M] (optional)
    const float* carry_embeds = nullptr,// optional [carry_slots, 3072]
    int carry_slots = 0,
    float* slot_hiddens_out = nullptr)  // optional [M, 3072]
{
    const int D = static_cast<int>(kHiddenSize);
    const int I = static_cast<int>(kIntermediateSize);
    const int H = static_cast<int>(kNumAttentionHeads);
    const int HD = static_cast<int>(kHeadDim);
    const int KV = static_cast<int>(kKvDim);

    // 1. fuse012
    std::vector<float> hcat(static_cast<size_t>(3 * D), 0.0f);
    std::memcpy(hcat.data(), h0, size_t(D) * sizeof(float));
    std::memcpy(hcat.data() + D, h1, size_t(D) * sizeof(float));
    std::memcpy(hcat.data() + 2 * D, h2, size_t(D) * sizeof(float));
    std::vector<float> fused_raw(static_cast<size_t>(D), 0.0f);
    std::vector<float> fused(static_cast<size_t>(D), 0.0f);
    detail::i8_linear_cpu(hcat.data(), w.fuse_proj, fused_raw.data(), 1);
    detail::rmsnorm_cpu(fused_raw.data(), w.fuse_norm.data.data(), fused.data(), 1, D, kRmsNormEps);

    // 2. tok_embeds + input_norm + fused + slot_pos_embed
    std::vector<float> tok_emb(size_t(M) * size_t(D));
    std::memcpy(tok_emb.data(), anchor_embed, size_t(D) * sizeof(float));
    for (int s = 1; s < M; ++s) {
        const float* src = (carry_embeds != nullptr && (s - 1) < carry_slots)
            ? (carry_embeds + size_t(s - 1) * size_t(D))
            : w.mask_token_embed.data.data();
        std::memcpy(tok_emb.data() + size_t(s) * size_t(D), src, size_t(D) * sizeof(float));
    }
    std::vector<float> x(size_t(M) * size_t(D));
    detail::rmsnorm_cpu(tok_emb.data(), w.input_norm.data.data(), x.data(), M, D, kRmsNormEps);
    for (int s = 0; s < M; ++s) {
        for (int d = 0; d < D; ++d) {
            x[size_t(s) * size_t(D) + size_t(d)] +=
                fused[size_t(d)] + w.slot_pos_embed.data[size_t(s) * size_t(D) + size_t(d)];
        }
    }

    // 3. Two transformer layers
    std::vector<float> hnorm(size_t(M) * size_t(D));
    std::vector<float> q(size_t(M) * size_t(D));
    std::vector<float> k_blk(size_t(M) * size_t(KV));
    std::vector<float> v_blk(size_t(M) * size_t(KV));
    std::vector<float> attn_out(size_t(M) * size_t(D));
    std::vector<float> gate(size_t(M) * size_t(I));
    std::vector<float> up(size_t(M) * size_t(I));
    std::vector<float> mid(size_t(M) * size_t(I));

    for (uint32_t l = 0; l < kNumHiddenLayers; ++l) {
        const auto& ly = w.layers[l];
        detail::rmsnorm_cpu(x.data(), ly.attn_norm.data.data(), hnorm.data(), M, D, kRmsNormEps);
        detail::i8_linear_cpu(hnorm.data(), ly.q_proj, q.data(), M);
        detail::i8_linear_cpu(hnorm.data(), ly.k_proj, k_blk.data(), M);
        detail::i8_linear_cpu(hnorm.data(), ly.v_proj, v_blk.data(), M);

        const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
        const bool has_tgt = (kv != nullptr) && (kv->past_len > 0) &&
            ((kv->format == TargetKvFormat::kFloat32)
                ? (kv->k_f32[l] != nullptr && kv->v_f32[l] != nullptr)
                : (kv->kv_bytes[l] != nullptr));

        for (int s = 0; s < M; ++s) {
            std::vector<std::array<float, kHeadDim>> tgt_k, tgt_v;
            if (has_tgt) {
                const int seq_len = kv->past_len;
                const int cap = std::max(0, kv->topk_cap);
                if (kv->topk_idx[l] != nullptr) {
                    const int32_t* idx_ptr = kv->topk_idx[l] + (kv->per_slot_topk ? size_t(s) * size_t(cap) : 0ull);
                    const int n_sel = kv->topk_count[l]
                        ? std::min(kv->topk_count[l][kv->per_slot_topk ? s : 0], cap)
                        : cap;
                    for (int i = 0; i < n_sel; ++i) {
                        const int p = idx_ptr[i];
                        if (p < 0 || p >= seq_len || (kv->kv_row_cap > 0 && p >= kv->kv_row_cap)) continue;
                        std::array<float, kHeadDim> kr{}, vr{};
                        detail::decode_target_kv_row_cpu(*kv, static_cast<int>(l), p, kr.data(), vr.data());
                        tgt_k.push_back(kr);
                        tgt_v.push_back(vr);
                    }
                } else {
                    const int start = (seq_len > cap) ? (seq_len - cap) : 0;
                    for (int p = start; p < seq_len; ++p) {
                        if (kv->kv_row_cap > 0 && p >= kv->kv_row_cap) continue;
                        std::array<float, kHeadDim> kr{}, vr{};
                        detail::decode_target_kv_row_cpu(*kv, static_cast<int>(l), p, kr.data(), vr.data());
                        tgt_k.push_back(kr);
                        tgt_v.push_back(vr);
                    }
                }
            }
            const int n_tgt = static_cast<int>(tgt_k.size());
            const int n_tot = n_tgt + M;
            std::vector<float> scores(static_cast<size_t>(n_tot), 0.0f);
            for (int h = 0; h < H; ++h) {
                const float* qh = q.data() + (size_t(s) * size_t(H) + size_t(h)) * size_t(HD);
                float max_s = -std::numeric_limits<float>::infinity();
                for (int t = 0; t < n_tgt; ++t) {
                    float dot = 0.0f;
                    for (int d = 0; d < HD; ++d) dot = std::fma(qh[d], tgt_k[size_t(t)][size_t(d)], dot);
                    scores[size_t(t)] = dot * scale;
                    max_s = std::max(max_s, scores[size_t(t)]);
                }
                for (int t = 0; t < M; ++t) {
                    const float* kb = k_blk.data() + size_t(t) * size_t(HD);
                    float dot = 0.0f;
                    for (int d = 0; d < HD; ++d) dot = std::fma(qh[d], kb[size_t(d)], dot);
                    scores[size_t(n_tgt + t)] = dot * scale;
                    max_s = std::max(max_s, scores[size_t(n_tgt + t)]);
                }
                float sum_e = 0.0f;
                for (int t = 0; t < n_tot; ++t) {
                    scores[size_t(t)] = std::exp(scores[size_t(t)] - max_s);
                    sum_e += scores[size_t(t)];
                }
                const float inv_e = 1.0f / sum_e;
                float* oh = attn_out.data() + (size_t(s) * size_t(H) + size_t(h)) * size_t(HD);
                for (int d = 0; d < HD; ++d) {
                    float acc = 0.0f;
                    for (int t = 0; t < n_tgt; ++t) {
                        acc = std::fma(scores[size_t(t)], tgt_v[size_t(t)][size_t(d)], acc);
                    }
                    for (int t = 0; t < M; ++t) {
                        acc = std::fma(scores[size_t(n_tgt + t)], v_blk[size_t(t) * size_t(HD) + size_t(d)], acc);
                    }
                    oh[d] = acc * inv_e;
                }
            }
        }
        detail::i8_linear_cpu(attn_out.data(), ly.o_proj, x.data(), M, nullptr, /*add_resid=*/true, false);

        detail::rmsnorm_cpu(x.data(), ly.mlp_norm.data.data(), hnorm.data(), M, D, kRmsNormEps);
        detail::i8_linear_cpu(hnorm.data(), ly.gate_proj, gate.data(), M, nullptr, false, /*silu_out=*/true);
        detail::i8_linear_cpu(hnorm.data(), ly.up_proj, up.data(), M);
        for (size_t i = 0; i < mid.size(); ++i) mid[i] = gate[i] * up[i];
        detail::i8_linear_cpu(mid.data(), ly.down_proj, x.data(), M, nullptr, /*add_resid=*/true, false);
    }

    // 4. final_norm + per-slot Rank-128 logit_correction
    std::vector<float> slot_h(size_t(M) * size_t(D));
    detail::rmsnorm_cpu(x.data(), w.final_norm.data.data(), slot_h.data(), M, D, kRmsNormEps);
    if (slot_hiddens_out != nullptr) {
        std::memcpy(slot_hiddens_out, slot_h.data(), slot_h.size() * sizeof(float));
    }

    std::memcpy(corrected_hiddens_out, slot_h.data(), slot_h.size() * sizeof(float));
    const int n_corr = std::min(static_cast<int>(kLcNumSlots), M);
    const int start = M - n_corr;
    std::vector<float> lc_mid(static_cast<size_t>(kLcRank), 0.0f);
    for (int s = 0; s < n_corr; ++s) {
        const float* hs = slot_h.data() + size_t(start + s) * size_t(D);
        float* dst = corrected_hiddens_out + size_t(start + s) * size_t(D);
        detail::i8_linear_cpu(hs, w.lc_v_proj[size_t(s)], lc_mid.data(), 1, nullptr, false, /*silu_out=*/true);
        detail::i8_linear_cpu(lc_mid.data(), w.lc_u_proj[size_t(s)], dst, 1, nullptr, /*add_resid=*/true, false);
    }

    // 5. confidence_head (with LC input)
    if (slot_confidences_out != nullptr) {
        std::vector<float> cnorm(size_t(M) * size_t(D));
        detail::rmsnorm_cpu(corrected_hiddens_out, w.conf_norm.data.data(), cnorm.data(), M, D, kRmsNormEps);
        const int CH = static_cast<int>(kConfHiddenSize);
        std::vector<float> z(size_t(M) * size_t(CH));
        detail::i8_linear_cpu(cnorm.data(), w.conf_in_proj, z.data(), M, w.conf_in_bias.data.data(), false, false);
        for (int s = 0; s < M; ++s) {
            for (int c = 0; c < CH; ++c) {
                const float v = z[size_t(s) * size_t(CH) + size_t(c)] +
                                w.conf_slot_bias.data[size_t(s) * size_t(CH) + size_t(c)];
                z[size_t(s) * size_t(CH) + size_t(c)] = detail::silu_cpu(v);
            }
        }
        std::vector<float> clogit(static_cast<size_t>(M), 0.0f);
        detail::i8_linear_cpu(z.data(), w.conf_out_proj, clogit.data(), M, w.conf_out_bias.data.data(), false, false);
        for (int s = 0; s < M; ++s) {
            slot_confidences_out[s] = 1.0f / (1.0f + std::exp(-clogit[size_t(s)]));
        }
    }
}

inline void dfly21_cpu_litetree_score(
    const DFly21CpuWeights& w,
    const float* draft_logprob,     // [M, C]
    const float* aligned_hiddens,   // [M, 3072]
    const float* cand_embeds,       // [M, C, 3072]
    int M, int C,
    float* scores_out)              // [M, C]
{
    const int D = static_cast<int>(kHiddenSize);
    const int LH = static_cast<int>(kLiteTreeHiddenDim);
    std::vector<float> hn(size_t(M) * size_t(D));
    detail::rmsnorm_cpu(aligned_hiddens, w.lt_hidden_norm.data.data(), hn.data(), M, D, kRmsNormEps);
    std::vector<float> feats(static_cast<size_t>(2 * D + 1), 0.0f);
    std::vector<float> z0(static_cast<size_t>(LH), 0.0f);
    std::vector<float> z1(static_cast<size_t>(LH), 0.0f);
    for (int s = 0; s < M; ++s) {
        for (int c = 0; c < C; ++c) {
            const float* ce = cand_embeds + (size_t(s) * size_t(C) + size_t(c)) * size_t(D);
            feats[0] = draft_logprob[size_t(s) * size_t(C) + size_t(c)];
            std::memcpy(feats.data() + 1, hn.data() + size_t(s) * size_t(D), size_t(D) * sizeof(float));
            detail::rmsnorm_cpu(ce, w.lt_embed_norm.data.data(), feats.data() + 1 + D, 1, D, kRmsNormEps);
            detail::i8_linear_cpu(feats.data(), w.lt_in_proj, z0.data(), 1, w.lt_in_bias.data.data(), false, false);
            for (int i = 0; i < LH; ++i) {
                z0[size_t(i)] = detail::silu_cpu(z0[size_t(i)] + w.lt_slot_bias.data[size_t(s) * size_t(LH) + size_t(i)]);
            }
            detail::i8_linear_cpu(z0.data(), w.lt_hidden_proj, z1.data(), 1, w.lt_hidden_bias.data.data(), false, true);
            detail::i8_linear_cpu(z1.data(), w.lt_out_proj, &scores_out[size_t(s) * size_t(C) + size_t(c)], 1,
                                  w.lt_out_bias.data.data(), false, false);
        }
    }
}

// Matches DFly21LiteDrafter.select_optimal_k() in dfly21_lite_drafter.py.
inline int select_optimal_k_host(
    const float* slot_confidences,
    int block_size,
    float gamma = 0.7325f,
    float* out_expected = nullptr,
    float* out_eff = nullptr) noexcept
{
    if (!slot_confidences || block_size < 1) return 1;
    const float alpha = std::max(0.01f, (1.0f - gamma) * 0.3f);
    float survival = 1.0f;
    float exp_acc = 1.0f;
    float best_eff = -1.0f;
    int best_k = 1;
    for (int k = 0; k < block_size; ++k) {
        const float p = std::clamp(slot_confidences[k], 0.0f, 1.0f);
        survival *= p;
        exp_acc += survival;
        const float eff = exp_acc / (1.0f + alpha * static_cast<float>(k + 1));
        if (out_expected) out_expected[k] = exp_acc;
        if (out_eff) out_eff[k] = eff;
        if (eff > best_eff) {
            best_eff = eff;
            best_k = k + 1;
        }
    }
    return best_k;
}

// ----------------------------------------------------------------------------
// GPU Device Weight & Scratch Views (allocated post-arena via single cudaMalloc)
// ----------------------------------------------------------------------------
struct DFly21GpuI8Weight {
    const int8_t* w = nullptr;
    const float* scale = nullptr;
    int rows = 0;
    int cols = 0;
};

struct DFly21GpuWeights {
    void* slab = nullptr;
    size_t slab_bytes = 0;

    DFly21GpuI8Weight fuse_proj;
    struct Layer {
        DFly21GpuI8Weight qkv_proj;     // contiguous [3584, 3072] (q, k, v views below alias this)
        DFly21GpuI8Weight q_proj, k_proj, v_proj, o_proj;
        DFly21GpuI8Weight gate_up_proj; // contiguous [8192, 3072] (gate, up views below alias this)
        DFly21GpuI8Weight gate_proj, up_proj, down_proj;
        const float* attn_norm = nullptr;
        const float* mlp_norm = nullptr;
    };
    std::array<Layer, kNumHiddenLayers> layers;
    // Contiguous [8, 128, 3072] / [8, 128] and [8, 3072, 128] / [8, 3072] for 2-launch LC!
    const int8_t* lc_v_w = nullptr;
    const float* lc_v_scale = nullptr;
    const int8_t* lc_u_w = nullptr;
    const float* lc_u_scale = nullptr;

    DFly21GpuI8Weight conf_in_proj, conf_out_proj;
    DFly21GpuI8Weight lt_in_proj, lt_hidden_proj, lt_out_proj;

    const float* mask_token_embed = nullptr;
    const float* slot_pos_embed = nullptr;
    const float* fuse_norm = nullptr;
    const float* input_norm = nullptr;
    const float* final_norm = nullptr;
    const float* conf_norm = nullptr;
    const float* conf_slot_bias = nullptr;
    const float* conf_in_bias = nullptr;
    const float* conf_out_bias = nullptr;
    const float* lt_hidden_norm = nullptr;
    const float* lt_embed_norm = nullptr;
    const float* lt_slot_bias = nullptr;
    const float* lt_in_bias = nullptr;
    const float* lt_hidden_bias = nullptr;
    const float* lt_out_bias = nullptr;
};

struct DFly21GpuScratch {
    void* slab = nullptr;
    size_t slab_bytes = 0;

    float* fused_raw = nullptr;   // [3072]
    float* fused = nullptr;       // [3072]
    float* x = nullptr;           // [8, 3072]
    float* h_norm = nullptr;      // [8, 3072]
    float* q = nullptr;           // [8, 3072]
    float* k_blk = nullptr;       // [8, 256]
    float* v_blk = nullptr;       // [8, 256]
    float* attn_out = nullptr;    // [8, 3072]
    float* attn_sk_o = nullptr;   // [8 * 12 * 4, 256] Split-K=4 partial outputs
    float* attn_sk_m = nullptr;   // [8 * 12 * 4] Split-K=4 partial max (log2 domain)
    float* attn_sk_l = nullptr;   // [8 * 12 * 4] Split-K=4 partial sumexp
    float* gate = nullptr;        // [8, 4096]
    float* up = nullptr;          // [8, 4096]
    int8_t* x_qhi = nullptr;      // max(3*3072, 8*4096) 2-slice INT8 activation high slice
    int8_t* x_qlo = nullptr;      // max(3*3072, 8*4096) 2-slice INT8 activation residual slice
    float* x_scale = nullptr;     // [8] FP32 per-row high-slice scale (s_lo = s_hi / 128)
    float* slot_hiddens = nullptr;// [8, 3072]
    float* lc_mid = nullptr;      // [8, 128]
    float* conf_mid = nullptr;    // [8, 128]
    float* lt_h_norm = nullptr;   // [8, 3072]
    float* lt_feats = nullptr;    // [8 * 20, 6145]
    float* lt_z0 = nullptr;       // [8 * 20, 512]
    float* lt_z1 = nullptr;       // [8 * 20, 512]
};

// ----------------------------------------------------------------------------
// Production RAII DFly2.1-Lite Drafter Class (zero .mslot v3 impact)
// ----------------------------------------------------------------------------
class DFly21LiteDrafter {
public:
    DFly21LiteDrafter() = default;
    ~DFly21LiteDrafter() { release(); }

    DFly21LiteDrafter(const DFly21LiteDrafter&) = delete;
    DFly21LiteDrafter& operator=(const DFly21LiteDrafter&) = delete;

    DFly21LiteDrafter(DFly21LiteDrafter&& other) noexcept
        : weights_(other.weights_), scratch_(other.scratch_), loaded_(other.loaded_) {
        other.weights_ = {};
        other.scratch_ = {};
        other.loaded_ = false;
    }

    DFly21LiteDrafter& operator=(DFly21LiteDrafter&& other) noexcept {
        if (this != &other) {
            release();
            weights_ = other.weights_;
            scratch_ = other.scratch_;
            loaded_ = other.loaded_;
            other.weights_ = {};
            other.scratch_ = {};
            other.loaded_ = false;
        }
        return *this;
    }

    bool load_from_safetensors(
        const std::string& path,
        std::string* err_out = nullptr,
        bool verify_sha256 = true);

    void release() noexcept;

    bool is_loaded() const noexcept { return loaded_; }
    size_t weight_bytes() const noexcept { return weights_.slab_bytes; }
    size_t scratch_bytes() const noexcept { return scratch_.slab_bytes; }

    // Runs parallel Block-M (1 <= M <= 8) forward pass directly on GPU (0 sync, 0 heap, graph-safe).
    // Returns 0 on success, non-zero on invalid args or launch error.
    int forward(
        const float* d_anchor_embed,            // [3072]
        const float* d_h0,                      // [3072] (ignored if d_prefused_hidden != nullptr)
        const float* d_h1,                      // [3072]
        const float* d_h2,                      // [3072]
        const DFly21TargetKvView& kv,
        int M,
        float* d_corrected_hiddens_out,         // [M, 3072] -> feed to 16K or lm_head_654
        float* d_slot_confidences_out,          // [M] optional calibrated p_slot[0..M-1]
        const float* d_carry_embeds = nullptr,  // optional [carry_slots, 3072]
        int carry_slots = 0,
        StreamHandle stream = nullptr,
        float* d_slot_hiddens_out = nullptr,    // optional [M, 3072] pre-LC hidden states
        const float* d_prefused_hidden = nullptr) const; // optional [3072] precomputed fuse012

    // Optional LiteTree candidate scorer: scores [M, C] candidates (1 <= M <= 8, 1 <= C <= 20).
    int score_litetree(
        const float* d_draft_logprob,           // [M, C]
        const float* d_aligned_hiddens,         // [M, 3072]
        const float* d_cand_embeds,             // [M, C, 3072]
        int M, int C,
        float* d_scores_out,                    // [M, C]
        StreamHandle stream = nullptr) const;

private:
    DFly21GpuWeights weights_{};
    DFly21GpuScratch scratch_{};
    bool loaded_ = false;
};

#if !NEFON_DFLY21_HAS_HIP
inline bool DFly21LiteDrafter::load_from_safetensors(
    const std::string& path, std::string* err_out, bool verify_sha256) {
    (void)path; (void)verify_sha256;
    if (err_out) *err_out = "DFly21LiteDrafter GPU loader requires HIP build";
    return false;
}
inline void DFly21LiteDrafter::release() noexcept {
    weights_ = {}; scratch_ = {}; loaded_ = false;
}
inline int DFly21LiteDrafter::forward(
    const float*, const float*, const float*, const float*,
    const DFly21TargetKvView&, int, float*, float*, const float*, int,
    StreamHandle, float*, const float*) const {
    return -1;
}
inline int DFly21LiteDrafter::score_litetree(
    const float*, const float*, const float*, int, int, float*, StreamHandle) const {
    return -1;
}
#endif

}  // namespace dfly21_rt
}  // namespace nemochonk
}  // namespace hf
