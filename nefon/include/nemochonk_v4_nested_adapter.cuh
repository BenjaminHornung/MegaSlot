#pragma once

// Wave-47A: V4-Nested-Exact 2x1 adapter loader, host pre-folder, CPU reference,
// and Phase-1 FP32 HIP/CUDA kernels for `adapter.bank_micro.*` (23 tensors,
// 1,156,619 params = 4.4122 MiB FP32 / 2.2061 MiB BF16).
//
// Host-only builds (e.g. test_v4_nested_adapter_cpu) include this header without
// any GPU SDK dependencies. Device structs/kernels activate under HIPCC/NVCC.
//
// Runtime contract:
//   - K=1 (NEFON_V4_K_MICRO=1 or empty adapter) is a structural bypass (0.0 exact).
//   - Wave-47A 2x1 uses kv_policy="per_loop", zero extra DSA KV / idx_k lanes,
//     pure FP32 residual streams (NEFON_WIDE_RES_FP24=0), and 8 extra GDP lanes
//     (S + conv_state = 7.546875 MiB / ring slot).
//   - Supports NEFON_V4_M2_FFN_MODE = full | shared_only | skip | reuse_routes.

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#if defined(__HIPCC__) || defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

namespace hf::nemochonk::v4_nested {

inline constexpr int kNumStreams   = 3;
inline constexpr int kDim          = 3072;
inline constexpr int kFlatDim      = kNumStreams * kDim; // 9216
inline constexpr int kCondDim      = 16;
inline constexpr int kCondRawDim   = 5;
inline constexpr int kCondMidDim   = 32;
inline constexpr int kMicroRank    = 8;
inline constexpr int kMicroHid     = 16;
inline constexpr int kNumL3Pairs   = 8;
inline constexpr int kBankMicroParamCount = 1156619;
inline constexpr int kBankMicroTensorCount = 23;
inline constexpr float kRmsEps     = 1e-6f;
inline constexpr float kBetaAnchor = 0.25f;
inline constexpr float kAlphaStep  = 0.50f;
inline constexpr float kRldMax     = 2.5f;

// Verified Core v7 40-block L3 pairs: (NoFFN pair-GDP block, NoPE-DSA + 512E MoE block).
inline constexpr std::array<int, kNumL3Pairs> kPairGdpBlocks = {2, 6, 11, 16, 21, 26, 31, 35};
inline constexpr std::array<int, kNumL3Pairs> kPairDsaBlocks = {3, 7, 12, 17, 22, 27, 32, 36};

enum class M2FfnMode : uint8_t {
    Full        = 0,
    SharedOnly  = 1,
    Skip        = 2,
    ReuseRoutes = 3,
};

inline bool parse_m2_ffn_mode(const char* s, M2FfnMode& out) noexcept {
    if (!s || !*s) {
        out = M2FfnMode::Full;
        return true;
    }
    std::string low(s);
    for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (low == "full")         { out = M2FfnMode::Full; return true; }
    if (low == "shared_only")  { out = M2FfnMode::SharedOnly; return true; }
    if (low == "skip")         { out = M2FfnMode::Skip; return true; }
    if (low == "reuse_routes") { out = M2FfnMode::ReuseRoutes; return true; }
    return false;
}

inline const char* m2_ffn_mode_name(M2FfnMode m) noexcept {
    switch (m) {
        case M2FfnMode::Full:        return "full";
        case M2FfnMode::SharedOnly:  return "shared_only";
        case M2FfnMode::Skip:        return "skip";
        case M2FfnMode::ReuseRoutes: return "reuse_routes";
    }
    return "unknown";
}

inline int pair_slot_for_gdp_block(int b) noexcept {
    for (int j = 0; j < kNumL3Pairs; ++j) {
        if (kPairGdpBlocks[static_cast<size_t>(j)] == b) return j;
    }
    return -1;
}

inline std::string compute_cache_class_id(
    std::string_view mode,
    std::string_view kv_policy,
    std::string_view span,
    int k_macro,
    int k_micro,
    M2FfnMode m2_ffn_mode)
{
    const int r = std::max(2, k_macro);
    const int n_cls = 2 * r - 3;
    std::string out = "v4:";
    out += mode;
    out += ":";
    out += kv_policy;
    out += ":";
    out += span;
    out += ":kmac" + std::to_string(k_macro);
    out += ":kmic" + std::to_string(k_micro);
    out += ":2R3=" + std::to_string(n_cls);
    if (m2_ffn_mode != M2FfnMode::Full) {
        out += ":ffnm2=";
        out += m2_ffn_mode_name(m2_ffn_mode);
    }
    return out;
}

struct V4NestedMeta {
    std::string schema_version;
    std::string mode = "nested_exact";
    std::string span;
    std::string kv_policy;
    std::string source_dtype;
    std::string adapter_sha256;
    std::string arm;
    std::string seed;
    std::string dry_run_cpu;
    int dim = 0;
    int max_k_micro = 1;
    int max_k_macro = 1;
    bool run_all_pairs_in_p1 = true;
    uint64_t param_count = 0;
};

struct V4MicroBankHost {
    float loop_gate = 0.0f;
    float g_tanh = 0.0f;
    float abs_g_tanh = 0.0f;
    std::array<float, kNumStreams * kNumStreams> cross_stream{};

    // Raw conditioning modules retained for exact auditing / unit tests.
    std::vector<float> c_mlp0_w; // [32, 5]
    std::vector<float> c_mlp0_b; // [32]
    std::vector<float> c_mlp2_w; // [16, 32]
    std::vector<float> c_mlp2_b; // [16]
    std::vector<float> pair_emb; // [8, 16]
    std::vector<float> film_w;   // [6144, 16]
    std::vector<float> film_b;   // [6144]
    std::vector<float> eta_w;    // [1, 16]
    std::vector<float> eta_b;    // [1]

    // Host pre-folded constants for pass_idx = 2 (zero-based m=1, Python m=2).
    std::array<float, kNumL3Pairs * kCondDim> cond_m2{};
    std::array<float, kNumL3Pairs> eta_m2{};
    std::vector<float> film_gamma_m2;          // [8, 3072]
    std::vector<float> film_beta_m2;           // [8, 3072]
    std::vector<float> erase0_w;               // [16, 9216] (cond slice stripped)
    std::vector<float> erase0_b_folded_m2;     // [8, 16]
    std::vector<float> erase2_w;               // [9216, 16]
    std::vector<float> erase2_b;               // [9216]
    std::vector<float> reentry_down_w;         // [8, 9216] (cond slice stripped)
    std::vector<float> reentry_down_b_folded_m2; // [8, 8]
    std::vector<float> reentry_up_w;           // [9216, 8]
    std::vector<float> delta_down_w;           // [8, 9216]
    std::vector<float> delta_up_w;             // [9216, 8]
    std::vector<float> tok0_w;                 // [16, 18432] (cond slice stripped)
    std::vector<float> tok0_b_folded_m2;       // [8, 16]
    std::vector<float> tok2_w;                 // [9216, 16]
    std::vector<float> tok2_b;                 // [9216]

    // Full raw bias/cond-slice copies for exact un-folded reference checks.
    std::vector<float> erase0_w_full;          // [16, 9232]
    std::vector<float> erase0_b_raw;           // [16]
    std::vector<float> reentry_down_w_full;    // [8, 9232]
    std::vector<float> tok0_w_full;            // [16, 18448]
    std::vector<float> tok0_b_raw;             // [16]

    V4NestedMeta meta;
    bool loaded = false;
};

namespace detail {

inline float bf16_to_f32(uint16_t bits) noexcept {
    const uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

inline float silu_f32(float x) noexcept {
    return x / (1.0f + std::exp(-x));
}

inline float sigmoid_f32(float x) noexcept {
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

// Compact FIPS 180-4 SHA-256 (zero external deps) for file digest verification.
struct Sha256 {
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint8_t buf[64]{};
    uint64_t total_len = 0;
    size_t buf_len = 0;

    static constexpr uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void compress(const uint8_t block[64]) noexcept {
        static constexpr uint32_t k[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(block[i * 4]) << 24) |
                   (uint32_t(block[i * 4 + 1]) << 16) |
                   (uint32_t(block[i * 4 + 2]) << 8) |
                   uint32_t(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + S1 + ch + k[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const uint8_t* data, size_t len) noexcept {
        total_len += len;
        while (len > 0) {
            const size_t take = std::min(len, size_t(64) - buf_len);
            std::memcpy(buf + buf_len, data, take);
            buf_len += take;
            data += take;
            len -= take;
            if (buf_len == 64) {
                compress(buf);
                buf_len = 0;
            }
        }
    }

    std::string final_hex() noexcept {
        const uint64_t bits = total_len * 8ULL;
        const uint8_t pad = 0x80u;
        update(&pad, 1);
        const uint8_t zero = 0u;
        while (buf_len != 56) update(&zero, 1);
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) len_be[7 - i] = static_cast<uint8_t>((bits >> (i * 8)) & 0xFFu);
        update(len_be, 8);
        static constexpr char kHex[] = "0123456789abcdef";
        std::string out(64, '0');
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 4; ++j) {
                const uint8_t byte = static_cast<uint8_t>((h[i] >> ((3 - j) * 8)) & 0xFFu);
                out[size_t(i * 8 + j * 2)]     = kHex[byte >> 4];
                out[size_t(i * 8 + j * 2 + 1)] = kHex[byte & 0xFu];
            }
        }
        return out;
    }
};

struct TensorEntry {
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t off_begin = 0;
    uint64_t off_end = 0;
};

class JsonCursor {
public:
    JsonCursor(const char* p, size_t n) noexcept : p_(p), end_(p + n) {}

    void skip_ws() noexcept {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\r' || *p_ == '\n')) ++p_;
    }

    bool consume(char ch) noexcept {
        skip_ws();
        if (p_ < end_ && *p_ == ch) { ++p_; return true; }
        return false;
    }

    char peek() noexcept {
        skip_ws();
        return (p_ < end_) ? *p_ : '\0';
    }

    bool parse_string(std::string& out) {
        skip_ws();
        if (p_ >= end_ || *p_ != '"') return false;
        ++p_;
        out.clear();
        while (p_ < end_) {
            const char c = *p_++;
            if (c == '"') return true;
            if (c == '\\') {
                if (p_ >= end_) return false;
                const char e = *p_++;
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
                        uint32_t cp = 0;
                        for (int i = 0; i < 4; ++i) {
                            if (p_ >= end_) return false;
                            const char hc = *p_++;
                            cp <<= 4;
                            if (hc >= '0' && hc <= '9') cp |= uint32_t(hc - '0');
                            else if (hc >= 'a' && hc <= 'f') cp |= uint32_t(hc - 'a' + 10);
                            else if (hc >= 'A' && hc <= 'F') cp |= uint32_t(hc - 'A' + 10);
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

    bool parse_uint64(uint64_t& out) noexcept {
        skip_ws();
        if (p_ >= end_ || *p_ < '0' || *p_ > '9') return false;
        uint64_t v = 0;
        while (p_ < end_ && *p_ >= '0' && *p_ <= '9') {
            v = v * 10ULL + uint64_t(*p_++ - '0');
        }
        out = v;
        return true;
    }

    bool skip_value() {
        const char ch = peek();
        if (ch == '"') {
            std::string tmp;
            return parse_string(tmp);
        }
        if (ch == '{') {
            ++p_;
            if (consume('}')) return true;
            std::string k;
            while (true) {
                if (!parse_string(k) || !consume(':') || !skip_value()) return false;
                if (consume('}')) return true;
                if (!consume(',')) return false;
            }
        }
        if (ch == '[') {
            ++p_;
            if (consume(']')) return true;
            while (true) {
                if (!skip_value()) return false;
                if (consume(']')) return true;
                if (!consume(',')) return false;
            }
        }
        const char* start = p_;
        while (p_ < end_ && *p_ != ',' && *p_ != '}' && *p_ != ']' &&
               *p_ != ' ' && *p_ != '\t' && *p_ != '\r' && *p_ != '\n') {
            ++p_;
        }
        return p_ > start;
    }

    bool parse_scalar_as_string(std::string& out) {
        const char ch = peek();
        if (ch == '"') return parse_string(out);
        if (ch == '{' || ch == '[') {
            out.clear();
            return skip_value();
        }
        const char* start = p_;
        while (p_ < end_ && *p_ != ',' && *p_ != '}' && *p_ != ']' &&
               *p_ != ' ' && *p_ != '\t' && *p_ != '\r' && *p_ != '\n') {
            ++p_;
        }
        if (p_ == start) return false;
        out.assign(start, static_cast<size_t>(p_ - start));
        return true;
    }

private:
    const char* p_;
    const char* end_;
};

inline bool parse_safetensors_header(
    const std::string& json,
    std::unordered_map<std::string, TensorEntry>& tensors,
    std::unordered_map<std::string, std::string>& meta_kv,
    std::string* err)
{
    tensors.clear();
    meta_kv.clear();
    JsonCursor cur(json.data(), json.size());
    if (!cur.consume('{')) {
        if (err) *err = "safetensors header must start with '{'";
        return false;
    }
    if (cur.consume('}')) return true;
    while (true) {
        std::string key;
        if (!cur.parse_string(key) || !cur.consume(':')) {
            if (err) *err = "malformed safetensors header key";
            return false;
        }
        if (key == "__metadata__") {
            if (!cur.consume('{')) {
                if (err) *err = "malformed __metadata__ object";
                return false;
            }
            if (!cur.consume('}')) {
                while (true) {
                    std::string mk, mv;
                    if (!cur.parse_string(mk) || !cur.consume(':') || !cur.parse_scalar_as_string(mv)) {
                        if (err) *err = "malformed __metadata__ entry";
                        return false;
                    }
                    meta_kv.emplace(std::move(mk), std::move(mv));
                    if (cur.consume('}')) break;
                    if (!cur.consume(',')) {
                        if (err) *err = "expected ',' or '}' in __metadata__";
                        return false;
                    }
                }
            }
        } else {
            if (!cur.consume('{')) {
                if (err) *err = "expected object for tensor: " + key;
                return false;
            }
            TensorEntry e;
            bool has_dtype = false, has_shape = false, has_offsets = false;
            if (!cur.consume('}')) {
                while (true) {
                    std::string fk;
                    if (!cur.parse_string(fk) || !cur.consume(':')) {
                        if (err) *err = "malformed field in tensor: " + key;
                        return false;
                    }
                    if (fk == "dtype") {
                        if (!cur.parse_string(e.dtype)) {
                            if (err) *err = "invalid dtype for tensor: " + key;
                            return false;
                        }
                        has_dtype = true;
                    } else if (fk == "shape") {
                        if (!cur.consume('[')) {
                            if (err) *err = "invalid shape for tensor: " + key;
                            return false;
                        }
                        if (!cur.consume(']')) {
                            while (true) {
                                uint64_t d = 0;
                                if (!cur.parse_uint64(d)) {
                                    if (err) *err = "invalid shape dim for tensor: " + key;
                                    return false;
                                }
                                e.shape.push_back(d);
                                if (cur.consume(']')) break;
                                if (!cur.consume(',')) {
                                    if (err) *err = "expected ',' or ']' in shape for tensor: " + key;
                                    return false;
                                }
                            }
                        }
                        has_shape = true;
                    } else if (fk == "data_offsets") {
                        if (!cur.consume('[') || !cur.parse_uint64(e.off_begin) ||
                            !cur.consume(',') || !cur.parse_uint64(e.off_end) || !cur.consume(']')) {
                            if (err) *err = "invalid data_offsets for tensor: " + key;
                            return false;
                        }
                        has_offsets = true;
                    } else {
                        if (!cur.skip_value()) {
                            if (err) *err = "failed skipping field in tensor: " + key;
                            return false;
                        }
                    }
                    if (cur.consume('}')) break;
                    if (!cur.consume(',')) {
                        if (err) *err = "expected ',' or '}' in tensor: " + key;
                        return false;
                    }
                }
            }
            if (!has_dtype || !has_shape || !has_offsets || e.off_end < e.off_begin) {
                if (err) *err = "incomplete entry for tensor: " + key;
                return false;
            }
            tensors.emplace(std::move(key), std::move(e));
        }
        if (cur.consume('}')) break;
        if (!cur.consume(',')) {
            if (err) *err = "expected ',' or '}' in safetensors header";
            return false;
        }
    }
    return true;
}

inline bool parse_flat_json_object(
    const std::string& json,
    std::unordered_map<std::string, std::string>& kv,
    std::string* err)
{
    kv.clear();
    JsonCursor cur(json.data(), json.size());
    if (!cur.consume('{')) {
        if (err) *err = "config_json must start with '{'";
        return false;
    }
    if (cur.consume('}')) return true;
    while (true) {
        std::string k, v;
        if (!cur.parse_string(k) || !cur.consume(':') || !cur.parse_scalar_as_string(v)) {
            if (err) *err = "malformed config_json field";
            return false;
        }
        kv.emplace(std::move(k), std::move(v));
        if (cur.consume('}')) break;
        if (!cur.consume(',')) {
            if (err) *err = "expected ',' or '}' in config_json";
            return false;
        }
    }
    return true;
}

inline bool read_tensor_f32(
    std::FILE* fp,
    uint64_t data_base,
    uint64_t payload_bytes,
    const std::unordered_map<std::string, TensorEntry>& tensors,
    const std::string& key,
    const std::vector<uint64_t>& expected_shape,
    std::vector<float>& out,
    std::string* err)
{
    const auto it = tensors.find(key);
    if (it == tensors.end()) {
        if (err) *err = "missing required tensor: " + key;
        return false;
    }
    const TensorEntry& e = it->second;
    if (e.shape != expected_shape) {
        if (err) *err = "shape mismatch for tensor: " + key;
        return false;
    }
    size_t elems = 1;
    for (uint64_t d : expected_shape) elems *= static_cast<size_t>(d);

    uint64_t expect_bytes = 0;
    if (e.dtype == "F32") expect_bytes = static_cast<uint64_t>(elems) * 4ULL;
    else if (e.dtype == "BF16") expect_bytes = static_cast<uint64_t>(elems) * 2ULL;
    else {
        if (err) *err = "unsupported dtype '" + e.dtype + "' for tensor: " + key + " (expected F32 or BF16)";
        return false;
    }
    if (e.off_end < e.off_begin || (e.off_end - e.off_begin) != expect_bytes || e.off_end > payload_bytes) {
        if (err) *err = "invalid data_offsets for tensor: " + key;
        return false;
    }
    const uint64_t seek_off = data_base + e.off_begin;
    if (std::fseek(fp, static_cast<long>(seek_off), SEEK_SET) != 0) {
        if (err) *err = "fseek failed for tensor: " + key;
        return false;
    }
    out.resize(elems);
    if (e.dtype == "F32") {
        if (std::fread(out.data(), 4u, elems, fp) != elems) {
            if (err) *err = "short F32 read for tensor: " + key;
            return false;
        }
    } else {
        std::vector<uint16_t> raw(elems);
        if (std::fread(raw.data(), 2u, elems, fp) != elems) {
            if (err) *err = "short BF16 read for tensor: " + key;
            return false;
        }
        for (size_t i = 0; i < elems; ++i) out[i] = bf16_to_f32(raw[i]);
    }
    for (size_t i = 0; i < elems; ++i) {
        if (!std::isfinite(out[i])) {
            if (err) *err = "non-finite value detected in tensor: " + key;
            return false;
        }
    }
    return true;
}

inline void prefold_pass_m2(V4MicroBankHost& w) {
    // _build_pass_conditioning_k_free(pass_idx=2, is_micro=True)
    const float rf = 2.0f;
    const float f_raw[kCondRawDim] = {
        1.0f / (rf + 1.0f),
        std::log(rf + 1.0f) / std::log(17.0f),
        std::sin(rf * 0.7853981633974483f),
        std::cos(rf * 0.7853981633974483f),
        1.0f
    };
    float mid[kCondMidDim];
    for (int i = 0; i < kCondMidDim; ++i) {
        float acc = w.c_mlp0_b[static_cast<size_t>(i)];
        const float* row = w.c_mlp0_w.data() + static_cast<size_t>(i) * kCondRawDim;
        for (int k = 0; k < kCondRawDim; ++k) acc += row[k] * f_raw[k];
        mid[i] = silu_f32(acc);
    }
    float c_base[kCondDim];
    for (int i = 0; i < kCondDim; ++i) {
        float acc = w.c_mlp2_b[static_cast<size_t>(i)];
        const float* row = w.c_mlp2_w.data() + static_cast<size_t>(i) * kCondMidDim;
        for (int k = 0; k < kCondMidDim; ++k) acc += row[k] * mid[k];
        c_base[i] = silu_f32(acc);
    }

    w.film_gamma_m2.resize(static_cast<size_t>(kNumL3Pairs) * kDim);
    w.film_beta_m2.resize(static_cast<size_t>(kNumL3Pairs) * kDim);
    w.erase0_b_folded_m2.resize(static_cast<size_t>(kNumL3Pairs) * kMicroHid);
    w.reentry_down_b_folded_m2.resize(static_cast<size_t>(kNumL3Pairs) * kMicroRank);
    w.tok0_b_folded_m2.resize(static_cast<size_t>(kNumL3Pairs) * kMicroHid);

    // Strip conditioning columns once (row-major [out, in_x + cond]).
    w.erase0_w.resize(static_cast<size_t>(kMicroHid) * kFlatDim);
    for (int i = 0; i < kMicroHid; ++i) {
        std::memcpy(w.erase0_w.data() + static_cast<size_t>(i) * kFlatDim,
                    w.erase0_w_full.data() + static_cast<size_t>(i) * (kFlatDim + kCondDim),
                    static_cast<size_t>(kFlatDim) * sizeof(float));
    }
    w.reentry_down_w.resize(static_cast<size_t>(kMicroRank) * kFlatDim);
    for (int i = 0; i < kMicroRank; ++i) {
        std::memcpy(w.reentry_down_w.data() + static_cast<size_t>(i) * kFlatDim,
                    w.reentry_down_w_full.data() + static_cast<size_t>(i) * (kFlatDim + kCondDim),
                    static_cast<size_t>(kFlatDim) * sizeof(float));
    }
    w.tok0_w.resize(static_cast<size_t>(kMicroHid) * (2 * kFlatDim));
    for (int i = 0; i < kMicroHid; ++i) {
        std::memcpy(w.tok0_w.data() + static_cast<size_t>(i) * (2 * kFlatDim),
                    w.tok0_w_full.data() + static_cast<size_t>(i) * (2 * kFlatDim + kCondDim),
                    static_cast<size_t>(2 * kFlatDim) * sizeof(float));
    }

    w.g_tanh = std::tanh(w.loop_gate);
    w.abs_g_tanh = std::fabs(w.g_tanh);
    const float base_eta = std::min(1.0f, 2.0f / (rf + 1.0f)); // two_stage_eta=false, pass_r=2 -> 2/3

    for (int slot = 0; slot < kNumL3Pairs; ++slot) {
        float* c = w.cond_m2.data() + static_cast<size_t>(slot) * kCondDim;
        const float* pe = w.pair_emb.data() + static_cast<size_t>(slot) * kCondDim;
        for (int k = 0; k < kCondDim; ++k) c[k] = c_base[k] + pe[k];

        // film_proj(c).chunk(2, dim=-1) -> gamma[3072], beta[3072]
        float* gm = w.film_gamma_m2.data() + static_cast<size_t>(slot) * kDim;
        float* bt = w.film_beta_m2.data() + static_cast<size_t>(slot) * kDim;
        for (int d = 0; d < kDim; ++d) {
            float ag = w.film_b[static_cast<size_t>(d)];
            const float* rg = w.film_w.data() + static_cast<size_t>(d) * kCondDim;
            float ab = w.film_b[static_cast<size_t>(kDim + d)];
            const float* rb = w.film_w.data() + static_cast<size_t>(kDim + d) * kCondDim;
            for (int k = 0; k < kCondDim; ++k) {
                ag += rg[k] * c[k];
                ab += rb[k] * c[k];
            }
            gm[d] = ag;
            bt[d] = ab;
        }

        // eta_j = clamp((2/3) * 2 * sigmoid(eta_head(c)), 0, 1)
        float ea = w.eta_b[0];
        for (int k = 0; k < kCondDim; ++k) ea += w.eta_w[static_cast<size_t>(k)] * c[k];
        w.eta_m2[static_cast<size_t>(slot)] = std::clamp(base_eta * 2.0f * sigmoid_f32(ea), 0.0f, 1.0f);

        // Fold cond slice into per-slot biases
        float* eb = w.erase0_b_folded_m2.data() + static_cast<size_t>(slot) * kMicroHid;
        for (int i = 0; i < kMicroHid; ++i) {
            float acc = w.erase0_b_raw[static_cast<size_t>(i)];
            const float* wc = w.erase0_w_full.data() + static_cast<size_t>(i) * (kFlatDim + kCondDim) + kFlatDim;
            for (int k = 0; k < kCondDim; ++k) acc += wc[k] * c[k];
            eb[i] = acc;
        }
        float* rb = w.reentry_down_b_folded_m2.data() + static_cast<size_t>(slot) * kMicroRank;
        for (int i = 0; i < kMicroRank; ++i) {
            float acc = 0.0f;
            const float* wc = w.reentry_down_w_full.data() + static_cast<size_t>(i) * (kFlatDim + kCondDim) + kFlatDim;
            for (int k = 0; k < kCondDim; ++k) acc += wc[k] * c[k];
            rb[i] = acc;
        }
        float* tb = w.tok0_b_folded_m2.data() + static_cast<size_t>(slot) * kMicroHid;
        for (int i = 0; i < kMicroHid; ++i) {
            float acc = w.tok0_b_raw[static_cast<size_t>(i)];
            const float* wc = w.tok0_w_full.data() + static_cast<size_t>(i) * (2 * kFlatDim + kCondDim) + (2 * kFlatDim);
            for (int k = 0; k < kCondDim; ++k) acc += wc[k] * c[k];
            tb[i] = acc;
        }
    }
}

inline void rms_norm_streams_cpu(const float* x, float* out) noexcept {
    for (int s = 0; s < kNumStreams; ++s) {
        const float* xs = x + static_cast<size_t>(s) * kDim;
        float* os = out + static_cast<size_t>(s) * kDim;
        double sq = 0.0;
        for (int d = 0; d < kDim; ++d) sq += double(xs[d]) * double(xs[d]);
        const float inv = 1.0f / std::sqrt(static_cast<float>(sq / double(kDim)) + kRmsEps);
        for (int d = 0; d < kDim; ++d) os[d] = xs[d] * inv;
    }
}

inline void clip_rld_streams_cpu(float* delta, const float* ref) noexcept {
    for (int s = 0; s < kNumStreams; ++s) {
        float* ds = delta + static_cast<size_t>(s) * kDim;
        const float* rs = ref + static_cast<size_t>(s) * kDim;
        double dsq = 0.0, rsq = 0.0;
        for (int d = 0; d < kDim; ++d) {
            dsq += double(ds[d]) * double(ds[d]);
            rsq += double(rs[d]) * double(rs[d]);
        }
        const float d_norm = std::max(std::sqrt(static_cast<float>(dsq)), kRmsEps);
        const float r_norm = std::max(std::sqrt(static_cast<float>(rsq)), kRmsEps);
        const float scale = std::min(1.0f, (kRldMax * r_norm) / d_norm);
        for (int d = 0; d < kDim; ++d) ds[d] *= scale;
    }
}

} // namespace detail

inline bool load_v4_bank_micro_safetensors(
    const std::string& path,
    V4MicroBankHost& out,
    std::string* err = nullptr)
{
    out = V4MicroBankHost{};
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) {
        if (err) *err = "failed to open V4 adapter: " + path;
        return false;
    }
    struct FileGuard {
        std::FILE* f = nullptr;
        ~FileGuard() noexcept { if (f) std::fclose(f); }
    } guard{fp};

    if (std::fseek(fp, 0, SEEK_END) != 0) {
        if (err) *err = "fseek failed on V4 adapter";
        return false;
    }
    const long fsize_l = std::ftell(fp);
    if (fsize_l < 8L) {
        if (err) *err = "V4 adapter file too small";
        return false;
    }
    const uint64_t file_bytes = static_cast<uint64_t>(fsize_l);
    if (std::fseek(fp, 0, SEEK_SET) != 0) {
        if (err) *err = "fseek(0) failed on V4 adapter";
        return false;
    }

    // Compute exact file SHA-256 once at load.
    {
        detail::Sha256 sha;
        std::vector<uint8_t> chunk(1u << 20);
        size_t nr = 0;
        while ((nr = std::fread(chunk.data(), 1u, chunk.size(), fp)) > 0) {
            sha.update(chunk.data(), nr);
        }
        out.meta.adapter_sha256 = sha.final_hex();
        if (std::fseek(fp, 0, SEEK_SET) != 0) {
            if (err) *err = "fseek(0) after SHA-256 failed";
            return false;
        }
    }

    uint8_t len_le[8]{};
    if (std::fread(len_le, 1u, 8u, fp) != 8u) {
        if (err) *err = "failed to read safetensors header length";
        return false;
    }
    uint64_t hdr_len = 0;
    for (int i = 0; i < 8; ++i) hdr_len |= uint64_t(len_le[i]) << (8 * i);
    constexpr uint64_t kMaxHeaderBytes = 16ULL << 20;
    if (hdr_len == 0u || hdr_len > kMaxHeaderBytes || 8u + hdr_len > file_bytes) {
        if (err) *err = "invalid safetensors header length";
        return false;
    }
    std::string hdr_json(static_cast<size_t>(hdr_len), '\0');
    if (std::fread(hdr_json.data(), 1u, hdr_json.size(), fp) != hdr_json.size()) {
        if (err) *err = "failed to read safetensors header JSON";
        return false;
    }

    std::unordered_map<std::string, detail::TensorEntry> tensors;
    std::unordered_map<std::string, std::string> meta_kv;
    if (!detail::parse_safetensors_header(hdr_json, tensors, meta_kv, err)) {
        return false;
    }

    auto get_meta = [&](const char* k) -> std::string {
        const auto it = meta_kv.find(k);
        return (it != meta_kv.end()) ? it->second : std::string{};
    };
    out.meta.schema_version = get_meta("schema_version");
    out.meta.source_dtype   = get_meta("dtype");
    out.meta.arm            = get_meta("arm");
    out.meta.seed           = get_meta("seed");
    out.meta.dry_run_cpu    = get_meta("dry_run_cpu");
    if (out.meta.schema_version != "trueloop_v4_nested_v1") {
        if (err) *err = "unexpected schema_version: '" + out.meta.schema_version + "'";
        return false;
    }
    if (out.meta.source_dtype != "float32" && out.meta.source_dtype != "bfloat16") {
        if (err) *err = "unsupported adapter dtype: '" + out.meta.source_dtype + "' (expected float32 or bfloat16)";
        return false;
    }
    const std::string dim_s = get_meta("dim");
    out.meta.dim = dim_s.empty() ? 0 : std::atoi(dim_s.c_str());
    if (out.meta.dim != kDim) {
        if (err) *err = "adapter dim mismatch: got " + std::to_string(out.meta.dim) + ", expected 3072";
        return false;
    }
    const std::string pc_s = get_meta("param_count");
    out.meta.param_count = pc_s.empty() ? 0ULL : static_cast<uint64_t>(std::strtoull(pc_s.c_str(), nullptr, 10));

    // Parse config_json dynamically (reads max_k_micro, max_k_macro, span, kv_policy, mode, run_all_pairs_in_p1).
    const std::string cfg_json = get_meta("config_json");
    if (!cfg_json.empty()) {
        std::unordered_map<std::string, std::string> ckv;
        if (!detail::parse_flat_json_object(cfg_json, ckv, err)) {
            return false;
        }
        auto get_c = [&](const char* k) -> std::string {
            const auto it = ckv.find(k);
            return (it != ckv.end()) ? it->second : std::string{};
        };
        if (const std::string s = get_c("mode"); !s.empty()) out.meta.mode = s;
        if (const std::string s = get_c("span"); !s.empty()) out.meta.span = s;
        if (const std::string s = get_c("kv_policy"); !s.empty()) out.meta.kv_policy = s;
        if (const std::string s = get_c("max_k_micro"); !s.empty()) out.meta.max_k_micro = std::atoi(s.c_str());
        if (const std::string s = get_c("max_k_macro"); !s.empty()) out.meta.max_k_macro = std::atoi(s.c_str());
        if (const std::string s = get_c("run_all_pairs_in_p1"); !s.empty()) {
            out.meta.run_all_pairs_in_p1 = (s == "true" || s == "1");
        }
    }
    if (out.meta.span.empty()) out.meta.span = "full36";
    if (out.meta.kv_policy.empty()) out.meta.kv_policy = "per_loop";
    if (out.meta.max_k_micro < 1) {
        if (err) *err = "invalid max_k_micro in adapter config_json";
        return false;
    }

    const uint64_t data_base = 8u + hdr_len;
    const uint64_t payload_bytes = file_bytes - data_base;
    const std::string p = "adapter.bank_micro.";
    std::vector<float> tmp1;

    auto req = [&](const char* name, std::vector<uint64_t> shape, std::vector<float>& dst) -> bool {
        return detail::read_tensor_f32(fp, data_base, payload_bytes, tensors, p + name, shape, dst, err);
    };

    if (!req("loop_gate", {1}, tmp1)) return false;
    out.loop_gate = tmp1[0];
    if (!req("cross_stream_matrix", {3, 3}, tmp1)) return false;
    std::copy_n(tmp1.data(), 9, out.cross_stream.data());

    if (!req("c_mlp.0.weight", {32, 5}, out.c_mlp0_w)) return false;
    if (!req("c_mlp.0.bias",   {32},    out.c_mlp0_b)) return false;
    if (!req("c_mlp.2.weight", {16, 32}, out.c_mlp2_w)) return false;
    if (!req("c_mlp.2.bias",   {16},    out.c_mlp2_b)) return false;
    if (!req("pair_emb.weight",{8, 16}, out.pair_emb)) return false;
    if (!req("film_proj.weight",{6144, 16}, out.film_w)) return false;
    if (!req("film_proj.bias", {6144},  out.film_b)) return false;
    if (!req("eta_head.weight",{1, 16}, out.eta_w)) return false;
    if (!req("eta_head.bias",  {1},     out.eta_b)) return false;
    if (!req("erase_net.0.weight", {16, 9232}, out.erase0_w_full)) return false;
    if (!req("erase_net.0.bias",   {16},       out.erase0_b_raw)) return false;
    if (!req("erase_net.2.weight", {9216, 16}, out.erase2_w)) return false;
    if (!req("erase_net.2.bias",   {9216},     out.erase2_b)) return false;
    if (!req("reentry_down.weight",{8, 9232},  out.reentry_down_w_full)) return false;
    if (!req("reentry_up.weight",  {9216, 8},  out.reentry_up_w)) return false;
    if (!req("delta_cond_down.weight", {8, 9216}, out.delta_down_w)) return false;
    if (!req("delta_cond_up.weight",   {9216, 8}, out.delta_up_w)) return false;
    if (!req("tok_gate_net.0.weight",  {16, 18448}, out.tok0_w_full)) return false;
    if (!req("tok_gate_net.0.bias",    {16},        out.tok0_b_raw)) return false;
    if (!req("tok_gate_net.2.weight",  {9216, 16},  out.tok2_w)) return false;
    if (!req("tok_gate_net.2.bias",    {9216},      out.tok2_b)) return false;

    detail::prefold_pass_m2(out);
    out.loaded = true;
    return true;
}

// Pure-CPU reference matching trueloop_v4_nested.py:prepare_reentry (m=2, prev_delta=None).
inline void ref_prepare_micro_m2_f32(
    const V4MicroBankHost& w,
    int pair_slot,
    int M,
    const float* s_cur,
    const float* x_anchor,
    float* s_in_out)
{
    if (!w.loaded || pair_slot < 0 || pair_slot >= kNumL3Pairs || M <= 0) return;
    const float* er0_b = w.erase0_b_folded_m2.data() + static_cast<size_t>(pair_slot) * kMicroHid;
    const float* rd_b  = w.reentry_down_b_folded_m2.data() + static_cast<size_t>(pair_slot) * kMicroRank;

    std::vector<float> s_base(kFlatDim), cur_n(kFlatDim), wr(kFlatDim);
    float er_h[kMicroHid], rd_h[kMicroRank];

    for (int m = 0; m < M; ++m) {
        const float* sc = s_cur + static_cast<size_t>(m) * kFlatDim;
        const float* xa = x_anchor + static_cast<size_t>(m) * kFlatDim;
        float* out = s_in_out + static_cast<size_t>(m) * kFlatDim;
        for (int i = 0; i < kFlatDim; ++i) {
            s_base[static_cast<size_t>(i)] = (1.0f - kBetaAnchor) * sc[i] + kBetaAnchor * xa[i];
        }
        detail::rms_norm_streams_cpu(sc, cur_n.data());

        for (int r = 0; r < kMicroHid; ++r) {
            double acc = double(er0_b[r]);
            const float* wr_row = w.erase0_w.data() + static_cast<size_t>(r) * kFlatDim;
            for (int c = 0; c < kFlatDim; ++c) acc += double(wr_row[c]) * double(cur_n[static_cast<size_t>(c)]);
            er_h[r] = detail::silu_f32(static_cast<float>(acc));
        }
        for (int r = 0; r < kMicroRank; ++r) {
            double acc = double(rd_b[r]);
            const float* wr_row = w.reentry_down_w.data() + static_cast<size_t>(r) * kFlatDim;
            for (int c = 0; c < kFlatDim; ++c) acc += double(wr_row[c]) * double(cur_n[static_cast<size_t>(c)]);
            rd_h[r] = detail::silu_f32(static_cast<float>(acc));
        }
        for (int i = 0; i < kFlatDim; ++i) {
            float acc = 0.0f;
            const float* up_row = w.reentry_up_w.data() + static_cast<size_t>(i) * kMicroRank;
            for (int r = 0; r < kMicroRank; ++r) acc += up_row[r] * rd_h[r];
            wr[static_cast<size_t>(i)] = acc;
        }
        detail::clip_rld_streams_cpu(wr.data(), s_base.data());
        for (int i = 0; i < kFlatDim; ++i) {
            float acc = w.erase2_b[static_cast<size_t>(i)];
            const float* e_row = w.erase2_w.data() + static_cast<size_t>(i) * kMicroHid;
            for (int r = 0; r < kMicroHid; ++r) acc += e_row[r] * er_h[r];
            const float beta_e = detail::sigmoid_f32(acc) * w.abs_g_tanh;
            out[i] = (1.0f - beta_e) * s_base[static_cast<size_t>(i)] + w.g_tanh * wr[static_cast<size_t>(i)];
        }
    }
}

// Pure-CPU reference matching trueloop_v4_nested.py:combine_step (m=2, prev_delta=None).
inline void ref_combine_micro_m2_f32(
    const V4MicroBankHost& w,
    int pair_slot,
    int M,
    const float* s_prev,
    const float* s_cand,
    const float* x_anchor,
    float* s_next_out)
{
    if (!w.loaded || pair_slot < 0 || pair_slot >= kNumL3Pairs || M <= 0) return;
    const float* gm   = w.film_gamma_m2.data() + static_cast<size_t>(pair_slot) * kDim;
    const float* bt   = w.film_beta_m2.data() + static_cast<size_t>(pair_slot) * kDim;
    const float* tk0b = w.tok0_b_folded_m2.data() + static_cast<size_t>(pair_slot) * kMicroHid;
    const float step_scale = kAlphaStep * w.eta_m2[static_cast<size_t>(pair_slot)] * w.g_tanh;

    std::vector<float> d_raw(kFlatDim), d_norm(kFlatDim), sp_norm(kFlatDim), xa_norm(kFlatDim), z(kFlatDim);
    float d_h[kMicroRank], t_h[kMicroHid];

    for (int m = 0; m < M; ++m) {
        const float* sp = s_prev + static_cast<size_t>(m) * kFlatDim;
        const float* sc = s_cand + static_cast<size_t>(m) * kFlatDim;
        const float* xa = x_anchor + static_cast<size_t>(m) * kFlatDim;
        float* out = s_next_out + static_cast<size_t>(m) * kFlatDim;

        for (int i = 0; i < kFlatDim; ++i) d_raw[static_cast<size_t>(i)] = sc[i] - sp[i];
        detail::rms_norm_streams_cpu(d_raw.data(), d_norm.data());
        detail::rms_norm_streams_cpu(sp, sp_norm.data());
        detail::rms_norm_streams_cpu(xa, xa_norm.data());

        for (int r = 0; r < kMicroRank; ++r) {
            double acc = 0.0;
            const float* dr_row = w.delta_down_w.data() + static_cast<size_t>(r) * kFlatDim;
            for (int c = 0; c < kFlatDim; ++c) acc += double(dr_row[c]) * double(d_norm[static_cast<size_t>(c)]);
            d_h[r] = detail::silu_f32(static_cast<float>(acc));
        }
        for (int r = 0; r < kMicroHid; ++r) {
            double acc = double(tk0b[r]);
            const float* tr_row = w.tok0_w.data() + static_cast<size_t>(r) * (2 * kFlatDim);
            for (int c = 0; c < kFlatDim; ++c) {
                acc += double(tr_row[c]) * double(sp_norm[static_cast<size_t>(c)]);
                acc += double(tr_row[kFlatDim + c]) * double(xa_norm[static_cast<size_t>(c)]);
            }
            t_h[r] = detail::silu_f32(static_cast<float>(acc));
        }

        for (int s = 0; s < kNumStreams; ++s) {
            for (int d = 0; d < kDim; ++d) {
                const size_t idx = static_cast<size_t>(s) * kDim + static_cast<size_t>(d);
                float h = d_raw[idx];
                for (int k = 0; k < kNumStreams; ++k) {
                    h += w.cross_stream[static_cast<size_t>(s * kNumStreams + k)] *
                         d_raw[static_cast<size_t>(k) * kDim + static_cast<size_t>(d)];
                }
                float du = 0.0f;
                const float* du_row = w.delta_up_w.data() + idx * kMicroRank;
                for (int r = 0; r < kMicroRank; ++r) du += du_row[r] * d_h[r];
                z[idx] = h * (1.0f + gm[d]) + bt[d] * sp_norm[idx] + du + kBetaAnchor * (xa[idx] - sp[idx]);
            }
        }
        detail::clip_rld_streams_cpu(z.data(), sp);

        for (int i = 0; i < kFlatDim; ++i) {
            float ta = w.tok2_b[static_cast<size_t>(i)];
            const float* t2_row = w.tok2_w.data() + static_cast<size_t>(i) * kMicroHid;
            for (int r = 0; r < kMicroHid; ++r) ta += t2_row[r] * t_h[r];
            const float g_tok = detail::sigmoid_f32(ta);
            out[i] = sp[i] + step_scale * g_tok * z[static_cast<size_t>(i)];
        }
    }
}

struct V4MicroBankDevice {
    void* base = nullptr;
    size_t bytes = 0;

    const float* erase0_w = nullptr;
    const float* erase0_b = nullptr;       // [8, 16]
    const float* erase2_w = nullptr;
    const float* erase2_b = nullptr;       // [9216]
    const float* reentry_down_w = nullptr;
    const float* reentry_down_b = nullptr; // [8, 8]
    const float* reentry_up_w = nullptr;
    const float* delta_down_w = nullptr;
    const float* delta_up_w = nullptr;
    const float* tok0_w = nullptr;
    const float* tok0_b = nullptr;         // [8, 16]
    const float* tok2_w = nullptr;
    const float* tok2_b = nullptr;         // [9216]
    const float* film_gamma = nullptr;     // [8, 3072]
    const float* film_beta = nullptr;      // [8, 3072]
    const float* cross_stream = nullptr;   // [9]
    const float* eta = nullptr;            // [8]
    float g_tanh = 0.0f;
    float abs_g_tanh = 0.0f;

    bool loaded() const noexcept { return base != nullptr; }

#if defined(__HIPCC__) || defined(__CUDACC__)
    void release() noexcept {
        if (base != nullptr) {
            (void)cudaFree(base);
            base = nullptr;
        }
        bytes = 0;
        erase0_w = erase0_b = erase2_w = erase2_b = nullptr;
        reentry_down_w = reentry_down_b = reentry_up_w = nullptr;
        delta_down_w = delta_up_w = nullptr;
        tok0_w = tok0_b = tok2_w = tok2_b = nullptr;
        film_gamma = film_beta = cross_stream = eta = nullptr;
        g_tanh = abs_g_tanh = 0.0f;
    }
#endif
};

#if defined(__HIPCC__) || defined(__CUDACC__)

inline bool upload_v4_bank_micro(
    const V4MicroBankHost& h,
    V4MicroBankDevice& d,
    cudaStream_t stream,
    std::string* err = nullptr)
{
    d.release();
    if (!h.loaded) {
        if (err) *err = "V4MicroBankHost is not loaded";
        return false;
    }
    auto al = [](size_t n) noexcept -> size_t { return (n + 255ULL) & ~255ULL; };
    size_t off = 0;
    auto take = [&](size_t elems) -> size_t {
        const size_t cur = off;
        off += al(elems * sizeof(float));
        return cur;
    };

    const size_t o_er0_w = take(h.erase0_w.size());
    const size_t o_er0_b = take(h.erase0_b_folded_m2.size());
    const size_t o_er2_w = take(h.erase2_w.size());
    const size_t o_er2_b = take(h.erase2_b.size());
    const size_t o_rd_w  = take(h.reentry_down_w.size());
    const size_t o_rd_b  = take(h.reentry_down_b_folded_m2.size());
    const size_t o_ru_w  = take(h.reentry_up_w.size());
    const size_t o_dd_w  = take(h.delta_down_w.size());
    const size_t o_du_w  = take(h.delta_up_w.size());
    const size_t o_t0_w  = take(h.tok0_w.size());
    const size_t o_t0_b  = take(h.tok0_b_folded_m2.size());
    const size_t o_t2_w  = take(h.tok2_w.size());
    const size_t o_t2_b  = take(h.tok2_b.size());
    const size_t o_fg    = take(h.film_gamma_m2.size());
    const size_t o_fb    = take(h.film_beta_m2.size());
    const size_t o_cs    = take(h.cross_stream.size());
    const size_t o_eta   = take(h.eta_m2.size());

    std::vector<uint8_t> staging(off, 0u);
    auto put = [&](size_t dst_off, const float* src, size_t elems) {
        std::memcpy(staging.data() + dst_off, src, elems * sizeof(float));
    };
    put(o_er0_w, h.erase0_w.data(), h.erase0_w.size());
    put(o_er0_b, h.erase0_b_folded_m2.data(), h.erase0_b_folded_m2.size());
    put(o_er2_w, h.erase2_w.data(), h.erase2_w.size());
    put(o_er2_b, h.erase2_b.data(), h.erase2_b.size());
    put(o_rd_w,  h.reentry_down_w.data(), h.reentry_down_w.size());
    put(o_rd_b,  h.reentry_down_b_folded_m2.data(), h.reentry_down_b_folded_m2.size());
    put(o_ru_w,  h.reentry_up_w.data(), h.reentry_up_w.size());
    put(o_dd_w,  h.delta_down_w.data(), h.delta_down_w.size());
    put(o_du_w,  h.delta_up_w.data(), h.delta_up_w.size());
    put(o_t0_w,  h.tok0_w.data(), h.tok0_w.size());
    put(o_t0_b,  h.tok0_b_folded_m2.data(), h.tok0_b_folded_m2.size());
    put(o_t2_w,  h.tok2_w.data(), h.tok2_w.size());
    put(o_t2_b,  h.tok2_b.data(), h.tok2_b.size());
    put(o_fg,    h.film_gamma_m2.data(), h.film_gamma_m2.size());
    put(o_fb,    h.film_beta_m2.data(), h.film_beta_m2.size());
    put(o_cs,    h.cross_stream.data(), h.cross_stream.size());
    put(o_eta,   h.eta_m2.data(), h.eta_m2.size());

    void* dev = nullptr;
    if (cudaMalloc(&dev, off) != cudaSuccess || dev == nullptr) {
        if (err) *err = "cudaMalloc failed for V4MicroBankDevice";
        return false;
    }
    if (cudaMemcpyAsync(dev, staging.data(), off, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
        (void)cudaFree(dev);
        if (err) *err = "cudaMemcpy failed for V4MicroBankDevice";
        return false;
    }
    uint8_t* b = static_cast<uint8_t*>(dev);
    auto ptr = [&](size_t ofs) noexcept -> const float* { return reinterpret_cast<const float*>(b + ofs); };
    d.base           = dev;
    d.bytes          = off;
    d.erase0_w       = ptr(o_er0_w);
    d.erase0_b       = ptr(o_er0_b);
    d.erase2_w       = ptr(o_er2_w);
    d.erase2_b       = ptr(o_er2_b);
    d.reentry_down_w = ptr(o_rd_w);
    d.reentry_down_b = ptr(o_rd_b);
    d.reentry_up_w   = ptr(o_ru_w);
    d.delta_down_w   = ptr(o_dd_w);
    d.delta_up_w     = ptr(o_du_w);
    d.tok0_w         = ptr(o_t0_w);
    d.tok0_b         = ptr(o_t0_b);
    d.tok2_w         = ptr(o_t2_w);
    d.tok2_b         = ptr(o_t2_b);
    d.film_gamma     = ptr(o_fg);
    d.film_beta      = ptr(o_fb);
    d.cross_stream   = ptr(o_cs);
    d.eta            = ptr(o_eta);
    d.g_tanh         = h.g_tanh;
    d.abs_g_tanh     = h.abs_g_tanh;
    return true;
}

namespace dev_detail {

__device__ __forceinline__ float d_silu(float x) noexcept {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float d_sigmoid(float x) noexcept {
    if (x >= 0.0f) return 1.0f / (1.0f + __expf(-x));
    const float z = __expf(x);
    return z / (1.0f + z);
}

__device__ __forceinline__ float d_block_sum_f32(float v, float* s_red) noexcept {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
#if defined(__HIP_PLATFORM_AMD__)
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off, 32);
#else
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
#endif
    if (lane == 0) s_red[warp] = v;
    __syncthreads();
    float sum = 0.0f;
    const int nwarps = static_cast<int>(blockDim.x) >> 5;
    if (warp == 0) {
        sum = (lane < nwarps) ? s_red[lane] : 0.0f;
#if defined(__HIP_PLATFORM_AMD__)
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_down(sum, off, 32);
#else
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
#endif
        if (lane == 0) s_red[0] = sum;
    }
    __syncthreads();
    return s_red[0];
}

// K1 Stage 1: computes per-token hidden activations er_h[16] and rd_h[8] into d_h[M, 24].
static __global__ void v4_micro_reentry_s1_kernel(
    const float* __restrict__ s_cur,
    const float* __restrict__ erase0_w,
    const float* __restrict__ erase0_b,
    const float* __restrict__ reentry_down_w,
    const float* __restrict__ reentry_down_b,
    int pair_slot,
    float* __restrict__ d_h)
{
    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const float* sc = s_cur + static_cast<size_t>(m) * kFlatDim;
    float* h_out = d_h + static_cast<size_t>(m) * (kMicroHid + kMicroRank);

    __shared__ float s_red[8];
    __shared__ float s_inv[kNumStreams];

    for (int s = 0; s < kNumStreams; ++s) {
        const float* xs = sc + static_cast<size_t>(s) * kDim;
        float sq = 0.0f;
        for (int d = tid; d < kDim; d += static_cast<int>(blockDim.x)) {
            const float v = xs[d];
            sq += v * v;
        }
        const float tot = d_block_sum_f32(sq, s_red);
        if (tid == 0) s_inv[s] = rsqrtf(tot / float(kDim) + kRmsEps);
    }
    __syncthreads();

    float er_acc[kMicroHid];
    float rd_acc[kMicroRank];
    for (int r = 0; r < kMicroHid; ++r) er_acc[r] = 0.0f;
    for (int r = 0; r < kMicroRank; ++r) rd_acc[r] = 0.0f;

    for (int s = 0; s < kNumStreams; ++s) {
        const float inv = s_inv[s];
        const float* xs = sc + static_cast<size_t>(s) * kDim;
        const int base = s * kDim;
        for (int d = tid; d < kDim; d += static_cast<int>(blockDim.x)) {
            const float xn = xs[d] * inv;
            const int c = base + d;
            for (int r = 0; r < kMicroHid; ++r) {
                er_acc[r] += erase0_w[static_cast<size_t>(r) * kFlatDim + c] * xn;
            }
            for (int r = 0; r < kMicroRank; ++r) {
                rd_acc[r] += reentry_down_w[static_cast<size_t>(r) * kFlatDim + c] * xn;
            }
        }
    }

    const float* eb = erase0_b + static_cast<size_t>(pair_slot) * kMicroHid;
    const float* rb = reentry_down_b + static_cast<size_t>(pair_slot) * kMicroRank;
    for (int r = 0; r < kMicroHid; ++r) {
        const float sum = d_block_sum_f32(er_acc[r], s_red);
        if (tid == 0) h_out[r] = d_silu(sum + eb[r]);
    }
    for (int r = 0; r < kMicroRank; ++r) {
        const float sum = d_block_sum_f32(rd_acc[r], s_red);
        if (tid == 0) h_out[kMicroHid + r] = d_silu(sum + rb[r]);
    }
}

// K1 Stage 2: computes wr, per-stream clip_rld(wr, s_base), erase gate, and writes s_in_out.
static __global__ void v4_micro_reentry_s2_kernel(
    const float* __restrict__ s_cur,
    const float* __restrict__ x_anchor,
    const float* __restrict__ d_h,
    const float* __restrict__ reentry_up_w,
    const float* __restrict__ erase2_w,
    const float* __restrict__ erase2_b,
    float g_tanh,
    float abs_g_tanh,
    float* __restrict__ s_in_out)
{
    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const float* sc = s_cur + static_cast<size_t>(m) * kFlatDim;
    const float* xa = x_anchor + static_cast<size_t>(m) * kFlatDim;
    float* out = s_in_out + static_cast<size_t>(m) * kFlatDim;

    __shared__ float s_er[kMicroHid];
    __shared__ float s_rd[kMicroRank];
    __shared__ float s_red[8];
    const float* h_in = d_h + static_cast<size_t>(m) * (kMicroHid + kMicroRank);
    if (tid < kMicroHid) s_er[tid] = h_in[tid];
    if (tid < kMicroRank) s_rd[tid] = h_in[kMicroHid + tid];
    __syncthreads();

    for (int s = 0; s < kNumStreams; ++s) {
        const int base = s * kDim;
        float b_sq = 0.0f;
        float w_sq = 0.0f;
        for (int d = tid; d < kDim; d += static_cast<int>(blockDim.x)) {
            const int idx = base + d;
            const float sb = (1.0f - kBetaAnchor) * sc[idx] + kBetaAnchor * xa[idx];
            float wr = 0.0f;
            const float* ru_row = reentry_up_w + static_cast<size_t>(idx) * kMicroRank;
            for (int r = 0; r < kMicroRank; ++r) wr += ru_row[r] * s_rd[r];
            b_sq += sb * sb;
            w_sq += wr * wr;
        }
        const float b_norm = fmaxf(sqrtf(d_block_sum_f32(b_sq, s_red)), kRmsEps);
        const float w_norm = fmaxf(sqrtf(d_block_sum_f32(w_sq, s_red)), kRmsEps);
        const float c_scale = fminf(1.0f, (kRldMax * b_norm) / w_norm) * g_tanh;

        for (int d = tid; d < kDim; d += static_cast<int>(blockDim.x)) {
            const int idx = base + d;
            const float sb = (1.0f - kBetaAnchor) * sc[idx] + kBetaAnchor * xa[idx];
            float wr = 0.0f;
            const float* ru_row = reentry_up_w + static_cast<size_t>(idx) * kMicroRank;
            for (int r = 0; r < kMicroRank; ++r) wr += ru_row[r] * s_rd[r];
            float ea = erase2_b[idx];
            const float* e2_row = erase2_w + static_cast<size_t>(idx) * kMicroHid;
            for (int r = 0; r < kMicroHid; ++r) ea += e2_row[r] * s_er[r];
            const float beta_e = d_sigmoid(ea) * abs_g_tanh;
            out[idx] = (1.0f - beta_e) * sb + wr * c_scale;
        }
    }
}

// K2 Stage 1: computes per-token hidden activations d_h[8] and t_h[16] into d_h_buf[M, 24].
static __global__ void v4_micro_combine_s1_kernel(
    const float* __restrict__ s_prev,
    const float* __restrict__ s_cand,
    const float* __restrict__ x_anchor,
    const float* __restrict__ delta_down_w,
    const float* __restrict__ tok0_w,
    const float* __restrict__ tok0_b,
    int pair_slot,
    float* __restrict__ d_h_buf)
{
    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const float* sp = s_prev + static_cast<size_t>(m) * kFlatDim;
    const float* sc = s_cand + static_cast<size_t>(m) * kFlatDim;
    const float* xa = x_anchor + static_cast<size_t>(m) * kFlatDim;
    float* h_out = d_h_buf + static_cast<size_t>(m) * (kMicroRank + kMicroHid);

    __shared__ float s_red[8];
    __shared__ float s_inv_d[kNumStreams];
    __shared__ float s_inv_p[kNumStreams];
    __shared__ float s_inv_a[kNumStreams];

    for (int s = 0; s < kNumStreams; ++s) {
        const int base = s * kDim;
        float sd = 0.0f, spq = 0.0f, sa = 0.0f;
        for (int d = tid; d < kDim; d += static_cast<int>(blockDim.x)) {
            const int idx = base + d;
            const float dv = sc[idx] - sp[idx];
            const float pv = sp[idx];
            const float av = xa[idx];
            sd += dv * dv;
            spq += pv * pv;
            sa += av * av;
        }
        const float td = d_block_sum_f32(sd, s_red);
        const float tp = d_block_sum_f32(spq, s_red);
        const float ta = d_block_sum_f32(sa, s_red);
        if (tid == 0) {
            s_inv_d[s] = rsqrtf(td / float(kDim) + kRmsEps);
            s_inv_p[s] = rsqrtf(tp / float(kDim) + kRmsEps);
            s_inv_a[s] = rsqrtf(ta / float(kDim) + kRmsEps);
        }
    }
    __syncthreads();

    float d_acc[kMicroRank];
    float t_acc[kMicroHid];
    for (int r = 0; r < kMicroRank; ++r) d_acc[r] = 0.0f;
    for (int r = 0; r < kMicroHid; ++r) t_acc[r] = 0.0f;

    for (int s = 0; s < kNumStreams; ++s) {
        const int base = s * kDim;
        const float id = s_inv_d[s];
        const float ip = s_inv_p[s];
        const float ia = s_inv_a[s];
        for (int d = tid; d < kDim; d += static_cast<int>(blockDim.x)) {
            const int idx = base + d;
            const float dn = (sc[idx] - sp[idx]) * id;
            const float pn = sp[idx] * ip;
            const float an = xa[idx] * ia;
            for (int r = 0; r < kMicroRank; ++r) {
                d_acc[r] += delta_down_w[static_cast<size_t>(r) * kFlatDim + idx] * dn;
            }
            for (int r = 0; r < kMicroHid; ++r) {
                const float* row = tok0_w + static_cast<size_t>(r) * (2 * kFlatDim);
                t_acc[r] += row[idx] * pn + row[kFlatDim + idx] * an;
            }
        }
    }

    const float* tb = tok0_b + static_cast<size_t>(pair_slot) * kMicroHid;
    for (int r = 0; r < kMicroRank; ++r) {
        const float sum = d_block_sum_f32(d_acc[r], s_red);
        if (tid == 0) h_out[r] = d_silu(sum);
    }
    for (int r = 0; r < kMicroHid; ++r) {
        const float sum = d_block_sum_f32(t_acc[r], s_red);
        if (tid == 0) h_out[kMicroRank + r] = d_silu(sum + tb[r]);
    }
}

// K2 Stage 2: builds Z[3, 3072] into out (safe even when out == s_cand!), clips per stream, and commits.
static __global__ void v4_micro_combine_s2_kernel(
    const float* __restrict__ s_prev,
    const float* __restrict__ s_cand,
    const float* __restrict__ x_anchor,
    const float* __restrict__ d_h_buf,
    const float* __restrict__ cross_stream,
    const float* __restrict__ film_gamma,
    const float* __restrict__ film_beta,
    const float* __restrict__ delta_up_w,
    const float* __restrict__ tok2_w,
    const float* __restrict__ tok2_b,
    const float* __restrict__ eta,
    float g_tanh,
    int pair_slot,
    float* __restrict__ s_out)
{
    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const float* sp = s_prev + static_cast<size_t>(m) * kFlatDim;
    const float* sc = s_cand + static_cast<size_t>(m) * kFlatDim;
    const float* xa = x_anchor + static_cast<size_t>(m) * kFlatDim;
    float* out = s_out + static_cast<size_t>(m) * kFlatDim;

    __shared__ float s_dh[kMicroRank];
    __shared__ float s_th[kMicroHid];
    __shared__ float s_cs[kNumStreams * kNumStreams];
    __shared__ float s_red[8];
    __shared__ float s_p_inv[kNumStreams];
    __shared__ float s_p_norm[kNumStreams];
    __shared__ float s_z_norm[kNumStreams];

    const float* h_in = d_h_buf + static_cast<size_t>(m) * (kMicroRank + kMicroHid);
    if (tid < kMicroRank) s_dh[tid] = h_in[tid];
    if (tid < kMicroHid) s_th[tid] = h_in[kMicroRank + tid];
    if (tid < kNumStreams * kNumStreams) s_cs[tid] = cross_stream[tid];
    __syncthreads();

    for (int s = 0; s < kNumStreams; ++s) {
        const int base = s * kDim;
        float psq = 0.0f;
        for (int d = tid; d < kDim; d += static_cast<int>(blockDim.x)) {
            const float pv = sp[base + d];
            psq += pv * pv;
        }
        const float tot = d_block_sum_f32(psq, s_red);
        if (tid == 0) {
            s_p_inv[s] = rsqrtf(tot / float(kDim) + kRmsEps);
            s_p_norm[s] = fmaxf(sqrtf(tot), kRmsEps);
        }
    }
    __syncthreads();

    const float* gm = film_gamma + static_cast<size_t>(pair_slot) * kDim;
    const float* bt = film_beta + static_cast<size_t>(pair_slot) * kDim;
    float zsq[kNumStreams] = {0.0f, 0.0f, 0.0f};

    // Pass 1: read all 3 streams of (s_cand - s_prev) at column d before overwriting out[s, d]
    // so aliasing s_out == s_cand is completely race-free.
    for (int d = tid; d < kDim; d += static_cast<int>(blockDim.x)) {
        const float d0 = sc[d] - sp[d];
        const float d1 = sc[kDim + d] - sp[kDim + d];
        const float d2 = sc[2 * kDim + d] - sp[2 * kDim + d];
        const float dr[3] = {d0, d1, d2};
        const float gmd = 1.0f + gm[d];
        const float btd = bt[d];
        for (int s = 0; s < kNumStreams; ++s) {
            const int idx = s * kDim + d;
            const float h = dr[s] +
                s_cs[s * 3 + 0] * dr[0] +
                s_cs[s * 3 + 1] * dr[1] +
                s_cs[s * 3 + 2] * dr[2];
            float du = 0.0f;
            const float* du_row = delta_up_w + static_cast<size_t>(idx) * kMicroRank;
            for (int r = 0; r < kMicroRank; ++r) du += du_row[r] * s_dh[r];
            const float pv = sp[idx];
            const float zv = h * gmd + btd * (pv * s_p_inv[s]) + du + kBetaAnchor * (xa[idx] - pv);
            out[idx] = zv;
            zsq[s] += zv * zv;
        }
    }
    for (int s = 0; s < kNumStreams; ++s) {
        const float ztot = d_block_sum_f32(zsq[s], s_red);
        if (tid == 0) s_z_norm[s] = fmaxf(sqrtf(ztot), kRmsEps);
    }
    __syncthreads();

    const float step_scale = kAlphaStep * eta[pair_slot] * g_tanh;
    for (int s = 0; s < kNumStreams; ++s) {
        const float c_scale = fminf(1.0f, (kRldMax * s_p_norm[s]) / s_z_norm[s]) * step_scale;
        const int base = s * kDim;
        for (int d = tid; d < kDim; d += static_cast<int>(blockDim.x)) {
            const int idx = base + d;
            const float zv = out[idx];
            float ta = tok2_b[idx];
            const float* t2_row = tok2_w + static_cast<size_t>(idx) * kMicroHid;
            for (int r = 0; r < kMicroHid; ++r) ta += t2_row[r] * s_th[r];
            const float g_tok = d_sigmoid(ta);
            out[idx] = sp[idx] + c_scale * g_tok * zv;
        }
    }
}

} // namespace dev_detail

// d_scratch_tmp must hold at least M * 24 floats (96 B / token).
inline void launch_v4_micro_reentry_f32(
    const V4MicroBankDevice& w,
    int pair_slot,
    int M,
    const float* d_s_cur,
    const float* d_x_anchor,
    float* d_s_in_out,
    float* d_scratch_tmp,
    cudaStream_t stream)
{
    if (!w.loaded() || pair_slot < 0 || pair_slot >= kNumL3Pairs || M <= 0) return;
    dev_detail::v4_micro_reentry_s1_kernel<<<static_cast<unsigned>(M), 256, 0, stream>>>(
        d_s_cur, w.erase0_w, w.erase0_b, w.reentry_down_w, w.reentry_down_b, pair_slot, d_scratch_tmp);
    dev_detail::v4_micro_reentry_s2_kernel<<<static_cast<unsigned>(M), 256, 0, stream>>>(
        d_s_cur, d_x_anchor, d_scratch_tmp, w.reentry_up_w, w.erase2_w, w.erase2_b,
        w.g_tanh, w.abs_g_tanh, d_s_in_out);
}

// d_scratch_tmp must hold at least M * 24 floats (96 B / token).
// Safe when d_s_out == d_s_cand.
inline void launch_v4_micro_combine_f32(
    const V4MicroBankDevice& w,
    int pair_slot,
    int M,
    const float* d_s_prev,
    const float* d_s_cand,
    const float* d_x_anchor,
    float* d_s_out,
    float* d_scratch_tmp,
    cudaStream_t stream)
{
    if (!w.loaded() || pair_slot < 0 || pair_slot >= kNumL3Pairs || M <= 0) return;
    dev_detail::v4_micro_combine_s1_kernel<<<static_cast<unsigned>(M), 256, 0, stream>>>(
        d_s_prev, d_s_cand, d_x_anchor, w.delta_down_w, w.tok0_w, w.tok0_b, pair_slot, d_scratch_tmp);
    dev_detail::v4_micro_combine_s2_kernel<<<static_cast<unsigned>(M), 256, 0, stream>>>(
        d_s_prev, d_s_cand, d_x_anchor, d_scratch_tmp, w.cross_stream,
        w.film_gamma, w.film_beta, w.delta_up_w, w.tok2_w, w.tok2_b, w.eta,
        w.g_tanh, pair_slot, d_s_out);
}

#endif // __HIPCC__ || __CUDACC__

} // namespace hf::nemochonk::v4_nested
