#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#if defined(__HIPCC__) || defined(__CUDACC__) || defined(NEFON_USE_HIP)
#include <cuda_runtime.h>
#endif

namespace hf::nemochonk::v4_leapstep {

inline constexpr const char* kLeapStepSchemaVersion = "leapstep_v4_ridge_v1";
inline constexpr int kLeapStepDim = 3072;
inline constexpr int kLeapStepMaxVerifyM = 16;
inline constexpr size_t kMaxSafetensorsHeaderBytes = 16ULL * 1024ULL * 1024ULL;
inline constexpr size_t kMaxSafetensorsFileBytes = 256ULL * 1024ULL * 1024ULL;

enum class LeapStepRank : uint8_t {
    Invalid = 0,
    R128    = 1,
    R256    = 2,
    Full    = 3,
};

constexpr LeapStepRank parse_leapstep_rank(std::string_view s) noexcept {
    if (s == "r128") return LeapStepRank::R128;
    if (s == "r256") return LeapStepRank::R256;
    if (s == "full") return LeapStepRank::Full;
    return LeapStepRank::Invalid;
}

constexpr const char* leapstep_rank_name(LeapStepRank r) noexcept {
    switch (r) {
        case LeapStepRank::R128: return "r128";
        case LeapStepRank::R256: return "r256";
        case LeapStepRank::Full: return "full";
        default:                 return "invalid";
    }
}

constexpr int leapstep_rank_dim(LeapStepRank r) noexcept {
    switch (r) {
        case LeapStepRank::R128: return 128;
        case LeapStepRank::R256: return 256;
        case LeapStepRank::Full: return 0;
        default:                 return -1;
    }
}

constexpr size_t leapstep_expected_payload_bytes(LeapStepRank r, int dim = kLeapStepDim) noexcept {
    const size_t d = (dim > 0) ? static_cast<size_t>(dim) : 0ULL;
    switch (r) {
        case LeapStepRank::R128: return (128ULL * d + d * 128ULL) * sizeof(uint16_t);
        case LeapStepRank::R256: return (256ULL * d + d * 256ULL) * sizeof(uint16_t);
        case LeapStepRank::Full: return (d * d) * sizeof(uint16_t);
        default:                 return 0ULL;
    }
}

static_assert(leapstep_expected_payload_bytes(LeapStepRank::R128) == 1572864ULL,  "r128 BF16 must be 1.5 MiB");
static_assert(leapstep_expected_payload_bytes(LeapStepRank::R256) == 3145728ULL,  "r256 BF16 must be 3.0 MiB");
static_assert(leapstep_expected_payload_bytes(LeapStepRank::Full) == 18874368ULL, "full BF16 must be 18.0 MiB");

inline float bf16_bits_to_f32(uint16_t b) noexcept {
    return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

constexpr bool bf16_bits_is_finite(uint16_t b) noexcept {
    return (b & 0x7F80u) != 0x7F80u;
}

struct LeapStepHostOperator {
    LeapStepRank rank = LeapStepRank::Invalid;
    int dim = 0;
    int rank_dim = 0;
    std::string schema_version;
    std::vector<uint16_t> u_bf16;  // [rank_dim, dim] for r128/r256
    std::vector<uint16_t> v_bf16;  // [dim, rank_dim] for r128/r256
    std::vector<uint16_t> c_bf16;  // [dim, dim] for full

    bool valid() const noexcept {
        if (dim != kLeapStepDim) return false;
        if (rank == LeapStepRank::R128 || rank == LeapStepRank::R256) {
            const int r = leapstep_rank_dim(rank);
            return rank_dim == r &&
                   u_bf16.size() == static_cast<size_t>(r) * static_cast<size_t>(dim) &&
                   v_bf16.size() == static_cast<size_t>(dim) * static_cast<size_t>(r) &&
                   c_bf16.empty();
        }
        if (rank == LeapStepRank::Full) {
            return rank_dim == 0 &&
                   c_bf16.size() == static_cast<size_t>(dim) * static_cast<size_t>(dim) &&
                   u_bf16.empty() && v_bf16.empty();
        }
        return false;
    }

    size_t payload_bytes() const noexcept {
        return (u_bf16.size() + v_bf16.size() + c_bf16.size()) * sizeof(uint16_t);
    }
};

struct LeapStepEligibility {
    bool active = false;
    const char* reason = "off";
};

constexpr LeapStepEligibility evaluate_leapstep_eligibility(
    bool path_non_empty,
    bool v4_loop_enabled,
    bool v4_macro_rtr_ro_active,
    int dim,
    int num_blocks,
    LeapStepRank rank,
    bool op_loaded) noexcept
{
    if (!path_non_empty) return {false, "path_empty"};
    if (!v4_loop_enabled) return {false, "v4_loop_disabled"};
    if (v4_macro_rtr_ro_active) return {false, "v4_macro_rtr_ro_active"};
    if (dim != kLeapStepDim) return {false, "unsupported_dim"};
    if (num_blocks != 40) return {false, "unsupported_topology"};
    if (rank == LeapStepRank::Invalid) return {false, "invalid_rank"};
    if (!op_loaded) return {false, "operator_not_loaded"};
    return {true, "active"};
}

// Modell Safety Addendum:
//   1. LeapStep is strictly for r=1 -> r=2 skip; whenever real r=2 (3x2) ran for a step/row,
//      bypass LeapStep cleanly.
//   2. h_leaped must be fed EXCLUSIVELY to lm_head via a separate output buffer, NEVER
//      overwriting raw f_src (h_39) consumed by MTP-4b or stage15_halt.
constexpr bool should_apply_leapstep_step(
    bool leapstep_active,
    bool step_v4_active,
    bool macro_r2_ran,
    int M,
    int max_m) noexcept
{
    return leapstep_active && step_v4_active && !macro_r2_ran && M >= 1 && M <= max_m;
}

constexpr const float* select_lm_head_input_for_leapstep(
    const float* raw_f_src,
    const float* leaped_h_out,
    bool leapstep_applied,
    bool macro_r2_ran) noexcept
{
    return (leapstep_applied && !macro_r2_ran && leaped_h_out != nullptr) ? leaped_h_out : raw_f_src;
}

namespace detail {

struct StTensorMeta {
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t off_begin = 0;
    uint64_t off_end = 0;
    bool has_offsets = false;
};

struct StHeader {
    std::unordered_map<std::string, std::string> metadata;
    std::unordered_map<std::string, StTensorMeta> tensors;
};

class JsonCursor {
public:
    explicit JsonCursor(std::string_view s) noexcept : s_(s) {}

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

    bool eof() const noexcept { return pos_ >= s_.size(); }
    char peek() const noexcept { return (pos_ < s_.size()) ? s_[pos_] : '\0'; }

    bool consume(char ch) noexcept {
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ch) {
            ++pos_;
            return true;
        }
        return false;
    }

    bool parse_string(std::string& out) {
        skip_ws();
        if (pos_ >= s_.size() || s_[pos_] != '"') return false;
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            const char c = s_[pos_++];
            if (c == '"') return true;
            if (static_cast<unsigned char>(c) < 0x20u) return false;
            if (c == '\\') {
                if (pos_ >= s_.size()) return false;
                const char e = s_[pos_++];
                switch (e) {
                    case '"':  out.push_back('"');  break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/');  break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 > s_.size()) return false;
                        uint32_t cp = 0;
                        for (int i = 0; i < 4; ++i) {
                            const char h = s_[pos_++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= static_cast<uint32_t>(h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= static_cast<uint32_t>(10 + h - 'a');
                            else if (h >= 'A' && h <= 'F') cp |= static_cast<uint32_t>(10 + h - 'A');
                            else return false;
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
                        return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_u64(uint64_t& out) noexcept {
        skip_ws();
        if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') return false;
        uint64_t val = 0;
        while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') {
            const uint64_t d = static_cast<uint64_t>(s_[pos_++] - '0');
            if (val > (UINT64_MAX - d) / 10ULL) return false;
            val = val * 10ULL + d;
        }
        out = val;
        return true;
    }

    bool skip_value(int depth = 0) {
        if (depth > 32) return false;
        skip_ws();
        if (eof()) return false;
        const char c = peek();
        if (c == '"') {
            std::string tmp;
            return parse_string(tmp);
        }
        if (c == '{') {
            ++pos_;
            if (consume('}')) return true;
            for (;;) {
                std::string k;
                if (!parse_string(k)) return false;
                if (!consume(':')) return false;
                if (!skip_value(depth + 1)) return false;
                if (consume('}')) return true;
                if (!consume(',')) return false;
            }
        }
        if (c == '[') {
            ++pos_;
            if (consume(']')) return true;
            for (;;) {
                if (!skip_value(depth + 1)) return false;
                if (consume(']')) return true;
                if (!consume(',')) return false;
            }
        }
        if (s_.substr(pos_, 4) == "true") { pos_ += 4; return true; }
        if (s_.substr(pos_, 5) == "false") { pos_ += 5; return true; }
        if (s_.substr(pos_, 4) == "null") { pos_ += 4; return true; }
        if (c == '-' || (c >= '0' && c <= '9')) {
            if (c == '-') ++pos_;
            if (eof() || peek() < '0' || peek() > '9') return false;
            while (!eof() && peek() >= '0' && peek() <= '9') ++pos_;
            if (!eof() && peek() == '.') {
                ++pos_;
                if (eof() || peek() < '0' || peek() > '9') return false;
                while (!eof() && peek() >= '0' && peek() <= '9') ++pos_;
            }
            if (!eof() && (peek() == 'e' || peek() == 'E')) {
                ++pos_;
                if (!eof() && (peek() == '+' || peek() == '-')) ++pos_;
                if (eof() || peek() < '0' || peek() > '9') return false;
                while (!eof() && peek() >= '0' && peek() <= '9') ++pos_;
            }
            return true;
        }
        return false;
    }

private:
    std::string_view s_;
    size_t pos_ = 0;
};

inline bool parse_safetensors_header(std::string_view json, StHeader& out, std::string* err) {
    auto fail = [&](const std::string& msg) {
        if (err) *err = msg;
        return false;
    };
    out = {};
    JsonCursor cur(json);
    if (!cur.consume('{')) return fail("safetensors header is not a JSON object");
    if (cur.consume('}')) {
        cur.skip_ws();
        return cur.eof() ? true : fail("trailing data after safetensors JSON header");
    }
    for (;;) {
        std::string key;
        if (!cur.parse_string(key)) return fail("malformed key in safetensors header");
        if (!cur.consume(':')) return fail("missing ':' after key in safetensors header");
        if (key == "__metadata__") {
            if (!cur.consume('{')) return fail("__metadata__ is not an object");
            if (!cur.consume('}')) {
                for (;;) {
                    std::string mk, mv;
                    if (!cur.parse_string(mk)) return fail("malformed __metadata__ key");
                    if (!cur.consume(':')) return fail("missing ':' in __metadata__");
                    if (!cur.parse_string(mv)) return fail("__metadata__ value must be string");
                    out.metadata[std::move(mk)] = std::move(mv);
                    if (cur.consume('}')) break;
                    if (!cur.consume(',')) return fail("expected ',' or '}' in __metadata__");
                }
            }
        } else {
            if (!cur.consume('{')) return fail("tensor entry is not an object: " + key);
            StTensorMeta tm{};
            if (!cur.consume('}')) {
                for (;;) {
                    std::string fk;
                    if (!cur.parse_string(fk)) return fail("malformed tensor field key");
                    if (!cur.consume(':')) return fail("missing ':' in tensor entry");
                    if (fk == "dtype") {
                        if (!cur.parse_string(tm.dtype)) return fail("malformed tensor dtype");
                    } else if (fk == "shape") {
                        if (!cur.consume('[')) return fail("shape must be array");
                        if (!cur.consume(']')) {
                            for (;;) {
                                uint64_t dv = 0;
                                if (!cur.parse_u64(dv)) return fail("malformed shape dim");
                                tm.shape.push_back(dv);
                                if (cur.consume(']')) break;
                                if (!cur.consume(',')) return fail("expected ',' or ']' in shape");
                            }
                        }
                    } else if (fk == "data_offsets") {
                        if (!cur.consume('[')) return fail("data_offsets must be array");
                        uint64_t a = 0, b = 0;
                        if (!cur.parse_u64(a) || !cur.consume(',') || !cur.parse_u64(b) || !cur.consume(']')) {
                            return fail("malformed data_offsets");
                        }
                        tm.off_begin = a;
                        tm.off_end = b;
                        tm.has_offsets = true;
                    } else {
                        if (!cur.skip_value()) return fail("malformed extra field in tensor entry");
                    }
                    if (cur.consume('}')) break;
                    if (!cur.consume(',')) return fail("expected ',' or '}' in tensor entry");
                }
            }
            out.tensors[std::move(key)] = std::move(tm);
        }
        if (cur.consume('}')) break;
        if (!cur.consume(',')) return fail("expected ',' or '}' in safetensors root");
    }
    cur.skip_ws();
    if (!cur.eof()) return fail("trailing garbage in safetensors header");
    return true;
}

} // namespace detail

// Strict fail-closed safetensors loader for leapstep_v4_ridge.safetensors.
// Leaves `out` untouched/empty on any error (missing file, corrupt header, bad rank,
// schema mismatch, wrong shape/dtype, truncated payload, or non-finite BF16 weight).
inline bool load_leapstep_safetensors(
    const std::string& path,
    std::string_view rank_str,
    LeapStepHostOperator& out,
    std::string* err = nullptr)
{
    auto fail = [&](const std::string& msg) {
        if (err) *err = msg;
        return false;
    };
    if (path.empty()) return fail("empty LeapStep path");
    const LeapStepRank rank = parse_leapstep_rank(rank_str);
    if (rank == LeapStepRank::Invalid) {
        return fail("invalid LeapStep rank '" + std::string(rank_str) + "' (expected r128|r256|full)");
    }

    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) return fail("failed to open LeapStep file: " + path);
    struct FileCloser {
        std::FILE* f = nullptr;
        ~FileCloser() noexcept { if (f) std::fclose(f); }
    } closer{fp};

    if (std::fseek(fp, 0, SEEK_END) != 0) return fail("fseek(SEEK_END) failed");
    const long fsize_long = std::ftell(fp);
    if (fsize_long < 8) return fail("file too small for safetensors header");
    const uint64_t file_bytes = static_cast<uint64_t>(fsize_long);
    if (file_bytes > kMaxSafetensorsFileBytes) return fail("safetensors file exceeds 256 MiB cap");
    if (std::fseek(fp, 0, SEEK_SET) != 0) return fail("fseek(SEEK_SET) failed");

    uint8_t len_raw[8]{};
    if (std::fread(len_raw, 1, 8, fp) != 8) return fail("failed reading safetensors header length");
    uint64_t hdr_len = 0;
    for (int i = 0; i < 8; ++i) {
        hdr_len |= static_cast<uint64_t>(len_raw[i]) << (i * 8);
    }
    if (hdr_len == 0 || hdr_len > kMaxSafetensorsHeaderBytes || hdr_len > file_bytes - 8ULL) {
        return fail("invalid safetensors header length");
    }

    std::string hdr_json(static_cast<size_t>(hdr_len), '\0');
    if (std::fread(hdr_json.data(), 1, static_cast<size_t>(hdr_len), fp) != static_cast<size_t>(hdr_len)) {
        return fail("truncated safetensors header JSON");
    }

    detail::StHeader hdr{};
    if (!detail::parse_safetensors_header(hdr_json, hdr, err)) {
        return false;
    }

    const auto sit = hdr.metadata.find("schema_version");
    if (sit == hdr.metadata.end() || sit->second != kLeapStepSchemaVersion) {
        return fail("schema_version mismatch (expected leapstep_v4_ridge_v1)");
    }
    const auto git = hdr.metadata.find("ouro_gate_passed");
    if (git != hdr.metadata.end() && git->second != "true") {
        return fail("LeapStep checkpoint did not pass ouro_gate_passed");
    }
    const auto dit = hdr.metadata.find("dim");
    if (dit != hdr.metadata.end() && dit->second != "3072") {
        return fail("LeapStep dim mismatch (expected 3072)");
    }

    const uint64_t data_base = 8ULL + hdr_len;
    const uint64_t payload_bytes = file_bytes - data_base;

    auto read_bf16_matrix = [&](const std::string& name, uint64_t rows, uint64_t cols,
                                std::vector<uint16_t>& dst) -> bool {
        const auto it = hdr.tensors.find(name);
        if (it == hdr.tensors.end()) return fail("missing required tensor: " + name);
        const auto& tm = it->second;
        if (tm.dtype != "BF16") return fail("tensor dtype must be BF16: " + name);
        if (tm.shape.size() != 2 || tm.shape[0] != rows || tm.shape[1] != cols) {
            return fail("tensor shape mismatch for " + name);
        }
        if (!tm.has_offsets || tm.off_end < tm.off_begin || tm.off_end > payload_bytes) {
            return fail("invalid data_offsets for " + name);
        }
        const uint64_t expected_elems = rows * cols;
        const uint64_t expected_bytes = expected_elems * sizeof(uint16_t);
        if (tm.off_end - tm.off_begin != expected_bytes) {
            return fail("byte length mismatch for " + name);
        }
        if (std::fseek(fp, static_cast<long>(data_base + tm.off_begin), SEEK_SET) != 0) {
            return fail("fseek failed for tensor " + name);
        }
        dst.resize(static_cast<size_t>(expected_elems));
        if (std::fread(dst.data(), sizeof(uint16_t), static_cast<size_t>(expected_elems), fp) !=
            static_cast<size_t>(expected_elems)) {
            dst.clear();
            return fail("truncated tensor payload for " + name);
        }
        for (size_t i = 0; i < dst.size(); ++i) {
            if (!bf16_bits_is_finite(dst[i])) {
                dst.clear();
                return fail("non-finite BF16 weight detected in " + name);
            }
        }
        return true;
    };

    LeapStepHostOperator tmp{};
    tmp.rank = rank;
    tmp.dim = kLeapStepDim;
    tmp.rank_dim = leapstep_rank_dim(rank);
    tmp.schema_version = sit->second;

    if (rank == LeapStepRank::R128) {
        if (!read_bf16_matrix("leap.macro_r1_to_r2.r128.U", 128, kLeapStepDim, tmp.u_bf16) ||
            !read_bf16_matrix("leap.macro_r1_to_r2.r128.V", kLeapStepDim, 128, tmp.v_bf16)) {
            return false;
        }
    } else if (rank == LeapStepRank::R256) {
        if (!read_bf16_matrix("leap.macro_r1_to_r2.r256.U", 256, kLeapStepDim, tmp.u_bf16) ||
            !read_bf16_matrix("leap.macro_r1_to_r2.r256.V", kLeapStepDim, 256, tmp.v_bf16)) {
            return false;
        }
    } else {
        if (!read_bf16_matrix("leap.macro_r1_to_r2.full.C", kLeapStepDim, kLeapStepDim, tmp.c_bf16)) {
            return false;
        }
    }

    if (!tmp.valid()) return fail("internal LeapStep operator validation failed");
    out = std::move(tmp);
    return true;
}

// Exact FP32-accum CPU reference matching the gfx1100 GPU kernel.
// Safe when h_out == f_src (in-place update).
inline bool apply_leapstep_cpu_f32(
    const LeapStepHostOperator& op,
    const float* h_prev,
    const float* f_src,
    float* h_out,
    int M)
{
    if (!op.valid() || !h_prev || !f_src || !h_out || M <= 0) return false;
    const int D = op.dim;
    std::vector<float> r(static_cast<size_t>(D));
    std::vector<float> z;
    if (op.rank == LeapStepRank::R128 || op.rank == LeapStepRank::R256) {
        z.resize(static_cast<size_t>(op.rank_dim));
    }
    for (int m = 0; m < M; ++m) {
        const float* hp = h_prev + static_cast<size_t>(m) * static_cast<size_t>(D);
        const float* fs = f_src  + static_cast<size_t>(m) * static_cast<size_t>(D);
        float* ho       = h_out  + static_cast<size_t>(m) * static_cast<size_t>(D);
        for (int d = 0; d < D; ++d) {
            r[static_cast<size_t>(d)] = fs[d] - hp[d];
        }
        if (op.rank == LeapStepRank::R128 || op.rank == LeapStepRank::R256) {
            const int R = op.rank_dim;
            for (int j = 0; j < R; ++j) {
                const uint16_t* u_row = op.u_bf16.data() + static_cast<size_t>(j) * static_cast<size_t>(D);
                float acc = 0.0f;
                for (int d = 0; d < D; ++d) {
                    acc = std::fmaf(bf16_bits_to_f32(u_row[d]), r[static_cast<size_t>(d)], acc);
                }
                z[static_cast<size_t>(j)] = acc;
            }
            for (int i = 0; i < D; ++i) {
                const uint16_t* v_row = op.v_bf16.data() + static_cast<size_t>(i) * static_cast<size_t>(R);
                float acc = 0.0f;
                for (int j = 0; j < R; ++j) {
                    acc = std::fmaf(bf16_bits_to_f32(v_row[j]), z[static_cast<size_t>(j)], acc);
                }
                ho[i] = fs[i] + acc;
            }
        } else {
            for (int i = 0; i < D; ++i) {
                const uint16_t* c_row = op.c_bf16.data() + static_cast<size_t>(i) * static_cast<size_t>(D);
                float acc = 0.0f;
                for (int d = 0; d < D; ++d) {
                    acc = std::fmaf(bf16_bits_to_f32(c_row[d]), r[static_cast<size_t>(d)], acc);
                }
                ho[i] = fs[i] + acc;
            }
        }
    }
    return true;
}

// High-precision FP64 CPU reference for offline certification.
inline bool apply_leapstep_cpu_f64(
    const LeapStepHostOperator& op,
    const float* h_prev,
    const float* f_src,
    double* h_out,
    int M)
{
    if (!op.valid() || !h_prev || !f_src || !h_out || M <= 0) return false;
    const int D = op.dim;
    std::vector<double> r(static_cast<size_t>(D));
    std::vector<double> z;
    if (op.rank == LeapStepRank::R128 || op.rank == LeapStepRank::R256) {
        z.resize(static_cast<size_t>(op.rank_dim));
    }
    for (int m = 0; m < M; ++m) {
        const float* hp = h_prev + static_cast<size_t>(m) * static_cast<size_t>(D);
        const float* fs = f_src  + static_cast<size_t>(m) * static_cast<size_t>(D);
        double* ho      = h_out  + static_cast<size_t>(m) * static_cast<size_t>(D);
        for (int d = 0; d < D; ++d) {
            r[static_cast<size_t>(d)] = static_cast<double>(fs[d]) - static_cast<double>(hp[d]);
        }
        if (op.rank == LeapStepRank::R128 || op.rank == LeapStepRank::R256) {
            const int R = op.rank_dim;
            for (int j = 0; j < R; ++j) {
                const uint16_t* u_row = op.u_bf16.data() + static_cast<size_t>(j) * static_cast<size_t>(D);
                double acc = 0.0;
                for (int d = 0; d < D; ++d) {
                    acc += static_cast<double>(bf16_bits_to_f32(u_row[d])) * r[static_cast<size_t>(d)];
                }
                z[static_cast<size_t>(j)] = acc;
            }
            for (int i = 0; i < D; ++i) {
                const uint16_t* v_row = op.v_bf16.data() + static_cast<size_t>(i) * static_cast<size_t>(R);
                double acc = 0.0;
                for (int j = 0; j < R; ++j) {
                    acc += static_cast<double>(bf16_bits_to_f32(v_row[j])) * z[static_cast<size_t>(j)];
                }
                ho[i] = static_cast<double>(fs[i]) + acc;
            }
        } else {
            for (int i = 0; i < D; ++i) {
                const uint16_t* c_row = op.c_bf16.data() + static_cast<size_t>(i) * static_cast<size_t>(D);
                double acc = 0.0;
                for (int d = 0; d < D; ++d) {
                    acc += static_cast<double>(bf16_bits_to_f32(c_row[d])) * r[static_cast<size_t>(d)];
                }
                ho[i] = static_cast<double>(fs[i]) + acc;
            }
        }
    }
    return true;
}

// Modell 2-Line Safety Addendum (MANDATORY):
//   1. LeapStep MUST write into a separate scratch buffer (`h_out != f_src`) fed
//      EXCLUSIVELY into `lm_head` — raw `f_src` (`h_39`) MUST remain untouched for
//      MTP-4b (`d_last_trunk_hidden_` / `d_verify_hiddens_`) and `stage15_halt`.
//   2. Whenever a step/row runs a real `r=2` (`3x2`) macro pass (`macro_r2_ran == true`),
//      LeapStep MUST cleanly bypass (it is strictly for the `r=1 -> r=2` skip).
inline bool should_apply_leapstep_for_step(
    bool leapstep_loaded,
    bool step_v4_active,
    bool macro_r2_ran,
    int M,
    int max_m = kLeapStepMaxVerifyM) noexcept
{
    return leapstep_loaded && step_v4_active && !macro_r2_ran &&
           M >= 1 && M <= max_m && M <= kLeapStepMaxVerifyM;
}

// Reference CPU routing wrapper certifying both Modell safety invariants:
// - `f_src_raw` (consumed by MTP-4b & stage15_halt) is `const` and NEVER mutated.
// - Rejects aliasing (`h_leaped_scratch == f_src_raw`).
// - Cleanly bypasses whenever `macro_r2_ran == true` (returning `f_src_raw`).
inline bool apply_leapstep_lm_head_only_cpu_f32(
    const LeapStepHostOperator& op,
    bool step_v4_active,
    bool macro_r2_ran,
    const float* h_prev,
    const float* f_src_raw,
    float* h_leaped_scratch,
    int M,
    const float*& lm_head_input_out)
{
    lm_head_input_out = f_src_raw;
    if (!should_apply_leapstep_for_step(op.valid(), step_v4_active, macro_r2_ran, M)) {
        return false;
    }
    if (!h_prev || !f_src_raw || !h_leaped_scratch || h_leaped_scratch == f_src_raw) {
        return false;
    }
    if (!apply_leapstep_cpu_f32(op, h_prev, f_src_raw, h_leaped_scratch, M)) {
        return false;
    }
    lm_head_input_out = h_leaped_scratch;
    return true;
}

#if defined(__HIPCC__) || defined(__CUDACC__) || defined(NEFON_USE_HIP)
// Wave-106 Track-10 (NEFON_V4_BRIDGES_MULTICTA=1): split-D=4 for LeapStep Stage 1
//   r256: dim3(32, 4) = 128 CTAs (100% CU fill vs 32 CTAs = 33.3%), 12 KiB LDS (vs 48 KiB)
//   r128: dim3(16, 4) =  64 CTAs (66.7% CU fill vs 16 CTAs = 16.7%), 12 KiB LDS (vs 48 KiB)
//   0 extra launches, 0 atomics (stage2 sums 4 deterministic partials while staging s_z).
inline constexpr int kLeapStepSplitD = 4;
inline constexpr int kLeapStepSplitColWidth = kLeapStepDim / kLeapStepSplitD;
static_assert(kLeapStepSplitD * kLeapStepSplitColWidth == kLeapStepDim,
              "kLeapStepDim must be divisible by kLeapStepSplitD");
static_assert((kLeapStepSplitColWidth & 3) == 0,
              "kLeapStepSplitColWidth must be float4-aligned");

struct LeapStepDeviceView {
    LeapStepRank rank = LeapStepRank::Invalid;
    int dim = 0;
    int rank_dim = 0;
    const uint16_t* d_u_or_c_bf16 = nullptr; // U [rank, 3072] for r128/r256, or C [3072, 3072] for full
    const uint16_t* d_v_bf16 = nullptr;      // V [3072, rank] for r128/r256, nullptr for full
    float* d_z_scratch = nullptr;            // [max_m, rank] (or [4, max_m, rank] when multicta_split_d=true)
    int max_m = 0;
    bool multicta_split_d = false;           // Opt-in split-D=4 stage1 (default false = exact legacy)

    bool valid() const noexcept {
        if (dim != kLeapStepDim || max_m <= 0 || d_u_or_c_bf16 == nullptr) return false;
        if (rank == LeapStepRank::R128 || rank == LeapStepRank::R256) {
            return rank_dim == leapstep_rank_dim(rank) && d_v_bf16 != nullptr && d_z_scratch != nullptr;
        }
        return rank == LeapStepRank::Full && rank_dim == 0;
    }
};

// Graph-safe, zero-alloc, zero-sync gfx1100 kernel launcher.
// Computes h_out = f_src + ((f_src - h_prev) @ U^T) @ V^T (r128/r256)
//       or h_out = f_src + (f_src - h_prev) @ C^T (full).
// Structurally enforces `d_h_out != d_f_src` (Modell Safety Rule #1): raw `d_f_src`
// (`h_39` for MTP-4b & stage15_halt) is NEVER overwritten; `d_h_out` feeds ONLY `lm_head`.
// `d_h_prev_scratch` is mutable so full-rank forms r = f_src - h_prev in-place with 0 B extra VRAM.
bool launch_v4_leapstep_apply(
    const LeapStepDeviceView& dev,
    float* d_h_prev_scratch,
    const float* d_f_src,
    float* d_h_out,
    int M,
    cudaStream_t stream) noexcept;
#endif

} // namespace hf::nemochonk::v4_leapstep
