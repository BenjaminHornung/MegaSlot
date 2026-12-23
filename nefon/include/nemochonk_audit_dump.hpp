#pragma once

// ============================================================================
// Core v6 512K Activation Dump & Audit Collector (Format: CV6DUMP1)
//
// Strictly opt-in via NEFON_COREV6_AUDIT_DUMP=<dir> (or MEGASLOT_COREV6_AUDIT_DUMP).
// When disabled (!enabled()), every public method is an inline branch on a
// single bool with 0 B heap allocation and 0.00 ms runtime overhead.
//
// Pure header-only C++20 with ZERO GPU/CUDA/HIP dependencies: compiles cleanly
// in both host .cpp and device .cu translation units.
// ============================================================================

#include "env_compat.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace hf {
namespace nemochonk {

// ----------------------------------------------------------------------------
// Binary Format Constants (CV6DUMP1, little-endian)
// ----------------------------------------------------------------------------
inline constexpr std::array<uint8_t, 8> kCv6DumpMagic = {
    'C', 'V', '6', 'D', 'U', 'M', 'P', '1'
};
inline constexpr uint32_t kCv6DumpVersion     = 1u;
inline constexpr uint32_t kCv6DumpHeaderSize  = 128u;
inline constexpr uint32_t kCv6RecHeaderSize   = 16u;

inline constexpr uint32_t kCv6DtypeFp16       = 1u;
inline constexpr uint32_t kCv6DtypeBf16       = 2u;

inline constexpr uint32_t kCv6FlagFinalized   = 1u << 0;

inline constexpr uint32_t kCv6TagDsaKeys      = 0x00010001u;
inline constexpr uint32_t kCv6TagDsaQueries   = 0x00010002u;
inline constexpr uint32_t kCv6TagDsaKthScores = 0x00010003u;

// Verified Core v6 geometry defaults (params.json)
inline constexpr uint32_t kCoreV6NumDsaLayers  = 8u;
inline constexpr uint32_t kCoreV6NumHeads      = 16u;
inline constexpr uint32_t kCoreV6NumKvHeads    = 1u;
inline constexpr uint32_t kCoreV6HeadDim       = 256u;
inline constexpr uint32_t kCoreV6IdxHeads      = 4u;
inline constexpr uint32_t kCoreV6IdxDim        = 128u;
inline constexpr uint32_t kCoreV6DsaTopK       = 2048u;
inline constexpr uint32_t kCoreV6NumGdpLayers  = 32u;
inline constexpr uint32_t kCoreV6GdpHeads      = 24u;
inline constexpr uint32_t kCoreV6GdpH          = 3u;
inline constexpr uint32_t kCoreV6GdpQkDim      = 128u;
inline constexpr uint32_t kCoreV6GdpVDim       = 64u;
inline constexpr uint32_t kCoreV6NumMoeLayers  = 28u;
inline constexpr uint32_t kCoreV6NumExperts    = 352u;
inline constexpr uint32_t kCoreV6MoeTopK       = 10u;

inline constexpr std::array<uint32_t, 8> kCoreV6DsaBlockIndices = {
    3u, 7u, 12u, 17u, 22u, 27u, 32u, 36u
};

inline constexpr std::array<uint32_t, 8> kCoreV6MoeWindowSizes = {
    1u, 2u, 4u, 7u, 8u, 16u, 32u, 64u
};
inline constexpr uint32_t kCoreV6MoeMaxWindow = 64u;
inline constexpr size_t   kCoreV6MoeHistBuckets = 6u; // 1, 2, 3, 4..7, 8..15, 16+

// ----------------------------------------------------------------------------
// Portable IEEE-754 FP16 / BF16, Little-Endian & IEEE CRC-32 Helpers
// (Zero CUDA/HIP dependency, strict-aliasing-safe via std::memcpy)
// ----------------------------------------------------------------------------
namespace audit_detail {

inline uint16_t fp32_to_fp16(float value, uint64_t* nonfinite_counter = nullptr) noexcept {
    if (!std::isfinite(value)) {
        if (nonfinite_counter) ++(*nonfinite_counter);
        return 0u;
    }
    constexpr float kFp16Max = 65504.0f;
    if (value > kFp16Max) value = kFp16Max;
    if (value < -kFp16Max) value = -kFp16Max;

    uint32_t f = 0u;
    std::memcpy(&f, &value, sizeof(f));
    const uint16_t sign = static_cast<uint16_t>((f >> 16) & 0x8000u);
    int32_t exp = static_cast<int32_t>((f >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = f & 0x007FFFFFu;

    if (exp <= 0) {
        if (exp < -10) {
            return sign; // underflow to signed zero
        }
        mant |= 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        const uint32_t half = 1u << (shift - 1u);
        const uint32_t rem_mask = (1u << shift) - 1u;
        uint32_t out_mant = mant >> shift;
        const uint32_t rem = mant & rem_mask;
        if (rem > half || (rem == half && (out_mant & 1u) != 0u)) {
            ++out_mant;
        }
        return static_cast<uint16_t>(sign | out_mant);
    }

    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7BFFu);
    }

    uint32_t out_mant = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (out_mant & 1u) != 0u)) {
        ++out_mant;
        if (out_mant == 0x0400u) {
            out_mant = 0u;
            ++exp;
            if (exp >= 31) {
                return static_cast<uint16_t>(sign | 0x7BFFu);
            }
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | out_mant);
}

inline float fp16_to_fp32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f = 0u;

    if (exp == 0u) {
        if (mant == 0u) {
            f = sign;
        } else {
            // Normalize subnormal binary16
            exp = 127u - 14u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            f = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }

    float out = 0.0f;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

inline uint16_t fp32_to_bf16(float value, uint64_t* nonfinite_counter = nullptr) noexcept {
    if (!std::isfinite(value)) {
        if (nonfinite_counter) ++(*nonfinite_counter);
        return 0u;
    }
    uint32_t f = 0u;
    std::memcpy(&f, &value, sizeof(f));
    const uint32_t lsb = (f >> 16) & 1u;
    const uint32_t rounded = f + 0x7FFFu + lsb;
    uint16_t b = static_cast<uint16_t>(rounded >> 16);
    if ((b & 0x7F80u) == 0x7F80u) {
        // Clamp overflow to max finite BF16
        b = static_cast<uint16_t>((b & 0x8000u) | 0x7F7Fu);
    }
    return b;
}

inline float bf16_to_fp32(uint16_t b) noexcept {
    const uint32_t f = static_cast<uint32_t>(b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

inline uint16_t encode_f16_or_bf16(float value, bool use_bf16,
                                   uint64_t* nonfinite_counter = nullptr) noexcept {
    return use_bf16 ? fp32_to_bf16(value, nonfinite_counter)
                    : fp32_to_fp16(value, nonfinite_counter);
}

inline float sanitize_f32(float value, uint64_t* nonfinite_counter = nullptr) noexcept {
    if (!std::isfinite(value)) {
        if (nonfinite_counter) ++(*nonfinite_counter);
        return 0.0f;
    }
    return value;
}

inline uint32_t crc32_ieee(const uint8_t* data, size_t len) noexcept {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= static_cast<uint32_t>(data[i]);
        for (int b = 0; b < 8; ++b) {
            const uint32_t mask = static_cast<uint32_t>(-static_cast<int32_t>(crc & 1u));
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

inline void put_u16_le(uint8_t* p, uint16_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

inline void put_u32_le(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

inline void put_i32_le(uint8_t* p, int32_t v) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    put_u32_le(p, u);
}

inline void put_u64_le(uint8_t* p, uint64_t v) noexcept {
    for (int i = 0; i < 8; ++i) {
        p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
    }
}

inline void put_f32_le(uint8_t* p, float v) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    put_u32_le(p, u);
}

inline uint16_t get_u16_le(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) |
                                 (static_cast<uint16_t>(p[1]) << 8));
}

inline uint32_t get_u32_le(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline int32_t get_i32_le(const uint8_t* p) noexcept {
    const uint32_t u = get_u32_le(p);
    int32_t v = 0;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

inline uint64_t get_u64_le(const uint8_t* p) noexcept {
    uint64_t v = 0u;
    for (int i = 0; i < 8; ++i) {
        v |= (static_cast<uint64_t>(p[i]) << (8 * i));
    }
    return v;
}

inline float get_f32_le(const uint8_t* p) noexcept {
    const uint32_t u = get_u32_le(p);
    float v = 0.0f;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

// Deterministic SplitMix64 PRNG for reproducible reservoir sampling.
struct SplitMix64 {
    uint64_t state = 0xC06E000000000001ULL;
    explicit SplitMix64(uint64_t seed = 0xC06E000000000001ULL) noexcept : state(seed) {}
    uint64_t next() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
};

// Exact Welford online scalar statistics in FP64.
struct WelfordStats {
    uint64_t count   = 0u;
    double   mean    = 0.0;
    double   m2      = 0.0;
    double   min_val = std::numeric_limits<double>::infinity();
    double   max_val = -std::numeric_limits<double>::infinity();

    void update(double x) noexcept {
        ++count;
        if (x < min_val) min_val = x;
        if (x > max_val) max_val = x;
        const double delta = x - mean;
        mean += delta / static_cast<double>(count);
        const double delta2 = x - mean;
        m2 += delta * delta2;
    }

    double variance() const noexcept {
        return (count > 1u) ? (m2 / static_cast<double>(count)) : 0.0;
    }

    double stddev() const noexcept {
        const double v = variance();
        return (v > 0.0) ? std::sqrt(v) : 0.0;
    }
};

inline double linear_quantile(std::vector<float> vals, double q) noexcept {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    if (vals.size() == 1u) return static_cast<double>(vals[0]);
    const double clamped_q = std::clamp(q, 0.0, 1.0);
    const double pos = clamped_q * static_cast<double>(vals.size() - 1u);
    const size_t lo = static_cast<size_t>(std::floor(pos));
    const size_t hi = std::min(vals.size() - 1u, lo + 1u);
    const double frac = pos - static_cast<double>(lo);
    return static_cast<double>(vals[lo]) * (1.0 - frac) +
           static_cast<double>(vals[hi]) * frac;
}

inline size_t moe_occupancy_bucket(uint32_t m_e) noexcept {
    if (m_e <= 1u) return 0u;
    if (m_e == 2u) return 1u;
    if (m_e == 3u) return 2u;
    if (m_e <= 7u) return 3u;
    if (m_e <= 15u) return 4u;
    return 5u;
}

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8u);
    for (unsigned char ch : s) {
        switch (ch) {
            case '\"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (ch < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(ch));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(ch));
                }
                break;
        }
    }
    return out;
}

inline std::string json_num(double v) {
    if (!std::isfinite(v)) return "null";
    std::ostringstream oss;
    oss << std::setprecision(10) << v;
    return oss.str();
}

inline bool write_file_atomic(const std::filesystem::path& final_path,
                              const void* data,
                              size_t size_bytes,
                              uint64_t unique_seq) noexcept {
    try {
        std::error_code ec;
        if (final_path.has_parent_path()) {
            std::filesystem::create_directories(final_path.parent_path(), ec);
        }
        const std::filesystem::path tmp_path =
            final_path.parent_path() /
            (final_path.filename().string() + ".tmp." + std::to_string(unique_seq));

        {
            std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
            if (!ofs.is_open()) {
                return false;
            }
            if (size_bytes > 0u) {
                ofs.write(reinterpret_cast<const char*>(data),
                          static_cast<std::streamsize>(size_bytes));
            }
            ofs.flush();
            if (!ofs.good()) {
                ofs.close();
                std::filesystem::remove(tmp_path, ec);
                return false;
            }
        }

        std::filesystem::rename(tmp_path, final_path, ec);
        if (ec) {
            // Fallback on platforms where rename does not overwrite existing target
            std::error_code ec_rm;
            std::filesystem::remove(final_path, ec_rm);
            ec.clear();
            std::filesystem::rename(tmp_path, final_path, ec);
            if (ec) {
                std::filesystem::remove(tmp_path, ec_rm);
                return false;
            }
        }
        return true;
    } catch (...) {
        return false;
    }
}

inline std::string trim_copy(const char* raw) {
    if (!raw) return {};
    std::string s(raw);
    auto not_sp = [](unsigned char c) { return !std::isspace(c); };
    s.erase(s.begin(), std::find_if(s.begin(), s.end(), not_sp));
    s.erase(std::find_if(s.rbegin(), s.rend(), not_sp).base(), s.end());
    return s;
}

inline bool is_disabled_dir_token(const std::string& dir) {
    if (dir.empty()) return true;
    std::string lo = dir;
    for (char& ch : lo) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return (lo == "0" || lo == "false" || lo == "off" || lo == "none" || lo == "disabled");
}

inline uint32_t parse_u32_env(const char* name, uint32_t fallback,
                              uint32_t min_val, uint32_t max_val) noexcept {
    const char* raw = hf::env::get(name);
    if (!raw || raw[0] == '\0') return fallback;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(raw, &end, 10);
    if (end == raw || !end || *end != '\0') return fallback;
    if (v < static_cast<unsigned long long>(min_val)) return min_val;
    if (v > static_cast<unsigned long long>(max_val)) return max_val;
    return static_cast<uint32_t>(v);
}

inline bool write_u16_array_le(std::ofstream& ofs, const uint16_t* data, size_t count) {
    if (count == 0u) return true;
    std::array<uint8_t, 4096> buf{};
    size_t idx = 0u;
    while (idx < count) {
        const size_t chunk = std::min(count - idx, buf.size() / 2u);
        for (size_t i = 0; i < chunk; ++i) {
            put_u16_le(buf.data() + i * 2u, data[idx + i]);
        }
        ofs.write(reinterpret_cast<const char*>(buf.data()),
                  static_cast<std::streamsize>(chunk * 2u));
        if (!ofs.good()) return false;
        idx += chunk;
    }
    return true;
}

inline bool write_i32_array_le(std::ofstream& ofs, const int32_t* data, size_t count) {
    if (count == 0u) return true;
    std::array<uint8_t, 4096> buf{};
    size_t idx = 0u;
    while (idx < count) {
        const size_t chunk = std::min(count - idx, buf.size() / 4u);
        for (size_t i = 0; i < chunk; ++i) {
            put_i32_le(buf.data() + i * 4u, data[idx + i]);
        }
        ofs.write(reinterpret_cast<const char*>(buf.data()),
                  static_cast<std::streamsize>(chunk * 4u));
        if (!ofs.good()) return false;
        idx += chunk;
    }
    return true;
}

inline bool write_f32_array_le(std::ofstream& ofs, const float* data, size_t count) {
    if (count == 0u) return true;
    std::array<uint8_t, 4096> buf{};
    size_t idx = 0u;
    while (idx < count) {
        const size_t chunk = std::min(count - idx, buf.size() / 4u);
        for (size_t i = 0; i < chunk; ++i) {
            put_f32_le(buf.data() + i * 4u, data[idx + i]);
        }
        ofs.write(reinterpret_cast<const char*>(buf.data()),
                  static_cast<std::streamsize>(chunk * 4u));
        if (!ofs.good()) return false;
        idx += chunk;
    }
    return true;
}

} // namespace audit_detail

// ----------------------------------------------------------------------------
// Configuration & Decoded Binary Header Structs
// ----------------------------------------------------------------------------
struct CoreV6AuditConfig {
    std::string dump_dir;

    // Verified Core v6 geometry (defaults from params.json)
    uint32_t num_dsa_layers  = kCoreV6NumDsaLayers;
    uint32_t n_heads         = kCoreV6NumHeads;
    uint32_t n_kv_heads      = kCoreV6NumKvHeads;
    uint32_t head_dim        = kCoreV6HeadDim;
    uint32_t idx_heads       = kCoreV6IdxHeads;
    uint32_t idx_dim         = kCoreV6IdxDim;
    uint32_t topk            = kCoreV6DsaTopK;
    uint32_t num_gdp_layers  = kCoreV6NumGdpLayers;
    uint32_t gdp_heads       = kCoreV6GdpHeads;
    uint32_t gdp_householder = kCoreV6GdpH;
    uint32_t num_moe_layers  = kCoreV6NumMoeLayers;
    uint32_t num_experts     = kCoreV6NumExperts;
    uint32_t moe_topk        = kCoreV6MoeTopK;
    std::vector<uint32_t> dsa_block_indices = {
        kCoreV6DsaBlockIndices.begin(), kCoreV6DsaBlockIndices.end()
    };

    // Bounded RAM & disk budget (default ~680 MiB across all 8 DSA layers at 512K)
    uint32_t max_ctx_tokens       = 524288u;
    uint32_t max_kv_tokens        = 65536u;
    uint32_t max_queries          = 512u;
    uint32_t max_kth_samples      = 65536u;
    bool     use_bf16             = false; // false = IEEE FP16, true = BF16
    bool     strided_kv_sampling  = false; // false = unbiased reservoir sorted by pos
    double   gdp_beta_alert_thresh = 1e-4; // Opus Paket #3 §5.3 condition
};

struct Cv6FileHeader {
    std::array<uint8_t, 8> magic = kCv6DumpMagic;
    uint32_t version               = kCv6DumpVersion;
    uint32_t header_size           = kCv6DumpHeaderSize;
    uint32_t layer_ord             = 0u;
    uint32_t block_idx             = 0u;
    uint32_t dtype                 = kCv6DtypeFp16;
    uint32_t flags                 = 0u;
    uint32_t num_dsa_layers        = kCoreV6NumDsaLayers;
    uint32_t n_heads               = kCoreV6NumHeads;
    uint32_t n_kv_heads            = kCoreV6NumKvHeads;
    uint32_t head_dim              = kCoreV6HeadDim;
    uint32_t idx_heads             = kCoreV6IdxHeads;
    uint32_t idx_dim               = kCoreV6IdxDim;
    uint32_t topk                  = kCoreV6DsaTopK;
    uint32_t num_gdp_layers        = kCoreV6NumGdpLayers;
    uint32_t gdp_heads             = kCoreV6GdpHeads;
    uint32_t num_moe_layers        = kCoreV6NumMoeLayers;
    uint32_t num_experts           = kCoreV6NumExperts;
    uint32_t moe_topk              = kCoreV6MoeTopK;
    uint64_t total_ctx_tokens_seen = 0u;
    uint64_t stored_kv_tokens      = 0u;
    uint64_t total_queries_seen    = 0u;
    uint64_t stored_queries        = 0u;
    uint32_t max_ctx_tokens        = 524288u;
    uint32_t kv_stride             = 0u;
    uint32_t record_count          = 0u;
    uint32_t header_crc32          = 0u;

    void serialize(std::array<uint8_t, kCv6DumpHeaderSize>& out) const noexcept {
        out.fill(0u);
        std::memcpy(out.data(), magic.data(), 8u);
        audit_detail::put_u32_le(out.data() + 8u,   version);
        audit_detail::put_u32_le(out.data() + 12u,  header_size);
        audit_detail::put_u32_le(out.data() + 16u,  layer_ord);
        audit_detail::put_u32_le(out.data() + 20u,  block_idx);
        audit_detail::put_u32_le(out.data() + 24u,  dtype);
        audit_detail::put_u32_le(out.data() + 28u,  flags);
        audit_detail::put_u32_le(out.data() + 32u,  num_dsa_layers);
        audit_detail::put_u32_le(out.data() + 36u,  n_heads);
        audit_detail::put_u32_le(out.data() + 40u,  n_kv_heads);
        audit_detail::put_u32_le(out.data() + 44u,  head_dim);
        audit_detail::put_u32_le(out.data() + 48u,  idx_heads);
        audit_detail::put_u32_le(out.data() + 52u,  idx_dim);
        audit_detail::put_u32_le(out.data() + 56u,  topk);
        audit_detail::put_u32_le(out.data() + 60u,  num_gdp_layers);
        audit_detail::put_u32_le(out.data() + 64u,  gdp_heads);
        audit_detail::put_u32_le(out.data() + 68u,  num_moe_layers);
        audit_detail::put_u32_le(out.data() + 72u,  num_experts);
        audit_detail::put_u32_le(out.data() + 76u,  moe_topk);
        audit_detail::put_u64_le(out.data() + 80u,  total_ctx_tokens_seen);
        audit_detail::put_u64_le(out.data() + 88u,  stored_kv_tokens);
        audit_detail::put_u64_le(out.data() + 96u,  total_queries_seen);
        audit_detail::put_u64_le(out.data() + 104u, stored_queries);
        audit_detail::put_u32_le(out.data() + 112u, max_ctx_tokens);
        audit_detail::put_u32_le(out.data() + 116u, kv_stride);
        audit_detail::put_u32_le(out.data() + 120u, record_count);
        const uint32_t crc = audit_detail::crc32_ieee(out.data(), 124u);
        audit_detail::put_u32_le(out.data() + 124u, crc);
    }

    static bool deserialize(const uint8_t* in, size_t len, Cv6FileHeader& h) noexcept {
        if (!in || len < kCv6DumpHeaderSize) return false;
        if (std::memcmp(in, kCv6DumpMagic.data(), 8u) != 0) return false;
        const uint32_t crc_calc = audit_detail::crc32_ieee(in, 124u);
        const uint32_t crc_file = audit_detail::get_u32_le(in + 124u);
        if (crc_calc != crc_file) return false;

        std::memcpy(h.magic.data(), in, 8u);
        h.version               = audit_detail::get_u32_le(in + 8u);
        h.header_size           = audit_detail::get_u32_le(in + 12u);
        h.layer_ord             = audit_detail::get_u32_le(in + 16u);
        h.block_idx             = audit_detail::get_u32_le(in + 20u);
        h.dtype                 = audit_detail::get_u32_le(in + 24u);
        h.flags                 = audit_detail::get_u32_le(in + 28u);
        h.num_dsa_layers        = audit_detail::get_u32_le(in + 32u);
        h.n_heads               = audit_detail::get_u32_le(in + 36u);
        h.n_kv_heads            = audit_detail::get_u32_le(in + 40u);
        h.head_dim              = audit_detail::get_u32_le(in + 44u);
        h.idx_heads             = audit_detail::get_u32_le(in + 48u);
        h.idx_dim               = audit_detail::get_u32_le(in + 52u);
        h.topk                  = audit_detail::get_u32_le(in + 56u);
        h.num_gdp_layers        = audit_detail::get_u32_le(in + 60u);
        h.gdp_heads             = audit_detail::get_u32_le(in + 64u);
        h.num_moe_layers        = audit_detail::get_u32_le(in + 68u);
        h.num_experts           = audit_detail::get_u32_le(in + 72u);
        h.moe_topk              = audit_detail::get_u32_le(in + 76u);
        h.total_ctx_tokens_seen = audit_detail::get_u64_le(in + 80u);
        h.stored_kv_tokens      = audit_detail::get_u64_le(in + 88u);
        h.total_queries_seen    = audit_detail::get_u64_le(in + 96u);
        h.stored_queries        = audit_detail::get_u64_le(in + 104u);
        h.max_ctx_tokens        = audit_detail::get_u32_le(in + 112u);
        h.kv_stride             = audit_detail::get_u32_le(in + 116u);
        h.record_count          = audit_detail::get_u32_le(in + 120u);
        h.header_crc32          = crc_file;
        return h.version == kCv6DumpVersion && h.header_size == kCv6DumpHeaderSize;
    }
};

// ----------------------------------------------------------------------------
// CoreV6AuditDumper — Zero-Overhead When Disabled, Thread-Safe When Enabled
// ----------------------------------------------------------------------------
class CoreV6AuditDumper {
public:
    CoreV6AuditDumper() noexcept = default;

    ~CoreV6AuditDumper() noexcept {
        if (enabled_) {
            close();
        }
    }

    CoreV6AuditDumper(const CoreV6AuditDumper&) = delete;
    CoreV6AuditDumper& operator=(const CoreV6AuditDumper&) = delete;

    CoreV6AuditDumper(CoreV6AuditDumper&& other) noexcept
        : enabled_(other.enabled_), state_(std::move(other.state_)) {
        other.enabled_ = false;
    }

    CoreV6AuditDumper& operator=(CoreV6AuditDumper&& other) noexcept {
        if (this != &other) {
            if (enabled_) close();
            enabled_ = other.enabled_;
            state_ = std::move(other.state_);
            other.enabled_ = false;
        }
        return *this;
    }

    // Inline 1-bool fast check (0 B / 0.00 ms when disabled).
    inline bool enabled() const noexcept { return enabled_; }

    // Initializes from NEFON_COREV6_AUDIT_DUMP (or MEGASLOT_COREV6_AUDIT_DUMP).
    // Returns true if enabled, false if disabled (leaving 0 B allocated).
    bool init_from_env(CoreV6AuditConfig base_cfg = CoreV6AuditConfig{}) noexcept {
        const std::string dir = audit_detail::trim_copy(
            hf::env::get("NEFON_COREV6_AUDIT_DUMP"));
        if (audit_detail::is_disabled_dir_token(dir)) {
            enabled_ = false;
            state_.reset();
            return false;
        }
        base_cfg.dump_dir = dir;
        base_cfg.max_ctx_tokens = audit_detail::parse_u32_env(
            "NEFON_COREV6_AUDIT_MAX_CTX", base_cfg.max_ctx_tokens, 64u, 8388608u);
        base_cfg.max_kv_tokens = audit_detail::parse_u32_env(
            "NEFON_COREV6_AUDIT_MAX_KV", base_cfg.max_kv_tokens, 16u, 524288u);
        base_cfg.max_queries = audit_detail::parse_u32_env(
            "NEFON_COREV6_AUDIT_MAX_QUERIES", base_cfg.max_queries, 4u, 16384u);
        const std::string dtype_env = audit_detail::trim_copy(
            hf::env::get("NEFON_COREV6_AUDIT_DTYPE"));
        if (!dtype_env.empty()) {
            std::string lo = dtype_env;
            for (char& ch : lo) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            if (lo == "bf16") base_cfg.use_bf16 = true;
            else if (lo == "fp16") base_cfg.use_bf16 = false;
        }
        return init(base_cfg);
    }

    // Explicit programmatic initialization.
    bool init(const CoreV6AuditConfig& cfg) noexcept {
        if (enabled_) {
            close();
        }
        if (audit_detail::is_disabled_dir_token(cfg.dump_dir)) {
            enabled_ = false;
            state_.reset();
            return false;
        }
        if (cfg.num_dsa_layers == 0u || cfg.n_heads == 0u || cfg.n_kv_heads == 0u ||
            cfg.head_dim == 0u || cfg.idx_heads == 0u || cfg.idx_dim == 0u ||
            cfg.topk == 0u || cfg.num_gdp_layers == 0u || cfg.gdp_heads == 0u ||
            cfg.gdp_householder == 0u || cfg.num_moe_layers == 0u ||
            cfg.num_experts == 0u || cfg.moe_topk == 0u ||
            cfg.max_kv_tokens == 0u || cfg.max_queries == 0u) {
            enabled_ = false;
            state_.reset();
            return false;
        }

        try {
            std::error_code ec;
            std::filesystem::create_directories(cfg.dump_dir, ec);
            if (ec) {
                enabled_ = false;
                state_.reset();
                return false;
            }
            auto st = std::make_unique<State>(cfg);
            state_ = std::move(st);
            enabled_ = true;
            return true;
        } catch (...) {
            enabled_ = false;
            state_.reset();
            return false;
        }
    }

    // Convenience factory from environment.
    static CoreV6AuditDumper from_env(CoreV6AuditConfig base_cfg = CoreV6AuditConfig{}) noexcept {
        CoreV6AuditDumper d;
        d.init_from_env(std::move(base_cfg));
        return d;
    }

    // ------------------------------------------------------------------------
    // 1. DSA Indexer & KV Subsampled Recording
    //    idx_k_f32: [n_tokens, idx_dim]
    //    k_f32:     [n_tokens, n_kv_heads * head_dim]
    //    v_f32:     [n_tokens, n_kv_heads * head_dim]
    // ------------------------------------------------------------------------
    inline void record_dsa_keys(int layer_ord,
                                int64_t pos_start,
                                int n_tokens,
                                const float* idx_k_f32,
                                const float* k_f32,
                                const float* v_f32) noexcept {
        if (!enabled_) return;
        record_dsa_keys_impl(layer_ord, pos_start, n_tokens, idx_k_f32, k_f32, v_f32);
    }

    // ------------------------------------------------------------------------
    // 2. DSA Query Subsampled Recording
    //    idx_q_f32:  [n_q, idx_heads * idx_dim]
    //    idx_w_f32:  [n_q, idx_heads]
    //    attn_q_f32: [n_q, n_heads * head_dim]
    // ------------------------------------------------------------------------
    inline void record_dsa_queries(int layer_ord,
                                   int n_q,
                                   const float* idx_q_f32,
                                   const float* idx_w_f32,
                                   const float* attn_q_f32) noexcept {
        if (!enabled_) return;
        record_dsa_queries_impl(layer_ord, n_q, idx_q_f32, idx_w_f32, attn_q_f32);
    }

    // ------------------------------------------------------------------------
    // 3. DSA 0-Plateau Counter (exact t_2048 <= 0.0f fraction + min/p5/median)
    //    kth_scores_f32: [n_q]
    // ------------------------------------------------------------------------
    inline void record_dsa_zero_plateau(int layer_ord,
                                        int n_q,
                                        const float* kth_scores_f32) noexcept {
        if (!enabled_) return;
        record_dsa_zero_plateau_impl(layer_ord, n_q, kth_scores_f32);
    }

    // ------------------------------------------------------------------------
    // 4. GDP-H3 beta_bar Head Statistics (32 x 24 = 768 heads)
    //    beta_h3_f32: [n_tokens, gdp_heads, householder_steps]
    //    (default householder_steps = 0 uses config.gdp_householder == 3)
    // ------------------------------------------------------------------------
    inline void record_gdp_beta(int gdp_ord,
                                int n_tokens,
                                const float* beta_h3_f32,
                                int householder_steps = 0) noexcept {
        if (!enabled_) return;
        record_gdp_beta_impl(gdp_ord, n_tokens, beta_h3_f32, householder_steps);
    }

    // ------------------------------------------------------------------------
    // 5. MoE U(M) Sliding-Window & m_e Occupancy Histogram (28 x 352, K_e=10)
    //    topk_ids: [n_tokens, moe_topk]
    // ------------------------------------------------------------------------
    inline void record_moe_topk(int moe_ord,
                                int n_tokens,
                                const int32_t* topk_ids) noexcept {
        if (!enabled_) return;
        record_moe_topk_impl(moe_ord, n_tokens, topk_ids);
    }

    // Atomically writes <dir>/audit_summary.json (safe to call mid-run).
    inline bool flush_summary_json() noexcept {
        if (!enabled_) return false;
        return flush_summary_json_impl(false);
    }

    // Atomically writes all <dir>/dsa_layer_<L>.cv6 + <dir>/audit_summary.json.
    inline bool flush_all() noexcept {
        if (!enabled_) return false;
        return flush_all_impl(false);
    }

    // Finalizes and writes all binary + summary files atomically, then disables.
    inline bool close() noexcept {
        if (!enabled_) return true;
        const bool ok = flush_all_impl(true);
        enabled_ = false;
        state_.reset();
        return ok;
    }

    // Read-only diagnostic inspection helpers (useful for tests & monitoring).
    uint64_t invalid_call_count() const noexcept {
        if (!enabled_ || !state_) return 0u;
        return state_->invalid_calls.load(std::memory_order_relaxed);
    }

private:
    struct DsaLayerState {
        std::mutex mu;
        uint32_t layer_ord = 0u;
        uint32_t block_idx = 0u;

        // Sampling state
        audit_detail::SplitMix64 key_rng;
        audit_detail::SplitMix64 query_rng;
        audit_detail::SplitMix64 kth_rng;

        uint64_t total_ctx_tokens_seen = 0u;
        uint64_t total_queries_seen    = 0u;
        uint64_t nan_inf_sanitized     = 0u;

        // Compact KV storage (flat row-major arrays indexed by slot in [0, stored_kv))
        std::vector<int32_t>  kv_positions; // [stored_kv]
        std::vector<uint16_t> idx_k_q16;    // [stored_kv * idx_dim]
        std::vector<uint16_t> k_q16;        // [stored_kv * kv_dim]
        std::vector<uint16_t> v_q16;        // [stored_kv * kv_dim]

        // Compact Query storage
        std::vector<int32_t>  query_ordinals; // [stored_q]
        std::vector<uint16_t> idx_q_q16;      // [stored_q * idx_heads * idx_dim]
        std::vector<float>    idx_w_f32;      // [stored_q * idx_heads]
        std::vector<uint16_t> attn_q_q16;     // [stored_q * n_heads * head_dim]

        // Exact 0-Plateau tracking
        uint64_t kth_total_count        = 0u;
        uint64_t zero_plateau_count     = 0u;
        uint64_t kth_nan_inf_skipped    = 0u;
        audit_detail::WelfordStats kth_stats;
        std::vector<float> kth_samples;
    };

    struct MoeWindowTracker {
        uint32_t M = 1u;
        uint32_t active_unique = 0u;
        std::vector<uint16_t> counts; // [num_experts] (unused when M == 1)
        std::array<uint32_t, kCoreV6MoeHistBuckets> cur_hist{};
        std::array<uint64_t, kCoreV6MoeHistBuckets> total_hist{};
        audit_detail::WelfordStats u_stats;

        void init(uint32_t window_m, uint32_t num_experts) {
            M = window_m;
            active_unique = 0u;
            cur_hist.fill(0u);
            total_hist.fill(0u);
            u_stats = audit_detail::WelfordStats{};
            if (M > 1u) {
                counts.assign(num_experts, 0u);
            } else {
                counts.clear();
            }
        }
    };

    struct MoeLayerState {
        std::mutex mu;
        uint64_t tokens_seen = 0u;
        uint64_t invalid_expert_ids = 0u;
        std::vector<uint64_t> expert_total_hits; // [num_experts]

        // Ring buffer of last kCoreV6MoeMaxWindow tokens' deduplicated experts
        std::vector<int32_t>  ring_ids;   // [kCoreV6MoeMaxWindow * moe_topk]
        std::array<uint8_t, kCoreV6MoeMaxWindow> ring_lens{};
        std::array<MoeWindowTracker, kCoreV6MoeWindowSizes.size()> windows;

        void init(uint32_t num_experts, uint32_t moe_topk) {
            tokens_seen = 0u;
            invalid_expert_ids = 0u;
            expert_total_hits.assign(num_experts, 0u);
            ring_ids.assign(static_cast<size_t>(kCoreV6MoeMaxWindow) * moe_topk, -1);
            ring_lens.fill(0u);
            for (size_t i = 0; i < kCoreV6MoeWindowSizes.size(); ++i) {
                windows[i].init(kCoreV6MoeWindowSizes[i], num_experts);
            }
        }
    };

    struct State {
        CoreV6AuditConfig cfg;
        std::filesystem::path dump_dir;
        uint32_t kv_dim      = 0u;
        uint32_t idx_q_dim   = 0u;
        uint32_t attn_q_dim  = 0u;
        uint32_t kv_stride   = 0u; // 0 = reservoir, >= 1 = strided

        std::atomic<uint64_t> invalid_calls{0u};
        std::atomic<uint64_t> write_seq{1u};

        std::vector<std::unique_ptr<DsaLayerState>> dsa_layers;

        std::mutex gdp_mu;
        std::vector<audit_detail::WelfordStats> gdp_heads; // [num_gdp_layers * gdp_heads]
        uint64_t gdp_nan_inf_skipped = 0u;

        std::vector<std::unique_ptr<MoeLayerState>> moe_layers;

        std::mutex flush_mu;

        explicit State(const CoreV6AuditConfig& c)
            : cfg(c),
              dump_dir(c.dump_dir),
              kv_dim(c.n_kv_heads * c.head_dim),
              idx_q_dim(c.idx_heads * c.idx_dim),
              attn_q_dim(c.n_heads * c.head_dim) {
            if (cfg.strided_kv_sampling) {
                kv_stride = std::max<uint32_t>(
                    1u, (cfg.max_ctx_tokens + cfg.max_kv_tokens - 1u) / cfg.max_kv_tokens);
            } else {
                kv_stride = 0u;
            }

            dsa_layers.reserve(cfg.num_dsa_layers);
            for (uint32_t l = 0u; l < cfg.num_dsa_layers; ++l) {
                auto ls = std::make_unique<DsaLayerState>();
                ls->layer_ord = l;
                ls->block_idx = (l < cfg.dsa_block_indices.size())
                                    ? cfg.dsa_block_indices[l]
                                    : l;
                ls->key_rng   = audit_detail::SplitMix64(0xC06E100000000001ULL + l * 0x9E3779B97F4A7C15ULL);
                ls->query_rng = audit_detail::SplitMix64(0xC06E200000000001ULL + l * 0x9E3779B97F4A7C15ULL);
                ls->kth_rng   = audit_detail::SplitMix64(0xC06E300000000001ULL + l * 0x9E3779B97F4A7C15ULL);
                dsa_layers.push_back(std::move(ls));
            }

            gdp_heads.resize(static_cast<size_t>(cfg.num_gdp_layers) * cfg.gdp_heads);

            moe_layers.reserve(cfg.num_moe_layers);
            for (uint32_t m = 0u; m < cfg.num_moe_layers; ++m) {
                auto ms = std::make_unique<MoeLayerState>();
                ms->init(cfg.num_experts, cfg.moe_topk);
                moe_layers.push_back(std::move(ms));
            }
        }
    };

    void record_dsa_keys_impl(int layer_ord,
                              int64_t pos_start,
                              int n_tokens,
                              const float* idx_k_f32,
                              const float* k_f32,
                              const float* v_f32) noexcept {
        if (!state_) return;
        const auto& cfg = state_->cfg;
        if (layer_ord < 0 || static_cast<uint32_t>(layer_ord) >= cfg.num_dsa_layers ||
            pos_start < 0 || n_tokens <= 0 || !idx_k_f32 || !k_f32 || !v_f32) {
            state_->invalid_calls.fetch_add(1u, std::memory_order_relaxed);
            return;
        }
        try {
            auto& ls = *state_->dsa_layers[static_cast<size_t>(layer_ord)];
            std::lock_guard<std::mutex> lock(ls.mu);

            const size_t idx_dim = cfg.idx_dim;
            const size_t kv_dim  = state_->kv_dim;
            const bool   use_bf16 = cfg.use_bf16;

            for (int t = 0; t < n_tokens; ++t) {
                if (ls.total_ctx_tokens_seen >= cfg.max_ctx_tokens) {
                    break;
                }
                const uint64_t seen_idx = ls.total_ctx_tokens_seen++;
                const int64_t pos64 = pos_start + static_cast<int64_t>(t);
                const int32_t pos32 = (pos64 > static_cast<int64_t>(std::numeric_limits<int32_t>::max()))
                                          ? std::numeric_limits<int32_t>::max()
                                          : static_cast<int32_t>(pos64);

                size_t slot = 0u;
                bool keep = false;
                const size_t cur_size = ls.kv_positions.size();
                if (state_->kv_stride > 0u) {
                    // Strided sampling mode
                    if ((seen_idx % state_->kv_stride) == 0u && cur_size < cfg.max_kv_tokens) {
                        slot = cur_size;
                        keep = true;
                    }
                } else {
                    // Unbiased Algorithm R reservoir sampling
                    if (cur_size < cfg.max_kv_tokens) {
                        slot = cur_size;
                        keep = true;
                    } else {
                        const uint64_t j = ls.key_rng.next() % (seen_idx + 1u);
                        if (j < cfg.max_kv_tokens) {
                            slot = static_cast<size_t>(j);
                            keep = true;
                        }
                    }
                }

                if (!keep) continue;

                if (slot == cur_size) {
                    ls.kv_positions.push_back(pos32);
                    ls.idx_k_q16.resize((cur_size + 1u) * idx_dim);
                    ls.k_q16.resize((cur_size + 1u) * kv_dim);
                    ls.v_q16.resize((cur_size + 1u) * kv_dim);
                } else {
                    ls.kv_positions[slot] = pos32;
                }

                const float* src_idx = idx_k_f32 + static_cast<size_t>(t) * idx_dim;
                const float* src_k   = k_f32     + static_cast<size_t>(t) * kv_dim;
                const float* src_v   = v_f32     + static_cast<size_t>(t) * kv_dim;
                uint16_t* dst_idx = ls.idx_k_q16.data() + slot * idx_dim;
                uint16_t* dst_k   = ls.k_q16.data()     + slot * kv_dim;
                uint16_t* dst_v   = ls.v_q16.data()     + slot * kv_dim;

                for (size_t d = 0; d < idx_dim; ++d) {
                    dst_idx[d] = audit_detail::encode_f16_or_bf16(
                        src_idx[d], use_bf16, &ls.nan_inf_sanitized);
                }
                for (size_t d = 0; d < kv_dim; ++d) {
                    dst_k[d] = audit_detail::encode_f16_or_bf16(
                        src_k[d], use_bf16, &ls.nan_inf_sanitized);
                    dst_v[d] = audit_detail::encode_f16_or_bf16(
                        src_v[d], use_bf16, &ls.nan_inf_sanitized);
                }
            }
        } catch (...) {
            state_->invalid_calls.fetch_add(1u, std::memory_order_relaxed);
        }
    }

    void record_dsa_queries_impl(int layer_ord,
                                 int n_q,
                                 const float* idx_q_f32,
                                 const float* idx_w_f32,
                                 const float* attn_q_f32) noexcept {
        if (!state_) return;
        const auto& cfg = state_->cfg;
        if (layer_ord < 0 || static_cast<uint32_t>(layer_ord) >= cfg.num_dsa_layers ||
            n_q <= 0 || !idx_q_f32 || !idx_w_f32 || !attn_q_f32) {
            state_->invalid_calls.fetch_add(1u, std::memory_order_relaxed);
            return;
        }
        try {
            auto& ls = *state_->dsa_layers[static_cast<size_t>(layer_ord)];
            std::lock_guard<std::mutex> lock(ls.mu);

            const size_t idx_q_dim  = state_->idx_q_dim;
            const size_t idx_w_dim  = cfg.idx_heads;
            const size_t attn_q_dim = state_->attn_q_dim;
            const bool   use_bf16   = cfg.use_bf16;

            for (int q = 0; q < n_q; ++q) {
                const uint64_t seen_idx = ls.total_queries_seen++;
                const int32_t ord32 = (seen_idx > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()))
                                          ? std::numeric_limits<int32_t>::max()
                                          : static_cast<int32_t>(seen_idx);

                size_t slot = 0u;
                bool keep = false;
                const size_t cur_size = ls.query_ordinals.size();
                if (cur_size < cfg.max_queries) {
                    slot = cur_size;
                    keep = true;
                } else {
                    const uint64_t j = ls.query_rng.next() % (seen_idx + 1u);
                    if (j < cfg.max_queries) {
                        slot = static_cast<size_t>(j);
                        keep = true;
                    }
                }
                if (!keep) continue;

                if (slot == cur_size) {
                    ls.query_ordinals.push_back(ord32);
                    ls.idx_q_q16.resize((cur_size + 1u) * idx_q_dim);
                    ls.idx_w_f32.resize((cur_size + 1u) * idx_w_dim);
                    ls.attn_q_q16.resize((cur_size + 1u) * attn_q_dim);
                } else {
                    ls.query_ordinals[slot] = ord32;
                }

                const float* src_iq = idx_q_f32  + static_cast<size_t>(q) * idx_q_dim;
                const float* src_iw = idx_w_f32  + static_cast<size_t>(q) * idx_w_dim;
                const float* src_aq = attn_q_f32 + static_cast<size_t>(q) * attn_q_dim;

                uint16_t* dst_iq = ls.idx_q_q16.data()  + slot * idx_q_dim;
                float*    dst_iw = ls.idx_w_f32.data()  + slot * idx_w_dim;
                uint16_t* dst_aq = ls.attn_q_q16.data() + slot * attn_q_dim;

                for (size_t d = 0; d < idx_q_dim; ++d) {
                    dst_iq[d] = audit_detail::encode_f16_or_bf16(
                        src_iq[d], use_bf16, &ls.nan_inf_sanitized);
                }
                for (size_t h = 0; h < idx_w_dim; ++h) {
                    dst_iw[h] = audit_detail::sanitize_f32(src_iw[h], &ls.nan_inf_sanitized);
                }
                for (size_t d = 0; d < attn_q_dim; ++d) {
                    dst_aq[d] = audit_detail::encode_f16_or_bf16(
                        src_aq[d], use_bf16, &ls.nan_inf_sanitized);
                }
            }
        } catch (...) {
            state_->invalid_calls.fetch_add(1u, std::memory_order_relaxed);
        }
    }

    void record_dsa_zero_plateau_impl(int layer_ord,
                                      int n_q,
                                      const float* kth_scores_f32) noexcept {
        if (!state_) return;
        const auto& cfg = state_->cfg;
        if (layer_ord < 0 || static_cast<uint32_t>(layer_ord) >= cfg.num_dsa_layers ||
            n_q <= 0 || !kth_scores_f32) {
            state_->invalid_calls.fetch_add(1u, std::memory_order_relaxed);
            return;
        }
        try {
            auto& ls = *state_->dsa_layers[static_cast<size_t>(layer_ord)];
            std::lock_guard<std::mutex> lock(ls.mu);

            for (int i = 0; i < n_q; ++i) {
                const float s = kth_scores_f32[i];
                if (!std::isfinite(s)) {
                    ++ls.kth_nan_inf_skipped;
                    continue;
                }
                const uint64_t seen_idx = ls.kth_total_count++;
                if (s <= 0.0f) {
                    ++ls.zero_plateau_count;
                }
                ls.kth_stats.update(static_cast<double>(s));

                if (cfg.max_kth_samples > 0u) {
                    if (ls.kth_samples.size() < cfg.max_kth_samples) {
                        ls.kth_samples.push_back(s);
                    } else {
                        const uint64_t j = ls.kth_rng.next() % (seen_idx + 1u);
                        if (j < cfg.max_kth_samples) {
                            ls.kth_samples[static_cast<size_t>(j)] = s;
                        }
                    }
                }
            }
        } catch (...) {
            state_->invalid_calls.fetch_add(1u, std::memory_order_relaxed);
        }
    }

    void record_gdp_beta_impl(int gdp_ord,
                              int n_tokens,
                              const float* beta_h3_f32,
                              int householder_steps) noexcept {
        if (!state_) return;
        const auto& cfg = state_->cfg;
        const uint32_t h_steps = (householder_steps > 0)
                                     ? static_cast<uint32_t>(householder_steps)
                                     : cfg.gdp_householder;
        if (gdp_ord < 0 || static_cast<uint32_t>(gdp_ord) >= cfg.num_gdp_layers ||
            n_tokens <= 0 || !beta_h3_f32 || h_steps == 0u) {
            state_->invalid_calls.fetch_add(1u, std::memory_order_relaxed);
            return;
        }
        try {
            std::lock_guard<std::mutex> lock(state_->gdp_mu);
            const size_t base_head = static_cast<size_t>(gdp_ord) * cfg.gdp_heads;
            for (int t = 0; t < n_tokens; ++t) {
                const size_t tok_off = static_cast<size_t>(t) * cfg.gdp_heads * h_steps;
                for (uint32_t h = 0u; h < cfg.gdp_heads; ++h) {
                    auto& st = state_->gdp_heads[base_head + h];
                    const size_t head_off = tok_off + static_cast<size_t>(h) * h_steps;
                    for (uint32_t r = 0u; r < h_steps; ++r) {
                        const float v = beta_h3_f32[head_off + r];
                        if (!std::isfinite(v)) {
                            ++state_->gdp_nan_inf_skipped;
                            continue;
                        }
                        st.update(static_cast<double>(v));
                    }
                }
            }
        } catch (...) {
            state_->invalid_calls.fetch_add(1u, std::memory_order_relaxed);
        }
    }

    void record_moe_topk_impl(int moe_ord,
                              int n_tokens,
                              const int32_t* topk_ids) noexcept {
        if (!state_) return;
        const auto& cfg = state_->cfg;
        if (moe_ord < 0 || static_cast<uint32_t>(moe_ord) >= cfg.num_moe_layers ||
            n_tokens <= 0 || !topk_ids) {
            state_->invalid_calls.fetch_add(1u, std::memory_order_relaxed);
            return;
        }
        try {
            auto& ms = *state_->moe_layers[static_cast<size_t>(moe_ord)];
            std::lock_guard<std::mutex> lock(ms.mu);

            const uint32_t num_experts = cfg.num_experts;
            const uint32_t k_e = cfg.moe_topk;
            std::vector<int32_t> unique_tok;
            unique_tok.reserve(k_e);

            for (int t = 0; t < n_tokens; ++t) {
                const int32_t* row = topk_ids + static_cast<size_t>(t) * k_e;
                unique_tok.clear();

                // Deduplicate and bounds-check this token's active expert IDs.
                for (uint32_t k = 0u; k < k_e; ++k) {
                    const int32_t eid = row[k];
                    if (eid < 0 || static_cast<uint32_t>(eid) >= num_experts) {
                        ++ms.invalid_expert_ids;
                        continue;
                    }
                    bool dup = false;
                    for (int32_t prev : unique_tok) {
                        if (prev == eid) {
                            dup = true;
                            break;
                        }
                    }
                    if (!dup) {
                        unique_tok.push_back(eid);
                        ++ms.expert_total_hits[static_cast<size_t>(eid)];
                    }
                }

                const uint64_t tok_idx = ms.tokens_seen;
                const uint32_t ring_slot = static_cast<uint32_t>(tok_idx % kCoreV6MoeMaxWindow);

                // Update every sliding window M in {1, 2, 4, 7, 8, 16, 32, 64}.
                for (size_t w = 0; w < kCoreV6MoeWindowSizes.size(); ++w) {
                    auto& wt = ms.windows[w];
                    const uint32_t M = wt.M;

                    if (M == 1u) {
                        const uint32_t u1 = static_cast<uint32_t>(unique_tok.size());
                        wt.u_stats.update(static_cast<double>(u1));
                        wt.total_hist[0] += u1; // every active expert in M=1 has m_e == 1
                        continue;
                    }

                    // Expire token (tok_idx - M) before overwriting ring_slot
                    if (tok_idx >= M) {
                        const uint32_t old_slot = static_cast<uint32_t>((tok_idx - M) % kCoreV6MoeMaxWindow);
                        const uint8_t old_len = ms.ring_lens[old_slot];
                        const int32_t* old_ids = ms.ring_ids.data() + static_cast<size_t>(old_slot) * k_e;
                        for (uint8_t i = 0u; i < old_len; ++i) {
                            const size_t e = static_cast<size_t>(old_ids[i]);
                            const uint32_t prev_c = wt.counts[e];
                            if (prev_c > 0u) {
                                --wt.cur_hist[audit_detail::moe_occupancy_bucket(prev_c)];
                                const uint32_t next_c = prev_c - 1u;
                                wt.counts[e] = static_cast<uint16_t>(next_c);
                                if (next_c == 0u) {
                                    --wt.active_unique;
                                } else {
                                    ++wt.cur_hist[audit_detail::moe_occupancy_bucket(next_c)];
                                }
                            }
                        }
                    }

                    // Insert current token's unique experts
                    for (int32_t eid : unique_tok) {
                        const size_t e = static_cast<size_t>(eid);
                        const uint32_t prev_c = wt.counts[e];
                        if (prev_c == 0u) {
                            ++wt.active_unique;
                        } else {
                            --wt.cur_hist[audit_detail::moe_occupancy_bucket(prev_c)];
                        }
                        const uint32_t next_c = prev_c + 1u;
                        wt.counts[e] = static_cast<uint16_t>(next_c);
                        ++wt.cur_hist[audit_detail::moe_occupancy_bucket(next_c)];
                    }

                    // Record complete window once at least M tokens have been seen
                    if (tok_idx + 1u >= M) {
                        wt.u_stats.update(static_cast<double>(wt.active_unique));
                        for (size_t b = 0; b < kCoreV6MoeHistBuckets; ++b) {
                            wt.total_hist[b] += wt.cur_hist[b];
                        }
                    }
                }

                // Store current token into ring buffer after expiring old tokens
                const uint8_t ulen = static_cast<uint8_t>(std::min<size_t>(unique_tok.size(), 255u));
                ms.ring_lens[ring_slot] = ulen;
                int32_t* dst = ms.ring_ids.data() + static_cast<size_t>(ring_slot) * k_e;
                for (uint8_t i = 0u; i < ulen; ++i) {
                    dst[i] = unique_tok[i];
                }
                ++ms.tokens_seen;
            }
        } catch (...) {
            state_->invalid_calls.fetch_add(1u, std::memory_order_relaxed);
        }
    }

    bool write_dsa_layer_binary_locked(const DsaLayerState& ls, bool finalized) noexcept {
        try {
            const auto& cfg = state_->cfg;
            const size_t idx_dim    = cfg.idx_dim;
            const size_t kv_dim     = state_->kv_dim;
            const size_t idx_q_dim  = state_->idx_q_dim;
            const size_t idx_w_dim  = cfg.idx_heads;
            const size_t attn_q_dim = state_->attn_q_dim;

            const size_t n_kv  = ls.kv_positions.size();
            const size_t n_q   = ls.query_ordinals.size();
            const size_t n_kth = ls.kth_samples.size();

            // Build positional sort order for KV tokens (monotonically increasing pos)
            std::vector<size_t> kv_order(n_kv);
            std::iota(kv_order.begin(), kv_order.end(), 0u);
            std::sort(kv_order.begin(), kv_order.end(), [&](size_t a, size_t b) {
                return ls.kv_positions[a] < ls.kv_positions[b];
            });

            // Build ordinal sort order for queries
            std::vector<size_t> q_order(n_q);
            std::iota(q_order.begin(), q_order.end(), 0u);
            std::sort(q_order.begin(), q_order.end(), [&](size_t a, size_t b) {
                return ls.query_ordinals[a] < ls.query_ordinals[b];
            });

            uint32_t record_count = 0u;
            if (n_kv > 0u)  ++record_count;
            if (n_q > 0u)   ++record_count;
            if (n_kth > 0u) ++record_count;

            Cv6FileHeader hdr{};
            hdr.layer_ord             = ls.layer_ord;
            hdr.block_idx             = ls.block_idx;
            hdr.dtype                 = cfg.use_bf16 ? kCv6DtypeBf16 : kCv6DtypeFp16;
            hdr.flags                 = finalized ? kCv6FlagFinalized : 0u;
            hdr.num_dsa_layers        = cfg.num_dsa_layers;
            hdr.n_heads               = cfg.n_heads;
            hdr.n_kv_heads            = cfg.n_kv_heads;
            hdr.head_dim              = cfg.head_dim;
            hdr.idx_heads             = cfg.idx_heads;
            hdr.idx_dim               = cfg.idx_dim;
            hdr.topk                  = cfg.topk;
            hdr.num_gdp_layers        = cfg.num_gdp_layers;
            hdr.gdp_heads             = cfg.gdp_heads;
            hdr.num_moe_layers        = cfg.num_moe_layers;
            hdr.num_experts           = cfg.num_experts;
            hdr.moe_topk              = cfg.moe_topk;
            hdr.total_ctx_tokens_seen = ls.total_ctx_tokens_seen;
            hdr.stored_kv_tokens      = static_cast<uint64_t>(n_kv);
            hdr.total_queries_seen    = ls.total_queries_seen;
            hdr.stored_queries        = static_cast<uint64_t>(n_q);
            hdr.max_ctx_tokens        = cfg.max_ctx_tokens;
            hdr.kv_stride             = state_->kv_stride;
            hdr.record_count          = record_count;

            std::array<uint8_t, kCv6DumpHeaderSize> hdr_bytes{};
            hdr.serialize(hdr_bytes);

            const std::filesystem::path final_path =
                state_->dump_dir / ("dsa_layer_" + std::to_string(ls.layer_ord) + ".cv6");
            const uint64_t seq = state_->write_seq.fetch_add(1u, std::memory_order_relaxed);
            const std::filesystem::path tmp_path =
                state_->dump_dir / ("dsa_layer_" + std::to_string(ls.layer_ord) +
                                    ".cv6.tmp." + std::to_string(seq));

            {
                std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
                if (!ofs.is_open()) return false;

                ofs.write(reinterpret_cast<const char*>(hdr_bytes.data()),
                          static_cast<std::streamsize>(hdr_bytes.size()));
                if (!ofs.good()) return false;

                auto write_rec_hdr = [&](uint32_t tag, uint32_t count, uint64_t payload_bytes) -> bool {
                    std::array<uint8_t, kCv6RecHeaderSize> rh{};
                    audit_detail::put_u32_le(rh.data() + 0u, tag);
                    audit_detail::put_u32_le(rh.data() + 4u, count);
                    audit_detail::put_u64_le(rh.data() + 8u, payload_bytes);
                    ofs.write(reinterpret_cast<const char*>(rh.data()),
                              static_cast<std::streamsize>(rh.size()));
                    return ofs.good();
                };

                // Record 1: DSA Keys (positions, idx_k, k, v)
                if (n_kv > 0u) {
                    const uint64_t payload =
                        static_cast<uint64_t>(n_kv) *
                        (sizeof(int32_t) +
                         sizeof(uint16_t) * (idx_dim + kv_dim + kv_dim));
                    if (!write_rec_hdr(kCv6TagDsaKeys, static_cast<uint32_t>(n_kv), payload)) {
                        return false;
                    }
                    std::vector<int32_t> sorted_pos(n_kv);
                    for (size_t i = 0; i < n_kv; ++i) sorted_pos[i] = ls.kv_positions[kv_order[i]];
                    if (!audit_detail::write_i32_array_le(ofs, sorted_pos.data(), n_kv)) return false;

                    for (size_t i = 0; i < n_kv; ++i) {
                        const uint16_t* row = ls.idx_k_q16.data() + kv_order[i] * idx_dim;
                        if (!audit_detail::write_u16_array_le(ofs, row, idx_dim)) return false;
                    }
                    for (size_t i = 0; i < n_kv; ++i) {
                        const uint16_t* row = ls.k_q16.data() + kv_order[i] * kv_dim;
                        if (!audit_detail::write_u16_array_le(ofs, row, kv_dim)) return false;
                    }
                    for (size_t i = 0; i < n_kv; ++i) {
                        const uint16_t* row = ls.v_q16.data() + kv_order[i] * kv_dim;
                        if (!audit_detail::write_u16_array_le(ofs, row, kv_dim)) return false;
                    }
                }

                // Record 2: DSA Queries (ordinals, idx_q, idx_w, attn_q)
                if (n_q > 0u) {
                    const uint64_t payload =
                        static_cast<uint64_t>(n_q) *
                        (sizeof(int32_t) +
                         sizeof(uint16_t) * idx_q_dim +
                         sizeof(float) * idx_w_dim +
                         sizeof(uint16_t) * attn_q_dim);
                    if (!write_rec_hdr(kCv6TagDsaQueries, static_cast<uint32_t>(n_q), payload)) {
                        return false;
                    }
                    std::vector<int32_t> sorted_ord(n_q);
                    for (size_t i = 0; i < n_q; ++i) sorted_ord[i] = ls.query_ordinals[q_order[i]];
                    if (!audit_detail::write_i32_array_le(ofs, sorted_ord.data(), n_q)) return false;

                    for (size_t i = 0; i < n_q; ++i) {
                        const uint16_t* row = ls.idx_q_q16.data() + q_order[i] * idx_q_dim;
                        if (!audit_detail::write_u16_array_le(ofs, row, idx_q_dim)) return false;
                    }
                    for (size_t i = 0; i < n_q; ++i) {
                        const float* row = ls.idx_w_f32.data() + q_order[i] * idx_w_dim;
                        if (!audit_detail::write_f32_array_le(ofs, row, idx_w_dim)) return false;
                    }
                    for (size_t i = 0; i < n_q; ++i) {
                        const uint16_t* row = ls.attn_q_q16.data() + q_order[i] * attn_q_dim;
                        if (!audit_detail::write_u16_array_le(ofs, row, attn_q_dim)) return false;
                    }
                }

                // Record 3: DSA kth_scores samples
                if (n_kth > 0u) {
                    const uint64_t payload = static_cast<uint64_t>(n_kth) * sizeof(float);
                    if (!write_rec_hdr(kCv6TagDsaKthScores, static_cast<uint32_t>(n_kth), payload)) {
                        return false;
                    }
                    if (!audit_detail::write_f32_array_le(ofs, ls.kth_samples.data(), n_kth)) {
                        return false;
                    }
                }

                ofs.flush();
                if (!ofs.good()) {
                    ofs.close();
                    std::error_code ec_rm;
                    std::filesystem::remove(tmp_path, ec_rm);
                    return false;
                }
            }

            std::error_code ec;
            std::filesystem::rename(tmp_path, final_path, ec);
            if (ec) {
                std::error_code ec_rm;
                std::filesystem::remove(final_path, ec_rm);
                ec.clear();
                std::filesystem::rename(tmp_path, final_path, ec);
                if (ec) {
                    std::filesystem::remove(tmp_path, ec_rm);
                    return false;
                }
            }
            return true;
        } catch (...) {
            return false;
        }
    }

    bool flush_all_impl(bool finalized) noexcept {
        if (!state_) return false;
        std::lock_guard<std::mutex> flush_lock(state_->flush_mu);
        bool ok = true;
        for (uint32_t l = 0u; l < state_->cfg.num_dsa_layers; ++l) {
            auto& ls = *state_->dsa_layers[l];
            std::lock_guard<std::mutex> layer_lock(ls.mu);
            if (!write_dsa_layer_binary_locked(ls, finalized)) {
                ok = false;
            }
        }
        if (!write_summary_json_inner(finalized)) {
            ok = false;
        }
        return ok;
    }

    bool flush_summary_json_impl(bool finalized) noexcept {
        if (!state_) return false;
        std::lock_guard<std::mutex> flush_lock(state_->flush_mu);
        return write_summary_json_inner(finalized);
    }

    bool write_summary_json_inner(bool finalized) noexcept {
        try {
            const auto& cfg = state_->cfg;

            // Snapshot DSA stats
            struct DsaSnap {
                uint32_t layer_ord = 0u;
                uint32_t block_idx = 0u;
                uint64_t total_ctx_tokens_seen = 0u;
                uint64_t stored_kv_tokens = 0u;
                uint64_t total_queries_seen = 0u;
                uint64_t stored_queries = 0u;
                uint64_t nan_inf_sanitized = 0u;
                uint64_t kth_total_count = 0u;
                uint64_t zero_plateau_count = 0u;
                uint64_t kth_nan_inf_skipped = 0u;
                uint64_t kth_sample_count = 0u;
                audit_detail::WelfordStats kth_stats;
                double kth_p5 = 0.0;
                double kth_median = 0.0;
                double kth_p95 = 0.0;
            };
            std::vector<DsaSnap> dsa_snaps(cfg.num_dsa_layers);
            uint64_t total_dsa_nan = 0u;
            uint64_t total_zp_nan = 0u;
            for (uint32_t l = 0u; l < cfg.num_dsa_layers; ++l) {
                auto& ls = *state_->dsa_layers[l];
                std::lock_guard<std::mutex> lock(ls.mu);
                auto& sn = dsa_snaps[l];
                sn.layer_ord             = ls.layer_ord;
                sn.block_idx             = ls.block_idx;
                sn.total_ctx_tokens_seen = ls.total_ctx_tokens_seen;
                sn.stored_kv_tokens      = ls.kv_positions.size();
                sn.total_queries_seen    = ls.total_queries_seen;
                sn.stored_queries        = ls.query_ordinals.size();
                sn.nan_inf_sanitized     = ls.nan_inf_sanitized;
                sn.kth_total_count       = ls.kth_total_count;
                sn.zero_plateau_count    = ls.zero_plateau_count;
                sn.kth_nan_inf_skipped   = ls.kth_nan_inf_skipped;
                sn.kth_sample_count      = ls.kth_samples.size();
                sn.kth_stats             = ls.kth_stats;
                if (!ls.kth_samples.empty()) {
                    sn.kth_p5     = audit_detail::linear_quantile(ls.kth_samples, 0.05);
                    sn.kth_median = audit_detail::linear_quantile(ls.kth_samples, 0.50);
                    sn.kth_p95    = audit_detail::linear_quantile(ls.kth_samples, 0.95);
                }
                total_dsa_nan += ls.nan_inf_sanitized;
                total_zp_nan  += ls.kth_nan_inf_skipped;
            }

            // Snapshot GDP-H3 stats
            std::vector<audit_detail::WelfordStats> gdp_snap;
            uint64_t gdp_nan = 0u;
            {
                std::lock_guard<std::mutex> lock(state_->gdp_mu);
                gdp_snap = state_->gdp_heads;
                gdp_nan  = state_->gdp_nan_inf_skipped;
            }

            uint32_t gdp_observed = 0u;
            uint32_t gdp_below = 0u;
            double gdp_global_min = std::numeric_limits<double>::infinity();
            double gdp_global_max = -std::numeric_limits<double>::infinity();
            struct FlaggedHead { uint32_t layer; uint32_t head; double mean; double min_v; double max_v; uint64_t count; };
            std::vector<FlaggedHead> flagged_gdp;
            for (uint32_t l = 0u; l < cfg.num_gdp_layers; ++l) {
                for (uint32_t h = 0u; h < cfg.gdp_heads; ++h) {
                    const auto& st = gdp_snap[static_cast<size_t>(l) * cfg.gdp_heads + h];
                    if (st.count == 0u) continue;
                    ++gdp_observed;
                    if (st.mean < gdp_global_min) gdp_global_min = st.mean;
                    if (st.mean > gdp_global_max) gdp_global_max = st.mean;
                    if (st.mean < cfg.gdp_beta_alert_thresh) {
                        ++gdp_below;
                        flagged_gdp.push_back(FlaggedHead{l, h, st.mean, st.min_val, st.max_val, st.count});
                    }
                }
            }

            // Snapshot MoE stats
            struct MoeWinSnap {
                uint32_t M = 1u;
                audit_detail::WelfordStats u_stats;
                std::array<uint64_t, kCoreV6MoeHistBuckets> total_hist{};
            };
            struct MoeLayerSnap {
                uint32_t moe_ord = 0u;
                uint64_t tokens_seen = 0u;
                uint64_t invalid_expert_ids = 0u;
                uint32_t active_experts_ever = 0u;
                uint32_t dead_experts = 0u;
                std::array<MoeWinSnap, kCoreV6MoeWindowSizes.size()> windows;
            };
            std::vector<MoeLayerSnap> moe_snaps(cfg.num_moe_layers);
            uint64_t total_moe_invalid_eids = 0u;
            std::array<uint64_t, kCoreV6MoeWindowSizes.size()> agg_win_count{};
            std::array<double,   kCoreV6MoeWindowSizes.size()> agg_u_sum{};
            std::array<double,   kCoreV6MoeWindowSizes.size()> agg_u_sq_sum{};
            std::array<double,   kCoreV6MoeWindowSizes.size()> agg_u_min{};
            std::array<double,   kCoreV6MoeWindowSizes.size()> agg_u_max{};
            agg_u_min.fill(std::numeric_limits<double>::infinity());
            agg_u_max.fill(-std::numeric_limits<double>::infinity());
            std::array<std::array<uint64_t, kCoreV6MoeHistBuckets>, kCoreV6MoeWindowSizes.size()> agg_hist{};
            double total_moe_tokens_sum = 0.0;

            for (uint32_t m = 0u; m < cfg.num_moe_layers; ++m) {
                auto& ms = *state_->moe_layers[m];
                std::lock_guard<std::mutex> lock(ms.mu);
                auto& sn = moe_snaps[m];
                sn.moe_ord = m;
                sn.tokens_seen = ms.tokens_seen;
                sn.invalid_expert_ids = ms.invalid_expert_ids;
                total_moe_invalid_eids += ms.invalid_expert_ids;
                total_moe_tokens_sum += static_cast<double>(ms.tokens_seen);
                uint32_t active_ever = 0u;
                for (uint64_t h : ms.expert_total_hits) {
                    if (h > 0u) ++active_ever;
                }
                sn.active_experts_ever = active_ever;
                sn.dead_experts = cfg.num_experts - active_ever;

                for (size_t w = 0; w < kCoreV6MoeWindowSizes.size(); ++w) {
                    const auto& wt = ms.windows[w];
                    sn.windows[w].M = wt.M;
                    sn.windows[w].u_stats = wt.u_stats;
                    sn.windows[w].total_hist = wt.total_hist;
                    if (wt.u_stats.count > 0u) {
                        const double n = static_cast<double>(wt.u_stats.count);
                        agg_win_count[w] += wt.u_stats.count;
                        agg_u_sum[w] += wt.u_stats.mean * n;
                        agg_u_sq_sum[w] += wt.u_stats.m2 + n * wt.u_stats.mean * wt.u_stats.mean;
                        if (wt.u_stats.min_val < agg_u_min[w]) agg_u_min[w] = wt.u_stats.min_val;
                        if (wt.u_stats.max_val > agg_u_max[w]) agg_u_max[w] = wt.u_stats.max_val;
                        for (size_t b = 0; b < kCoreV6MoeHistBuckets; ++b) {
                            agg_hist[w][b] += wt.total_hist[b];
                        }
                    }
                }
            }

            // Emit JSON cleanly
            std::ostringstream oss;
            oss << "{\n";
            oss << "  \"format\": \"CV6DUMP1\",\n";
            oss << "  \"version\": " << kCv6DumpVersion << ",\n";
            oss << "  \"finalized\": " << (finalized ? "true" : "false") << ",\n";
            oss << "  \"dtype\": \"" << (cfg.use_bf16 ? "bf16" : "fp16") << "\",\n";

            // Geometry
            oss << "  \"geometry\": {\n";
            oss << "    \"num_dsa_layers\": " << cfg.num_dsa_layers << ",\n";
            oss << "    \"dsa_block_indices\": [";
            for (size_t i = 0; i < cfg.num_dsa_layers; ++i) {
                if (i > 0u) oss << ", ";
                oss << ((i < cfg.dsa_block_indices.size()) ? cfg.dsa_block_indices[i] : static_cast<uint32_t>(i));
            }
            oss << "],\n";
            oss << "    \"n_heads\": " << cfg.n_heads << ",\n";
            oss << "    \"n_kv_heads\": " << cfg.n_kv_heads << ",\n";
            oss << "    \"head_dim\": " << cfg.head_dim << ",\n";
            oss << "    \"idx_heads\": " << cfg.idx_heads << ",\n";
            oss << "    \"idx_dim\": " << cfg.idx_dim << ",\n";
            oss << "    \"topk\": " << cfg.topk << ",\n";
            oss << "    \"num_gdp_layers\": " << cfg.num_gdp_layers << ",\n";
            oss << "    \"gdp_heads\": " << cfg.gdp_heads << ",\n";
            oss << "    \"gdp_householder\": " << cfg.gdp_householder << ",\n";
            oss << "    \"gdp_qk_dim\": " << kCoreV6GdpQkDim << ",\n";
            oss << "    \"gdp_v_dim\": " << kCoreV6GdpVDim << ",\n";
            oss << "    \"num_moe_layers\": " << cfg.num_moe_layers << ",\n";
            oss << "    \"num_experts\": " << cfg.num_experts << ",\n";
            oss << "    \"moe_topk\": " << cfg.moe_topk << "\n";
            oss << "  },\n";

            // Config
            oss << "  \"config\": {\n";
            oss << "    \"max_ctx_tokens\": " << cfg.max_ctx_tokens << ",\n";
            oss << "    \"max_kv_tokens\": " << cfg.max_kv_tokens << ",\n";
            oss << "    \"max_queries\": " << cfg.max_queries << ",\n";
            oss << "    \"max_kth_samples\": " << cfg.max_kth_samples << ",\n";
            oss << "    \"strided_kv_sampling\": " << (cfg.strided_kv_sampling ? "true" : "false") << ",\n";
            oss << "    \"kv_stride\": " << state_->kv_stride << ",\n";
            oss << "    \"gdp_beta_alert_threshold\": " << audit_detail::json_num(cfg.gdp_beta_alert_thresh) << "\n";
            oss << "  },\n";

            // Diagnostics
            oss << "  \"diagnostics\": {\n";
            oss << "    \"invalid_calls\": " << state_->invalid_calls.load(std::memory_order_relaxed) << ",\n";
            oss << "    \"dsa_nan_inf_sanitized\": " << total_dsa_nan << ",\n";
            oss << "    \"zero_plateau_nan_inf_skipped\": " << total_zp_nan << ",\n";
            oss << "    \"gdp_nan_inf_skipped\": " << gdp_nan << ",\n";
            oss << "    \"moe_invalid_expert_ids\": " << total_moe_invalid_eids << "\n";
            oss << "  },\n";

            // DSA
            oss << "  \"dsa\": {\n";
            oss << "    \"layers\": [\n";
            for (size_t l = 0; l < dsa_snaps.size(); ++l) {
                const auto& sn = dsa_snaps[l];
                const double zp_frac = (sn.kth_total_count > 0u)
                                           ? static_cast<double>(sn.zero_plateau_count) /
                                                 static_cast<double>(sn.kth_total_count)
                                           : 0.0;
                oss << "      {\n";
                oss << "        \"layer_ord\": " << sn.layer_ord << ",\n";
                oss << "        \"block_idx\": " << sn.block_idx << ",\n";
                oss << "        \"binary_file\": \"dsa_layer_" << sn.layer_ord << ".cv6\",\n";
                oss << "        \"total_ctx_tokens_seen\": " << sn.total_ctx_tokens_seen << ",\n";
                oss << "        \"stored_kv_tokens\": " << sn.stored_kv_tokens << ",\n";
                oss << "        \"total_queries_seen\": " << sn.total_queries_seen << ",\n";
                oss << "        \"stored_queries\": " << sn.stored_queries << ",\n";
                oss << "        \"nan_inf_sanitized\": " << sn.nan_inf_sanitized << ",\n";
                oss << "        \"zero_plateau\": {\n";
                oss << "          \"total_queries\": " << sn.kth_total_count << ",\n";
                oss << "          \"zero_plateau_count\": " << sn.zero_plateau_count << ",\n";
                oss << "          \"zero_plateau_fraction\": " << audit_detail::json_num(zp_frac) << ",\n";
                oss << "          \"nan_inf_skipped\": " << sn.kth_nan_inf_skipped << ",\n";
                oss << "          \"sample_count\": " << sn.kth_sample_count << ",\n";
                oss << "          \"min\": " << (sn.kth_total_count > 0u ? audit_detail::json_num(sn.kth_stats.min_val) : "null") << ",\n";
                oss << "          \"p5\": " << (sn.kth_sample_count > 0u ? audit_detail::json_num(sn.kth_p5) : "null") << ",\n";
                oss << "          \"median\": " << (sn.kth_sample_count > 0u ? audit_detail::json_num(sn.kth_median) : "null") << ",\n";
                oss << "          \"p95\": " << (sn.kth_sample_count > 0u ? audit_detail::json_num(sn.kth_p95) : "null") << ",\n";
                oss << "          \"max\": " << (sn.kth_total_count > 0u ? audit_detail::json_num(sn.kth_stats.max_val) : "null") << ",\n";
                oss << "          \"mean\": " << (sn.kth_total_count > 0u ? audit_detail::json_num(sn.kth_stats.mean) : "null") << ",\n";
                oss << "          \"std\": " << (sn.kth_total_count > 0u ? audit_detail::json_num(sn.kth_stats.stddev()) : "null") << "\n";
                oss << "        }\n";
                oss << "      }" << (l + 1u < dsa_snaps.size() ? "," : "") << "\n";
            }
            oss << "    ]\n";
            oss << "  },\n";

            // GDP-H3
            oss << "  \"gdp_h3\": {\n";
            oss << "    \"num_layers\": " << cfg.num_gdp_layers << ",\n";
            oss << "    \"heads_per_layer\": " << cfg.gdp_heads << ",\n";
            oss << "    \"total_heads\": " << (cfg.num_gdp_layers * cfg.gdp_heads) << ",\n";
            oss << "    \"observed_heads\": " << gdp_observed << ",\n";
            oss << "    \"alert_threshold\": " << audit_detail::json_num(cfg.gdp_beta_alert_thresh) << ",\n";
            oss << "    \"heads_below_threshold_count\": " << gdp_below << ",\n";
            oss << "    \"global_beta_min\": " << (gdp_observed > 0u ? audit_detail::json_num(gdp_global_min) : "null") << ",\n";
            oss << "    \"global_beta_max\": " << (gdp_observed > 0u ? audit_detail::json_num(gdp_global_max) : "null") << ",\n";
            oss << "    \"heads_below_threshold\": [";
            for (size_t i = 0; i < flagged_gdp.size(); ++i) {
                if (i > 0u) oss << ", ";
                const auto& f = flagged_gdp[i];
                oss << "{\"gdp_ord\": " << f.layer
                    << ", \"head\": " << f.head
                    << ", \"count\": " << f.count
                    << ", \"mean\": " << audit_detail::json_num(f.mean)
                    << ", \"min\": " << audit_detail::json_num(f.min_v)
                    << ", \"max\": " << audit_detail::json_num(f.max_v) << "}";
            }
            oss << "],\n";
            oss << "    \"heads\": [\n";
            const size_t total_gdp_heads = static_cast<size_t>(cfg.num_gdp_layers) * cfg.gdp_heads;
            for (size_t idx = 0; idx < total_gdp_heads; ++idx) {
                const uint32_t l = static_cast<uint32_t>(idx / cfg.gdp_heads);
                const uint32_t h = static_cast<uint32_t>(idx % cfg.gdp_heads);
                const auto& st = gdp_snap[idx];
                oss << "      {\"gdp_ord\": " << l
                    << ", \"head\": " << h
                    << ", \"count\": " << st.count
                    << ", \"mean\": " << (st.count > 0u ? audit_detail::json_num(st.mean) : "null")
                    << ", \"std\": " << (st.count > 0u ? audit_detail::json_num(st.stddev()) : "null")
                    << ", \"min\": " << (st.count > 0u ? audit_detail::json_num(st.min_val) : "null")
                    << ", \"max\": " << (st.count > 0u ? audit_detail::json_num(st.max_val) : "null")
                    << "}" << (idx + 1u < total_gdp_heads ? "," : "") << "\n";
            }
            oss << "    ]\n";
            oss << "  },\n";

            // MoE
            auto emit_hist_obj = [&](std::ostringstream& s,
                                     uint64_t win_cnt,
                                     double u_mean,
                                     double u_min,
                                     double u_max,
                                     double u_std,
                                     const std::array<uint64_t, kCoreV6MoeHistBuckets>& hist) {
                const uint64_t total_active =
                    hist[0] + hist[1] + hist[2] + hist[3] + hist[4] + hist[5];
                const double le3_frac = (total_active > 0u)
                                            ? static_cast<double>(hist[0] + hist[1] + hist[2]) /
                                                  static_cast<double>(total_active)
                                            : 0.0;
                const double ge8_frac = (total_active > 0u)
                                            ? static_cast<double>(hist[4] + hist[5]) /
                                                  static_cast<double>(total_active)
                                            : 0.0;
                s << "{\"window_count\": " << win_cnt
                  << ", \"u_mean\": " << (win_cnt > 0u ? audit_detail::json_num(u_mean) : "null")
                  << ", \"u_min\": " << (win_cnt > 0u ? audit_detail::json_num(u_min) : "null")
                  << ", \"u_max\": " << (win_cnt > 0u ? audit_detail::json_num(u_max) : "null")
                  << ", \"u_std\": " << (win_cnt > 0u ? audit_detail::json_num(u_std) : "null")
                  << ", \"me_histogram\": ["
                  << hist[0] << ", " << hist[1] << ", " << hist[2] << ", "
                  << hist[3] << ", " << hist[4] << ", " << hist[5] << "]"
                  << ", \"me_total_active_entries\": " << total_active
                  << ", \"me_le3_fraction\": " << audit_detail::json_num(le3_frac)
                  << ", \"me_ge8_fraction\": " << audit_detail::json_num(ge8_frac) << "}";
            };

            oss << "  \"moe\": {\n";
            oss << "    \"num_layers\": " << cfg.num_moe_layers << ",\n";
            oss << "    \"num_experts\": " << cfg.num_experts << ",\n";
            oss << "    \"moe_topk\": " << cfg.moe_topk << ",\n";
            oss << "    \"window_sizes\": [1, 2, 4, 7, 8, 16, 32, 64],\n";
            oss << "    \"occupancy_bucket_labels\": [\"1\", \"2\", \"3\", \"4..7\", \"8..15\", \"16+\"],\n";
            oss << "    \"aggregate\": {\n";
            oss << "      \"tokens_per_layer_mean\": "
                << audit_detail::json_num(total_moe_tokens_sum / static_cast<double>(cfg.num_moe_layers)) << ",\n";
            oss << "      \"windows\": {\n";
            for (size_t w = 0; w < kCoreV6MoeWindowSizes.size(); ++w) {
                const uint32_t M = kCoreV6MoeWindowSizes[w];
                const uint64_t cnt = agg_win_count[w];
                const double mean = (cnt > 0u) ? (agg_u_sum[w] / static_cast<double>(cnt)) : 0.0;
                double var = 0.0;
                if (cnt > 1u) {
                    var = std::max(0.0, agg_u_sq_sum[w] / static_cast<double>(cnt) - mean * mean);
                }
                oss << "        \"" << M << "\": ";
                emit_hist_obj(oss, cnt, mean, agg_u_min[w], agg_u_max[w], std::sqrt(var), agg_hist[w]);
                oss << (w + 1u < kCoreV6MoeWindowSizes.size() ? "," : "") << "\n";
            }
            oss << "      }\n";
            oss << "    },\n";
            oss << "    \"layers\": [\n";
            for (size_t m = 0; m < moe_snaps.size(); ++m) {
                const auto& sn = moe_snaps[m];
                oss << "      {\n";
                oss << "        \"moe_ord\": " << sn.moe_ord << ",\n";
                oss << "        \"tokens_seen\": " << sn.tokens_seen << ",\n";
                oss << "        \"active_experts_ever\": " << sn.active_experts_ever << ",\n";
                oss << "        \"dead_experts\": " << sn.dead_experts << ",\n";
                oss << "        \"invalid_expert_ids\": " << sn.invalid_expert_ids << ",\n";
                oss << "        \"windows\": {\n";
                for (size_t w = 0; w < kCoreV6MoeWindowSizes.size(); ++w) {
                    const auto& ws = sn.windows[w];
                    oss << "          \"" << ws.M << "\": ";
                    emit_hist_obj(oss, ws.u_stats.count, ws.u_stats.mean,
                                  ws.u_stats.min_val, ws.u_stats.max_val,
                                  ws.u_stats.stddev(), ws.total_hist);
                    oss << (w + 1u < kCoreV6MoeWindowSizes.size() ? "," : "") << "\n";
                }
                oss << "        }\n";
                oss << "      }" << (m + 1u < moe_snaps.size() ? "," : "") << "\n";
            }
            oss << "    ]\n";
            oss << "  }\n";
            oss << "}\n";

            const std::string json_str = oss.str();
            const std::filesystem::path summary_path = state_->dump_dir / "audit_summary.json";
            const uint64_t seq = state_->write_seq.fetch_add(1u, std::memory_order_relaxed);
            return audit_detail::write_file_atomic(summary_path, json_str.data(), json_str.size(), seq);
        } catch (...) {
            return false;
        }
    }

    bool enabled_ = false;
    std::unique_ptr<State> state_;
};

} // namespace nemochonk
} // namespace hf
