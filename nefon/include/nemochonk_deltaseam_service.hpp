#pragma once

// ============================================================================
// W4-1: Engine-Side Delta-Seam (NMDSEAM1) & Isolated .mcard K_card Service
//       (Block 7A <-> Studio Block 7B Contract)
// ----------------------------------------------------------------------------
// Standalone pure C++20 header-only service + pure HTTP JSON adapters:
//   - ZERO GPU deps (0 B VRAM, Zero-Unload, zero CUDA/HIP includes)
//   - ZERO fork() / system() / popen()
//   - Thread-safe via internal std::mutex (file I/O, hashing, and container
//     validation run OUTSIDE the mutex to avoid stalling concurrent readers)
//   - Matches Studio Block 7B (`studio/corpus.py`, `studio/db.py`) 1:1 on
//     `corpus_doc_id`, `block_8k_idx`, `block_32k_idx`, `byte_offset`,
//     `sha256`, and the 5-level `blob_taint` lattice (TAINT_ATTACHMENT=3,
//     TAINT_WEB=4).
//   - Enforces the finalized Defect-D6 `.mcard` contract:
//       * m <= 3 active cards per session
//       * k_card = 256 default per card, clamped fairly so total K_card <= 768
//       * K_live in [2048, 4096], strictly disjoint: I_live \cap I_card = {}
//       * eta finite in [0.0, 2.0]; beta_topk finite and bounded
//       * K_card == 0 guarantees bit-exact zero-delta bypass
//     NOTE: `nemochonk_deltaseam_mcard.hpp` now supports
//     `kMaxMcardQuota = 768` and `clamp_eta` in `[0.0, 2.0]`.
//     `block7a_512_compatible` / `block7a_mount_plan_512` remain explicit
//     legacy `512` compatibility telemetry fields.
// ============================================================================

#include "json.hpp"
#include "nemochonk_deltaseam_mcard.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace hf {
namespace nemochonk {
namespace deltaseam_service {

// ----------------------------------------------------------------------------
// Constants (Block 7A + Studio Block 7B + Defect-D6)
// ----------------------------------------------------------------------------

inline constexpr uint32_t kBlock8KTokens              = 8192u;
inline constexpr uint32_t kBlock32KTokens             = deltaseam::kDefaultBlockTokens; // 32768
inline constexpr uint32_t kBlocks8KPer32K             = kBlock32KTokens / kBlock8KTokens; // 4

// 5-level information-flow taint ladder (exact mirror of studio/memory_bank.py).
inline constexpr int kTaintUserTyped                  = 0;
inline constexpr int kTaintLocalTool                  = 1;
inline constexpr int kTaintAssistant                  = 2;
inline constexpr int kTaintAttachment                 = 3; // Mandatory floor for injected blocks
inline constexpr int kTaintWeb                        = 4; // Absorbing top element (TAINT_WEB)

// Defect-D6 isolated .mcard heap constants.
inline constexpr uint8_t kHeapTagLive                 = 0u;
inline constexpr uint8_t kHeapTagMcard                = 1u;
inline constexpr int     kServiceMaxActiveMcards      = deltaseam::kMaxActiveMcards; // 3
inline constexpr int     kServiceDefaultKCardPerCard  = deltaseam::kDefaultMcardQuotaPerCard; // 256
inline constexpr int     kServiceMaxTotalKCard         = 768; // 3 x 256 (finalized Defect-D6 ceiling)
inline constexpr int     kServiceMinLiveTopK          = deltaseam::kLiveTopKDefault; // 2048
inline constexpr int     kServiceMaxLiveTopK          = 4096;
inline constexpr float   kServiceMinEta               = 0.0f;
inline constexpr float   kServiceMaxEta               = 2.0f;
inline constexpr float   kMaxAbsBetaTopK              = 64.0f;

// Bounded host staging defaults (prevents host RAM OOM / DoS).
inline constexpr size_t  kDefaultMaxStagedBlocks      = 16u;
inline constexpr size_t  kDefaultMaxStagedTokens      = 262144u; // 256K tokens
inline constexpr size_t  kDefaultMaxStagedBytes       = 64ULL * 1024ULL * 1024ULL; // 64 MiB
inline constexpr size_t  kDefaultMaxPayloadBytes      = 32ULL * 1024ULL * 1024ULL; // 32 MiB
inline constexpr size_t  kDefaultMaxSessions          = 64u;
inline constexpr uint32_t kDefaultMaxTailTokens       = 16384u;
inline constexpr size_t  kMaxIdentLen                 = 128u;
inline constexpr size_t  kMaxDocBindingsPerSession    = 128u;

// ----------------------------------------------------------------------------
// Pure C++20 Checksums: IEEE CRC32 (ISO 3309) & FIPS 180-4 SHA-256
// ----------------------------------------------------------------------------

inline uint32_t crc32_ieee(const uint8_t* data, size_t len) noexcept {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= static_cast<uint32_t>(data[i]);
        for (int b = 0; b < 8; ++b) {
            const uint32_t mask = 0u - (crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

inline std::string hex_encode_lower(const uint8_t* data, size_t len) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.resize(len * 2u);
    for (size_t i = 0; i < len; ++i) {
        out[i * 2u]      = kHex[(data[i] >> 4) & 0xFu];
        out[i * 2u + 1u] = kHex[data[i] & 0xFu];
    }
    return out;
}

inline std::array<uint8_t, 32> sha256_bytes(const uint8_t* data, size_t len) noexcept {
    static constexpr uint32_t kRoundK[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };
    auto rotr = [](uint32_t x, unsigned n) noexcept -> uint32_t {
        return (x >> n) | (x << (32u - n));
    };
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };

    auto compress = [&](const uint8_t block[64]) noexcept {
        uint32_t w[64]{};
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(block[i * 4 + 3]);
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
            const uint32_t t1 = hh + S1 + ch + kRoundK[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    };

    size_t off = 0;
    while (data != nullptr && off + 64u <= len) {
        compress(data + off);
        off += 64u;
    }
    uint8_t tail[128]{};
    const size_t rem = len - off;
    if (data != nullptr && rem > 0u) {
        std::memcpy(tail, data + off, rem);
    }
    tail[rem] = 0x80u;
    const size_t pad_len = (rem < 56u) ? 64u : 128u;
    const uint64_t bit_len = static_cast<uint64_t>(len) * 8ULL;
    for (int i = 0; i < 8; ++i) {
        tail[pad_len - 1u - static_cast<size_t>(i)] = static_cast<uint8_t>((bit_len >> (i * 8)) & 0xFFULL);
    }
    compress(tail);
    if (pad_len == 128u) {
        compress(tail + 64u);
    }

    std::array<uint8_t, 32> digest{};
    for (int i = 0; i < 8; ++i) {
        digest[i * 4 + 0] = static_cast<uint8_t>((h[i] >> 24) & 0xFFu);
        digest[i * 4 + 1] = static_cast<uint8_t>((h[i] >> 16) & 0xFFu);
        digest[i * 4 + 2] = static_cast<uint8_t>((h[i] >> 8) & 0xFFu);
        digest[i * 4 + 3] = static_cast<uint8_t>(h[i] & 0xFFu);
    }
    return digest;
}

inline std::string sha256_hex(const uint8_t* data, size_t len) {
    const auto d = sha256_bytes(data, len);
    return hex_encode_lower(d.data(), d.size());
}

// ----------------------------------------------------------------------------
// Validation, Path-Traversal Guard & Redaction Helpers
// ----------------------------------------------------------------------------

inline bool is_hex_char(char c) noexcept {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

inline int hex_nibble(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

inline bool normalize_sha256_hex(std::string_view raw, std::string& out_lower) {
    if (raw.size() != 64u) return false;
    std::string norm;
    norm.reserve(64u);
    for (char c : raw) {
        if (!is_hex_char(c)) return false;
        norm.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    out_lower = std::move(norm);
    return true;
}

inline bool decode_hex_bounded(std::string_view hex, size_t max_bytes,
                               std::vector<uint8_t>& out, std::string& err, bool& too_large) {
    too_large = false;
    if ((hex.size() % 2u) != 0u) {
        err = "payload_hex must have even length";
        return false;
    }
    const size_t nbytes = hex.size() / 2u;
    if (nbytes > max_bytes) {
        too_large = true;
        err = "payload_hex exceeds max_payload_bytes";
        return false;
    }
    out.resize(nbytes);
    for (size_t i = 0; i < nbytes; ++i) {
        const int hi = hex_nibble(hex[i * 2u]);
        const int lo = hex_nibble(hex[i * 2u + 1u]);
        if (hi < 0 || lo < 0) {
            err = "payload_hex contains non-hex character";
            out.clear();
            return false;
        }
        out[i] = static_cast<uint8_t>((hi << 4) | lo);
    }
    return true;
}

inline bool is_safe_ident(std::string_view s, size_t max_len = kMaxIdentLen) noexcept {
    if (s.empty() || s.size() > max_len) return false;
    if (s.find("..") != std::string_view::npos) return false;
    for (char c : s) {
        const unsigned char u = static_cast<unsigned char>(c);
        const bool ok = std::isalnum(u) || c == '_' || c == '-' || c == '.' || c == ':' || c == '+';
        if (!ok) return false;
    }
    return true;
}

inline std::string to_lower_ascii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    return out;
}

inline bool has_path_traversal(std::string_view p) noexcept {
    if (p.empty()) return true;
    for (char c : p) {
        if (c == '\0' || static_cast<unsigned char>(c) < 0x20) return true;
    }
    const std::string low = to_lower_ascii(p);
    if (low.find("%2e") != std::string::npos ||
        low.find("%2f") != std::string::npos ||
        low.find("%5c") != std::string::npos ||
        low.find("%00") != std::string::npos) {
        return true;
    }
    // Reject UNC paths (\\server\share or //server/share).
    if (p.size() >= 2u && ((p[0] == '\\' && p[1] == '\\') || (p[0] == '/' && p[1] == '/'))) {
        return true;
    }
    // Reject Windows drive-relative paths such as "C:foo".
    if (p.size() >= 2u && std::isalpha(static_cast<unsigned char>(p[0])) && p[1] == ':') {
        if (p.size() == 2u || (p[2] != '\\' && p[2] != '/')) return true;
    }
    // Reject any ".." path segment across both POSIX and Windows separators.
    size_t pos = 0;
    while ((pos = p.find("..", pos)) != std::string_view::npos) {
        const bool left_sep = (pos == 0u || p[pos - 1u] == '/' || p[pos - 1u] == '\\');
        const bool right_sep = (pos + 2u == p.size() || p[pos + 2u] == '/' || p[pos + 2u] == '\\');
        if (left_sep && right_sep) return true;
        pos += 2u;
    }
    return false;
}

// Basename-only redaction so responses and status_json() NEVER leak full host paths.
inline std::string redact_basename(std::string_view raw_path) {
    if (raw_path.empty()) return "";
    const size_t slash = raw_path.find_last_of("/\\");
    std::string_view base = (slash == std::string_view::npos) ? raw_path : raw_path.substr(slash + 1u);
    std::string clean;
    clean.reserve(std::min<size_t>(base.size(), 96u));
    for (char c : base) {
        if (clean.size() >= 96u) break;
        const unsigned char u = static_cast<unsigned char>(c);
        if (std::isalnum(u) || c == '_' || c == '-' || c == '.') {
            clean.push_back(c);
        }
    }
    return clean;
}

inline bool is_path_within_root(const std::filesystem::path& root,
                                const std::filesystem::path& candidate) noexcept {
    auto it_r = root.begin();
    auto it_c = candidate.begin();
    for (; it_r != root.end(); ++it_r, ++it_c) {
        if (it_c == candidate.end()) return false;
        if (*it_r != *it_c) return false;
    }
    return true;
}

inline bool read_confined_regular_file(
    const std::string& raw_path,
    const std::string& allowed_root_dir,
    size_t max_bytes,
    std::vector<uint8_t>& out_bytes,
    std::string& out_basename,
    int& out_http_status,
    std::string& out_err)
{
    out_bytes.clear();
    out_basename.clear();
    out_http_status = 400;

    if (has_path_traversal(raw_path)) {
        out_err = "path traversal or disallowed path syntax rejected";
        return false;
    }
    if (allowed_root_dir.empty()) {
        out_err = "file path loading rejected: allowed_block_dir is not configured";
        return false;
    }
    if (has_path_traversal(allowed_root_dir)) {
        out_err = "invalid allowed_block_dir configuration";
        return false;
    }

    out_basename = redact_basename(raw_path);
    std::error_code ec;
    const std::filesystem::path root_canon = std::filesystem::weakly_canonical(std::filesystem::path(allowed_root_dir), ec);
    if (ec || root_canon.empty()) {
        out_err = "allowed_block_dir cannot be resolved";
        return false;
    }

    std::filesystem::path req_path(raw_path);
    if (!req_path.is_absolute()) {
        req_path = root_canon / req_path;
    }
    const std::filesystem::path target_canon = std::filesystem::weakly_canonical(req_path, ec);
    if (ec || target_canon.empty() || !is_path_within_root(root_canon, target_canon)) {
        out_err = "path escapes allowed_block_dir";
        return false;
    }

    const auto st = std::filesystem::status(target_canon, ec);
    if (ec || !std::filesystem::is_regular_file(st)) {
        out_err = "target file is missing or not a regular file";
        return false;
    }
    const uintmax_t fsize = std::filesystem::file_size(target_canon, ec);
    if (ec) {
        out_err = "failed to stat target file";
        return false;
    }
    if (fsize > static_cast<uintmax_t>(max_bytes)) {
        out_http_status = 413;
        out_err = "target file exceeds max_payload_bytes";
        return false;
    }

    std::ifstream ifs(target_canon, std::ios::binary);
    if (!ifs) {
        out_err = "failed to open target file";
        return false;
    }
    out_bytes.resize(static_cast<size_t>(fsize));
    if (fsize > 0u) {
        ifs.read(reinterpret_cast<char*>(out_bytes.data()), static_cast<std::streamsize>(fsize));
        if (!ifs || static_cast<size_t>(ifs.gcount()) != static_cast<size_t>(fsize)) {
            out_bytes.clear();
            out_err = "short read on target file";
            return false;
        }
    }
    out_basename = redact_basename(target_canon.filename().string());
    out_http_status = 200;
    return true;
}

// Strict JSON scalar parsers (reject booleans, strings, non-finite floats, fractional ints).
inline bool json_get_i64(const nlohmann::json& obj, const char* key, int64_t& out, bool& present, std::string& err) {
    present = false;
    if (!obj.contains(key) || obj[key].is_null()) return true;
    present = true;
    const auto& v = obj[key];
    if (v.is_number_integer()) {
        out = v.get<int64_t>();
        return true;
    }
    if (v.is_number_unsigned()) {
        const uint64_t u = v.get<uint64_t>();
        if (u > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
            err = std::string(key) + " overflows int64";
            return false;
        }
        out = static_cast<int64_t>(u);
        return true;
    }
    err = std::string(key) + " must be an integer";
    return false;
}

inline bool json_get_u64(const nlohmann::json& obj, const char* key, uint64_t& out, bool& present, std::string& err) {
    present = false;
    if (!obj.contains(key) || obj[key].is_null()) return true;
    present = true;
    const auto& v = obj[key];
    if (v.is_number_unsigned()) {
        out = v.get<uint64_t>();
        return true;
    }
    if (v.is_number_integer()) {
        const int64_t s = v.get<int64_t>();
        if (s < 0) {
            err = std::string(key) + " must be non-negative";
            return false;
        }
        out = static_cast<uint64_t>(s);
        return true;
    }
    err = std::string(key) + " must be an unsigned integer";
    return false;
}

inline bool json_get_finite_float(const nlohmann::json& obj, const char* key, float& out, bool& present, std::string& err) {
    present = false;
    if (!obj.contains(key) || obj[key].is_null()) return true;
    present = true;
    const auto& v = obj[key];
    if (!v.is_number()) {
        err = std::string(key) + " must be a finite number";
        return false;
    }
    const double d = v.get<double>();
    if (!std::isfinite(d)) {
        err = std::string(key) + " must be finite (no NaN/Inf)";
        return false;
    }
    const float f = static_cast<float>(d);
    if (!std::isfinite(f)) {
        err = std::string(key) + " overflows float";
        return false;
    }
    out = f;
    return true;
}

inline bool parse_u32_hex_or_int(const nlohmann::json& v, uint32_t& out) noexcept {
    if (v.is_number_unsigned()) {
        const uint64_t u = v.get<uint64_t>();
        if (u > 0xFFFFFFFFULL) return false;
        out = static_cast<uint32_t>(u);
        return true;
    }
    if (v.is_number_integer()) {
        const int64_t s = v.get<int64_t>();
        if (s < 0 || s > static_cast<int64_t>(0xFFFFFFFFULL)) return false;
        out = static_cast<uint32_t>(s);
        return true;
    }
    if (v.is_string()) {
        std::string s = v.get<std::string>();
        if (s.size() >= 2u && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) s.erase(0, 2u);
        if (s.empty() || s.size() > 8u) return false;
        uint32_t acc = 0;
        for (char c : s) {
            const int n = hex_nibble(c);
            if (n < 0) return false;
            acc = (acc << 4) | static_cast<uint32_t>(n);
        }
        out = acc;
        return true;
    }
    return false;
}

inline bool parse_u64_hex_or_int(const nlohmann::json& v, uint64_t& out) noexcept {
    if (v.is_number_unsigned()) {
        out = v.get<uint64_t>();
        return true;
    }
    if (v.is_number_integer()) {
        const int64_t s = v.get<int64_t>();
        if (s < 0) return false;
        out = static_cast<uint64_t>(s);
        return true;
    }
    if (v.is_string()) {
        std::string s = v.get<std::string>();
        if (s.size() >= 2u && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) s.erase(0, 2u);
        if (s.empty() || s.size() > 16u) return false;
        uint64_t acc = 0;
        for (char c : s) {
            const int n = hex_nibble(c);
            if (n < 0) return false;
            acc = (acc << 4) | static_cast<uint64_t>(n);
        }
        out = acc;
        return true;
    }
    return false;
}

inline bool verify_disjoint_heaps_d6(
    const std::vector<int32_t>& live_indices,
    const std::vector<int32_t>& card_indices,
    int k_live_max = kServiceMaxLiveTopK,
    int k_card_max = kServiceMaxTotalKCard) noexcept
{
    if (k_live_max < 0 || k_card_max < 0 || k_card_max > kServiceMaxTotalKCard) return false;
    if (static_cast<int>(live_indices.size()) > k_live_max) return false;
    if (static_cast<int>(card_indices.size()) > k_card_max) return false;

    std::unordered_set<int32_t> live_set;
    live_set.reserve(live_indices.size() * 2u + 8u);
    for (int32_t id : live_indices) {
        if (id < 0 || !live_set.insert(id).second) return false;
    }
    std::unordered_set<int32_t> card_set;
    card_set.reserve(card_indices.size() * 2u + 8u);
    for (int32_t id : card_indices) {
        if (id < 0 || !card_set.insert(id).second) return false;
        if (live_set.find(id) != live_set.end()) return false;
    }
    return true;
}

// ----------------------------------------------------------------------------
// Configuration & Data Types
// ----------------------------------------------------------------------------

struct DeltaSeamServiceConfig {
    // Feature gates (default from env: NEFON_DELTA_SEAM_INJECT / NEFON_MCARD_ISOLATED_HEAP).
    bool        delta_seam_enabled          = false;
    bool        mcard_enabled               = false;

    // Optional root directory confining kv_block_path / mcard_path reads.
    // Empty => file-path loading fails closed (inline payload_hex still works).
    std::string allowed_block_dir;

    // Optional expected model fingerprint & Anchor_16 hash for container validation.
    uint64_t    expected_model_fingerprint  = 0ULL;
    bool        enforce_model_fingerprint   = false;
    uint64_t    expected_anchor16_hash      = 0ULL;
    bool        enforce_anchor16_hash       = false;

    // Strict Core v6 NMDSEAM1 geometry & Last-4K invariant.
    bool        strict_core_v6_geometry     = true;
    bool        enforce_last_4k_tail        = true;
    uint32_t    default_seam_w              = deltaseam::kDefaultSeamW; // 32
    uint32_t    default_last_tail_tokens    = deltaseam::kLast4KTailTokens; // 4096
    uint32_t    max_tail_tokens             = kDefaultMaxTailTokens;

    // Bounded host staging & request caps.
    size_t      max_staged_blocks_per_session = kDefaultMaxStagedBlocks;
    size_t      max_staged_tokens_per_session = kDefaultMaxStagedTokens;
    size_t      max_staged_bytes_per_session  = kDefaultMaxStagedBytes;
    size_t      max_payload_bytes             = kDefaultMaxPayloadBytes;
    size_t      max_sessions                  = kDefaultMaxSessions;

    // Defect-D6 isolated .mcard heap limits.
    int         default_k_live              = kServiceMinLiveTopK; // 2048
    int         max_total_k_card            = kServiceMaxTotalKCard; // 768 (hard ceiling 768)
    int         max_active_mcards           = kServiceMaxActiveMcards; // 3

    static DeltaSeamServiceConfig from_env() noexcept {
        DeltaSeamServiceConfig cfg;
        cfg.delta_seam_enabled = deltaseam::parse_delta_seam_inject_env();
        cfg.mcard_enabled      = deltaseam::parse_mcard_isolated_heap_env();
        return cfg;
    }
};

struct DeltaSeamHttpResponse {
    int            http_status = 200;
    nlohmann::json body        = nlohmann::json::object();
};

struct DeltaSeamInjectResult {
    int            http_status       = 200;
    nlohmann::json body              = nlohmann::json::object();
    std::string    staged_block_id;
    double         estimated_ttft_ms = 0.0;
    bool           zero_unload       = true;
    bool           accepted          = false;
    bool           noop_bypass       = false;
    int            effective_taint   = kTaintAttachment;
};

struct StagedBlockRecord {
    std::string                    staged_block_id;
    std::string                    corpus_doc_id;
    std::string                    sha256;
    std::string                    payload_sha256;
    std::string                    source_basename; // Redacted basename only!
    uint64_t                       byte_offset        = 0;
    int64_t                        block_32k_idx      = 0;
    int64_t                        block_8k_idx       = 0;
    uint32_t                       block_tokens       = 0;
    uint32_t                       seam_w             = deltaseam::kDefaultSeamW;
    uint32_t                       last_tail_tokens   = deltaseam::kLast4KTailTokens;
    uint64_t                       anchor16_hash      = 0;
    uint64_t                       model_fingerprint  = 0;
    uint32_t                       crc32              = 0;
    size_t                         payload_bytes      = 0;
    int                            blob_taint         = kTaintAttachment;
    bool                           has_nmdseam1       = false;
    bool                           anchor16_verified  = false;
    double                         estimated_ttft_ms  = 0.0;
    deltaseam::DeltaSeamBlockHeader header{};
};

struct AttachedMcardRecord {
    std::string          card_id;
    std::string          title;
    std::string          corpus_doc_id;
    std::string          sha256;
    std::string          source_basename; // Redacted basename only!
    uint64_t             content_hash       = 0;
    uint32_t             original_tokens    = 0;
    uint32_t             anchor_count       = 0;
    int                  requested_k_card   = kServiceDefaultKCardPerCard;
    int                  effective_k_card   = kServiceDefaultKCardPerCard;
    float                eta                = 1.0f; // validated finite in [0.0, 2.0]
    int                  blob_taint         = 0;
    std::vector<float>   beta_topk;         // finite, |b| <= kMaxAbsBetaTopK
    std::vector<int32_t> anchor_slot_ids;   // strictly disjoint from K_live and sibling cards
};

struct ServiceMcardPlan {
    bool                      valid                    = true;
    bool                      zero_delta_bypass        = true; // total_k_card == 0
    bool                      disjoint_from_live       = true; // Defect-D6 invariant
    bool                      block7a_512_compatible   = true; // total_k_card <= 512 && eta <= 1.0
    uint8_t                   heap_tag                 = kHeapTagMcard; // 1 (never 0)
    int                       k_live                   = kServiceMinLiveTopK;
    int                       active_cards             = 0;
    int                       total_k_card             = 0;
    std::vector<AttachedMcardRecord> cards;
    deltaseam::McardMountPlan block7a_mount_plan_512{};
    deltaseam::McardManifest  manifest{};
};

// ----------------------------------------------------------------------------
// DeltaSeamService (Thread-Safe, 0 B VRAM, Zero-Unload)
// ----------------------------------------------------------------------------

class DeltaSeamService {
public:
    explicit DeltaSeamService(DeltaSeamServiceConfig cfg = DeltaSeamServiceConfig::from_env())
        : cfg_(std::move(cfg))
    {
        cfg_.max_total_k_card  = std::clamp(cfg_.max_total_k_card, 0, kServiceMaxTotalKCard);
        cfg_.max_active_mcards = std::clamp(cfg_.max_active_mcards, 0, kServiceMaxActiveMcards);
        cfg_.default_k_live    = std::clamp(cfg_.default_k_live, kServiceMinLiveTopK, kServiceMaxLiveTopK);
        if (!deltaseam::is_valid_seam_w(cfg_.default_seam_w)) {
            cfg_.default_seam_w = deltaseam::kDefaultSeamW;
        }
    }

    const DeltaSeamServiceConfig& config() const noexcept { return cfg_; }

    // ------------------------------------------------------------------------
    // Delta-Seam Block Staging & Validation
    // ------------------------------------------------------------------------
    DeltaSeamInjectResult handle_inject_request(const nlohmann::json& req) {
        DeltaSeamInjectResult res;
        res.zero_unload = true;

        if (!req.is_object()) {
            return reject_inject(400, "invalid_request", "Expected JSON object payload");
        }
        // Zero-regression noop bypass when feature flag is off (0 B staged, 0 side effects).
        if (!cfg_.delta_seam_enabled) {
            res.http_status = 200;
            res.accepted = false;
            res.noop_bypass = true;
            res.body = {
                {"ok", true},
                {"active", false},
                {"noop_bypass", true},
                {"staged", false},
                {"staged_block_id", ""},
                {"estimated_ttft_ms", 0.0},
                {"zero_unload", true},
                {"reason", "NEFON_DELTA_SEAM_INJECT=0"}
            };
            return res;
        }

        // 1. Parse and validate identifiers & Studio Block 7B coordinates.
        const std::string session_id = req.value("session_id", std::string());
        if (!is_safe_ident(session_id)) {
            return reject_inject(400, "invalid_session_id", "session_id must be a safe non-empty identifier");
        }
        const std::string corpus_doc_id = req.value("corpus_doc_id", std::string());
        if (!is_safe_ident(corpus_doc_id)) {
            return reject_inject(400, "invalid_corpus_doc_id", "corpus_doc_id must be a safe non-empty identifier");
        }
        if (!req.contains("sha256") || !req["sha256"].is_string()) {
            return reject_inject(400, "missing_sha256", "sha256 (64 hex chars) is required");
        }
        std::string sha256_norm;
        if (!normalize_sha256_hex(req["sha256"].get<std::string>(), sha256_norm)) {
            return reject_inject(400, "invalid_sha256", "sha256 must be 64 hexadecimal characters");
        }

        std::string err;
        int64_t block_32k_idx = 0;
        int64_t block_8k_idx = 0;
        bool has_b32 = false, has_b8 = false;
        if (!json_get_i64(req, "block_32k_idx", block_32k_idx, has_b32, err) ||
            !json_get_i64(req, "block_8k_idx", block_8k_idx, has_b8, err)) {
            return reject_inject(400, "invalid_block_index", err);
        }
        if (!has_b32 || block_32k_idx < 0 || !has_b8 || block_8k_idx < 0) {
            return reject_inject(400, "invalid_block_index",
                                 "block_32k_idx and block_8k_idx are required non-negative integers");
        }
        // Exact Studio Block 7B invariant: floor(tok/32768) == floor(floor(tok/8192) / 4).
        if ((block_8k_idx / static_cast<int64_t>(kBlocks8KPer32K)) != block_32k_idx) {
            return reject_inject(400, "block_index_mismatch",
                                 "block_8k_idx / 4 must equal block_32k_idx");
        }

        uint64_t byte_offset = 0;
        bool has_byte_off = false;
        if (!json_get_u64(req, "byte_offset", byte_offset, has_byte_off, err)) {
            return reject_inject(400, "invalid_byte_offset", err);
        }

        // 2. Validate blob_taint >= TAINT_ATTACHMENT (3) (no laundering!).
        int64_t raw_taint = kTaintAttachment;
        bool has_taint = false;
        if (!json_get_i64(req, "blob_taint", raw_taint, has_taint, err)) {
            return reject_inject(400, "invalid_blob_taint", err);
        }
        if (raw_taint < kTaintAttachment || raw_taint > kTaintWeb) {
            return reject_inject(400, "invalid_blob_taint",
                                 "blob_taint must be in [3, 4] (TAINT_ATTACHMENT..TAINT_WEB)");
        }
        const int incoming_taint = static_cast<int>(raw_taint);

        // 3. Validate seam_window_w (default 32, must be in {32, 64, 128}) & Last-4K invariant.
        uint64_t seam_w_u64 = cfg_.default_seam_w;
        bool has_seam_w = false;
        if (!json_get_u64(req, "seam_window_w", seam_w_u64, has_seam_w, err)) {
            return reject_inject(400, "invalid_seam_window_w", err);
        }
        if (seam_w_u64 > 0xFFFFFFFFULL || !deltaseam::is_valid_seam_w(static_cast<uint32_t>(seam_w_u64))) {
            return reject_inject(400, "invalid_seam_window_w", "seam_window_w must be one of {32, 64, 128}");
        }
        uint32_t seam_w = static_cast<uint32_t>(seam_w_u64);

        uint64_t last_tail_u64 = cfg_.default_last_tail_tokens;
        bool has_tail = false;
        if (!json_get_u64(req, "last_4k_tail_tokens", last_tail_u64, has_tail, err)) {
            return reject_inject(400, "invalid_last_4k_tail", err);
        }
        if (last_tail_u64 > static_cast<uint64_t>(cfg_.max_tail_tokens)) {
            return reject_inject(400, "invalid_last_4k_tail", "last_4k_tail_tokens exceeds max_tail_tokens");
        }
        if (cfg_.enforce_last_4k_tail && last_tail_u64 < static_cast<uint64_t>(deltaseam::kLast4KTailTokens)) {
            return reject_inject(400, "last_4k_invariant_violated",
                                 "last_4k_tail_tokens must be >= 4096 when Last-4K invariant is enforced");
        }
        const uint32_t last_tail_tokens = static_cast<uint32_t>(last_tail_u64);

        // 4. Validate [Anchor_16] tokens (optional unless expected_anchor16_hash is enforced).
        bool has_anchor16 = false;
        uint64_t anchor16_hash = cfg_.expected_anchor16_hash;
        if (req.contains("anchor_tokens") && !req["anchor_tokens"].is_null()) {
            const auto& arr = req["anchor_tokens"];
            if (!arr.is_array() || arr.size() != deltaseam::kAnchor16Tokens) {
                return reject_inject(400, "invalid_anchor16",
                                     "anchor_tokens must be an array of exactly 16 integer token IDs");
            }
            std::array<int32_t, deltaseam::kAnchor16Tokens> bos{};
            for (size_t i = 0; i < deltaseam::kAnchor16Tokens; ++i) {
                if (!(arr[i].is_number_integer() || arr[i].is_number_unsigned())) {
                    return reject_inject(400, "invalid_anchor16", "anchor_tokens entries must be integers");
                }
                int64_t tok = 0;
                if (arr[i].is_number_unsigned()) {
                    const uint64_t u = arr[i].get<uint64_t>();
                    if (u > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
                        return reject_inject(400, "invalid_anchor16", "anchor_tokens entry overflows int32");
                    }
                    tok = static_cast<int64_t>(u);
                } else {
                    tok = arr[i].get<int64_t>();
                    if (tok < 0 || tok > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
                        return reject_inject(400, "invalid_anchor16", "anchor_tokens entry must be in [0, INT32_MAX]");
                    }
                }
                bos[i] = static_cast<int32_t>(tok);
            }
            anchor16_hash = deltaseam::compute_anchor16_hash(bos);
            has_anchor16 = true;
            if (cfg_.enforce_anchor16_hash && anchor16_hash != cfg_.expected_anchor16_hash) {
                return reject_inject(400, "anchor16_mismatch", "anchor_tokens hash does not match expected BOS Anchor_16");
            }
        } else if (cfg_.enforce_anchor16_hash) {
            return reject_inject(400, "missing_anchor16", "anchor_tokens[16] is required when Anchor_16 is enforced");
        }

        // Optional expected model_fingerprint override from request.
        uint64_t exp_model_fp = cfg_.expected_model_fingerprint;
        bool check_model_fp = cfg_.enforce_model_fingerprint;
        if (req.contains("model_fingerprint") && !req["model_fingerprint"].is_null()) {
            uint64_t req_fp = 0;
            if (!parse_u64_hex_or_int(req["model_fingerprint"], req_fp)) {
                return reject_inject(400, "invalid_model_fingerprint", "model_fingerprint must be uint64 or hex");
            }
            if (cfg_.enforce_model_fingerprint && req_fp != cfg_.expected_model_fingerprint) {
                return reject_inject(400, "model_fingerprint_mismatch",
                                     "request model_fingerprint does not match engine fingerprint");
            }
            exp_model_fp = req_fp;
            check_model_fp = true;
        }

        // 5. Optional block_tokens override (validated against container header if binary present).
        uint64_t block_tokens_u64 = kBlock32KTokens;
        bool has_block_tokens = false;
        if (!json_get_u64(req, "block_tokens", block_tokens_u64, has_block_tokens, err)) {
            return reject_inject(400, "invalid_block_tokens", err);
        }
        if (block_tokens_u64 == 0u || block_tokens_u64 > cfg_.max_staged_tokens_per_session) {
            return reject_inject(
                block_tokens_u64 == 0u ? 400 : 413,
                "invalid_block_tokens",
                block_tokens_u64 == 0u ? "block_tokens must be > 0" : "block_tokens exceeds max_staged_tokens_per_session");
        }

        // 6. Load & verify binary NMDSEAM1 payload OUTSIDE mutex (if payload_hex or kv_block_path supplied).
        const bool has_hex = req.contains("payload_hex") && !req["payload_hex"].is_null();
        const bool has_path = req.contains("kv_block_path") && !req["kv_block_path"].is_null();
        if (has_hex && has_path) {
            return reject_inject(400, "ambiguous_payload", "Provide either payload_hex or kv_block_path, not both");
        }

        std::vector<uint8_t> payload_bytes;
        std::string source_basename;
        if (has_hex) {
            if (!req["payload_hex"].is_string()) {
                return reject_inject(400, "invalid_payload_hex", "payload_hex must be a hex string");
            }
            bool too_large = false;
            if (!decode_hex_bounded(req["payload_hex"].get<std::string>(), cfg_.max_payload_bytes,
                                    payload_bytes, err, too_large)) {
                return reject_inject(too_large ? 413 : 400, too_large ? "payload_too_large" : "invalid_payload_hex", err);
            }
            source_basename = "inline.nmdseam";
        } else if (has_path) {
            if (!req["kv_block_path"].is_string()) {
                return reject_inject(400, "invalid_kv_block_path", "kv_block_path must be a string");
            }
            int f_status = 400;
            if (!read_confined_regular_file(req["kv_block_path"].get<std::string>(),
                                            cfg_.allowed_block_dir, cfg_.max_payload_bytes,
                                            payload_bytes, source_basename, f_status, err)) {
                return reject_inject(f_status, f_status == 413 ? "payload_too_large" : "invalid_kv_block_path", err);
            }
        }

        bool has_nmdseam1 = false;
        bool anchor16_verified = false;
        uint32_t payload_crc32 = 0;
        std::string computed_payload_sha256;
        deltaseam::DeltaSeamBlockHeader hdr{};

        if (has_hex || has_path) {
            has_nmdseam1 = true;
            payload_crc32 = crc32_ieee(payload_bytes.data(), payload_bytes.size());
            computed_payload_sha256 = sha256_hex(payload_bytes.data(), payload_bytes.size());

            // Optional IEEE CRC32 check.
            if (req.contains("crc32") && !req["crc32"].is_null()) {
                uint32_t exp_crc = 0;
                if (!parse_u32_hex_or_int(req["crc32"], exp_crc)) {
                    return reject_inject(400, "invalid_crc32", "crc32 must be uint32 or 8-char hex");
                }
                if (payload_crc32 != exp_crc) {
                    return reject_inject(400, "crc32_mismatch", "payload CRC32 verification failed");
                }
            }
            // Optional payload_sha256 check (separate from Studio chunk text sha256).
            if (req.contains("payload_sha256") && !req["payload_sha256"].is_null()) {
                if (!req["payload_sha256"].is_string()) {
                    return reject_inject(400, "invalid_payload_sha256", "payload_sha256 must be 64 hex chars");
                }
                std::string exp_psha;
                if (!normalize_sha256_hex(req["payload_sha256"].get<std::string>(), exp_psha)) {
                    return reject_inject(400, "invalid_payload_sha256", "payload_sha256 must be 64 hex chars");
                }
                if (computed_payload_sha256 != exp_psha) {
                    return reject_inject(400, "payload_sha256_mismatch", "payload SHA-256 verification failed");
                }
            }
            if (req.value("verify_payload_sha256", false) && computed_payload_sha256 != sha256_norm) {
                return reject_inject(400, "payload_sha256_mismatch", "sha256 does not match raw NMDSEAM1 payload");
            }

            // Validate NMDSEAM1 wire layout, magic, version, reserved, geometry, dual 64-bit checksums.
            const bool check_identities = check_model_fp && (cfg_.enforce_anchor16_hash || has_anchor16);
            const deltaseam::BlockError be = deltaseam::deserialize_and_validate_block_container(
                payload_bytes.data(),
                payload_bytes.size(),
                exp_model_fp,
                anchor16_hash,
                hdr,
                cfg_.strict_core_v6_geometry,
                check_identities);
            if (be != deltaseam::BlockError::Ok) {
                return reject_inject(400, deltaseam::block_error_cstr(be),
                                     std::string("NMDSEAM1 validation failed: ") + deltaseam::block_error_cstr(be));
            }
            if (check_model_fp && hdr.model_fingerprint != exp_model_fp) {
                return reject_inject(400, "model_mismatch", "NMDSEAM1 model_fingerprint mismatch");
            }
            if ((cfg_.enforce_anchor16_hash || has_anchor16) && hdr.anchor16_hash != anchor16_hash) {
                return reject_inject(400, "anchor_mismatch", "NMDSEAM1 anchor16_hash mismatch");
            }
            if (has_seam_w && hdr.seam_w != seam_w) {
                return reject_inject(400, "seam_w_mismatch", "container seam_w does not match requested seam_window_w");
            }
            seam_w = hdr.seam_w;
            if (has_block_tokens && static_cast<uint64_t>(hdr.block_tokens) != block_tokens_u64) {
                return reject_inject(400, "block_tokens_mismatch", "container block_tokens does not match request");
            }
            if (static_cast<uint64_t>(hdr.block_tokens) > cfg_.max_staged_tokens_per_session) {
                return reject_inject(413, "block_tokens_too_large", "container block_tokens exceeds staging token cap");
            }
            block_tokens_u64 = hdr.block_tokens;
            anchor16_hash = hdr.anchor16_hash;
            anchor16_verified = ((hdr.flags & deltaseam::kFlagAnchor16Verified) != 0u) &&
                                (!cfg_.enforce_anchor16_hash || hdr.anchor16_hash == cfg_.expected_anchor16_hash);
        } else {
            // Metadata-only staging still validates Anchor_16 flag consistency if enforced.
            anchor16_verified = has_anchor16 && (!cfg_.enforce_anchor16_hash || anchor16_hash == cfg_.expected_anchor16_hash);
        }

        // Compute deterministic staged_block_id + TTFT estimate from Block 7A planner.
        const std::string staged_block_id = make_staged_block_id(
            corpus_doc_id, block_32k_idx, block_8k_idx, sha256_norm);

        deltaseam::InjectionPlannerParams pp;
        pp.total_injected_tokens = static_cast<size_t>(block_tokens_u64);
        pp.block_tokens = static_cast<uint32_t>(std::max<uint64_t>(1u, block_tokens_u64));
        pp.seam_w = seam_w;
        pp.last_tail_tokens = last_tail_tokens;
        const auto plan = deltaseam::plan_delta_seam_injection(pp);
        const double est_ttft_ms = plan.valid
            ? std::round(plan.total_ttft_pipelined_ms * 100.0) / 100.0
            : 0.0;

        // 7. Commit atomically under mutex with monotonic taint lattice & bounded staging caps.
        StagedBlockRecord rec;
        rec.staged_block_id   = staged_block_id;
        rec.corpus_doc_id     = corpus_doc_id;
        rec.sha256            = sha256_norm;
        rec.payload_sha256    = computed_payload_sha256;
        rec.source_basename   = source_basename;
        rec.byte_offset       = byte_offset;
        rec.block_32k_idx     = block_32k_idx;
        rec.block_8k_idx      = block_8k_idx;
        rec.block_tokens      = static_cast<uint32_t>(block_tokens_u64);
        rec.seam_w            = seam_w;
        rec.last_tail_tokens  = last_tail_tokens;
        rec.anchor16_hash     = anchor16_hash;
        rec.model_fingerprint = has_nmdseam1 ? hdr.model_fingerprint : exp_model_fp;
        rec.crc32             = payload_crc32;
        rec.payload_bytes     = payload_bytes.size();
        rec.has_nmdseam1      = has_nmdseam1;
        rec.anchor16_verified = anchor16_verified;
        rec.estimated_ttft_ms = est_ttft_ms;
        rec.header            = hdr;

        const std::string coord_key = make_coord_key(corpus_doc_id, block_32k_idx, block_8k_idx);
        bool idempotent = false;
        size_t sess_blocks = 0;
        size_t sess_tokens = 0;
        size_t sess_bytes = 0;
        int sess_taint = kTaintAttachment;

        {
            std::lock_guard<std::mutex> lk(mtx_);
            SessionState* sess = get_or_create_session_locked(session_id, err);
            if (sess == nullptr) {
                return reject_inject(413, "session_limit_reached", err);
            }

            // Global monotonic blob_taint lattice (matches SQLite blob_taint table).
            int global_taint = incoming_taint;
            auto bt_it = blob_taint_by_sha256_.find(sha256_norm);
            if (bt_it != blob_taint_by_sha256_.end()) {
                global_taint = std::max(global_taint, bt_it->second);
            }
            int doc_taint = global_taint;
            auto dt_it = sess->doc_bindings.find(corpus_doc_id);
            if (dt_it != sess->doc_bindings.end()) {
                doc_taint = std::max(doc_taint, dt_it->second.taint);
            }

            // Check duplicate coordinate conflict (409) vs idempotent re-inject (200).
            for (auto& existing : sess->staged_blocks) {
                if (make_coord_key(existing.corpus_doc_id, existing.block_32k_idx, existing.block_8k_idx) == coord_key) {
                    if (existing.sha256 != sha256_norm) {
                        ++rejected_conflict_;
                        return reject_inject(409, "block_coordinate_conflict",
                                             "Conflicting sha256 already staged at (corpus_doc_id, block_32k_idx, block_8k_idx)");
                    }
                    // Idempotent re-inject: taint may ONLY increase monotonically.
                    existing.blob_taint = std::max({existing.blob_taint, doc_taint, global_taint});
                    rec = existing;
                    blob_taint_by_sha256_[sha256_norm] = existing.blob_taint;
                    auto& bind = sess->doc_bindings[corpus_doc_id];
                    bind.corpus_doc_id = corpus_doc_id;
                    bind.taint = std::max(bind.taint, existing.blob_taint);
                    bind.block_count = std::max<size_t>(bind.block_count, 1u);
                    sess->taint = std::max(sess->taint, existing.blob_taint);
                    idempotent = true;
                    sess_blocks = sess->staged_blocks.size();
                    sess_tokens = sess->staged_tokens;
                    sess_bytes = sess->staged_bytes;
                    sess_taint = sess->taint;
                    break;
                }
            }

            if (!idempotent) {
                if (sess->doc_bindings.find(corpus_doc_id) == sess->doc_bindings.end() &&
                    sess->doc_bindings.size() >= kMaxDocBindingsPerSession) {
                    ++rejected_cap_;
                    return reject_inject(413, "doc_binding_cap_reached", "Session corpus_doc_id binding cap exceeded");
                }
                if (sess->staged_blocks.size() + 1u > cfg_.max_staged_blocks_per_session) {
                    ++rejected_cap_;
                    return reject_inject(413, "staging_block_cap_exceeded",
                                         "Session max_staged_blocks_per_session (16) exceeded");
                }
                if (sess->staged_tokens > std::numeric_limits<size_t>::max() - rec.block_tokens ||
                    sess->staged_tokens + rec.block_tokens > cfg_.max_staged_tokens_per_session) {
                    ++rejected_cap_;
                    return reject_inject(413, "staging_token_cap_exceeded",
                                         "Session max_staged_tokens_per_session (256K) exceeded");
                }
                if (sess->staged_bytes > std::numeric_limits<size_t>::max() - rec.payload_bytes ||
                    sess->staged_bytes + rec.payload_bytes > cfg_.max_staged_bytes_per_session) {
                    ++rejected_cap_;
                    return reject_inject(413, "staging_bytes_cap_exceeded",
                                         "Session max_staged_bytes_per_session exceeded");
                }

                rec.blob_taint = std::max({incoming_taint, global_taint, doc_taint});
                blob_taint_by_sha256_[sha256_norm] = rec.blob_taint;
                auto& bind = sess->doc_bindings[corpus_doc_id];
                bind.corpus_doc_id = corpus_doc_id;
                bind.taint = std::max(bind.taint, rec.blob_taint);
                bind.block_count += 1u;
                sess->taint = std::max(sess->taint, rec.blob_taint);
                sess->staged_tokens += rec.block_tokens;
                sess->staged_bytes += rec.payload_bytes;
                sess->staged_blocks.push_back(rec);
                ++accepted_injects_;
                sess_blocks = sess->staged_blocks.size();
                sess_tokens = sess->staged_tokens;
                sess_bytes = sess->staged_bytes;
                sess_taint = sess->taint;
            }
        }

        res.http_status = 200;
        res.accepted = true;
        res.staged_block_id = rec.staged_block_id;
        res.estimated_ttft_ms = rec.estimated_ttft_ms;
        res.effective_taint = rec.blob_taint;
        res.body = {
            {"ok", true},
            {"active", true},
            {"noop_bypass", false},
            {"staged", true},
            {"idempotent", idempotent},
            {"session_id", session_id},
            {"corpus_doc_id", rec.corpus_doc_id},
            {"staged_block_id", rec.staged_block_id},
            {"sha256", rec.sha256},
            {"block_32k_idx", rec.block_32k_idx},
            {"block_8k_idx", rec.block_8k_idx},
            {"byte_offset", rec.byte_offset},
            {"block_tokens", rec.block_tokens},
            {"seam_window_w", rec.seam_w},
            {"last_4k_tail_tokens", rec.last_tail_tokens},
            {"anchor16_verified", rec.anchor16_verified},
            {"nmdseam1_verified", rec.has_nmdseam1},
            {"source_name", rec.source_basename},
            {"blob_taint", rec.blob_taint},
            {"session_taint", sess_taint},
            {"estimated_ttft_ms", rec.estimated_ttft_ms},
            {"zero_unload", true},
            {"vram_bytes_added", 0},
            {"session_usage", {
                {"staged_blocks", sess_blocks},
                {"max_staged_blocks", cfg_.max_staged_blocks_per_session},
                {"staged_tokens", sess_tokens},
                {"max_staged_tokens", cfg_.max_staged_tokens_per_session},
                {"staged_bytes", sess_bytes},
                {"max_staged_bytes", cfg_.max_staged_bytes_per_session}
            }}
        };
        return res;
    }

    // ------------------------------------------------------------------------
    // Isolated .mcard Attachment Manager (Defect-D6)
    // ------------------------------------------------------------------------
    DeltaSeamHttpResponse handle_mcard_attach(const nlohmann::json& req) {
        if (!req.is_object()) {
            return error_resp(400, "invalid_request", "Expected JSON object payload");
        }
        if (!cfg_.mcard_enabled) {
            return {200, {
                {"ok", true},
                {"active", false},
                {"noop_bypass", true},
                {"attached", false},
                {"total_k_card", 0},
                {"zero_delta_bypass", true},
                {"zero_unload", true},
                {"reason", "NEFON_MCARD_ISOLATED_HEAP=0"}
            }};
        }

        const std::string session_id = req.value("session_id", std::string());
        if (!is_safe_ident(session_id)) {
            return error_resp(400, "invalid_session_id", "session_id must be a safe non-empty identifier");
        }
        const std::string card_id = req.value("card_id", std::string());
        if (!is_safe_ident(card_id, 64u)) {
            return error_resp(400, "invalid_card_id", "card_id must be a safe non-empty identifier (<= 64 chars)");
        }

        std::string err;
        // Validate optional K_live inside [2048, 4096].
        int64_t k_live_i64 = cfg_.default_k_live;
        bool has_k_live = false;
        if (!json_get_i64(req, "k_live", k_live_i64, has_k_live, err)) {
            return error_resp(400, "invalid_k_live", err);
        }
        if (k_live_i64 < kServiceMinLiveTopK || k_live_i64 > kServiceMaxLiveTopK) {
            return error_resp(400, "invalid_k_live", "k_live must be in [2048, 4096]");
        }
        const int k_live = static_cast<int>(k_live_i64);

        // Validate k_card request (default 256 per card).
        int64_t k_card_i64 = kServiceDefaultKCardPerCard;
        bool has_k_card = false;
        if (!json_get_i64(req, "k_card", k_card_i64, has_k_card, err)) {
            return error_resp(400, "invalid_k_card", err);
        }
        if (k_card_i64 <= 0 || k_card_i64 > kServiceMaxTotalKCard) {
            return error_resp(400, "invalid_k_card", "k_card must be in [1, 768]");
        }

        // Validate eta strictly finite in [0.0, 2.0].
        float eta = 1.0f;
        bool has_eta = false;
        if (!json_get_finite_float(req, "eta", eta, has_eta, err)) {
            return error_resp(400, "invalid_eta", err);
        }
        if (!std::isfinite(eta) || eta < kServiceMinEta || eta > kServiceMaxEta) {
            return error_resp(400, "invalid_eta", "eta must be finite and in [0.0, 2.0]");
        }

        // Validate optional beta_topk vector (finite, bounded, non-NaN/Inf).
        std::vector<float> beta_topk;
        if (req.contains("beta_topk") && !req["beta_topk"].is_null()) {
            const auto& arr = req["beta_topk"];
            if (!arr.is_array()) {
                return error_resp(400, "invalid_beta_topk", "beta_topk must be an array of finite numbers");
            }
            if (arr.size() > static_cast<size_t>(kServiceMaxTotalKCard)) {
                return error_resp(400, "invalid_beta_topk", "beta_topk length exceeds K_card ceiling (768)");
            }
            beta_topk.reserve(arr.size());
            for (const auto& elem : arr) {
                if (!elem.is_number()) {
                    return error_resp(400, "invalid_beta_topk", "beta_topk entries must be finite numbers");
                }
                const double d = elem.get<double>();
                const float f = static_cast<float>(d);
                if (!std::isfinite(d) || !std::isfinite(f) || std::fabs(d) > static_cast<double>(kMaxAbsBetaTopK)) {
                    return error_resp(400, "invalid_beta_topk",
                                      "beta_topk entry must be finite and within [-64.0, 64.0]");
                }
                beta_topk.push_back(f);
            }
        }

        // Validate optional live_slot_ids & anchor_slot_ids for Defect-D6 disjointness.
        std::vector<int32_t> live_slots;
        if (!parse_slot_id_array(req, "live_slot_ids", static_cast<size_t>(kServiceMaxLiveTopK), live_slots, err)) {
            return error_resp(400, "invalid_live_slot_ids", err);
        }
        std::vector<int32_t> anchor_slots;
        if (!parse_slot_id_array(req, "anchor_slot_ids", static_cast<size_t>(kServiceMaxTotalKCard), anchor_slots, err)) {
            return error_resp(400, "invalid_anchor_slot_ids", err);
        }
        if (!anchor_slots.empty() && !live_slots.empty()) {
            if (!verify_disjoint_heaps_d6(live_slots, anchor_slots, kServiceMaxLiveTopK, kServiceMaxTotalKCard)) {
                return error_resp(409, "defect_d6_live_overlap",
                                  "Defect-D6 violation: .mcard anchor_slot_ids overlap K_live or contain duplicates");
            }
        }

        // Optional redacted card_path / mcard_path check (path traversal guard!).
        std::string source_basename;
        if (req.contains("mcard_path") && !req["mcard_path"].is_null()) {
            if (!req["mcard_path"].is_string()) {
                return error_resp(400, "invalid_mcard_path", "mcard_path must be a string");
            }
            const std::string raw_p = req["mcard_path"].get<std::string>();
            if (has_path_traversal(raw_p)) {
                return error_resp(400, "path_traversal_rejected", "mcard_path rejected by path-traversal guard");
            }
            source_basename = redact_basename(raw_p);
        }

        std::string corpus_doc_id;
        if (req.contains("corpus_doc_id") && !req["corpus_doc_id"].is_null()) {
            if (!req["corpus_doc_id"].is_string() || !is_safe_ident(req["corpus_doc_id"].get<std::string>())) {
                return error_resp(400, "invalid_corpus_doc_id", "corpus_doc_id must be a safe identifier");
            }
            corpus_doc_id = req["corpus_doc_id"].get<std::string>();
        }

        std::string sha256_norm;
        uint64_t content_hash = 0;
        if (req.contains("sha256") && !req["sha256"].is_null()) {
            if (!req["sha256"].is_string() || !normalize_sha256_hex(req["sha256"].get<std::string>(), sha256_norm)) {
                return error_resp(400, "invalid_sha256", "sha256 must be 64 hexadecimal characters");
            }
            content_hash = deltaseam::fnv1a64(sha256_norm.data(), sha256_norm.size());
        } else {
            content_hash = deltaseam::fnv1a64(card_id.data(), card_id.size());
        }

        int64_t raw_taint = kTaintUserTyped;
        bool has_taint = false;
        if (!json_get_i64(req, "blob_taint", raw_taint, has_taint, err)) {
            return error_resp(400, "invalid_blob_taint", err);
        }
        if (raw_taint < kTaintUserTyped || raw_taint > kTaintWeb) {
            return error_resp(400, "invalid_blob_taint", "blob_taint must be in [0, 4]");
        }
        if (!corpus_doc_id.empty() && has_taint && raw_taint < kTaintAttachment) {
            return error_resp(400, "invalid_blob_taint", "corpus_doc_id requires blob_taint >= 3");
        }
        int card_taint = has_taint
            ? static_cast<int>(raw_taint)
            : (corpus_doc_id.empty() ? kTaintUserTyped : kTaintAttachment);
        if (!corpus_doc_id.empty()) {
            card_taint = std::max(card_taint, kTaintAttachment);
        }

        uint64_t orig_tokens_u64 = 0;
        bool has_orig_tok = false;
        if (!json_get_u64(req, "original_tokens", orig_tokens_u64, has_orig_tok, err)) {
            return error_resp(400, "invalid_original_tokens", err);
        }

        uint64_t anchor_count_u64 = anchor_slots.empty() ? static_cast<uint64_t>(k_card_i64) : anchor_slots.size();
        bool has_ac = false;
        if (!json_get_u64(req, "anchor_count", anchor_count_u64, has_ac, err)) {
            return error_resp(400, "invalid_anchor_count", err);
        }
        if (anchor_count_u64 == 0u) {
            return error_resp(400, "invalid_anchor_count", "anchor_count must be > 0");
        }
        if (!anchor_slots.empty() && anchor_count_u64 < anchor_slots.size()) {
            return error_resp(400, "invalid_anchor_count",
                              "anchor_count must be >= anchor_slot_ids length");
        }

        AttachedMcardRecord card;
        card.card_id          = card_id;
        card.title            = sanitize_display_title(req.value("title", card_id));
        card.corpus_doc_id    = corpus_doc_id;
        card.sha256           = sha256_norm;
        card.source_basename  = source_basename;
        card.content_hash     = content_hash;
        card.original_tokens  = static_cast<uint32_t>(std::min<uint64_t>(orig_tokens_u64, 0xFFFFFFFFULL));
        card.anchor_count     = static_cast<uint32_t>(std::min<uint64_t>(anchor_count_u64, 0xFFFFFFFFULL));
        card.requested_k_card = static_cast<int>(k_card_i64);
        card.effective_k_card = static_cast<int>(k_card_i64);
        card.eta              = eta;
        card.blob_taint       = card_taint;
        card.beta_topk        = std::move(beta_topk);
        card.anchor_slot_ids  = std::move(anchor_slots);

        ServiceMcardPlan plan_snapshot;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            SessionState* sess = get_or_create_session_locked(session_id, err);
            if (sess == nullptr) {
                return error_resp(413, "session_limit_reached", err);
            }
            if (static_cast<int>(sess->mcards.size()) >= cfg_.max_active_mcards) {
                ++rejected_conflict_;
                return error_resp(409, "mcard_limit_reached",
                                  "Maximum active .mcard count (3) already attached in session");
            }
            for (const auto& existing : sess->mcards) {
                if (existing.card_id == card.card_id) {
                    ++rejected_conflict_;
                    return error_resp(409, "duplicate_card_id", "card_id is already attached in session");
                }
            }
            // Merge live_slot_ids with session live set and check disjointness against ALL active cards.
            std::unordered_set<int32_t> check_live(sess->live_slot_ids.begin(), sess->live_slot_ids.end());
            check_live.insert(live_slots.begin(), live_slots.end());
            if (!card.anchor_slot_ids.empty()) {
                for (int32_t sid : card.anchor_slot_ids) {
                    if (check_live.find(sid) != check_live.end()) {
                        ++rejected_conflict_;
                        return error_resp(409, "defect_d6_live_overlap",
                                          "Defect-D6 violation: .mcard anchor_slot_ids overlap session K_live");
                    }
                }
                for (const auto& existing : sess->mcards) {
                    std::unordered_set<int32_t> sib(existing.anchor_slot_ids.begin(), existing.anchor_slot_ids.end());
                    for (int32_t sid : card.anchor_slot_ids) {
                        if (sib.find(sid) != sib.end()) {
                            ++rejected_conflict_;
                            return error_resp(409, "defect_d6_card_overlap",
                                              "anchor_slot_ids overlap an already-attached .mcard");
                        }
                    }
                }
            }
            // Also check newly supplied live_slot_ids do not collide with existing attached cards!
            if (!live_slots.empty()) {
                std::unordered_set<int32_t> new_live(live_slots.begin(), live_slots.end());
                for (const auto& existing : sess->mcards) {
                    for (int32_t sid : existing.anchor_slot_ids) {
                        if (new_live.find(sid) != new_live.end()) {
                            ++rejected_conflict_;
                            return error_resp(409, "defect_d6_live_overlap",
                                              "Defect-D6 violation: supplied live_slot_ids overlap attached .mcard");
                        }
                    }
                }
            }

            // Monotonic taint lattice propagation from sha256 / corpus_doc_id.
            if (!card.corpus_doc_id.empty()) {
                card.blob_taint = std::max(card.blob_taint, kTaintAttachment);
                auto dt_it = sess->doc_bindings.find(card.corpus_doc_id);
                if (dt_it != sess->doc_bindings.end()) {
                    card.blob_taint = std::max(card.blob_taint, dt_it->second.taint);
                }
            }
            if (!card.sha256.empty()) {
                auto bt_it = blob_taint_by_sha256_.find(card.sha256);
                if (bt_it != blob_taint_by_sha256_.end()) {
                    card.blob_taint = std::max(card.blob_taint, bt_it->second);
                }
                if (card.blob_taint > 0 || has_taint) {
                    blob_taint_by_sha256_[card.sha256] = card.blob_taint;
                }
            }
            sess->taint = std::max(sess->taint, card.blob_taint);

            if (has_k_live) sess->k_live = k_live;
            if (!live_slots.empty()) {
                sess->live_slot_ids.assign(check_live.begin(), check_live.end());
                std::sort(sess->live_slot_ids.begin(), sess->live_slot_ids.end());
            }
            sess->mcards.push_back(card);
            rebalance_mcard_quotas_locked(*sess);
            plan_snapshot = build_service_mcard_plan_locked(*sess);
            ++mcard_attaches_;
        }

        return {200, {
            {"ok", true},
            {"active", true},
            {"noop_bypass", false},
            {"attached", true},
            {"session_id", session_id},
            {"card_id", card.card_id},
            {"source_name", card.source_basename},
            {"heap_tag", kHeapTagMcard},
            {"zero_unload", true},
            {"vram_bytes_added", 0},
            {"plan", plan_to_json(plan_snapshot)}
        }};
    }

    DeltaSeamHttpResponse handle_mcard_detach(const nlohmann::json& req) {
        if (!req.is_object()) {
            return error_resp(400, "invalid_request", "Expected JSON object payload");
        }
        const std::string session_id = req.value("session_id", std::string());
        if (!is_safe_ident(session_id)) {
            return error_resp(400, "invalid_session_id", "session_id must be a safe non-empty identifier");
        }
        const bool detach_all = req.value("detach_all", false);
        const std::string card_id = req.value("card_id", std::string());
        if (!detach_all && !is_safe_ident(card_id, 64u)) {
            return error_resp(400, "invalid_card_id", "card_id (or detach_all=true) is required");
        }

        ServiceMcardPlan plan_snapshot;
        size_t removed = 0;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            auto it = sessions_.find(session_id);
            if (it == sessions_.end()) {
                return error_resp(404, "session_not_found", "Session does not exist");
            }
            SessionState& sess = it->second;
            if (detach_all) {
                removed = sess.mcards.size();
                sess.mcards.clear();
            } else {
                const size_t before = sess.mcards.size();
                sess.mcards.erase(
                    std::remove_if(sess.mcards.begin(), sess.mcards.end(),
                                   [&](const AttachedMcardRecord& c) { return c.card_id == card_id; }),
                    sess.mcards.end());
                removed = before - sess.mcards.size();
                if (removed == 0u) {
                    return error_resp(404, "card_not_found", "card_id is not attached in session");
                }
            }
            rebalance_mcard_quotas_locked(sess);
            plan_snapshot = build_service_mcard_plan_locked(sess);
            mcard_detaches_ += removed;
        }

        return {200, {
            {"ok", true},
            {"detached", removed},
            {"session_id", session_id},
            {"zero_unload", true},
            {"plan", plan_to_json(plan_snapshot)}
        }};
    }

    ServiceMcardPlan active_mcard_plan(const std::string& session_id) const {
        std::lock_guard<std::mutex> lk(mtx_);
        auto it = sessions_.find(session_id);
        if (it == sessions_.end() || !cfg_.mcard_enabled) {
            ServiceMcardPlan empty;
            empty.k_live = cfg_.default_k_live;
            empty.zero_delta_bypass = true;
            empty.disjoint_from_live = true;
            return empty;
        }
        return build_service_mcard_plan_locked(it->second);
    }

    // ------------------------------------------------------------------------
    // Session Fork & Clear (corpus_doc_id Stability + Monotonic Taint Lattice)
    // ------------------------------------------------------------------------
    DeltaSeamHttpResponse fork_session(const std::string& parent_session_id,
                                       const std::string& child_session_id) {
        if (!is_safe_ident(parent_session_id) || !is_safe_ident(child_session_id)) {
            return error_resp(400, "invalid_session_id", "parent and child session IDs must be safe identifiers");
        }
        if (parent_session_id == child_session_id) {
            return error_resp(400, "invalid_fork", "Cannot fork a session onto itself");
        }
        std::lock_guard<std::mutex> lk(mtx_);
        auto pit = sessions_.find(parent_session_id);
        if (pit == sessions_.end()) {
            return error_resp(404, "parent_not_found", "Parent session does not exist");
        }
        if (sessions_.find(child_session_id) != sessions_.end()) {
            return error_resp(409, "child_exists", "Child session already exists");
        }
        if (sessions_.size() >= cfg_.max_sessions) {
            return error_resp(413, "session_limit_reached", "Maximum active sessions reached");
        }
        SessionState child = pit->second; // Deep value copy: strict session isolation!
        child.session_id = child_session_id;
        child.parent_session_id = parent_session_id;
        child.taint = std::max(child.taint, pit->second.taint);
        sessions_.emplace(child_session_id, std::move(child));
        const SessionState& stored = sessions_.at(child_session_id);

        nlohmann::json docs = nlohmann::json::array();
        for (const auto& kv : stored.doc_bindings) {
            docs.push_back({
                {"corpus_doc_id", kv.second.corpus_doc_id},
                {"taint", kv.second.taint},
                {"block_count", kv.second.block_count}
            });
        }
        return {200, {
            {"ok", true},
            {"parent_session_id", parent_session_id},
            {"child_session_id", child_session_id},
            {"inherited_taint", stored.taint},
            {"inherited_docs", docs},
            {"inherited_staged_blocks", stored.staged_blocks.size()},
            {"inherited_mcards", stored.mcards.size()},
            {"zero_unload", true}
        }};
    }

    DeltaSeamHttpResponse clear_session(const std::string& session_id) {
        if (!is_safe_ident(session_id)) {
            return error_resp(400, "invalid_session_id", "session_id must be a safe identifier");
        }
        std::lock_guard<std::mutex> lk(mtx_);
        const size_t erased = sessions_.erase(session_id);
        return {200, {
            {"ok", true},
            {"session_id", session_id},
            {"cleared", erased > 0u},
            {"blob_taint_ledger_retained", blob_taint_by_sha256_.size()},
            {"zero_unload", true}
        }};
    }

    // ------------------------------------------------------------------------
    // Status JSON (Basename-Only Redaction — Zero Full Filesystem Paths!)
    // ------------------------------------------------------------------------
    nlohmann::json status_json(const std::string& session_id = "") const {
        std::lock_guard<std::mutex> lk(mtx_);
        nlohmann::json out = {
            {"ok", true},
            {"zero_unload", true},
            {"vram_bytes_added", 0},
            {"feature_flags", {
                {"delta_seam_inject", cfg_.delta_seam_enabled},
                {"mcard_isolated_heap", cfg_.mcard_enabled}
            }},
            {"noop_bypass", !cfg_.delta_seam_enabled && !cfg_.mcard_enabled},
            {"limits", {
                {"max_staged_blocks_per_session", cfg_.max_staged_blocks_per_session},
                {"max_staged_tokens_per_session", cfg_.max_staged_tokens_per_session},
                {"max_staged_bytes_per_session", cfg_.max_staged_bytes_per_session},
                {"max_payload_bytes", cfg_.max_payload_bytes},
                {"max_sessions", cfg_.max_sessions},
                {"max_active_mcards", cfg_.max_active_mcards},
                {"max_total_k_card", cfg_.max_total_k_card},
                {"block7a_legacy_k_card_cap", deltaseam::kMaxMcardQuota},
                {"k_live_range", {kServiceMinLiveTopK, kServiceMaxLiveTopK}},
                {"eta_range", {kServiceMinEta, kServiceMaxEta}},
                {"default_seam_w", cfg_.default_seam_w},
                {"last_4k_tail_tokens", cfg_.default_last_tail_tokens}
            }},
            {"counters", {
                {"accepted_injects", accepted_injects_},
                {"rejected_cap", rejected_cap_},
                {"rejected_conflict", rejected_conflict_},
                {"mcard_attaches", mcard_attaches_},
                {"mcard_detaches", mcard_detaches_},
                {"active_sessions", sessions_.size()},
                {"blob_taint_entries", blob_taint_by_sha256_.size()}
            }},
            {"allowed_block_dir_configured", !cfg_.allowed_block_dir.empty()}
        };

        if (!session_id.empty()) {
            auto it = sessions_.find(session_id);
            if (it == sessions_.end()) {
                out["session_found"] = false;
                out["session_id"] = session_id;
                out["session"] = nullptr;
            } else {
                out["session_found"] = true;
                out["session_id"] = session_id;
                out["session"] = session_to_json_locked(it->second);
            }
        } else {
            nlohmann::json list = nlohmann::json::array();
            std::vector<std::string> ids;
            ids.reserve(sessions_.size());
            for (const auto& kv : sessions_) ids.push_back(kv.first);
            std::sort(ids.begin(), ids.end());
            for (const auto& id : ids) {
                list.push_back(session_to_json_locked(sessions_.at(id)));
            }
            out["sessions"] = std::move(list);
        }
        return out;
    }

    size_t max_raw_request_bytes() const noexcept {
        // Hex doubles payload size + generous headroom for JSON envelope & arrays.
        if (cfg_.max_payload_bytes > (std::numeric_limits<size_t>::max() - 131072u) / 2u) {
            return std::numeric_limits<size_t>::max();
        }
        return cfg_.max_payload_bytes * 2u + 131072u;
    }

private:
    struct DocBinding {
        std::string corpus_doc_id;
        int         taint       = kTaintAttachment;
        size_t      block_count = 0;
    };

    struct SessionState {
        std::string                             session_id;
        std::string                             parent_session_id;
        int                                     taint         = kTaintUserTyped;
        int                                     k_live        = kServiceMinLiveTopK;
        size_t                                  staged_tokens = 0;
        size_t                                  staged_bytes  = 0;
        std::unordered_map<std::string, DocBinding> doc_bindings;
        std::vector<StagedBlockRecord>          staged_blocks;
        std::vector<AttachedMcardRecord>        mcards;
        std::vector<int32_t>                    live_slot_ids;
    };

    static DeltaSeamInjectResult reject_inject(int status, const std::string& code, const std::string& msg) {
        DeltaSeamInjectResult r;
        r.http_status = status;
        r.accepted = false;
        r.zero_unload = true;
        r.body = {
            {"ok", false},
            {"error", code},
            {"message", msg},
            {"zero_unload", true}
        };
        return r;
    }

    static DeltaSeamHttpResponse error_resp(int status, const std::string& code, const std::string& msg) {
        return {status, {
            {"ok", false},
            {"error", code},
            {"message", msg},
            {"zero_unload", true}
        }};
    }

    static std::string make_coord_key(const std::string& doc_id, int64_t b32, int64_t b8) {
        return doc_id + "|" + std::to_string(b32) + "|" + std::to_string(b8);
    }

    static std::string make_staged_block_id(const std::string& doc_id,
                                            int64_t b32,
                                            int64_t b8,
                                            const std::string& sha256_lower) {
        const std::string short_sha = sha256_lower.substr(0, std::min<size_t>(12u, sha256_lower.size()));
        return "ds_" + doc_id + "_b32_" + std::to_string(b32) + "_b8_" + std::to_string(b8) + "_" + short_sha;
    }

    static std::string sanitize_display_title(std::string_view raw) {
        std::string out;
        out.reserve(std::min<size_t>(raw.size(), 64u));
        for (char c : raw) {
            if (out.size() >= 64u) break;
            const unsigned char u = static_cast<unsigned char>(c);
            if (std::isalnum(u) || c == '_' || c == '-' || c == '.' || c == ' ') {
                out.push_back(c);
            }
        }
        return out.empty() ? std::string("mcard") : out;
    }

    static bool parse_slot_id_array(const nlohmann::json& obj, const char* key, size_t max_len,
                                    std::vector<int32_t>& out, std::string& err) {
        out.clear();
        if (!obj.contains(key) || obj[key].is_null()) return true;
        const auto& arr = obj[key];
        if (!arr.is_array()) {
            err = std::string(key) + " must be an array of non-negative integers";
            return false;
        }
        if (arr.size() > max_len) {
            err = std::string(key) + " exceeds maximum allowed length";
            return false;
        }
        out.reserve(arr.size());
        std::unordered_set<int32_t> seen;
        seen.reserve(arr.size() * 2u + 8u);
        for (const auto& elem : arr) {
            int64_t v = -1;
            if (elem.is_number_unsigned()) {
                const uint64_t u = elem.get<uint64_t>();
                if (u > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
                    err = std::string(key) + " entry overflows int32";
                    return false;
                }
                v = static_cast<int64_t>(u);
            } else if (elem.is_number_integer()) {
                v = elem.get<int64_t>();
            } else {
                err = std::string(key) + " entries must be integers";
                return false;
            }
            if (v < 0 || v > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
                err = std::string(key) + " entries must be non-negative int32";
                return false;
            }
            const int32_t id = static_cast<int32_t>(v);
            if (!seen.insert(id).second) {
                err = std::string(key) + " contains duplicate slot ID";
                return false;
            }
            out.push_back(id);
        }
        return true;
    }

    SessionState* get_or_create_session_locked(const std::string& session_id, std::string& err) {
        auto it = sessions_.find(session_id);
        if (it != sessions_.end()) return &it->second;
        if (sessions_.size() >= cfg_.max_sessions) {
            err = "Maximum active sessions reached";
            return nullptr;
        }
        SessionState s;
        s.session_id = session_id;
        s.k_live = cfg_.default_k_live;
        auto [ins, ok] = sessions_.emplace(session_id, std::move(s));
        (void)ok;
        return &ins->second;
    }

    // Fair water-filling clamp across active cards so sum(effective_k_card) <= max_total_k_card (<= 768).
    void rebalance_mcard_quotas_locked(SessionState& sess) const {
        if (sess.mcards.empty()) return;
        const int cap = std::clamp(cfg_.max_total_k_card, 0, kServiceMaxTotalKCard);
        int total_req = 0;
        std::vector<int> wanted(sess.mcards.size(), 0);
        for (size_t i = 0; i < sess.mcards.size(); ++i) {
            const uint32_t w = std::min<uint32_t>(
                sess.mcards[i].anchor_count,
                static_cast<uint32_t>(std::max(0, sess.mcards[i].requested_k_card)));
            wanted[i] = static_cast<int>(std::min<uint32_t>(w, static_cast<uint32_t>(cap)));
            total_req += wanted[i];
            sess.mcards[i].effective_k_card = 0;
        }
        if (total_req <= cap) {
            for (size_t i = 0; i < sess.mcards.size(); ++i) {
                sess.mcards[i].effective_k_card = wanted[i];
            }
            return;
        }
        int remaining = cap;
        std::vector<int> left = wanted;
        while (remaining > 0) {
            int active = 0;
            for (int r : left) if (r > 0) ++active;
            if (active == 0) break;
            const int share = std::max(1, remaining / active);
            int dist = 0;
            for (size_t i = 0; i < left.size() && remaining > 0; ++i) {
                if (left[i] <= 0) continue;
                const int take = std::min({left[i], share, remaining});
                sess.mcards[i].effective_k_card += take;
                left[i] -= take;
                remaining -= take;
                dist += take;
            }
            if (dist == 0) break;
        }
    }

    ServiceMcardPlan build_service_mcard_plan_locked(const SessionState& sess) const {
        ServiceMcardPlan p;
        p.k_live = sess.k_live;
        p.heap_tag = kHeapTagMcard;
        p.cards = sess.mcards;
        p.active_cards = static_cast<int>(sess.mcards.size());

        std::vector<deltaseam::McardMeta> metas;
        metas.reserve(sess.mcards.size());
        std::vector<int32_t> all_card_slots;
        bool compat_512 = true;
        int total_k = 0;
        for (const auto& c : sess.mcards) {
            total_k += c.effective_k_card;
            if (c.eta > 1.0f) compat_512 = false;
            all_card_slots.insert(all_card_slots.end(), c.anchor_slot_ids.begin(), c.anchor_slot_ids.end());
            deltaseam::McardMeta m;
            m.card_id = c.card_id;
            m.title = c.title;
            m.content_hash = c.content_hash;
            m.original_tokens = c.original_tokens;
            m.anchor_count = c.anchor_count;
            m.quota_requested = static_cast<uint32_t>(std::max(0, c.requested_k_card));
            m.eta = c.eta;
            metas.push_back(std::move(m));
        }
        p.total_k_card = total_k;
        p.zero_delta_bypass = (total_k == 0);
        p.block7a_512_compatible = compat_512 && (total_k <= 512);
        p.disjoint_from_live = verify_disjoint_heaps_d6(
            sess.live_slot_ids, all_card_slots, kServiceMaxLiveTopK, cfg_.max_total_k_card);
        p.valid = p.disjoint_from_live && (p.active_cards <= cfg_.max_active_mcards) &&
                  (p.total_k_card <= cfg_.max_total_k_card);
        p.block7a_mount_plan_512 = deltaseam::build_mcard_mount_plan(
            metas, cfg_.max_active_mcards, 512);
        p.manifest = deltaseam::generate_mounted_mcard_manifest(metas, p.block7a_mount_plan_512);
        return p;
    }

    static nlohmann::json plan_to_json(const ServiceMcardPlan& p) {
        nlohmann::json cards_json = nlohmann::json::array();
        for (const auto& c : p.cards) {
            cards_json.push_back({
                {"card_id", c.card_id},
                {"title", c.title},
                {"corpus_doc_id", c.corpus_doc_id},
                {"source_name", c.source_basename},
                {"requested_k_card", c.requested_k_card},
                {"effective_k_card", c.effective_k_card},
                {"eta", std::round(static_cast<double>(c.eta) * 1000.0) / 1000.0},
                {"beta_count", c.beta_topk.size()},
                {"anchor_slot_count", c.anchor_slot_ids.size()},
                {"blob_taint", c.blob_taint}
            });
        }
        return {
            {"valid", p.valid},
            {"heap_tag", p.heap_tag},
            {"k_live", p.k_live},
            {"active_cards", p.active_cards},
            {"total_k_card", p.total_k_card},
            {"zero_delta_bypass", p.zero_delta_bypass},
            {"disjoint_from_live", p.disjoint_from_live},
            {"block7a_512_compatible", p.block7a_512_compatible},
            {"block7a_512_total_k_card", p.block7a_mount_plan_512.total_k_card},
            {"manifest_tokens", p.manifest.approx_tokens},
            {"cards", std::move(cards_json)}
        };
    }

    nlohmann::json session_to_json_locked(const SessionState& sess) const {
        nlohmann::json docs = nlohmann::json::array();
        std::vector<std::string> doc_keys;
        doc_keys.reserve(sess.doc_bindings.size());
        for (const auto& kv : sess.doc_bindings) doc_keys.push_back(kv.first);
        std::sort(doc_keys.begin(), doc_keys.end());
        for (const auto& dk : doc_keys) {
            const auto& b = sess.doc_bindings.at(dk);
            docs.push_back({
                {"corpus_doc_id", b.corpus_doc_id},
                {"taint", b.taint},
                {"block_count", b.block_count}
            });
        }
        nlohmann::json blocks = nlohmann::json::array();
        for (const auto& b : sess.staged_blocks) {
            blocks.push_back({
                {"staged_block_id", b.staged_block_id},
                {"corpus_doc_id", b.corpus_doc_id},
                {"sha256", b.sha256},
                {"block_32k_idx", b.block_32k_idx},
                {"block_8k_idx", b.block_8k_idx},
                {"byte_offset", b.byte_offset},
                {"block_tokens", b.block_tokens},
                {"seam_window_w", b.seam_w},
                {"last_4k_tail_tokens", b.last_tail_tokens},
                {"payload_bytes", b.payload_bytes},
                {"source_name", b.source_basename},
                {"nmdseam1_verified", b.has_nmdseam1},
                {"anchor16_verified", b.anchor16_verified},
                {"blob_taint", b.blob_taint},
                {"estimated_ttft_ms", b.estimated_ttft_ms}
            });
        }
        const ServiceMcardPlan mp = build_service_mcard_plan_locked(sess);
        return {
            {"session_id", sess.session_id},
            {"parent_session_id", sess.parent_session_id},
            {"taint", sess.taint},
            {"staged_blocks", sess.staged_blocks.size()},
            {"staged_tokens", sess.staged_tokens},
            {"staged_bytes", sess.staged_bytes},
            {"corpus_docs", std::move(docs)},
            {"blocks", std::move(blocks)},
            {"mcard_plan", plan_to_json(mp)}
        };
    }

    DeltaSeamServiceConfig cfg_;
    mutable std::mutex mtx_;
    std::unordered_map<std::string, SessionState> sessions_;
    std::unordered_map<std::string, int> blob_taint_by_sha256_;
    uint64_t accepted_injects_  = 0;
    uint64_t rejected_cap_      = 0;
    uint64_t rejected_conflict_ = 0;
    uint64_t mcard_attaches_    = 0;
    uint64_t mcard_detaches_    = 0;
};

// ----------------------------------------------------------------------------
// Pure HTTP JSON Handler Adapters (4-line forwarding in nemochonk_http_server.cpp)
// ----------------------------------------------------------------------------

inline bool parse_json_object_bounded(const std::string& raw_body,
                                      size_t max_bytes,
                                      nlohmann::json& out,
                                      DeltaSeamHttpResponse& err_out) {
    if (raw_body.size() > max_bytes) {
        err_out = {413, {
            {"ok", false},
            {"error", "request_too_large"},
            {"message", "Request body exceeds max_raw_request_bytes"},
            {"zero_unload", true}
        }};
        return false;
    }
    if (raw_body.empty()) {
        err_out = {400, {
            {"ok", false},
            {"error", "empty_body"},
            {"message", "Request body must be a JSON object"},
            {"zero_unload", true}
        }};
        return false;
    }
    nlohmann::json parsed = nlohmann::json::parse(raw_body, nullptr, /*allow_exceptions=*/false);
    if (parsed.is_discarded() || !parsed.is_object()) {
        err_out = {400, {
            {"ok", false},
            {"error", "invalid_json"},
            {"message", "Invalid JSON object payload"},
            {"zero_unload", true}
        }};
        return false;
    }
    out = std::move(parsed);
    return true;
}

inline DeltaSeamHttpResponse handle_deltaseam_inject_json(DeltaSeamService& svc,
                                                          const std::string& raw_body) {
    nlohmann::json req;
    DeltaSeamHttpResponse err;
    if (!parse_json_object_bounded(raw_body, svc.max_raw_request_bytes(), req, err)) {
        return err;
    }
    const auto r = svc.handle_inject_request(req);
    return {r.http_status, r.body};
}

inline DeltaSeamHttpResponse handle_deltaseam_status_json(const DeltaSeamService& svc,
                                                          const std::string& raw_body_or_session_id = "") {
    if (raw_body_or_session_id.empty()) {
        return {200, svc.status_json("")};
    }
    if (raw_body_or_session_id.front() == '{') {
        nlohmann::json req;
        DeltaSeamHttpResponse err;
        if (!parse_json_object_bounded(raw_body_or_session_id, 65536u, req, err)) {
            return err;
        }
        const std::string sid = req.value("session_id", std::string());
        if (!sid.empty() && !is_safe_ident(sid)) {
            return {400, {{"ok", false}, {"error", "invalid_session_id"}, {"zero_unload", true}}};
        }
        return {200, svc.status_json(sid)};
    }
    if (!is_safe_ident(raw_body_or_session_id)) {
        return {400, {{"ok", false}, {"error", "invalid_session_id"}, {"zero_unload", true}}};
    }
    return {200, svc.status_json(raw_body_or_session_id)};
}

inline DeltaSeamHttpResponse handle_mcard_attach_json(DeltaSeamService& svc,
                                                      const std::string& raw_body) {
    nlohmann::json req;
    DeltaSeamHttpResponse err;
    if (!parse_json_object_bounded(raw_body, svc.max_raw_request_bytes(), req, err)) {
        return err;
    }
    return svc.handle_mcard_attach(req);
}

inline DeltaSeamHttpResponse handle_mcard_detach_json(DeltaSeamService& svc,
                                                      const std::string& raw_body) {
    nlohmann::json req;
    DeltaSeamHttpResponse err;
    if (!parse_json_object_bounded(raw_body, svc.max_raw_request_bytes(), req, err)) {
        return err;
    }
    return svc.handle_mcard_detach(req);
}

} // namespace deltaseam_service
} // namespace nemochonk
} // namespace hf
