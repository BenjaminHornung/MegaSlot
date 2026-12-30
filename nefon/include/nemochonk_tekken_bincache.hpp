#pragma once

// ============================================================================
// Wave-98 T3: Binary .tekken.bin Cache (MSLOTKB1) for < 2 s Cold Boot
//
// Strictly gated by NEFON_TEKKEN_BIN_CACHE=1 (default "0").
// Serializes parsed TekkenTokenizer vocab + special tokens + config/pattern
// metadata into a flat, mmap-friendly binary file keyed by FNV-1a 64-bit hash
// of the canonical tekken.json path.
//
// Integrity & provenance checks (fail-closed -> normal JSON parse + rebuild):
//   - Magic ("MSLOTKB1"), format version (1), header_size (96)
//   - Header Castagnoli CRC32C
//   - Exact file size == sizeof(CacheHeader) + payload_size (no truncation /
//     trailing garbage)
//   - Source tekken.json byte size + mtime (ns) + FNV-1a 64-bit head/tail hash
//   - Full-payload Castagnoli CRC32C
//   - Strict bounds/monotonicity checks on all offset arrays
//   - Atomic write: temp file + fsync + close + rename
// ============================================================================

#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#if defined(__SSE4_2__) && defined(__x86_64__)
#include <nmmintrin.h>
#endif

#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace hf {
namespace nemochonk {
namespace tekken_bincache {

inline constexpr char     kCacheMagic[8]   = {'M', 'S', 'L', 'O', 'T', 'K', 'B', '1'};
inline constexpr uint32_t kCacheVersion    = 1u;
inline constexpr uint32_t kNumNamedSpecial = 16u;
inline constexpr size_t   kEdgeHashBytes   = 65536u; // 64 KiB head + 64 KiB tail

inline constexpr uint32_t kFlagHasPattern       = 1u << 0;
inline constexpr uint32_t kFlagHasDefaultEffort = 1u << 1;

// Exact 96-byte little-endian POD header.
struct CacheHeader {
    char     magic[8];                   //  0..7   "MSLOTKB1"
    uint32_t version;                    //  8..11  1
    uint32_t header_size;                // 12..15  sizeof(CacheHeader) == 96
    uint64_t src_file_size;              // 16..23  source tekken.json bytes
    int64_t  src_mtime_ns;               // 24..31  source tekken.json mtime in ns
    uint64_t src_head_tail_fnv64;        // 32..39  FNV-1a 64 over size+head+tail
    uint64_t payload_size;               // 40..47  exact payload bytes after header
    uint32_t payload_crc32c;             // 48..51  Castagnoli CRC32C of payload
    int32_t  vocab_size;                 // 52..55  final vocab_size_
    int32_t  default_num_special_tokens; // 56..59  default_num_special_tokens_
    uint32_t num_base_tokens;            // 60..63  number of base vocab entries
    uint32_t num_special_tokens;         // 64..67  number of special token entries
    uint32_t num_reasoning_values;       // 68..71  reasoning_values_.size()
    uint32_t flags;                      // 72..75  kFlag*
    uint32_t base_count;                 // 76..79  base token count for logging
    uint32_t reserved0;                  // 80..83  must be 0
    uint32_t reserved1;                  // 84..87  must be 0
    uint32_t header_pad;                 // 88..91  must be 0
    uint32_t header_crc32c;              // 92..95  CRC32C of bytes [0..91]
};

static_assert(sizeof(CacheHeader) == 96u, "CacheHeader must be exactly 96 bytes");
static_assert(offsetof(CacheHeader, header_crc32c) == 92u, "header_crc32c must be at offset 92");

struct SourceProvenance {
    uint64_t file_size = 0u;
    int64_t  mtime_ns = 0;
    uint64_t head_tail_fnv64 = 0u;
};

struct TokenEntry {
    int32_t     id = 0;
    std::string bytes;
};

struct CachePayloadData {
    int32_t  vocab_size = 262144;
    int32_t  default_num_special_tokens = 1000;
    uint32_t base_count = 0u;
    std::array<int64_t, kNumNamedSpecial> special_ids{};
    std::string pattern;
    std::string default_reasoning_effort = "high";
    std::vector<std::string> reasoning_values = {"none", "low", "high", "max"};
    std::vector<TokenEntry> base_tokens;
    std::vector<TokenEntry> special_tokens;
};

// ----------------------------------------------------------------------------
// Checksums: FNV-1a 64-bit & Castagnoli CRC32C (poly 0x82F63B78)
// ----------------------------------------------------------------------------

inline uint64_t fnv1a64_update(uint64_t h, const void* data, size_t len) noexcept {
    const auto* p = static_cast<const unsigned char*>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

inline uint64_t fnv1a64(const void* data, size_t len) noexcept {
    return fnv1a64_update(14695981039346656037ULL, data, len);
}

inline constexpr std::array<uint32_t, 256> make_crc32c_table() noexcept {
    std::array<uint32_t, 256> t{};
    for (uint32_t i = 0; i < 256u; ++i) {
        uint32_t c = i;
        for (int k = 0; k < 8; ++k) {
            c = (c & 1u) ? ((c >> 1) ^ 0x82F63B78u) : (c >> 1);
        }
        t[i] = c;
    }
    return t;
}

inline uint32_t crc32c_sw(uint32_t crc, const void* data, size_t len) noexcept {
    static constexpr auto kTable = make_crc32c_table();
    const auto* p = static_cast<const unsigned char*>(data);
    for (size_t i = 0; i < len; ++i) {
        crc = kTable[(crc ^ p[i]) & 0xFFu] ^ (crc >> 8);
    }
    return crc;
}

inline uint32_t crc32c_update(uint32_t crc, const void* data, size_t len) noexcept {
#if defined(__SSE4_2__) && defined(__x86_64__)
    const auto* p = static_cast<const unsigned char*>(data);
    size_t i = 0u;
    uint64_t c = crc;
    while (i + 8u <= len) {
        uint64_t v = 0u;
        std::memcpy(&v, p + i, 8u);
        c = _mm_crc32_u64(c, v);
        i += 8u;
    }
    uint32_t c32 = static_cast<uint32_t>(c);
    while (i < len) {
        c32 = _mm_crc32_u8(c32, p[i]);
        ++i;
    }
    return c32;
#else
    return crc32c_sw(crc, data, len);
#endif
}

inline uint32_t crc32c(const void* data, size_t len) noexcept {
    return crc32c_update(0xFFFFFFFFu, data, len) ^ 0xFFFFFFFFu;
}

// ----------------------------------------------------------------------------
// Safe little-endian binary helpers (zero unaligned access UB)
// ----------------------------------------------------------------------------

template <typename T>
inline void append_pod(std::vector<uint8_t>& buf, const T& v) {
    const size_t off = buf.size();
    buf.resize(off + sizeof(T));
    std::memcpy(buf.data() + off, &v, sizeof(T));
}

inline void append_bytes(std::vector<uint8_t>& buf, const void* ptr, size_t len) {
    if (len == 0u) return;
    const auto* p = static_cast<const uint8_t*>(ptr);
    buf.insert(buf.end(), p, p + len);
}

template <typename T>
inline bool read_pod(const uint8_t* base, size_t total, size_t& cursor, T& out) noexcept {
    if (cursor > total || total - cursor < sizeof(T)) return false;
    std::memcpy(&out, base + cursor, sizeof(T));
    cursor += sizeof(T);
    return true;
}

inline bool read_slice(
    const uint8_t* base,
    size_t total,
    size_t& cursor,
    size_t len,
    const uint8_t*& out_ptr) noexcept
{
    if (cursor > total || total - cursor < len) return false;
    out_ptr = base + cursor;
    cursor += len;
    return true;
}

inline uint32_t compute_header_crc32c(const CacheHeader& h) noexcept {
    return crc32c(&h, offsetof(CacheHeader, header_crc32c));
}

inline std::string hex_u64(uint64_t v) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string s(16, '0');
    for (int i = 15; i >= 0; --i) {
        s[static_cast<size_t>(i)] = kHex[v & 0xFu];
        v >>= 4;
    }
    return s;
}

inline std::string resolve_cache_filename(const std::string& tk_path) {
    std::error_code ec;
    const std::filesystem::path canon = std::filesystem::weakly_canonical(tk_path, ec);
    const std::string key = ec ? tk_path : canon.string();
    return "tekken_" + hex_u64(fnv1a64(key.data(), key.size())) + ".mslot_bin_v1";
}

inline std::vector<std::string> candidate_cache_paths(
    const std::string& tk_path,
    const std::string& explicit_dir)
{
    const std::string fname = resolve_cache_filename(tk_path);
    std::vector<std::string> out;
    auto push_unique = [&](const std::filesystem::path& dir) {
        if (dir.empty()) return;
        const std::string full = (dir / fname).string();
        for (const auto& existing : out) {
            if (existing == full) return;
        }
        out.push_back(full);
    };

    if (!explicit_dir.empty()) {
        push_unique(std::filesystem::path(explicit_dir));
        return out;
    }

    // Default lookup/write order:
    // 1. Alongside tekken.json (if writable)
    // 2. $XDG_CACHE_HOME/megaslot/tekken or $HOME/.cache/megaslot/tekken
    // 3. /tmp/megaslot_tekken_cache
    push_unique(std::filesystem::path(tk_path).parent_path());
    if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg && xdg[0] != '\0') {
        push_unique(std::filesystem::path(xdg) / "megaslot" / "tekken");
    } else if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
        push_unique(std::filesystem::path(home) / ".cache" / "megaslot" / "tekken");
    }
    push_unique(std::filesystem::path("/tmp/megaslot_tekken_cache"));
    return out;
}

// ----------------------------------------------------------------------------
// Source file provenance (size + mtime_ns + FNV-1a 64 over first/last 64 KiB)
// ----------------------------------------------------------------------------

#if defined(__unix__) || defined(__APPLE__)
inline bool pread_exact(int fd, uint8_t* dst, size_t len, off_t offset) noexcept {
    size_t got = 0u;
    while (got < len) {
        const ssize_t n = ::pread(fd, dst + got, len - got, offset + static_cast<off_t>(got));
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        got += static_cast<size_t>(n);
    }
    return true;
}

inline bool write_all_fd(int fd, const void* data, size_t len) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    size_t written = 0u;
    while (written < len) {
        const ssize_t n = ::write(fd, p + written, len - written);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        written += static_cast<size_t>(n);
    }
    return true;
}

inline bool compute_source_provenance(
    const std::string& path,
    SourceProvenance& out,
    std::string& err)
{
    out = {};
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        err = std::string("open failed: ") + std::strerror(errno);
        return false;
    }
    struct FdGuard {
        int fd;
        ~FdGuard() { if (fd >= 0) ::close(fd); }
    } fg{fd};

    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        err = std::string("fstat failed: ") + std::strerror(errno);
        return false;
    }
    if (!S_ISREG(st.st_mode) || st.st_size < 0) {
        err = "source is not a regular file";
        return false;
    }
    out.file_size = static_cast<uint64_t>(st.st_size);
#if defined(__APPLE__)
    out.mtime_ns = static_cast<int64_t>(st.st_mtimespec.tv_sec) * 1000000000LL +
                   static_cast<int64_t>(st.st_mtimespec.tv_nsec);
#else
    out.mtime_ns = static_cast<int64_t>(st.st_mtim.tv_sec) * 1000000000LL +
                   static_cast<int64_t>(st.st_mtim.tv_nsec);
#endif

    uint64_t h = 14695981039346656037ULL;
    h = fnv1a64_update(h, &out.file_size, sizeof(out.file_size));

    if (out.file_size <= 2u * kEdgeHashBytes) {
        std::vector<uint8_t> buf(static_cast<size_t>(out.file_size));
        if (!buf.empty() && !pread_exact(fd, buf.data(), buf.size(), 0)) {
            err = "pread full file failed";
            return false;
        }
        h = fnv1a64_update(h, buf.data(), buf.size());
    } else {
        std::vector<uint8_t> buf(kEdgeHashBytes);
        if (!pread_exact(fd, buf.data(), kEdgeHashBytes, 0)) {
            err = "pread head failed";
            return false;
        }
        h = fnv1a64_update(h, buf.data(), kEdgeHashBytes);
        constexpr uint64_t kSep = 0x9E3779B97F4A7C15ULL;
        h = fnv1a64_update(h, &kSep, sizeof(kSep));
        const off_t tail_off = static_cast<off_t>(out.file_size - kEdgeHashBytes);
        if (!pread_exact(fd, buf.data(), kEdgeHashBytes, tail_off)) {
            err = "pread tail failed";
            return false;
        }
        h = fnv1a64_update(h, buf.data(), kEdgeHashBytes);
    }
    out.head_tail_fnv64 = h;
    return true;
}
#else
inline bool compute_source_provenance(
    const std::string&,
    SourceProvenance&,
    std::string& err)
{
    err = "binary cache unsupported on this platform";
    return false;
}
#endif

// ----------------------------------------------------------------------------
// Payload Serialization (contiguous flat arrays, zero JSON/base64 overhead)
// ----------------------------------------------------------------------------

inline bool serialize_token_table(
    const std::vector<TokenEntry>& entries,
    std::vector<uint8_t>& out,
    std::string& err)
{
    const size_t count = entries.size();
    if (count > std::numeric_limits<uint32_t>::max()) {
        err = "too many token entries";
        return false;
    }
    uint64_t blob_bytes = 0u;
    for (const auto& e : entries) {
        if (e.bytes.size() > std::numeric_limits<uint32_t>::max()) {
            err = "token entry exceeds uint32 length";
            return false;
        }
        blob_bytes += e.bytes.size();
        if (blob_bytes > std::numeric_limits<uint32_t>::max()) {
            err = "token byte blob exceeds 4 GiB";
            return false;
        }
    }

    for (const auto& e : entries) {
        append_pod<int32_t>(out, e.id);
    }
    uint32_t cur_off = 0u;
    for (const auto& e : entries) {
        append_pod<uint32_t>(out, cur_off);
        cur_off += static_cast<uint32_t>(e.bytes.size());
    }
    append_pod<uint32_t>(out, cur_off);
    append_pod<uint64_t>(out, blob_bytes);
    const size_t blob_start = out.size();
    out.resize(blob_start + static_cast<size_t>(blob_bytes));
    size_t wp = blob_start;
    for (const auto& e : entries) {
        if (!e.bytes.empty()) {
            std::memcpy(out.data() + wp, e.bytes.data(), e.bytes.size());
            wp += e.bytes.size();
        }
    }
    return true;
}

inline bool build_serialized_image(
    const SourceProvenance& prov,
    const CachePayloadData& data,
    std::vector<uint8_t>& payload_out,
    CacheHeader& header_out,
    std::string& err)
{
    if (data.base_tokens.size() > std::numeric_limits<uint32_t>::max() ||
        data.special_tokens.size() > std::numeric_limits<uint32_t>::max() ||
        data.reasoning_values.size() > std::numeric_limits<uint32_t>::max() ||
        data.pattern.size() > std::numeric_limits<uint32_t>::max() ||
        data.default_reasoning_effort.size() > std::numeric_limits<uint32_t>::max()) {
        err = "payload field exceeds uint32 limit";
        return false;
    }

    size_t est = 256u + data.pattern.size() + data.default_reasoning_effort.size() +
                 (data.base_tokens.size() + data.special_tokens.size()) * 16u;
    payload_out.clear();
    payload_out.reserve(est);

    for (size_t i = 0; i < kNumNamedSpecial; ++i) {
        append_pod<int64_t>(payload_out, data.special_ids[i]);
    }

    const uint32_t pat_len = static_cast<uint32_t>(data.pattern.size());
    append_pod<uint32_t>(payload_out, pat_len);
    append_bytes(payload_out, data.pattern.data(), pat_len);

    const uint32_t eff_len = static_cast<uint32_t>(data.default_reasoning_effort.size());
    append_pod<uint32_t>(payload_out, eff_len);
    append_bytes(payload_out, data.default_reasoning_effort.data(), eff_len);

    for (const auto& rv : data.reasoning_values) {
        if (rv.size() > std::numeric_limits<uint32_t>::max()) {
            err = "reasoning value exceeds uint32 limit";
            return false;
        }
        const uint32_t rlen = static_cast<uint32_t>(rv.size());
        append_pod<uint32_t>(payload_out, rlen);
        append_bytes(payload_out, rv.data(), rlen);
    }

    if (!serialize_token_table(data.base_tokens, payload_out, err)) return false;
    if (!serialize_token_table(data.special_tokens, payload_out, err)) return false;

    header_out = {};
    std::memcpy(header_out.magic, kCacheMagic, sizeof(kCacheMagic));
    header_out.version = kCacheVersion;
    header_out.header_size = static_cast<uint32_t>(sizeof(CacheHeader));
    header_out.src_file_size = prov.file_size;
    header_out.src_mtime_ns = prov.mtime_ns;
    header_out.src_head_tail_fnv64 = prov.head_tail_fnv64;
    header_out.payload_size = static_cast<uint64_t>(payload_out.size());
    header_out.payload_crc32c = crc32c(payload_out.data(), payload_out.size());
    header_out.vocab_size = data.vocab_size;
    header_out.default_num_special_tokens = data.default_num_special_tokens;
    header_out.num_base_tokens = static_cast<uint32_t>(data.base_tokens.size());
    header_out.num_special_tokens = static_cast<uint32_t>(data.special_tokens.size());
    header_out.num_reasoning_values = static_cast<uint32_t>(data.reasoning_values.size());
    header_out.flags = (data.pattern.empty() ? 0u : kFlagHasPattern) |
                       (data.default_reasoning_effort.empty() ? 0u : kFlagHasDefaultEffort);
    header_out.base_count = data.base_count;
    header_out.reserved0 = 0u;
    header_out.reserved1 = 0u;
    header_out.header_pad = 0u;
    header_out.header_crc32c = compute_header_crc32c(header_out);
    return true;
}

// ----------------------------------------------------------------------------
// Atomic Write (temp + fsync + close + rename)
// ----------------------------------------------------------------------------

inline bool write_cache_atomic(
    const std::string& cache_path,
    const CacheHeader& header,
    const std::vector<uint8_t>& payload,
    std::string& err)
{
#if defined(__unix__) || defined(__APPLE__)
    const std::filesystem::path target(cache_path);
    std::error_code ec;
    if (target.has_parent_path()) {
        std::filesystem::create_directories(target.parent_path(), ec);
        if (ec) {
            err = "mkdir failed: " + ec.message();
            return false;
        }
    }

    static std::atomic<uint64_t> g_tmp_seq{0};
    const uint64_t seq = g_tmp_seq.fetch_add(1u, std::memory_order_relaxed);
    const std::string tmp_path = cache_path + ".tmp." +
        std::to_string(static_cast<unsigned long long>(::getpid())) + "." +
        std::to_string(static_cast<unsigned long long>(seq));

    const int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_EXCL, 0644);
    if (fd < 0) {
        err = std::string("open tmp failed: ") + std::strerror(errno);
        return false;
    }

    bool ok = write_all_fd(fd, &header, sizeof(header)) &&
              write_all_fd(fd, payload.data(), payload.size());
    if (ok && ::fsync(fd) != 0) {
        err = std::string("fsync failed: ") + std::strerror(errno);
        ok = false;
    }
    if (::close(fd) != 0 && ok) {
        err = std::string("close failed: ") + std::strerror(errno);
        ok = false;
    }
    if (!ok) {
        if (err.empty()) err = std::string("write failed: ") + std::strerror(errno);
        ::unlink(tmp_path.c_str());
        return false;
    }
    if (::rename(tmp_path.c_str(), cache_path.c_str()) != 0) {
        err = std::string("rename failed: ") + std::strerror(errno);
        ::unlink(tmp_path.c_str());
        return false;
    }
    if (target.has_parent_path()) {
        const int dfd = ::open(target.parent_path().c_str(), O_RDONLY);
        if (dfd >= 0) {
            (void)::fsync(dfd);
            ::close(dfd);
        }
    }
    return true;
#else
    (void)cache_path; (void)header; (void)payload;
    err = "atomic write unsupported on this platform";
    return false;
#endif
}

// ----------------------------------------------------------------------------
// mmap-backed Zero-Copy Validation & Zero-JSON Deserialization
// ----------------------------------------------------------------------------

template <typename EmitFn>
inline bool parse_token_table(
    const uint8_t* payload,
    size_t payload_size,
    size_t& cursor,
    uint32_t count,
    EmitFn&& emit,
    std::string& err)
{
    const size_t ids_bytes = static_cast<size_t>(count) * sizeof(int32_t);
    const size_t offs_count = static_cast<size_t>(count) + 1u;
    if (offs_count < static_cast<size_t>(count)) {
        err = "offset count overflow";
        return false;
    }
    const size_t offs_bytes = offs_count * sizeof(uint32_t);
    const uint8_t* ids_ptr = nullptr;
    const uint8_t* offs_ptr = nullptr;
    if (!read_slice(payload, payload_size, cursor, ids_bytes, ids_ptr)) {
        err = "truncated token ids array";
        return false;
    }
    if (!read_slice(payload, payload_size, cursor, offs_bytes, offs_ptr)) {
        err = "truncated token offsets array";
        return false;
    }
    uint64_t blob_bytes = 0u;
    if (!read_pod<uint64_t>(payload, payload_size, cursor, blob_bytes)) {
        err = "truncated blob_bytes";
        return false;
    }
    const uint8_t* blob_ptr = nullptr;
    if (blob_bytes > std::numeric_limits<size_t>::max() ||
        !read_slice(payload, payload_size, cursor, static_cast<size_t>(blob_bytes), blob_ptr)) {
        err = "truncated token byte blob";
        return false;
    }

    uint32_t prev_off = 0u;
    std::memcpy(&prev_off, offs_ptr, sizeof(uint32_t));
    if (prev_off != 0u) {
        err = "token offset[0] != 0";
        return false;
    }
    for (uint32_t i = 0u; i < count; ++i) {
        uint32_t next_off = 0u;
        std::memcpy(&next_off, offs_ptr + (static_cast<size_t>(i) + 1u) * sizeof(uint32_t), sizeof(uint32_t));
        if (next_off < prev_off || next_off > blob_bytes) {
            err = "non-monotonic or OOB token offset";
            return false;
        }
        int32_t id = 0;
        std::memcpy(&id, ids_ptr + static_cast<size_t>(i) * sizeof(int32_t), sizeof(int32_t));
        if (id < 0 || id > (1 << 24)) {
            err = "token id out of valid range in cache";
            return false;
        }
        const std::string_view sv(
            reinterpret_cast<const char*>(blob_ptr + prev_off),
            static_cast<size_t>(next_off - prev_off));
        emit(id, sv);
        prev_off = next_off;
    }
    if (prev_off != blob_bytes) {
        err = "token blob trailing bytes mismatch";
        return false;
    }
    return true;
}

template <typename ApplyHeaderFn, typename EmitBaseFn, typename EmitSpecialFn>
inline bool load_and_verify_mmap(
    const std::string& cache_path,
    const SourceProvenance& expected_prov,
    ApplyHeaderFn&& apply_header,
    EmitBaseFn&& emit_base,
    EmitSpecialFn&& emit_special,
    std::string& err)
{
#if defined(__unix__) || defined(__APPLE__)
    const int fd = ::open(cache_path.c_str(), O_RDONLY);
    if (fd < 0) {
        err = std::string("open failed: ") + std::strerror(errno);
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        err = std::string("fstat failed: ") + std::strerror(errno);
        ::close(fd);
        return false;
    }
    if (!S_ISREG(st.st_mode) || st.st_size < static_cast<off_t>(sizeof(CacheHeader))) {
        err = "cache file missing/truncated header";
        ::close(fd);
        return false;
    }
    const size_t file_size = static_cast<size_t>(st.st_size);
    void* mapped = ::mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (mapped == MAP_FAILED) {
        err = std::string("mmap failed: ") + std::strerror(errno);
        return false;
    }
    struct MmapGuard {
        void* ptr;
        size_t len;
        ~MmapGuard() { if (ptr && ptr != MAP_FAILED && len > 0u) ::munmap(ptr, len); }
    } mg{mapped, file_size};

    const auto* base = static_cast<const uint8_t*>(mapped);
    CacheHeader h{};
    std::memcpy(&h, base, sizeof(h));

    if (std::memcmp(h.magic, kCacheMagic, sizeof(kCacheMagic)) != 0) {
        err = "bad magic";
        return false;
    }
    if (h.version != kCacheVersion) {
        err = "version mismatch";
        return false;
    }
    if (h.header_size != sizeof(CacheHeader)) {
        err = "header_size mismatch";
        return false;
    }
    if (h.reserved0 != 0u || h.reserved1 != 0u || h.header_pad != 0u) {
        err = "non-zero reserved header bytes";
        return false;
    }
    if (compute_header_crc32c(h) != h.header_crc32c) {
        err = "header CRC32C mismatch";
        return false;
    }
    if (h.payload_size > std::numeric_limits<size_t>::max() - sizeof(CacheHeader) ||
        file_size != sizeof(CacheHeader) + static_cast<size_t>(h.payload_size)) {
        err = "file size mismatch (truncated or trailing garbage)";
        return false;
    }
    if (h.src_file_size != expected_prov.file_size ||
        h.src_mtime_ns != expected_prov.mtime_ns ||
        h.src_head_tail_fnv64 != expected_prov.head_tail_fnv64) {
        err = "source provenance mismatch (size/mtime/hash)";
        return false;
    }

    const uint8_t* payload = base + sizeof(CacheHeader);
    const size_t payload_size = static_cast<size_t>(h.payload_size);
    if (crc32c(payload, payload_size) != h.payload_crc32c) {
        err = "payload CRC32C mismatch";
        return false;
    }
    if (h.vocab_size < 0 || h.vocab_size > (1 << 24) || h.default_num_special_tokens < 0) {
        err = "invalid vocab metadata";
        return false;
    }

    size_t cursor = 0u;
    std::array<int64_t, kNumNamedSpecial> special_ids{};
    for (size_t i = 0; i < kNumNamedSpecial; ++i) {
        if (!read_pod<int64_t>(payload, payload_size, cursor, special_ids[i])) {
            err = "truncated special_ids";
            return false;
        }
    }

    uint32_t pat_len = 0u;
    const uint8_t* pat_ptr = nullptr;
    if (!read_pod<uint32_t>(payload, payload_size, cursor, pat_len) ||
        !read_slice(payload, payload_size, cursor, pat_len, pat_ptr)) {
        err = "truncated pattern";
        return false;
    }
    const std::string_view pattern(reinterpret_cast<const char*>(pat_ptr), pat_len);

    uint32_t eff_len = 0u;
    const uint8_t* eff_ptr = nullptr;
    if (!read_pod<uint32_t>(payload, payload_size, cursor, eff_len) ||
        !read_slice(payload, payload_size, cursor, eff_len, eff_ptr)) {
        err = "truncated default_reasoning_effort";
        return false;
    }
    const std::string_view default_effort(reinterpret_cast<const char*>(eff_ptr), eff_len);

    std::vector<std::string_view> reasoning_values;
    reasoning_values.reserve(h.num_reasoning_values);
    for (uint32_t i = 0u; i < h.num_reasoning_values; ++i) {
        uint32_t rlen = 0u;
        const uint8_t* rptr = nullptr;
        if (!read_pod<uint32_t>(payload, payload_size, cursor, rlen) ||
            !read_slice(payload, payload_size, cursor, rlen, rptr)) {
            err = "truncated reasoning_values";
            return false;
        }
        reasoning_values.emplace_back(reinterpret_cast<const char*>(rptr), rlen);
    }

    // Validate token tables completely before mutating caller state via callbacks?
    // Caller calls reset() in apply_header after pre-validating offsets!
    const size_t tables_start = cursor;
    auto noop = [](int32_t, std::string_view) {};
    if (!parse_token_table(payload, payload_size, cursor, h.num_base_tokens, noop, err)) return false;
    if (!parse_token_table(payload, payload_size, cursor, h.num_special_tokens, noop, err)) return false;
    if (cursor != payload_size) {
        err = "trailing bytes inside payload";
        return false;
    }

    apply_header(h, special_ids, pattern, default_effort, reasoning_values);

    cursor = tables_start;
    if (!parse_token_table(payload, payload_size, cursor, h.num_base_tokens,
                           std::forward<EmitBaseFn>(emit_base), err)) {
        return false;
    }
    if (!parse_token_table(payload, payload_size, cursor, h.num_special_tokens,
                           std::forward<EmitSpecialFn>(emit_special), err)) {
        return false;
    }
    return true;
#else
    (void)cache_path; (void)expected_prov;
    (void)apply_header; (void)emit_base; (void)emit_special;
    err = "mmap cache unsupported on this platform";
    return false;
#endif
}

} // namespace tekken_bincache
} // namespace nemochonk
} // namespace hf
