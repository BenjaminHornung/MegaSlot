#pragma once

#include "env_compat.hpp"

// Exact-Prefix Multi-Turn Reasoning Restoration.
//
// Coding agents (Claude Code, OpenCode, Cline, ...) drop `reasoning_content` / the
// ` thinking...</think>` block from every *prior* assistant turn when they replay a
// conversation. The chat template then emits
//     <|im_start|>assistant\n<think_placeholder></think_placeholder>...
// instead of the bytes the model actually produced, so the rendered prompt diverges
// from the KV/GDN prefix the engine cached for that session: `PrefixRingCache` misses,
// the whole history is re-prefilled and a long tool loop collapses to ~0% cache hits.
//
// This cache remembers the raw reasoning text of every completed assistant turn and
// re-attaches it to the matching turn of the next request, so the tokenized prompt is
// byte-identical to the cached prefix.
//
// Key = hash chain over the canonical preceding messages, extended with the canonical
// form of the new assistant reply:
//     K_0 = IV,   K_i = H(tag || K_{i-1} || digest(message_i))
// `digest(message_i)` is the SHA-256 of (role, normalized text, canonical tool_calls).
// Canonicalization makes the key robust against what clients rewrite:
//   * `tool_call_id` / `id` / `index` strings are dropped entirely,
//   * tool-call arguments are re-serialized with alphabetically sorted keys at every
//     nesting level (nlohmann::json orders object keys lexicographically),
//   * text is CRLF-normalized and trimmed.
//
// SHA-256 is used rather than BLAKE3 because `third_party/` vendors only httplib.hpp and
// json.hpp, and the ring's BLAKE3-128 lives in a HIP translation unit: this cache has to
// stay usable from CPU-only builds and unit tests.
//
// Bounded LRU, thread-safe. `NEFON_RESTORE_REASONING_ENTRIES` (default 4096) sizes the
// cache, `NEFON_RESTORE_REASONING=0` disables the feature from the environment; a request
// opts out with `"preserve_thinking": false`.

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <list>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "json.hpp"

namespace hf {

// ---------------------------------------------------------------------------
// Minimal self-contained SHA-256 (FIPS 180-4).
// ---------------------------------------------------------------------------
namespace rrc_detail {

inline constexpr uint32_t SHA256_K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

inline uint32_t rotr32(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

inline void sha256_compress(uint32_t h[8], const uint8_t blk[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (static_cast<uint32_t>(blk[i * 4]) << 24) | (static_cast<uint32_t>(blk[i * 4 + 1]) << 16) |
               (static_cast<uint32_t>(blk[i * 4 + 2]) << 8) | static_cast<uint32_t>(blk[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
        const uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const uint32_t ch = (e & f) ^ (~e & g);
        const uint32_t t1 = hh + s1 + ch + SHA256_K[i] + w[i];
        const uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        const uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2 = s0 + mj;
        hh = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }
    h[0] += a;
    h[1] += b;
    h[2] += c;
    h[3] += d;
    h[4] += e;
    h[5] += f;
    h[6] += g;
    h[7] += hh;
}

// Streaming SHA-256 over arbitrary byte ranges.
class Sha256 {
public:
    Sha256() {
        h_[0] = 0x6a09e667u;
        h_[1] = 0xbb67ae85u;
        h_[2] = 0x3c6ef372u;
        h_[3] = 0xa54ff53au;
        h_[4] = 0x510e527fu;
        h_[5] = 0x9b05688cu;
        h_[6] = 0x1f83d9abu;
        h_[7] = 0x5be0cd19u;
    }

    void update(const void* data, size_t len) {
        if (len == 0) return;
        const uint8_t* p = static_cast<const uint8_t*>(data);
        total_ += len;
        if (buflen_ != 0) {
            const size_t take = (64 - buflen_) < len ? (64 - buflen_) : len;
            std::memcpy(buf_ + buflen_, p, take);
            buflen_ += take;
            p += take;
            len -= take;
            if (buflen_ == 64) {
                sha256_compress(h_, buf_);
                buflen_ = 0;
            }
        }
        while (len >= 64) {
            sha256_compress(h_, p);
            p += 64;
            len -= 64;
        }
        if (len != 0) {
            std::memcpy(buf_, p, len);
            buflen_ = len;
        }
    }

    void update(std::string_view s) { update(s.data(), s.size()); }

    void finish(uint8_t out[32]) {
        const uint64_t bit_len = total_ * 8ull;
        const uint8_t pad = 0x80;
        update(&pad, 1);
        const uint8_t zero = 0x00;
        while (buflen_ != 56) update(&zero, 1);
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) len_be[i] = static_cast<uint8_t>(bit_len >> (56 - 8 * i));
        update(len_be, 8);
        for (int i = 0; i < 8; ++i) {
            out[i * 4] = static_cast<uint8_t>(h_[i] >> 24);
            out[i * 4 + 1] = static_cast<uint8_t>(h_[i] >> 16);
            out[i * 4 + 2] = static_cast<uint8_t>(h_[i] >> 8);
            out[i * 4 + 3] = static_cast<uint8_t>(h_[i]);
        }
    }

private:
    uint32_t h_[8];
    uint8_t buf_[64] = {};
    size_t buflen_ = 0;
    uint64_t total_ = 0;
};

inline std::string hex_digest(const uint8_t d[32]) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (size_t i = 0; i < 32; ++i) {
        out[i * 2] = kHex[d[i] >> 4];
        out[i * 2 + 1] = kHex[d[i] & 0x0f];
    }
    return out;
}

inline void sha256_bytes(const void* data, size_t len, uint8_t out[32]) {
    Sha256 ctx;
    ctx.update(data, len);
    ctx.finish(out);
}

inline std::string sha256_hex(std::string_view s) {
    uint8_t d[32];
    sha256_bytes(s.data(), s.size(), d);
    return hex_digest(d);
}

inline std::string_view string_field(const nlohmann::json& object, const char* key) {
    const auto it = object.find(key);
    if (it != object.end() && it->is_string()) {
        return it->get_ref<const std::string&>();
    }
    return {};
}

inline std::string image_digest(const nlohmann::json& part) {
    Sha256 ctx;
    const auto source = part.find("source");
    if (source != part.end() && string_field(*source, "type") == "base64") {
        const auto mime = string_field(*source, "media_type");
        ctx.update("data:");
        ctx.update(mime.empty() ? std::string_view("image/png") : mime);
        ctx.update(";base64,");
        ctx.update(string_field(*source, "data"));
    } else {
        auto url = string_field(part, "image_url");
        const auto image_url = part.find("image_url");
        if (image_url != part.end() && image_url->is_object()) {
            url = string_field(*image_url, "url");
        }
        if (url.empty() && source != part.end()) url = string_field(*source, "url");
        if (url.empty() && source != part.end()) url = string_field(*source, "data");
        if (url.empty()) url = string_field(part, "url");
        if (url.empty()) url = string_field(part, "data");
        ctx.update(url);
    }
    uint8_t digest[32];
    ctx.finish(digest);
    return hex_digest(digest);
}

#if defined(__unix__) || defined(__APPLE__)
// V1 snapshot: magic, LE32 version/count/CRC32C, MRU-first (key, LE32 size, text).
inline constexpr char kSnapshotMagic[] = "NEFONRRC";
inline constexpr uint32_t kSnapshotVersion = 1;
inline constexpr size_t kSnapshotMaxBytes = 512u * 1024u * 1024u;
inline constexpr size_t kSnapshotMaxEntries = 65536;
inline constexpr size_t kSnapshotMaxEntryBytes = 1024u * 1024u;
inline constexpr size_t kSnapshotOverhead = sizeof(kSnapshotMagic) - 1 + 3 * sizeof(uint32_t);
inline constexpr size_t kSnapshotEntryOverhead = 32 + sizeof(uint32_t);

inline uint32_t crc32c_update(uint32_t crc, const void* data, size_t size) {
    static constexpr auto table = [] {
        std::array<uint32_t, 256> values{};
        for (uint32_t i = 0; i < values.size(); ++i) {
            uint32_t c = i;
            for (int bit = 0; bit < 8; ++bit) c = (c >> 1) ^ ((c & 1u) ? 0x82f63b78u : 0u);
            values[i] = c;
        }
        return values;
    }();
    const auto* bytes = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < size; ++i) crc = table[(crc ^ bytes[i]) & 0xffu] ^ (crc >> 8);
    return crc;
}

class SnapshotFile {
public:
    explicit SnapshotFile(std::FILE* file) : file_(file) {}
    ~SnapshotFile() { if (file_) std::fclose(file_); }
    SnapshotFile(const SnapshotFile&) = delete;
    SnapshotFile& operator=(const SnapshotFile&) = delete;

    bool write(const void* data, size_t size) {
        if (std::fwrite(data, 1, size, file_) != size) return false;
        crc_ = crc32c_update(crc_, data, size);
        return true;
    }
    bool read(void* data, size_t size) {
        if (std::fread(data, 1, size, file_) != size) return false;
        crc_ = crc32c_update(crc_, data, size);
        return true;
    }
    bool write_u32(uint32_t value) {
        uint8_t bytes[4];
        for (int i = 0; i < 4; ++i) bytes[i] = static_cast<uint8_t>(value >> (8 * i));
        return write(bytes, sizeof(bytes));
    }
    bool read_u32(uint32_t& value) {
        uint8_t bytes[4];
        if (!read(bytes, sizeof(bytes))) return false;
        value = 0;
        for (int i = 0; i < 4; ++i) value |= static_cast<uint32_t>(bytes[i]) << (8 * i);
        return true;
    }
    bool reserve_checksum() { return std::fseek(file_, sizeof(uint32_t), SEEK_CUR) == 0; }
    bool write_checksum() {
        const uint32_t checksum = ~crc_;
        return std::fseek(file_, kSnapshotOverhead - sizeof(uint32_t), SEEK_SET) == 0 && write_u32(checksum);
    }
    bool read_checksum(uint32_t& checksum) {
        const uint32_t crc = crc_;
        const bool ok = read_u32(checksum);
        crc_ = crc;
        return ok;
    }
    bool matches_checksum(uint32_t checksum) const { return ~crc_ == checksum; }
    bool sync_and_close() {
        const bool synced = std::fflush(file_) == 0 && ::fsync(::fileno(file_)) == 0;
        const bool closed = std::fclose(file_) == 0;
        file_ = nullptr;
        return synced && closed;
    }
    bool at_end() const { return std::fgetc(file_) == EOF && std::feof(file_) && !std::ferror(file_); }

private:
    std::FILE* file_;
    uint32_t crc_ = 0xffffffffu;
};
#endif

} // namespace rrc_detail

// 256-bit canonical conversation key (one SHA-256 digest, four 64-bit words).
struct ReasoningKey {
    uint64_t w[4] = {0, 0, 0, 0};

    bool operator==(const ReasoningKey& o) const noexcept {
        return w[0] == o.w[0] && w[1] == o.w[1] && w[2] == o.w[2] && w[3] == o.w[3];
    }
    bool operator!=(const ReasoningKey& o) const noexcept { return !(*this == o); }
    bool is_zero() const noexcept { return (w[0] | w[1] | w[2] | w[3]) == 0; }

    std::array<uint8_t, 32> bytes() const {
        std::array<uint8_t, 32> b{};
        for (int i = 0; i < 4; ++i) {
            for (int k = 0; k < 8; ++k) b[static_cast<size_t>(i) * 8 + static_cast<size_t>(k)] =
                static_cast<uint8_t>(w[i] >> (56 - 8 * k));
        }
        return b;
    }
    static ReasoningKey from_bytes(const uint8_t b[32]) {
        ReasoningKey k;
        for (int i = 0; i < 4; ++i) {
            uint64_t v = 0;
            for (int k = 0; k < 8; ++k) v = (v << 8) | static_cast<uint64_t>(b[static_cast<size_t>(i) * 8 + static_cast<size_t>(k)]);
            k.w[i] = v;
        }
        return k;
    }
};

struct ReasoningKeyHasher {
    size_t operator()(const ReasoningKey& k) const noexcept {
        uint64_t x = k.w[0] ^ (k.w[1] * 0x9e3779b97f4a7c15ull) ^ (k.w[2] * 0xc2b2ae3d27d4eb4full) ^
                     (k.w[3] * 0x165667b19e3779f9ull);
        x ^= x >> 29;
        x *= 0xbf58476d1ce4e5b9ull;
        x ^= x >> 32;
        return static_cast<size_t>(x);
    }
};

struct ReasoningRestoreConfig {
    bool enabled = true;
    size_t max_entries = 4096;
    // A single reasoning block is capped so a runaway 1M-token think cannot pin memory.
    size_t max_entry_bytes = 64 * 1024;

    static ReasoningRestoreConfig from_env() {
        ReasoningRestoreConfig cfg;
        if (const char* off = hf::env::get("NEFON_RESTORE_REASONING")) {
            cfg.enabled = std::atoi(off) != 0;
        }
        if (const char* n = hf::env::get("NEFON_RESTORE_REASONING_ENTRIES")) {
            const long v = std::atol(n);
            if (v > 0) cfg.max_entries = static_cast<size_t>(v);
            else if (v == 0) cfg.enabled = false;
        }
        return cfg;
    }
};

struct ReasoningRestoreCounters {
    uint64_t restored = 0;  // assistant turns whose stripped reasoning was re-attached
    uint64_t missed = 0;    // assistant turns with stripped reasoning and no cached entry
    uint64_t recorded = 0;  // entries written on completion
    uint64_t evicted = 0;   // LRU evictions
    uint64_t oversized = 0; // skipped records over max_entry_bytes
    uint64_t disabled = 0;  // requests that ran with the feature opted out
};

// Thread-safe bounded LRU of (canonical conversation key -> raw reasoning_content).
class ReasoningRestoreCache {
public:
    ReasoningRestoreCache() : cfg_(ReasoningRestoreConfig::from_env()) {}
    explicit ReasoningRestoreCache(ReasoningRestoreConfig cfg) : cfg_(cfg) {}

    // Replace the configuration; drops every entry when the capacity shrinks below size().
    void configure(ReasoningRestoreConfig cfg) {
        std::lock_guard<std::mutex> lk(mtx_);
        cfg_ = cfg;
        while (map_.size() > cfg_.max_entries && !lru_.empty()) {
            map_.erase(lru_.back());
            lru_.pop_back();
            ++counters_.evicted;
        }
    }

    void set_enabled(bool on) {
        std::lock_guard<std::mutex> lk(mtx_);
        cfg_.enabled = on;
    }
    void set_max_entries(size_t n) {
        std::lock_guard<std::mutex> lk(mtx_);
        cfg_.max_entries = n == 0 ? 1 : n;
        while (map_.size() > cfg_.max_entries && !lru_.empty()) {
            map_.erase(lru_.back());
            lru_.pop_back();
            ++counters_.evicted;
        }
    }

    bool enabled() const {
        std::lock_guard<std::mutex> lk(mtx_);
        return cfg_.enabled;
    }
    size_t capacity() const {
        std::lock_guard<std::mutex> lk(mtx_);
        return cfg_.max_entries;
    }
    size_t size() const {
        std::lock_guard<std::mutex> lk(mtx_);
        return map_.size();
    }
    ReasoningRestoreCounters counters() const {
        std::lock_guard<std::mutex> lk(mtx_);
        return counters_;
    }
    void note_opt_out() {
        std::lock_guard<std::mutex> lk(mtx_);
        ++counters_.disabled;
    }
    void clear() {
        std::lock_guard<std::mutex> lk(mtx_);
        map_.clear();
        lru_.clear();
    }
    void reset_counters() {
        std::lock_guard<std::mutex> lk(mtx_);
        counters_ = ReasoningRestoreCounters{};
    }

    // The destination is replaced only after a complete, flushed snapshot is written.
    bool save_to_file(const std::string& path) const {
#if defined(__unix__) || defined(__APPLE__)
        using namespace rrc_detail;
        if (path.empty() || path.find('\0') != std::string::npos) return false;
        std::lock_guard<std::mutex> io_lock(persistence_mtx_);
        std::vector<std::pair<ReasoningKey, std::string>> snapshot;
        {
            std::lock_guard<std::mutex> lock(mtx_);
            if (!cfg_.enabled || lru_.size() > kSnapshotMaxEntries) return false;
            size_t bytes = kSnapshotOverhead;
            snapshot.reserve(lru_.size());
            for (const auto& key : lru_) {
                const auto& text = map_.at(key).text;
                if (text.empty() || text.size() > kSnapshotMaxEntryBytes ||
                    kSnapshotEntryOverhead + text.size() > kSnapshotMaxBytes - bytes) return false;
                bytes += kSnapshotEntryOverhead + text.size();
                snapshot.emplace_back(key, text);
            }
        }

        const auto slash = path.rfind('/');
        const auto directory = slash == std::string::npos ? std::string(".") : path.substr(0, slash + 1);
        std::string tmp = path + ".tmp.XXXXXX";
        const int fd = ::mkstemp(tmp.data());
        if (fd < 0) return false;
        std::FILE* stream = ::fdopen(fd, "wb");
        if (!stream) {
            ::close(fd);
            ::unlink(tmp.c_str());
            return false;
        }
        SnapshotFile file(stream);
        bool ok = file.write(kSnapshotMagic, sizeof(kSnapshotMagic) - 1) &&
                  file.write_u32(kSnapshotVersion) && file.write_u32(static_cast<uint32_t>(snapshot.size())) &&
                  file.reserve_checksum();
        for (const auto& [key, text] : snapshot) {
            if (!ok) break;
            const auto bytes = key.bytes();
            ok = file.write(bytes.data(), bytes.size()) &&
                 file.write_u32(static_cast<uint32_t>(text.size())) && file.write(text.data(), text.size());
        }
        ok = ok && file.write_checksum();
        const bool synced = file.sync_and_close();
        if (!ok || !synced || std::rename(tmp.c_str(), path.c_str()) != 0) {
            ::unlink(tmp.c_str());
            return false;
        }
        const int directory_fd = ::open(directory.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (directory_fd >= 0) {
            (void)::fsync(directory_fd);
            ::close(directory_fd);
        }
        return true;
#else
        (void)path;
        return false;
#endif
    }

    // Validate the entire bounded snapshot before replacing any live entries.
    bool load_from_file(const std::string& path) {
#if defined(__unix__) || defined(__APPLE__)
        using namespace rrc_detail;
        if (path.empty() || path.find('\0') != std::string::npos) return false;
        std::lock_guard<std::mutex> io_lock(persistence_mtx_);
        const int fd = ::open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC);
        if (fd < 0) return false;
        struct stat st{};
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
            st.st_size < static_cast<off_t>(kSnapshotOverhead) ||
            st.st_size > static_cast<off_t>(kSnapshotMaxBytes)) {
            ::close(fd);
            return false;
        }
        std::FILE* stream = ::fdopen(fd, "rb");
        if (!stream) {
            ::close(fd);
            return false;
        }
        SnapshotFile file(stream);
        char magic[sizeof(kSnapshotMagic) - 1];
        uint32_t version = 0, count = 0, checksum = 0;
        size_t remaining = static_cast<size_t>(st.st_size) - kSnapshotOverhead;
        if (!file.read(magic, sizeof(magic)) || std::memcmp(magic, kSnapshotMagic, sizeof(magic)) != 0 ||
            !file.read_u32(version) || version != kSnapshotVersion || !file.read_u32(count) || !file.read_checksum(checksum) ||
            count > kSnapshotMaxEntries || count > remaining / (kSnapshotEntryOverhead + 1)) return false;

        decltype(lru_) lru;
        decltype(map_) map;
        map.reserve(count);
        for (uint32_t i = 0; i < count; ++i) {
            uint8_t bytes[32];
            uint32_t size = 0;
            if (remaining < kSnapshotEntryOverhead || !file.read(bytes, sizeof(bytes)) ||
                !file.read_u32(size) || size == 0 || size > kSnapshotMaxEntryBytes ||
                size > remaining - kSnapshotEntryOverhead) return false;
            remaining -= kSnapshotEntryOverhead + size;
            std::string text(size, '\0');
            if (!file.read(text.data(), text.size())) return false;
            const auto key = ReasoningKey::from_bytes(bytes);
            lru.push_back(key);
            if (!map.emplace(key, Entry{std::move(text), std::prev(lru.end())}).second) return false;
        }
        if (remaining != 0 || !file.matches_checksum(checksum) || !file.at_end()) return false;

        std::lock_guard<std::mutex> lock(mtx_);
        if (!cfg_.enabled) return false;
        for (auto it = lru.begin(); it != lru.end();) {
            const auto entry = map.find(*it);
            if (entry->second.text.size() > cfg_.max_entry_bytes) {
                map.erase(entry);
                it = lru.erase(it);
            } else {
                ++it;
            }
        }
        while (lru.size() > cfg_.max_entries) {
            map.erase(lru.back());
            lru.pop_back();
        }
        lru_.swap(lru);
        map_.swap(map);
        return true;
#else
        (void)path;
        return false;
#endif
    }

    // Re-attach cached reasoning to every prior assistant turn that lost it. Returns the
    // number of turns restored. `messages` is an OpenAI-style message array; assistant
    // turns may already carry `reasoning_content` (then they are left untouched).
    size_t restore_messages(nlohmann::json& messages) const {
        std::lock_guard<std::mutex> lk(mtx_);
        if (!cfg_.enabled || !messages.is_array() || messages.empty()) return 0;
        ReasoningKey chain{};
        size_t restored = 0;
        for (auto& m : messages) {
            if (!m.is_object()) {
                continue;
            }
            chain = chain_extend(chain, message_digest(m));
            const std::string role = m.value("role", "");
            if (role != "assistant") continue;
            if (has_reasoning(m)) continue;
            auto it = map_.find(chain);
            if (it == map_.end()) {
                ++counters_.missed;
                continue;
            }
            m["reasoning_content"] = it->second.text;
            touch_(it);
            ++counters_.restored;
            ++restored;
        }
        return restored;
    }

    // Record the reasoning of the assistant turn that follows `request_messages`.
    // `assistant_content` is the clean reply text, `tool_calls` the OpenAI tool_calls array
    // (empty/null when the turn had none), `reasoning` the raw `reasoning_content`.
    bool record_turn(const nlohmann::json& request_messages,
                     const std::string& assistant_content,
                     const nlohmann::json& tool_calls,
                     const std::string& reasoning) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (!cfg_.enabled) return false;
        if (!request_messages.is_array()) return false;
        const std::string text = normalize_text(reasoning);
        if (text.empty()) return false;
        if (text.size() > cfg_.max_entry_bytes) {
            ++counters_.oversized;
            return false;
        }

        nlohmann::json reply = nlohmann::json::object();
        reply["role"] = "assistant";
        reply["content"] = assistant_content;
        if (tool_calls.is_array() && !tool_calls.empty()) reply["tool_calls"] = tool_calls;

        ReasoningKey chain{};
        for (const auto& m : request_messages) {
            if (!m.is_object()) continue;
            chain = chain_extend(chain, message_digest(m));
        }
        chain = chain_extend(chain, message_digest(reply));
        insert_(chain, text);
        return true;
    }

    // ---- canonicalization (public: shared with tests and /metrics diagnostics) ----

    // Text of a message content value, CRLF-normalized and trimmed.
    static std::string canonical_text(const nlohmann::json& content) {
        std::string acc;
        append_content(acc, content);
        return normalize_text(acc);
    }

    // Keep anonymous conversation anchors stable as later turns are appended.
    static uint64_t fallback_session_hash(const nlohmann::json& messages) {
        rrc_detail::Sha256 ctx;
        ctx.update("nefon.rrc.session.v1");
        if (messages.is_array()) {
            for (const auto& m : messages) {
                const auto role = rrc_detail::string_field(m, "role");
                if (role != "system" && role != "developer" && role != "user") continue;
                const auto digest = message_digest(m).bytes();
                ctx.update(digest.data(), digest.size());
                if (role == "user") break;
            }
        }
        uint8_t digest[32];
        ctx.finish(digest);
        const uint64_t hash = ReasoningKey::from_bytes(digest).w[0];
        return hash == 0 ? 1 : hash;
    }

    // Canonical tool_calls: ids/index/type dropped, arguments key-sorted at every level.
    static std::string canonical_tool_calls(const nlohmann::json& tool_calls) {
        if (!tool_calls.is_array() || tool_calls.empty()) return std::string();
        std::string out;
        for (const auto& tc : tool_calls) {
            if (!tc.is_object()) continue;
            const nlohmann::json* fn = nullptr;
            if (tc.contains("function") && tc["function"].is_object()) fn = &tc["function"];
            std::string name;
            nlohmann::json args;
            bool has_args = false;
            if (fn != nullptr) {
                name = fn->value("name", "");
                if (fn->contains("arguments")) {
                    args = (*fn)["arguments"];
                    has_args = true;
                }
            } else {
                name = tc.value("name", "");
                if (tc.contains("arguments")) {
                    args = tc["arguments"];
                    has_args = true;
                }
            }
            out += "\x1e<call=";
            out += name;
            out += ">\x1f";
            out += has_args ? canonical_args(args) : std::string("{}");
            out += "</call>";
        }
        return out;
    }

    // Alphabetically key-sorted re-serialization of tool-call arguments.
    static std::string canonical_args(const nlohmann::json& args) {
        if (args.is_null()) return "{}";
        if (args.is_string()) {
            const std::string raw = trim_ascii(args.get<std::string>());
            if (raw.empty()) return "{}";
            try {
                const nlohmann::json parsed = nlohmann::json::parse(raw);
                return parsed.dump();
            } catch (...) {
                return raw;
            }
        }
        if (args.is_object() || args.is_array()) return args.dump();
        return args.dump();
    }

    // 32-byte digest of one canonical message.
    static ReasoningKey message_digest(const nlohmann::json& m) {
        std::string canon;
        canon.reserve(64);
        canon += m.value("role", "");
        canon += '\x1f';
        if (m.contains("content")) canon += canonical_text(m["content"]);
        canon += '\x1f';
        canon += canonical_tool_calls(m.contains("tool_calls") ? m["tool_calls"] : nlohmann::json());
        uint8_t d[32];
        rrc_detail::sha256_bytes(canon.data(), canon.size(), d);
        return ReasoningKey::from_bytes(d);
    }

    // Extend the conversation chain with one message digest.
    static ReasoningKey chain_extend(const ReasoningKey& parent, const ReasoningKey& digest) {
        static constexpr char kTag[] = "nefon.rrc.v1";
        rrc_detail::Sha256 ctx;
        ctx.update(kTag, sizeof(kTag) - 1);
        const auto pb = parent.bytes();
        ctx.update(pb.data(), pb.size());
        const auto db = digest.bytes();
        ctx.update(db.data(), db.size());
        uint8_t out[32];
        ctx.finish(out);
        return ReasoningKey::from_bytes(out);
    }

    // Key of the assistant turn that follows `messages` (extension with `reply` when given).
    static ReasoningKey chain_key(const nlohmann::json& messages, const nlohmann::json& reply = nlohmann::json()) {
        ReasoningKey chain{};
        if (messages.is_array()) {
            for (const auto& m : messages) {
                if (!m.is_object()) continue;
                chain = chain_extend(chain, message_digest(m));
            }
        }
        if (reply.is_object()) chain = chain_extend(chain, message_digest(reply));
        return chain;
    }

    static std::string key_hex(const ReasoningKey& k) {
        const auto b = k.bytes();
        return rrc_detail::hex_digest(b.data());
    }

    static std::string normalize_text(const std::string& s) {
        std::string out;
        out.reserve(s.size());
        bool last_cr = false;
        for (char c : s) {
            if (c == '\r') {
                last_cr = true;
                continue;
            }
            if (c == '\n' && last_cr) {
                last_cr = false;
                out.push_back('\n');
                continue;
            }
            last_cr = false;
            out.push_back(c);
        }
        return trim_ascii(out);
    }

private:
    struct Entry {
        std::string text;
        std::list<ReasoningKey>::iterator pos;
    };

    static std::string trim_ascii(const std::string& s) {
        size_t b = 0;
        while (b < s.size() && (s[b] == ' ' || s[b] == '\t' || s[b] == '\n' || s[b] == '\r')) ++b;
        size_t e = s.size();
        while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\n' || s[e - 1] == '\r')) --e;
        return s.substr(b, e - b);
    }

    static void append_text(std::string& acc, std::string_view text) {
        // Escape the image marker introducer so literal text cannot mimic an image.
        for (const char c : text) {
            if (c == '\x1e') acc += c;
            acc += c;
        }
    }

    static void append_content(std::string& acc, const nlohmann::json& v) {
        if (v.is_null()) return;
        if (v.is_string()) {
            append_text(acc, v.get_ref<const std::string&>());
            return;
        }
        if (v.is_array()) {
            for (const auto& part : v) {
                if (part.is_string()) {
                    append_text(acc, part.get_ref<const std::string&>());
                } else if (part.is_object()) {
                    const auto t = rrc_detail::string_field(part, "type");
                    if (t == "image" || t == "image_url" || t == "input_image") {
                        acc += "\x1e<image:";
                        acc += rrc_detail::image_digest(part);
                        acc += '>';
                    } else if (part.contains("text") && part["text"].is_string()) {
                        append_text(acc, part["text"].get_ref<const std::string&>());
                    } else if (t == "video" || t == "video_url") {
                        acc += "<video>";
                    } else if (t == "audio" || t == "audio_url") {
                        acc += "<audio>";
                    } else if (part.contains("content")) {
                        // tool_result block: canonical from its inner content only.
                        append_content(acc, part["content"]);
                    } else {
                        acc += "<block:";
                        append_text(acc, t);
                        acc += '>';
                    }
                }
            }
            return;
        }
        append_text(acc, v.dump());
    }

    static bool has_reasoning(const nlohmann::json& m) {
        for (const char* key : {"reasoning_content", "reasoning"}) {
            auto it = m.find(key);
            if (it != m.end() && it->is_string() && !trim_ascii(it->get<std::string>()).empty()) return true;
        }
        return false;
    }

    void touch_(std::unordered_map<ReasoningKey, Entry, ReasoningKeyHasher>::iterator it) const {
        lru_.erase(it->second.pos);
        lru_.push_front(it->first);
        it->second.pos = lru_.begin();
    }

    void insert_(const ReasoningKey& key, const std::string& text) {
        auto it = map_.find(key);
        if (it != map_.end()) {
            it->second.text = text;
            touch_(it);
            ++counters_.recorded;
            return;
        }
        while (map_.size() >= cfg_.max_entries && !lru_.empty()) {
            map_.erase(lru_.back());
            lru_.pop_back();
            ++counters_.evicted;
        }
        lru_.push_front(key);
        Entry e;
        e.text = text;
        e.pos = lru_.begin();
        map_.emplace(key, std::move(e));
        ++counters_.recorded;
    }

    mutable std::mutex mtx_;
    mutable std::mutex persistence_mtx_;
    mutable ReasoningRestoreConfig cfg_;
    mutable ReasoningRestoreCounters counters_{};
    mutable std::list<ReasoningKey> lru_;
    mutable std::unordered_map<ReasoningKey, Entry, ReasoningKeyHasher> map_;
};

} // namespace hf
