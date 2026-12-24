#pragma once

// ============================================================================
// R10-3: Lossless .clm v2 Zstd-3 Framed Container (NFCLMZ2 / NFPCK v3-class)
// ----------------------------------------------------------------------------
// Header-only C++20, zero link-time external dependencies, ASan/UBSan clean.
//
// Eliminates the three measured overheads in legacy Tier-2 64 B ClmRecord .clm:
//   1. Bypasses the 18.75% (12 B / 64 B) dead sequential-tag64 + zero-ctrl tax.
//   2. Content-addressed exact file deduplication via built-in SHA-256 + byte
//      equality verification (saves 51.93 MiB on workspaces_dev_ai_cai_cold.clm).
//   3. Front-coded LCP + ULEB128 VarInt sorted path manifest compressed with
//      Zstd-3 (5.51 MiB -> 0.30 MiB in R10-3 benchmarks).
//   4. 256 KiB independent framed payload table (32 B/frame) with per-frame
//      FNV-1a64 (compressed) + IEEE CRC32 (uncompressed) verification for O(1)
//      single-file / byte-range random access without scanning the archive.
//
// Codec loading:
//   - Dynamically loads libzstd.so.1 via dlopen() on POSIX platforms (zero
//     link-time dependency; plain g++ -std=c++20 -ldl compiles cleanly).
//   - Gracefully falls back to uncompressed stored frames if libzstd is absent
//     or if compression does not shrink a given frame.
// ============================================================================

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#  include <dlfcn.h>
#  define NEMOCHONK_CLM_ZSTD_HAS_DLOPEN 1
#else
#  define NEMOCHONK_CLM_ZSTD_HAS_DLOPEN 0
#endif

namespace hf {
namespace nemochonk {
namespace clm_zstd {

inline constexpr std::array<uint8_t, 8> kMagic = {'N', 'F', 'C', 'L', 'M', 'Z', '2', '\0'};
inline constexpr uint32_t kFormatVersion      = 2u;
inline constexpr uint32_t kDefaultFrameSize   = 256u * 1024u; // 256 KiB (R10-3 sweet spot)
inline constexpr uint32_t kMinFrameSize       = 4u * 1024u;   // 4 KiB
inline constexpr uint32_t kMaxFrameSize       = 16u * 1024u * 1024u; // 16 MiB
inline constexpr int      kDefaultZstdLevel   = 3;
inline constexpr size_t   kHeaderBytes        = 128ULL;
inline constexpr size_t   kFrameEntryBytes    = 32ULL;

inline constexpr uint32_t kHeaderFlagHasZstd  = 1u << 0;
inline constexpr uint8_t  kEntryFlagDir       = 1u << 0;
inline constexpr uint8_t  kEntryFlagAlias     = 1u << 1;

enum class CodecId : uint32_t {
    Raw  = 0u,
    Zstd = 1u,
};

inline const char* codec_name(CodecId c) noexcept {
    switch (c) {
        case CodecId::Raw:  return "raw";
        case CodecId::Zstd: return "zstd";
    }
    return "unknown";
}

// ----------------------------------------------------------------------------
// Portable Little-Endian Serialization Helpers (zero unaligned casts)
// ----------------------------------------------------------------------------

inline void put_u32_le(uint8_t* dst, uint32_t v) noexcept {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    dst[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    dst[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

inline void put_u64_le(uint8_t* dst, uint64_t v) noexcept {
    for (int i = 0; i < 8; ++i) {
        dst[i] = static_cast<uint8_t>((v >> (i * 8)) & 0xFFu);
    }
}

inline uint32_t get_u32_le(const uint8_t* src) noexcept {
    return static_cast<uint32_t>(src[0]) |
           (static_cast<uint32_t>(src[1]) << 8) |
           (static_cast<uint32_t>(src[2]) << 16) |
           (static_cast<uint32_t>(src[3]) << 24);
}

inline uint64_t get_u64_le(const uint8_t* src) noexcept {
    uint64_t v = 0ULL;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(src[i]) << (i * 8);
    }
    return v;
}

inline void append_uvarint(std::vector<uint8_t>& out, uint64_t v) {
    do {
        uint8_t b = static_cast<uint8_t>(v & 0x7Fu);
        v >>= 7;
        if (v != 0ULL) b |= 0x80u;
        out.push_back(b);
    } while (v != 0ULL);
}

inline bool read_uvarint(const uint8_t* data, size_t len, size_t& pos, uint64_t& out) noexcept {
    out = 0ULL;
    unsigned shift = 0u;
    while (pos < len) {
        const uint8_t b = data[pos++];
        if (shift >= 64u || (shift == 63u && b > 1u)) {
            return false;
        }
        out |= static_cast<uint64_t>(b & 0x7Fu) << shift;
        if ((b & 0x80u) == 0u) {
            return true;
        }
        shift += 7u;
    }
    return false;
}

// ----------------------------------------------------------------------------
// Checksums & Cryptographic SHA-256 (pure C++20, zero external dependencies)
// ----------------------------------------------------------------------------

inline uint64_t fnv1a64(const void* data, size_t len) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t h = 0xCBF29CE484222325ULL;
    for (size_t i = 0ULL; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 0x100000001B3ULL;
    }
    return h;
}

inline uint32_t crc32_ieee(const void* data, size_t len) noexcept {
    static const std::array<uint32_t, 256> kTable = []() {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0u; i < 256u; ++i) {
            uint32_t c = i;
            for (int b = 0; b < 8; ++b) {
                c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            }
            t[i] = c;
        }
        return t;
    }();
    const auto* p = static_cast<const uint8_t*>(data);
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0ULL; i < len; ++i) {
        crc = kTable[(crc ^ p[i]) & 0xFFu] ^ (crc >> 8);
    }
    return crc ^ 0xFFFFFFFFu;
}

using Sha256Digest = std::array<uint8_t, 32>;

inline uint32_t sha256_rotr(uint32_t x, unsigned n) noexcept {
    return (x >> n) | (x << (32u - n));
}

inline Sha256Digest sha256(const void* data, size_t len) noexcept {
    static constexpr std::array<uint32_t, 64> kK = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };

    std::array<uint32_t, 8> h = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };

    auto compress = [&](const uint8_t blk[64]) noexcept {
        uint32_t w[64]{};
        for (size_t i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(blk[i * 4]) << 24) |
                   (static_cast<uint32_t>(blk[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(blk[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(blk[i * 4 + 3]);
        }
        for (size_t i = 16; i < 64; ++i) {
            const uint32_t s0 = sha256_rotr(w[i - 15], 7) ^ sha256_rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = sha256_rotr(w[i - 2], 17) ^ sha256_rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (size_t i = 0; i < 64; ++i) {
            const uint32_t s1 = sha256_rotr(e, 6) ^ sha256_rotr(e, 11) ^ sha256_rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + s1 + ch + kK[i] + w[i];
            const uint32_t s0 = sha256_rotr(a, 2) ^ sha256_rotr(a, 13) ^ sha256_rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = s0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    };

    const auto* p = static_cast<const uint8_t*>(data);
    size_t offset = 0ULL;
    while (len - offset >= 64ULL) {
        compress(p + offset);
        offset += 64ULL;
    }

    uint8_t tail[128]{};
    const size_t rem = len - offset;
    if (rem > 0ULL) {
        std::memcpy(tail, p + offset, rem);
    }
    tail[rem] = 0x80u;
    const size_t pad_blocks = (rem >= 56ULL) ? 2ULL : 1ULL;
    const size_t total_tail = pad_blocks * 64ULL;
    const uint64_t bit_len = static_cast<uint64_t>(len) * 8ULL;
    for (int i = 0; i < 8; ++i) {
        tail[total_tail - 1ULL - static_cast<size_t>(i)] =
            static_cast<uint8_t>((bit_len >> (i * 8)) & 0xFFu);
    }
    compress(tail);
    if (pad_blocks == 2ULL) {
        compress(tail + 64);
    }

    Sha256Digest out{};
    for (size_t i = 0; i < 8; ++i) {
        out[i * 4]     = static_cast<uint8_t>((h[i] >> 24) & 0xFFu);
        out[i * 4 + 1] = static_cast<uint8_t>((h[i] >> 16) & 0xFFu);
        out[i * 4 + 2] = static_cast<uint8_t>((h[i] >> 8) & 0xFFu);
        out[i * 4 + 3] = static_cast<uint8_t>(h[i] & 0xFFu);
    }
    return out;
}

// ----------------------------------------------------------------------------
// Dynamic libzstd.so.1 Loader (zero link-time dependency, clean fallback)
// ----------------------------------------------------------------------------

class ZstdDynLib {
public:
    using CompressBoundFn = size_t (*)(size_t);
    using CompressFn      = size_t (*)(void*, size_t, const void*, size_t, int);
    using DecompressFn    = size_t (*)(void*, size_t, const void*, size_t);
    using IsErrorFn       = unsigned (*)(size_t);

    static const ZstdDynLib& instance() noexcept {
        static const ZstdDynLib kLib;
        return kLib;
    }

    bool available() const noexcept { return loaded_; }

    bool compress(const uint8_t* src,
                  size_t src_size,
                  int level,
                  std::vector<uint8_t>& dst) const {
        if (!loaded_) return false;
        const size_t bound = fn_compress_bound_(src_size);
        dst.resize(bound);
        const size_t n = fn_compress_(dst.data(), bound, src, src_size, level);
        if (fn_is_error_(n) != 0u) {
            dst.clear();
            return false;
        }
        dst.resize(n);
        return true;
    }

    bool decompress(const uint8_t* src,
                    size_t src_size,
                    size_t expected_raw_size,
                    std::vector<uint8_t>& dst) const {
        if (!loaded_) return false;
        dst.resize(expected_raw_size);
        if (expected_raw_size == 0ULL) {
            return true;
        }
        const size_t n = fn_decompress_(dst.data(), expected_raw_size, src, src_size);
        if (fn_is_error_(n) != 0u || n != expected_raw_size) {
            dst.clear();
            return false;
        }
        return true;
    }

private:
    ZstdDynLib() noexcept {
#if NEMOCHONK_CLM_ZSTD_HAS_DLOPEN
        static constexpr const char* kCandidates[] = {
            "libzstd.so.1",
            "libzstd.so",
            "libzstd.1.dylib",
            "libzstd.dylib",
        };
        for (const char* name : kCandidates) {
            void* h = ::dlopen(name, RTLD_LAZY | RTLD_LOCAL);
            if (!h) continue;
            auto cb = reinterpret_cast<CompressBoundFn>(::dlsym(h, "ZSTD_compressBound"));
            auto c  = reinterpret_cast<CompressFn>(::dlsym(h, "ZSTD_compress"));
            auto d  = reinterpret_cast<DecompressFn>(::dlsym(h, "ZSTD_decompress"));
            auto ie = reinterpret_cast<IsErrorFn>(::dlsym(h, "ZSTD_isError"));
            if (cb && c && d && ie) {
                handle_            = h;
                fn_compress_bound_ = cb;
                fn_compress_       = c;
                fn_decompress_     = d;
                fn_is_error_       = ie;
                loaded_            = true;
                break;
            }
            ::dlclose(h);
        }
#endif
    }

    bool            loaded_            = false;
    void*           handle_            = nullptr;
    CompressBoundFn fn_compress_bound_ = nullptr;
    CompressFn      fn_compress_       = nullptr;
    DecompressFn    fn_decompress_     = nullptr;
    IsErrorFn       fn_is_error_       = nullptr;
};

inline bool zstd_available() noexcept {
    return ZstdDynLib::instance().available();
}

// ----------------------------------------------------------------------------
// On-Disk Format Structures (logical views; serialized explicitly LE)
// ----------------------------------------------------------------------------

struct ArchiveHeader {
    std::array<uint8_t, 8> magic = kMagic;
    uint32_t version              = kFormatVersion;
    uint32_t frame_size           = kDefaultFrameSize;
    uint32_t flags                = 0u;
    uint32_t manifest_codec       = static_cast<uint32_t>(CodecId::Raw);
    uint64_t raw_payload_bytes    = 0ULL; // sum of all logical file bytes before dedup
    uint64_t unique_payload_bytes = 0ULL; // sum of unique content bytes after dedup
    uint64_t total_entries        = 0ULL; // files + dirs
    uint64_t unique_blobs         = 0ULL;
    uint64_t frame_count          = 0ULL;
    uint64_t frame_table_offset   = 0ULL;
    uint64_t manifest_offset      = 0ULL;
    uint32_t manifest_comp_size   = 0u;
    uint32_t manifest_raw_size    = 0u;
    uint32_t manifest_crc32       = 0u;
    uint32_t reserved0            = 0u;
    uint64_t manifest_fnv64       = 0ULL;
    uint64_t frame_table_fnv64    = 0ULL;
    uint64_t header_fnv64         = 0ULL; // FNV-1a64 of serialized bytes [0..111]
    uint64_t dedup_saved_bytes    = 0ULL;
};

struct FrameEntry {
    uint64_t comp_offset = 0ULL;
    uint32_t comp_size   = 0u;
    uint32_t raw_size    = 0u;
    uint32_t crc32       = 0u;
    uint32_t codec_flags = static_cast<uint32_t>(CodecId::Raw);
    uint64_t fnv64       = 0ULL; // FNV-1a64 of stored (compressed or raw) bytes
};

struct ManifestEntry {
    std::string path;
    uint8_t     flags     = 0u;
    uint32_t    blob_id   = 0u;
    uint64_t    file_size = 0ULL;
    uint32_t    crc32     = 0u;
    bool        is_dir() const noexcept { return (flags & kEntryFlagDir) != 0u; }
    bool        is_alias() const noexcept { return (flags & kEntryFlagAlias) != 0u; }
};

struct ArchiveStats {
    size_t   total_entries         = 0ULL;
    size_t   file_count            = 0ULL;
    size_t   dir_count             = 0ULL;
    size_t   unique_blobs          = 0ULL;
    size_t   dedup_alias_files     = 0ULL;
    uint64_t raw_payload_bytes     = 0ULL;
    uint64_t unique_payload_bytes  = 0ULL;
    uint64_t dedup_saved_bytes     = 0ULL;
    size_t   manifest_raw_bytes    = 0ULL;
    size_t   manifest_comp_bytes   = 0ULL;
    size_t   frame_count           = 0ULL;
    size_t   frame_table_bytes     = 0ULL;
    size_t   zstd_frames           = 0ULL;
    size_t   raw_frames            = 0ULL;
    uint64_t archive_total_bytes   = 0ULL;
    bool     used_zstd             = false;

    double overall_compression_ratio() const noexcept {
        return (archive_total_bytes == 0ULL)
                   ? 0.0
                   : static_cast<double>(raw_payload_bytes) /
                         static_cast<double>(archive_total_bytes);
    }
    double manifest_compression_ratio() const noexcept {
        return (manifest_comp_bytes == 0ULL)
                   ? 0.0
                   : static_cast<double>(manifest_raw_bytes) /
                         static_cast<double>(manifest_comp_bytes);
    }
};

struct WriterOptions {
    uint32_t frame_size         = kDefaultFrameSize;
    int      zstd_level         = kDefaultZstdLevel;
    bool     force_uncompressed = false;
};

// ----------------------------------------------------------------------------
// Header / Frame Table Serialization
// ----------------------------------------------------------------------------

inline std::array<uint8_t, kHeaderBytes> serialize_header(const ArchiveHeader& h) noexcept {
    std::array<uint8_t, kHeaderBytes> b{};
    std::memcpy(b.data() + 0, h.magic.data(), 8);
    put_u32_le(b.data() + 8, h.version);
    put_u32_le(b.data() + 12, h.frame_size);
    put_u32_le(b.data() + 16, h.flags);
    put_u32_le(b.data() + 20, h.manifest_codec);
    put_u64_le(b.data() + 24, h.raw_payload_bytes);
    put_u64_le(b.data() + 32, h.unique_payload_bytes);
    put_u64_le(b.data() + 40, h.total_entries);
    put_u64_le(b.data() + 48, h.unique_blobs);
    put_u64_le(b.data() + 56, h.frame_count);
    put_u64_le(b.data() + 64, h.frame_table_offset);
    put_u64_le(b.data() + 72, h.manifest_offset);
    put_u32_le(b.data() + 80, h.manifest_comp_size);
    put_u32_le(b.data() + 84, h.manifest_raw_size);
    put_u32_le(b.data() + 88, h.manifest_crc32);
    put_u32_le(b.data() + 92, h.reserved0);
    put_u64_le(b.data() + 96, h.manifest_fnv64);
    put_u64_le(b.data() + 104, h.frame_table_fnv64);
    const uint64_t hdr_hash = fnv1a64(b.data(), 112ULL);
    put_u64_le(b.data() + 112, hdr_hash);
    put_u64_le(b.data() + 120, h.dedup_saved_bytes);
    return b;
}

inline bool deserialize_header(const uint8_t* src,
                               size_t len,
                               ArchiveHeader& out,
                               std::string* err = nullptr) noexcept {
    if (src == nullptr || len < kHeaderBytes) {
        if (err) *err = "truncated archive header";
        return false;
    }
    if (std::memcmp(src, kMagic.data(), 8) != 0) {
        if (err) *err = "invalid .clm v2 magic";
        return false;
    }
    const uint64_t expected_fnv = get_u64_le(src + 112);
    const uint64_t actual_fnv   = fnv1a64(src, 112ULL);
    if (expected_fnv != actual_fnv) {
        if (err) *err = "archive header checksum mismatch";
        return false;
    }
    ArchiveHeader h{};
    std::memcpy(h.magic.data(), src, 8);
    h.version              = get_u32_le(src + 8);
    h.frame_size           = get_u32_le(src + 12);
    h.flags                = get_u32_le(src + 16);
    h.manifest_codec       = get_u32_le(src + 20);
    h.raw_payload_bytes    = get_u64_le(src + 24);
    h.unique_payload_bytes = get_u64_le(src + 32);
    h.total_entries        = get_u64_le(src + 40);
    h.unique_blobs         = get_u64_le(src + 48);
    h.frame_count          = get_u64_le(src + 56);
    h.frame_table_offset   = get_u64_le(src + 64);
    h.manifest_offset      = get_u64_le(src + 72);
    h.manifest_comp_size   = get_u32_le(src + 80);
    h.manifest_raw_size    = get_u32_le(src + 84);
    h.manifest_crc32       = get_u32_le(src + 88);
    h.reserved0            = get_u32_le(src + 92);
    h.manifest_fnv64       = get_u64_le(src + 96);
    h.frame_table_fnv64    = get_u64_le(src + 104);
    h.header_fnv64         = expected_fnv;
    h.dedup_saved_bytes    = get_u64_le(src + 120);

    if (h.version != kFormatVersion) {
        if (err) *err = "unsupported .clm v2 format version";
        return false;
    }
    if (h.frame_size < kMinFrameSize || h.frame_size > kMaxFrameSize) {
        if (err) *err = "invalid frame size in header";
        return false;
    }
    if (h.manifest_codec != static_cast<uint32_t>(CodecId::Raw) &&
        h.manifest_codec != static_cast<uint32_t>(CodecId::Zstd)) {
        if (err) *err = "unknown manifest codec id";
        return false;
    }
    out = h;
    return true;
}

inline void serialize_frame_entry(const FrameEntry& f, uint8_t dst[kFrameEntryBytes]) noexcept {
    put_u64_le(dst + 0, f.comp_offset);
    put_u32_le(dst + 8, f.comp_size);
    put_u32_le(dst + 12, f.raw_size);
    put_u32_le(dst + 16, f.crc32);
    put_u32_le(dst + 20, f.codec_flags);
    put_u64_le(dst + 24, f.fnv64);
}

inline FrameEntry deserialize_frame_entry(const uint8_t src[kFrameEntryBytes]) noexcept {
    FrameEntry f{};
    f.comp_offset = get_u64_le(src + 0);
    f.comp_size   = get_u32_le(src + 8);
    f.raw_size    = get_u32_le(src + 12);
    f.crc32       = get_u32_le(src + 16);
    f.codec_flags = get_u32_le(src + 20);
    f.fnv64       = get_u64_le(src + 24);
    return f;
}

inline std::string normalize_path(std::string_view raw) {
    std::string s(raw);
    for (char& ch : s) {
        if (ch == '\\') ch = '/';
    }
    while (!s.empty() && s.front() == '/') {
        s.erase(s.begin());
    }
    return s;
}

// ----------------------------------------------------------------------------
// ArchiveWriter
// ----------------------------------------------------------------------------

class ArchiveWriter {
public:
    explicit ArchiveWriter(WriterOptions opts = WriterOptions{}) : opts_(opts) {
        if (opts_.frame_size < kMinFrameSize) opts_.frame_size = kMinFrameSize;
        if (opts_.frame_size > kMaxFrameSize) opts_.frame_size = kMaxFrameSize;
    }

    bool add_directory(std::string_view path) {
        const std::string norm = normalize_path(path);
        if (norm.empty()) return false;
        PendingEntry pe{};
        pe.is_dir = true;
        entries_[norm] = pe;
        return true;
    }

    bool add_file(std::string_view path, const uint8_t* data, size_t len) {
        const std::string norm = normalize_path(path);
        if (norm.empty()) return false;
        if (len > 0ULL && data == nullptr) return false;

        PendingEntry pe{};
        pe.is_dir    = false;
        pe.file_size = static_cast<uint64_t>(len);
        pe.crc32     = crc32_ieee(data, len);
        pe.digest    = sha256(data, len);

        const uint64_t bucket_key = get_u64_le(pe.digest.data());
        uint32_t blob_id = std::numeric_limits<uint32_t>::max();
        auto range = dedup_index_.equal_range(bucket_key);
        for (auto it = range.first; it != range.second; ++it) {
            const BlobRecord& existing = blobs_[it->second];
            if (existing.size == len && existing.digest == pe.digest) {
                const bool bytes_match =
                    (len == 0ULL) ||
                    (std::memcmp(payload_stream_.data() + existing.offset, data, len) == 0);
                if (bytes_match) {
                    blob_id = it->second;
                    pe.is_alias = true;
                    break;
                }
            }
        }

        if (blob_id == std::numeric_limits<uint32_t>::max()) {
            blob_id = static_cast<uint32_t>(blobs_.size());
            BlobRecord br{};
            br.offset = payload_stream_.size();
            br.size   = len;
            br.crc32  = pe.crc32;
            br.digest = pe.digest;
            if (len > 0ULL) {
                payload_stream_.insert(payload_stream_.end(), data, data + len);
            }
            blobs_.push_back(br);
            dedup_index_.emplace(bucket_key, blob_id);
        }

        pe.blob_id     = blob_id;
        entries_[norm] = pe;
        return true;
    }

    bool add_file(std::string_view path, std::string_view text) {
        return add_file(path,
                        reinterpret_cast<const uint8_t*>(text.data()),
                        text.size());
    }

    bool add_file(std::string_view path, const std::vector<uint8_t>& bytes) {
        return add_file(path, bytes.data(), bytes.size());
    }

    bool add_file_from_disk(std::string_view archive_path, const std::string& disk_path) {
        std::ifstream ifs(disk_path, std::ios::binary | std::ios::ate);
        if (!ifs) return false;
        const std::streamoff sz = ifs.tellg();
        if (sz < 0) return false;
        ifs.seekg(0, std::ios::beg);
        std::vector<uint8_t> buf(static_cast<size_t>(sz));
        if (sz > 0 && !ifs.read(reinterpret_cast<char*>(buf.data()), sz)) {
            return false;
        }
        return add_file(archive_path, buf.data(), buf.size());
    }

    bool write_to_buffer(std::vector<uint8_t>& out,
                         ArchiveStats* out_stats = nullptr,
                         std::string* err = nullptr) const {
        out.clear();
        if (out_stats) *out_stats = ArchiveStats{};

        const bool use_zstd = !opts_.force_uncompressed && zstd_available();
        const auto& zstd = ZstdDynLib::instance();

        ArchiveStats stats{};
        stats.total_entries        = entries_.size();
        stats.unique_blobs         = blobs_.size();
        stats.unique_payload_bytes = static_cast<uint64_t>(payload_stream_.size());

        // 1. Build front-coded LCP sorted manifest + unique blob table.
        std::vector<uint8_t> raw_manifest;
        raw_manifest.reserve(blobs_.size() * 8ULL + entries_.size() * 16ULL + 16ULL);
        append_uvarint(raw_manifest, static_cast<uint64_t>(blobs_.size()));
        for (const BlobRecord& br : blobs_) {
            append_uvarint(raw_manifest, static_cast<uint64_t>(br.size));
            uint8_t crc_buf[4]{};
            put_u32_le(crc_buf, br.crc32);
            raw_manifest.insert(raw_manifest.end(), crc_buf, crc_buf + 4);
        }

        append_uvarint(raw_manifest, static_cast<uint64_t>(entries_.size()));
        std::string prev_path;
        for (const auto& kv : entries_) {
            const std::string& path = kv.first;
            const PendingEntry& pe  = kv.second;
            size_t lcp = 0ULL;
            const size_t lim = std::min(prev_path.size(), path.size());
            while (lcp < lim && prev_path[lcp] == path[lcp]) {
                ++lcp;
            }
            const size_t suffix_len = path.size() - lcp;
            append_uvarint(raw_manifest, static_cast<uint64_t>(lcp));
            append_uvarint(raw_manifest, static_cast<uint64_t>(suffix_len));
            if (suffix_len > 0ULL) {
                raw_manifest.insert(raw_manifest.end(),
                                    reinterpret_cast<const uint8_t*>(path.data() + lcp),
                                    reinterpret_cast<const uint8_t*>(path.data() + path.size()));
            }
            uint8_t flags = 0u;
            if (pe.is_dir) {
                flags |= kEntryFlagDir;
                ++stats.dir_count;
            } else {
                ++stats.file_count;
                stats.raw_payload_bytes += pe.file_size;
                if (pe.is_alias) {
                    flags |= kEntryFlagAlias;
                    ++stats.dedup_alias_files;
                }
            }
            raw_manifest.push_back(flags);
            if (!pe.is_dir) {
                append_uvarint(raw_manifest, static_cast<uint64_t>(pe.blob_id));
            }
            prev_path = path;
        }
        stats.dedup_saved_bytes =
            (stats.raw_payload_bytes >= stats.unique_payload_bytes)
                ? (stats.raw_payload_bytes - stats.unique_payload_bytes)
                : 0ULL;
        stats.manifest_raw_bytes = raw_manifest.size();

        if (raw_manifest.size() > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
            if (err) *err = "manifest exceeds u32 size limit";
            return false;
        }

        // Compress manifest if Zstd helps.
        CodecId manifest_codec = CodecId::Raw;
        std::vector<uint8_t> stored_manifest = raw_manifest;
        if (use_zstd && !raw_manifest.empty()) {
            std::vector<uint8_t> comp;
            if (zstd.compress(raw_manifest.data(), raw_manifest.size(), opts_.zstd_level, comp) &&
                comp.size() < raw_manifest.size()) {
                stored_manifest = std::move(comp);
                manifest_codec  = CodecId::Zstd;
                stats.used_zstd = true;
            }
        }
        stats.manifest_comp_bytes = stored_manifest.size();

        // 2. Reserve header space and compress payload in independent frames.
        out.resize(kHeaderBytes, 0u);
        std::vector<FrameEntry> frames;
        const size_t total_raw = payload_stream_.size();
        const size_t frame_sz  = static_cast<size_t>(opts_.frame_size);
        const size_t num_frames = (total_raw == 0ULL) ? 0ULL : ((total_raw - 1ULL) / frame_sz + 1ULL);
        frames.reserve(num_frames);

        std::vector<uint8_t> comp_buf;
        for (size_t f = 0ULL; f < num_frames; ++f) {
            const size_t raw_off = f * frame_sz;
            const size_t raw_len = std::min(frame_sz, total_raw - raw_off);
            const uint8_t* raw_ptr = payload_stream_.data() + raw_off;

            FrameEntry fe{};
            fe.comp_offset = static_cast<uint64_t>(out.size());
            fe.raw_size    = static_cast<uint32_t>(raw_len);
            fe.crc32       = crc32_ieee(raw_ptr, raw_len);

            bool compressed = false;
            if (use_zstd) {
                if (zstd.compress(raw_ptr, raw_len, opts_.zstd_level, comp_buf) &&
                    comp_buf.size() < raw_len) {
                    compressed = true;
                }
            }

            if (compressed) {
                fe.codec_flags  = static_cast<uint32_t>(CodecId::Zstd);
                fe.comp_size    = static_cast<uint32_t>(comp_buf.size());
                fe.fnv64        = fnv1a64(comp_buf.data(), comp_buf.size());
                out.insert(out.end(), comp_buf.begin(), comp_buf.end());
                ++stats.zstd_frames;
                stats.used_zstd = true;
            } else {
                fe.codec_flags = static_cast<uint32_t>(CodecId::Raw);
                fe.comp_size   = static_cast<uint32_t>(raw_len);
                fe.fnv64       = fnv1a64(raw_ptr, raw_len);
                out.insert(out.end(), raw_ptr, raw_ptr + raw_len);
                ++stats.raw_frames;
            }
            frames.push_back(fe);
        }

        // 3. Serialize frame table.
        const uint64_t frame_table_offset = static_cast<uint64_t>(out.size());
        std::vector<uint8_t> table_bytes(frames.size() * kFrameEntryBytes, 0u);
        for (size_t i = 0ULL; i < frames.size(); ++i) {
            serialize_frame_entry(frames[i], table_bytes.data() + i * kFrameEntryBytes);
        }
        const uint64_t frame_table_fnv = fnv1a64(table_bytes.data(), table_bytes.size());
        out.insert(out.end(), table_bytes.begin(), table_bytes.end());
        stats.frame_count       = frames.size();
        stats.frame_table_bytes = table_bytes.size();

        // 4. Append manifest.
        const uint64_t manifest_offset = static_cast<uint64_t>(out.size());
        const uint64_t manifest_fnv    = fnv1a64(stored_manifest.data(), stored_manifest.size());
        const uint32_t manifest_crc    = crc32_ieee(raw_manifest.data(), raw_manifest.size());
        out.insert(out.end(), stored_manifest.begin(), stored_manifest.end());

        // 5. Fill header.
        ArchiveHeader hdr{};
        hdr.magic                = kMagic;
        hdr.version              = kFormatVersion;
        hdr.frame_size           = opts_.frame_size;
        hdr.flags                = stats.used_zstd ? kHeaderFlagHasZstd : 0u;
        hdr.manifest_codec       = static_cast<uint32_t>(manifest_codec);
        hdr.raw_payload_bytes    = stats.raw_payload_bytes;
        hdr.unique_payload_bytes = stats.unique_payload_bytes;
        hdr.total_entries        = static_cast<uint64_t>(stats.total_entries);
        hdr.unique_blobs         = static_cast<uint64_t>(stats.unique_blobs);
        hdr.frame_count          = static_cast<uint64_t>(stats.frame_count);
        hdr.frame_table_offset   = frame_table_offset;
        hdr.manifest_offset      = manifest_offset;
        hdr.manifest_comp_size   = static_cast<uint32_t>(stored_manifest.size());
        hdr.manifest_raw_size    = static_cast<uint32_t>(raw_manifest.size());
        hdr.manifest_crc32       = manifest_crc;
        hdr.manifest_fnv64       = manifest_fnv;
        hdr.frame_table_fnv64    = frame_table_fnv;
        hdr.dedup_saved_bytes    = stats.dedup_saved_bytes;

        const auto hdr_bytes = serialize_header(hdr);
        std::memcpy(out.data(), hdr_bytes.data(), kHeaderBytes);

        stats.archive_total_bytes = static_cast<uint64_t>(out.size());
        if (out_stats) *out_stats = stats;
        return true;
    }

    bool write_to_file(const std::string& out_path,
                       ArchiveStats* out_stats = nullptr,
                       std::string* err = nullptr) const {
        std::vector<uint8_t> buf;
        if (!write_to_buffer(buf, out_stats, err)) {
            return false;
        }
        std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            if (err) *err = "failed to open output archive file";
            return false;
        }
        if (!buf.empty() &&
            !ofs.write(reinterpret_cast<const char*>(buf.data()),
                       static_cast<std::streamsize>(buf.size()))) {
            if (err) *err = "failed to write output archive file";
            return false;
        }
        ofs.flush();
        if (!ofs) {
            if (err) *err = "failed to flush output archive file";
            return false;
        }
        return true;
    }

private:
    struct PendingEntry {
        bool         is_dir    = false;
        bool         is_alias  = false;
        uint32_t     blob_id   = 0u;
        uint64_t     file_size = 0ULL;
        uint32_t     crc32     = 0u;
        Sha256Digest digest{};
    };

    struct BlobRecord {
        size_t       offset = 0ULL;
        size_t       size   = 0ULL;
        uint32_t     crc32  = 0u;
        Sha256Digest digest{};
    };

    WriterOptions                                opts_{};
    std::map<std::string, PendingEntry>          entries_{};
    std::vector<BlobRecord>                      blobs_{};
    std::unordered_multimap<uint64_t, uint32_t>  dedup_index_{};
    std::vector<uint8_t>                         payload_stream_{};
};

// ----------------------------------------------------------------------------
// ArchiveReader (O(1) frame seek, zero full-archive scan on random access)
// ----------------------------------------------------------------------------

class ArchiveReader {
public:
    ArchiveReader() = default;

    void close() noexcept {
        file_stream_.close();
        file_mode_      = false;
        mem_data_       = nullptr;
        mem_size_       = 0ULL;
        hdr_            = ArchiveHeader{};
        frames_.clear();
        blob_offsets_.clear();
        blob_sizes_.clear();
        blob_crcs_.clear();
        entries_.clear();
        path_to_idx_.clear();
        last_frames_read_ = 0ULL;
        open_           = false;
    }

    bool open_memory(const uint8_t* data, size_t size, std::string* err = nullptr) {
        close();
        if (data == nullptr || size < kHeaderBytes) {
            if (err) *err = "memory archive too small";
            return false;
        }
        mem_data_  = data;
        mem_size_  = size;
        file_mode_ = false;
        if (!load_metadata(size, err)) {
            close();
            return false;
        }
        open_ = true;
        return true;
    }

    bool open_file(const std::string& path, std::string* err = nullptr) {
        close();
        file_stream_.open(path, std::ios::binary | std::ios::ate);
        if (!file_stream_) {
            if (err) *err = "failed to open archive file";
            return false;
        }
        const std::streamoff sz = file_stream_.tellg();
        if (sz < static_cast<std::streamoff>(kHeaderBytes)) {
            if (err) *err = "archive file smaller than header";
            close();
            return false;
        }
        file_mode_ = true;
        if (!load_metadata(static_cast<size_t>(sz), err)) {
            close();
            return false;
        }
        open_ = true;
        return true;
    }

    bool is_open() const noexcept { return open_; }
    const ArchiveHeader& header() const noexcept { return hdr_; }
    const std::vector<ManifestEntry>& entries() const noexcept { return entries_; }
    const std::vector<FrameEntry>& frames() const noexcept { return frames_; }
    size_t last_frames_read() const noexcept { return last_frames_read_; }

    const ManifestEntry* find_entry(std::string_view path) const {
        if (!open_) return nullptr;
        const std::string norm = normalize_path(path);
        const auto it = path_to_idx_.find(norm);
        if (it == path_to_idx_.end()) return nullptr;
        return &entries_[it->second];
    }

    bool contains(std::string_view path) const {
        return find_entry(path) != nullptr;
    }

    // Reads an exact byte range [offset, offset + length) of a single file with
    // O(1) frame seeking (touches ONLY the frames overlapping the byte range).
    bool read_range(std::string_view path,
                    uint64_t offset,
                    uint64_t length,
                    std::vector<uint8_t>& out,
                    std::string* err = nullptr) const {
        out.clear();
        last_frames_read_ = 0ULL;
        const ManifestEntry* e = find_entry(path);
        if (!e) {
            if (err) *err = "entry not found in archive";
            return false;
        }
        if (e->is_dir()) {
            if (err) *err = "entry is a directory";
            return false;
        }
        if (offset > e->file_size) {
            if (err) *err = "read offset past end of file";
            return false;
        }
        const uint64_t clamped_len = std::min(length, e->file_size - offset);
        if (clamped_len == 0ULL) {
            return true;
        }
        if (e->blob_id >= blob_offsets_.size()) {
            if (err) *err = "invalid blob id in manifest";
            return false;
        }

        const uint64_t g_start = blob_offsets_[e->blob_id] + offset;
        const uint64_t g_end   = g_start + clamped_len;
        const uint64_t fsz     = static_cast<uint64_t>(hdr_.frame_size);
        const size_t first_f   = static_cast<size_t>(g_start / fsz);
        const size_t last_f    = static_cast<size_t>((g_end - 1ULL) / fsz);
        if (last_f >= frames_.size()) {
            if (err) *err = "frame index out of range";
            return false;
        }

        out.reserve(static_cast<size_t>(clamped_len));
        std::vector<uint8_t> frame_raw;
        for (size_t f = first_f; f <= last_f; ++f) {
            if (!read_and_verify_frame(f, frame_raw, err)) {
                out.clear();
                return false;
            }
            ++last_frames_read_;
            const uint64_t f_base = static_cast<uint64_t>(f) * fsz;
            const uint64_t slice_lo = std::max(g_start, f_base) - f_base;
            const uint64_t slice_hi = std::min(g_end, f_base + static_cast<uint64_t>(frame_raw.size())) - f_base;
            if (slice_hi > frame_raw.size() || slice_lo >= slice_hi) {
                if (err) *err = "corrupted frame boundary";
                out.clear();
                return false;
            }
            out.insert(out.end(),
                       frame_raw.begin() + static_cast<std::ptrdiff_t>(slice_lo),
                       frame_raw.begin() + static_cast<std::ptrdiff_t>(slice_hi));
        }
        return true;
    }

    bool read_file(std::string_view path,
                   std::vector<uint8_t>& out,
                   std::string* err = nullptr) const {
        const ManifestEntry* e = find_entry(path);
        if (!e) {
            out.clear();
            last_frames_read_ = 0ULL;
            if (err) *err = "entry not found in archive";
            return false;
        }
        if (e->is_dir()) {
            out.clear();
            last_frames_read_ = 0ULL;
            if (err) *err = "entry is a directory";
            return false;
        }
        if (!read_range(path, 0ULL, e->file_size, out, err)) {
            return false;
        }
        if (crc32_ieee(out.data(), out.size()) != e->crc32) {
            out.clear();
            if (err) *err = "file CRC32 mismatch";
            return false;
        }
        return true;
    }

private:
    bool read_raw_bytes(uint64_t offset, size_t len, uint8_t* dst, std::string* err) const {
        if (len == 0ULL) return true;
        if (file_mode_) {
            file_stream_.clear();
            file_stream_.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
            if (!file_stream_ ||
                !file_stream_.read(reinterpret_cast<char*>(dst),
                                   static_cast<std::streamsize>(len))) {
                if (err) *err = "failed reading bytes from archive file";
                return false;
            }
            return true;
        }
        if (offset > mem_size_ || len > (mem_size_ - static_cast<size_t>(offset))) {
            if (err) *err = "read out of bounds in memory archive";
            return false;
        }
        std::memcpy(dst, mem_data_ + static_cast<size_t>(offset), len);
        return true;
    }

    bool read_and_verify_frame(size_t frame_idx,
                               std::vector<uint8_t>& out_raw,
                               std::string* err) const {
        const FrameEntry& fe = frames_[frame_idx];
        std::vector<uint8_t> comp(fe.comp_size);
        if (!read_raw_bytes(fe.comp_offset, fe.comp_size, comp.data(), err)) {
            return false;
        }
        if (fnv1a64(comp.data(), comp.size()) != fe.fnv64) {
            if (err) *err = "frame compressed FNV-1a64 mismatch";
            return false;
        }
        if (fe.codec_flags == static_cast<uint32_t>(CodecId::Raw)) {
            if (fe.comp_size != fe.raw_size) {
                if (err) *err = "raw frame size mismatch";
                return false;
            }
            out_raw = std::move(comp);
        } else if (fe.codec_flags == static_cast<uint32_t>(CodecId::Zstd)) {
            if (!zstd_available()) {
                if (err) *err = "libzstd.so.1 required to decompress Zstd frame";
                return false;
            }
            if (!ZstdDynLib::instance().decompress(comp.data(), comp.size(), fe.raw_size, out_raw)) {
                if (err) *err = "Zstd frame decompression failed";
                return false;
            }
        } else {
            if (err) *err = "unknown frame codec";
            return false;
        }
        if (crc32_ieee(out_raw.data(), out_raw.size()) != fe.crc32) {
            if (err) *err = "frame uncompressed CRC32 mismatch";
            return false;
        }
        return true;
    }

    bool load_metadata(size_t total_size, std::string* err) {
        uint8_t hdr_buf[kHeaderBytes]{};
        if (!read_raw_bytes(0ULL, kHeaderBytes, hdr_buf, err)) {
            return false;
        }
        if (!deserialize_header(hdr_buf, kHeaderBytes, hdr_, err)) {
            return false;
        }

        // Validate frame table bounds & checksum.
        const uint64_t f_count = hdr_.frame_count;
        if (f_count > (static_cast<uint64_t>(total_size) / kFrameEntryBytes)) {
            if (err) *err = "frame table exceeds archive size";
            return false;
        }
        const size_t table_bytes = static_cast<size_t>(f_count * kFrameEntryBytes);
        if (hdr_.frame_table_offset < kHeaderBytes ||
            hdr_.frame_table_offset > static_cast<uint64_t>(total_size) ||
            table_bytes > (total_size - static_cast<size_t>(hdr_.frame_table_offset))) {
            if (err) *err = "frame table out of bounds";
            return false;
        }

        std::vector<uint8_t> table_raw(table_bytes);
        if (!read_raw_bytes(hdr_.frame_table_offset, table_bytes, table_raw.data(), err)) {
            return false;
        }
        if (fnv1a64(table_raw.data(), table_raw.size()) != hdr_.frame_table_fnv64) {
            if (err) *err = "frame table checksum mismatch";
            return false;
        }
        frames_.resize(static_cast<size_t>(f_count));
        for (size_t i = 0ULL; i < frames_.size(); ++i) {
            frames_[i] = deserialize_frame_entry(table_raw.data() + i * kFrameEntryBytes);
            const FrameEntry& fe = frames_[i];
            if (fe.comp_offset < kHeaderBytes ||
                fe.comp_offset > hdr_.frame_table_offset ||
                static_cast<uint64_t>(fe.comp_size) > (hdr_.frame_table_offset - fe.comp_offset) ||
                fe.raw_size > hdr_.frame_size) {
                if (err) *err = "frame entry bounds corrupted";
                return false;
            }
        }

        // Validate manifest bounds & checksums.
        if (hdr_.manifest_offset > static_cast<uint64_t>(total_size) ||
            static_cast<size_t>(hdr_.manifest_comp_size) >
                (total_size - static_cast<size_t>(hdr_.manifest_offset))) {
            if (err) *err = "manifest out of bounds";
            return false;
        }
        std::vector<uint8_t> man_comp(hdr_.manifest_comp_size);
        if (!read_raw_bytes(hdr_.manifest_offset, hdr_.manifest_comp_size, man_comp.data(), err)) {
            return false;
        }
        if (fnv1a64(man_comp.data(), man_comp.size()) != hdr_.manifest_fnv64) {
            if (err) *err = "manifest compressed FNV-1a64 mismatch";
            return false;
        }
        std::vector<uint8_t> man_raw;
        if (hdr_.manifest_codec == static_cast<uint32_t>(CodecId::Raw)) {
            if (hdr_.manifest_comp_size != hdr_.manifest_raw_size) {
                if (err) *err = "raw manifest size mismatch";
                return false;
            }
            man_raw = std::move(man_comp);
        } else {
            if (!zstd_available()) {
                if (err) *err = "libzstd.so.1 required to decompress manifest";
                return false;
            }
            if (!ZstdDynLib::instance().decompress(
                    man_comp.data(), man_comp.size(), hdr_.manifest_raw_size, man_raw)) {
                if (err) *err = "manifest Zstd decompression failed";
                return false;
            }
        }
        if (crc32_ieee(man_raw.data(), man_raw.size()) != hdr_.manifest_crc32) {
            if (err) *err = "manifest CRC32 mismatch";
            return false;
        }

        // Decode unique blob table.
        size_t pos = 0ULL;
        uint64_t blob_count = 0ULL;
        if (!read_uvarint(man_raw.data(), man_raw.size(), pos, blob_count) ||
            blob_count != hdr_.unique_blobs) {
            if (err) *err = "manifest blob count mismatch";
            return false;
        }
        blob_offsets_.reserve(static_cast<size_t>(blob_count));
        blob_sizes_.reserve(static_cast<size_t>(blob_count));
        blob_crcs_.reserve(static_cast<size_t>(blob_count));
        uint64_t running_off = 0ULL;
        for (uint64_t b = 0ULL; b < blob_count; ++b) {
            uint64_t bsz = 0ULL;
            if (!read_uvarint(man_raw.data(), man_raw.size(), pos, bsz) ||
                bsz > (std::numeric_limits<uint64_t>::max() - running_off) ||
                pos + 4ULL > man_raw.size()) {
                if (err) *err = "corrupted blob table entry";
                return false;
            }
            const uint32_t bcrc = get_u32_le(man_raw.data() + pos);
            pos += 4ULL;
            blob_offsets_.push_back(running_off);
            blob_sizes_.push_back(bsz);
            blob_crcs_.push_back(bcrc);
            running_off += bsz;
        }
        if (running_off != hdr_.unique_payload_bytes) {
            if (err) *err = "blob payload total mismatch";
            return false;
        }

        // Decode front-coded LCP sorted path entries.
        uint64_t entry_count = 0ULL;
        if (!read_uvarint(man_raw.data(), man_raw.size(), pos, entry_count) ||
            entry_count != hdr_.total_entries) {
            if (err) *err = "manifest entry count mismatch";
            return false;
        }
        entries_.reserve(static_cast<size_t>(entry_count));
        path_to_idx_.reserve(static_cast<size_t>(entry_count));
        std::string prev_path;
        for (uint64_t i = 0ULL; i < entry_count; ++i) {
            uint64_t lcp = 0ULL, suffix_len = 0ULL;
            if (!read_uvarint(man_raw.data(), man_raw.size(), pos, lcp) ||
                !read_uvarint(man_raw.data(), man_raw.size(), pos, suffix_len) ||
                lcp > prev_path.size() ||
                suffix_len > (man_raw.size() - pos)) {
                if (err) *err = "corrupted front-coded manifest path";
                return false;
            }
            std::string path;
            path.reserve(static_cast<size_t>(lcp + suffix_len));
            path.append(prev_path, 0ULL, static_cast<size_t>(lcp));
            if (suffix_len > 0ULL) {
                path.append(reinterpret_cast<const char*>(man_raw.data() + pos),
                            static_cast<size_t>(suffix_len));
                pos += static_cast<size_t>(suffix_len);
            }
            if (pos >= man_raw.size()) {
                if (err) *err = "truncated manifest entry flags";
                return false;
            }
            ManifestEntry me{};
            me.path  = path;
            me.flags = man_raw[pos++];
            if (!me.is_dir()) {
                uint64_t bid = 0ULL;
                if (!read_uvarint(man_raw.data(), man_raw.size(), pos, bid) ||
                    bid >= blob_offsets_.size()) {
                    if (err) *err = "invalid manifest blob id";
                    return false;
                }
                me.blob_id   = static_cast<uint32_t>(bid);
                me.file_size = blob_sizes_[me.blob_id];
                me.crc32     = blob_crcs_[me.blob_id];
            }
            path_to_idx_[me.path] = entries_.size();
            entries_.push_back(std::move(me));
            prev_path = std::move(path);
        }
        if (pos != man_raw.size()) {
            if (err) *err = "trailing garbage in manifest";
            return false;
        }
        return true;
    }

    mutable std::ifstream                 file_stream_{};
    bool                                  file_mode_        = false;
    const uint8_t*                        mem_data_         = nullptr;
    size_t                                mem_size_         = 0ULL;
    ArchiveHeader                         hdr_{};
    std::vector<FrameEntry>               frames_{};
    std::vector<uint64_t>                 blob_offsets_{};
    std::vector<uint64_t>                 blob_sizes_{};
    std::vector<uint32_t>                 blob_crcs_{};
    std::vector<ManifestEntry>            entries_{};
    std::unordered_map<std::string, size_t> path_to_idx_{};
    mutable size_t                        last_frames_read_ = 0ULL;
    bool                                  open_             = false;
};

} // namespace clm_zstd
} // namespace nemochonk
} // namespace hf
