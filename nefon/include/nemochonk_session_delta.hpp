// nemochonk_session_delta.hpp -- W52: generation-isolated session checkpoints + O(1) delta-append.
//
// Context (read before changing anything here): NemoChonkEngine::save_session() is ALREADY durable
// -- it writes `<path>.tmp`, fsyncs via sync_and_close_file(), and renames. What it is not is
// incremental: every turn rewrites the entire snapshot, which is O(context) and therefore brutal at
// 500K-8M. This module adds the two missing pieces and nothing else:
//
//   * a fixed-size `<path>.manifest` carrying a generation id and the committed delta count, and
//   * an append-only `<path>.delta` journal, so a turn costs O(delta) instead of O(context).
//
// Crash model
// -----------
//   The manifest is the single source of truth for how many journal records are *committed*.
//   Anything past `delta_count`, anything whose CRC fails, and anything whose `generation_id` does
//   not match the manifest is treated as not-there. A base checkpoint bumps `generation_id`, which
//   is what makes stale journal bytes harmless -- truncating `.delta` on compaction is space
//   reclamation, not a correctness requirement. That is why the manifest is written LAST.
//
// O_DIRECT
// --------
//   Only the base checkpoint takes the O_DIRECT fast path, and only when
//   hf::platform::is_native_linux() says so. The manifest and the journal stay buffered+fsync: they
//   are far too small for O_DIRECT to pay for itself, and the alignment padding would cost more
//   than it saves. Any O_DIRECT failure (tmpfs, odd filesystem, EINVAL on an unaligned request)
//   falls back to the buffered path automatically -- a correct write always wins over a fast one.
//
// Header-only and self-contained apart from nefon_platform.hpp.
#ifndef NEMOCHONK_SESSION_DELTA_HPP
#define NEMOCHONK_SESSION_DELTA_HPP

#include "nefon_platform.hpp"

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <io.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#endif

namespace hf {
namespace nemochonk {
namespace session {

// ---------------------------------------------------------------------------------------------
// On-disk constants and records
// ---------------------------------------------------------------------------------------------

inline constexpr std::uint32_t kManifestMagic   = 0x314D534Eu;  // "NSM1" little-endian
inline constexpr std::uint32_t kManifestVersion = 1u;
inline constexpr std::size_t   kDirectBlockBytes = 4096u;
// Sanity ceiling so a corrupt header cannot drive a multi-gigabyte resize() before the CRC is even
// checked. 256 MiB is far above any plausible per-turn delta.
inline constexpr std::uint32_t kMaxPayloadBytes = 256u * 1024u * 1024u;
inline constexpr std::uint64_t kReplayUnlimited = ~std::uint64_t{0};

// Fixed 72-byte little-endian record. Field order is frozen; append new fields by bumping
// kManifestVersion and growing `reserved`, never by reordering.
struct SessionManifest {
    std::uint32_t magic;             // kManifestMagic
    std::uint32_t version;           // kManifestVersion
    std::uint64_t generation_id;     // bumped on every base checkpoint
    std::uint64_t base_hash_lo;      // content hash of the base snapshot (engine-supplied)
    std::uint64_t base_hash_hi;
    std::uint64_t base_bytes;        // size of the base snapshot
    std::uint64_t delta_count;       // committed records in the journal
    std::uint64_t delta_bytes;       // committed bytes in the journal
    std::uint64_t tail_token_count;  // tokens represented by base + committed deltas
    std::uint32_t reserved;          // zero; keeps the struct 8-byte aligned and 72 B total
    std::uint32_t crc32;             // CRC-32 over the preceding 68 bytes
};
static_assert(sizeof(SessionManifest) == 72u, "SessionManifest must stay 72 bytes on disk");
static_assert(offsetof(SessionManifest, crc32) == 68u, "SessionManifest::crc32 must be last");

// Fixed 32-byte journal record header, followed immediately by `payload_bytes` payload bytes.
struct DeltaRecordHeader {
    std::uint64_t generation_id;
    std::uint64_t seq;
    std::uint32_t kind;           // engine-defined record kind
    std::uint32_t payload_bytes;
    std::uint32_t payload_crc32;
    std::uint32_t header_crc32;   // CRC-32 over the preceding 28 bytes
};
static_assert(sizeof(DeltaRecordHeader) == 32u, "DeltaRecordHeader must stay 32 bytes on disk");
static_assert(offsetof(DeltaRecordHeader, header_crc32) == 28u,
              "DeltaRecordHeader::header_crc32 must be last");

// ---------------------------------------------------------------------------------------------
// CRC-32 (ISO-HDLC / zlib polynomial, reflected 0xEDB88320)
// ---------------------------------------------------------------------------------------------

inline std::uint32_t crc32(const void* data, std::size_t n, std::uint32_t seed = 0u) noexcept {
    static const std::uint32_t* table = []() noexcept -> const std::uint32_t* {
        static std::uint32_t t[256];
        for (std::uint32_t i = 0u; i < 256u; ++i) {
            std::uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            t[i] = c;
        }
        return t;
    }();
    if (!data || n == 0u) return seed;
    std::uint32_t c = ~seed;
    const auto* p = static_cast<const std::uint8_t*>(data);
    for (std::size_t i = 0u; i < n; ++i) c = table[(c ^ p[i]) & 0xFFu] ^ (c >> 8);
    return ~c;
}

inline std::uint32_t manifest_crc(const SessionManifest& m) noexcept {
    return crc32(&m, offsetof(SessionManifest, crc32));
}
inline std::uint32_t delta_header_crc(const DeltaRecordHeader& h) noexcept {
    return crc32(&h, offsetof(DeltaRecordHeader, header_crc32));
}

// ---------------------------------------------------------------------------------------------
// Durable write primitives
// ---------------------------------------------------------------------------------------------

inline std::string manifest_path_for(const std::string& base_path) { return base_path + ".manifest"; }
inline std::string delta_path_for(const std::string& base_path)    { return base_path + ".delta"; }

namespace detail {

#if !defined(_WIN32)
inline bool write_all_fd(int fd, const std::uint8_t* p, std::size_t n) noexcept {
    std::size_t done = 0u;
    while (done < n) {
        const ssize_t w = ::write(fd, p + done, n - done);
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) return false;
        done += static_cast<std::size_t>(w);
    }
    return true;
}

// O_DIRECT demands a block-aligned buffer, offset and length, so the tail block is padded here and
// the file is ftruncate()d back to the exact size by the caller.
inline bool write_all_aligned(int fd, const void* data, std::size_t n) noexcept {
    if (n == 0u) return true;
    const std::size_t padded = ((n + kDirectBlockBytes - 1u) / kDirectBlockBytes) * kDirectBlockBytes;
    void* buf = nullptr;
    if (::posix_memalign(&buf, kDirectBlockBytes, padded) != 0 || !buf) return false;
    std::memcpy(buf, data, n);
    if (padded > n) std::memset(static_cast<std::uint8_t*>(buf) + n, 0, padded - n);
    const bool ok = write_all_fd(fd, static_cast<const std::uint8_t*>(buf), padded);
    std::free(buf);
    return ok;
}

// A rename is only durable once the *directory* entry is on stable storage.
inline bool fsync_parent_dir(const std::string& path) noexcept {
    const std::size_t slash = path.find_last_of('/');
    const std::string dir = (slash == std::string::npos) ? std::string(".") : path.substr(0, slash);
    const int dfd = ::open(dir.empty() ? "/" : dir.c_str(), O_RDONLY);
    if (dfd < 0) return false;
    const bool ok = (::fsync(dfd) == 0);
    (void)::close(dfd);
    return ok;
}
#endif  // !_WIN32

}  // namespace detail

// Atomic replace: write `<path>.tmp`, fsync it, rename over `path`, fsync the directory.
// `prefer_o_direct` is only a hint -- on failure the buffered path is retried transparently and
// `*used_o_direct` reports what actually happened.
inline bool atomic_write_file(const std::string& path,
                              const void* data,
                              std::size_t n,
                              bool prefer_o_direct = false,
                              bool* used_o_direct = nullptr) noexcept {
    if (used_o_direct) *used_o_direct = false;
    const std::string tmp = path + ".tmp";
#if defined(_WIN32)
    (void)prefer_o_direct;
    std::FILE* fp = std::fopen(tmp.c_str(), "wb");
    if (!fp) return false;
    bool ok = (n == 0u) || (std::fwrite(data, 1u, n, fp) == n);
    if (ok) ok = (std::fflush(fp) == 0);
    if (ok) {
        const int fd = _fileno(fp);
        ok = (fd >= 0) && (_commit(fd) == 0);
    }
    ok = (std::fclose(fp) == 0) && ok;
    if (!ok) { (void)std::remove(tmp.c_str()); return false; }
    (void)std::remove(path.c_str());  // Windows rename does not replace
    if (std::rename(tmp.c_str(), path.c_str()) != 0) { (void)std::remove(tmp.c_str()); return false; }
    return true;
#else
    for (int attempt = 0; attempt < 2; ++attempt) {
        const bool direct = prefer_o_direct && (attempt == 0);
        int flags = O_WRONLY | O_CREAT | O_TRUNC;
#if defined(O_DIRECT)
        if (direct) flags |= O_DIRECT;
#endif
        const int fd = ::open(tmp.c_str(), flags, 0644);
        if (fd < 0) {
            if (direct) continue;  // O_DIRECT refused at open() -- retry buffered
            return false;
        }
        bool ok = direct ? detail::write_all_aligned(fd, data, n)
                         : detail::write_all_fd(fd, static_cast<const std::uint8_t*>(data), n);
        if (ok && direct) ok = (::ftruncate(fd, static_cast<off_t>(n)) == 0);
        if (ok) ok = (::fsync(fd) == 0);
        const bool closed = (::close(fd) == 0);
        ok = ok && closed;
        if (!ok) {
            (void)::unlink(tmp.c_str());
            if (direct) continue;  // e.g. EINVAL from an unaligned write on tmpfs
            return false;
        }
        if (::rename(tmp.c_str(), path.c_str()) != 0) {
            (void)::unlink(tmp.c_str());
            return false;
        }
        (void)detail::fsync_parent_dir(path);
        if (used_o_direct) *used_o_direct = direct;
        return true;
    }
    return false;
#endif
}

// ---------------------------------------------------------------------------------------------
// Manifest
// ---------------------------------------------------------------------------------------------

inline bool write_manifest(const std::string& manifest_path, SessionManifest m) noexcept {
    m.magic = kManifestMagic;
    m.version = kManifestVersion;
    m.reserved = 0u;
    m.crc32 = manifest_crc(m);
    return atomic_write_file(manifest_path, &m, sizeof(m), /*prefer_o_direct=*/false, nullptr);
}

// Returns false for a missing, short, wrong-magic, wrong-version or CRC-failing manifest. Every one
// of those means "fall back to the base snapshot alone" -- never a hard error.
inline bool read_manifest(const std::string& manifest_path, SessionManifest& out) noexcept {
    std::FILE* fp = std::fopen(manifest_path.c_str(), "rb");
    if (!fp) return false;
    SessionManifest m{};
    const std::size_t got = std::fread(&m, 1u, sizeof(m), fp);
    (void)std::fclose(fp);
    if (got != sizeof(m)) return false;
    if (m.magic != kManifestMagic || m.version != kManifestVersion) return false;
    if (m.crc32 != manifest_crc(m)) return false;
    out = m;
    return true;
}

// ---------------------------------------------------------------------------------------------
// Journal
// ---------------------------------------------------------------------------------------------

// Appends one record as a single write() of header+payload, then fsyncs. The single write keeps a
// crash from interleaving a header with another thread's payload; the caller still serialises
// appends per session.
inline bool append_delta(const std::string& delta_path,
                         std::uint64_t generation_id,
                         std::uint64_t seq,
                         std::uint32_t kind,
                         const void* payload,
                         std::size_t payload_bytes) noexcept {
    if (payload_bytes > kMaxPayloadBytes) return false;
    DeltaRecordHeader h{};
    h.generation_id = generation_id;
    h.seq = seq;
    h.kind = kind;
    h.payload_bytes = static_cast<std::uint32_t>(payload_bytes);
    h.payload_crc32 = crc32(payload, payload_bytes);
    h.header_crc32 = delta_header_crc(h);

    std::vector<std::uint8_t> rec(sizeof(h) + payload_bytes);
    std::memcpy(rec.data(), &h, sizeof(h));
    if (payload_bytes > 0u) std::memcpy(rec.data() + sizeof(h), payload, payload_bytes);

#if defined(_WIN32)
    std::FILE* fp = std::fopen(delta_path.c_str(), "ab");
    if (!fp) return false;
    bool ok = (std::fwrite(rec.data(), 1u, rec.size(), fp) == rec.size());
    if (ok) ok = (std::fflush(fp) == 0);
    if (ok) {
        const int fd = _fileno(fp);
        ok = (fd >= 0) && (_commit(fd) == 0);
    }
    return (std::fclose(fp) == 0) && ok;
#else
    const int fd = ::open(delta_path.c_str(), O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (fd < 0) return false;
    bool ok = detail::write_all_fd(fd, rec.data(), rec.size());
    if (ok) ok = (::fsync(fd) == 0);
    const bool closed = (::close(fd) == 0);
    return ok && closed;
#endif
}

enum class ReplayStop {
    kEndOfJournal,    // clean EOF
    kCommittedLimit,  // reached the manifest's delta_count
    kTornTail,        // short header/payload, or an implausible payload_bytes
    kBadHeaderCrc,
    kBadPayloadCrc,
    kStaleGeneration, // record belongs to an older base -- leftovers, not an error
    kAborted,         // the caller's callback returned false
    kIoError,
};

inline const char* replay_stop_name(ReplayStop s) noexcept {
    switch (s) {
        case ReplayStop::kEndOfJournal:   return "end-of-journal";
        case ReplayStop::kCommittedLimit: return "committed-limit";
        case ReplayStop::kTornTail:       return "torn-tail";
        case ReplayStop::kBadHeaderCrc:   return "bad-header-crc";
        case ReplayStop::kBadPayloadCrc:  return "bad-payload-crc";
        case ReplayStop::kStaleGeneration:return "stale-generation";
        case ReplayStop::kAborted:        return "aborted";
        case ReplayStop::kIoError:        return "io-error";
    }
    return "?";
}

struct ReplayResult {
    std::uint64_t applied;     // records handed to the callback
    std::uint64_t good_bytes;  // byte offset just past the last good record
    ReplayStop    stop;

    // True when nothing was lost: a clean EOF or exactly the committed count.
    bool clean() const noexcept {
        return stop == ReplayStop::kEndOfJournal || stop == ReplayStop::kCommittedLimit;
    }
};

// Replays the journal, stopping at the first record that is torn, CRC-bad, or from another
// generation. `good_bytes` is where the file should be truncated to drop the damaged tail.
// `on_record(const DeltaRecordHeader&, const uint8_t* payload, size_t n) -> bool`; returning false
// stops the replay with kAborted.
template <class Fn>
inline ReplayResult replay_deltas(const std::string& delta_path,
                                  std::uint64_t generation_id,
                                  std::uint64_t committed_count,
                                  Fn&& on_record) {
    ReplayResult res{0u, 0u, ReplayStop::kEndOfJournal};
    std::FILE* fp = std::fopen(delta_path.c_str(), "rb");
    if (!fp) {
        res.stop = (errno == ENOENT) ? ReplayStop::kEndOfJournal : ReplayStop::kIoError;
        return res;
    }
    std::vector<std::uint8_t> payload;
    for (;;) {
        if (committed_count != kReplayUnlimited && res.applied >= committed_count) {
            res.stop = ReplayStop::kCommittedLimit;
            break;
        }
        DeltaRecordHeader h{};
        const std::size_t got = std::fread(&h, 1u, sizeof(h), fp);
        if (got == 0u) { res.stop = ReplayStop::kEndOfJournal; break; }
        if (got != sizeof(h)) { res.stop = ReplayStop::kTornTail; break; }
        if (h.header_crc32 != delta_header_crc(h)) { res.stop = ReplayStop::kBadHeaderCrc; break; }
        if (h.generation_id != generation_id) { res.stop = ReplayStop::kStaleGeneration; break; }
        if (h.payload_bytes > kMaxPayloadBytes) { res.stop = ReplayStop::kTornTail; break; }
        payload.assign(h.payload_bytes, 0u);
        if (h.payload_bytes > 0u) {
            const std::size_t pg = std::fread(payload.data(), 1u, h.payload_bytes, fp);
            if (pg != h.payload_bytes) { res.stop = ReplayStop::kTornTail; break; }
        }
        if (crc32(payload.data(), payload.size()) != h.payload_crc32) {
            res.stop = ReplayStop::kBadPayloadCrc;
            break;
        }
        if (!on_record(static_cast<const DeltaRecordHeader&>(h), payload.data(), payload.size())) {
            res.stop = ReplayStop::kAborted;
            break;
        }
        ++res.applied;
        res.good_bytes += sizeof(h) + static_cast<std::uint64_t>(h.payload_bytes);
    }
    (void)std::fclose(fp);
    return res;
}

// Drops a damaged tail. Safe to call with good_bytes == 0 (empties the journal).
inline bool truncate_journal(const std::string& delta_path, std::uint64_t good_bytes) noexcept {
#if defined(_WIN32)
    std::FILE* fp = std::fopen(delta_path.c_str(), "rb");
    if (!fp) return false;
    const int fd = _fileno(fp);
    const bool ok = (fd >= 0) && (_chsize_s(fd, static_cast<__int64>(good_bytes)) == 0);
    (void)std::fclose(fp);
    return ok;
#else
    if (::truncate(delta_path.c_str(), static_cast<off_t>(good_bytes)) != 0) return false;
    return true;
#endif
}

inline std::uint64_t journal_size_bytes(const std::string& delta_path) noexcept {
#if defined(_WIN32)
    std::FILE* fp = std::fopen(delta_path.c_str(), "rb");
    if (!fp) return 0u;
    (void)std::fseek(fp, 0, SEEK_END);
    const long n = std::ftell(fp);
    (void)std::fclose(fp);
    return (n > 0) ? static_cast<std::uint64_t>(n) : 0u;
#else
    struct stat st {};
    if (::stat(delta_path.c_str(), &st) != 0) return 0u;
    return (st.st_size > 0) ? static_cast<std::uint64_t>(st.st_size) : 0u;
#endif
}

// ---------------------------------------------------------------------------------------------
// Compaction + base checkpoint
// ---------------------------------------------------------------------------------------------

// Without this, resume degrades back to O(n): the journal would grow without bound.
// A zero-byte base always compacts, so the very first save writes a real base.
inline bool should_compact(const SessionManifest& m, double compact_ratio = 0.5) noexcept {
    if (m.base_bytes == 0u) return true;
    const double budget = compact_ratio * static_cast<double>(m.base_bytes);
    return static_cast<double>(m.delta_bytes) > budget;
}

struct BaseCheckpointResult {
    bool ok;
    bool used_o_direct;
};

// Writes a new base snapshot, bumps the generation, empties the journal, and publishes the manifest
// LAST. Ordering is deliberate: because the generation is bumped, any journal bytes left over from
// a crash between the base rename and the manifest rename are rejected on replay as
// kStaleGeneration, so the window is harmless.
//
// `prev_generation_id` is the generation the caller read from the existing manifest (0 for a fresh
// session); the new generation is prev + 1.
inline BaseCheckpointResult write_base_checkpoint_ex(const std::string& base_path,
                                                     const void* data,
                                                     std::size_t n,
                                                     std::uint64_t prev_generation_id,
                                                     std::uint64_t base_hash_lo,
                                                     std::uint64_t base_hash_hi,
                                                     std::uint64_t tail_token_count,
                                                     bool prefer_o_direct,
                                                     SessionManifest* out_manifest) noexcept {
    BaseCheckpointResult r{false, false};
    if (!atomic_write_file(base_path, data, n, prefer_o_direct, &r.used_o_direct)) return r;

    const std::string dpath = delta_path_for(base_path);
    // Best-effort: a failure here only wastes space, it cannot corrupt anything, because the
    // generation bump below invalidates every one of those records.
    (void)truncate_journal(dpath, 0u);

    SessionManifest m{};
    m.generation_id = prev_generation_id + 1u;
    m.base_hash_lo = base_hash_lo;
    m.base_hash_hi = base_hash_hi;
    m.base_bytes = static_cast<std::uint64_t>(n);
    m.delta_count = 0u;
    m.delta_bytes = 0u;
    m.tail_token_count = tail_token_count;
    if (!write_manifest(manifest_path_for(base_path), m)) return r;
    if (out_manifest) {
        *out_manifest = m;
        out_manifest->magic = kManifestMagic;
        out_manifest->version = kManifestVersion;
        out_manifest->crc32 = manifest_crc(*out_manifest);
    }
    r.ok = true;
    return r;
}

// Production entry point: the O_DIRECT fast path is gated strictly on native Linux.
inline BaseCheckpointResult write_base_checkpoint(const std::string& base_path,
                                                  const void* data,
                                                  std::size_t n,
                                                  std::uint64_t prev_generation_id,
                                                  std::uint64_t base_hash_lo,
                                                  std::uint64_t base_hash_hi,
                                                  std::uint64_t tail_token_count,
                                                  SessionManifest* out_manifest = nullptr) noexcept {
    return write_base_checkpoint_ex(base_path, data, n, prev_generation_id, base_hash_lo,
                                    base_hash_hi, tail_token_count,
                                    hf::platform::is_native_linux(), out_manifest);
}

// Records one committed append in the manifest. Call after a successful append_delta().
inline bool commit_delta(const std::string& base_path,
                         SessionManifest& m,
                         std::uint64_t appended_bytes,
                         std::uint64_t tail_token_count) noexcept {
    m.delta_count += 1u;
    m.delta_bytes += appended_bytes;
    m.tail_token_count = tail_token_count;
    return write_manifest(manifest_path_for(base_path), m);
}

}  // namespace session
}  // namespace nemochonk
}  // namespace hf

#endif  // NEMOCHONK_SESSION_DELTA_HPP
