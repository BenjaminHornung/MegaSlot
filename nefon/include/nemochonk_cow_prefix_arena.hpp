#pragma once

// ============================================================================
// Wave-96 T4: Generation-Tagged CoW Spilled-Prefix Arena, Dead-MTP-Padding
// Compaction & Optional Atomic Sparse NVMe Spill Store
//
// Pure C++20 header (zero CUDA/HIP dependencies) shared by:
//   - nefon/include/nemochonk_engine.hpp
//   - nefon/csrc/nemochonk/nemochonk_engine.cu
//   - nefon/tests/test_w96_cow_prefix_super4096_8m_cpu.cpp
//
// Strictly gated by NEFON_PREFIX_COW_SPILLED_REUSE=1 (default "0").
// When disabled, callers observe 0 B RAM/VRAM overhead and 100% legacy behavior.
// ============================================================================

#include "prefix_hash.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(__SSE4_2__) && (defined(__x86_64__) || defined(_M_X64))
#include <nmmintrin.h>
#define NEFON_COW_CRC32C_SSE42 1
#else
#define NEFON_COW_CRC32C_SSE42 0
#endif

#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#define NEFON_COW_PREFIX_POSIX 1
#else
#define NEFON_COW_PREFIX_POSIX 0
#endif

namespace hf {
namespace nemochonk {
namespace cow_prefix {

inline constexpr int      kPrefixBlockTokens = 256;
inline constexpr uint32_t kNvmeMagic         = 0x5850434Eu; // "NCPX"
inline constexpr uint32_t kNvmeVersion       = 1u;
inline constexpr uint32_t kFlagCompactNoMtpKv    = 1u << 0;
inline constexpr uint32_t kFlagCompactNoMtpIdx   = 1u << 1;
inline constexpr uint32_t kFlagSeededPayloadCrc  = 1u << 2; // Wave-101 [S3]: piece_seed(hdr_crc, serial)
inline constexpr uint32_t kSpillTagCompactBit    = 0x80000u;
inline constexpr size_t   kNvmeDirectAlign       = 4096u;
inline constexpr size_t   kNvmeDefaultPipeBytes  = 16u * 1024u * 1024u;
inline constexpr uint32_t kNvmePieceSeedMagic    = 0x5E55105Eu;

// ----------------------------------------------------------------------------
// 1. Deterministic Castagnoli CRC32C (polynomial 0x82F63B78u)
//    Wave-101 [S3]: hardware SSE4.2 _mm_crc32_u64 fast path (12-20x faster,
//    bit-identical to software table) + piece_seed(hdr_crc, serial).
// ----------------------------------------------------------------------------

inline const std::array<uint32_t, 256>& crc32c_table() noexcept {
    static const std::array<uint32_t, 256> kTable = []() noexcept {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256u; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? (0x82F63B78u ^ (c >> 1)) : (c >> 1);
            }
            t[i] = c;
        }
        return t;
    }();
    return kTable;
}

inline uint32_t crc32c_update_sw(uint32_t crc, const void* data, size_t len) noexcept {
    if (data == nullptr || len == 0u) return crc;
    const auto& tbl = crc32c_table();
    const auto* p = static_cast<const uint8_t*>(data);
    uint32_t c = crc;
    for (size_t i = 0; i < len; ++i) {
        c = tbl[(c ^ p[i]) & 0xFFu] ^ (c >> 8);
    }
    return c;
}

inline uint32_t crc32c_sw(const void* data, size_t len) noexcept {
    return crc32c_update_sw(0xFFFFFFFFu, data, len) ^ 0xFFFFFFFFu;
}

inline uint32_t crc32c_update_hw(uint32_t crc, const void* data, size_t len) noexcept {
    if (data == nullptr || len == 0u) return crc;
#if NEFON_COW_CRC32C_SSE42
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t c = static_cast<uint64_t>(crc);
    while (len >= 8u) {
        uint64_t w = 0ULL;
        std::memcpy(&w, p, 8u);
        c = _mm_crc32_u64(c, w);
        p += 8u;
        len -= 8u;
    }
    uint32_t c32 = static_cast<uint32_t>(c);
    if (len >= 4u) {
        uint32_t w = 0u;
        std::memcpy(&w, p, 4u);
        c32 = _mm_crc32_u32(c32, w);
        p += 4u;
        len -= 4u;
    }
    if (len >= 2u) {
        uint16_t w = 0u;
        std::memcpy(&w, p, 2u);
        c32 = _mm_crc32_u16(c32, w);
        p += 2u;
        len -= 2u;
    }
    if (len != 0u) {
        c32 = _mm_crc32_u8(c32, *p);
    }
    return c32;
#else
    return crc32c_update_sw(crc, data, len);
#endif
}

inline uint32_t crc32c_hw(const void* data, size_t len) noexcept {
    return crc32c_update_hw(0xFFFFFFFFu, data, len) ^ 0xFFFFFFFFu;
}

inline uint32_t crc32c_update(uint32_t crc, const void* data, size_t len) noexcept {
    return crc32c_update_hw(crc, data, len);
}

inline uint32_t crc32c(const void* data, size_t len) noexcept {
    return crc32c_update(0xFFFFFFFFu, data, len) ^ 0xFFFFFFFFu;
}

inline constexpr bool crc32c_has_sse42() noexcept {
    return NEFON_COW_CRC32C_SSE42 != 0;
}

// Binds each block/piece CRC to its header CRC and monotonic serial/block index.
inline uint32_t piece_seed(uint32_t hdr_crc, uint64_t serial) noexcept {
    return crc32c_update(hdr_crc ^ kNvmePieceSeedMagic, &serial, sizeof(serial));
}

inline uint32_t crc32c_seeded(uint32_t seed, const void* data, size_t len) noexcept {
    return crc32c_update(seed, data, len) ^ 0xFFFFFFFFu;
}

// ----------------------------------------------------------------------------
// 2. Context Isolation Tag (LoRA/Zero-QKV/Decensor/V4 safety invariants)
// ----------------------------------------------------------------------------

struct CowPrefixContextTag {
    Hash128  seed_hash{};
    Hash128  state_hash{};
    Hash128  decensor_hash{};
    uint64_t v4_class_id = 0ULL;

    bool operator==(const CowPrefixContextTag& o) const noexcept {
        return seed_hash == o.seed_hash &&
               state_hash == o.state_hash &&
               decensor_hash == o.decensor_hash &&
               v4_class_id == o.v4_class_id;
    }
    bool operator!=(const CowPrefixContextTag& o) const noexcept {
        return !(*this == o);
    }
};

// ----------------------------------------------------------------------------
// 3. Compact Prefix Snapshot Layout (omits 11.1% dead zero-filled MTP padding)
// ----------------------------------------------------------------------------

struct CowPrefixBlockLayout {
    size_t block_tokens      = kPrefixBlockTokens;
    size_t dsa_kv_bytes      = 0;
    size_t dsa_idx_bytes     = 0;
    size_t mtp_kv_bytes      = 0;
    size_t mtp_idx_bytes     = 0;
    size_t legacy_bytes      = 0;
    size_t compact_bytes     = 0;
    size_t saved_bytes       = 0;
    uint32_t flags           = 0;
    bool omit_dead_mtp_kv    = false;
    bool omit_dead_mtp_idx   = false;
};

inline CowPrefixBlockLayout compute_prefix_block_layout(
    int num_dsa_layers,
    int num_idx_layers,
    size_t kv_row_bytes,
    size_t idx_row_bytes,
    bool has_mtp,
    size_t mtp_idx_row_bytes,
    bool compact_enabled,
    bool mtp_kv_is_ring,
    bool dig_mtp_active) noexcept
{
    CowPrefixBlockLayout out{};
    const size_t bt = static_cast<size_t>(kPrefixBlockTokens);
    out.dsa_kv_bytes  = static_cast<size_t>(std::max(0, num_dsa_layers)) * bt * kv_row_bytes;
    out.dsa_idx_bytes = static_cast<size_t>(std::max(0, num_idx_layers)) * bt * idx_row_bytes;
    const size_t raw_mtp_kv  = has_mtp ? (bt * kv_row_bytes) : 0u;
    const size_t raw_mtp_idx = has_mtp ? (bt * mtp_idx_row_bytes) : 0u;
    out.legacy_bytes = out.dsa_kv_bytes + out.dsa_idx_bytes + raw_mtp_kv + raw_mtp_idx;

    out.omit_dead_mtp_kv  = compact_enabled && has_mtp && mtp_kv_is_ring;
    out.omit_dead_mtp_idx = compact_enabled && has_mtp && dig_mtp_active;
    out.mtp_kv_bytes  = out.omit_dead_mtp_kv ? 0u : raw_mtp_kv;
    out.mtp_idx_bytes = out.omit_dead_mtp_idx ? 0u : raw_mtp_idx;
    if (out.omit_dead_mtp_kv)  out.flags |= kFlagCompactNoMtpKv;
    if (out.omit_dead_mtp_idx) out.flags |= kFlagCompactNoMtpIdx;

    out.compact_bytes = out.dsa_kv_bytes + out.dsa_idx_bytes + out.mtp_kv_bytes + out.mtp_idx_bytes;
    out.saved_bytes   = (out.legacy_bytes > out.compact_bytes) ? (out.legacy_bytes - out.compact_bytes) : 0u;
    return out;
}

// Pack a legacy block buffer into compact form (dropping dead zero-filled MTP planes).
// Returns false on mismatched sizes or non-zero data in an omitted plane (fail-closed).
inline bool pack_compact_prefix_block(
    const void* legacy_src,
    size_t legacy_bytes,
    const CowPrefixBlockLayout& layout,
    std::vector<uint8_t>& out_compact) noexcept
{
    if (!legacy_src || legacy_bytes != layout.legacy_bytes) return false;
    const auto* src = static_cast<const uint8_t*>(legacy_src);
    const size_t base_bytes = layout.dsa_kv_bytes + layout.dsa_idx_bytes;

    // Verify omitted tail region is strictly zero so compaction is 100% lossless.
    if (layout.saved_bytes > 0u) {
        if (layout.omit_dead_mtp_kv && layout.omit_dead_mtp_idx) {
            for (size_t i = base_bytes; i < layout.legacy_bytes; ++i) {
                if (src[i] != 0u) return false;
            }
        } else if (layout.omit_dead_mtp_kv) {
            const size_t omit_len = layout.saved_bytes;
            for (size_t i = base_bytes; i < base_bytes + omit_len; ++i) {
                if (src[i] != 0u) return false;
            }
        } else if (layout.omit_dead_mtp_idx) {
            const size_t idx_off = base_bytes + layout.mtp_kv_bytes;
            for (size_t i = idx_off; i < layout.legacy_bytes; ++i) {
                if (src[i] != 0u) return false;
            }
        }
    }

    try {
        out_compact.resize(layout.compact_bytes);
    } catch (...) {
        return false;
    }
    if (base_bytes > 0u) {
        std::memcpy(out_compact.data(), src, base_bytes);
    }
    size_t dst_off = base_bytes;
    if (!layout.omit_dead_mtp_kv && layout.mtp_kv_bytes > 0u) {
        std::memcpy(out_compact.data() + dst_off, src + base_bytes, layout.mtp_kv_bytes);
        dst_off += layout.mtp_kv_bytes;
    }
    if (!layout.omit_dead_mtp_idx && layout.mtp_idx_bytes > 0u) {
        const size_t src_off = layout.legacy_bytes - layout.mtp_idx_bytes;
        std::memcpy(out_compact.data() + dst_off, src + src_off, layout.mtp_idx_bytes);
    }
    return true;
}

// Expand a compact block buffer back to legacy layout (zero-filling omitted dead MTP planes).
inline bool unpack_compact_prefix_block(
    const void* compact_src,
    size_t compact_bytes,
    const CowPrefixBlockLayout& layout,
    std::vector<uint8_t>& out_legacy) noexcept
{
    if (!compact_src || compact_bytes != layout.compact_bytes) return false;
    const auto* src = static_cast<const uint8_t*>(compact_src);
    try {
        out_legacy.assign(layout.legacy_bytes, 0u);
    } catch (...) {
        return false;
    }
    const size_t base_bytes = layout.dsa_kv_bytes + layout.dsa_idx_bytes;
    if (base_bytes > 0u) {
        std::memcpy(out_legacy.data(), src, base_bytes);
    }
    size_t src_off = base_bytes;
    if (!layout.omit_dead_mtp_kv && layout.mtp_kv_bytes > 0u) {
        std::memcpy(out_legacy.data() + base_bytes, src + src_off, layout.mtp_kv_bytes);
        src_off += layout.mtp_kv_bytes;
    }
    if (!layout.omit_dead_mtp_idx && layout.mtp_idx_bytes > 0u) {
        const size_t dst_off = layout.legacy_bytes - layout.mtp_idx_bytes;
        std::memcpy(out_legacy.data() + dst_off, src + src_off, layout.mtp_idx_bytes);
    }
    return true;
}

// ----------------------------------------------------------------------------
// 4. Optional Atomic Sparse NVMe Spill Store (temp + fsync + rename + CRC32C)
// ----------------------------------------------------------------------------

struct CowNvmeBlockHeader {
    uint32_t magic         = kNvmeMagic;
    uint32_t version       = kNvmeVersion;
    uint32_t flags         = 0u;
    uint32_t block_idx     = 0u;
    uint32_t prefix_tokens = 0u;
    uint32_t payload_crc32c = 0u;
    uint64_t payload_bytes = 0ULL;
    uint64_t hash_hi       = 0ULL;
    uint64_t hash_lo       = 0ULL;
    uint64_t parent_hi     = 0ULL;
    uint64_t parent_lo     = 0ULL;
    uint64_t header_crc32c = 0ULL;
};
static_assert(sizeof(CowNvmeBlockHeader) == 72u, "CowNvmeBlockHeader layout must stay fixed 72 B");

inline uint32_t compute_nvme_header_crc32c(const CowNvmeBlockHeader& hdr) noexcept {
    return crc32c(&hdr, offsetof(CowNvmeBlockHeader, header_crc32c));
}

// Header CRC over invariant metadata (payload_crc32c/header_crc32c zeroed) for piece_seed().
inline uint32_t compute_nvme_seed_hdr_crc(CowNvmeBlockHeader hdr) noexcept {
    hdr.payload_crc32c = 0u;
    hdr.header_crc32c = 0ULL;
    return crc32c(&hdr, offsetof(CowNvmeBlockHeader, header_crc32c));
}

inline uint32_t compute_nvme_payload_crc32c(
    const CowNvmeBlockHeader& hdr,
    const void* payload,
    size_t payload_bytes) noexcept
{
    if ((hdr.flags & kFlagSeededPayloadCrc) != 0u) {
        const uint32_t seed = piece_seed(compute_nvme_seed_hdr_crc(hdr), static_cast<uint64_t>(hdr.block_idx));
        return crc32c_seeded(seed, payload, payload_bytes);
    }
    return crc32c(payload, payload_bytes);
}

// ----------------------------------------------------------------------------
// 4A. Wave-101 [S3]: 4-KiB-Aligned Double-Buffered O_DIRECT Pipe
//     (Clean EINVAL/EOPNOTSUPP fallback to buffered pread/pwrite on tmpfs.)
// ----------------------------------------------------------------------------

inline size_t align_up_4k(size_t n) noexcept {
    const size_t mask = kNvmeDirectAlign - 1u;
    return (n + mask) & ~mask;
}

struct CowNvmeStoreOptions {
    bool   odirect_pipe     = false;                 // NEFON_NVME_ODIRECT_PIPE (default false)
    bool   durable          = true;                  // false => atomic rename + batched syncfs()
    bool   seeded_crc       = false;                 // bind payload CRC via piece_seed(hdr_crc, block_idx)
    bool   ancestor_gc      = false;                 // NEFON_NVME_ANCESTOR_GC (default false)
    size_t pipe_piece_bytes = kNvmeDefaultPipeBytes; // 16 MiB default (2 x piece_bytes double buffer)
    size_t protect_recent   = 3u;                    // Wave-101 [S5]: top-N freshest turn protection
};

#if NEFON_COW_PREFIX_POSIX
class AlignedDirectPipe {
public:
    explicit AlignedDirectPipe(size_t piece_bytes = kNvmeDefaultPipeBytes) noexcept
        : piece_bytes_(std::max<size_t>(kNvmeDirectAlign, align_up_4k(piece_bytes))) {}

    ~AlignedDirectPipe() noexcept {
        for (int i = 0; i < 2; ++i) {
            if (buf_[i] != nullptr) {
                std::free(buf_[i]);
                buf_[i] = nullptr;
            }
        }
    }

    AlignedDirectPipe(const AlignedDirectPipe&) = delete;
    AlignedDirectPipe& operator=(const AlignedDirectPipe&) = delete;

    bool valid() const noexcept { return buf_[0] != nullptr && buf_[1] != nullptr; }
    size_t piece_bytes() const noexcept { return piece_bytes_; }
    bool used_odirect_fallback() const noexcept { return used_fallback_; }
    bool used_odirect() const noexcept { return used_odirect_; }

    bool alloc_buffers() noexcept {
        if (valid()) return true;
        for (int i = 0; i < 2; ++i) {
            void* ptr = nullptr;
            if (::posix_memalign(&ptr, kNvmeDirectAlign, piece_bytes_) != 0 || ptr == nullptr) {
                return false;
            }
            buf_[i] = static_cast<uint8_t*>(ptr);
        }
        return true;
    }

    static bool pwrite_all(int fd, const void* buf, size_t len, off_t off, bool& try_fallback) noexcept {
        const auto* p = static_cast<const uint8_t*>(buf);
        size_t done = 0u;
        while (done < len) {
            const ssize_t n = ::pwrite(fd, p + done, len - done, off + static_cast<off_t>(done));
            if (n > 0) {
                done += static_cast<size_t>(n);
            } else if (n < 0 && errno == EINTR) {
                continue;
            } else if (n < 0 && errno == EINVAL && try_fallback) {
                // Runtime O_DIRECT rejection (e.g. tmpfs or stacked fs): strip O_DIRECT and retry.
                const int fl = ::fcntl(fd, F_GETFL);
                if (fl >= 0) {
#if defined(O_DIRECT)
                    (void)::fcntl(fd, F_SETFL, fl & ~O_DIRECT);
#endif
                }
                try_fallback = false;
                continue;
            } else {
                return false;
            }
        }
        return true;
    }

    static ssize_t pread_chunk(int fd, void* buf, size_t len, off_t off, bool& try_fallback) noexcept {
        auto* p = static_cast<uint8_t*>(buf);
        size_t done = 0u;
        while (done < len) {
            const ssize_t n = ::pread(fd, p + done, len - done, off + static_cast<off_t>(done));
            if (n > 0) {
                done += static_cast<size_t>(n);
            } else if (n == 0) {
                break;
            } else if (errno == EINTR) {
                continue;
            } else if (errno == EINVAL && try_fallback) {
                const int fl = ::fcntl(fd, F_GETFL);
                if (fl >= 0) {
#if defined(O_DIRECT)
                    (void)::fcntl(fd, F_SETFL, fl & ~O_DIRECT);
#endif
                }
                try_fallback = false;
                continue;
            } else {
                return -1;
            }
        }
        return static_cast<ssize_t>(done);
    }

    int open_write_direct(const char* path, bool want_direct) noexcept {
        used_fallback_ = false;
        used_odirect_ = false;
        int flags = O_WRONLY | O_CREAT | O_TRUNC;
#if defined(O_DIRECT)
        if (want_direct) {
            const int fd = ::open(path, flags | O_DIRECT, 0600);
            if (fd >= 0) {
                used_odirect_ = true;
                return fd;
            }
            if (errno == EINVAL || errno == EOPNOTSUPP) {
                used_fallback_ = true;
            } else {
                return -1;
            }
        }
#else
        if (want_direct) used_fallback_ = true;
#endif
        return ::open(path, flags, 0600);
    }

    int open_read_direct(const char* path, bool want_direct) noexcept {
        used_fallback_ = false;
        used_odirect_ = false;
        int flags = O_RDONLY;
#if defined(O_DIRECT)
        if (want_direct) {
            const int fd = ::open(path, flags | O_DIRECT);
            if (fd >= 0) {
                used_odirect_ = true;
                return fd;
            }
            if (errno == EINVAL || errno == EOPNOTSUPP) {
                used_fallback_ = true;
            } else {
                return -1;
            }
        }
#else
        if (want_direct) used_fallback_ = true;
#endif
        return ::open(path, flags);
    }

    // Double-buffered write of [hdr][payload] using 2 x piece_bytes_ 4-KiB-aligned buffers.
    // Final file is ftruncated to exact (hdr_bytes + payload_bytes) bytes.
    bool write_two_parts(
        const char* path,
        bool want_direct,
        bool durable,
        const void* hdr,
        size_t hdr_bytes,
        const void* payload,
        size_t payload_bytes)
    {
        if (!alloc_buffers()) return false;
        const int fd = open_write_direct(path, want_direct);
        if (fd < 0) return false;

        bool can_fallback = used_odirect_;
        std::mutex mu;
        std::condition_variable cv;
        bool has_job = false;
        bool stop = false;
        bool io_ok = true;
        int job_slot = 0;
        size_t job_len = 0u;
        off_t job_off = 0;
        bool slot_busy[2] = {false, false};

        std::thread writer([&]() {
            for (;;) {
                int sl = 0;
                size_t len = 0u;
                off_t off = 0;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk, [&]() { return has_job || stop; });
                    if (!has_job && stop) break;
                    sl = job_slot;
                    len = job_len;
                    off = job_off;
                    has_job = false;
                }
                if (io_ok && len > 0u) {
                    const bool ok = pwrite_all(fd, buf_[sl], len, off, can_fallback);
                    if (!ok) {
                        std::lock_guard<std::mutex> lk(mu);
                        io_ok = false;
                    }
                }
                {
                    std::lock_guard<std::mutex> lk(mu);
                    slot_busy[sl] = false;
                }
                cv.notify_all();
            }
        });

        auto submit = [&](int sl, size_t aligned_len, off_t off) -> bool {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&]() { return !has_job; });
            if (!io_ok) return false;
            slot_busy[sl] = true;
            job_slot = sl;
            job_len = aligned_len;
            job_off = off;
            has_job = true;
            cv.notify_all();
            return true;
        };

        auto acquire_slot = [&](int sl) -> bool {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&]() { return !slot_busy[sl]; });
            return io_ok;
        };

        int cur = 0;
        size_t fill = 0u;
        off_t file_off = 0;
        bool ok = true;

        auto append = [&](const void* src, size_t len) {
            if (!ok || len == 0u) return;
            const auto* p = static_cast<const uint8_t*>(src);
            size_t rem = len;
            while (rem > 0u) {
                if (fill == 0u && !acquire_slot(cur)) {
                    ok = false;
                    return;
                }
                const size_t take = std::min(rem, piece_bytes_ - fill);
                std::memcpy(buf_[cur] + fill, p, take);
                fill += take;
                p += take;
                rem -= take;
                if (fill == piece_bytes_) {
                    if (!submit(cur, piece_bytes_, file_off)) {
                        ok = false;
                        return;
                    }
                    file_off += static_cast<off_t>(piece_bytes_);
                    cur ^= 1;
                    fill = 0u;
                }
            }
        };

        append(hdr, hdr_bytes);
        append(payload, payload_bytes);
        if (ok && fill > 0u) {
            const size_t aligned_tail = align_up_4k(fill);
            if (aligned_tail > fill) {
                std::memset(buf_[cur] + fill, 0, aligned_tail - fill);
            }
            if (!submit(cur, aligned_tail, file_off)) ok = false;
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
            cv.notify_all();
        }
        writer.join();

        if (!can_fallback && used_odirect_) used_fallback_ = true;
        const size_t exact_size = hdr_bytes + payload_bytes;
        if (!io_ok) ok = false;
        if (ok && ::ftruncate(fd, static_cast<off_t>(exact_size)) != 0) ok = false;
        if (ok && durable && ::fsync(fd) != 0) ok = false;
        if (::close(fd) != 0) ok = false;
        return ok;
    }

    // Double-buffered read of a file into an exact caller-provided [hdr][payload] pair.
    // Fails closed if file_size != exact_size (when check_exact_size == true) or I/O errors.
    bool read_two_parts(
        const char* path,
        bool want_direct,
        void* hdr_dst,
        size_t hdr_bytes,
        void* payload_dst,
        size_t payload_bytes,
        size_t* out_file_size = nullptr)
    {
        if (!alloc_buffers()) return false;
        const int fd = open_read_direct(path, want_direct);
        if (fd < 0) return false;
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size < 0) {
            (void)::close(fd);
            return false;
        }
        const size_t fsize = static_cast<size_t>(st.st_size);
        if (out_file_size) *out_file_size = fsize;
        if (fsize != hdr_bytes + payload_bytes) {
            (void)::close(fd);
            return false;
        }

        bool can_fallback = used_odirect_;
        const size_t n_chunks = (fsize == 0u) ? 0u : ((fsize + piece_bytes_ - 1u) / piece_bytes_);
        if (n_chunks == 0u) {
            (void)::close(fd);
            return true;
        }

        size_t chunk_len[2] = {0u, 0u};
        bool chunk_ok[2] = {true, true};
        std::mutex mu;
        std::condition_variable cv;
        bool slot_ready[2] = {false, false};
        bool slot_req[2] = {false, false};
        size_t req_chunk_idx[2] = {0u, 0u};
        bool stop = false;

        auto issue_read = [&](int sl, size_t cidx) {
            const off_t off = static_cast<off_t>(cidx * piece_bytes_);
            const size_t expect = std::min(piece_bytes_, fsize - cidx * piece_bytes_);
            const size_t read_len = used_odirect_ ? align_up_4k(expect) : expect;
            const ssize_t got = pread_chunk(fd, buf_[sl], read_len, off, can_fallback);
            if (got < static_cast<ssize_t>(expect)) {
                chunk_ok[sl] = false;
                chunk_len[sl] = 0u;
            } else {
                chunk_ok[sl] = true;
                chunk_len[sl] = expect;
            }
        };

        std::thread reader([&]() {
            for (;;) {
                int sl = -1;
                size_t cidx = 0u;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk, [&]() { return slot_req[0] || slot_req[1] || stop; });
                    if (slot_req[0]) { sl = 0; cidx = req_chunk_idx[0]; slot_req[0] = false; }
                    else if (slot_req[1]) { sl = 1; cidx = req_chunk_idx[1]; slot_req[1] = false; }
                    else break;
                }
                issue_read(sl, cidx);
                {
                    std::lock_guard<std::mutex> lk(mu);
                    slot_ready[sl] = true;
                }
                cv.notify_all();
            }
        });

        auto enqueue = [&](int sl, size_t cidx) {
            std::lock_guard<std::mutex> lk(mu);
            slot_ready[sl] = false;
            req_chunk_idx[sl] = cidx;
            slot_req[sl] = true;
            cv.notify_all();
        };

        enqueue(0, 0u);
        size_t pos = 0u;
        bool ok = true;
        for (size_t cidx = 0u; cidx < n_chunks; ++cidx) {
            const int sl = static_cast<int>(cidx & 1u);
            if (cidx + 1u < n_chunks) {
                enqueue(sl ^ 1, cidx + 1u);
            }
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&]() { return slot_ready[sl]; });
            }
            if (!chunk_ok[sl]) {
                ok = false;
                break;
            }
            const uint8_t* src = buf_[sl];
            size_t rem = chunk_len[sl];
            if (pos < hdr_bytes) {
                const size_t take = std::min(rem, hdr_bytes - pos);
                std::memcpy(static_cast<uint8_t*>(hdr_dst) + pos, src, take);
                src += take;
                rem -= take;
                pos += take;
            }
            if (rem > 0u && payload_dst != nullptr) {
                const size_t p_off = pos - hdr_bytes;
                const size_t take = std::min(rem, payload_bytes - p_off);
                std::memcpy(static_cast<uint8_t*>(payload_dst) + p_off, src, take);
                pos += take;
            }
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
            cv.notify_all();
        }
        reader.join();
        if (!can_fallback && used_odirect_) used_fallback_ = true;
        (void)::close(fd);
        return ok && (pos == fsize);
    }

private:
    size_t piece_bytes_ = kNvmeDefaultPipeBytes;
    uint8_t* buf_[2] = {nullptr, nullptr};
    bool used_odirect_ = false;
    bool used_fallback_ = false;
};
#endif

// ----------------------------------------------------------------------------
// 4B. Wave-101 [S5]: Eviction Tiering (protect_recent=3) & Mid-Tensor CRC32C
// ----------------------------------------------------------------------------

enum class EvictionTier : int {
    OldMiddleChain = 0, // single-child non-root non-recent internal node (evict first)
    OldLeaf        = 1, // abandoned leaf (0 children)
    BranchFork     = 2, // shared branch fork (>1 children)
    RecentTurn     = 50, // top-protect_recent freshest non-root turns
    Root           = 100 // root node (evict last)
};

struct EvictionCandidate {
    uint64_t node_id        = 0ULL;
    uint64_t last_used      = 0ULL;
    uint32_t children_count = 0u;
    bool     is_root        = false;
    size_t   bytes          = 0u;
};

struct EvictionDecision {
    uint64_t     node_id = 0ULL;
    EvictionTier tier    = EvictionTier::OldMiddleChain;
    uint64_t     last_used = 0ULL;
};

// Returns eviction decisions ordered [first_victim, ..., last_victim].
// Protects Root (tier 100) and top-`protect_recent` freshest non-root turns (tier 50),
// then BranchFork (tier 2), OldLeaf (tier 1), and evicts OldMiddleChain (tier 0) first.
inline std::vector<EvictionDecision> plan_eviction_order(
    const std::vector<EvictionCandidate>& nodes,
    size_t protect_recent = 3u)
{
    std::vector<size_t> non_root_indices;
    non_root_indices.reserve(nodes.size());
    for (size_t i = 0u; i < nodes.size(); ++i) {
        if (!nodes[i].is_root) non_root_indices.push_back(i);
    }
    std::sort(non_root_indices.begin(), non_root_indices.end(), [&](size_t a, size_t b) {
        if (nodes[a].last_used != nodes[b].last_used) return nodes[a].last_used > nodes[b].last_used;
        return nodes[a].node_id > nodes[b].node_id;
    });
    std::unordered_set<uint64_t> protected_ids;
    const size_t keep_recent = std::min(protect_recent, non_root_indices.size());
    for (size_t i = 0u; i < keep_recent; ++i) {
        protected_ids.insert(nodes[non_root_indices[i]].node_id);
    }

    std::vector<EvictionDecision> order;
    order.reserve(nodes.size());
    for (const auto& n : nodes) {
        EvictionTier tier = EvictionTier::OldMiddleChain;
        if (n.is_root) {
            tier = EvictionTier::Root;
        } else if (protected_ids.count(n.node_id) != 0u) {
            tier = EvictionTier::RecentTurn;
        } else if (n.children_count > 1u) {
            tier = EvictionTier::BranchFork;
        } else if (n.children_count == 0u) {
            tier = EvictionTier::OldLeaf;
        } else {
            tier = EvictionTier::OldMiddleChain;
        }
        order.push_back(EvictionDecision{n.node_id, tier, n.last_used});
    }
    std::sort(order.begin(), order.end(), [](const EvictionDecision& a, const EvictionDecision& b) {
        if (a.tier != b.tier) return static_cast<int>(a.tier) < static_cast<int>(b.tier);
        if (a.last_used != b.last_used) return a.last_used < b.last_used;
        return a.node_id < b.node_id;
    });
    return order;
}

struct MidTensorSampleDesc {
    const char* name        = nullptr;
    uint32_t    dtype_id    = 0u;
    bool        is_expert   = false;
    const void* data        = nullptr; // optional in-memory bytes
    size_t      byte_size   = 0u;
    uint64_t    file_offset = 0ULL;    // used when data == nullptr && file_path != nullptr
    const char* file_path   = nullptr;
};

// Deterministic 1-KiB mid-tensor CRC32C sampler distinguishing same-shape fine-tunes.
// Samples centered [mid - take/2, mid - take/2 + take) from up to max_dense_per_dtype
// dense tensors per dtype (default 4096) and max_expert_tensors expert tensors (default 256).
inline uint32_t compute_model_midtensor_crc32c(
    const std::vector<MidTensorSampleDesc>& tensors,
    size_t sample_bytes = 1024u,
    size_t max_dense_per_dtype = 4096u,
    size_t max_expert_tensors = 256u,
    bool* out_ok = nullptr)
{
    if (out_ok) *out_ok = true;
    std::vector<size_t> order(tensors.size());
    for (size_t i = 0u; i < tensors.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        const auto& ta = tensors[a];
        const auto& tb = tensors[b];
        if (ta.is_expert != tb.is_expert) return !ta.is_expert;
        if (ta.dtype_id != tb.dtype_id) return ta.dtype_id < tb.dtype_id;
        const std::string_view na = ta.name ? std::string_view(ta.name) : std::string_view{};
        const std::string_view nb = tb.name ? std::string_view(tb.name) : std::string_view{};
        if (na != nb) return na < nb;
        if (ta.byte_size != tb.byte_size) return ta.byte_size < tb.byte_size;
        return ta.file_offset < tb.file_offset;
    });

    uint32_t crc = 0xFFFFFFFFu;
    std::unordered_map<uint32_t, size_t> dense_counts;
    size_t expert_count = 0u;
    std::vector<uint8_t> scratch;
    if (sample_bytes > 0u) scratch.resize(sample_bytes);

    for (size_t idx : order) {
        const auto& t = tensors[idx];
        const std::string_view nm = t.name ? std::string_view(t.name) : std::string_view{};
        const bool is_exp = t.is_expert || (nm.find(".experts.") != std::string_view::npos);
        if (is_exp) {
            if (expert_count >= max_expert_tensors) continue;
            ++expert_count;
        } else {
            size_t& dc = dense_counts[t.dtype_id];
            if (dc >= max_dense_per_dtype) continue;
            ++dc;
        }
        const uint32_t tag = is_exp ? 0xE1E10001u : 0xD1D10001u;
        crc = crc32c_update(crc, &tag, sizeof(tag));
        crc = crc32c_update(crc, &t.dtype_id, sizeof(t.dtype_id));
        const uint64_t bsz = static_cast<uint64_t>(t.byte_size);
        crc = crc32c_update(crc, &bsz, sizeof(bsz));
        if (!nm.empty()) crc = crc32c_update(crc, nm.data(), nm.size());

        const size_t take = std::min(sample_bytes, t.byte_size);
        if (take == 0u) continue;
        const size_t mid = t.byte_size / 2u;
        const size_t start = (mid >= take / 2u) ? (mid - take / 2u) : 0u;
        if (t.data != nullptr) {
            crc = crc32c_update(crc, static_cast<const uint8_t*>(t.data) + start, take);
        } else if (t.file_path != nullptr && t.file_path[0] != '\0') {
            FILE* f = std::fopen(t.file_path, "rb");
            if (!f) {
                if (out_ok) *out_ok = false;
                continue;
            }
            const uint64_t seek_off = t.file_offset + static_cast<uint64_t>(start);
            bool rd_ok = false;
#if NEFON_COW_PREFIX_POSIX
            const ssize_t got = ::pread(::fileno(f), scratch.data(), take, static_cast<off_t>(seek_off));
            rd_ok = (got == static_cast<ssize_t>(take));
#else
            rd_ok = (std::fseek(f, static_cast<long>(seek_off), SEEK_SET) == 0) &&
                    (std::fread(scratch.data(), 1u, take, f) == take);
#endif
            std::fclose(f);
            if (!rd_ok) {
                if (out_ok) *out_ok = false;
                continue;
            }
            crc = crc32c_update(crc, scratch.data(), take);
        }
    }
    return crc ^ 0xFFFFFFFFu;
}

class CowNvmeSpillStore {
public:
    struct BlockMeta {
        Hash128  parent_hash{};
        uint32_t block_idx     = 0u;
        uint32_t prefix_tokens = 0u;
        uint32_t flags         = 0u;
        uint64_t payload_bytes = 0ULL;
        uint32_t refcount      = 1u; // >1 pins block against ancestor-superseding GC
    };

    CowNvmeSpillStore() = default;

    bool init(const std::string& dir, uint64_t model_fp, uint32_t expected_flags) {
        return init(dir, model_fp, expected_flags, CowNvmeStoreOptions{});
    }

    bool init(
        const std::string& dir,
        uint64_t model_fp,
        uint32_t expected_flags,
        const CowNvmeStoreOptions& opts)
    {
        std::lock_guard<std::mutex> lk(mu_);
        enabled_ = false;
        dir_.clear();
        index_.clear();
        writes_ = 0u;
        reads_ = 0u;
        crc_errors_ = 0u;
        skipped_prefix_writes_ = 0u;
        unlinked_ancestors_ = 0u;
        reclaimed_bytes_ = 0u;
        syncfs_calls_ = 0u;
        odirect_fallback_count_ = 0u;
        opts_ = opts;
        if (dir.empty()) return false;
        std::error_code ec;
        char fp_hex[24];
        std::snprintf(fp_hex, sizeof(fp_hex), "%016llx", static_cast<unsigned long long>(model_fp));
        const std::filesystem::path full = std::filesystem::path(dir) / fp_hex;
        std::filesystem::create_directories(full, ec);
        if (ec) return false;
        dir_ = full.string();
        expected_flags_ = expected_flags;
        // Clean up any orphaned .tmp.* files from a prior crash, and index existing .ncpx blocks.
        for (const auto& entry : std::filesystem::directory_iterator(full, ec)) {
            if (ec) break;
            if (!entry.is_regular_file(ec)) continue;
            const std::string fname = entry.path().filename().string();
            if (fname.find(".tmp.") != std::string::npos) {
                std::error_code rm_ec;
                std::filesystem::remove(entry.path(), rm_ec);
                continue;
            }
            if (fname.size() == 37u && fname.compare(32u, 5u, ".ncpx") == 0) {
                Hash128 h{};
                if (parse_hex32(fname.c_str(), h)) {
                    BlockMeta meta{};
                    if (read_header_only_locked(entry.path().string(), h, meta)) {
                        index_.emplace(h, meta);
                    }
                }
            }
        }
        reparent_.clear();
        load_reparent_map_locked();
        enabled_ = true;
        if (opts_.ancestor_gc) {
            (void)gc_superseded_ancestors_locked();
        }
        return true;
    }

    void reset() {
        std::lock_guard<std::mutex> lk(mu_);
        enabled_ = false;
        dir_.clear();
        index_.clear();
        reparent_.clear();
    }

    bool enabled() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return enabled_;
    }

    const std::string& dir() const noexcept { return dir_; }

    const CowNvmeStoreOptions& options() const noexcept { return opts_; }

    bool set_block_refcount(Hash128 hash, uint32_t refcount) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = index_.find(hash);
        if (it == index_.end()) return false;
        it->second.refcount = refcount;
        return true;
    }

    bool has_block(Hash128 hash, BlockMeta* out_meta = nullptr) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (!enabled_) return false;
        auto it = index_.find(hash);
        if (it == index_.end()) return false;
        if (out_meta) *out_meta = it->second;
        return true;
    }

    // Batched filesystem sync for durable=false cache-spill bursts.
    bool flush_syncfs() {
        std::string dir_copy;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!enabled_) return false;
            dir_copy = dir_;
        }
#if NEFON_COW_PREFIX_POSIX && defined(__linux__)
        const int dfd = ::open(dir_copy.c_str(), O_RDONLY);
        if (dfd < 0) return false;
        const int rc = ::syncfs(dfd);
        (void)::close(dfd);
        if (rc != 0) return false;
        std::lock_guard<std::mutex> lk(mu_);
        ++syncfs_calls_;
        return true;
#else
        return true;
#endif
    }

    // Runs ancestor-superseding GC explicitly; returns number of unlinked strict-prefix blocks.
    size_t gc_superseded_ancestors() {
        std::lock_guard<std::mutex> lk(mu_);
        if (!enabled_) return 0u;
        return gc_superseded_ancestors_locked();
    }

    bool write_block_atomic(
        Hash128 hash,
        const BlockMeta& meta,
        const void* payload,
        size_t payload_bytes)
    {
        if (!payload && payload_bytes > 0u) return false;
        std::string dir_copy;
        uint32_t eff_flags = meta.flags;
        CowNvmeStoreOptions opts_copy;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!enabled_) return false;
            // Wave-101 [S4]: skip spilling strict prefixes of an already-spilled longer chain.
            if (opts_.ancestor_gc && is_covered_by_longer_chain_locked(hash)) {
                ++skipped_prefix_writes_;
                return true;
            }
            dir_copy = dir_;
            opts_copy = opts_;
            if (eff_flags == 0u) eff_flags = expected_flags_;
            if (opts_copy.seeded_crc) eff_flags |= kFlagSeededPayloadCrc;
        }

        CowNvmeBlockHeader hdr{};
        hdr.magic          = kNvmeMagic;
        hdr.version        = kNvmeVersion;
        hdr.flags          = eff_flags;
        hdr.block_idx      = meta.block_idx;
        hdr.prefix_tokens  = meta.prefix_tokens;
        hdr.payload_bytes  = static_cast<uint64_t>(payload_bytes);
        hdr.hash_hi        = hash.hi;
        hdr.hash_lo        = hash.lo;
        hdr.parent_hi      = meta.parent_hash.hi;
        hdr.parent_lo      = meta.parent_hash.lo;
        hdr.payload_crc32c = compute_nvme_payload_crc32c(hdr, payload, payload_bytes);
        hdr.header_crc32c  = static_cast<uint64_t>(compute_nvme_header_crc32c(hdr));

        const std::string final_path = make_block_path(dir_copy, hash);
        const uint64_t seq = seq_.fetch_add(1u, std::memory_order_relaxed);
        const auto tid_hash = static_cast<unsigned long long>(
            std::hash<std::thread::id>{}(std::this_thread::get_id()));
#if NEFON_COW_PREFIX_POSIX
        const unsigned long pid = static_cast<unsigned long>(::getpid());
#else
        const unsigned long pid = 0ul;
#endif
        char tmp_suffix[96];
        std::snprintf(tmp_suffix, sizeof(tmp_suffix), ".tmp.%lu.%llx.%llu",
                      pid, tid_hash, static_cast<unsigned long long>(seq));
        const std::string tmp_path = final_path + tmp_suffix;

        bool ok = false;
        bool saw_fallback = false;
#if NEFON_COW_PREFIX_POSIX
        if (opts_copy.odirect_pipe) {
            AlignedDirectPipe pipe(opts_copy.pipe_piece_bytes);
            ok = pipe.write_two_parts(
                tmp_path.c_str(), /*want_direct=*/true, opts_copy.durable,
                &hdr, sizeof(hdr), payload, payload_bytes);
            saw_fallback = pipe.used_odirect_fallback();
            if (ok) {
                if (::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
                    ok = false;
                } else if (opts_copy.durable) {
                    const int dfd = ::open(dir_copy.c_str(), O_RDONLY);
                    if (dfd >= 0) {
                        (void)::fsync(dfd);
                        (void)::close(dfd);
                    }
                }
            }
            if (!ok) {
                (void)::unlink(tmp_path.c_str());
            }
        } else {
            const int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
            if (fd >= 0) {
                ok = write_all_fd(fd, &hdr, sizeof(hdr)) &&
                     (payload_bytes == 0u || write_all_fd(fd, payload, payload_bytes));
                if (ok && opts_copy.durable && ::fsync(fd) != 0) ok = false;
                if (::close(fd) != 0) ok = false;
                if (ok) {
                    if (::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
                        ok = false;
                    } else if (opts_copy.durable) {
                        const int dfd = ::open(dir_copy.c_str(), O_RDONLY);
                        if (dfd >= 0) {
                            (void)::fsync(dfd);
                            (void)::close(dfd);
                        }
                    }
                }
                if (!ok) {
                    (void)::unlink(tmp_path.c_str());
                }
            }
        }
#else
        FILE* f = std::fopen(tmp_path.c_str(), "wb");
        if (f) {
            ok = (std::fwrite(&hdr, 1, sizeof(hdr), f) == sizeof(hdr)) &&
                 (payload_bytes == 0u || std::fwrite(payload, 1, payload_bytes, f) == payload_bytes);
            if (std::fclose(f) != 0) ok = false;
            if (ok) {
                std::error_code ec;
                std::filesystem::rename(tmp_path, final_path, ec);
                if (ec) ok = false;
            }
            if (!ok) {
                std::error_code ec;
                std::filesystem::remove(tmp_path, ec);
            }
        }
#endif
        if (!ok) return false;

        BlockMeta stored = meta;
        stored.flags = eff_flags;
        stored.payload_bytes = static_cast<uint64_t>(payload_bytes);
        if (stored.refcount == 0u) stored.refcount = 1u;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (enabled_) {
                index_[hash] = stored;
                ++writes_;
                if (saw_fallback) ++odirect_fallback_count_;
                if (opts_.ancestor_gc) {
                    (void)gc_superseded_ancestors_locked();
                }
            }
        }
        return true;
    }

    bool read_block_verified(
        Hash128 hash,
        void* dst_payload,
        size_t expected_payload_bytes,
        BlockMeta* out_meta = nullptr) const
    {
        std::string path;
        uint32_t exp_flags = 0u;
        CowNvmeStoreOptions opts_copy;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!enabled_) return false;
            path = make_block_path(dir_, hash);
            exp_flags = expected_flags_;
            opts_copy = opts_;
        }
        CowNvmeBlockHeader hdr{};
        bool saw_fallback = false;
#if NEFON_COW_PREFIX_POSIX
        if (opts_copy.odirect_pipe) {
            AlignedDirectPipe pipe(opts_copy.pipe_piece_bytes);
            size_t fsize = 0u;
            const bool rd_ok = pipe.read_two_parts(
                path.c_str(), /*want_direct=*/true,
                &hdr, sizeof(hdr), dst_payload, expected_payload_bytes, &fsize);
            saw_fallback = pipe.used_odirect_fallback();
            if (!rd_ok) {
                bump_crc_error();
                return false;
            }
        } else {
            FILE* f = std::fopen(path.c_str(), "rb");
            if (!f) return false;
            if (std::fread(&hdr, 1, sizeof(hdr), f) != sizeof(hdr)) {
                std::fclose(f);
                bump_crc_error();
                return false;
            }
            if (expected_payload_bytes > 0u) {
                if (!dst_payload ||
                    std::fread(dst_payload, 1, expected_payload_bytes, f) != expected_payload_bytes) {
                    std::fclose(f);
                    bump_crc_error();
                    return false;
                }
            }
            // Reject trailing garbage bytes past declared payload.
            uint8_t extra = 0u;
            if (std::fread(&extra, 1, 1, f) != 0u) {
                std::fclose(f);
                bump_crc_error();
                return false;
            }
            std::fclose(f);
        }
#else
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) return false;
        if (std::fread(&hdr, 1, sizeof(hdr), f) != sizeof(hdr)) {
            std::fclose(f);
            bump_crc_error();
            return false;
        }
        if (expected_payload_bytes > 0u) {
            if (!dst_payload ||
                std::fread(dst_payload, 1, expected_payload_bytes, f) != expected_payload_bytes) {
                std::fclose(f);
                bump_crc_error();
                return false;
            }
        }
        uint8_t extra = 0u;
        if (std::fread(&extra, 1, 1, f) != 0u) {
            std::fclose(f);
            bump_crc_error();
            return false;
        }
        std::fclose(f);
#endif
        const uint32_t flag_mask = ~kFlagSeededPayloadCrc;
        if (hdr.magic != kNvmeMagic || hdr.version != kNvmeVersion ||
            hdr.hash_hi != hash.hi || hdr.hash_lo != hash.lo ||
            hdr.payload_bytes != static_cast<uint64_t>(expected_payload_bytes) ||
            (exp_flags != 0u && (hdr.flags & flag_mask) != (exp_flags & flag_mask)) ||
            hdr.header_crc32c != static_cast<uint64_t>(compute_nvme_header_crc32c(hdr))) {
            bump_crc_error();
            return false;
        }
        const uint32_t got_crc = compute_nvme_payload_crc32c(hdr, dst_payload, expected_payload_bytes);
        if (got_crc != hdr.payload_crc32c) {
            bump_crc_error();
            return false;
        }
        if (out_meta) {
            out_meta->parent_hash = Hash128{hdr.parent_hi, hdr.parent_lo};
            out_meta->block_idx = hdr.block_idx;
            out_meta->prefix_tokens = hdr.prefix_tokens;
            out_meta->flags = hdr.flags;
            out_meta->payload_bytes = hdr.payload_bytes;
            out_meta->refcount = 1u;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            ++reads_;
            if (saw_fallback) ++odirect_fallback_count_;
        }
        return true;
    }

    size_t num_blocks() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return index_.size();
    }
    uint64_t writes() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return writes_;
    }
    uint64_t reads() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return reads_;
    }
    uint64_t crc_errors() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return crc_errors_;
    }
    uint64_t skipped_prefix_writes() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return skipped_prefix_writes_;
    }
    uint64_t unlinked_ancestors() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return unlinked_ancestors_;
    }
    uint64_t reclaimed_bytes() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return reclaimed_bytes_;
    }
    uint64_t syncfs_calls() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return syncfs_calls_;
    }
    uint64_t odirect_fallback_count() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return odirect_fallback_count_;
    }

private:
    Hash128 effective_parent_locked(Hash128 child, Hash128 raw_parent) const noexcept {
        auto it = reparent_.find(child);
        return (it != reparent_.end()) ? it->second : raw_parent;
    }

    bool is_covered_by_longer_chain_locked(Hash128 h) const noexcept {
        if (h.is_zero()) return false;
        for (const auto& kv : index_) {
            if (kv.first == h) continue;
            if (effective_parent_locked(kv.first, kv.second.parent_hash) == h) {
                return true;
            }
        }
        return false;
    }

    // Atomic persistence for shortened fork-branch edges (child -> surviving ancestor).
    // Keeps on-disk .ncpx headers & seeded CRCs 100% immutable across restarts.
    void load_reparent_map_locked() {
        const std::string path = (std::filesystem::path(dir_) / ".gc_reparent").string();
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) return;
        Hash128 pair[2]{};
        while (std::fread(pair, sizeof(Hash128), 2u, f) == 2u) {
            if (index_.count(pair[0]) != 0u && !pair[1].is_zero()) {
                reparent_[pair[0]] = pair[1];
            }
        }
        std::fclose(f);
    }

    void save_reparent_map_locked() const {
        const std::filesystem::path final_path = std::filesystem::path(dir_) / ".gc_reparent";
        if (reparent_.empty()) {
            std::error_code ec;
            std::filesystem::remove(final_path, ec);
            return;
        }
        const std::string tmp_path = final_path.string() + ".tmp." +
            std::to_string(seq_.load(std::memory_order_relaxed));
        FILE* f = std::fopen(tmp_path.c_str(), "wb");
        if (!f) return;
        bool ok = true;
        for (const auto& kv : reparent_) {
            const Hash128 pair[2] = {kv.first, kv.second};
            if (std::fwrite(pair, sizeof(Hash128), 2u, f) != 2u) {
                ok = false;
                break;
            }
        }
        if (std::fclose(f) != 0) ok = false;
        if (ok) {
            std::error_code ec;
            std::filesystem::rename(tmp_path, final_path, ec);
        } else {
            std::error_code ec;
            std::filesystem::remove(tmp_path, ec);
        }
    }

    // Wave-101 [S4]: unlink strict-prefix ancestors with children == 1 && refcount <= 1.
    // Strictly preserves leaf tips (children == 0), branch forks (children > 1), and pinned nodes (refcount > 1).
    // Preserves fork-point child counts across reopen by recording shortened edges in .gc_reparent.
    size_t gc_superseded_ancestors_locked() {
        if (index_.empty()) return 0u;
        std::unordered_map<Hash128, uint32_t, Hash128Hasher> children;
        std::unordered_map<Hash128, Hash128, Hash128Hasher> single_child;
        children.reserve(index_.size());
        for (const auto& kv : index_) {
            const Hash128 p = effective_parent_locked(kv.first, kv.second.parent_hash);
            if (!p.is_zero() && index_.count(p) != 0u) {
                ++children[p];
                single_child[p] = kv.first;
            }
        }
        std::vector<Hash128> victims;
        std::unordered_set<Hash128, Hash128Hasher> victim_set;
        for (const auto& kv : index_) {
            const auto cit = children.find(kv.first);
            const uint32_t ch = (cit != children.end()) ? cit->second : 0u;
            if (ch == 1u && kv.second.refcount <= 1u) {
                victims.push_back(kv.first);
                victim_set.insert(kv.first);
            }
        }
        if (victims.empty()) return 0u;

        // [W101-Audit P1-5] Remove victim files FIRST and only mutate/persist reparent_
        // for victims whose filesystem unlink actually succeeded (!ec).
        std::vector<Hash128> removed_victims;
        std::unordered_set<Hash128, Hash128Hasher> removed_set;
        removed_victims.reserve(victims.size());
        removed_set.reserve(victims.size());
        for (const Hash128& vh : victims) {
            if (index_.count(vh) == 0u) continue;
            const std::string p = make_block_path(dir_, vh);
            std::error_code ec;
            std::filesystem::remove(p, ec);
            if (!ec) {
                removed_victims.push_back(vh);
                removed_set.insert(vh);
            }
        }
        if (removed_victims.empty()) return 0u;

        // Resolve surviving ancestor skipping only actually-removed victims.
        auto find_surviving_parent = [&](Hash128 start) -> Hash128 {
            Hash128 cur = start;
            for (size_t step = 0u; step <= index_.size(); ++step) {
                if (cur.is_zero() || index_.count(cur) == 0u) return Hash128{};
                if (removed_set.count(cur) == 0u) return cur;
                const auto it = index_.find(cur);
                if (it == index_.end()) return Hash128{};
                cur = effective_parent_locked(cur, it->second.parent_hash);
            }
            return Hash128{};
        };

        bool reparent_dirty = false;
        for (const Hash128& vh : removed_victims) {
            const auto scit = single_child.find(vh);
            if (scit == single_child.end()) continue;
            const Hash128 child = scit->second;
            if (removed_set.count(child) != 0u) continue;
            const auto vit = index_.find(vh);
            if (vit == index_.end()) continue;
            const Hash128 surv = find_surviving_parent(effective_parent_locked(vh, vit->second.parent_hash));
            if (!surv.is_zero()) {
                reparent_[child] = surv;
                reparent_dirty = true;
            } else if (reparent_.erase(child) > 0u) {
                reparent_dirty = true;
            }
        }

        size_t removed = 0u;
        for (const Hash128& vh : removed_victims) {
            auto it = index_.find(vh);
            if (it == index_.end()) continue;
            const uint64_t sz = sizeof(CowNvmeBlockHeader) + it->second.payload_bytes;
            if (reparent_.erase(vh) > 0u) reparent_dirty = true;
            index_.erase(it);
            ++unlinked_ancestors_;
            reclaimed_bytes_ += sz;
            ++removed;
        }
        if (reparent_dirty) {
            save_reparent_map_locked();
        }
        return removed;
    }
    static std::string make_block_path(const std::string& dir, Hash128 h) {
        char name[48];
        std::snprintf(name, sizeof(name), "%016llx%016llx.ncpx",
                      static_cast<unsigned long long>(h.hi),
                      static_cast<unsigned long long>(h.lo));
        return (std::filesystem::path(dir) / name).string();
    }

    static bool parse_hex_nibble(char c, uint8_t& out) noexcept {
        if (c >= '0' && c <= '9') { out = static_cast<uint8_t>(c - '0'); return true; }
        if (c >= 'a' && c <= 'f') { out = static_cast<uint8_t>(10 + (c - 'a')); return true; }
        if (c >= 'A' && c <= 'F') { out = static_cast<uint8_t>(10 + (c - 'A')); return true; }
        return false;
    }

    static bool parse_hex64(const char* s, uint64_t& out) noexcept {
        uint64_t v = 0ULL;
        for (int i = 0; i < 16; ++i) {
            uint8_t nib = 0u;
            if (!parse_hex_nibble(s[i], nib)) return false;
            v = (v << 4) | nib;
        }
        out = v;
        return true;
    }

    static bool parse_hex32(const char* s, Hash128& out) noexcept {
        return parse_hex64(s, out.hi) && parse_hex64(s + 16, out.lo);
    }

#if NEFON_COW_PREFIX_POSIX
    static bool write_all_fd(int fd, const void* buf, size_t len) noexcept {
        const auto* p = static_cast<const uint8_t*>(buf);
        size_t done = 0u;
        while (done < len) {
            const ssize_t n = ::write(fd, p + done, len - done);
            if (n > 0) {
                done += static_cast<size_t>(n);
            } else if (n < 0 && errno == EINTR) {
                continue;
            } else {
                return false;
            }
        }
        return true;
    }
#endif

    bool read_header_only_locked(const std::string& path, Hash128 h, BlockMeta& out) const noexcept {
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) return false;
        CowNvmeBlockHeader hdr{};
        const size_t got = std::fread(&hdr, 1, sizeof(hdr), f);
        std::fclose(f);
        const uint32_t flag_mask = ~kFlagSeededPayloadCrc;
        if (got != sizeof(hdr) || hdr.magic != kNvmeMagic || hdr.version != kNvmeVersion ||
            hdr.hash_hi != h.hi || hdr.hash_lo != h.lo ||
            (expected_flags_ != 0u && (hdr.flags & flag_mask) != (expected_flags_ & flag_mask)) ||
            hdr.header_crc32c != static_cast<uint64_t>(compute_nvme_header_crc32c(hdr))) {
            return false;
        }
        out.parent_hash = Hash128{hdr.parent_hi, hdr.parent_lo};
        out.block_idx = hdr.block_idx;
        out.prefix_tokens = hdr.prefix_tokens;
        out.flags = hdr.flags;
        out.payload_bytes = hdr.payload_bytes;
        out.refcount = 1u;
        return true;
    }

    void bump_crc_error() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        ++crc_errors_;
    }

    mutable std::mutex mu_;
    bool enabled_ = false;
    uint32_t expected_flags_ = 0u;
    CowNvmeStoreOptions opts_{};
    std::string dir_;
    std::unordered_map<Hash128, BlockMeta, Hash128Hasher> index_;
    std::unordered_map<Hash128, Hash128, Hash128Hasher> reparent_;
    std::atomic<uint64_t> seq_{1u};
    mutable uint64_t writes_ = 0u;
    mutable uint64_t reads_ = 0u;
    mutable uint64_t crc_errors_ = 0u;
    mutable uint64_t skipped_prefix_writes_ = 0u;
    mutable uint64_t unlinked_ancestors_ = 0u;
    mutable uint64_t reclaimed_bytes_ = 0u;
    mutable uint64_t syncfs_calls_ = 0u;
    mutable uint64_t odirect_fallback_count_ = 0u;
};

// ----------------------------------------------------------------------------
// 5. Generation-Tagged CoW Spilled-Prefix Arena Manager
// ----------------------------------------------------------------------------

struct CowReusePlan {
    bool     reuse_spilled          = false;
    int      matched_blocks         = 0;
    int      matched_tokens         = 0;
    int      truncated_from_tok     = 0;
    int      truncated_end_tok      = 0;
    int      preserved_meta_blocks  = 0;
    bool     skip_dual_zone_mirror  = false;
    size_t   ddr5_copy_bytes        = 0;
    size_t   ddr5_copy_bytes_saved  = 0;
    size_t   h2d_mirror_bytes_saved = 0;
};

struct CowArenaStats {
    uint64_t generation             = 0;
    int      tracked_blocks         = 0;
    int      tracked_tokens         = 0;
    int      preserved_meta_blocks  = 0;
    int      dual_zone_valid_rows   = 0;
    uint64_t reuse_hits             = 0;
    uint64_t reuse_misses           = 0;
    uint64_t blocks_truncated       = 0;
    uint64_t bytes_copy_avoided     = 0;
    uint64_t bytes_h2d_avoided      = 0;
    uint64_t compact_bytes_saved    = 0;
};

class CowPrefixArena {
public:
    void configure(bool enabled, int max_seq_len, size_t kv_bytes_per_tok, size_t idx_bytes_per_tok) {
        enabled_ = enabled;
        max_blocks_ = (enabled && max_seq_len > 0)
            ? ((max_seq_len + kPrefixBlockTokens - 1) / kPrefixBlockTokens)
            : 0;
        kv_bytes_per_tok_ = kv_bytes_per_tok;
        idx_bytes_per_tok_ = idx_bytes_per_tok;
        clear();
        if (enabled_ && max_blocks_ > 0) {
            block_hashes_.assign(static_cast<size_t>(max_blocks_), Hash128{});
            block_gens_.assign(static_cast<size_t>(max_blocks_), 0ULL);
        }
    }

    bool enabled() const noexcept { return enabled_; }

    void clear() noexcept {
        ++generation_;
        active_tag_ = {};
        has_preserved_span_ = false;
        valid_blocks_ = 0;
        valid_tokens_ = 0;
        dual_zone_valid_rows_ = 0;
        meta_valid_blocks_ = 0;
        std::fill(block_hashes_.begin(), block_hashes_.end(), Hash128{});
        std::fill(block_gens_.begin(), block_gens_.end(), 0ULL);
    }

    void record_block(int b, Hash128 hash, const CowPrefixContextTag& tag) noexcept {
        if (!enabled_ || b < 0 || b >= max_blocks_ || hash.is_zero()) return;
        if (!has_preserved_span_ || active_tag_ != tag) {
            ++generation_;
            active_tag_ = tag;
            has_preserved_span_ = true;
            valid_blocks_ = 0;
            valid_tokens_ = 0;
        }
        block_hashes_[static_cast<size_t>(b)] = hash;
        block_gens_[static_cast<size_t>(b)] = generation_;
        if (b + 1 > valid_blocks_) {
            valid_blocks_ = b + 1;
        }
    }

    void record_chain(
        const Hash128* hashes,
        int n_blocks,
        int cur_pos,
        const CowPrefixContextTag& tag,
        int dual_zone_valid_rows,
        int meta_valid_blocks) noexcept
    {
        if (!enabled_ || !hashes || n_blocks <= 0) return;
        const int lim = std::min(n_blocks, max_blocks_);
        ++generation_;
        active_tag_ = tag;
        has_preserved_span_ = true;
        valid_blocks_ = lim;
        valid_tokens_ = std::max(cur_pos, lim * kPrefixBlockTokens);
        dual_zone_valid_rows_ = std::max(0, dual_zone_valid_rows);
        meta_valid_blocks_ = std::max(0, meta_valid_blocks);
        for (int b = 0; b < lim; ++b) {
            block_hashes_[static_cast<size_t>(b)] = hashes[b];
            block_gens_[static_cast<size_t>(b)] = generation_;
        }
        for (int b = lim; b < max_blocks_; ++b) {
            block_hashes_[static_cast<size_t>(b)] = Hash128{};
            block_gens_[static_cast<size_t>(b)] = 0ULL;
        }
    }

    // Snapshot the just-finished spilled Turn-1 span across reset_sequence() so Turn-2
    // can match [0..P) directly inside the same host-paged arena with 0 B memcpy.
    void on_reset_preserve_spilled(
        const CowPrefixContextTag& tag,
        const Hash128* resident_hashes,
        int resident_blocks,
        int cur_pos,
        int dual_zone_valid_rows,
        int meta_valid_blocks,
        bool kv_logm_active) noexcept
    {
        if (!enabled_) return;
        if (kv_logm_active || !resident_hashes || resident_blocks <= 0 || cur_pos < kPrefixBlockTokens) {
            clear();
            return;
        }
        const int lim = std::min({resident_blocks, max_blocks_, cur_pos / kPrefixBlockTokens});
        int contig = 0;
        while (contig < lim && !resident_hashes[contig].is_zero()) {
            ++contig;
        }
        if (contig <= 0) {
            clear();
            return;
        }
        record_chain(resident_hashes, contig, cur_pos, tag, dual_zone_valid_rows, meta_valid_blocks);
    }

    bool block_matches(int b, Hash128 hash, const CowPrefixContextTag& tag) const noexcept {
        if (!enabled_ || !has_preserved_span_ || hash.is_zero()) return false;
        if (active_tag_ != tag || b < 0 || b >= valid_blocks_ || b >= max_blocks_) return false;
        return block_gens_[static_cast<size_t>(b)] == generation_ &&
               block_hashes_[static_cast<size_t>(b)] == hash;
    }

    void invalidate_from(int start_pos) noexcept {
        if (!enabled_) return;
        if (start_pos <= 0) {
            clear();
            return;
        }
        const int keep_blocks = start_pos / kPrefixBlockTokens;
        if (keep_blocks < valid_blocks_) {
            const int removed = valid_blocks_ - keep_blocks;
            blocks_truncated_ += static_cast<uint64_t>(removed);
            for (int b = keep_blocks; b < valid_blocks_; ++b) {
                block_hashes_[static_cast<size_t>(b)] = Hash128{};
                block_gens_[static_cast<size_t>(b)] = 0ULL;
            }
            valid_blocks_ = keep_blocks;
        }
        if (start_pos < valid_tokens_) {
            valid_tokens_ = start_pos;
        }
        dual_zone_valid_rows_ = std::min(dual_zone_valid_rows_, keep_blocks * kPrefixBlockTokens);
        meta_valid_blocks_ = std::min(meta_valid_blocks_, (keep_blocks * kPrefixBlockTokens) >> 6);
    }

    void note_compact_bytes_saved(size_t bytes) noexcept {
        compact_bytes_saved_ += static_cast<uint64_t>(bytes);
    }

    // Plan Turn-2 spilled prefix reuse against [0..n_restore_blocks).
    // Invalidates ONLY [P .. old_pos), leaving [0 .. P) and its Sid64/Box64/Super4096 metadata valid.
    CowReusePlan apply_turn2_reuse(
        const Hash128* hashes,
        int n_restore_blocks,
        const CowPrefixContextTag& tag,
        int hot_vram_tier_tokens,
        bool kv_logm_active) noexcept
    {
        CowReusePlan plan{};
        if (!enabled_ || kv_logm_active || !hashes || n_restore_blocks <= 0 ||
            !has_preserved_span_ || active_tag_ != tag) {
            if (enabled_) ++reuse_misses_;
            return plan;
        }
        const int lim = std::min({n_restore_blocks, valid_blocks_, max_blocks_});
        int matched = 0;
        while (matched < lim &&
               !hashes[matched].is_zero() &&
               block_gens_[static_cast<size_t>(matched)] == generation_ &&
               block_hashes_[static_cast<size_t>(matched)] == hashes[matched]) {
            ++matched;
        }
        if (matched <= 0) {
            ++reuse_misses_;
            return plan;
        }

        const int old_tokens = valid_tokens_;
        const int matched_tok = matched * kPrefixBlockTokens;
        plan.reuse_spilled = true;
        plan.matched_blocks = matched;
        plan.matched_tokens = matched_tok;
        plan.truncated_from_tok = matched_tok;
        plan.truncated_end_tok = std::max(old_tokens, matched_tok);
        plan.ddr5_copy_bytes = 0u;
        plan.ddr5_copy_bytes_saved =
            static_cast<size_t>(matched_tok) * (kv_bytes_per_tok_ + idx_bytes_per_tok_);

        const int hot_rows_needed = (hot_vram_tier_tokens > 0)
            ? std::min(matched_tok, hot_vram_tier_tokens)
            : 0;
        if (hot_rows_needed > 0 && dual_zone_valid_rows_ >= hot_rows_needed) {
            plan.skip_dual_zone_mirror = true;
            plan.h2d_mirror_bytes_saved =
                static_cast<size_t>(hot_rows_needed) * idx_bytes_per_tok_;
        }

        const int preserved_meta = std::min(meta_valid_blocks_, matched_tok >> 6);
        plan.preserved_meta_blocks = preserved_meta;

        // Only invalidate diverging suffix [P .. old_pos); advance generation? Keep same generation
        // for [0 .. P) so Turn-3 can chain directly, and zero out [P .. valid_blocks_).
        if (matched < valid_blocks_) {
            blocks_truncated_ += static_cast<uint64_t>(valid_blocks_ - matched);
            for (int b = matched; b < valid_blocks_; ++b) {
                block_hashes_[static_cast<size_t>(b)] = Hash128{};
                block_gens_[static_cast<size_t>(b)] = 0ULL;
            }
            valid_blocks_ = matched;
        }
        valid_tokens_ = matched_tok;
        dual_zone_valid_rows_ = std::min(dual_zone_valid_rows_, matched_tok);
        meta_valid_blocks_ = preserved_meta;

        ++reuse_hits_;
        bytes_copy_avoided_ += static_cast<uint64_t>(plan.ddr5_copy_bytes_saved);
        bytes_h2d_avoided_ += static_cast<uint64_t>(plan.h2d_mirror_bytes_saved);
        return plan;
    }

    CowArenaStats stats() const noexcept {
        CowArenaStats s{};
        s.generation = generation_;
        s.tracked_blocks = valid_blocks_;
        s.tracked_tokens = valid_tokens_;
        s.preserved_meta_blocks = meta_valid_blocks_;
        s.dual_zone_valid_rows = dual_zone_valid_rows_;
        s.reuse_hits = reuse_hits_;
        s.reuse_misses = reuse_misses_;
        s.blocks_truncated = blocks_truncated_;
        s.bytes_copy_avoided = bytes_copy_avoided_;
        s.bytes_h2d_avoided = bytes_h2d_avoided_;
        s.compact_bytes_saved = compact_bytes_saved_;
        return s;
    }

private:
    bool enabled_ = false;
    bool has_preserved_span_ = false;
    int max_blocks_ = 0;
    int valid_blocks_ = 0;
    int valid_tokens_ = 0;
    int dual_zone_valid_rows_ = 0;
    int meta_valid_blocks_ = 0;
    size_t kv_bytes_per_tok_ = 0;
    size_t idx_bytes_per_tok_ = 0;
    uint64_t generation_ = 1ULL;
    CowPrefixContextTag active_tag_{};
    std::vector<Hash128> block_hashes_;
    std::vector<uint64_t> block_gens_;

    uint64_t reuse_hits_ = 0u;
    uint64_t reuse_misses_ = 0u;
    uint64_t blocks_truncated_ = 0u;
    uint64_t bytes_copy_avoided_ = 0u;
    uint64_t bytes_h2d_avoided_ = 0u;
    uint64_t compact_bytes_saved_ = 0u;
};

} // namespace cow_prefix
} // namespace nemochonk
} // namespace hf
