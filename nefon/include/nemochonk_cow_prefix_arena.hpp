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
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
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
inline constexpr uint32_t kFlagCompactNoMtpKv  = 1u << 0;
inline constexpr uint32_t kFlagCompactNoMtpIdx = 1u << 1;
inline constexpr uint32_t kSpillTagCompactBit  = 0x80000u;

// ----------------------------------------------------------------------------
// 1. Deterministic Castagnoli CRC32C (polynomial 0x82F63B78u, table-driven)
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

inline uint32_t crc32c_update(uint32_t crc, const void* data, size_t len) noexcept {
    if (data == nullptr || len == 0u) return crc;
    const auto& tbl = crc32c_table();
    const auto* p = static_cast<const uint8_t*>(data);
    uint32_t c = crc;
    for (size_t i = 0; i < len; ++i) {
        c = tbl[(c ^ p[i]) & 0xFFu] ^ (c >> 8);
    }
    return c;
}

inline uint32_t crc32c(const void* data, size_t len) noexcept {
    return crc32c_update(0xFFFFFFFFu, data, len) ^ 0xFFFFFFFFu;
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

class CowNvmeSpillStore {
public:
    struct BlockMeta {
        Hash128  parent_hash{};
        uint32_t block_idx     = 0u;
        uint32_t prefix_tokens = 0u;
        uint32_t flags         = 0u;
        uint64_t payload_bytes = 0ULL;
    };

    CowNvmeSpillStore() = default;

    bool init(const std::string& dir, uint64_t model_fp, uint32_t expected_flags) {
        std::lock_guard<std::mutex> lk(mu_);
        enabled_ = false;
        dir_.clear();
        index_.clear();
        writes_ = 0u;
        reads_ = 0u;
        crc_errors_ = 0u;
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
        enabled_ = true;
        return true;
    }

    void reset() {
        std::lock_guard<std::mutex> lk(mu_);
        enabled_ = false;
        dir_.clear();
        index_.clear();
    }

    bool enabled() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return enabled_;
    }

    const std::string& dir() const noexcept { return dir_; }

    bool has_block(Hash128 hash, BlockMeta* out_meta = nullptr) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (!enabled_) return false;
        auto it = index_.find(hash);
        if (it == index_.end()) return false;
        if (out_meta) *out_meta = it->second;
        return true;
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
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!enabled_) return false;
            dir_copy = dir_;
            if (eff_flags == 0u) eff_flags = expected_flags_;
        }

        CowNvmeBlockHeader hdr{};
        hdr.magic          = kNvmeMagic;
        hdr.version        = kNvmeVersion;
        hdr.flags          = eff_flags;
        hdr.block_idx      = meta.block_idx;
        hdr.prefix_tokens  = meta.prefix_tokens;
        hdr.payload_crc32c = crc32c(payload, payload_bytes);
        hdr.payload_bytes  = static_cast<uint64_t>(payload_bytes);
        hdr.hash_hi        = hash.hi;
        hdr.hash_lo        = hash.lo;
        hdr.parent_hi      = meta.parent_hash.hi;
        hdr.parent_lo      = meta.parent_hash.lo;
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
#if NEFON_COW_PREFIX_POSIX
        const int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
        if (fd >= 0) {
            ok = write_all_fd(fd, &hdr, sizeof(hdr)) &&
                 (payload_bytes == 0u || write_all_fd(fd, payload, payload_bytes));
            if (ok && ::fsync(fd) != 0) ok = false;
            if (::close(fd) != 0) ok = false;
            if (ok) {
                if (::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
                    ok = false;
                } else {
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
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (enabled_) {
                index_[hash] = stored;
                ++writes_;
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
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!enabled_) return false;
            path = make_block_path(dir_, hash);
            exp_flags = expected_flags_;
        }
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) return false;
        CowNvmeBlockHeader hdr{};
        if (std::fread(&hdr, 1, sizeof(hdr), f) != sizeof(hdr)) {
            std::fclose(f);
            bump_crc_error();
            return false;
        }
        if (hdr.magic != kNvmeMagic || hdr.version != kNvmeVersion ||
            hdr.hash_hi != hash.hi || hdr.hash_lo != hash.lo ||
            hdr.payload_bytes != static_cast<uint64_t>(expected_payload_bytes) ||
            (exp_flags != 0u && hdr.flags != exp_flags) ||
            hdr.header_crc32c != static_cast<uint64_t>(compute_nvme_header_crc32c(hdr))) {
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

        const uint32_t got_crc = crc32c(dst_payload, expected_payload_bytes);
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
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            ++reads_;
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

private:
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
        if (got != sizeof(hdr) || hdr.magic != kNvmeMagic || hdr.version != kNvmeVersion ||
            hdr.hash_hi != h.hi || hdr.hash_lo != h.lo ||
            (expected_flags_ != 0u && hdr.flags != expected_flags_) ||
            hdr.header_crc32c != static_cast<uint64_t>(compute_nvme_header_crc32c(hdr))) {
            return false;
        }
        out.parent_hash = Hash128{hdr.parent_hi, hdr.parent_lo};
        out.block_idx = hdr.block_idx;
        out.prefix_tokens = hdr.prefix_tokens;
        out.flags = hdr.flags;
        out.payload_bytes = hdr.payload_bytes;
        return true;
    }

    void bump_crc_error() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        ++crc_errors_;
    }

    mutable std::mutex mu_;
    bool enabled_ = false;
    uint32_t expected_flags_ = 0u;
    std::string dir_;
    std::unordered_map<Hash128, BlockMeta, Hash128Hasher> index_;
    std::atomic<uint64_t> seq_{1u};
    mutable uint64_t writes_ = 0u;
    mutable uint64_t reads_ = 0u;
    mutable uint64_t crc_errors_ = 0u;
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
