#pragma once

/*
 * nemochonk_mflashkv.hpp
 * ======================
 * Header-only C++20 (hipcc-host-safe, 0% GPU) implementation of MFlashKV
 * tailored to Core v7 512E-QAD geometry:
 *   - 4 GDP-H3 -> 1 DSA (8 DSA layers, L-4 prefetch lead time ~1.2-1.5 ms)
 *   - 240 B/tok EDEN-K4V2 (4.27x denser than FP8)
 *
 * Components:
 *   1. MFlashKvPage4K (exact 4,096 B, alignas(4096)):
 *        16 x 240 B EDEN-K4V2 tokens (3,840 B) + 256 B header w/ CRC-32C &
 *        128 B quantized INT8 block index vector + float scale + float radius.
 *   2. MFlashPageIndex + MFlashLookaheadPredictor:
 *        Compact SoA 136 B/page index (68 MiB/layer at 8M tokens), AVX-512-VNNI
 *        / AVX-512 / AVX2 / Scalar dot scorer, L-4 speculative query blending
 *        (q_pred = alpha * q_early + (1 - alpha) * q_prev), adaptive budget.
 *   3. MFlashClockPageCache:
 *        Shared multi-request GPU-ready CLOCK page cache with 4 KiB-aligned
 *        slots (O_DIRECT safe), tombstone-free backward-shift open-addressed
 *        hash map, per-step pin protection, per-(req, layer) intrusive list,
 *        and zero-I/O In-VRAM Reselect.
 *   4. Ddr5Tier, NvmeFileTier, and AsyncPrefetchQueue:
 *        Real mmap+THP DDR5 tier, real 4 KiB-aligned POSIX pread/pwrite SSD
 *        tier (with optional O_DIRECT + fallback), and lightweight async worker
 *        pool measuring io_us and exposed_stall_us behind the L-4->L window.
 */

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "nefon_platform.hpp"

#if defined(__linux__) || defined(__unix__)
#define NC_MFLASH_POSIX 1
#include <sys/uio.h>
#if defined(__linux__) && defined(NEFON_HAS_IO_URING) && NEFON_HAS_IO_URING && __has_include(<liburing.h>)
#include <liburing.h>
#define NC_MFLASH_URING 1
#endif
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#else
#define NC_MFLASH_POSIX 0
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#define NC_MFLASH_X86 1
#else
#define NC_MFLASH_X86 0
#endif

#if defined(__AVX512F__) && defined(__AVX512BW__)
#define NC_MFLASH_HAS_AVX512 1
#else
#define NC_MFLASH_HAS_AVX512 0
#endif

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
#define NC_MFLASH_HAS_AVX512_VNNI 1
#else
#define NC_MFLASH_HAS_AVX512_VNNI 0
#endif

#if defined(__AVX2__)
#define NC_MFLASH_HAS_AVX2 1
#else
#define NC_MFLASH_HAS_AVX2 0
#endif

#ifndef NEMOCHONK_CPU_VCACHE_PIN_HPP
#define NEMOCHONK_CPU_VCACHE_PIN_HPP
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <vector>
#if defined(__linux__)
#include <dirent.h>
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#endif

// Header-only 7950X3D CCD0 3D V-Cache thread pinning (NEFON_PIN_CCD0=0|1, default 0).
// Dynamically selects online CPUs in the largest L3 cache cluster from sysfs; no-op unless
// NEFON_PIN_CCD0=1, sysfs is available, and >=2 distinct L3 sizes exist (heterogeneous X3D CCDs).
namespace hf::nemochonk::cpu_pin {

struct VcacheCcdInfo {
    bool detected = false;
    bool hetero = false;
    long long max_l3_kib = 0;
    int distinct_l3_sizes = 0;
    std::vector<int> cpus;
};

inline bool pin_env_enabled() noexcept {
    static const bool on = []() {
        const char* s = std::getenv("NEFON_PIN_CCD0");
        if (!s || !s[0]) return false;
        if (s[0] == '0' || s[0] == 'n' || s[0] == 'N' || s[0] == 'f' || s[0] == 'F') return false;
        return true;
    }();
    return on;
}

#if defined(__linux__)
namespace detail {
inline long long parse_l3_size_kib(const char* text) noexcept {
    if (!text) return -1;
    const char* p = text;
    while (*p == ' ' || *p == '\t') ++p;
    long long v = 0;
    bool any = false;
    while (*p >= '0' && *p <= '9') { v = v * 10 + (*p - '0'); ++p; any = true; }
    if (!any) return -1;
    while (*p == ' ' || *p == '\t') ++p;
    if (*p == 'K' || *p == 'k') return v;
    if (*p == 'M' || *p == 'm') return v * 1024;
    if (*p == 'G' || *p == 'g') return v * 1024 * 1024;
    return (*p == '\0' || *p == '\n' || *p == '\r') ? (v / 1024) : -1;
}
inline bool read_file_line(const char* path, char* buf, size_t cap) noexcept {
    if (!path || !buf || cap == 0) return false;
    FILE* f = std::fopen(path, "r");
    if (!f) return false;
    const bool ok = std::fgets(buf, static_cast<int>(cap), f) != nullptr;
    std::fclose(f);
    return ok;
}
inline bool read_cpu_online(const char* cpu_dir) noexcept {
    char path[2048];
    char buf[64];
    std::snprintf(path, sizeof(path), "%s/online", cpu_dir);
    if (!read_file_line(path, buf, sizeof(buf))) return true; // cpu0 has no online file
    return std::atoi(buf) != 0;
}
inline void parse_cpu_list(const char* text, std::vector<int>& out) noexcept {
    if (!text) return;
    const char* p = text;
    while (*p) {
        while (*p == ' ' || *p == '\t' || *p == ',' || *p == '\n' || *p == '\r') ++p;
        if (!*p) break;
        char* end = nullptr;
        long a = std::strtol(p, &end, 10);
        if (end == p) break;
        p = end;
        long b = a;
        if (*p == '-') {
            ++p;
            b = std::strtol(p, &end, 10);
            if (end == p) break;
            p = end;
        }
        if (a < 0) a = 0;
        if (b > CPU_SETSIZE - 1) b = CPU_SETSIZE - 1;
        for (long c = a; c <= b && out.size() < static_cast<size_t>(CPU_SETSIZE); ++c) {
            out.push_back(static_cast<int>(c));
        }
        if (*p == ':') {
            while (*p && *p != ',') ++p;
        }
    }
}
} // namespace detail

inline VcacheCcdInfo detect_vcache_ccd(const char* cpu_root = "/sys/devices/system/cpu") noexcept {
    VcacheCcdInfo info;
    DIR* dir = opendir(cpu_root);
    if (!dir) return info;
    struct Entry { int cpu; long long kib; std::vector<int> shared; };
    std::vector<Entry> entries;
    std::vector<int> online_cpus;
    std::vector<long long> sizes;
    while (dirent* de = readdir(dir)) {
        const char* name = de->d_name;
        if (name[0] != 'c' || name[1] != 'p' || name[2] != 'u') continue;
        char* endp = nullptr;
        const long cpu = std::strtol(name + 3, &endp, 10);
        if (endp == name + 3 || *endp != '\0' || cpu < 0 || cpu >= CPU_SETSIZE) continue;
        char cpu_path[1024];
        char path[2048];
        char line[128];
        std::snprintf(cpu_path, sizeof(cpu_path), "%s/%s", cpu_root, name);
        if (!detail::read_cpu_online(cpu_path)) continue;
        online_cpus.push_back(static_cast<int>(cpu));
        std::snprintf(path, sizeof(path), "%s/cache/index3/size", cpu_path);
        if (!detail::read_file_line(path, line, sizeof(line))) continue;
        const long long kib = detail::parse_l3_size_kib(line);
        if (kib <= 0) continue;
        Entry e;
        e.cpu = static_cast<int>(cpu);
        e.kib = kib;
        std::snprintf(path, sizeof(path), "%s/cache/index3/shared_cpu_list", cpu_path);
        if (detail::read_file_line(path, line, sizeof(line))) detail::parse_cpu_list(line, e.shared);
        entries.push_back(std::move(e));
        if (std::find(sizes.begin(), sizes.end(), kib) == sizes.end()) sizes.push_back(kib);
    }
    closedir(dir);
    info.distinct_l3_sizes = static_cast<int>(sizes.size());
    if (entries.empty() || sizes.size() < 2) {
        if (!entries.empty()) info.max_l3_kib = *std::max_element(sizes.begin(), sizes.end());
        return info;
    }
    info.hetero = true;
    info.max_l3_kib = *std::max_element(sizes.begin(), sizes.end());
    std::vector<int> mask;
    for (const auto& e : entries) {
        if (e.kib != info.max_l3_kib) continue;
        mask.push_back(e.cpu);
        for (int c : e.shared) {
            if (std::find(online_cpus.begin(), online_cpus.end(), c) != online_cpus.end()) mask.push_back(c);
        }
    }
    std::sort(mask.begin(), mask.end());
    mask.erase(std::unique(mask.begin(), mask.end()), mask.end());
    info.cpus = std::move(mask);
    info.detected = !info.cpus.empty();
    return info;
}
#else
inline VcacheCcdInfo detect_vcache_ccd(const char* = nullptr) noexcept { return VcacheCcdInfo{}; }
#endif

inline const VcacheCcdInfo& vcache_ccd_info() noexcept {
    static const VcacheCcdInfo info = detect_vcache_ccd();
    return info;
}

inline void log_vcache_pin_once(const VcacheCcdInfo& info, bool pinned, int rc) noexcept {
    static std::atomic<bool> logged{false};
    if (logged.exchange(true, std::memory_order_relaxed)) return;
    if (pinned && info.detected) {
        std::fprintf(stderr, "[ccd0-pin] pinned workers to %zu CPUs with max L3=%lldK\n",
                     info.cpus.size(), info.max_l3_kib);
    } else if (info.detected) {
        std::fprintf(stderr, "[ccd0-pin] pinning failed (rc=%d); max L3=%lldK CPUs=%zu\n",
                     rc, info.max_l3_kib, info.cpus.size());
    } else {
        std::fprintf(stderr,
                     "[ccd0-pin] NEFON_PIN_CCD0=1: no heterogeneous L3 CCD detected "
                     "(max L3=%lldK, distinct=%d); leaving affinity unchanged\n",
                     info.max_l3_kib, info.distinct_l3_sizes);
    }
}

// Pins the calling worker thread to the union CPU mask of the largest-L3 cluster (CCD0),
// allowing free OS scheduling inside that CCD while preventing migration to CCD1.
inline bool pin_current_thread_to_vcache_ccd(int worker_slot = -1) noexcept {
#if defined(__linux__)
    (void)worker_slot;
    if (!pin_env_enabled()) return false;
    const VcacheCcdInfo& info = vcache_ccd_info();
    if (!info.detected) {
        log_vcache_pin_once(info, false, 0);
        return false;
    }
    cpu_set_t set;
    CPU_ZERO(&set);
    int nset = 0;
    for (int c : info.cpus) {
        if (c >= 0 && c < CPU_SETSIZE) {
            CPU_SET(c, &set);
            ++nset;
        }
    }
    if (nset == 0) {
        log_vcache_pin_once(info, false, 0);
        return false;
    }
    const int rc = pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &set);
    log_vcache_pin_once(info, rc == 0, rc);
    return rc == 0;
#else
    (void)worker_slot;
    return false;
#endif
}

} // namespace hf::nemochonk::cpu_pin
#endif // NEMOCHONK_CPU_VCACHE_PIN_HPP

namespace hf::nemochonk::mflashkv {

// ============================================================================
// Geometry Constants
// ============================================================================

inline constexpr std::size_t kTokensPerPage       = 16u;
inline constexpr std::size_t kK4V2RowBytes        = 240u;
inline constexpr std::size_t kPagePayloadBytes    = kTokensPerPage * kK4V2RowBytes; // 3840 B
inline constexpr std::size_t kPageHeaderBytes     = 256u;
inline constexpr std::size_t kPageBytes           = 4096u;
inline constexpr std::size_t kIndexDim            = 128u;
inline constexpr std::size_t kIndexEntryBytes     = kIndexDim + 2u * sizeof(float); // 136 B
inline constexpr std::size_t kCoreV7DsaLayers     = 8u;
inline constexpr std::size_t kDefaultTopPages     = 128u; // 128 * 16 = 2048 tokens
inline constexpr uint32_t    kInvalidSlot         = std::numeric_limits<uint32_t>::max();
inline constexpr uint32_t    kInvalidPageId       = std::numeric_limits<uint32_t>::max();
inline constexpr uint32_t    kPageMagic           = 0x4D464B56u; // "MFKV"
inline constexpr uint16_t    kPageVersion         = 1u;

inline constexpr uint16_t    kPageFlagNone        = 0u;
inline constexpr uint16_t    kPageFlagCrcValid    = 1u << 0;
inline constexpr uint16_t    kPageFlagSinkPin     = 1u << 1;
inline constexpr uint16_t    kPageFlagDirty       = 1u << 2;

static_assert(kPagePayloadBytes == 3840u, "16 x 240 B EDEN-K4V2 payload must be 3840 B");
static_assert(kPageHeaderBytes + kPagePayloadBytes == kPageBytes, "Page must total 4096 B");
static_assert(kIndexEntryBytes == 136u, "Compact page index entry must be 136 B (128+4+4)");

// ============================================================================
// Fast Constexpr-LUT CRC-32C (Castagnoli)
// ============================================================================

namespace detail {

inline constexpr std::array<uint32_t, 256> make_crc32c_table() noexcept {
    std::array<uint32_t, 256> tbl{};
    for (uint32_t i = 0u; i < 256u; ++i) {
        uint32_t c = i;
        for (int b = 0; b < 8; ++b) {
            c = (c & 1u) ? (0x82F63B78u ^ (c >> 1)) : (c >> 1);
        }
        tbl[i] = c;
    }
    return tbl;
}

inline constexpr std::array<uint32_t, 256> kCrc32cTable = make_crc32c_table();

inline uint64_t splitmix64(uint64_t x) noexcept {
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBULL;
    x ^= x >> 31;
    return x;
}

inline std::size_t next_pow2(std::size_t n) noexcept {
    std::size_t p = 1u;
    while (p < n) p <<= 1;
    return p;
}

} // namespace detail

inline uint32_t compute_crc32c(const void* data, std::size_t len, uint32_t seed = 0u) noexcept {
    const auto* bytes = static_cast<const uint8_t*>(data);
    uint32_t crc = ~seed;
    for (std::size_t i = 0u; i < len; ++i) {
        crc = detail::kCrc32cTable[(crc ^ bytes[i]) & 0xFFu] ^ (crc >> 8);
    }
    return ~crc;
}

// ============================================================================
// 1. Exact 4,096 B Aligned NVMe / DDR5 KV Page
// ============================================================================

struct MFlashPageHeader {
    uint32_t magic           = kPageMagic;     // [0..3]
    uint16_t version         = kPageVersion;   // [4..5]
    uint16_t layer_id        = 0u;             // [6..7]
    uint32_t page_id         = 0u;             // [8..11]  base_pos = page_id * 16
    uint16_t valid_tokens    = 0u;             // [12..13] 1..16
    uint16_t flags           = kPageFlagNone;  // [14..15]
    uint32_t crc32           = 0u;             // [16..19] CRC-32C over payload
    uint32_t reserved0       = 0u;             // [20..23]
    uint64_t write_seq       = 0u;             // [24..31]
    int8_t   centroid[kIndexDim]{};            // [32..159]  quantized INT8 block index vector
    float    centroid_scale  = 0.0f;           // [160..163] mu_hat[d] = centroid[d] * scale
    float    centroid_radius = 0.0f;           // [164..167] L2 residual bound >= max_j ||k_j - mu_hat||_2
    int32_t  centroid_sum    = 0;              // [168..171] sum_d centroid[d]
    float    mean_key_energy = 0.0f;           // [172..175] mean_j ||k_j||_2
    uint8_t  reserved_pad[80]{};               // [176..255]
};
static_assert(sizeof(MFlashPageHeader) == kPageHeaderBytes, "MFlashPageHeader must be exactly 256 B");

struct alignas(kPageBytes) MFlashKvPage4K {
    MFlashPageHeader header{};
    uint8_t          payload[kPagePayloadBytes]{};
};
static_assert(sizeof(MFlashKvPage4K) == kPageBytes, "MFlashKvPage4K must be exactly 4096 B");
static_assert(alignof(MFlashKvPage4K) == kPageBytes, "MFlashKvPage4K must be 4096 B aligned");
static_assert(std::is_trivially_copyable_v<MFlashKvPage4K>, "MFlashKvPage4K must be trivially copyable");

inline void set_page_index_vector(
    MFlashPageHeader& hdr,
    const float* keys_f32,
    uint16_t valid_tokens,
    std::size_t key_stride = kIndexDim) noexcept
{
    std::memset(hdr.centroid, 0, sizeof(hdr.centroid));
    hdr.centroid_scale = 0.0f;
    hdr.centroid_radius = 0.0f;
    hdr.centroid_sum = 0;
    hdr.mean_key_energy = 0.0f;
    if (keys_f32 == nullptr || valid_tokens == 0u) return;

    const uint16_t cnt = std::min<uint16_t>(valid_tokens, static_cast<uint16_t>(kTokensPerPage));
    double mu[kIndexDim]{};
    double energy_sum = 0.0;
    for (uint16_t j = 0u; j < cnt; ++j) {
        const float* row = keys_f32 + static_cast<std::size_t>(j) * key_stride;
        double nsq = 0.0;
        for (std::size_t d = 0u; d < kIndexDim; ++d) {
            const double v = static_cast<double>(row[d]);
            mu[d] += v;
            nsq += v * v;
        }
        energy_sum += std::sqrt(nsq);
    }

    const double inv_n = 1.0 / static_cast<double>(cnt);
    double amax = 0.0;
    for (std::size_t d = 0u; d < kIndexDim; ++d) {
        mu[d] *= inv_n;
        const double a = std::fabs(mu[d]);
        if (a > amax) amax = a;
    }
    hdr.mean_key_energy = static_cast<float>(energy_sum * inv_n);

    float mu_hat[kIndexDim]{};
    if (amax > 0.0 && std::isfinite(amax)) {
        const float sc = static_cast<float>(amax / 127.0);
        hdr.centroid_scale = sc;
        const double inv_sc = 1.0 / static_cast<double>(sc);
        int32_t csum = 0;
        for (std::size_t d = 0u; d < kIndexDim; ++d) {
            long qi = std::lrint(mu[d] * inv_sc);
            qi = std::max<long>(-127L, std::min<long>(127L, qi));
            const int8_t qs = static_cast<int8_t>(qi);
            hdr.centroid[d] = qs;
            csum += static_cast<int32_t>(qs);
            mu_hat[d] = static_cast<float>(qs) * sc;
        }
        hdr.centroid_sum = csum;
    }

    double max_dist_sq = 0.0;
    for (uint16_t j = 0u; j < cnt; ++j) {
        const float* row = keys_f32 + static_cast<std::size_t>(j) * key_stride;
        double dsq = 0.0;
        for (std::size_t d = 0u; d < kIndexDim; ++d) {
            const double diff = static_cast<double>(row[d]) - static_cast<double>(mu_hat[d]);
            dsq += diff * diff;
        }
        if (dsq > max_dist_sq) max_dist_sq = dsq;
    }
    hdr.centroid_radius = static_cast<float>(std::sqrt(max_dist_sq));
}

inline bool pack_k4v2_page(
    MFlashKvPage4K& page,
    uint16_t layer_id,
    uint32_t page_id,
    const uint8_t* k4v2_rows,
    uint16_t valid_tokens,
    const float* block_keys_f32_opt = nullptr,
    bool compute_crc = true,
    uint64_t write_seq = 0u,
    uint16_t extra_flags = kPageFlagNone) noexcept
{
    if (valid_tokens > kTokensPerPage) return false;
    if (valid_tokens > 0u && k4v2_rows == nullptr) return false;

    page.header = MFlashPageHeader{};
    page.header.magic = kPageMagic;
    page.header.version = kPageVersion;
    page.header.layer_id = layer_id;
    page.header.page_id = page_id;
    page.header.valid_tokens = valid_tokens;
    page.header.write_seq = write_seq;
    page.header.flags = extra_flags;

    const std::size_t used_bytes = static_cast<std::size_t>(valid_tokens) * kK4V2RowBytes;
    if (used_bytes > 0u) {
        std::memcpy(page.payload, k4v2_rows, used_bytes);
    }
    if (used_bytes < kPagePayloadBytes) {
        std::memset(page.payload + used_bytes, 0, kPagePayloadBytes - used_bytes);
    }
    if (block_keys_f32_opt != nullptr && valid_tokens > 0u) {
        set_page_index_vector(page.header, block_keys_f32_opt, valid_tokens, kIndexDim);
    }
    if (compute_crc) {
        page.header.crc32 = compute_crc32c(page.payload, kPagePayloadBytes);
        page.header.flags |= kPageFlagCrcValid;
    }
    return true;
}

inline bool unpack_k4v2_page(
    const MFlashKvPage4K& page,
    uint8_t* out_rows,
    uint16_t max_tokens,
    uint16_t* out_valid_tokens = nullptr,
    bool verify_crc = false) noexcept
{
    if (page.header.magic != kPageMagic || page.header.version != kPageVersion) return false;
    if (page.header.valid_tokens > kTokensPerPage) return false;
    if (verify_crc && (page.header.flags & kPageFlagCrcValid) != 0u) {
        const uint32_t got = compute_crc32c(page.payload, kPagePayloadBytes);
        if (got != page.header.crc32) return false;
    }
    const uint16_t copy_toks = std::min<uint16_t>(page.header.valid_tokens, max_tokens);
    if (out_rows != nullptr && copy_toks > 0u) {
        std::memcpy(out_rows, page.payload, static_cast<std::size_t>(copy_toks) * kK4V2RowBytes);
    }
    if (out_valid_tokens != nullptr) *out_valid_tokens = page.header.valid_tokens;
    return true;
}

// ============================================================================
// 2. Quantized Query + SIMD Bias-128 Dot Scorer (AVX-512-VNNI / AVX-512 / AVX2 / Scalar)
// ============================================================================

struct alignas(64) QuantizedQuery128 {
    int8_t  q_i8[kIndexDim]{};
    float   q_scale    = 0.0f;
    float   q_norm_l2  = 0.0f;
    int32_t q_i8_sum   = 0;
    bool    non_finite = false;
};

inline QuantizedQuery128 quantize_query_128(const float q[kIndexDim]) noexcept {
    QuantizedQuery128 out{};
    if (q == nullptr) {
        out.non_finite = true;
        return out;
    }
    float amax = 0.0f;
    double nsq = 0.0;
    for (std::size_t d = 0u; d < kIndexDim; ++d) {
        const float v = q[d];
        if (!std::isfinite(v)) {
            out.non_finite = true;
            return out;
        }
        const float a = std::fabs(v);
        if (a > amax) amax = a;
        nsq += static_cast<double>(v) * static_cast<double>(v);
    }
    out.q_norm_l2 = static_cast<float>(std::sqrt(nsq));
    if (amax > 0.0f) {
        const float sc = amax / 127.0f;
        out.q_scale = sc;
        const float inv_sc = 1.0f / sc;
        int32_t qsum = 0;
        for (std::size_t d = 0u; d < kIndexDim; ++d) {
            long qi = std::lrint(static_cast<double>(q[d]) * static_cast<double>(inv_sc));
            qi = std::max<long>(-127L, std::min<long>(127L, qi));
            const int8_t qs = static_cast<int8_t>(qi);
            out.q_i8[d] = qs;
            qsum += static_cast<int32_t>(qs);
        }
        out.q_i8_sum = qsum;
    }
    return out;
}

inline int32_t dot_bias128_u8_i8(
    const uint8_t c_u8_bias128[kIndexDim],
    const QuantizedQuery128& qq) noexcept
{
#if NC_MFLASH_HAS_AVX512_VNNI
    const __m512i u0 = _mm512_loadu_si512(reinterpret_cast<const void*>(c_u8_bias128));
    const __m512i u1 = _mm512_loadu_si512(reinterpret_cast<const void*>(c_u8_bias128 + 64u));
    const __m512i q0 = _mm512_load_si512(reinterpret_cast<const void*>(qq.q_i8));
    const __m512i q1 = _mm512_load_si512(reinterpret_cast<const void*>(qq.q_i8 + 64u));
    __m512i acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u0, q0);
    acc = _mm512_dpbusd_epi32(acc, u1, q1);
    return _mm512_reduce_add_epi32(acc) - qq.q_i8_sum * 128;
#elif NC_MFLASH_HAS_AVX512
    const __m512i b128 = _mm512_set1_epi16(128);
    const __m512i u0 = _mm512_loadu_si512(reinterpret_cast<const void*>(c_u8_bias128));
    const __m512i u1 = _mm512_loadu_si512(reinterpret_cast<const void*>(c_u8_bias128 + 64u));
    const __m512i q0 = _mm512_load_si512(reinterpret_cast<const void*>(qq.q_i8));
    const __m512i q1 = _mm512_load_si512(reinterpret_cast<const void*>(qq.q_i8 + 64u));
    __m512i acc = _mm512_madd_epi16(
        _mm512_sub_epi16(_mm512_cvtepu8_epi16(_mm512_castsi512_si256(u0)), b128),
        _mm512_cvtepi8_epi16(_mm512_castsi512_si256(q0)));
    acc = _mm512_add_epi32(acc, _mm512_madd_epi16(
        _mm512_sub_epi16(_mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(u0, 1)), b128),
        _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(q0, 1))));
    acc = _mm512_add_epi32(acc, _mm512_madd_epi16(
        _mm512_sub_epi16(_mm512_cvtepu8_epi16(_mm512_castsi512_si256(u1)), b128),
        _mm512_cvtepi8_epi16(_mm512_castsi512_si256(q1))));
    acc = _mm512_add_epi32(acc, _mm512_madd_epi16(
        _mm512_sub_epi16(_mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(u1, 1)), b128),
        _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(q1, 1))));
    return _mm512_reduce_add_epi32(acc);
#elif NC_MFLASH_HAS_AVX2
    const __m256i b128 = _mm256_set1_epi16(128);
    __m256i acc = _mm256_setzero_si256();
    for (std::size_t off = 0u; off < kIndexDim; off += 16u) {
        const __m256i u = _mm256_sub_epi16(
            _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(c_u8_bias128 + off))), b128);
        const __m256i q = _mm256_cvtepi8_epi16(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(qq.q_i8 + off)));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(u, q));
    }
    alignas(32) int32_t lanes[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), acc);
    return lanes[0] + lanes[1] + lanes[2] + lanes[3] + lanes[4] + lanes[5] + lanes[6] + lanes[7];
#else
    int32_t acc = 0;
    for (std::size_t d = 0u; d < kIndexDim; ++d) {
        acc += (static_cast<int32_t>(c_u8_bias128[d]) - 128) * static_cast<int32_t>(qq.q_i8[d]);
    }
    return acc;
#endif
}

inline int32_t dot_i8_128(
    const int8_t c_i8[kIndexDim],
    const QuantizedQuery128& qq) noexcept
{
#if NC_MFLASH_HAS_AVX512_VNNI
    const __m512i b = _mm512_set1_epi8(static_cast<char>(0x80u));
    const __m512i u0 = _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const void*>(c_i8)), b);
    const __m512i u1 = _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const void*>(c_i8 + 64u)), b);
    const __m512i q0 = _mm512_load_si512(reinterpret_cast<const void*>(qq.q_i8));
    const __m512i q1 = _mm512_load_si512(reinterpret_cast<const void*>(qq.q_i8 + 64u));
    __m512i acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u0, q0);
    acc = _mm512_dpbusd_epi32(acc, u1, q1);
    return _mm512_reduce_add_epi32(acc) - qq.q_i8_sum * 128;
#else
    int32_t acc = 0;
    for (std::size_t d = 0u; d < kIndexDim; ++d) {
        acc += static_cast<int32_t>(c_i8[d]) * static_cast<int32_t>(qq.q_i8[d]);
    }
    return acc;
#endif
}

// ============================================================================
// Compact SoA Page Index (136 B/page: 128 B centroid + 4 B scale + 4 B radius)
// ============================================================================

class MFlashPageIndex {
public:
    MFlashPageIndex() = default;

    explicit MFlashPageIndex(std::size_t num_pages) {
        allocate(num_pages);
    }

    void allocate(std::size_t num_pages) {
        num_pages_ = num_pages;
        centroids_u8_.assign(num_pages * kIndexDim, 0x80u);
        scales_.assign(num_pages, 0.0f);
        radii_.assign(num_pages, 0.0f);
    }

    std::size_t num_pages() const noexcept { return num_pages_; }
    std::size_t bytes() const noexcept {
        return centroids_u8_.size() + (scales_.size() + radii_.size()) * sizeof(float);
    }

    void set_from_i8(std::size_t page_id, const int8_t c_i8[kIndexDim], float scale, float radius) noexcept {
        if (page_id >= num_pages_) return;
        uint8_t* dst = centroids_u8_.data() + page_id * kIndexDim;
        for (std::size_t d = 0u; d < kIndexDim; ++d) {
            dst[d] = static_cast<uint8_t>(static_cast<uint8_t>(c_i8[d]) ^ 0x80u);
        }
        scales_[page_id] = scale;
        radii_[page_id] = radius;
    }

    void set_from_header(std::size_t page_id, const MFlashPageHeader& hdr) noexcept {
        set_from_i8(page_id, hdr.centroid, hdr.centroid_scale, hdr.centroid_radius);
    }

    void set_from_f32(std::size_t page_id, const float vec[kIndexDim], float radius = 0.0f) noexcept {
        if (page_id >= num_pages_ || vec == nullptr) return;
        float amax = 0.0f;
        for (std::size_t d = 0u; d < kIndexDim; ++d) {
            const float a = std::fabs(vec[d]);
            if (a > amax) amax = a;
        }
        uint8_t* dst = centroids_u8_.data() + page_id * kIndexDim;
        if (amax > 0.0f && std::isfinite(amax)) {
            const float sc = amax / 127.0f;
            const float inv_sc = 1.0f / sc;
            for (std::size_t d = 0u; d < kIndexDim; ++d) {
                long qi = std::lrint(static_cast<double>(vec[d]) * static_cast<double>(inv_sc));
                qi = std::max<long>(-127L, std::min<long>(127L, qi));
                dst[d] = static_cast<uint8_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)) ^ 0x80u);
            }
            scales_[page_id] = sc;
        } else {
            std::memset(dst, 0x80, kIndexDim);
            scales_[page_id] = 0.0f;
        }
        radii_[page_id] = radius;
    }

    inline float score_page(std::size_t page_id, const QuantizedQuery128& qq, float radius_alpha) const noexcept {
        const int32_t dot_i32 = dot_bias128_u8_i8(centroids_u8_.data() + page_id * kIndexDim, qq);
        const float mu_dot = static_cast<float>(dot_i32) * (qq.q_scale * scales_[page_id]);
        return mu_dot + radius_alpha * qq.q_norm_l2 * radii_[page_id];
    }

    const uint8_t* centroids_u8() const noexcept { return centroids_u8_.data(); }
    const float*   scales() const noexcept       { return scales_.data(); }
    const float*   radii() const noexcept        { return radii_.data(); }

private:
    std::size_t          num_pages_ = 0u;
    std::vector<uint8_t> centroids_u8_; // bias-128 INT8 [num_pages * 128]
    std::vector<float>   scales_;       // [num_pages]
    std::vector<float>   radii_;        // [num_pages]
};

// ============================================================================
// MFlashLookaheadPredictor (L-4 Speculative Query Blending + Adaptive Budget)
// ============================================================================

struct LookaheadConfig {
    float       alpha            = 0.5f;  // q_pred = alpha * q_early + (1 - alpha) * q_prev
    float       radius_alpha     = 0.0f;  // >0 enables centroid+radius upper bound scoring
    std::size_t num_layers       = kCoreV7DsaLayers;
    std::size_t base_p           = kDefaultTopPages;
    std::size_t min_p            = 64u;
    std::size_t max_p            = 256u;
    std::size_t pin_recent_pages = 2u;
    bool        pin_sink_page0   = true;
    float       target_hit_rate  = 0.90f;
    float       ema_beta         = 0.25f;
    std::size_t scan_threads     = 8u;
    std::size_t lookahead_depth  = 1u;   // current prediction plus optional future steps, at most four
};

struct PageCandidate {
    float    score   = -std::numeric_limits<float>::infinity();
    uint32_t page_id = kInvalidPageId;
};

using ParallelTaskFn = void (*)(
    void* task_ctx,
    std::size_t tid,
    std::size_t begin,
    std::size_t end);

using ParallelForFn = void (*)(
    void* user_ctx,
    std::size_t count,
    std::size_t min_chunk,
    ParallelTaskFn task,
    void* task_ctx);

struct ParallelDispatchHook {
    ParallelForFn fn = nullptr;
    void* user_ctx = nullptr;
    std::size_t max_threads = 1u;

    explicit operator bool() const noexcept { return fn != nullptr; }
};

class MFlashLookaheadPredictor {
public:
    explicit MFlashLookaheadPredictor(const LookaheadConfig& cfg = LookaheadConfig{})
        : cfg_(sanitize(cfg))
    {
        budget_p_.assign(cfg_.num_layers, cfg_.base_p);
        hit_rate_ema_.assign(cfg_.num_layers, cfg_.target_hit_rate);
        last_miss_delta_.assign(cfg_.num_layers, 0.0f);
        prev_queries_.assign(cfg_.num_layers * kIndexDim, 0.0f);
        has_prev_.assign(cfg_.num_layers, 0u);
        ensure_scratch(cfg_.scan_threads, cfg_.max_p);
    }

    const LookaheadConfig& config() const noexcept { return cfg_; }

    void reset() noexcept {
        std::fill(budget_p_.begin(), budget_p_.end(), cfg_.base_p);
        std::fill(hit_rate_ema_.begin(), hit_rate_ema_.end(), cfg_.target_hit_rate);
        std::fill(last_miss_delta_.begin(), last_miss_delta_.end(), 0.0f);
        std::fill(prev_queries_.begin(), prev_queries_.end(), 0.0f);
        std::fill(has_prev_.begin(), has_prev_.end(), 0u);
    }

    std::size_t current_budget(std::size_t layer) const noexcept {
        return (layer < budget_p_.size()) ? budget_p_[layer] : cfg_.base_p;
    }

    // Future predictions are speculative. Spend half the previous step's budget at each extra depth.
    std::size_t lookahead_budget(std::size_t layer, std::size_t step_ahead) const noexcept {
        if (layer >= cfg_.num_layers || step_ahead >= cfg_.lookahead_depth) return 0u;
        return current_budget(layer) >> step_ahead;
    }

    // Feed the real query's served/eligible counts, never prediction-probe hits.
    void observe_layer_demand(std::size_t layer, std::size_t served, std::size_t eligible) noexcept {
        if (eligible == 0u || served > eligible) return;
        observe_layer_hit_rate(layer, static_cast<float>(served) / static_cast<float>(eligible));
    }

    float hit_rate_ema(std::size_t layer) const noexcept {
        return (layer < hit_rate_ema_.size()) ? hit_rate_ema_[layer] : 0.0f;
    }

    void record_actual_query(std::size_t layer, const float q_real[kIndexDim]) noexcept {
        if (layer >= cfg_.num_layers || q_real == nullptr) return;
        std::memcpy(prev_queries_.data() + layer * kIndexDim, q_real, kIndexDim * sizeof(float));
        has_prev_[layer] = 1u;
    }

    void blend_query(
        std::size_t layer,
        const float q_early[kIndexDim],
        float q_out[kIndexDim]) const noexcept
    {
        if (layer >= cfg_.num_layers || has_prev_[layer] == 0u) {
            std::memcpy(q_out, q_early, kIndexDim * sizeof(float));
            return;
        }
        const float* q_prev = prev_queries_.data() + layer * kIndexDim;
        const float a = cfg_.alpha;
        const float b = 1.0f - a;
        for (std::size_t d = 0u; d < kIndexDim; ++d) {
            q_out[d] = a * q_early[d] + b * q_prev[d];
        }
    }

    void observe_layer_hit_rate(
        std::size_t layer,
        float observed_hit_rate,
        float miss_delta = 0.0f) noexcept
    {
        if (layer >= cfg_.num_layers) return;
        const float beta = cfg_.ema_beta;
        const float prev_ema = hit_rate_ema_[layer];
        const float next_ema = (1.0f - beta) * prev_ema + beta * std::clamp(observed_hit_rate, 0.0f, 1.0f);
        hit_rate_ema_[layer] = next_ema;
        last_miss_delta_[layer] = miss_delta;

        std::size_t p = budget_p_[layer];
        if (next_ema < cfg_.target_hit_rate - 0.03f || miss_delta > 0.08f) {
            p = std::min(cfg_.max_p, p + std::max<std::size_t>(8u, p / 8u));
        } else if (next_ema > cfg_.target_hit_rate + 0.04f && miss_delta <= 0.02f) {
            p = (p > cfg_.min_p + 8u) ? (p - 8u) : cfg_.min_p;
        }
        budget_p_[layer] = std::clamp(p, cfg_.min_p, cfg_.max_p);
    }

    // Zero-heap-alloc parallel 4-head ReLU Top-P page scan (matches Core v7 DSA formula:
    //   score(p) = sum_{h=0..3} w_h * max(0, dot(q_h, mu_p) +/- radius_alpha * ||q_h|| * r_p))
    std::size_t scan_top_pages_relu_4head(
        const MFlashPageIndex& index,
        std::size_t active_pages,
        const float q4_vec[4u * kIndexDim],
        const float w4_vec[4u],
        std::size_t top_p,
        uint32_t* out_page_ids,
        float radius_alpha_override = 0.10f,
        ParallelDispatchHook hook = ParallelDispatchHook{})
    {
        const std::size_t n_pages = std::min(active_pages, index.num_pages());
        if (n_pages == 0u || top_p == 0u || out_page_ids == nullptr ||
            q4_vec == nullptr || w4_vec == nullptr) {
            return 0u;
        }
        std::array<QuantizedQuery128, 4u> qq{};
        for (std::size_t h = 0u; h < 4u; ++h) {
            qq[h] = quantize_query_128(q4_vec + h * kIndexDim);
            if (qq[h].non_finite || !std::isfinite(w4_vec[h])) return 0u;
        }
        const std::size_t target = std::min(top_p, n_pages);
        const std::size_t pin_sink = (cfg_.pin_sink_page0 && n_pages > 0u) ? 1u : 0u;
        const std::size_t pin_rec = std::min(cfg_.pin_recent_pages, (target > pin_sink) ? (target - pin_sink) : 0u);
        const std::size_t heap_m = (target > pin_sink + pin_rec) ? (target - pin_sink - pin_rec) : 0u;

        const std::size_t req_thr = hook ? std::max<std::size_t>(1u, hook.max_threads) : cfg_.scan_threads;
        const std::size_t eff_thr = (n_pages >= 16384u && req_thr > 1u)
            ? std::min<std::size_t>(req_thr, std::max<std::size_t>(1u, n_pages / 4096u))
            : 1u;

        ensure_scratch(eff_thr, std::max<std::size_t>(1u, heap_m));
        const uint8_t* c_base = index.centroids_u8();
        const float* s_base = index.scales();
        const float* r_base = index.radii();
        const float r_alpha = std::clamp(radius_alpha_override, 0.0f, 1.0f);
        const std::size_t scan_begin = pin_sink;
        const std::size_t scan_end = (n_pages > pin_rec) ? (n_pages - pin_rec) : scan_begin;
        auto worse_cmp = [](const PageCandidate& a, const PageCandidate& b) noexcept {
            return (a.score != b.score) ? (a.score > b.score) : (a.page_id < b.page_id);
        };

        if (heap_m > 0u && scan_end > scan_begin) {
            struct Relu4Ctx {
                const uint8_t* c_base;
                const float* s_base;
                const float* r_base;
                const std::array<QuantizedQuery128, 4u>* qq;
                const float* w4;
                float r_alpha;
                std::size_t scan_begin;
                std::size_t heap_m;
                std::vector<std::vector<PageCandidate>>* heaps;
            };
            Relu4Ctx ctx{c_base, s_base, r_base, &qq, w4_vec, r_alpha, scan_begin, heap_m, &scratch_heaps_};
            for (std::size_t t = 0u; t < eff_thr; ++t) scratch_heaps_[t].clear();
            auto task = [](void* raw, std::size_t tid, std::size_t b_rel, std::size_t e_rel) noexcept {
                auto& c = *static_cast<Relu4Ctx*>(raw);
                if (tid >= c.heaps->size()) return;
                auto& heap = (*c.heaps)[tid];
                const std::size_t hm = c.heap_m;
                auto wcmp = [](const PageCandidate& a, const PageCandidate& b) noexcept {
                    return (a.score != b.score) ? (a.score > b.score) : (a.page_id < b.page_id);
                };
                const std::size_t beg = c.scan_begin + b_rel;
                const std::size_t end = c.scan_begin + e_rel;
                for (std::size_t p = beg; p < end; ++p) {
#if NC_MFLASH_X86
                    if (p + 8u < end) {
                        _mm_prefetch(reinterpret_cast<const char*>(c.c_base + (p + 8u) * kIndexDim), _MM_HINT_T0);
                    }
#endif
                    const uint8_t* c_ptr = c.c_base + p * kIndexDim;
                    const float p_sc = c.s_base[p];
                    const float p_rad = c.r_base[p];
                    float total = 0.0f;
                    for (std::size_t h = 0u; h < 4u; ++h) {
                        const auto& qh = (*c.qq)[h];
                        const int32_t d_i32 = dot_bias128_u8_i8(c_ptr, qh);
                        const float mu_dot = static_cast<float>(d_i32) * (qh.q_scale * p_sc);
                        const float rad_term = c.r_alpha * qh.q_norm_l2 * p_rad;
                        const float wh = c.w4[h];
                        if (wh >= 0.0f) {
                            total += wh * std::max(0.0f, mu_dot + rad_term);
                        } else {
                            total += wh * std::max(0.0f, mu_dot - rad_term);
                        }
                    }
                    const PageCandidate cand{total, static_cast<uint32_t>(p)};
                    if (heap.size() < hm) {
                        heap.push_back(cand);
                        std::push_heap(heap.begin(), heap.end(), wcmp);
                    } else if (wcmp(cand, heap.front())) {
                        std::pop_heap(heap.begin(), heap.end(), wcmp);
                        heap.back() = cand;
                        std::push_heap(heap.begin(), heap.end(), wcmp);
                    }
                }
            };
            const std::size_t total = scan_end - scan_begin;
            if (eff_thr == 1u) {
                task(&ctx, 0u, 0u, total);
            } else if (hook) {
                const std::size_t min_chunk = std::max<std::size_t>(256u, (total + eff_thr - 1u) / eff_thr);
                hook.fn(hook.user_ctx, total, min_chunk, task, &ctx);
            } else {
                const std::size_t chunk = (total + eff_thr - 1u) / eff_thr;
                std::vector<std::thread> workers;
                workers.reserve(eff_thr - 1u);
                for (std::size_t t = 1u; t < eff_thr; ++t) {
                    const std::size_t b_rel = t * chunk;
                    const std::size_t e_rel = std::min(total, b_rel + chunk);
                    if (b_rel < e_rel) workers.emplace_back([&, t, b_rel, e_rel]() {
                        hf::nemochonk::cpu_pin::pin_current_thread_to_vcache_ccd(static_cast<int>(t));
                        task(&ctx, t, b_rel, e_rel);
                    });
                }
                task(&ctx, 0u, 0u, std::min(total, chunk));
                for (auto& w : workers) w.join();
            }
        } else {
            for (std::size_t t = 0u; t < eff_thr; ++t) scratch_heaps_[t].clear();
        }

        scratch_merge_.clear();
        for (std::size_t t = 0u; t < eff_thr; ++t) {
            scratch_merge_.insert(scratch_merge_.end(), scratch_heaps_[t].begin(), scratch_heaps_[t].end());
        }
        const std::size_t kept = std::min(heap_m, scratch_merge_.size());
        if (scratch_merge_.size() > kept) {
            std::partial_sort(
                scratch_merge_.begin(),
                scratch_merge_.begin() + static_cast<std::ptrdiff_t>(kept),
                scratch_merge_.end(),
                worse_cmp);
        }
        std::size_t out_n = 0u;
        for (std::size_t i = 0u; i < kept; ++i) out_page_ids[out_n++] = scratch_merge_[i].page_id;
        if (pin_sink > 0u) out_page_ids[out_n++] = 0u;
        for (std::size_t i = 0u; i < pin_rec; ++i) {
            const uint32_t pid = static_cast<uint32_t>(n_pages - pin_rec + i);
            if (!(pin_sink > 0u && pid == 0u)) out_page_ids[out_n++] = pid;
        }
        std::sort(out_page_ids, out_page_ids + out_n);
        out_n = static_cast<std::size_t>(std::unique(out_page_ids, out_page_ids + out_n) - out_page_ids);
        return out_n;
    }

    // Zero-heap-alloc parallel Top-P page scan over the compact 136 B/page index.
    // Returns number of unique page IDs written (sorted ascending).
    std::size_t scan_top_pages(
        const MFlashPageIndex& index,
        std::size_t active_pages,
        const float q_vec[kIndexDim],
        std::size_t top_p,
        uint32_t* out_page_ids,
        float* out_min_score = nullptr,
        std::size_t num_threads_override = 0u,
        ParallelDispatchHook hook = ParallelDispatchHook{})
    {
        const std::size_t n_pages = std::min(active_pages, index.num_pages());
        if (n_pages == 0u || top_p == 0u || out_page_ids == nullptr) return 0u;
        const QuantizedQuery128 qq = quantize_query_128(q_vec);
        if (qq.non_finite) return 0u;

        const std::size_t target = std::min(top_p, n_pages);
        const std::size_t pin_sink = (cfg_.pin_sink_page0 && n_pages > 0u) ? 1u : 0u;
        const std::size_t pin_rec = std::min(cfg_.pin_recent_pages, (target > pin_sink) ? (target - pin_sink) : 0u);
        const std::size_t heap_m = (target > pin_sink + pin_rec) ? (target - pin_sink - pin_rec) : 0u;

        const std::size_t req_thr = hook
            ? std::max<std::size_t>(1u, hook.max_threads)
            : ((num_threads_override > 0u) ? num_threads_override : cfg_.scan_threads);
        const std::size_t eff_thr = (n_pages >= 16384u && req_thr > 1u)
            ? std::min<std::size_t>(req_thr, std::max<std::size_t>(1u, n_pages / 4096u))
            : 1u;

        ensure_scratch(eff_thr, std::max<std::size_t>(1u, heap_m));
        const uint8_t* c_base = index.centroids_u8();
        const float* s_base = index.scales();
        const float* r_base = index.radii();
        const float r_alpha = cfg_.radius_alpha;
        const std::size_t scan_begin = pin_sink;
        const std::size_t scan_end = (n_pages > pin_rec) ? (n_pages - pin_rec) : scan_begin;

        auto worse_cmp = [](const PageCandidate& a, const PageCandidate& b) noexcept {
            return (a.score != b.score) ? (a.score > b.score) : (a.page_id < b.page_id);
        };

        auto scan_range = [&](std::size_t tid, std::size_t beg, std::size_t end) noexcept {
            auto& heap = scratch_heaps_[tid];
            heap.clear();
            if (heap_m == 0u || beg >= end) return;
            const float qsc = qq.q_scale;
            const float qn_alpha = r_alpha * qq.q_norm_l2;
            for (std::size_t p = beg; p < end; ++p) {
#if NC_MFLASH_X86
                if (p + 8u < end) {
                    _mm_prefetch(reinterpret_cast<const char*>(c_base + (p + 8u) * kIndexDim), _MM_HINT_T0);
                }
#endif
                const int32_t d_i32 = dot_bias128_u8_i8(c_base + p * kIndexDim, qq);
                const float sc = static_cast<float>(d_i32) * (qsc * s_base[p]) + qn_alpha * r_base[p];
                const PageCandidate cand{sc, static_cast<uint32_t>(p)};
                if (heap.size() < heap_m) {
                    heap.push_back(cand);
                    std::push_heap(heap.begin(), heap.end(), worse_cmp);
                } else if (worse_cmp(cand, heap.front())) {
                    std::pop_heap(heap.begin(), heap.end(), worse_cmp);
                    heap.back() = cand;
                    std::push_heap(heap.begin(), heap.end(), worse_cmp);
                }
            }
        };

        if (heap_m > 0u && scan_end > scan_begin) {
            if (eff_thr == 1u) {
                scan_range(0u, scan_begin, scan_end);
            } else if (hook) {
                struct HookScanCtx {
                    const uint8_t* c_base;
                    const float* s_base;
                    const float* r_base;
                    const QuantizedQuery128* qq;
                    float r_alpha;
                    std::size_t scan_begin;
                    std::size_t heap_m;
                    std::vector<std::vector<PageCandidate>>* heaps;
                };
                HookScanCtx ctx{c_base, s_base, r_base, &qq, r_alpha, scan_begin, heap_m, &scratch_heaps_};
                for (std::size_t t = 0u; t < eff_thr; ++t) scratch_heaps_[t].clear();
                auto task = [](void* raw, std::size_t tid, std::size_t b_rel, std::size_t e_rel) noexcept {
                    auto& c = *static_cast<HookScanCtx*>(raw);
                    if (tid >= c.heaps->size()) return;
                    auto& heap = (*c.heaps)[tid];
                    const std::size_t hm = c.heap_m;
                    const float qsc = c.qq->q_scale;
                    const float qn_alpha = c.r_alpha * c.qq->q_norm_l2;
                    auto wcmp = [](const PageCandidate& a, const PageCandidate& b) noexcept {
                        return (a.score != b.score) ? (a.score > b.score) : (a.page_id < b.page_id);
                    };
                    const std::size_t beg = c.scan_begin + b_rel;
                    const std::size_t end = c.scan_begin + e_rel;
                    for (std::size_t p = beg; p < end; ++p) {
#if NC_MFLASH_X86
                        if (p + 8u < end) {
                            _mm_prefetch(reinterpret_cast<const char*>(c.c_base + (p + 8u) * kIndexDim), _MM_HINT_T0);
                        }
#endif
                        const int32_t d_i32 = dot_bias128_u8_i8(c.c_base + p * kIndexDim, *c.qq);
                        const float sc = static_cast<float>(d_i32) * (qsc * c.s_base[p]) + qn_alpha * c.r_base[p];
                        const PageCandidate cand{sc, static_cast<uint32_t>(p)};
                        if (heap.size() < hm) {
                            heap.push_back(cand);
                            std::push_heap(heap.begin(), heap.end(), wcmp);
                        } else if (wcmp(cand, heap.front())) {
                            std::pop_heap(heap.begin(), heap.end(), wcmp);
                            heap.back() = cand;
                            std::push_heap(heap.begin(), heap.end(), wcmp);
                        }
                    }
                };
                const std::size_t total = scan_end - scan_begin;
                const std::size_t min_chunk = std::max<std::size_t>(256u, (total + eff_thr - 1u) / eff_thr);
                hook.fn(hook.user_ctx, total, min_chunk, task, &ctx);
            } else {
                const std::size_t total = scan_end - scan_begin;
                const std::size_t chunk = (total + eff_thr - 1u) / eff_thr;
                std::vector<std::thread> workers;
                workers.reserve(eff_thr - 1u);
                for (std::size_t t = 1u; t < eff_thr; ++t) {
                    const std::size_t b = scan_begin + t * chunk;
                    const std::size_t e = std::min(scan_end, b + chunk);
                    if (b < e) {
                        workers.emplace_back([&, t, b, e]() {
                            hf::nemochonk::cpu_pin::pin_current_thread_to_vcache_ccd(static_cast<int>(t));
                            scan_range(t, b, e);
                        });
                    } else {
                        scratch_heaps_[t].clear();
                    }
                }
                scan_range(0u, scan_begin, std::min(scan_end, scan_begin + chunk));
                for (auto& w : workers) w.join();
            }
        } else {
            for (std::size_t t = 0u; t < eff_thr; ++t) scratch_heaps_[t].clear();
        }

        scratch_merge_.clear();
        for (std::size_t t = 0u; t < eff_thr; ++t) {
            scratch_merge_.insert(scratch_merge_.end(), scratch_heaps_[t].begin(), scratch_heaps_[t].end());
        }
        const std::size_t kept = std::min(heap_m, scratch_merge_.size());
        if (scratch_merge_.size() > kept) {
            std::partial_sort(
                scratch_merge_.begin(),
                scratch_merge_.begin() + static_cast<std::ptrdiff_t>(kept),
                scratch_merge_.end(),
                worse_cmp);
        }
        std::size_t out_n = 0u;
        float min_sc = std::numeric_limits<float>::infinity();
        for (std::size_t i = 0u; i < kept; ++i) {
            out_page_ids[out_n++] = scratch_merge_[i].page_id;
            if (scratch_merge_[i].score < min_sc) min_sc = scratch_merge_[i].score;
        }
        if (pin_sink > 0u) out_page_ids[out_n++] = 0u;
        for (std::size_t i = 0u; i < pin_rec; ++i) {
            const uint32_t pid = static_cast<uint32_t>(n_pages - pin_rec + i);
            if (!(pin_sink > 0u && pid == 0u)) out_page_ids[out_n++] = pid;
        }
        std::sort(out_page_ids, out_page_ids + out_n);
        out_n = static_cast<std::size_t>(std::unique(out_page_ids, out_page_ids + out_n) - out_page_ids);
        if (out_min_score != nullptr) {
            *out_min_score = (kept > 0u) ? min_sc : -std::numeric_limits<float>::infinity();
        }
        return out_n;
    }

private:
    static LookaheadConfig sanitize(LookaheadConfig c) noexcept {
        c.alpha = std::clamp(c.alpha, 0.0f, 1.0f);
        c.num_layers = std::max<std::size_t>(1u, c.num_layers);
        c.min_p = std::max<std::size_t>(1u, c.min_p);
        c.max_p = std::max(c.min_p, c.max_p);
        c.base_p = std::clamp(c.base_p, c.min_p, c.max_p);
        c.target_hit_rate = std::clamp(c.target_hit_rate, 0.0f, 1.0f);
        c.ema_beta = std::clamp(c.ema_beta, 0.01f, 1.0f);
        c.scan_threads = std::max<std::size_t>(1u, c.scan_threads);
        c.lookahead_depth = std::clamp<std::size_t>(c.lookahead_depth, 1u, 4u);
        return c;
    }

    void ensure_scratch(std::size_t threads, std::size_t max_m) {
        if (scratch_heaps_.size() < threads) scratch_heaps_.resize(threads);
        for (std::size_t t = 0u; t < threads; ++t) {
            if (scratch_heaps_[t].capacity() < max_m) scratch_heaps_[t].reserve(max_m);
        }
        if (scratch_merge_.capacity() < threads * max_m) {
            scratch_merge_.reserve(threads * max_m);
        }
    }

    LookaheadConfig cfg_{};
    std::vector<std::size_t> budget_p_;
    std::vector<float>       hit_rate_ema_;
    std::vector<float>       last_miss_delta_;
    std::vector<float>       prev_queries_;
    std::vector<uint8_t>     has_prev_;
    std::vector<std::vector<PageCandidate>> scratch_heaps_;
    std::vector<PageCandidate>              scratch_merge_;
};

// ============================================================================
// 3. Shared Multi-Request GPU-Ready CLOCK Page Cache (4 KiB-aligned slots)
// ============================================================================

struct PageKey {
    uint32_t req_id   = 0u;
    uint32_t layer_id = 0u;
    uint32_t page_id  = 0u;

    bool operator==(const PageKey& o) const noexcept {
        return req_id == o.req_id && layer_id == o.layer_id && page_id == o.page_id;
    }
};

// Wave-48A: explicit per-slot PageKey constructor preventing cross-slot cache aliasing.
inline constexpr PageKey make_slot_page_key(
    uint32_t slot_id, uint32_t layer_id, uint32_t page_id) noexcept
{
    return PageKey{slot_id, layer_id, page_id};
}

inline uint64_t hash_page_key(const PageKey& k) noexcept {
    const uint64_t a = (static_cast<uint64_t>(k.req_id) << 32) | static_cast<uint64_t>(k.layer_id);
    return detail::splitmix64(a ^ detail::splitmix64(static_cast<uint64_t>(k.page_id) + 0x9E3779B97F4A7C15ULL));
}

// ---- Part 1 (Astra mflashkv plan, ranks 1-3) policy knobs. All default OFF: every existing caller keeps
// byte-identical behaviour until the engine opts in. Resolve once at attach time.
inline bool demand_clock_env_enabled() noexcept {           // NEFON_MFLASHKV_DEMAND_CLOCK (rank 2)
    const char* e = std::getenv("NEFON_MFLASHKV_DEMAND_CLOCK");
    return e != nullptr && e[0] != '\0' && e[0] != '0' && e[0] != 'n' && e[0] != 'N' && e[0] != 'f' && e[0] != 'F';
}
inline bool ddr5_index_only_env_enabled() noexcept {        // NEFON_MFLASHKV_DDR5_INDEX_ONLY (rank 1; pure DDR5, no NVMe)
    const char* e = std::getenv("NEFON_MFLASHKV_DDR5_INDEX_ONLY");
    return e != nullptr && e[0] != '\0' && e[0] != '0' && e[0] != 'n' && e[0] != 'N' && e[0] != 'f' && e[0] != 'F';
}
inline float temporal_boost_env() noexcept {                // NEFON_MFLASHKV_TEMPORAL_BOOST (rank 3; 0 = off)
    const char* e = std::getenv("NEFON_MFLASHKV_TEMPORAL_BOOST");
    if (e == nullptr || e[0] == '\0') return 0.0f;
    char* end = nullptr;
    const double v = std::strtod(e, &end);
    return (end != e && v >= 0.0 && v <= 1.0) ? static_cast<float>(v) : 0.0f;
}

// Rank-3 re-rank of an L-4 candidate list against the previous COMMITTED selection of the same (slot, layer).
// Scan order is score order, so candidate i gets base score (1 - i / n_in); members of the previous committed
// set receive +bonus. Output is the deduplicated top_p set sorted by page id ascending (the consume contract).
// Returns the number of ids written. Pure function; no cache state is touched.
inline std::size_t apply_temporal_boost(
    const uint32_t* ids_in, std::size_t n_in,
    const uint32_t* prev_ids, std::size_t n_prev,
    std::size_t top_p, float bonus, uint32_t* ids_out) noexcept
{
    if (ids_in == nullptr || ids_out == nullptr || n_in == 0u || top_p == 0u) return 0u;
    struct Cand { float score; uint32_t id; };
    std::vector<Cand> cands;
    cands.reserve(n_in);
    std::vector<uint32_t> prev_sorted;
    if (prev_ids != nullptr && n_prev > 0u && bonus > 0.0f) {
        prev_sorted.assign(prev_ids, prev_ids + n_prev);
        std::sort(prev_sorted.begin(), prev_sorted.end());
    }
    const float inv_n = 1.0f / static_cast<float>(n_in);
    std::unordered_set<uint32_t> seen;
    seen.reserve(n_in * 2u);
    for (std::size_t i = 0u; i < n_in; ++i) {
        const uint32_t id = ids_in[i];
        if (id == kInvalidPageId || !seen.insert(id).second) continue;
        float sc = 1.0f - static_cast<float>(i) * inv_n;
        if (!prev_sorted.empty() && std::binary_search(prev_sorted.begin(), prev_sorted.end(), id)) sc += bonus;
        cands.push_back(Cand{sc, id});
    }
    const auto better = [](const Cand& a, const Cand& b) noexcept {
        return (a.score != b.score) ? (a.score > b.score) : (a.id < b.id);
    };
    const std::size_t keep = std::min(top_p, cands.size());
    if (keep < cands.size()) {
        std::nth_element(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(keep), cands.end(), better);
        cands.resize(keep);
    }
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) noexcept { return a.id < b.id; });
    for (std::size_t i = 0u; i < cands.size(); ++i) ids_out[i] = cands[i].id;
    return cands.size();
}

struct ClockCacheStats {
    uint64_t lookups                = 0u;
    uint64_t hits                   = 0u;
    uint64_t misses                 = 0u;
    uint64_t inserts                = 0u;
    uint64_t evictions              = 0u;
    uint64_t pin_skips              = 0u;
    uint64_t all_pinned_failures    = 0u;
    uint64_t reselect_calls         = 0u;
    uint64_t reselect_scored_pages  = 0u;
    uint64_t reselect_rescued_pages = 0u;
    std::size_t resident_pages      = 0u;
    std::size_t pinned_pages        = 0u;
    std::size_t capacity_pages      = 0u;
    // Rank 1: true demand vs prediction and blocking-time counters (appended; legacy fields above unchanged).
    uint64_t demand_hits            = 0u;  // real-query pages actually served from the cache (or oracle-resident)
    uint64_t demand_misses          = 0u;  // real-query top-P places the cache could not serve
    uint64_t pred_hits              = 0u;  // L-4 probe keys already resident at issue
    uint64_t pred_misses            = 0u;  // L-4 probe keys absent at issue (fetch job or index-only skip)
    uint64_t ddr5_index_only_skips  = 0u;  // redundant 16x240 B page repacks skipped by index-only admission
    uint64_t io_block_us_sum        = 0u;  // inference-thread us actually blocked in wait_batch (measured)
    uint64_t io_batches             = 0u;  // wait_batch calls (no-pending waits count with 0 us)

    // ---- W57 (additive). Every field is bookkeeping only; the cache behaves exactly as before while the
    // new modes are off. L1 splits each probe miss, L3/L2/L6/L8 expose their opt-in state. ----
    uint64_t first_touch_misses     = 0u;  // probe misses for a page key never admitted before (bounded filter)
    uint64_t evicted_reprobe_misses = 0u;  // probe misses for a page key admitted before and evicted since
    std::size_t io_capacity_pages   = 0u;  // L3: compact index-only (slabless) entries configured; 0 = legacy
    std::size_t io_resident_pages   = 0u;  // L3: slabless entries currently resident
    uint64_t io_inserts             = 0u;
    uint64_t io_evictions           = 0u;
    uint64_t prewarm_admits         = 0u;  // L2: pages admitted by prewarm_anchor_pages()
    uint64_t ghost_hits             = 0u;  // L6: admissions promoted by the ghost ring / frequency sketch
    uint64_t floor_skips            = 0u;  // L8: eviction candidates skipped by the per-(slot, layer) floor

    double hit_rate() const noexcept {
        return (lookups == 0u) ? 0.0 : (static_cast<double>(hits) / static_cast<double>(lookups));
    }
    double demand_hit_rate() const noexcept {
        const double d = static_cast<double>(demand_hits) + static_cast<double>(demand_misses);
        return (d > 0.0) ? static_cast<double>(demand_hits) / d : 0.0;
    }
    // L-4 probe outcome only: predicted pages already resident / pages probed (the engine's logged hit_rate).
    double probe_hit_rate() const noexcept {
        const double p = static_cast<double>(pred_hits) + static_cast<double>(pred_misses);
        return (p > 0.0) ? static_cast<double>(pred_hits) / p : 0.0;
    }
    // Shares of the classified probe misses; the two add up to 1 whenever at least one miss was classified.
    double first_touch_miss_rate() const noexcept {
        const double m = static_cast<double>(first_touch_misses) + static_cast<double>(evicted_reprobe_misses);
        return (m > 0.0) ? static_cast<double>(first_touch_misses) / m : 0.0;
    }
    double evicted_reprobe_rate() const noexcept {
        const double m = static_cast<double>(first_touch_misses) + static_cast<double>(evicted_reprobe_misses);
        return (m > 0.0) ? static_cast<double>(evicted_reprobe_misses) / m : 0.0;
    }
};

class MFlashClockPageCache {
public:
    explicit MFlashClockPageCache(std::size_t capacity_pages = 16384u)
        : capacity_(std::max<std::size_t>(1u, capacity_pages)),
          table_cap_(detail::next_pow2(capacity_ * 2u)),
          table_mask_(table_cap_ - 1u)
    {
        const std::size_t slab_bytes = capacity_ * kPageBytes;
        void* raw = ::operator new(slab_bytes, std::align_val_t{kPageBytes});
        std::memset(raw, 0, slab_bytes);
        pages_ = static_cast<MFlashKvPage4K*>(raw);

        slots_.resize(capacity_);
        table_.assign(table_cap_, HashEntry{});
        free_slots_.reserve(capacity_);
        for (std::size_t i = capacity_; i > 0u; --i) {
            free_slots_.push_back(static_cast<uint32_t>(i - 1u));
        }
        ever_seen_rebuild_unlocked(capacity_);   // W57 L1 bookkeeping; no effect on admission or eviction
    }

    ~MFlashClockPageCache() noexcept {
        if (pages_ != nullptr) {
            ::operator delete(static_cast<void*>(pages_), std::align_val_t{kPageBytes});
            pages_ = nullptr;
        }
    }

    MFlashClockPageCache(const MFlashClockPageCache&) = delete;
    MFlashClockPageCache& operator=(const MFlashClockPageCache&) = delete;

    std::size_t capacity_pages() const noexcept { return capacity_; }
    std::size_t pool_bytes() const noexcept     { return capacity_ * kPageBytes; }

    // Payload page of a slab slot. W57 L3: slabless (index-only) slots own no page and yield nullptr.
    MFlashKvPage4K*       page_ptr(uint32_t slot) noexcept       { return (slot >= capacity_) ? nullptr : pages_ + slot; }
    const MFlashKvPage4K* page_ptr(uint32_t slot) const noexcept { return (slot >= capacity_) ? nullptr : pages_ + slot; }

    uint32_t lookup_and_pin(const PageKey& key, bool pin = false) noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        ++lookups_;
        const std::size_t idx = hash_find_unlocked(key);
        if (idx == kInvalidTableIdx) {
            ++misses_;
            if (ever_seen_lookup(key)) ++evicted_reprobe_misses_; else ++first_touch_misses_;   // W57 L1
            return kInvalidSlot;
        }
        const uint32_t slot = table_[idx].slot;
        SlotMeta& sm = slots_[slot];
        if (pin || !demand_weighted_) sm.ref = 1u;   // demand mode: only a pinning (real) consumer confirms
        if (pin) {
            if (demand_weighted_) { confirm_page_unlocked(sm); commit_retrieval_unlocked(); }
            if (sm.pin_count == 0u) ++pinned_pages_;
            ++sm.pin_count;
        }
        ++hits_;
        if (ghost_enabled_) freq_bump_unlocked(hash_page_key(key));   // W57 L6: re-reference signal
        return slot;
    }

    // Reserve (or hit) a 4 KiB-aligned slot for async I/O write directly into cache memory.
    // Returns kInvalidSlot only if cache is full and every resident slot is pinned.
    // Reserve (or hit) a 4 KiB-aligned slot for async I/O write directly into cache memory.
    // Returns kInvalidSlot only if cache is full and every resident slot is pinned.
    // Legacy contract (unchanged): a miss returns the slot with *out_hit=false and the caller queues the
    // page repack I/O into page_ptr(slot). pred_hits/pred_misses count the L-4 probe outcome (rank 1).
    uint32_t reserve_slot(
        const PageKey& key,
        bool pin,
        bool* out_hit = nullptr,
        bool* out_evicted = nullptr,
        PageKey* out_evicted_key = nullptr) noexcept
    {
        bool needs_fetch = false;
        return reserve_impl(key, pin, out_hit, out_evicted, out_evicted_key, /*index_only=*/false, &needs_fetch,
                            /*allow_slabless=*/false);
    }

    // Rank 1 (DDR5 index-only, pure DDR5 with no NVMe tier and no other page-payload consumer): reserve the key
    // WITHOUT a 16x240 B page repack. Every admission here is payload-less (`index_only`), is scored by the
    // reselect paths from the MFlashPageIndex centroid only and is skipped by the header-fallback paths
    // (explicit invalid fallback, never a stale-header read). `*out_needs_fetch` is false for every return of
    // this call, so the caller must not queue a page read for it. Pins and generation barriers are unchanged.
    uint32_t reserve_index_only(
        const PageKey& key,
        bool pin,
        bool* out_hit = nullptr,
        bool* out_needs_fetch = nullptr) noexcept
    {
        bool needs_fetch = false;
        const uint32_t slot = reserve_impl(key, pin, out_hit, nullptr, nullptr, /*index_only=*/true, &needs_fetch,
                                           /*allow_slabless=*/true);
        if (out_needs_fetch != nullptr) *out_needs_fetch = (slot != kInvalidSlot) && needs_fetch;
        return slot;
    }

    // Engine probe-loop helper. Legacy (no slabless region): exactly reserve_slot(). With a slabless region
    // configured and the cache in DDR5 index-only mode the probe is payload-less by contract, so it is issued as
    // reserve_index_only() and lands in the compact region instead of displacing payload slab pages.
    uint32_t reserve_probe(const PageKey& key, bool pin, bool* out_hit = nullptr) noexcept {
        if (io_capacity_ > 0u && ddr5_index_only_) return reserve_index_only(key, pin, out_hit, nullptr);
        return reserve_slot(key, pin, out_hit, nullptr, nullptr);
    }

    // Rank 1: oracle-style demand accounting for shadow/sampled rows. Every real-query top-P page that is resident
    // counts a demand hit and is confirmed (ref=1, lfu++); every absent one counts a demand miss. Each call is one
    // committed retrieval for the lfu half-life.
    std::size_t record_demand_outcome(
        uint32_t req_id, uint32_t layer_id, const uint32_t* page_ids, std::size_t n) noexcept
    {
        if (page_ids == nullptr || n == 0u) return 0u;
        std::lock_guard<std::mutex> lk(mtx_);
        std::size_t hits = 0u;
        for (std::size_t i = 0u; i < n; ++i) {
            const std::size_t idx = hash_find_unlocked(PageKey{req_id, layer_id, page_ids[i]});
            if (idx == kInvalidTableIdx) continue;
            SlotMeta& sm = slots_[table_[idx].slot];
            ++hits;                                                    // resident (payload or index-only) = servable
            if (demand_weighted_) confirm_page_unlocked(sm);
        }
        demand_hits_ += static_cast<uint64_t>(hits);
        demand_misses_ += static_cast<uint64_t>(n - hits);
        if (demand_weighted_) commit_retrieval_unlocked();
        return hits;
    }

    // Rank 2: demand-weighted CLOCK (opt-in). Speculative probes are admitted cold (ref=0, lfu=0); only a confirmed
    // consumer (`reselect_in_cache_relu_4head` output, `record_demand_outcome` or a pinning lookup) sets ref=1 and
    // bumps the saturating lfu byte, halved every 64 committed retrievals. pin_count stays in-flight ownership only.
    void set_demand_weighted(bool on) noexcept { demand_weighted_ = on; }
    bool demand_weighted() const noexcept { return demand_weighted_; }

    // Rank 1: cache-wide DDR5 index-only mode. While on, plain reserve_slot misses are payload-less admissions and
    // the issue loop must skip its fetch push (`if (!hit && !cache.ddr5_index_only())`).
    void set_ddr5_index_only(bool on) noexcept { ddr5_index_only_ = on; }
    bool ddr5_index_only() const noexcept { return ddr5_index_only_; }

    // ---- W57 opt-in upgrades. With every option at its default the cache is byte-identical to before. ----

    // L3: compact index-only (slabless) entries configured; 0 = legacy, where every admission takes a 4 KiB slab page.
    std::size_t index_only_capacity_pages() const noexcept { return io_capacity_; }
    std::size_t slot_total() const noexcept { return capacity_ + io_capacity_; }
    // Host bytes of the slabless region (SlotMeta + hash entry + ever-seen fingerprint per entry). Never VRAM.
    std::size_t index_only_pool_bytes() const noexcept {
        if (io_capacity_ == 0u) return 0u;
        return io_capacity_ * sizeof(SlotMeta) + table_cap_ * sizeof(HashEntry)
             + ever_seen_.size() * sizeof(uint32_t);
    }

    // L3: size the slabless index-only region. Payload-less admissions (reserve_index_only, prewarm, warm seed)
    // stop consuming pages_ and can no longer displace payload pages. Call once, right after construction,
    // while the cache is empty. Returns false when the cache is not empty or the allocation failed.
    bool configure_index_only_capacity(std::size_t max_index_entries) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (max_index_entries == io_capacity_) return true;
        if (resident_pages_ != 0u) return false;
        const std::size_t n = std::min<std::size_t>(max_index_entries, (std::size_t{1u} << 24));
        try {
            slots_.resize(capacity_ + n);
            io_free_.clear();
            io_free_.reserve(n);
            for (std::size_t i = n; i > 0u; --i) io_free_.push_back(static_cast<uint32_t>(capacity_ + i - 1u));
            // The cache is empty, so the table is rebuilt rather than rehashed. Load factor stays <= 0.75.
            table_cap_ = (n == 0u) ? detail::next_pow2(capacity_ * 2u)
                                   : detail::next_pow2((capacity_ + n) * 3u / 2u + 1u);
            table_mask_ = table_cap_ - 1u;
            table_.assign(table_cap_, HashEntry{});
            ever_seen_rebuild_unlocked(capacity_ + n);
            io_capacity_ = n;
            io_clock_hand_ = 0u;
            io_resident_ = 0u;
            if (ghost_enabled_) freq_alloc_unlocked();
            return true;
        } catch (const std::bad_alloc&) {
            return false;
        }
    }

    // L8: per-(slot, layer) soft floor. During eviction sweeps a resident page of a group that is already at or
    // below the floor is skipped, so one hot layer cannot flush the other seven. The floor is soft: when a whole
    // sweep finds nothing else, eviction proceeds anyway and never fails because of it. 0 = off.
    void set_min_pages_per_layer(std::size_t min_pages) {
        std::lock_guard<std::mutex> lk(mtx_);
        min_pages_per_layer_ = min_pages;
        rl_counts_rebuild_unlocked();
    }
    std::size_t min_pages_per_layer() const noexcept { return min_pages_per_layer_; }

    // L6: ghost FIFO + frequency admission. ghost_entries == 0 => off (legacy: every speculative probe is admitted
    // cold). Otherwise evicted keys enter a bounded fingerprint ring with a doorkeeper count, every re-reference
    // bumps a 4-bit Count-Min sketch, and a page that re-arrives with history is admitted warm (ref=1, lfu=1).
    bool configure_ghost_admission(std::size_t ghost_entries) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (ghost_entries == 0u) {
            ghost_enabled_ = false;
            ghost_ring_.clear(); ghost_ring_.shrink_to_fit();
            ghost_cnt_.clear(); ghost_cnt_.shrink_to_fit();
            freq_.clear(); freq_.shrink_to_fit();
            ghost_mask_ = 0u;
            return true;
        }
        try {
            const std::size_t n = detail::next_pow2(std::min<std::size_t>(std::max<std::size_t>(ghost_entries, 64u),
                                                                          (std::size_t{1u} << 20)));
            ghost_ring_.assign(n, 0u);
            ghost_cnt_.assign(n * kGhostCountMult, 0u);
            ghost_mask_ = n - 1u;
            ghost_cnt_mask_ = n * kGhostCountMult - 1u;
            ghost_pos_ = 0u;
            ghost_size_ = 0u;
            freq_alloc_unlocked();
            ghost_enabled_ = true;
            return true;
        } catch (const std::bad_alloc&) {
            ghost_enabled_ = false;
            return false;
        }
    }
    bool ghost_admission_enabled() const noexcept { return ghost_enabled_; }

private:
    struct SlotMeta;
    uint32_t reserve_impl(
        const PageKey& key,
        bool pin,
        bool* out_hit,
        bool* out_evicted,
        PageKey* out_evicted_key,
        bool index_only,
        bool* out_needs_fetch,
        bool allow_slabless) noexcept
    {
        std::lock_guard<std::mutex> lk(mtx_);
        return reserve_core_unlocked(key, pin, out_hit, out_evicted, out_evicted_key, index_only,
                                     out_needs_fetch, allow_slabless);
    }

    // Core of every reserve/probe admission. Caller holds mtx_. W57: a payload-less request (index_only) may be
    // admitted into the slabless region, a probe miss is classified (L1) and a page with re-reference history is
    // admitted warm (L6). With those options off every statement below is the legacy path.
    uint32_t reserve_core_unlocked(
        const PageKey& key,
        bool pin,
        bool* out_hit,
        bool* out_evicted,
        PageKey* out_evicted_key,
        bool index_only,
        bool* out_needs_fetch,
        bool allow_slabless) noexcept
    {
        ++lookups_;
        const std::size_t found = hash_find_unlocked(key);
        if (found != kInvalidTableIdx) {
            uint32_t slot = table_[found].slot;
            // A payload-mode caller hitting a payload-less entry must repack it: report a miss for I/O purposes.
            const bool payload_upgrade = (slots_[slot].index_only != 0u) && !index_only;
            bool migrated_evicted = false;
            if (payload_upgrade && slot >= capacity_) {
                // W57 L3: the entry is slabless; a payload caller needs a slab page before it can repack.
                slot = migrate_to_slab_unlocked(slot, &migrated_evicted);
                if (slot == kInvalidSlot) {          // slab full and every page pinned: entry left untouched
                    ++all_pinned_failures_;
                    if (out_hit) *out_hit = false;
                    if (out_evicted) *out_evicted = false;
                    if (out_needs_fetch) *out_needs_fetch = false;
                    return kInvalidSlot;
                }
            }
            SlotMeta& sm = slots_[slot];
            if (payload_upgrade) sm.index_only = 0u;
            if (!demand_weighted_) sm.ref = 1u;
            if (pin) {
                if (sm.pin_count == 0u) ++pinned_pages_;
                ++sm.pin_count;
            }
            ++hits_;
            ++pred_hits_;
            if (ghost_enabled_) freq_bump_unlocked(hash_page_key(key));   // W57 L6: re-reference signal
            if (out_hit) *out_hit = !payload_upgrade;
            if (out_evicted) *out_evicted = migrated_evicted;
            if (out_needs_fetch) *out_needs_fetch = payload_upgrade;
            return slot;
        }

        ++misses_;
        ++pred_misses_;
        if (out_hit) *out_hit = false;
        if (out_needs_fetch) *out_needs_fetch = !index_only;
        if (ever_seen_lookup(key)) ++evicted_reprobe_misses_; else ++first_touch_misses_;   // W57 L1

        uint32_t slot = kInvalidSlot;
        bool evicted = false;
        if (allow_slabless && index_only && io_capacity_ > 0u) {
            // W57 L3: payload-less admission never touches the 4 KiB slab.
            if (!io_free_.empty()) {
                slot = io_free_.back();
                io_free_.pop_back();
            } else {
                slot = io_clock_evict_unlocked();   // churn among payload-less entries is not a slab eviction
            }
        }
        if (slot == kInvalidSlot) {
            if (!free_slots_.empty()) {
                slot = free_slots_.back();
                free_slots_.pop_back();
            } else {
                slot = clock_evict_unlocked(out_evicted_key);
                if (slot == kInvalidSlot) {
                    --pred_misses_;
                    if (out_needs_fetch) *out_needs_fetch = false;
                    ++all_pinned_failures_;
                    if (out_evicted) *out_evicted = false;
                    return kInvalidSlot;
                }
                evicted = true;
            }
        }

        const bool slabless = slot >= capacity_;
        SlotMeta& sm = slots_[slot];
        sm.key = key;
        sm.valid = 1u;
        sm.ref = demand_weighted_ ? 0u : 1u;   // demand mode: speculative admission is cold
        sm.lfu = 0u;
        sm.index_only = (index_only || slabless) ? 1u : 0u;
        sm.pin_count = pin ? 1u : 0u;
        if (pin) ++pinned_pages_;
        if (ghost_enabled_ && ghost_is_warm_unlocked(key)) {   // W57 L6: re-arriving page with history
            sm.ref = 1u;
            sm.lfu = 1u;
            ++ghost_hits_;
        }
        rl_list_insert_unlocked(slot);
        hash_insert_unlocked(key, hash_page_key(key), slot);
        ++resident_pages_;
        ++inserts_;
        if (slabless) {
            ++io_resident_;
            ++io_inserts_;
        }
        if (index_only) ++ddr5_index_only_skips_;   // one redundant 16x240 B repack job not issued
        ever_seen_insert(key);
        if (out_evicted) *out_evicted = evicted;
        return slot;
    }

    void confirm_page_unlocked(SlotMeta& sm) noexcept {
        sm.ref = 1u;
        if (sm.lfu != 255u) ++sm.lfu;
        if (ghost_enabled_) freq_bump_unlocked(hash_page_key(sm.key));   // W57 L6
    }
    void commit_retrieval_unlocked() noexcept {
        if ((++commits_ & 63u) == 0u) {           // half-life: 64 committed retrievals (one per consume call)
            for (auto& s : slots_) s.lfu >>= 1;
        }
    }

public:

    uint32_t insert_or_update(
        const PageKey& key,
        const MFlashKvPage4K& page,
        bool pin = false,
        bool* out_evicted = nullptr) noexcept
    {
        bool hit = false;
        const uint32_t slot = reserve_slot(key, pin, &hit, out_evicted, nullptr);
        if (slot != kInvalidSlot && !hit) {
            std::memcpy(pages_ + slot, &page, kPageBytes);
        } else if (slot != kInvalidSlot && hit) {
            std::memcpy(pages_ + slot, &page, kPageBytes);
        }
        return slot;
    }

    void unpin(uint32_t slot) noexcept {
        if (slot >= slots_.size()) return;
        std::lock_guard<std::mutex> lk(mtx_);
        SlotMeta& sm = slots_[slot];
        if (sm.valid && sm.pin_count > 0u) {
            --sm.pin_count;
            if (sm.pin_count == 0u) --pinned_pages_;
        }
    }

    void unpin_batch(const uint32_t* slots, std::size_t n) noexcept {
        if (slots == nullptr || n == 0u) return;
        std::lock_guard<std::mutex> lk(mtx_);
        for (std::size_t i = 0u; i < n; ++i) {
            const uint32_t s = slots[i];
            if (s >= slots_.size()) continue;
            SlotMeta& sm = slots_[s];
            if (sm.valid && sm.pin_count > 0u) {
                --sm.pin_count;
                if (sm.pin_count == 0u) --pinned_pages_;
            }
        }
    }

    std::size_t evict_request(uint32_t req_id) noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        std::vector<uint64_t> rl_keys_to_erase;
        std::size_t removed = 0u;
        for (const auto& kv : rl_heads_) {
            if (static_cast<uint32_t>(kv.first >> 32) == req_id) {
                rl_keys_to_erase.push_back(kv.first);
            }
        }
        for (uint64_t rl_k : rl_keys_to_erase) {
            uint32_t slot = rl_heads_[rl_k];
            while (slot != kInvalidSlot) {
                const uint32_t next = slots_[slot].rl_next;
                SlotMeta& sm = slots_[slot];
                if (sm.pin_count > 0u) {
                    --pinned_pages_;
                    sm.pin_count = 0u;
                }
                hash_erase_unlocked(sm.key);
                sm.valid = 0u;
                sm.ref = 0u;
                sm.lfu = 0u;
                sm.index_only = 0u;
                sm.rl_prev = kInvalidSlot;
                sm.rl_next = kInvalidSlot;
                if (slot >= capacity_) {          // W57 L3: return slabless entries to their own free list
                    io_free_.push_back(slot);
                    --io_resident_;
                    ++io_evictions_;
                } else {
                    free_slots_.push_back(slot);
                }
                --resident_pages_;
                ++removed;
                slot = next;
            }
            rl_heads_.erase(rl_k);
        }
        if (min_pages_per_layer_ > 0u) rl_counts_rebuild_unlocked();   // W57 L8
        temporal_clear_unlocked(req_id, kAllLayers);   // reset/rollback never inherits committed selections
        return removed;
    }

    std::size_t reselect_in_cache_relu_4head(
        uint32_t req_id,
        uint32_t layer_id,
        const float q4_real[4u * kIndexDim],
        const float w4_real[4u],
        const MFlashPageIndex* index_opt,
        std::size_t top_p,
        uint32_t* out_page_ids,
        uint32_t* out_slots_opt = nullptr,
        float radius_alpha = 0.10f,
        const uint32_t* prefetched_sorted_opt = nullptr,
        std::size_t n_prefetched = 0u,
        std::size_t* out_rescued_opt = nullptr,
        std::size_t active_pages = std::numeric_limits<std::size_t>::max())
    {
        if (q4_real == nullptr || w4_real == nullptr || top_p == 0u || out_page_ids == nullptr) return 0u;
        std::array<QuantizedQuery128, 4u> qq{};
        for (std::size_t h = 0u; h < 4u; ++h) {
            qq[h] = quantize_query_128(q4_real + h * kIndexDim);
            if (qq[h].non_finite || !std::isfinite(w4_real[h])) return 0u;
        }
        const float r_alpha = std::clamp(radius_alpha, 0.0f, 1.0f);
        struct ReselCand {
            float    score;
            uint32_t page_id;
            uint32_t slot;
        };
        auto worse_cmp = [](const ReselCand& a, const ReselCand& b) noexcept {
            return (a.score != b.score) ? (a.score > b.score) : (a.page_id < b.page_id);
        };
        std::vector<ReselCand> heap;
        heap.reserve(top_p);
        std::size_t scored = 0u;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            ++reselect_calls_;
            const auto it = rl_heads_.find(make_rl_key(req_id, layer_id));
            if (it == rl_heads_.end()) return 0u;
            uint32_t slot = it->second;
            while (slot != kInvalidSlot) {
                const SlotMeta& sm = slots_[slot];
                const uint32_t pid = sm.key.page_id;
                // Capacity is not validity. A shorter sequence or a verify rollback
                // can leave high-scoring tail pages that would displace live top-P.
                if (pid >= active_pages) {
                    slot = sm.rl_next;
                    continue;
                }
                float sc = 0.0f;
                if (index_opt != nullptr && pid < index_opt->num_pages()) {
                    const uint8_t* c_ptr = index_opt->centroids_u8() + static_cast<std::size_t>(pid) * kIndexDim;
                    const float p_sc = index_opt->scales()[pid];
                    const float p_rad = index_opt->radii()[pid];
                    for (std::size_t h = 0u; h < 4u; ++h) {
                        const int32_t d_i32 = dot_bias128_u8_i8(c_ptr, qq[h]);
                        const float mu_dot = static_cast<float>(d_i32) * (qq[h].q_scale * p_sc);
                        const float rad_term = r_alpha * qq[h].q_norm_l2 * p_rad;
                        const float wh = w4_real[h];
                        sc += (wh >= 0.0f) ? (wh * std::max(0.0f, mu_dot + rad_term))
                                           : (wh * std::max(0.0f, mu_dot - rad_term));
                    }
                } else {
                    if (sm.index_only != 0u) {          // payload-less entry: explicit invalid fallback, never a
                        slot = sm.rl_next;               // stale-header read
                        continue;
                    }
                    const MFlashPageHeader& hdr = pages_[slot].header;
                    for (std::size_t h = 0u; h < 4u; ++h) {
                        const int32_t d_i32 = dot_i8_128(hdr.centroid, qq[h]);
                        const float mu_dot = static_cast<float>(d_i32) * (qq[h].q_scale * hdr.centroid_scale);
                        const float rad_term = r_alpha * qq[h].q_norm_l2 * hdr.centroid_radius;
                        const float wh = w4_real[h];
                        sc += (wh >= 0.0f) ? (wh * std::max(0.0f, mu_dot + rad_term))
                                           : (wh * std::max(0.0f, mu_dot - rad_term));
                    }
                }
                ++scored;
                const ReselCand cand{sc, pid, slot};
                if (heap.size() < top_p) {
                    heap.push_back(cand);
                    std::push_heap(heap.begin(), heap.end(), worse_cmp);
                } else if (worse_cmp(cand, heap.front())) {
                    std::pop_heap(heap.begin(), heap.end(), worse_cmp);
                    heap.back() = cand;
                    std::push_heap(heap.begin(), heap.end(), worse_cmp);
                }
                slot = sm.rl_next;
            }
            reselect_scored_pages_ += static_cast<uint64_t>(scored);
        }
        std::sort(heap.begin(), heap.end(), worse_cmp);
        std::size_t rescued = 0u;
        for (std::size_t i = 0u; i < heap.size(); ++i) {
            out_page_ids[i] = heap[i].page_id;
            if (out_slots_opt != nullptr) out_slots_opt[i] = heap[i].slot;
            if (prefetched_sorted_opt != nullptr &&
                !std::binary_search(prefetched_sorted_opt, prefetched_sorted_opt + n_prefetched, heap[i].page_id)) {
                ++rescued;
            }
        }
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (prefetched_sorted_opt != nullptr) reselect_rescued_pages_ += static_cast<uint64_t>(rescued);
            // Rank 1/2: the real query just consumed these resident pages. Count served vs unserved top-P places
            // (unserved = min(top_p, active_pages) - served, never below zero) and confirm them for the CLOCK.
            const std::size_t wanted = std::min(top_p, active_pages);
            const std::size_t unserved = (wanted > heap.size()) ? (wanted - heap.size()) : 0u;
            demand_hits_ += static_cast<uint64_t>(heap.size());
            demand_misses_ += static_cast<uint64_t>(unserved);
            if (demand_weighted_) {
                for (const ReselCand& c : heap) confirm_page_unlocked(slots_[c.slot]);
                commit_retrieval_unlocked();
            }
        }
        if (out_rescued_opt != nullptr) *out_rescued_opt = rescued;
        return heap.size();
    }

    // In-VRAM Reselect: at Layer L, rescores ONLY this (req_id, layer_id)'s resident
    // pages in the CLOCK cache using the TRUE query q_real (0 extra DDR5/NVMe reads!).
    // If index_opt == nullptr, scores directly from the cached page's embedded header centroid.
    std::size_t reselect_in_cache(
        uint32_t req_id,
        uint32_t layer_id,
        const float q_real[kIndexDim],
        const MFlashPageIndex* index_opt,
        std::size_t top_p,
        uint32_t* out_page_ids,
        uint32_t* out_slots_opt = nullptr,
        float radius_alpha = 0.0f,
        const uint32_t* prefetched_sorted_opt = nullptr,
        std::size_t n_prefetched = 0u,
        std::size_t* out_rescued_opt = nullptr)
    {
        if (q_real == nullptr || top_p == 0u || out_page_ids == nullptr) return 0u;
        const QuantizedQuery128 qq = quantize_query_128(q_real);
        if (qq.non_finite) return 0u;

        struct ReselCand {
            float    score;
            uint32_t page_id;
            uint32_t slot;
        };
        auto worse_cmp = [](const ReselCand& a, const ReselCand& b) noexcept {
            return (a.score != b.score) ? (a.score > b.score) : (a.page_id < b.page_id);
        };

        std::vector<ReselCand> heap;
        heap.reserve(top_p);
        std::size_t scored = 0u;

        {
            std::lock_guard<std::mutex> lk(mtx_);
            ++reselect_calls_;
            const auto it = rl_heads_.find(make_rl_key(req_id, layer_id));
            if (it == rl_heads_.end()) return 0u;
            uint32_t slot = it->second;
            const float qsc = qq.q_scale;
            const float qn_alpha = radius_alpha * qq.q_norm_l2;
            while (slot != kInvalidSlot) {
                const SlotMeta& sm = slots_[slot];
                const uint32_t pid = sm.key.page_id;
                float sc = 0.0f;
                if (index_opt != nullptr && pid < index_opt->num_pages()) {
                    sc = index_opt->score_page(pid, qq, radius_alpha);
                } else {
                    if (sm.index_only != 0u) {          // payload-less entry: explicit invalid fallback
                        slot = sm.rl_next;
                        continue;
                    }
                    const MFlashPageHeader& hdr = pages_[slot].header;
                    const int32_t d_i32 = dot_i8_128(hdr.centroid, qq);
                    sc = static_cast<float>(d_i32) * (qsc * hdr.centroid_scale) + qn_alpha * hdr.centroid_radius;
                }
                ++scored;
                const ReselCand cand{sc, pid, slot};
                if (heap.size() < top_p) {
                    heap.push_back(cand);
                    std::push_heap(heap.begin(), heap.end(), worse_cmp);
                } else if (worse_cmp(cand, heap.front())) {
                    std::pop_heap(heap.begin(), heap.end(), worse_cmp);
                    heap.back() = cand;
                    std::push_heap(heap.begin(), heap.end(), worse_cmp);
                }
                slot = sm.rl_next;
            }
            reselect_scored_pages_ += static_cast<uint64_t>(scored);
        }

        std::sort(heap.begin(), heap.end(), worse_cmp);
        std::size_t rescued = 0u;
        for (std::size_t i = 0u; i < heap.size(); ++i) {
            out_page_ids[i] = heap[i].page_id;
            if (out_slots_opt != nullptr) out_slots_opt[i] = heap[i].slot;
            if (prefetched_sorted_opt != nullptr) {
                if (!std::binary_search(
                        prefetched_sorted_opt, prefetched_sorted_opt + n_prefetched, heap[i].page_id)) {
                    ++rescued;
                }
            }
        }
        if (prefetched_sorted_opt != nullptr) {
            std::lock_guard<std::mutex> lk(mtx_);
            reselect_rescued_pages_ += static_cast<uint64_t>(rescued);
        }
        if (out_rescued_opt != nullptr) *out_rescued_opt = rescued;
        return heap.size();
    }

    ClockCacheStats stats() const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        ClockCacheStats s{};
        s.lookups = lookups_;
        s.hits = hits_;
        s.misses = misses_;
        s.inserts = inserts_;
        s.evictions = evictions_;
        s.pin_skips = pin_skips_;
        s.all_pinned_failures = all_pinned_failures_;
        s.reselect_calls = reselect_calls_;
        s.reselect_scored_pages = reselect_scored_pages_;
        s.reselect_rescued_pages = reselect_rescued_pages_;
        s.resident_pages = resident_pages_;
        s.pinned_pages = pinned_pages_;
        s.capacity_pages = capacity_;
        s.demand_hits = demand_hits_;
        s.demand_misses = demand_misses_;
        s.pred_hits = pred_hits_;
        s.pred_misses = pred_misses_;
        s.ddr5_index_only_skips = ddr5_index_only_skips_;
        // io_block_us_sum / io_batches are measured by AsyncPrefetchQueue::wait_batch; copy them in here when the
        // caller owns the queue (see MFlashKvRuntime::stats()), or read AsyncQueueStats directly.
        s.io_block_us_sum = io_block_us_sum_ext_;
        s.io_batches = io_batches_ext_;
        // ---- W57 ----
        s.first_touch_misses = first_touch_misses_;
        s.evicted_reprobe_misses = evicted_reprobe_misses_;
        s.io_capacity_pages = io_capacity_;
        s.io_resident_pages = io_resident_;
        s.io_inserts = io_inserts_;
        s.io_evictions = io_evictions_;
        s.prewarm_admits = prewarm_admits_;
        s.ghost_hits = ghost_hits_;
        s.floor_skips = floor_skips_;
        return s;
    }

    // Rank 1: publish the queue's measured blocking totals so a single stats() call carries all seven counters.
    void set_io_block_totals(uint64_t io_block_us_sum, uint64_t io_batches) noexcept {
        io_block_us_sum_ext_ = io_block_us_sum;
        io_batches_ext_ = io_batches;
    }

    // ---- Rank 3: temporal persistence -------------------------------------------------------------
    // Per-(slot, layer) previous-COMMITTED top-P page set: kTemporalPrevMax uint32 ids (512 B per (slot, layer),
    // 4 KiB per slot at 8 layers). Only committed selections enter it; speculative probes and rejected drafts
    // never do. Cleared on reset (evict_request), rollback/truncation and rearm via temporal_clear().
    static constexpr std::size_t kTemporalPrevMax = 128u;
    static constexpr uint32_t kAllLayers = 0xFFFFFFFFu;

    bool temporal_configure(uint32_t max_req_slots, uint32_t max_layers) {
        const uint32_t layers = std::max(1u, max_layers);
        const uint32_t slots = std::max(1u, max_req_slots);
        const std::size_t n = static_cast<std::size_t>(slots) * static_cast<std::size_t>(layers);
        std::lock_guard<std::mutex> lk(mtx_);
        if (!temporal_ids_.empty()) return temporal_layers_ == layers && temporal_slots_ == slots;   // configured
        temporal_layers_ = layers;
        temporal_slots_ = slots;
        temporal_ids_.assign(n * kTemporalPrevMax, 0u);
        temporal_n_.assign(n, 0u);
        return true;
    }

    void temporal_clear(uint32_t req_id, uint32_t layer_id = kAllLayers) noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        temporal_clear_unlocked(req_id, layer_id);
    }

    // Record the COMMITTED selection of one retrieval. Dedups, caps at kTemporalPrevMax, returns the stored count.
    std::size_t temporal_record_committed(
        uint32_t req_id, uint32_t layer_id, const uint32_t* page_ids, std::size_t n) noexcept {
        if (page_ids == nullptr || n == 0u) return 0u;
        std::lock_guard<std::mutex> lk(mtx_);
        if (temporal_ids_.empty() || req_id >= temporal_slots_ || layer_id >= temporal_layers_) return 0u;
        uint32_t* dst = temporal_ids_.data() +
            (static_cast<std::size_t>(req_id) * temporal_layers_ + layer_id) * kTemporalPrevMax;
        // W57 L7: with a window > 1 the outgoing set moves into the history ring before it is overwritten.
        if (temporal_window_ > 1u) {
            temporal_push_history_unlocked(static_cast<std::size_t>(req_id) * temporal_layers_ + layer_id, dst);
        }
        std::size_t out = 0u;
        for (std::size_t i = 0u; i < n && out < kTemporalPrevMax; ++i) {
            const uint32_t id = page_ids[i];
            if (id == kInvalidPageId) continue;
            if (std::find(dst, dst + out, id) != dst + out) continue;
            dst[out++] = id;
        }
        temporal_n_[static_cast<std::size_t>(req_id) * temporal_layers_ + layer_id] = static_cast<uint8_t>(out);
        return out;
    }

    // Previous committed set of (req_id, layer_id). Returns the count; out_ids points into cache storage and is
    // valid until the next mutating call (copy it if you keep it).
    std::size_t temporal_prev(uint32_t req_id, uint32_t layer_id, const uint32_t*& out_ids) const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        out_ids = nullptr;
        if (temporal_ids_.empty() || req_id >= temporal_slots_ || layer_id >= temporal_layers_) return 0u;
        const std::size_t base = (static_cast<std::size_t>(req_id) * temporal_layers_ + layer_id) * kTemporalPrevMax;
        out_ids = temporal_ids_.data() + base;
        return temporal_n_[static_cast<std::size_t>(req_id) * temporal_layers_ + layer_id];
    }

    // ---- W57 L7: multi-step temporal window (opt-in). window_n in [1, kTemporalWindowMax]; 1 is the legacy
    // single previous-COMMITTED set above. The last window_n committed sets of each (slot, layer) are kept so a
    // multi-turn boost can promote every page that was committed recently, not only the newest selection.
    static constexpr uint32_t kTemporalWindowMax = 4u;

    bool temporal_configure(uint32_t max_req_slots, uint32_t max_layers, uint32_t window_n) {
        const uint32_t layers = std::max(1u, max_layers);
        const uint32_t slots = std::max(1u, max_req_slots);
        const uint32_t win = std::clamp(window_n, 1u, kTemporalWindowMax);
        std::lock_guard<std::mutex> lk(mtx_);
        if (!temporal_ids_.empty() && (temporal_layers_ != layers || temporal_slots_ != slots)) return false;
        const std::size_t n = static_cast<std::size_t>(slots) * static_cast<std::size_t>(layers);
        if (temporal_ids_.empty()) {
            temporal_layers_ = layers;
            temporal_slots_ = slots;
            temporal_ids_.assign(n * kTemporalPrevMax, 0u);
            temporal_n_.assign(n, 0u);
        }
        const std::size_t sets = static_cast<std::size_t>(win - 1u);
        temporal_hist_ids_.assign(n * sets * kTemporalPrevMax, 0u);
        temporal_hist_n_.assign(n * sets, 0u);
        temporal_hist_head_.assign(n, 0u);
        temporal_window_ = win;
        return true;
    }

    uint32_t temporal_window() const noexcept { return temporal_window_; }

    // Union of the last `temporal_window()` committed sets of (req_id, layer_id), newest first, deduplicated.
    // Writes at most `cap` ids. Returns the number written. Host memory only.
    std::size_t temporal_window_union(
        uint32_t req_id, uint32_t layer_id, uint32_t* out_ids, std::size_t cap) const noexcept {
        if (out_ids == nullptr || cap == 0u) return 0u;
        std::lock_guard<std::mutex> lk(mtx_);
        if (temporal_ids_.empty() || req_id >= temporal_slots_ || layer_id >= temporal_layers_) return 0u;
        const std::size_t idx = static_cast<std::size_t>(req_id) * temporal_layers_ + layer_id;
        uint32_t seen[1024];                       // kTemporalWindowMax * kTemporalPrevMax = 512 ids max
        std::fill(seen, seen + 1024u, kInvalidPageId);
        std::size_t out = 0u;
        const auto add = [&](const uint32_t* ids, std::size_t n) noexcept {
            for (std::size_t i = 0u; i < n; ++i) {
                const uint32_t id = ids[i];
                if (id == kInvalidPageId) continue;
                std::size_t p = (id * 2654435761u) & 1023u;
                for (;;) {
                    if (seen[p] == id) break;
                    if (seen[p] == kInvalidPageId) {
                        seen[p] = id;
                        if (out < cap) out_ids[out++] = id;
                        break;
                    }
                    p = (p + 1u) & 1023u;
                }
            }
        };
        add(temporal_ids_.data() + idx * kTemporalPrevMax, temporal_n_[idx]);
        if (temporal_window_ > 1u) {
            const std::size_t sets = static_cast<std::size_t>(temporal_window_ - 1u);
            const std::size_t cell = idx * sets;
            for (std::size_t h = 0u; h < sets; ++h) {
                const std::size_t most_recent_first = (temporal_hist_head_[idx] + sets - 1u - h) % sets;
                add(temporal_hist_ids_.data() + (cell + most_recent_first) * kTemporalPrevMax,
                    temporal_hist_n_[cell + most_recent_first]);
            }
        }
        return out;
    }

    // Targeted warm seed after a cold reset/restore: map COMMITTED token ids of the last causal row to pages
    // (tok/16), dedup, reject partial pages (< 16 selected tokens), rank by token count desc then page id asc,
    // cap at top_p, admit them speculatively as payload-less (index-only) entries with ref=0 and no I/O job, and
    // install them as the slot/layer's previous committed set. Returns the number of pages seeded.
    std::size_t seed_from_committed_tokens(
        uint32_t req_id,
        uint32_t layer_id,
        const int32_t* committed_tokens,
        std::size_t n_tokens,
        std::size_t top_p,
        uint32_t* out_seeded_ids = nullptr) noexcept
    {
        if (committed_tokens == nullptr || n_tokens == 0u || top_p == 0u) return 0u;
        struct Seed { uint32_t count; uint32_t page; };
        std::vector<uint32_t> pages;
        pages.reserve(n_tokens);
        for (std::size_t i = 0u; i < n_tokens; ++i) {
            const int64_t t = static_cast<int64_t>(committed_tokens[i]);
            if (t < 0) continue;
            pages.push_back(static_cast<uint32_t>(t) / static_cast<uint32_t>(kTokensPerPage));
        }
        std::sort(pages.begin(), pages.end());
        std::vector<Seed> seeds;
        for (std::size_t i = 0u; i < pages.size();) {
            std::size_t j = i + 1u;
            while (j < pages.size() && pages[j] == pages[i]) ++j;
            seeds.push_back(Seed{static_cast<uint32_t>(j - i), pages[i]});
            i = j;
        }
        std::vector<uint32_t> ids;
        ids.reserve(std::min(top_p, seeds.size()));
        std::sort(seeds.begin(), seeds.end(), [](const Seed& a, const Seed& b) noexcept {
            return (a.count != b.count) ? (a.count > b.count) : (a.page < b.page);
        });
        for (const Seed& s : seeds) {
            if (s.count < static_cast<uint32_t>(kTokensPerPage)) continue;   // partial page: reject
            if (ids.size() >= top_p) break;
            ids.push_back(s.page);
        }
        if (ids.empty()) return 0u;
        for (const uint32_t pg : ids) {
            bool needs_fetch = false;
            (void)reserve_impl(PageKey{req_id, layer_id, pg}, /*pin=*/false, nullptr, nullptr, nullptr,
                               /*index_only=*/true, &needs_fetch, /*allow_slabless=*/true);
        }
        (void)temporal_record_committed(req_id, layer_id, ids.data(), ids.size());
        if (out_seeded_ids != nullptr) {
            for (std::size_t i = 0u; i < ids.size(); ++i) out_seeded_ids[i] = ids[i];
        }
        return ids.size();
    }

    // ---- W57 L2: build-time anchor pre-warm (payload-less) ------------------------------------------
    // Admits for (slot_id, layer_idx): page 0 (sink), the newest `recent_pages` pages and the top-`top_energy_k`
    // pages by centroid L2 norm (scale * ||centroid||) among the newest `energy_window` pages of `index`
    // (0 = whole index). Slabless region off: at most capacity/8 slab pages are taken, and only from the free
    // list while the slab is at least half free, so a prewarm never evicts a payload page. Slabless region on:
    // anchors go to the compact region (which may churn its own payload-less entries) and pages_ is untouched.
    // Probe statistics (lookups / hits / misses) are deliberately left alone. Returns pages newly admitted;
    // *out_already (optional) receives candidates that were already resident.
    static constexpr uint32_t kPrewarmRecentMax = 1024u;
    static constexpr uint32_t kPrewarmEnergyMax = 2048u;

    std::size_t prewarm_anchor_pages(
        uint32_t slot_id,
        uint32_t layer_idx,
        const MFlashPageIndex& index,
        uint32_t recent_pages,
        uint32_t top_energy_k,
        uint32_t energy_window = 2048u,
        std::size_t* out_already = nullptr) noexcept
    {
        return prewarm_active_anchor_pages(slot_id, layer_idx, index, index.num_pages(),
                                           recent_pages, top_energy_k, energy_window, out_already,
                                           /*evict_compact=*/true);
    }

    // After spill/rebuild, allocated centroid slots can extend beyond the built prefix.
    // Only the active prefix is causal. A speculative prewarm uses free entries and preserves demand residents.
    std::size_t prewarm_active_anchor_pages(
        uint32_t slot_id,
        uint32_t layer_idx,
        const MFlashPageIndex& index,
        std::size_t active_pages,
        uint32_t recent_pages,
        uint32_t top_energy_k,
        uint32_t energy_window = 2048u,
        std::size_t* out_already = nullptr,
        bool evict_compact = false) noexcept
    {
        if (out_already != nullptr) *out_already = 0u;
        const std::size_t n = std::min(active_pages, index.num_pages());
        if (n == 0u) return 0u;
        uint32_t want[1u + kPrewarmRecentMax + kPrewarmEnergyMax];
        std::size_t n_want = 0u;
        want[n_want++] = 0u;                                                   // sink page
        const std::size_t rec = std::min<std::size_t>(std::min<std::size_t>(recent_pages, kPrewarmRecentMax), n);
        for (std::size_t p = n - rec; p < n; ++p) want[n_want++] = static_cast<uint32_t>(p);
        const std::size_t k = std::min<std::size_t>(top_energy_k, kPrewarmEnergyMax);
        if (k > 0u) {
            const std::size_t win = (energy_window == 0u) ? n : std::min<std::size_t>(energy_window, n);
            struct EnergyPage { float energy; uint32_t page; };
            EnergyPage heap[kPrewarmEnergyMax];
            std::size_t h = 0u;
            const auto lower_energy = [](const EnergyPage& a, const EnergyPage& b) noexcept {
                // min-heap: the root is the least valuable page (lowest energy; larger page id on ties)
                return (a.energy != b.energy) ? (a.energy > b.energy) : (a.page < b.page);
            };
            for (std::size_t p = n - win; p < n; ++p) {
                const uint8_t* c = index.centroids_u8() + p * kIndexDim;
                int32_t sq = 0;
                for (std::size_t d = 0u; d < kIndexDim; ++d) {
                    const int32_t v = static_cast<int32_t>(c[d]) - 128;
                    sq += v * v;
                }
                const EnergyPage ep{index.scales()[p] * std::sqrt(static_cast<float>(sq)), static_cast<uint32_t>(p)};
                if (h < k) {
                    heap[h++] = ep;
                    std::push_heap(heap, heap + h, lower_energy);
                } else if (lower_energy(ep, heap[0])) {                        // ep has more energy than the root
                    std::pop_heap(heap, heap + h, lower_energy);
                    heap[h - 1u] = ep;
                    std::push_heap(heap, heap + h, lower_energy);
                }
            }
            for (std::size_t i = 0u; i < h; ++i) want[n_want++] = heap[i].page;
        }
        std::sort(want, want + n_want);
        n_want = static_cast<std::size_t>(std::unique(want, want + n_want) - want);

        std::lock_guard<std::mutex> lk(mtx_);
        const bool slabless = io_capacity_ > 0u;
        std::size_t admitted = 0u, already = 0u;
        const std::size_t cap = slabless ? n_want : std::min(n_want, std::max<std::size_t>(1u, capacity_ / 8u));
        for (std::size_t i = 0u; i < cap; ++i) {
            bool is_new = false;
            const PageKey key{slot_id, layer_idx, want[i]};
            const uint32_t slot = admit_payloadless_unlocked(key, /*allow_slab=*/!slabless, &is_new, evict_compact);
            if (slot == kInvalidSlot) break;          // legacy: slab no longer half free -> stop, never evict
            if (is_new) ++admitted; else ++already;
        }
        if (out_already != nullptr) *out_already = already;
        return admitted;
    }

private:
    static constexpr std::size_t kInvalidTableIdx = std::numeric_limits<std::size_t>::max();

    struct HashEntry {
        PageKey  key{};
        uint64_t hash     = 0u;
        uint32_t slot     = kInvalidSlot;
        uint8_t  occupied = 0u;
    };

    struct SlotMeta {
        PageKey  key{};
        uint32_t pin_count = 0u;
        uint32_t rl_prev   = kInvalidSlot;
        uint32_t rl_next   = kInvalidSlot;
        uint8_t  valid     = 0u;
        uint8_t  ref       = 0u;
        uint8_t  lfu       = 0u;    // rank 2: saturating confirmed-use count (demand-weighted CLOCK only)
        uint8_t  index_only = 0u;   // rank 1: payload-less admission; scored from MFlashPageIndex, never from header
    };

    static uint64_t make_rl_key(uint32_t req_id, uint32_t layer_id) noexcept {
        return (static_cast<uint64_t>(req_id) << 32) | static_cast<uint64_t>(layer_id);
    }

    std::size_t hash_find_unlocked(const PageKey& key) const noexcept {
        const uint64_t h = hash_page_key(key);
        std::size_t idx = static_cast<std::size_t>(h) & table_mask_;
        for (;;) {
            const HashEntry& e = table_[idx];
            if (!e.occupied) return kInvalidTableIdx;
            if (e.hash == h && e.key == key) return idx;
            idx = (idx + 1u) & table_mask_;
        }
    }

    void hash_insert_unlocked(const PageKey& key, uint64_t h, uint32_t slot) noexcept {
        std::size_t idx = static_cast<std::size_t>(h) & table_mask_;
        while (table_[idx].occupied) {
            idx = (idx + 1u) & table_mask_;
        }
        table_[idx] = HashEntry{key, h, slot, 1u};
    }

    // Tombstone-free Knuth backward-shift deletion.
    void hash_erase_unlocked(const PageKey& key) noexcept {
        std::size_t i = hash_find_unlocked(key);
        if (i == kInvalidTableIdx) return;
        std::size_t j = (i + 1u) & table_mask_;
        while (table_[j].occupied) {
            const std::size_t home = static_cast<std::size_t>(table_[j].hash) & table_mask_;
            const bool should_move = (i < j) ? (home <= i || home > j) : (home <= i && home > j);
            if (should_move) {
                table_[i] = table_[j];
                i = j;
            }
            j = (j + 1u) & table_mask_;
        }
        table_[i].occupied = 0u;
        table_[i].slot = kInvalidSlot;
    }

    void rl_list_insert_unlocked(uint32_t slot) noexcept {
        const uint64_t rlk = make_rl_key(slots_[slot].key.req_id, slots_[slot].key.layer_id);
        if (min_pages_per_layer_ > 0u) ++rl_counts_[rlk];   // W57 L8
        slots_[slot].rl_prev = kInvalidSlot;
        const auto it = rl_heads_.find(rlk);
        if (it == rl_heads_.end()) {
            slots_[slot].rl_next = kInvalidSlot;
            rl_heads_[rlk] = slot;
        } else {
            const uint32_t old_head = it->second;
            slots_[slot].rl_next = old_head;
            if (old_head != kInvalidSlot) slots_[old_head].rl_prev = slot;
            it->second = slot;
        }
    }

    void rl_list_remove_unlocked(uint32_t slot) noexcept {
        const uint64_t rlk = make_rl_key(slots_[slot].key.req_id, slots_[slot].key.layer_id);
        const uint32_t prev = slots_[slot].rl_prev;
        const uint32_t next = slots_[slot].rl_next;
        if (prev != kInvalidSlot) {
            slots_[prev].rl_next = next;
        } else {
            const auto it = rl_heads_.find(rlk);
            if (it != rl_heads_.end()) {
                if (next == kInvalidSlot) rl_heads_.erase(it);
                else it->second = next;
            }
        }
        if (next != kInvalidSlot) slots_[next].rl_prev = prev;
        if (min_pages_per_layer_ > 0u) {                    // W57 L8
            const auto cit = rl_counts_.find(rlk);
            if (cit != rl_counts_.end() && --cit->second == 0u) rl_counts_.erase(cit);
        }
        slots_[slot].rl_prev = kInvalidSlot;
        slots_[slot].rl_next = kInvalidSlot;
    }

    // W57 L8: true when the page's (slot, layer) group is already at or below the soft floor. No-op when off.
    bool floor_protected_unlocked(const SlotMeta& sm) const noexcept {
        if (min_pages_per_layer_ == 0u) return false;
        const auto it = rl_counts_.find(make_rl_key(sm.key.req_id, sm.key.layer_id));
        return it != rl_counts_.end() && static_cast<std::size_t>(it->second) <= min_pages_per_layer_;
    }

    void rl_counts_rebuild_unlocked() {
        rl_counts_.clear();
        if (min_pages_per_layer_ == 0u) return;
        for (const SlotMeta& sm : slots_) {
            if (sm.valid) ++rl_counts_[make_rl_key(sm.key.req_id, sm.key.layer_id)];
        }
    }

    uint32_t clock_evict_unlocked(PageKey* out_evicted_key) noexcept {
        // Two full sweeps cover ref=1 -> ref=0 -> evict; fail closed if all pinned.
        // Demand-weighted mode additionally skips confirmed pages while lfu > 0 (extra second-chance passes);
        // lfu decays globally every 64 committed retrievals, so protection is bounded in time, and a final
        // unpinned fallback makes eviction terminate in O(capacity) even if every page were protected.
        const std::size_t max_steps = capacity_ * 2u;
        for (std::size_t step = 0u; step < max_steps; ++step) {
            const uint32_t slot = static_cast<uint32_t>(clock_hand_);
            clock_hand_ = (clock_hand_ + 1u) % capacity_;
            SlotMeta& sm = slots_[slot];
            if (!sm.valid) continue;
            if (sm.pin_count > 0u) {
                ++pin_skips_;
                continue;
            }
            if (floor_protected_unlocked(sm)) {   // W57 L8; soft: the final pass below ignores the floor
                ++floor_skips_;
                continue;
            }
            if (demand_weighted_ && sm.lfu > 0u) continue;
            if (sm.ref != 0u) {
                sm.ref = 0u;
                continue;
            }
            return evict_slot_unlocked(slot, out_evicted_key);
        }
        if (demand_weighted_ || min_pages_per_layer_ > 0u) {
            for (std::size_t step = 0u; step < capacity_; ++step) {
                const uint32_t slot = static_cast<uint32_t>(clock_hand_);
                clock_hand_ = (clock_hand_ + 1u) % capacity_;
                SlotMeta& sm = slots_[slot];
                if (sm.valid && sm.pin_count == 0u) return evict_slot_unlocked(slot, out_evicted_key);
            }
        }
        return kInvalidSlot;
    }

    // W57 L3: CLOCK sweep over the compact index-only region [capacity_, capacity_ + io_capacity_). Same
    // second-chance rules as clock_evict_unlocked; pinned entries are never taken and the L8 floor is soft.
    // The hand persists between calls and each sweep is bounded, so a full protected region costs O(65536)
    // per call at worst instead of O(io_capacity_); the caller then falls back to the slab path.
    uint32_t io_clock_evict_unlocked() noexcept {
        const std::size_t cap = io_capacity_;
        const std::size_t sweep = std::min<std::size_t>(cap * 2u, std::size_t{1u} << 16);
        for (std::size_t step = 0u; step < sweep; ++step) {
            const uint32_t slot = static_cast<uint32_t>(capacity_ + io_clock_hand_);
            io_clock_hand_ = (io_clock_hand_ + 1u) % cap;
            SlotMeta& sm = slots_[slot];
            if (!sm.valid) continue;
            if (sm.pin_count > 0u) {
                ++pin_skips_;
                continue;
            }
            if (floor_protected_unlocked(sm)) {
                ++floor_skips_;
                continue;
            }
            if (demand_weighted_ && sm.lfu > 0u) continue;
            if (sm.ref != 0u) {
                sm.ref = 0u;
                continue;
            }
            return evict_slot_unlocked(slot, nullptr);
        }
        const std::size_t last = std::min<std::size_t>(cap, std::size_t{1u} << 15);
        for (std::size_t step = 0u; step < last; ++step) {   // floor / lfu never block an eviction for good
            const uint32_t slot = static_cast<uint32_t>(capacity_ + io_clock_hand_);
            io_clock_hand_ = (io_clock_hand_ + 1u) % cap;
            SlotMeta& sm = slots_[slot];
            if (sm.valid && sm.pin_count == 0u) return evict_slot_unlocked(slot, nullptr);
        }
        return kInvalidSlot;
    }

    // W57 L3: move a slabless (payload-less) entry to a fresh slab slot so a payload caller can repack it.
    // Returns the new slab slot, or kInvalidSlot when the slab is full and every page is pinned (entry unchanged).
    uint32_t migrate_to_slab_unlocked(uint32_t io_slot, bool* out_evicted) noexcept {
        uint32_t slot = kInvalidSlot;
        bool evicted = false;
        if (!free_slots_.empty()) {
            slot = free_slots_.back();
            free_slots_.pop_back();
        } else {
            slot = clock_evict_unlocked(nullptr);
            if (slot == kInvalidSlot) return kInvalidSlot;
            evicted = true;
        }
        SlotMeta& src = slots_[io_slot];
        SlotMeta& dst = slots_[slot];
        dst = src;
        rl_list_remove_unlocked(io_slot);
        rl_list_insert_unlocked(slot);
        hash_erase_unlocked(dst.key);
        hash_insert_unlocked(dst.key, hash_page_key(dst.key), slot);
        src.valid = 0u;
        src.pin_count = 0u;
        src.ref = 0u;
        src.lfu = 0u;
        src.index_only = 0u;
        io_free_.push_back(io_slot);
        --io_resident_;
        if (out_evicted != nullptr) *out_evicted = evicted;
        return slot;
    }

    // W57 L2: payload-less admission for prewarm_anchor_pages. Caller holds mtx_. Probe statistics are not
    // touched. allow_slab: without a slabless region take a free slab page, but only while the slab is at
    // least half free (a prewarm never evicts).
    uint32_t admit_payloadless_unlocked(
        const PageKey& key, bool allow_slab, bool* out_new, bool evict_compact) noexcept {
        const std::size_t found = hash_find_unlocked(key);
        if (found != kInvalidTableIdx) {
            if (out_new != nullptr) *out_new = false;
            return table_[found].slot;
        }
        uint32_t slot = kInvalidSlot;
        if (io_capacity_ > 0u) {
            if (!io_free_.empty()) {
                slot = io_free_.back();
                io_free_.pop_back();
            } else if (evict_compact) {
                slot = io_clock_evict_unlocked();
            }
        } else if (allow_slab && !free_slots_.empty() && free_slots_.size() * 2u > capacity_) {
            slot = free_slots_.back();
            free_slots_.pop_back();
        }
        if (slot == kInvalidSlot) {
            if (out_new != nullptr) *out_new = false;
            return kInvalidSlot;
        }
        const bool slabless = slot >= capacity_;
        SlotMeta& sm = slots_[slot];
        sm.key = key;
        sm.valid = 1u;
        sm.ref = demand_weighted_ ? 0u : 1u;
        sm.lfu = 0u;
        sm.index_only = 1u;
        sm.pin_count = 0u;
        rl_list_insert_unlocked(slot);
        hash_insert_unlocked(key, hash_page_key(key), slot);
        ++resident_pages_;
        ++inserts_;
        ++prewarm_admits_;
        if (slabless) {
            ++io_resident_;
            ++io_inserts_;
        }
        ever_seen_insert(key);
        if (out_new != nullptr) *out_new = true;
        return slot;
    }

    // ---- W57 L1: bounded ever-seen fingerprint filter. Bookkeeping only: nothing here feeds a policy. ----
    static constexpr std::size_t kEverSeenWays = 4u;

    void ever_seen_rebuild_unlocked(std::size_t total_slots) {
        const std::size_t want = std::min<std::size_t>(
            std::max<std::size_t>(total_slots * 8u, std::size_t{1u} << 18), std::size_t{1u} << 22);
        const std::size_t cap = detail::next_pow2(want);
        ever_seen_.assign(cap, 0u);                 // 0 = empty
        ever_seen_sets_ = cap / kEverSeenWays;
        ever_seen_set_mask_ = ever_seen_sets_ - 1u;
        ever_seen_victim_ = 0u;
    }
    static uint32_t key_fingerprint(uint64_t h) noexcept { return static_cast<uint32_t>(h >> 32) | 1u; }
    bool ever_seen_lookup(const PageKey& key) const noexcept {
        const uint64_t h = hash_page_key(key);
        const uint32_t fp = key_fingerprint(h);
        const std::size_t base = (static_cast<std::size_t>(h) & ever_seen_set_mask_) * kEverSeenWays;
        for (std::size_t w = 0u; w < kEverSeenWays; ++w) {
            if (ever_seen_[base + w] == fp) return true;
        }
        return false;
    }
    void ever_seen_insert(const PageKey& key) noexcept {
        const uint64_t h = hash_page_key(key);
        const uint32_t fp = key_fingerprint(h);
        const std::size_t base = (static_cast<std::size_t>(h) & ever_seen_set_mask_) * kEverSeenWays;
        for (std::size_t w = 0u; w < kEverSeenWays; ++w) {
            if (ever_seen_[base + w] == fp) return;
        }
        ever_seen_[base + (ever_seen_victim_++ & (kEverSeenWays - 1u))] = fp;   // lossy: one way is replaced
    }

    // ---- W57 L6: ghost FIFO + doorkeeper count + 4-bit Count-Min frequency sketch (opt-in) ----
    static constexpr uint8_t kFreqMax = 15u;
    static constexpr uint8_t kGhostWarmFreq = 2u;      // re-referenced at least twice => admitted warm
    static constexpr std::size_t kGhostCountMult = 64u;  // doorkeeper table = 64x ring => ~1.6 % false warm

    void freq_alloc_unlocked() {
        const std::size_t total = capacity_ + io_capacity_;
        const std::size_t n = detail::next_pow2(std::max<std::size_t>(total, std::size_t{1u} << 9));
        freq_.assign(n, 0u);                          // two 4-bit counters per byte => 2n counters
        freq_mask_ = n * 2u - 1u;
        freq_bumps_ = 0u;
    }
    static uint8_t freq_read(const std::vector<uint8_t>& t, std::size_t i) noexcept {
        const uint8_t b = t[i >> 1];
        return static_cast<uint8_t>((i & 1u) ? (b >> 4) : (b & 0x0Fu));
    }
    static void freq_bump_cell(std::vector<uint8_t>& t, std::size_t i) noexcept {
        uint8_t& b = t[i >> 1];
        const uint8_t c = freq_read(t, i);
        if (c >= kFreqMax) return;
        const uint8_t nc = static_cast<uint8_t>(c + 1u);
        b = static_cast<uint8_t>((i & 1u) ? static_cast<uint8_t>((b & 0x0Fu) | (nc << 4))
                                         : static_cast<uint8_t>((b & 0xF0u) | nc));
    }
    void freq_bump_unlocked(uint64_t h) noexcept {
        freq_bump_cell(freq_, static_cast<std::size_t>(h) & freq_mask_);
        freq_bump_cell(freq_, static_cast<std::size_t>(h >> 19) & freq_mask_);
        if (++freq_bumps_ > freq_mask_) {             // aging: halve every table-pass worth of bumps
            freq_bumps_ = 0u;
            for (uint8_t& b : freq_) {
                b = static_cast<uint8_t>(((b & 0x0Fu) >> 1) | ((((b >> 4) & 0x0Fu) >> 1) << 4));
            }
        }
    }
    uint8_t freq_estimate_unlocked(uint64_t h) const noexcept {
        const uint8_t a = freq_read(freq_, static_cast<std::size_t>(h) & freq_mask_);
        const uint8_t b = freq_read(freq_, static_cast<std::size_t>(h >> 19) & freq_mask_);
        return static_cast<uint8_t>(std::min(a, b));
    }
    void ghost_push_unlocked(const PageKey& key) noexcept {
        const uint32_t fp = key_fingerprint(hash_page_key(key));
        const std::size_t ring_n = ghost_mask_ + 1u;
        if (ghost_size_ == ring_n) {                  // ring full: the oldest fingerprint leaves
            uint8_t& old = ghost_cnt_[(ghost_ring_[ghost_pos_] * 2654435761u) & ghost_cnt_mask_];
            if (old > 0u) --old;
        }
        ghost_ring_[ghost_pos_] = fp;
        ghost_pos_ = (ghost_pos_ + 1u) & ghost_mask_;
        if (ghost_size_ < ring_n) ++ghost_size_;
        uint8_t& cnt = ghost_cnt_[(fp * 2654435761u) & ghost_cnt_mask_];
        if (cnt != 255u) ++cnt;
    }
    bool ghost_is_warm_unlocked(const PageKey& key) const noexcept {
        if (ghost_size_ == 0u) return false;
        const uint64_t h = hash_page_key(key);
        return ghost_cnt_[(key_fingerprint(h) * 2654435761u) & ghost_cnt_mask_] > 0u
            || freq_estimate_unlocked(h) >= kGhostWarmFreq;
    }

    // W57 L7: the outgoing committed set moves into the history ring of (slot, layer) `idx`. Caller holds mtx_.
    void temporal_push_history_unlocked(std::size_t idx, const uint32_t* cur_dst) noexcept {
        const uint32_t sets = temporal_window_ - 1u;
        const uint32_t h = temporal_hist_head_[idx];
        const uint8_t cur_n = temporal_n_[idx];
        std::copy(cur_dst, cur_dst + cur_n, temporal_hist_ids_.data() + (idx * sets + h) * kTemporalPrevMax);
        temporal_hist_n_[idx * sets + h] = cur_n;
        temporal_hist_head_[idx] = static_cast<uint8_t>((h + 1u) % sets);
    }

    uint32_t evict_slot_unlocked(uint32_t slot, PageKey* out_evicted_key) noexcept {
        SlotMeta& sm = slots_[slot];
        const bool slabless = slot >= capacity_;
        if (out_evicted_key != nullptr) *out_evicted_key = sm.key;
        if (ghost_enabled_) ghost_push_unlocked(sm.key);   // W57 L6
        rl_list_remove_unlocked(slot);
        hash_erase_unlocked(sm.key);
        sm.valid = 0u;
        sm.lfu = 0u;
        sm.index_only = 0u;
        --resident_pages_;
        ++evictions_;
        if (slabless) {
            --io_resident_;
            ++io_evictions_;
        }
        return slot;
    }

    void temporal_clear_unlocked(uint32_t req_id, uint32_t layer_id) noexcept {
        if (temporal_ids_.empty() || req_id >= temporal_slots_) return;
        const std::size_t base = static_cast<std::size_t>(req_id) * temporal_layers_;
        if (temporal_window_ > 1u) {                // W57 L7: the history of the same (slot, layer) goes too
            const std::size_t sets = temporal_window_ - 1u;
            std::size_t from = 0u, count = 0u;
            if (layer_id == kAllLayers) count = temporal_layers_;
            else if (layer_id < temporal_layers_) { from = layer_id; count = 1u; }
            if (count > 0u) {
                std::fill(temporal_hist_n_.begin() + static_cast<std::ptrdiff_t>((base + from) * sets),
                          temporal_hist_n_.begin() + static_cast<std::ptrdiff_t>((base + from + count) * sets), 0u);
            }
        }
        if (layer_id == kAllLayers) {
            std::fill(temporal_n_.begin() + static_cast<std::ptrdiff_t>(base),
                      temporal_n_.begin() + static_cast<std::ptrdiff_t>(base + temporal_layers_), 0u);
            return;
        }
        if (layer_id < temporal_layers_) temporal_n_[base + layer_id] = 0u;
    }

    std::size_t                       capacity_ = 0u;
    std::size_t                       table_cap_ = 0u;
    std::size_t                       table_mask_ = 0u;
    MFlashKvPage4K*                   pages_ = nullptr;
    mutable std::mutex                mtx_;
    std::vector<SlotMeta>             slots_;
    std::vector<HashEntry>            table_;
    std::vector<uint32_t>             free_slots_;
    std::unordered_map<uint64_t, uint32_t> rl_heads_;
    std::size_t                       clock_hand_ = 0u;
    std::size_t                       resident_pages_ = 0u;
    std::size_t                       pinned_pages_ = 0u;
    uint64_t                          lookups_ = 0u;
    uint64_t                          hits_ = 0u;
    uint64_t                          misses_ = 0u;
    uint64_t                          inserts_ = 0u;
    uint64_t                          evictions_ = 0u;
    uint64_t                          pin_skips_ = 0u;
    uint64_t                          all_pinned_failures_ = 0u;
    uint64_t                          reselect_calls_ = 0u;
    uint64_t                          reselect_scored_pages_ = 0u;
    uint64_t                          reselect_rescued_pages_ = 0u;
    // ---- Part 1 (ranks 1-3) state; zero effect while the opt-in policies are off ----
    bool                              demand_weighted_ = false;
    bool                              ddr5_index_only_ = false;
    uint64_t                          commits_ = 0u;              // committed retrievals (lfu half-life clock)
    uint64_t                          demand_hits_ = 0u;
    uint64_t                          demand_misses_ = 0u;
    uint64_t                          pred_hits_ = 0u;
    uint64_t                          pred_misses_ = 0u;
    uint64_t                          ddr5_index_only_skips_ = 0u;
    uint64_t                          io_block_us_sum_ext_ = 0u;   // published from AsyncPrefetchQueue
    uint64_t                          io_batches_ext_ = 0u;
    std::vector<uint32_t>             temporal_ids_;              // [slot][layer][kTemporalPrevMax]
    std::vector<uint8_t>              temporal_n_;                // [slot][layer]
    uint32_t                          temporal_slots_ = 0u;
    uint32_t                          temporal_layers_ = 0u;
    // ---- W57 state. Everything below is inert at its default, so the legacy paths are byte-identical. ----
    // L1: ever-seen fingerprint filter (bookkeeping only) and the probe-miss split it feeds.
    std::vector<uint32_t>             ever_seen_;                  // 4-way sets, 0 = empty
    std::size_t                       ever_seen_sets_ = 0u;
    std::size_t                       ever_seen_set_mask_ = 0u;
    uint32_t                          ever_seen_victim_ = 0u;
    uint64_t                          first_touch_misses_ = 0u;
    uint64_t                          evicted_reprobe_misses_ = 0u;
    // L3: slabless index-only region; its slots are ids in [capacity_, capacity_ + io_capacity_) of slots_.
    std::size_t                       io_capacity_ = 0u;
    std::size_t                       io_resident_ = 0u;
    std::size_t                       io_clock_hand_ = 0u;
    std::vector<uint32_t>             io_free_;
    uint64_t                          io_inserts_ = 0u;
    uint64_t                          io_evictions_ = 0u;
    uint64_t                          prewarm_admits_ = 0u;         // L2
    // L6: ghost ring + doorkeeper counts + 4-bit Count-Min sketch.
    bool                              ghost_enabled_ = false;
    std::vector<uint32_t>             ghost_ring_;
    std::vector<uint8_t>              ghost_cnt_;
    std::size_t                       ghost_mask_ = 0u;            // ring size - 1
    std::size_t                       ghost_cnt_mask_ = 0u;        // doorkeeper table size - 1
    std::size_t                       ghost_pos_ = 0u;
    std::size_t                       ghost_size_ = 0u;
    std::vector<uint8_t>              freq_;
    std::size_t                       freq_mask_ = 0u;
    std::size_t                       freq_bumps_ = 0u;
    uint64_t                          ghost_hits_ = 0u;
    // L8: per-(slot, layer) soft floor; counts are maintained only while a floor is set.
    std::size_t                       min_pages_per_layer_ = 0u;
    std::unordered_map<uint64_t, uint32_t> rl_counts_;
    uint64_t                          floor_skips_ = 0u;
    // L7: window_n - 1 older committed sets per (slot, layer); empty while temporal_window_ == 1.
    uint32_t                          temporal_window_ = 1u;
    std::vector<uint32_t>             temporal_hist_ids_;
    std::vector<uint8_t>              temporal_hist_n_;
    std::vector<uint8_t>              temporal_hist_head_;
};

// ============================================================================
// 4. Storage Tiers (DDR5 THP + Real NVMe File pread/pwrite) & AsyncPrefetchQueue
// ============================================================================

class Ddr5Tier {
public:
    Ddr5Tier() = default;
    ~Ddr5Tier() noexcept { release(); }

    Ddr5Tier(const Ddr5Tier&) = delete;
    Ddr5Tier& operator=(const Ddr5Tier&) = delete;

    bool allocate(std::size_t num_pages, bool try_thp = true) noexcept {
        release();
        if (num_pages == 0u) return false;
        const std::size_t bytes = num_pages * kPageBytes;
#if NC_MFLASH_POSIX
        void* p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) return false;
        if (try_thp) {
#if defined(MADV_HUGEPAGE)
            (void)::madvise(p, bytes, MADV_HUGEPAGE);
#endif
        }
        pages_ = static_cast<MFlashKvPage4K*>(p);
        mmap_backed_ = true;
#else
        (void)try_thp;
        void* p = ::operator new(bytes, std::align_val_t{kPageBytes}, std::nothrow);
        if (!p) return false;
        pages_ = static_cast<MFlashKvPage4K*>(p);
        mmap_backed_ = false;
#endif
        owns_ = true;
        num_pages_ = num_pages;
        bytes_ = bytes;
        return true;
    }

    void attach_external(MFlashKvPage4K* ptr, std::size_t num_pages) noexcept {
        release();
        pages_ = ptr;
        num_pages_ = num_pages;
        bytes_ = num_pages * kPageBytes;
        owns_ = false;
        mmap_backed_ = false;
    }

    void release() noexcept {
        if (owns_ && pages_ != nullptr) {
#if NC_MFLASH_POSIX
            if (mmap_backed_) {
                (void)::munmap(pages_, bytes_);
            } else {
                ::operator delete(static_cast<void*>(pages_), std::align_val_t{kPageBytes});
            }
#else
            ::operator delete(static_cast<void*>(pages_), std::align_val_t{kPageBytes});
#endif
        }
        pages_ = nullptr;
        num_pages_ = 0u;
        bytes_ = 0u;
        owns_ = false;
        mmap_backed_ = false;
    }

    std::size_t num_pages() const noexcept { return num_pages_; }
    std::size_t bytes() const noexcept     { return bytes_; }
    MFlashKvPage4K* data() noexcept        { return pages_; }
    const MFlashKvPage4K* data() const noexcept { return pages_; }

    bool read_page(uint32_t page_id, MFlashKvPage4K* dst) const noexcept {
        if (!pages_ || !dst || static_cast<std::size_t>(page_id) >= num_pages_) return false;
        std::memcpy(dst, pages_ + page_id, kPageBytes);
        return true;
    }

    bool write_page(uint32_t page_id, const MFlashKvPage4K* src) noexcept {
        if (!pages_ || !src || static_cast<std::size_t>(page_id) >= num_pages_) return false;
        std::memcpy(pages_ + page_id, src, kPageBytes);
        return true;
    }

private:
    MFlashKvPage4K* pages_ = nullptr;
    std::size_t     num_pages_ = 0u;
    std::size_t     bytes_ = 0u;
    bool            owns_ = false;
    bool            mmap_backed_ = false;
};

class NvmeFileTier {
    struct Lane {
        enum State { Free, Pending, Ready, Failed } state[2]{};
#if NC_MFLASH_URING
        io_uring ring{};
        bool active = false, broken = false;
        void disable() noexcept {
            if (active) ::io_uring_queue_exit(&ring);
            broken = true;
            active = false;
            for (auto& s : state) if (s == Pending) s = Failed;
        }
        ~Lane() { disable(); }
#endif
    };
    std::unique_ptr<Lane[]> lanes_;
    uint8_t* slots_ = nullptr;
    std::size_t n_lanes_ = 0;
public:
    NvmeFileTier() = default;
    ~NvmeFileTier() noexcept { close(); }

    NvmeFileTier(const NvmeFileTier&) = delete;
    NvmeFileTier& operator=(const NvmeFileTier&) = delete;

    bool open(const std::string& path, std::size_t num_pages, bool create_truncate = true, bool prefer_o_direct = true) noexcept {
        close();
#if NC_MFLASH_POSIX
        path_ = path;
        int flags = O_RDWR | (create_truncate ? (O_CREAT | O_TRUNC) : 0);
        bool direct = false;
#if defined(O_DIRECT)
        if (prefer_o_direct) {
            fd_ = ::open(path.c_str(), flags | O_DIRECT, 0644);
            if (fd_ >= 0) {
                direct = true;
            }
        }
#else
        (void)prefer_o_direct;
#endif
        if (fd_ < 0) {
            fd_ = ::open(path.c_str(), flags, 0644);
            if (fd_ < 0) return false;
        }
        const off_t target_bytes = static_cast<off_t>(num_pages * kPageBytes);
        if (create_truncate) {
            if (::ftruncate(fd_, target_bytes) != 0) {
                close();
                return false;
            }
        }
        num_pages_ = num_pages;
        using_o_direct_ = direct;
        return true;
#else
        (void)path; (void)num_pages; (void)create_truncate; (void)prefer_o_direct;
        return false;
#endif
    }

    void close() noexcept {
#if NC_MFLASH_POSIX
        lanes_.reset(); // queue drained before closing the tier
        std::free(slots_);
        slots_ = nullptr;
        n_lanes_ = 0;
        if (fd_ >= 0) {
            (void)::close(fd_);
            fd_ = -1;
        }
#endif
        num_pages_ = 0u;
        using_o_direct_ = false;
    }

    bool is_open() const noexcept        { return fd_ >= 0; }
    bool using_o_direct() const noexcept { return using_o_direct_; }
    std::size_t num_pages() const noexcept { return num_pages_; }
    const std::string& path() const noexcept { return path_; }

    // Configure before publishing this tier to the I/O workers. One owner per lane.
    bool enable_double_buf(std::size_t n, bool specified = false, bool value = false,
                           bool force = false,
                           hf::platform::RuntimeKind runtime = hf::platform::runtime()) noexcept {
#if NC_MFLASH_POSIX
        if (!is_open() || slots_ || !n || n > SIZE_MAX / (2 * kPageBytes) ||
            !hf::platform::resolve_native_linux_feature(runtime, specified, value, force)) return false;
        void* mem = nullptr;
        if (::posix_memalign(&mem, kPageBytes, 2 * n * kPageBytes)) return false;
        lanes_.reset(new (std::nothrow) Lane[n]);
        if (!lanes_) { std::free(mem); return false; }
        slots_ = static_cast<uint8_t*>(mem);
        n_lanes_ = n;
#if NC_MFLASH_URING
        if (hf::platform::is_native_linux()) {
            for (std::size_t i = 0; i < n; ++i)
                lanes_[i].active = ::io_uring_queue_init(2, &lanes_[i].ring, 0) == 0;
        }
#endif
        return true;
#else
        return false;
#endif
    }

    bool double_buf_active() const noexcept { return slots_ != nullptr; }
    const void* slot_ptr(std::size_t lane, int slot) const noexcept {
        return lane < n_lanes_ && (slot == 0 || slot == 1)
            ? slots_ + (lane * 2 + slot) * kPageBytes : nullptr;
    }

    bool prefetch_page_async(std::size_t lane, int slot, uint32_t page) noexcept {
#if NC_MFLASH_POSIX
        void* ptr = const_cast<void*>(slot_ptr(lane, slot));
        if (!ptr || page >= num_pages_) return false;
        Lane& l = lanes_[lane];
        if (l.state[slot] != Lane::Free) return false;
        const off_t off = static_cast<off_t>(page) * kPageBytes;
#if NC_MFLASH_URING
        if (l.broken) return false; // retire this lane's buffers after a ring error
        if (l.active) {
            auto* sqe = ::io_uring_get_sqe(&l.ring);
            if (!sqe) return false;
            ::io_uring_prep_read(sqe, fd_, ptr, kPageBytes, off);
            ::io_uring_sqe_set_data64(sqe, slot);
            if (::io_uring_submit(&l.ring) != 1) { l.disable(); return false; }
            l.state[slot] = Lane::Pending;
            return true;
        }
#endif
        // Blocking syscall on the existing worker, asynchronous to inference.
        iovec vec{ptr, kPageBytes};
        ssize_t got;
        do { got = ::preadv(fd_, &vec, 1, off); } while (got < 0 && errno == EINTR);
        if (got != static_cast<ssize_t>(kPageBytes)) return false;
        l.state[slot] = Lane::Ready;
        return true;
#else
        return false;
#endif
    }

    bool wait_page(std::size_t lane, int slot, MFlashKvPage4K* dst) noexcept {
        const void* ptr = slot_ptr(lane, slot);
        if (!ptr) return false;
        Lane& l = lanes_[lane];
#if NC_MFLASH_URING
        while (l.state[slot] == Lane::Pending) {
            io_uring_cqe* cqe = nullptr;
            int rc = ::io_uring_wait_cqe(&l.ring, &cqe);
            if (rc == -EINTR) continue;
            if (rc < 0) { l.disable(); break; }
            l.state[cqe->user_data] = cqe->res == int(kPageBytes) ? Lane::Ready : Lane::Failed;
            ::io_uring_cqe_seen(&l.ring, cqe);
        }
#endif
        const bool ok = dst && l.state[slot] == Lane::Ready;
        if (ok) std::memcpy(dst, ptr, kPageBytes);
        l.state[slot] = Lane::Free;
        return ok;
    }

    bool drop_os_cache() const noexcept {
#if NC_MFLASH_POSIX && defined(POSIX_FADV_DONTNEED)
        if (fd_ < 0) return false;
        return ::posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED) == 0;
#else
        return false;
#endif
    }

    bool read_page(uint32_t page_id, MFlashKvPage4K* dst) const noexcept {
#if NC_MFLASH_POSIX
        if (fd_ < 0 || !dst || static_cast<std::size_t>(page_id) >= num_pages_) return false;
        const off_t base_off = static_cast<off_t>(page_id) * static_cast<off_t>(kPageBytes);
        auto* out = reinterpret_cast<uint8_t*>(dst);
        std::size_t done = 0u;
        while (done < kPageBytes) {
            const ssize_t r = ::pread(fd_, out + done, kPageBytes - done, base_off + static_cast<off_t>(done));
            if (r < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (r == 0) return false;
            done += static_cast<std::size_t>(r);
        }
        return true;
#else
        (void)page_id; (void)dst;
        return false;
#endif
    }

    bool write_page(uint32_t page_id, const MFlashKvPage4K* src) noexcept {
#if NC_MFLASH_POSIX
        if (fd_ < 0 || !src || static_cast<std::size_t>(page_id) >= num_pages_) return false;
        const off_t base_off = static_cast<off_t>(page_id) * static_cast<off_t>(kPageBytes);
        const auto* in = reinterpret_cast<const uint8_t*>(src);
        std::size_t done = 0u;
        while (done < kPageBytes) {
            const ssize_t w = ::pwrite(fd_, in + done, kPageBytes - done, base_off + static_cast<off_t>(done));
            if (w < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            done += static_cast<std::size_t>(w);
        }
        return true;
#else
        (void)page_id; (void)src;
        return false;
#endif
    }

    bool fsync_file() const noexcept {
#if NC_MFLASH_POSIX
        return (fd_ >= 0) && (::fsync(fd_) == 0);
#else
        return false;
#endif
    }

private:
    std::string path_;
    int         fd_ = -1;
    std::size_t num_pages_ = 0u;
    bool        using_o_direct_ = false;
};

using PageReadFn = std::function<bool(uint32_t page_id, MFlashKvPage4K* dst)>;

struct PrefetchBatchHandle {
    std::atomic<std::size_t> pending{0u};
    std::atomic<std::size_t> failed{0u};
    std::atomic<uint64_t>    sum_io_ns{0u};
    std::chrono::steady_clock::time_point submit_time{};
    std::size_t total_pages = 0u;
    std::mutex  done_mtx;
    std::condition_variable done_cv;
};

struct PrefetchWaitResult {
    std::size_t pages_fetched    = 0u;
    std::size_t pages_failed     = 0u;
    double      avg_io_us        = 0.0;
    double      wall_us          = 0.0;
    double      exposed_stall_us = 0.0;
    double      block_us         = 0.0;   // rank 1: measured time the caller blocked in wait_batch
};

struct AsyncQueueStats {
    uint64_t batches_submitted    = 0u;
    uint64_t pages_fetched        = 0u;
    uint64_t pages_failed         = 0u;
    double   total_io_us          = 0.0;
    double   total_wall_us        = 0.0;
    double   total_exposed_us     = 0.0;
    double   max_wall_us          = 0.0;
    double   max_exposed_us       = 0.0;
    // Rank 1: measured inference-thread blocking (replaces the fixed 1,200 us proxy for the blocking question).
    uint64_t io_block_us_sum      = 0u;   // total us the calling thread spent inside wait_batch
    uint64_t io_batches           = 0u;   // wait_batch calls (a no-pending wait counts with 0 us)
};

class AsyncPrefetchQueue {
public:
    explicit AsyncPrefetchQueue(std::size_t num_threads = 4u)
        : num_threads_(std::clamp<std::size_t>(num_threads, 1u, 8u))
    {
        workers_.reserve(num_threads_);
        for (std::size_t i = 0u; i < num_threads_; ++i) {
            workers_.emplace_back([this, i]() {
                hf::nemochonk::cpu_pin::pin_current_thread_to_vcache_ccd(static_cast<int>(i));
                worker_loop(i);
            });
        }
    }

    ~AsyncPrefetchQueue() noexcept {
        shutdown();
    }

    AsyncPrefetchQueue(const AsyncPrefetchQueue&) = delete;
    AsyncPrefetchQueue& operator=(const AsyncPrefetchQueue&) = delete;

    void shutdown() noexcept {
        {
            std::lock_guard<std::mutex> lk(q_mtx_);
            if (stop_) return;
            stop_ = true;
        }
        q_cv_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
        workers_.clear();
    }

    std::size_t num_threads() const noexcept { return num_threads_; }

    std::shared_ptr<PrefetchBatchHandle> submit_batch(
        const uint32_t* page_ids,
        MFlashKvPage4K* const* dst_ptrs,
        std::size_t count,
        const PageReadFn& read_fn, NvmeFileTier* tier = nullptr,
        std::size_t base = 0, std::size_t layer_pages = 0)
    {
        auto handle = std::make_shared<PrefetchBatchHandle>();
        handle->submit_time = std::chrono::steady_clock::now();
        handle->total_pages = count;
        if (count == 0u || page_ids == nullptr || dst_ptrs == nullptr || !read_fn) {
            return handle;
        }
        handle->pending.store(count, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(q_mtx_);
            for (std::size_t i = 0u; i < count; ++i) {
                Job j{page_ids[i], dst_ptrs[i], &read_fn, handle};
                if (tier && tier->slot_ptr(num_threads_ - 1, 1) &&
                    page_ids[i] < layer_pages && base <= UINT32_MAX - page_ids[i]) {
                    j.tier = tier;
                    j.file_page = static_cast<uint32_t>(base + page_ids[i]);
                }
                jobs_.push_back(std::move(j));
            }
            ++batches_submitted_;
        }
        q_cv_.notify_all();
        return handle;
    }

    PrefetchWaitResult wait_batch(
        const std::shared_ptr<PrefetchBatchHandle>& handle,
        double window_budget_us = 1200.0)
    {
        PrefetchWaitResult wr{};
        if (!handle) return wr;
        const auto t_wait = std::chrono::steady_clock::now();
        if (handle->total_pages > 0u && handle->pending.load(std::memory_order_acquire) > 0u) {
            std::unique_lock<std::mutex> lk(handle->done_mtx);
            handle->done_cv.wait(lk, [&]() {
                return handle->pending.load(std::memory_order_acquire) == 0u;
            });
        }
        const auto now = std::chrono::steady_clock::now();
        wr.wall_us = std::chrono::duration<double, std::micro>(now - handle->submit_time).count();
        wr.pages_failed = handle->failed.load(std::memory_order_relaxed);
        wr.pages_fetched = (handle->total_pages >= wr.pages_failed)
            ? (handle->total_pages - wr.pages_failed)
            : 0u;
        const double io_us = static_cast<double>(handle->sum_io_ns.load(std::memory_order_relaxed)) * 1e-3;
        wr.avg_io_us = (handle->total_pages > 0u) ? (io_us / static_cast<double>(handle->total_pages)) : 0.0;
        wr.exposed_stall_us = std::max(0.0, wr.wall_us - window_budget_us);
        wr.block_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_wait).count();

        {
            std::lock_guard<std::mutex> lk(stats_mtx_);
            pages_fetched_ += static_cast<uint64_t>(wr.pages_fetched);
            pages_failed_ += static_cast<uint64_t>(wr.pages_failed);
            total_io_us_ += io_us;
            total_wall_us_ += wr.wall_us;
            total_exposed_us_ += wr.exposed_stall_us;
            io_block_us_sum_ += static_cast<uint64_t>(wr.block_us);
            ++io_batches_;
            if (wr.wall_us > max_wall_us_) max_wall_us_ = wr.wall_us;
            if (wr.exposed_stall_us > max_exposed_us_) max_exposed_us_ = wr.exposed_stall_us;
        }
        return wr;
    }

    AsyncQueueStats stats() const noexcept {
        AsyncQueueStats s{};
        {
            std::lock_guard<std::mutex> lk(q_mtx_);
            s.batches_submitted = batches_submitted_;
        }
        {
            std::lock_guard<std::mutex> lk(stats_mtx_);
            s.pages_fetched = pages_fetched_;
            s.pages_failed = pages_failed_;
            s.total_io_us = total_io_us_;
            s.total_wall_us = total_wall_us_;
            s.total_exposed_us = total_exposed_us_;
            s.max_wall_us = max_wall_us_;
            s.max_exposed_us = max_exposed_us_;
            s.io_block_us_sum = io_block_us_sum_;
            s.io_batches = io_batches_;
        }
        return s;
    }

private:
    struct Job {
        uint32_t                             page_id;
        MFlashKvPage4K*                      dst;
        const PageReadFn*                    read_fn;
        std::shared_ptr<PrefetchBatchHandle> handle;
        NvmeFileTier* tier = nullptr;
        uint32_t file_page = 0;
    };

    void worker_loop(std::size_t lane) noexcept {
        std::array<Job, 16> run{};
        for (;;) {
            Job& job = run[0];
            unsigned done = 1;
            {
                std::unique_lock<std::mutex> lk(q_mtx_);
                q_cv_.wait(lk, [&]() { return stop_ || !jobs_.empty(); });
                if (stop_ && jobs_.empty()) return;
                job = std::move(jobs_.front());
                jobs_.pop_front();
                while (job.tier && done < run.size() && !jobs_.empty() &&
                       jobs_.front().handle == job.handle && jobs_.front().tier == job.tier) {
                    run[done++] = std::move(jobs_.front());
                    jobs_.pop_front();
                }
            }
            const auto t0 = std::chrono::steady_clock::now();
            unsigned failed = 0;
            if (done == 1) {
                if (!(*job.read_fn)(job.page_id, job.dst)) ++failed;
            } else {
                // Step 0 primes slot 0. Issue s before retiring s-1, then drain the last slot.
                bool issued[2]{};
                for (unsigned s = 0; s <= done; ++s) {
                    if (s < done)
                        issued[s & 1] = job.tier->prefetch_page_async(lane, s & 1, run[s].file_page);
                    if (s == 0) continue;
                    const int prev = (s - 1) & 1;
                    const auto& j = run[s - 1];
                    if ((!issued[prev] || !job.tier->wait_page(lane, prev, j.dst)) &&
                        !(*j.read_fn)(j.page_id, j.dst)) ++failed;
                }
            }
            const auto t1 = std::chrono::steady_clock::now();
            const uint64_t ns = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
            job.handle->sum_io_ns.fetch_add(ns, std::memory_order_relaxed);
            if (failed) job.handle->failed.fetch_add(failed, std::memory_order_relaxed);
            if (job.handle->pending.fetch_sub(done, std::memory_order_acq_rel) == done) {
                std::lock_guard<std::mutex> dlk(job.handle->done_mtx);
                job.handle->done_cv.notify_all();
            }
        }
    }

    std::size_t             num_threads_ = 4u;
    std::vector<std::thread> workers_;
    mutable std::mutex      q_mtx_;
    std::condition_variable q_cv_;
    std::deque<Job>         jobs_;
    bool                    stop_ = false;
    uint64_t                batches_submitted_ = 0u;

    mutable std::mutex      stats_mtx_;
    uint64_t                pages_fetched_ = 0u;
    uint64_t                pages_failed_ = 0u;
    double                  total_io_us_ = 0.0;
    double                  total_wall_us_ = 0.0;
    double                  total_exposed_us_ = 0.0;
    double                  max_wall_us_ = 0.0;
    double                  max_exposed_us_ = 0.0;
    uint64_t                io_block_us_sum_ = 0u;   // stats_mtx_-guarded
    uint64_t                io_batches_      = 0u;
};

// ============================================================================
// 5. ClosedForm-EXL3 Sylvester L-4 idx_wq_b Predictor (24.0 MiB BF16)
// ============================================================================
// Exact Core v7 mapping (verified against mflashkv_l4_idx_wq_b_meta.json and
// nemochonk-lab/scripts/train_mflashkv_l4_indexer_g4.py:score_layer):
//   ord   src_block  target_block  sublayer  export_key
//    0       0            3            5     layers.5.attention.indexer.l4_wq_b.weight
//    1       3            7           12     layers.12.attention.indexer.l4_wq_b.weight
//    2       8           12           21     layers.21.attention.indexer.l4_wq_b.weight
//    3      13           17           30     layers.30.attention.indexer.l4_wq_b.weight
//    4      18           22           39     layers.39.attention.indexer.l4_wq_b.weight
//    5      23           27           48     layers.48.attention.indexer.l4_wq_b.weight
//    6      28           32           57     layers.57.attention.indexer.l4_wq_b.weight
//    7      32           36           64     layers.64.attention.indexer.l4_wq_b.weight
//
// Forward convention:
//   h_src_normed = q_input_norm_L(h_src)    (frozen target-layer q_input_norm on detached h_src)
//   q_pred[4,128] = W_l4[512,3072] @ h_src_normed   (raw idx_wq_b query space; NO RoPE/WHT baked in)
//   iw[4]         = weights_proj_L(h_src) * (4 * 128)^(-0.5)   (iw_mode = "src")

inline constexpr std::size_t kSylvesterInDim      = 3072u;
inline constexpr std::size_t kSylvesterOutHeads   = 4u;
inline constexpr std::size_t kSylvesterHeadDim    = 128u;
inline constexpr std::size_t kSylvesterOutDim     = kSylvesterOutHeads * kSylvesterHeadDim; // 512
inline constexpr std::size_t kSylvesterLayerElems = kSylvesterOutDim * kSylvesterInDim;     // 1,572,864
inline constexpr std::size_t kSylvesterLayerBytes = kSylvesterLayerElems * sizeof(uint16_t); // 3.0 MiB
inline constexpr std::size_t kSylvesterTotalBytes = kCoreV7DsaLayers * kSylvesterLayerBytes; // 24.0 MiB

inline constexpr std::array<int, kCoreV7DsaLayers> kSylvesterSrcBlocks    = {0, 3, 8, 13, 18, 23, 28, 32};
inline constexpr std::array<int, kCoreV7DsaLayers> kSylvesterTargetBlocks = {3, 7, 12, 17, 22, 27, 32, 36};
inline constexpr std::array<int, kCoreV7DsaLayers> kSylvesterSublayers    = {5, 12, 21, 30, 39, 48, 57, 64};

inline constexpr int src_block_for_dsa_layer(int dsa_layer_idx) noexcept {
    return (dsa_layer_idx >= 0 && dsa_layer_idx < static_cast<int>(kCoreV7DsaLayers))
        ? kSylvesterSrcBlocks[static_cast<std::size_t>(dsa_layer_idx)]
        : -1;
}

inline constexpr int target_block_for_dsa_layer(int dsa_layer_idx) noexcept {
    return (dsa_layer_idx >= 0 && dsa_layer_idx < static_cast<int>(kCoreV7DsaLayers))
        ? kSylvesterTargetBlocks[static_cast<std::size_t>(dsa_layer_idx)]
        : -1;
}

inline constexpr int sublayer_for_dsa_layer(int dsa_layer_idx) noexcept {
    return (dsa_layer_idx >= 0 && dsa_layer_idx < static_cast<int>(kCoreV7DsaLayers))
        ? kSylvesterSublayers[static_cast<std::size_t>(dsa_layer_idx)]
        : -1;
}

inline float bf16_to_f32(uint16_t bits) noexcept {
    const uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

namespace detail {

class MiniJsonCursor {
public:
    MiniJsonCursor(const char* data, std::size_t len) noexcept : p_(data), end_(data + len) {}

    void skip_ws() noexcept {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\r' || *p_ == '\n')) ++p_;
    }

    bool consume(char ch) noexcept {
        skip_ws();
        if (p_ < end_ && *p_ == ch) {
            ++p_;
            return true;
        }
        return false;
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
                    case 'u':
                        if (end_ - p_ < 4) return false;
                        out.push_back('?');
                        p_ += 4;
                        break;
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
        if (p_ >= end_ || *p_ < '0' || *p_ > '9') return false;
        uint64_t v = 0u;
        while (p_ < end_ && *p_ >= '0' && *p_ <= '9') {
            const uint64_t d = static_cast<uint64_t>(*p_ - '0');
            if (v > (std::numeric_limits<uint64_t>::max() - d) / 10u) return false;
            v = v * 10u + d;
            ++p_;
        }
        out = v;
        return true;
    }

    bool skip_value(int depth = 0) {
        if (depth > 32) return false;
        skip_ws();
        if (p_ >= end_) return false;
        const char c = *p_;
        if (c == '"') {
            std::string tmp;
            return parse_string(tmp);
        }
        if (c == '{') {
            ++p_;
            if (consume('}')) return true;
            std::string k;
            for (;;) {
                if (!parse_string(k) || !consume(':') || !skip_value(depth + 1)) return false;
                if (consume('}')) return true;
                if (!consume(',')) return false;
            }
        }
        if (c == '[') {
            ++p_;
            if (consume(']')) return true;
            for (;;) {
                if (!skip_value(depth + 1)) return false;
                if (consume(']')) return true;
                if (!consume(',')) return false;
            }
        }
        if (c == 't' && end_ - p_ >= 4 && std::memcmp(p_, "true", 4) == 0)  { p_ += 4; return true; }
        if (c == 'f' && end_ - p_ >= 5 && std::memcmp(p_, "false", 5) == 0) { p_ += 5; return true; }
        if (c == 'n' && end_ - p_ >= 4 && std::memcmp(p_, "null", 4) == 0)  { p_ += 4; return true; }
        if (c == '-' || (c >= '0' && c <= '9')) {
            ++p_;
            while (p_ < end_) {
                const char nc = *p_;
                if ((nc >= '0' && nc <= '9') || nc == '.' || nc == 'e' || nc == 'E' || nc == '+' || nc == '-') {
                    ++p_;
                } else {
                    break;
                }
            }
            return true;
        }
        return false;
    }

private:
    const char* p_;
    const char* end_;
};

struct SafetensorsEntryMeta {
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t off_begin = 0u;
    uint64_t off_end   = 0u;
};

inline bool parse_safetensors_header(
    const std::string& json,
    std::unordered_map<std::string, SafetensorsEntryMeta>& out_entries,
    std::string* err_out)
{
    out_entries.clear();
    MiniJsonCursor cur(json.data(), json.size());
    if (!cur.consume('{')) {
        if (err_out) *err_out = "safetensors header is not a JSON object";
        return false;
    }
    if (cur.consume('}')) return true;
    std::string key;
    for (;;) {
        if (!cur.parse_string(key) || !cur.consume(':')) {
            if (err_out) *err_out = "malformed safetensors header key";
            return false;
        }
        if (key == "__metadata__") {
            if (!cur.skip_value()) {
                if (err_out) *err_out = "malformed __metadata__ in safetensors header";
                return false;
            }
        } else {
            if (!cur.consume('{')) {
                if (err_out) *err_out = "tensor entry is not an object for key: " + key;
                return false;
            }
            SafetensorsEntryMeta meta{};
            bool has_dtype = false, has_shape = false, has_offsets = false;
            if (!cur.consume('}')) {
                std::string field;
                for (;;) {
                    if (!cur.parse_string(field) || !cur.consume(':')) {
                        if (err_out) *err_out = "malformed field in tensor entry: " + key;
                        return false;
                    }
                    if (field == "dtype") {
                        if (!cur.parse_string(meta.dtype)) {
                            if (err_out) *err_out = "invalid dtype for key: " + key;
                            return false;
                        }
                        has_dtype = true;
                    } else if (field == "shape") {
                        if (!cur.consume('[')) {
                            if (err_out) *err_out = "invalid shape for key: " + key;
                            return false;
                        }
                        if (!cur.consume(']')) {
                            for (;;) {
                                uint64_t dim = 0u;
                                if (!cur.parse_u64(dim)) {
                                    if (err_out) *err_out = "invalid shape dim for key: " + key;
                                    return false;
                                }
                                meta.shape.push_back(dim);
                                if (cur.consume(']')) break;
                                if (!cur.consume(',')) {
                                    if (err_out) *err_out = "expected comma in shape for key: " + key;
                                    return false;
                                }
                            }
                        }
                        has_shape = true;
                    } else if (field == "data_offsets") {
                        if (!cur.consume('[') || !cur.parse_u64(meta.off_begin) ||
                            !cur.consume(',') || !cur.parse_u64(meta.off_end) || !cur.consume(']')) {
                            if (err_out) *err_out = "invalid data_offsets for key: " + key;
                            return false;
                        }
                        has_offsets = true;
                    } else {
                        if (!cur.skip_value()) {
                            if (err_out) *err_out = "invalid extra field in tensor entry: " + key;
                            return false;
                        }
                    }
                    if (cur.consume('}')) break;
                    if (!cur.consume(',')) {
                        if (err_out) *err_out = "expected comma in tensor entry: " + key;
                        return false;
                    }
                }
            }
            if (!has_dtype || !has_shape || !has_offsets || meta.off_end < meta.off_begin) {
                if (err_out) *err_out = "incomplete metadata for key: " + key;
                return false;
            }
            out_entries.emplace(std::move(key), std::move(meta));
        }
        if (cur.consume('}')) break;
        if (!cur.consume(',')) {
            if (err_out) *err_out = "expected comma in safetensors header";
            return false;
        }
    }
    return true;
}

inline void gemv_bf16_rows_512x3072(
    const uint16_t* w_base,
    const float* h_src,
    float* q_out,
    std::size_t r_begin,
    std::size_t r_end) noexcept
{
#if NC_MFLASH_HAS_AVX512
    // Process 4 rows per outer iteration so h_src stays hot in registers (4x load reuse).
    std::size_t r = r_begin;
    for (; r + 4u <= r_end; r += 4u) {
        const uint16_t* w0 = w_base + (r + 0u) * kSylvesterInDim;
        const uint16_t* w1 = w_base + (r + 1u) * kSylvesterInDim;
        const uint16_t* w2 = w_base + (r + 2u) * kSylvesterInDim;
        const uint16_t* w3 = w_base + (r + 3u) * kSylvesterInDim;
        __m512 a0 = _mm512_setzero_ps();
        __m512 a1 = _mm512_setzero_ps();
        __m512 a2 = _mm512_setzero_ps();
        __m512 a3 = _mm512_setzero_ps();
        for (std::size_t k = 0u; k < kSylvesterInDim; k += 16u) {
            const __m512 hv = _mm512_loadu_ps(h_src + k);
            const __m512 v0 = _mm512_castsi512_ps(_mm512_slli_epi32(
                _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + k))), 16));
            const __m512 v1 = _mm512_castsi512_ps(_mm512_slli_epi32(
                _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + k))), 16));
            const __m512 v2 = _mm512_castsi512_ps(_mm512_slli_epi32(
                _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w2 + k))), 16));
            const __m512 v3 = _mm512_castsi512_ps(_mm512_slli_epi32(
                _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w3 + k))), 16));
            a0 = _mm512_fmadd_ps(v0, hv, a0);
            a1 = _mm512_fmadd_ps(v1, hv, a1);
            a2 = _mm512_fmadd_ps(v2, hv, a2);
            a3 = _mm512_fmadd_ps(v3, hv, a3);
        }
        q_out[r + 0u] = _mm512_reduce_add_ps(a0);
        q_out[r + 1u] = _mm512_reduce_add_ps(a1);
        q_out[r + 2u] = _mm512_reduce_add_ps(a2);
        q_out[r + 3u] = _mm512_reduce_add_ps(a3);
    }
    for (; r < r_end; ++r) {
        const uint16_t* wr = w_base + r * kSylvesterInDim;
        __m512 a0 = _mm512_setzero_ps();
        __m512 a1 = _mm512_setzero_ps();
        for (std::size_t k = 0u; k < kSylvesterInDim; k += 32u) {
            const __m512 h0 = _mm512_loadu_ps(h_src + k);
            const __m512 h1 = _mm512_loadu_ps(h_src + k + 16u);
            const __m512 v0 = _mm512_castsi512_ps(_mm512_slli_epi32(
                _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr + k))), 16));
            const __m512 v1 = _mm512_castsi512_ps(_mm512_slli_epi32(
                _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr + k + 16u))), 16));
            a0 = _mm512_fmadd_ps(v0, h0, a0);
            a1 = _mm512_fmadd_ps(v1, h1, a1);
        }
        q_out[r] = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
    }
#elif NC_MFLASH_HAS_AVX2
    for (std::size_t r = r_begin; r < r_end; ++r) {
        const uint16_t* wr = w_base + r * kSylvesterInDim;
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        for (std::size_t k = 0u; k < kSylvesterInDim; k += 16u) {
            const __m256 h0 = _mm256_loadu_ps(h_src + k);
            const __m256 h1 = _mm256_loadu_ps(h_src + k + 8u);
            const __m256 v0 = _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wr + k))), 16));
            const __m256 v1 = _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wr + k + 8u))), 16));
#if defined(__FMA__)
            a0 = _mm256_fmadd_ps(v0, h0, a0);
            a1 = _mm256_fmadd_ps(v1, h1, a1);
#else
            a0 = _mm256_add_ps(a0, _mm256_mul_ps(v0, h0));
            a1 = _mm256_add_ps(a1, _mm256_mul_ps(v1, h1));
#endif
        }
        const __m256 sum = _mm256_add_ps(a0, a1);
        const __m128 lo = _mm256_castps256_ps128(sum);
        const __m128 hi = _mm256_extractf128_ps(sum, 1);
        __m128 s = _mm_add_ps(lo, hi);
        s = _mm_hadd_ps(s, s);
        s = _mm_hadd_ps(s, s);
        q_out[r] = _mm_cvtss_f32(s);
    }
#else
    for (std::size_t r = r_begin; r < r_end; ++r) {
        const uint16_t* wr = w_base + r * kSylvesterInDim;
        float acc = 0.0f;
        for (std::size_t k = 0u; k < kSylvesterInDim; ++k) {
            acc += bf16_to_f32(wr[k]) * h_src[k];
        }
        q_out[r] = acc;
    }
#endif
}

} // namespace detail

class MFlashSylvesterL4Predictor {
public:
    MFlashSylvesterL4Predictor() = default;
    ~MFlashSylvesterL4Predictor() noexcept { release(); }

    MFlashSylvesterL4Predictor(const MFlashSylvesterL4Predictor&) = delete;
    MFlashSylvesterL4Predictor& operator=(const MFlashSylvesterL4Predictor&) = delete;

    MFlashSylvesterL4Predictor(MFlashSylvesterL4Predictor&& o) noexcept
        : weights_(o.weights_), loaded_(o.loaded_), path_(std::move(o.path_))
    {
        o.weights_ = nullptr;
        o.loaded_ = false;
    }

    MFlashSylvesterL4Predictor& operator=(MFlashSylvesterL4Predictor&& o) noexcept {
        if (this != &o) {
            release();
            weights_ = o.weights_;
            loaded_ = o.loaded_;
            path_ = std::move(o.path_);
            o.weights_ = nullptr;
            o.loaded_ = false;
        }
        return *this;
    }

    void release() noexcept {
        if (weights_ != nullptr) {
            ::operator delete(static_cast<void*>(weights_), std::align_val_t{64});
            weights_ = nullptr;
        }
        loaded_ = false;
        path_.clear();
    }

    bool loaded() const noexcept             { return loaded_ && weights_ != nullptr; }
    std::size_t num_layers() const noexcept  { return loaded() ? kCoreV7DsaLayers : 0u; }
    std::size_t total_bytes() const noexcept { return loaded() ? kSylvesterTotalBytes : 0u; }
    const std::string& path() const noexcept { return path_; }

    const uint16_t* layer_weights_bf16(int dsa_layer_idx) const noexcept {
        if (!loaded() || dsa_layer_idx < 0 || dsa_layer_idx >= static_cast<int>(kCoreV7DsaLayers)) {
            return nullptr;
        }
        return weights_ + static_cast<std::size_t>(dsa_layer_idx) * kSylvesterLayerElems;
    }

    static std::string export_key_for_dsa_layer(int dsa_layer_idx) {
        const int sub = sublayer_for_dsa_layer(dsa_layer_idx);
        if (sub < 0) return {};
        return "layers." + std::to_string(sub) + ".attention.indexer.l4_wq_b.weight";
    }

    bool load_from_env(std::string* err_out = nullptr) {
        const char* env_p = std::getenv("NEFON_MFLASHKV_L4_WQ_PATH");
        if (env_p == nullptr || env_p[0] == '\0') {
            if (err_out) *err_out = "NEFON_MFLASHKV_L4_WQ_PATH unset or empty";
            return false;
        }
        return load_safetensors(env_p, err_out);
    }

    bool load_safetensors(const std::string& file_path, std::string* err_out = nullptr) {
        release();
        std::FILE* fp = std::fopen(file_path.c_str(), "rb");
        if (fp == nullptr) {
            if (err_out) *err_out = "failed to open safetensors file: " + file_path;
            return false;
        }
        struct FileGuard {
            std::FILE* f = nullptr;
            ~FileGuard() noexcept { if (f) std::fclose(f); }
        } guard{fp};

        if (std::fseek(fp, 0, SEEK_END) != 0) {
            if (err_out) *err_out = "fseek failed on: " + file_path;
            return false;
        }
        const long fsize_l = std::ftell(fp);
        if (fsize_l < 8L) {
            if (err_out) *err_out = "safetensors file too small: " + file_path;
            return false;
        }
        const uint64_t file_bytes = static_cast<uint64_t>(fsize_l);
        if (std::fseek(fp, 0, SEEK_SET) != 0) {
            if (err_out) *err_out = "fseek(0) failed on: " + file_path;
            return false;
        }

        uint8_t len_le[8]{};
        if (std::fread(len_le, 1u, 8u, fp) != 8u) {
            if (err_out) *err_out = "failed to read safetensors header length";
            return false;
        }
        uint64_t hdr_len = 0u;
        for (int i = 0; i < 8; ++i) {
            hdr_len |= static_cast<uint64_t>(len_le[i]) << (8 * i);
        }
        constexpr uint64_t kMaxHeaderBytes = 16ULL << 20;
        if (hdr_len == 0u || hdr_len > kMaxHeaderBytes || 8u + hdr_len > file_bytes) {
            if (err_out) *err_out = "invalid safetensors header length";
            return false;
        }

        std::string hdr_json(static_cast<std::size_t>(hdr_len), '\0');
        if (std::fread(hdr_json.data(), 1u, hdr_json.size(), fp) != hdr_json.size()) {
            if (err_out) *err_out = "failed to read safetensors header JSON";
            return false;
        }

        std::unordered_map<std::string, detail::SafetensorsEntryMeta> entries;
        if (!detail::parse_safetensors_header(hdr_json, entries, err_out)) {
            return false;
        }

        const uint64_t data_base = 8u + hdr_len;
        const uint64_t payload_bytes = file_bytes - data_base;

        void* raw = ::operator new(kSylvesterTotalBytes, std::align_val_t{64}, std::nothrow);
        if (raw == nullptr) {
            if (err_out) *err_out = "failed to allocate 24 MiB aligned Sylvester weight buffer";
            return false;
        }
        auto* buf = static_cast<uint16_t*>(raw);

        for (std::size_t l = 0u; l < kCoreV7DsaLayers; ++l) {
            const std::string key = export_key_for_dsa_layer(static_cast<int>(l));
            const auto it = entries.find(key);
            if (it == entries.end()) {
                ::operator delete(raw, std::align_val_t{64});
                if (err_out) *err_out = "missing tensor key: " + key;
                return false;
            }
            const auto& m = it->second;
            if (m.dtype != "BF16") {
                ::operator delete(raw, std::align_val_t{64});
                if (err_out) *err_out = "expected BF16 dtype for key: " + key + ", got " + m.dtype;
                return false;
            }
            if (m.shape.size() != 2u || m.shape[0] != kSylvesterOutDim || m.shape[1] != kSylvesterInDim) {
                ::operator delete(raw, std::align_val_t{64});
                if (err_out) *err_out = "expected shape [512, 3072] for key: " + key;
                return false;
            }
            if (m.off_end < m.off_begin || (m.off_end - m.off_begin) != kSylvesterLayerBytes ||
                m.off_end > payload_bytes) {
                ::operator delete(raw, std::align_val_t{64});
                if (err_out) *err_out = "invalid data_offsets for key: " + key;
                return false;
            }
            const uint64_t seek_off = data_base + m.off_begin;
            if (std::fseek(fp, static_cast<long>(seek_off), SEEK_SET) != 0) {
                ::operator delete(raw, std::align_val_t{64});
                if (err_out) *err_out = "fseek failed for tensor: " + key;
                return false;
            }
            uint16_t* dst = buf + l * kSylvesterLayerElems;
            if (std::fread(dst, 1u, kSylvesterLayerBytes, fp) != kSylvesterLayerBytes) {
                ::operator delete(raw, std::align_val_t{64});
                if (err_out) *err_out = "short read for tensor: " + key;
                return false;
            }
            for (std::size_t i = 0u; i < kSylvesterLayerElems; ++i) {
                if ((dst[i] & 0x7F80u) == 0x7F80u) {
                    ::operator delete(raw, std::align_val_t{64});
                    if (err_out) *err_out = "non-finite BF16 weight detected in tensor: " + key;
                    return false;
                }
            }
        }

        weights_ = buf;
        loaded_ = true;
        path_ = file_path;
        return true;
    }

    // Zero-heap-alloc hot-path BF16 [512, 3072] * FP32 [3072] -> FP32 [4 * 128] GEMV.
    // Input h_src_3072 must already be normalized by the target layer's frozen q_input_norm.
    bool predict_l4_query(
        int dsa_layer_idx,
        const float* h_src_3072,
        float* q_pred_4x128,
        ParallelDispatchHook hook = ParallelDispatchHook{}) const noexcept
    {
        const uint16_t* w = layer_weights_bf16(dsa_layer_idx);
        if (w == nullptr || h_src_3072 == nullptr || q_pred_4x128 == nullptr) {
            return false;
        }
        if (hook && hook.max_threads > 1u) {
            struct GemvCtx {
                const uint16_t* w_base;
                const float* h_src;
                float* q_out;
            };
            GemvCtx ctx{w, h_src_3072, q_pred_4x128};
            auto task = [](void* raw, std::size_t /*tid*/, std::size_t beg, std::size_t end) noexcept {
                auto& c = *static_cast<GemvCtx*>(raw);
                detail::gemv_bf16_rows_512x3072(c.w_base, c.h_src, c.q_out, beg, end);
            };
            const std::size_t min_chunk = std::max<std::size_t>(32u, kSylvesterOutDim / hook.max_threads);
            hook.fn(hook.user_ctx, kSylvesterOutDim, min_chunk, task, &ctx);
            return true;
        }
        detail::gemv_bf16_rows_512x3072(w, h_src_3072, q_pred_4x128, 0u, kSylvesterOutDim);
        return true;
    }

    // Wave-48A: Batched Sylvester L-4 query prediction across B slots (zero heap allocs).
    // h_src_batch: [B, 3072], q_pred_batch: [B, 4 * 128].
    bool predict_l4_query_batch(
        int dsa_layer_idx,
        int batch_count,
        const float* h_src_batch,
        float* q_pred_batch,
        ParallelDispatchHook hook = ParallelDispatchHook{}) const noexcept
    {
        if (batch_count <= 0 || h_src_batch == nullptr || q_pred_batch == nullptr) {
            return false;
        }
        for (int b = 0; b < batch_count; ++b) {
            if (!predict_l4_query(
                    dsa_layer_idx,
                    h_src_batch + static_cast<std::size_t>(b) * kSylvesterInDim,
                    q_pred_batch + static_cast<std::size_t>(b) * kSylvesterOutDim,
                    hook)) {
                return false;
            }
        }
        return true;
    }

private:
    uint16_t*   weights_ = nullptr; // 64B-aligned [8 * 512 * 3072] BF16 (24.0 MiB)
    bool        loaded_  = false;
    std::string path_;
};

// ============================================================================
// 6. Lightweight MFlashKvRuntime Coordinator (Sylvester L-4 + Fallback Blend)
// ============================================================================

class MFlashKvRuntime {
public:
    MFlashKvRuntime() = default;

    MFlashKvRuntime(
        MFlashLookaheadPredictor* predictor,
        MFlashClockPageCache* cache,
        AsyncPrefetchQueue* ioq) noexcept
        : predictor_(predictor), cache_(cache), ioq_(ioq)
    {}

    void attach(
        MFlashLookaheadPredictor* predictor,
        MFlashClockPageCache* cache,
        AsyncPrefetchQueue* ioq) noexcept
    {
        predictor_ = predictor;
        cache_ = cache;
        ioq_ = ioq;
    }

    bool try_load_sylvester_l4(const std::string& path, std::string* err_out = nullptr) {
        return sylvester_l4_.load_safetensors(path, err_out);
    }

    bool try_load_sylvester_l4_from_env(std::string* err_out = nullptr) {
        return sylvester_l4_.load_from_env(err_out);
    }

    bool has_sylvester_l4() const noexcept { return sylvester_l4_.loaded(); }
    const MFlashSylvesterL4Predictor& sylvester_l4() const noexcept { return sylvester_l4_; }

    // Issue L-4 lookahead prefetch from target-normed hidden state h_src_normed_3072.
    // When NEFON_MFLASHKV_L4_WQ_PATH is loaded, predicts q_pred via the learned Sylvester
    // matrix; otherwise falls back to naive query blending if q_early_4x128_opt is provided.
    std::shared_ptr<PrefetchBatchHandle> issue_lookahead_from_hidden(
        int dsa_layer_idx,
        uint32_t req_id,
        const float* h_src_normed_3072,
        const float iw_4[kSylvesterOutHeads],
        const MFlashPageIndex& index,
        std::size_t active_pages,
        std::size_t top_p,
        const PageReadFn& read_fn,
        std::vector<uint32_t>& out_pref_ids,
        std::vector<uint32_t>& out_fetch_ids,
        std::vector<MFlashKvPage4K*>& out_fetch_dsts,
        std::vector<uint32_t>& out_pin_slots,
        float* out_q_pred_4x128_opt = nullptr,
        const float* q_early_4x128_opt = nullptr,
        float radius_alpha = 0.10f,
        ParallelDispatchHook scan_hook = ParallelDispatchHook{})
    {
        out_pref_ids.clear();
        out_fetch_ids.clear();
        out_fetch_dsts.clear();
        out_pin_slots.clear();
        if (!predictor_ || !cache_ || !ioq_ || iw_4 == nullptr || top_p == 0u || !read_fn) {
            return {};
        }

        alignas(64) float q_pred[kSylvesterOutDim]{};
        if (sylvester_l4_.loaded() && h_src_normed_3072 != nullptr) {
            if (!sylvester_l4_.predict_l4_query(dsa_layer_idx, h_src_normed_3072, q_pred, scan_hook)) {
                return {};
            }
        } else if (q_early_4x128_opt != nullptr) {
            for (std::size_t h = 0u; h < kSylvesterOutHeads; ++h) {
                predictor_->blend_query(
                    static_cast<std::size_t>(std::max(0, dsa_layer_idx)),
                    q_early_4x128_opt + h * kIndexDim,
                    q_pred + h * kIndexDim);
            }
        } else {
            return {};
        }

        if (out_q_pred_4x128_opt != nullptr) {
            std::memcpy(out_q_pred_4x128_opt, q_pred, sizeof(q_pred));
        }

        if (out_pref_ids.size() < top_p) out_pref_ids.resize(top_p);
        const std::size_t n_pref = predictor_->scan_top_pages_relu_4head(
            index, active_pages, q_pred, iw_4, top_p, out_pref_ids.data(), radius_alpha, scan_hook);
        out_pref_ids.resize(n_pref);

        if (out_fetch_ids.capacity() < n_pref) out_fetch_ids.reserve(n_pref);
        if (out_fetch_dsts.capacity() < n_pref) out_fetch_dsts.reserve(n_pref);
        if (out_pin_slots.capacity() < n_pref) out_pin_slots.reserve(n_pref);
        for (std::size_t i = 0u; i < n_pref; ++i) {
            bool hit = false;
            const uint32_t slot = cache_->reserve_probe(
                PageKey{req_id, static_cast<uint32_t>(std::max(0, dsa_layer_idx)), out_pref_ids[i]},
                true, &hit);
            if (slot == kInvalidSlot) continue;
            out_pin_slots.push_back(slot);
            if (!hit && !cache_->ddr5_index_only()) {   // rank 1: DDR5 index-only skips the page repack job
                out_fetch_ids.push_back(out_pref_ids[i]);
                out_fetch_dsts.push_back(cache_->page_ptr(slot));
            }
        }
        if (out_fetch_ids.empty()) {
            return {};
        }
        return ioq_->submit_batch(out_fetch_ids.data(), out_fetch_dsts.data(), out_fetch_ids.size(), read_fn);
    }

    // Rank 1: one struct with all seven counters. Cache counters come from the page cache; the measured blocking
    // totals come from the queue's wait_batch and are also published into the cache for a plain cache.stats() read.
    ClockCacheStats stats() const noexcept {
        ClockCacheStats s{};
        if (cache_ != nullptr) s = cache_->stats();
        if (ioq_ != nullptr) {
            const AsyncQueueStats q = ioq_->stats();
            s.io_block_us_sum = q.io_block_us_sum;
            s.io_batches = q.io_batches;
            cache_->set_io_block_totals(q.io_block_us_sum, q.io_batches);
        }
        return s;
    }

private:
    MFlashSylvesterL4Predictor sylvester_l4_{};
    MFlashLookaheadPredictor*  predictor_ = nullptr;
    MFlashClockPageCache*      cache_     = nullptr;
    AsyncPrefetchQueue*        ioq_       = nullptr;
};

// ============================================================================
// Wave-49A: Persistent Spin-Wait Worker Pool (kills 8x/step std::thread spawn)
// ============================================================================
// Uses a generation doorbell + configurable spin window (NEFON_8M_CPU_SPIN_US)
// with _mm_pause()/yield before falling back to std::condition_variable so idle
// CPU burn is 0% while back-to-back layer dispatches wake in ~1-2 us.
class PersistentSpinWorkerPool {
public:
    using ChunkFn = void (*)(void* ctx, size_t wid, size_t beg, size_t end);
    using ItemFn  = void (*)(void* ctx, size_t wid, size_t item);

    explicit PersistentSpinWorkerPool(size_t num_threads, uint32_t spin_us = 200u)
        : num_threads_(std::clamp<size_t>(num_threads, 1u, 64u)),
          spin_us_(spin_us)
    {
        if (num_threads_ > 1u) {
            workers_.reserve(num_threads_ - 1u);
            for (size_t wid = 1u; wid < num_threads_; ++wid) {
                workers_.emplace_back([this, wid]() { worker_loop(wid); });
            }
        }
    }

    ~PersistentSpinWorkerPool() noexcept {
        stop_workers();
    }

    PersistentSpinWorkerPool(const PersistentSpinWorkerPool&) = delete;
    PersistentSpinWorkerPool& operator=(const PersistentSpinWorkerPool&) = delete;
    PersistentSpinWorkerPool(PersistentSpinWorkerPool&&) = delete;
    PersistentSpinWorkerPool& operator=(PersistentSpinWorkerPool&&) = delete;

    size_t num_threads() const noexcept { return num_threads_; }
    uint32_t spin_us() const noexcept { return spin_us_.load(std::memory_order_relaxed); }
    void set_spin_us(uint32_t us) noexcept { spin_us_.store(std::min<uint32_t>(us, 5000u), std::memory_order_relaxed); }
    uint64_t total_dispatches() const noexcept { return total_dispatches_.load(std::memory_order_relaxed); }

    void dispatch_range(size_t total_items, ChunkFn fn, void* ctx) noexcept {
        if (total_items == 0u || fn == nullptr) return;
        if (num_threads_ <= 1u || total_items == 1u) {
            total_dispatches_.fetch_add(1u, std::memory_order_relaxed);
            fn(ctx, 0u, 0u, total_items);
            return;
        }
        const size_t active = std::min(num_threads_, total_items);
        run_job(/*atomic_mode=*/false, total_items, active, fn, nullptr, ctx);
    }

    void dispatch_atomic(size_t total_items, ItemFn fn, void* ctx) noexcept {
        if (total_items == 0u || fn == nullptr) return;
        if (num_threads_ <= 1u || total_items == 1u) {
            total_dispatches_.fetch_add(1u, std::memory_order_relaxed);
            for (size_t i = 0u; i < total_items; ++i) fn(ctx, 0u, i);
            return;
        }
        const size_t active = std::min(num_threads_, total_items);
        run_job(/*atomic_mode=*/true, total_items, active, nullptr, fn, ctx);
    }

private:
    static inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
        __builtin_ia32_pause();
#else
        std::this_thread::yield();
#endif
    }

    void execute_worker(size_t wid, uint64_t /*gen*/) noexcept {
        const size_t total  = job_total_;
        const size_t active = job_active_;
        if (wid < active) {
            if (job_atomic_) {
                ItemFn fn = job_item_fn_;
                void* ctx = job_ctx_;
                for (;;) {
                    const size_t i = next_item_.fetch_add(1u, std::memory_order_relaxed);
                    if (i >= total) break;
                    fn(ctx, wid, i);
                }
            } else {
                const size_t chunk = (total + active - 1u) / active;
                const size_t beg = wid * chunk;
                const size_t end = std::min(total, beg + chunk);
                if (beg < end) {
                    job_chunk_fn_(job_ctx_, wid, beg, end);
                }
            }
        }
        remaining_.fetch_sub(1u, std::memory_order_release);
    }

    void run_job(bool atomic_mode, size_t total_items, size_t active,
                 ChunkFn chunk_fn, ItemFn item_fn, void* ctx) noexcept
    {
        std::lock_guard<std::mutex> dispatch_lk(dispatch_mtx_);
        total_dispatches_.fetch_add(1u, std::memory_order_relaxed);
        job_atomic_   = atomic_mode;
        job_total_    = total_items;
        job_active_   = active;
        job_chunk_fn_ = chunk_fn;
        job_item_fn_  = item_fn;
        job_ctx_      = ctx;
        next_item_.store(0u, std::memory_order_relaxed);
        remaining_.store(workers_.size() + 1u, std::memory_order_release);
        const uint64_t next_gen = gen_.load(std::memory_order_relaxed) + 1u;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            gen_.store(next_gen, std::memory_order_release);
        }
        if (sleeping_.load(std::memory_order_acquire) > 0u) {
            cv_.notify_all();
        }
        execute_worker(0u, next_gen);
        const uint32_t su = spin_us_.load(std::memory_order_relaxed);
        if (remaining_.load(std::memory_order_acquire) != 0u) {
            const auto t0 = std::chrono::steady_clock::now();
            while (remaining_.load(std::memory_order_acquire) != 0u) {
                cpu_relax();
                if (su > 0u &&
                    std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - t0).count() > static_cast<int64_t>(su)) {
                    std::this_thread::yield();
                }
            }
        }
    }

    void worker_loop(size_t wid) noexcept {
        uint64_t seen_gen = 0u;
        for (;;) {
            const uint32_t su = spin_us_.load(std::memory_order_relaxed);
            uint64_t g = gen_.load(std::memory_order_acquire);
            if (g == seen_gen) {
                if (stop_.load(std::memory_order_acquire)) return;
                if (su > 0u) {
                    const auto t0 = std::chrono::steady_clock::now();
                    for (uint32_t it = 0u;; ++it) {
                        cpu_relax();
                        g = gen_.load(std::memory_order_acquire);
                        if (g != seen_gen || stop_.load(std::memory_order_acquire)) break;
                        if ((it & 63u) == 63u) {
                            const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
                                std::chrono::steady_clock::now() - t0).count();
                            if (elapsed >= static_cast<int64_t>(su)) break;
                        }
                    }
                }
                if (g == seen_gen) {
                    std::unique_lock<std::mutex> lk(mtx_);
                    sleeping_.fetch_add(1u, std::memory_order_acq_rel);
                    cv_.wait(lk, [&]() {
                        return stop_.load(std::memory_order_acquire) ||
                               gen_.load(std::memory_order_acquire) != seen_gen;
                    });
                    sleeping_.fetch_sub(1u, std::memory_order_acq_rel);
                    if (stop_.load(std::memory_order_acquire) &&
                        gen_.load(std::memory_order_acquire) == seen_gen) {
                        return;
                    }
                    g = gen_.load(std::memory_order_acquire);
                }
            }
            if (g == seen_gen) {
                if (stop_.load(std::memory_order_acquire)) return;
                continue;
            }
            seen_gen = g;
            execute_worker(wid, g);
        }
    }

    void stop_workers() noexcept {
        stop_.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mtx_);
        }
        cv_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
        workers_.clear();
    }

    size_t num_threads_ = 1u;
    std::atomic<uint32_t> spin_us_{200u};
    std::atomic<uint64_t> total_dispatches_{0u};
    std::mutex dispatch_mtx_;
    std::mutex mtx_;
    std::condition_variable cv_;
    std::atomic<uint64_t> gen_{0u};
    std::atomic<uint32_t> sleeping_{0u};
    std::atomic<bool>     stop_{false};
    std::atomic<size_t>   next_item_{0u};
    std::atomic<size_t>   remaining_{0u};
    bool    job_atomic_   = false;
    size_t  job_total_    = 0u;
    size_t  job_active_   = 0u;
    ChunkFn job_chunk_fn_ = nullptr;
    ItemFn  job_item_fn_  = nullptr;
    void*   job_ctx_      = nullptr;
    std::vector<std::thread> workers_;
};

// ============================================================================
// Wave-49A: Pure-CPU 2-Tier Hot-VRAM (<=512K) -> Lazy-Spill 8M State Machine
// ============================================================================
// Single-sequence only. Call after draining lookahead and page I/O. Page keys
// have no generation, so even pages below the new high-water mark must go.
inline void reset_sequence_pages(MFlashClockPageCache& cache, MFlashLookaheadPredictor& predictor,
                                 std::vector<int32_t>& built, std::vector<uint8_t>& has_query) {
    cache.evict_request(0);
    predictor.reset();
    std::fill(built.begin(), built.end(), 0);
    std::fill(has_query.begin(), has_query.end(), 0);
}

// Models pointer-swapping tier transitions independently of CUDA so unit tests
// can exhaustively verify auto-step-down, spill trigger, rollback hysteresis,
// slab-mode disable, and clean reset return to Hot-VRAM at 0% GPU.
struct TwoTierHotStateMachine {
    int  hot_tokens = 0;
    bool armed = false;
    bool active = false;
    bool spilled = false;
    bool batch_slab_mode = false;
    uint64_t spill_count = 0u;

    int arm(int max_seq_len,
            int req_hot_tokens,
            size_t arena_free_bytes,
            size_t reserve_step5_bytes,
            size_t idx_row_bytes,
            size_t kv_row_bytes,
            int n_idx_layers,
            int n_dsa_layers,
            size_t pinned_already_bytes,
            size_t pinned_cap_bytes,
            bool slab_mode) noexcept
    {
        hot_tokens = 0;
        armed = false;
        active = false;
        spilled = false;
        batch_slab_mode = slab_mode;
        if (slab_mode || max_seq_len <= 1048576 || req_hot_tokens <= 0 ||
            n_idx_layers <= 0 || n_dsa_layers <= 0 ||
            idx_row_bytes == 0u || kv_row_bytes == 0u) {
            return 0;
        }
        if (arena_free_bytes < reserve_step5_bytes || pinned_already_bytes > pinned_cap_bytes) return 0;
        const size_t idx_rows = (arena_free_bytes - reserve_step5_bytes) / idx_row_bytes / n_idx_layers;
        const size_t kv_rows = (pinned_cap_bytes - pinned_already_bytes) / kv_row_bytes / n_dsa_layers;
        // Honor explicit intermediate sizes (e.g. 327680) before descending the ladder.
        for (int cand = (std::min(req_hot_tokens, 524288) / 256) * 256;
             cand >= 65536; cand = next_smaller(cand)) {
            if (static_cast<size_t>(cand) <= std::min(idx_rows, kv_rows)) {
                hot_tokens = cand;
                armed = true;
                active = true;
                return cand;
            }
        }
        return 0;
    }

    static int next_smaller(int rows) noexcept {
        for (int rung : {393216, 262144, 131072, 65536})
            if (rows > rung) return rung;
        return 0;
    }

    // Clip before chunk alignment and last/logits/peek decisions. At the
    // boundary the next nonempty step triggers the spill in the forward path.
    static int prefill_step(int hot_limit, int past, int requested) noexcept {
        return past < hot_limit ? std::min(requested, hot_limit - past) : requested;
    }

    bool pageable_runtime_active(bool longctx_8m_flag) const noexcept {
        return longctx_8m_flag && !active;
    }
    int active_row_cap(int max_seq_len) const noexcept {
        return active ? hot_tokens : max_seq_len;
    }
    bool needs_spill(int needed_end) const noexcept {
        return active && needed_end > hot_tokens;
    }
    void mark_spilled() noexcept {
        if (!active) return;
        active = false;
        spilled = true;
        ++spill_count;
    }
    // Hysteresis: rollback never un-spills mid-sequence.
    void on_rollback(int /*new_pos*/) noexcept {}
    // Session reset restores Hot-VRAM tier cleanly if armed and not in slab mode.
    bool on_reset() noexcept {
        if (armed && !batch_slab_mode) {
            active = true;
            spilled = false;
            return true;
        }
        return false;
    }
};

} // namespace hf::nemochonk::mflashkv
