#pragma once

/*
 * nemochonk_avx512_indexer.hpp
 * ============================
 * Production AMD Ryzen 9 7950X3D (AVX-512 + VNNI VPDPBUSD) Two-Stage 0-FN
 * SID-Cache Co-Processor Indexer for NemoChonk DSA long-context decode (131K..8M).
 *
 * Pure C++20 header-only: stdlib + <immintrin.h> (under AVX-512 guards) with a
 * clean scalar fallback on non-AVX-512 CPUs. Zero GPU / CUDA / HIP dependencies.
 *
 * Exact on-disk / host-RAM key format parity with nemochonk_kernels.cu:
 *   - dsa_idx_k_row_bytes_i4(128) = 72 bytes per token:
 *       bytes [ 0..63]: 128 packed 4-bit unsigned nibbles [0..15]
 *                       elem 2*b+0 = row[b] & 0x0F, elem 2*b+1 = (row[b] >> 4) & 0x0F
 *       bytes [64..71]: 4 x IEEE-754 binary16 (FP16) group-32 scales g_sc[0..3]
 *   - Dequantization:
 *       k[d] = (float(nibble[d]) - 7.5f) * g_sc[d >> 5]
 *   - Signed 4-head ReLU-DSA score:
 *       score(j) = sum_{h=0..3} iw_scaled[h] * max(0.0f, dot(q[h], k_i4(j)))
 *   - Deterministic Top-K tie-breaking:
 *       (score DESC, token_idx ASC), bit-equivalent to GPU exact Top-K.
 */

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <thread>
#include <utility>
#include <vector>

#if defined(__AVX512F__) && defined(__AVX512BW__)
#include <immintrin.h>
#define NEMOCHONK_HAS_AVX512_IDX 1
#else
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <immintrin.h>
#endif
#define NEMOCHONK_HAS_AVX512_IDX 0
#endif

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
#define NEMOCHONK_HAS_AVX512_VNNI_IDX 1
#else
#define NEMOCHONK_HAS_AVX512_VNNI_IDX 0
#endif

#if defined(__F16C__)
#include <immintrin.h>
#define NEMOCHONK_HAS_F16C_IDX 1
#else
#define NEMOCHONK_HAS_F16C_IDX 0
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

namespace hf::nemochonk::avx512_idx {

// ============================================================================
// Constants & Compile-Time Layout Checks
// ============================================================================
inline constexpr int32_t kHeadDim        = 128;
inline constexpr int32_t kNumHeads       = 4;
inline constexpr int32_t kGroupSize      = 32;
inline constexpr int32_t kNumGroups      = kHeadDim / kGroupSize; // 4
inline constexpr int32_t kPackedBytes    = kHeadDim / 2;          // 64
inline constexpr int32_t kScaleBytes     = kNumGroups * 2;        // 8
inline constexpr int32_t kRowBytesI4     = kPackedBytes + kScaleBytes; // 72
inline constexpr int32_t kBlockSize      = 256; // B_blk = 256 tokens/block
inline constexpr int32_t kTopKDefault    = 2048;
inline constexpr int32_t kDefaultLayers  = 8;

static_assert(kRowBytesI4 == 72, "WHT-128 INT4 row must be exactly 72 bytes");
static_assert(kNumGroups == 4, "Expected 4 group-32 scales per 128-dim row");

// Block summary flags matching SidBlockSummary288 in nemochonk_kernels.cuh
inline constexpr uint32_t kFlagNone        = 0u;
inline constexpr uint32_t kFlagVaultedInf  = 1u << 0; // Fail-closed: always keep block active
inline constexpr uint32_t kFlagMutableTail = 1u << 1; // Fail-closed: partial/mutable tail block

// Higham rounding error constant gamma_128 = 128*u / (1 - 128*u), u = 2^-24
inline constexpr double kUnitRoundoffF32 = 1.0 / 16777216.0;
inline constexpr double kGamma128 =
    (128.0 * kUnitRoundoffF32) / (1.0 - 128.0 * kUnitRoundoffF32);

// ============================================================================
// Portable IEEE-754 binary16 <-> binary32 Conversion (Zero CUDA/HIP headers)
// ============================================================================
inline float fp16_bits_to_f32(uint16_t h) noexcept {
#if NEMOCHONK_HAS_F16C_IDX
    return _cvtsh_ss(h);
#else
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t out_bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            out_bits = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            const uint32_t f_exp = static_cast<uint32_t>(e + 127);
            out_bits = sign | (f_exp << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        out_bits = sign | 0x7F800000u | (mant << 13);
    } else {
        const uint32_t f_exp = exp + (127u - 15u);
        out_bits = sign | (f_exp << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &out_bits, sizeof(float));
    return out;
#endif
}

inline uint16_t f32_to_fp16_bits(float f) noexcept {
#if NEMOCHONK_HAS_F16C_IDX
    return _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
#else
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, sizeof(uint32_t));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int32_t  exp  = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;

    if (((bits >> 23) & 0xFFu) == 0xFFu) {
        // Inf or NaN
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u); // Overflow -> Inf
    }
    if (exp <= 0) {
        if (exp < -10) {
            return static_cast<uint16_t>(sign); // Underflow -> +/-0
        }
        mant |= 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        const uint32_t round_bit = 1u << (shift - 1u);
        const uint32_t sticky = mant & (round_bit - 1u);
        uint32_t h_mant = mant >> shift;
        if ((mant & round_bit) != 0u && (sticky != 0u || (h_mant & 1u) != 0u)) {
            ++h_mant;
        }
        return static_cast<uint16_t>(sign | h_mant);
    }
    // Normal: round-to-nearest-even
    const uint32_t round_bit = 0x00001000u;
    const uint32_t sticky = mant & 0x00000FFFu;
    uint32_t h_mant = mant >> 13;
    if ((mant & round_bit) != 0u && (sticky != 0u || (h_mant & 1u) != 0u)) {
        ++h_mant;
        if (h_mant == 0x0400u) {
            h_mant = 0u;
            const int32_t next_exp = exp + 1;
            if (next_exp >= 31) {
                return static_cast<uint16_t>(sign | 0x7C00u);
            }
            return static_cast<uint16_t>(sign | (static_cast<uint32_t>(next_exp) << 10));
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | h_mant);
#endif
}

// ============================================================================
// Exact 72-Byte WHT-128 INT4 Key Helpers
// ============================================================================
inline void pack_i4_row(const float vals[kHeadDim], uint8_t out_row[kRowBytesI4]) noexcept {
    std::memset(out_row, 0, kRowBytesI4);
    for (int g = 0; g < kNumGroups; ++g) {
        const int base = g * kGroupSize;
        float amax = 0.0f;
        for (int i = 0; i < kGroupSize; ++i) {
            const float a = std::fabs(vals[base + i]);
            if (a > amax) amax = a;
        }
        const float raw_sc = (amax > 0.0f) ? (amax * (1.0f / 7.5f)) : 0.0f;
        const uint16_t h_sc = f32_to_fp16_bits(raw_sc);
        const float sc_f = fp16_bits_to_f32(h_sc);
        const float inv_sc = (amax > 0.0f && sc_f > 0.0f && std::isfinite(sc_f)) ? (1.0f / sc_f) : 0.0f;

        for (int i = 0; i < kGroupSize; i += 2) {
            int u0 = static_cast<int>(std::floor(vals[base + i + 0] * inv_sc + 8.0f));
            int u1 = static_cast<int>(std::floor(vals[base + i + 1] * inv_sc + 8.0f));
            u0 = std::max(0, std::min(15, u0));
            u1 = std::max(0, std::min(15, u1));
            out_row[(base + i) >> 1] = static_cast<uint8_t>(u0 | (u1 << 4));
        }
        std::memcpy(out_row + kPackedBytes + g * 2, &h_sc, sizeof(uint16_t));
    }
}

inline void unpack_i4_row(const uint8_t row[kRowBytesI4], float out_vals[kHeadDim]) noexcept {
    float g_sc[kNumGroups];
    for (int g = 0; g < kNumGroups; ++g) {
        uint16_t h_sc = 0;
        std::memcpy(&h_sc, row + kPackedBytes + g * 2, sizeof(uint16_t));
        g_sc[g] = fp16_bits_to_f32(h_sc);
    }
    for (int g = 0; g < kNumGroups; ++g) {
        const float sc = g_sc[g];
        const int base = g * kGroupSize;
        for (int i = 0; i < kGroupSize; i += 2) {
            const uint8_t b = row[(base + i) >> 1];
            out_vals[base + i + 0] = (static_cast<float>(b & 0x0Fu) - 7.5f) * sc;
            out_vals[base + i + 1] = (static_cast<float>((b >> 4) & 0x0Fu) - 7.5f) * sc;
        }
    }
}

// ============================================================================
// Scoring Modes, Bound Modes & Determinism
// ============================================================================
enum class ScoreMode : uint8_t {
    ExactF32 = 0,              // Exact AVX-512 FP32 (parity < 1e-4, identical top-K)
    VnniScreenExactRefine = 1, // VPDPBUSD certified 0-FN screen + ExactF32 refine
    VnniApprox = 2,            // Pure VPDPBUSD INT8xUINT4 (benchmarking raw VNNI)
};

enum class BoundMode : uint8_t {
    SubsetNorm15 = 0,          // Opus 5.6 15-subset-norm (+ empty) feasible max-min (0-FN)
    PerHead      = 1,          // Legacy per-head Cauchy-Schwarz sum (A/B benchmarking)
};

struct ScoredToken {
    float   score = -std::numeric_limits<float>::infinity();
    int32_t idx   = std::numeric_limits<int32_t>::max();
};

// Deterministic GPU-matching comparator: (score DESC, idx ASC).
// Deterministic GPU-matching comparator: (score DESC, idx ASC).
// Returns true iff `a` is strictly BETTER than `b`.
// W49: NaN scores form a worst class (NaN never evicts or blocks a finite candidate). The former
// `a.score > b.score` kept NaN entries in the top-K heaps forever (NaN compares "not worse" than
// everything), so NaN-scale rows displaced finite top-K tokens in a schedule-dependent way.
inline bool is_better_token(const ScoredToken& a, const ScoredToken& b) noexcept {
    const bool na = std::isnan(a.score), nb = std::isnan(b.score);
    if (na != nb) return !na;
    if (na) return a.idx < b.idx;   // total order inside the NaN class (idx ASC)
    if (a.score != b.score) {
        return a.score > b.score;
    }
    return a.idx < b.idx;
}

// ============================================================================
// Avx512BlockSummary (576 B, 64-byte cache-line aligned)
// Interoperable with GPU SidBlockSummary288 (288 B, FP16 centroid).
// ============================================================================
struct alignas(64) Avx512BlockSummary {
    float    centroid[kHeadDim]; // 512 B: FP32 mean of dequantized WHT-128 INT4 keys
    float    radius_l2;          //   4 B: max_{j in blk} ||k_j - centroid||_2
    float    max_norm_l2;        //   4 B: max_{j in blk} ||k_j||_2
    float    eps_i4_max;         //   4 B: max_{j in blk} sqrt(8 * sum_{g=0..3} s_g^2)
    uint32_t valid_count;        //   4 B: valid token count in block [0..B_blk]
    uint32_t flags;              //   4 B: bitmask of kFlag*
    uint32_t pad[11];            //  44 B: reserved (exact 9 cache lines = 576 B)
};
static_assert(sizeof(Avx512BlockSummary) == 576, "Avx512BlockSummary must be 576 bytes");

// Mirror of GPU SidBlockSummary288 binary layout (no CUDA headers needed).
struct alignas(16) SidBlockSummary288View {
    uint16_t centroid_fp16[kHeadDim]; // 256 B
    float    radius_l2;               //   4 B
    float    max_norm_l2;             //   4 B
    float    eps_i4_max;              //   4 B
    uint32_t valid_count;             //   4 B
    uint32_t flags;                   //   4 B
    uint32_t pad[3];                  //  12 B
};
static_assert(sizeof(SidBlockSummary288View) == 288,
              "SidBlockSummary288View must match GPU SidBlockSummary288 (288 bytes)");

inline void convert_sid288_to_avx512(const SidBlockSummary288View& src,
                                     Avx512BlockSummary& dst) noexcept {
    for (int d = 0; d < kHeadDim; ++d) {
        dst.centroid[d] = fp16_bits_to_f32(src.centroid_fp16[d]);
    }
    dst.radius_l2   = src.radius_l2;
    dst.max_norm_l2 = src.max_norm_l2;
    dst.eps_i4_max  = src.eps_i4_max;
    dst.valid_count = src.valid_count;
    dst.flags       = src.flags;
    std::memset(dst.pad, 0, sizeof(dst.pad));
}

// ============================================================================================
// W49 — Level-0 superblock summaries: 4096 tokens = 16 consecutive 256-token blocks.
//
// Stage-0 screens n_blocks/16 summaries (1.18 MiB per layer at 8M -> 9.4 MiB for 8 layers, resident in
// the 96 MiB 3D V-Cache) and skips every child block of a pruned superblock without reading it.
//
// Exactness (0-FN). A superblock is an ordinary Avx512BlockSummary (same bound code, same 576 B) built
// from its children b (valid_count > 0) as, with every distance measured in FP64 from the STORED fp32
// centroids after the superblock centroid itself was stored:
//     c_s = mean_b c_b,                               d_b = |c_s - c_b|_2,
//     r_s = max_b (r_b + d_b) (1+1e-5) + 1e-5 (|c_s| + 1),
//     m_s = (max_b max(m_b, |c_b| (1+1e-6)) + max_b (0.14 d_b + 1e-6 |c_b|)) (1+1e-5) + 1e-5 (|c_s| + 1),
//     e_s = max_b e_b,   flags_s = OR_b flags_b,   valid_count_s = sum_b valid_count_b,
// all rounded UP to fp32. For every query and every head subset T of the two bound functions:
//   lin_s(T) - lin_b(T) = Q_T . (c_s - c_b) >= -|Q_T| d_b  (Q_T = sum_{h in T} w_h q_h, sub_norm[T] >= |Q_T|)
//   is covered by sub_norm[T] (r_s - r_b) >= |Q_T| d_b (1+1e-5);
//   the |lin| deficit 4e-6 (|lin_b(T)| - |lin_s(T)|) <= 4e-6 sub_qnorm_sum[T] d_b is covered by
//   sub_qnorm_sum[T] (eps_coef_s - eps_coef_b) because k_norm_s - k_norm_b >= 0.14 d_b and 4 gamma128 0.14 > 4e-6;
//   the 1e-5 relative terms on r_s, m_s and |c_s| dominate fp32 evaluation noise (~1e-7 relative).
//   Per head, [dc_s - delta_s, dc_s + delta_s] contains [dc_b - delta_b, dc_b + delta_b], so the
//   superblock's feasible P/N masks are supersets of the child's and max_P min_N / min_N max_P are monotone.
//   Hence UB_s(q) >= UB_b(q) and LB_s(q) <= LB_b(q) for every query and both BoundModes: "UB_s < tau"
//   implies "UB_b < tau" (strict), so a pruned superblock can never drop a top-K token for any 0-FN tau.
// Fail-closed: the group holding block n_blocks-1 (the engine writes the tail's valid_count/flags
// directly), any child with kFlagMutableTail / kFlagVaultedInf, valid_count == 0 (unbuilt) or non-finite
// fields.
//
// Consistency (zero engine API change): build_block_summary_i4 registers every child write (array base =
// &dst - block_idx*576, exactly the array the engine passes to query_*); superblock_view() rebuilds exactly
// the dirty groups from the live children (16 x 576 B each) and reads never-built groups once (cold start).
// The engine rebuilds every block it trusts through the builder (its built counters reset to 0 on
// invalidate/rollback), so a cached superblock never describes stale children. A fingerprint spot-check on
// builder-written blocks catches writes that bypassed the builder (array reallocation, zero-fill).
// ============================================================================================
inline constexpr int32_t  kSuperChildren  = 16;           // 4096 tokens per superblock
inline constexpr int32_t  kSuperMinBlocks = 64;          // 16K tokens: Stage-0 starts here
inline constexpr uint32_t kSuperMagic     = 0x5F49B10Cu; // pad[0] tag of a superblock
inline constexpr size_t   kSummaryPayloadBytes = 536;    // bytes before pad[] in Avx512BlockSummary
inline constexpr size_t   kSuperMaxArrays  = 64;         // registry cap (8 layers x slots)

namespace super_detail {

struct SuperArray {
    Avx512BlockSummary*            base = nullptr;   // children array (the engine's per-layer vector)
    std::vector<Avx512BlockSummary> supers;          // ceil(cap_blocks / 16)
    std::vector<uint64_t>           dirty;           // one bit per superblock
    int32_t  cap_blocks      = 0;
    int32_t  n_built         = 0;                    // groups built at the last view
    int32_t  pending_max_idx = -1;                   // highest builder-written index since the last view
    uint64_t fp_first        = 0;                    // fingerprints taken at the last view
    uint64_t fp_last         = 0;
    int32_t  fp_last_idx     = -1;
};

inline std::mutex& registry_mutex() noexcept { static std::mutex m; return m; }
inline std::vector<std::unique_ptr<SuperArray>>& registry() noexcept {
    static std::vector<std::unique_ptr<SuperArray>> r;
    return r;
}
inline std::atomic<bool>& registry_disabled() noexcept { static std::atomic<bool> d{false}; return d; }

inline uint64_t fingerprint(const Avx512BlockSummary& s) noexcept {   // FNV-1a over the payload bytes
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&s);
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < kSummaryPayloadBytes; ++i) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}

inline float ceil_f32_up(double x) noexcept {
    if (!std::isfinite(x) || x < 0.0) return std::numeric_limits<float>::infinity();
    float f = static_cast<float>(x);
    if (static_cast<double>(f) < x) f = std::nextafter(f, std::numeric_limits<float>::infinity());
    return f;
}

// One superblock for children [g*16, min(g*16+16, n_blocks)); reads 16 x 576 B of the live array.
inline void build_superblock(const Avx512BlockSummary* base, int32_t g, int32_t n_blocks,
                             Avx512BlockSummary& out) noexcept {
    std::memset(&out, 0, sizeof(Avx512BlockSummary));
    out.pad[0] = kSuperMagic;
    out.pad[1] = static_cast<uint32_t>(g);
    const int32_t c0 = g * kSuperChildren;
    const int32_t c1 = std::min(c0 + kSuperChildren, n_blocks);
    double   csum[kHeadDim];
    for (int d = 0; d < kHeadDim; ++d) csum[d] = 0.0;
    double   e_max      = 0.0;
    int32_t  n          = 0;
    uint32_t flags      = 0u;
    uint32_t vcnt       = 0u;
    bool     fail_closed = false;
    for (int32_t b = c0; b < c1; ++b) {
        const Avx512BlockSummary& c = base[b];
        if (c.valid_count == 0u) { fail_closed = true; continue; }        // unbuilt/empty child: never prune
        flags |= c.flags;
        vcnt  += c.valid_count;
        if (!std::isfinite(c.radius_l2) || c.radius_l2 < 0.0f ||
            !std::isfinite(c.max_norm_l2) || !std::isfinite(c.eps_i4_max)) {
            fail_closed = true;
            continue;
        }
        bool finite_c = true;
        for (int d = 0; d < kHeadDim; ++d) {
            const double v = static_cast<double>(c.centroid[d]);
            if (!std::isfinite(v)) { finite_c = false; break; }
            csum[d] += v;
        }
        if (!finite_c) { fail_closed = true; continue; }
        e_max = std::max(e_max, static_cast<double>(c.eps_i4_max));
        ++n;
    }
    if (n > 0) {
        const double inv = 1.0 / static_cast<double>(n);
        double cs_sq = 0.0;
        for (int d = 0; d < kHeadDim; ++d) {
            out.centroid[d] = static_cast<float>(csum[d] * inv);
            cs_sq += static_cast<double>(out.centroid[d]) * static_cast<double>(out.centroid[d]);
        }
        const double cs_norm = std::sqrt(cs_sq);
        double r_req = 0.0, m_req = 0.0;
        for (int32_t b = c0; b < c1; ++b) {
            const Avx512BlockSummary& c = base[b];
            if (c.valid_count == 0u || !std::isfinite(c.radius_l2) || !std::isfinite(c.max_norm_l2)) continue;
            double d_sq = 0.0, cb_sq = 0.0;
            bool ok = true;
            for (int d = 0; d < kHeadDim; ++d) {
                const double cv = static_cast<double>(c.centroid[d]);
                if (!std::isfinite(cv)) { ok = false; break; }
                const double diff = cv - static_cast<double>(out.centroid[d]);
                d_sq  += diff * diff;
                cb_sq += cv * cv;
            }
            if (!ok) continue;
            const double db  = std::sqrt(d_sq);
            const double cbn = std::sqrt(cb_sq);
            r_req = std::max(r_req, static_cast<double>(c.radius_l2) + db);
            m_req = std::max(m_req, std::max(static_cast<double>(c.max_norm_l2), cbn * (1.0 + 1e-6))
                                        + 0.14 * db + 1e-6 * cbn);
        }
        out.radius_l2   = ceil_f32_up(r_req * (1.0 + 1e-5) + 1e-5 * (cs_norm + 1.0));
        out.max_norm_l2 = ceil_f32_up(m_req * (1.0 + 1e-5) + 1e-5 * (cs_norm + 1.0));
        out.eps_i4_max  = ceil_f32_up(e_max);
    }
    out.valid_count = vcnt;
    out.flags       = flags | (fail_closed ? kFlagMutableTail : 0u);
}

// Hook called by build_block_summary_i4 after a child summary was (re)written.
inline void register_child_write(Avx512BlockSummary* dst, int64_t block_idx) noexcept {
    if (dst == nullptr || block_idx < 0 || block_idx > (1LL << 40)) return;
    if (registry_disabled().load(std::memory_order_relaxed)) return;
    Avx512BlockSummary* derived = dst - block_idx;
    std::lock_guard<std::mutex> lk(registry_mutex());
    auto& reg = registry();
    SuperArray* arr = nullptr;
    for (auto& e : reg) {
        if (e->base == derived) { arr = e.get(); break; }
    }
    if (arr == nullptr) {
        // No exact owner: never adopt an entry by address containment - a freed array's range can be
        // reused by a different (larger) array, which would corrupt that entry's bookkeeping.
        if (reg.size() >= kSuperMaxArrays) return;
        try {
            reg.push_back(std::unique_ptr<SuperArray>(new SuperArray()));
            arr = reg.back().get();
            arr->base = derived;
        } catch (...) {
            registry_disabled().store(true, std::memory_order_relaxed);
            return;
        }
    }
    const int64_t idx = dst - arr->base;
    if (idx < 0) return;
    if (idx > arr->pending_max_idx) arr->pending_max_idx = static_cast<int32_t>(idx);
    const int64_t grp = idx / kSuperChildren;
    if (grp < static_cast<int64_t>(arr->dirty.size() * 64)) {
        arr->dirty[static_cast<size_t>(grp / 64)] |= (1ULL << (grp % 64));
    }
}

} // namespace super_detail

// Stage-0 view of the superblock array covering children [0, n_blocks) of `base`. Returns nullptr when
// n_blocks < kSuperMinBlocks, when the registry is disabled, or on allocation failure. Rebuilds exactly the
// dirty groups (16 x 576 B each) and never-built groups (cold start). Call from the thread that also calls
// build_block_summary_i4 for this array and the query (true for the engine); the returned array is stable
// until the next view/build for the same base.
inline const Avx512BlockSummary* superblock_view(const Avx512BlockSummary* base, int32_t n_blocks,
                                                 int32_t& out_n_super) noexcept {
    out_n_super = 0;
    if (base == nullptr || n_blocks < kSuperMinBlocks ||
        super_detail::registry_disabled().load(std::memory_order_relaxed)) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lk(super_detail::registry_mutex());
    auto& reg = super_detail::registry();
    super_detail::SuperArray* arr = nullptr;
    for (auto& e : reg) {
        if (e->base == base) { arr = e.get(); break; }
    }
    if (arr == nullptr) {
        if (reg.size() >= kSuperMaxArrays) return nullptr;
        try {
            reg.push_back(std::unique_ptr<super_detail::SuperArray>(new super_detail::SuperArray()));
            arr = reg.back().get();
            arr->base = const_cast<Avx512BlockSummary*>(base);
        } catch (...) {
            super_detail::registry_disabled().store(true, std::memory_order_relaxed);
            return nullptr;
        }
    }
    const int32_t n_super = (n_blocks + kSuperChildren - 1) / kSuperChildren;
    try {
        if (n_blocks > arr->cap_blocks) {
            arr->supers.resize(static_cast<size_t>(n_super));
            arr->dirty.assign(static_cast<size_t>((n_super + 63) / 64), ~0ULL);   // not built yet => dirty
            arr->cap_blocks = n_blocks;
        }
    } catch (...) {
        super_detail::registry_disabled().store(true, std::memory_order_relaxed);
        return nullptr;
    }
    for (int32_t g = arr->n_built; g < n_super; ++g) {   // groups never built before
        arr->dirty[static_cast<size_t>(g / 64)] |= (1ULL << (g % 64));
    }
    auto group_dirty = [&](int32_t g) -> bool {
        return ((arr->dirty[static_cast<size_t>(g / 64)] >> (g % 64)) & 1ULL) != 0ULL;
    };
    // Writes that bypassed the builder (array reallocated at the same address, zero-fill): a block that
    // was clean at the last view must still match its fingerprint; otherwise rebuild everything once.
    if (arr->n_built > 0 && n_blocks > 1) {
        bool mismatch = false;
        const int32_t pl = arr->fp_last_idx;
        if (pl > 0 && pl < n_blocks - 1 && pl < n_super * kSuperChildren && !group_dirty(pl / kSuperChildren) &&
            super_detail::fingerprint(base[pl]) != arr->fp_last) {
            mismatch = true;
        }
        if (!mismatch && !group_dirty(0) && super_detail::fingerprint(base[0]) != arr->fp_first) mismatch = true;
        if (mismatch) std::fill(arr->dirty.begin(), arr->dirty.end(), ~0ULL);
    }
    for (int32_t g = 0; g < n_super; ++g) {
        if (group_dirty(g)) {
            super_detail::build_superblock(base, g, n_blocks, arr->supers[static_cast<size_t>(g)]);
            arr->dirty[static_cast<size_t>(g / 64)] &= ~(1ULL << (g % 64));
        }
    }
    arr->supers[static_cast<size_t>(n_super - 1)].flags |= kFlagMutableTail;   // tail group: fail closed
    arr->fp_first = super_detail::fingerprint(base[0]);
    const int32_t probe = std::min(arr->pending_max_idx, n_blocks - 2);        // never the engine-written tail
    if (probe > 0 && arr->fp_last_idx != probe) {
        arr->fp_last_idx = probe;
        arr->fp_last     = super_detail::fingerprint(base[probe]);
    }
    arr->n_built         = n_super;
    arr->pending_max_idx = -1;
    out_n_super = n_super;
    return arr->supers.data();
}

// W49 production opt-ins (no engine changes needed). Defaults keep W46A behaviour: park, superblocks on.
inline uint32_t env_spin_polls() noexcept {
    const char* s = std::getenv("NEFON_AVX512_SPIN_POLLS");
    if (!s || !*s) return 0u;
    char* end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (end == s || v <= 0) return 0u;
    return static_cast<uint32_t>(std::min<long>(v, 100000000L));
}
inline bool env_superblocks_enabled() noexcept {
    const char* s = std::getenv("NEFON_AVX512_SUPERBLOCKS");
    if (!s || !*s) return true;
    return !(std::strcmp(s, "0") == 0 || std::strcmp(s, "false") == 0 || std::strcmp(s, "off") == 0);
}

// Build Avx512BlockSummary for one block [block_start, min(block_start + block_size, total_tokens)).
// Guarantees exact upward-rounded radius_l2 >= max_j ||k_j - centroid||_2.
inline void build_block_summary_i4_impl(const uint8_t* idx_k_base,
                                   int64_t total_tokens,
                                   int64_t block_idx,
                                   int32_t block_size,
                                   Avx512BlockSummary& out_summary,
                                   bool is_vaulted = false) noexcept {
    std::memset(&out_summary, 0, sizeof(Avx512BlockSummary));
    if (idx_k_base == nullptr || block_size <= 0 || block_idx < 0 || total_tokens <= 0) {
        out_summary.flags = kFlagVaultedInf;
        return;
    }

    const int64_t start = block_idx * static_cast<int64_t>(block_size);
    if (start >= total_tokens) {
        out_summary.flags = kFlagNone;
        return;
    }
    const int64_t end = std::min<int64_t>(total_tokens, start + static_cast<int64_t>(block_size));
    const uint32_t count = static_cast<uint32_t>(end - start);
    out_summary.valid_count = count;

    uint32_t flags = kFlagNone;
    if (is_vaulted) flags |= kFlagVaultedInf;
    if (count < static_cast<uint32_t>(block_size)) flags |= kFlagMutableTail;

    // Pass 1: accumulate exact FP64 centroid & track eps_i4_max / max_norm_l2.
    std::array<double, kHeadDim> c_sum{};
    double max_norm_sq = 0.0;
    double max_eps_sq  = 0.0;
    bool any_nonfinite = false;

    float k_dec[kHeadDim];
    for (int64_t j = start; j < end; ++j) {
        const uint8_t* row = idx_k_base + static_cast<size_t>(j) * kRowBytesI4;
        double eps_sq = 0.0;
        for (int g = 0; g < kNumGroups; ++g) {
            uint16_t h_sc = 0;
            std::memcpy(&h_sc, row + kPackedBytes + g * 2, sizeof(uint16_t));
            const double sc = static_cast<double>(fp16_bits_to_f32(h_sc));
            if (!std::isfinite(sc)) {
                any_nonfinite = true;
            } else {
                eps_sq += sc * sc;
            }
        }
        eps_sq *= 8.0; // max |err_d|^2 <= (0.5 * s_g)^2 per dim -> 32 * 0.25 = 8 per group
        if (eps_sq > max_eps_sq) max_eps_sq = eps_sq;

        unpack_i4_row(row, k_dec);
        double norm_sq = 0.0;
        for (int d = 0; d < kHeadDim; ++d) {
            const double v = static_cast<double>(k_dec[d]);
            if (!std::isfinite(v)) {
                any_nonfinite = true;
                break;
            }
            c_sum[d] += v;
            norm_sq += v * v;
        }
        if (norm_sq > max_norm_sq) max_norm_sq = norm_sq;
    }

    if (any_nonfinite) {
        out_summary.radius_l2   = std::numeric_limits<float>::infinity();
        out_summary.max_norm_l2 = std::numeric_limits<float>::infinity();
        out_summary.eps_i4_max  = std::numeric_limits<float>::infinity();
        out_summary.flags       = flags | kFlagVaultedInf;
        return;
    }

    const double inv_count = 1.0 / static_cast<double>(count);
    for (int d = 0; d < kHeadDim; ++d) {
        out_summary.centroid[d] = static_cast<float>(c_sum[d] * inv_count);
    }

    // Pass 2: measure exact max ||k_j - stored_fp32_centroid||_2 in FP64, rounded UP to float.
    double max_rad_sq = 0.0;
    for (int64_t j = start; j < end; ++j) {
        const uint8_t* row = idx_k_base + static_cast<size_t>(j) * kRowBytesI4;
        unpack_i4_row(row, k_dec);
        double rad_sq = 0.0;
        for (int d = 0; d < kHeadDim; ++d) {
            const double diff = static_cast<double>(k_dec[d]) - static_cast<double>(out_summary.centroid[d]);
            rad_sq += diff * diff;
        }
        if (rad_sq > max_rad_sq) max_rad_sq = rad_sq;
    }

    auto ceil_f32 = [](double x) noexcept -> float {
        if (!std::isfinite(x) || x < 0.0) return std::numeric_limits<float>::infinity();
        float f = static_cast<float>(x);
        if (static_cast<double>(f) < x) {
            f = std::nextafter(f, std::numeric_limits<float>::infinity());
        }
        return f;
    };

    out_summary.radius_l2   = ceil_f32(std::sqrt(max_rad_sq));
    out_summary.max_norm_l2 = ceil_f32(std::sqrt(max_norm_sq));
    out_summary.eps_i4_max  = ceil_f32(std::sqrt(max_eps_sq));
    out_summary.flags       = flags;
}

// Public entry: builds the block summary and registers the write for the W49 superblock cache (the
// array base is recovered as &out_summary - block_idx * 576, i.e. the array the engine passes to query_*).
inline void build_block_summary_i4(const uint8_t* idx_k_base,
                                   int64_t total_tokens,
                                   int64_t block_idx,
                                   int32_t block_size,
                                   Avx512BlockSummary& out_summary,
                                   bool is_vaulted = false) noexcept {
    build_block_summary_i4_impl(idx_k_base, total_tokens, block_idx, block_size, out_summary, is_vaulted);
    super_detail::register_child_write(&out_summary, block_idx);
}

// Build all block summaries for a layer's idx_k buffer (optional single-threaded helper).
inline void build_all_block_summaries_i4(const uint8_t* idx_k_base,
                                         int64_t total_tokens,
                                         int32_t block_size,
                                         Avx512BlockSummary* out_summaries,
                                         const uint8_t* block_vaulted_flags = nullptr) noexcept {
    if (idx_k_base == nullptr || out_summaries == nullptr || total_tokens <= 0 || block_size <= 0) {
        return;
    }
    const int64_t n_blocks = (total_tokens + block_size - 1) / block_size;
    for (int64_t b = 0; b < n_blocks; ++b) {
        const bool vaulted = (block_vaulted_flags != nullptr) && (block_vaulted_flags[b] != 0);
        build_block_summary_i4(idx_k_base, total_tokens, b, block_size, out_summaries[b], vaulted);
    }
}

// ============================================================================
// Lock-Free GPU <-> CPU Pinned Doorbell Slot (Cache-Line Isolated)
// Contract: GPU writes 1 KiB q_idx (FP16 [4, 128]) + iw_scaled[4], rings
//           seq_gpu_to_cpu; CPU reads, runs 0-FN SID-Cache indexer, writes
//           8 KiB top_idx[2048], rings seq_cpu_to_gpu.
// ============================================================================
struct alignas(64) DoorbellSlot {
    std::atomic<uint64_t> seq_gpu_to_cpu{0};
    std::atomic<uint64_t> seq_cpu_to_gpu{0};
    int32_t  layer_id       = 0;
    int32_t  seq_len        = 0;
    int32_t  n_blocks       = 0;
    int32_t  top_k          = kTopKDefault;
    uint32_t top_count      = 0;
    uint32_t active_blocks  = 0;
    uint32_t skipped_blocks = 0;
    uint32_t reserved       = 0;
    float    tau_lb         = 0.0f;
    float    q_norm_max     = 0.0f;

    alignas(64) uint16_t q_idx_fp16[kNumHeads * kHeadDim]{}; // exactly 1 KiB (1024 B)
    alignas(64) float    iw_scaled[kNumHeads]{};             // 16 B
    alignas(64) int32_t  top_idx[kTopKDefault]{};            // exactly 8 KiB (8192 B)
    alignas(64) float    top_scores[kTopKDefault]{};         // optional 8 KiB

    // Producer (GPU side or host shim) publishes a query.
    void publish_query(int32_t layer,
                       int32_t seq_length,
                       int32_t num_blocks,
                       int32_t k,
                       const float q_f32[kNumHeads * kHeadDim],
                       const float weights[kNumHeads]) noexcept {
        layer_id = layer;
        seq_len  = seq_length;
        n_blocks = num_blocks;
        top_k    = k;
        float max_n = 0.0f;
        for (int h = 0; h < kNumHeads; ++h) {
            iw_scaled[h] = weights[h];
            double sq = 0.0;
            for (int d = 0; d < kHeadDim; ++d) {
                const float v = q_f32[h * kHeadDim + d];
                q_idx_fp16[h * kHeadDim + d] = f32_to_fp16_bits(v);
                sq += static_cast<double>(v) * static_cast<double>(v);
            }
            const float n = static_cast<float>(std::sqrt(sq));
            if (n > max_n) max_n = n;
        }
        q_norm_max = max_n;
        seq_gpu_to_cpu.fetch_add(1, std::memory_order_release);
    }

    // Check whether a new query sequence number is waiting.
    bool has_pending_query(uint64_t last_seen_seq) const noexcept {
        return seq_gpu_to_cpu.load(std::memory_order_acquire) != last_seen_seq;
    }

    // Decode inline 1 KiB FP16 query to caller FP32 buffer.
    void unpack_query_f32(float out_q[kNumHeads * kHeadDim]) const noexcept {
        for (int i = 0; i < kNumHeads * kHeadDim; ++i) {
            out_q[i] = fp16_bits_to_f32(q_idx_fp16[i]);
        }
    }

    // Consumer (CPU side) signals completion after writing top_idx/top_scores.
    void signal_result_ready(uint32_t count,
                             uint32_t active_blks,
                             uint32_t skipped_blks,
                             float tau) noexcept {
        top_count      = count;
        active_blocks  = active_blks;
        skipped_blocks = skipped_blks;
        tau_lb         = tau;
        seq_cpu_to_gpu.fetch_add(1, std::memory_order_release);
    }

    bool has_new_result(uint64_t last_seen_done) const noexcept {
        return seq_cpu_to_gpu.load(std::memory_order_acquire) != last_seen_done;
    }
};

// ============================================================================
// Prepared Query (Stack-Allocated, Zero Heap Allocation!)
// Pre-permutes q into even/odd halves for shuffle-free AVX-512 & VPDPBUSD.
// ============================================================================
struct alignas(64) PreparedQuery {
    // Original FP32 query [h][d] and signed weights
    float  q_raw[kNumHeads][kHeadDim]{};
    float  w[kNumHeads]{};
    double q_norm[kNumHeads]{};
    // Exact 4x4 Gram matrix G[h][k] = w[h] * w[k] * dot(q[h], q[k]) in FP64
    // for O(1) Stage-1 joint signed-ReLU norm evaluation (500x faster than O(D)!).
    double wq_gram[kNumHeads][kNumHeads]{};
    double wq_gram_abs_bound[kNumHeads][kNumHeads]{};

    // Permuted FP32 for ExactF32 AVX-512 (zero lane-crossing shuffles in inner loop):
    //   q_lo[h][g][i] = q_raw[h][g*32 + 2*i + 0]
    //   q_hi[h][g][i] = q_raw[h][g*32 + 2*i + 1]
    alignas(64) float q_lo[kNumHeads][kNumGroups][16]{};
    alignas(64) float q_hi[kNumHeads][kNumGroups][16]{};

    // Precomputed 16-subset (empty + 15 non-empty subsets S subseteq {0,1,2,3})
    // vectors for Opus 5.6 Teilmengen-Schranke in a single 512-bit ZMM register:
    //   sub_norm[t]      >= ||sum_{h in T} w_h * q_h||_2  (FP64 -> ceil FP32)
    //   sub_qnorm_sum[t] >= sum_{h in T} |w_h| * ||q_h||_2 (Higham gamma_128 slack)
    //   sub_w[h][t]       = ((t >> h) & 1) ? w[h] : 0.0f
    //   sub_w_abs[h][t]   = ((t >> h) & 1) ? |w[h]| : 0.0f
    alignas(64) float sub_norm[16]{};
    alignas(64) float sub_qnorm_sum[16]{};
    alignas(64) float sub_w[kNumHeads][16]{};
    alignas(64) float sub_w_abs[kNumHeads][16]{};
    float   q_norm_f32[kNumHeads]{};
    float   w_abs_qnorm_sum = 0.0f;
    float   w_abs_max = 0.0f;
    int32_t neg_heads[kNumHeads]{};
    int32_t pos_heads[kNumHeads]{};
    int32_t n_neg_heads = 0;
    int32_t n_pos_heads = 0;
    bool    has_neg_weight = false;

    // Quantized INT8 for VPDPBUSD (_mm512_dpbusd_epi32) fast path:
    //   q_i8_lo[h][g*16 + i] = round(q_lo[h][g][i] / q_i8_scale[h])
    //   q_i8_hi[h][g*16 + i] = round(q_hi[h][g][i] / q_i8_scale[h])
    //   q_i8_bias[h][g]      = -7.5 * sum_{d in g} (q_i8_scale[h] * q_i8[h][d])
    //   q_i8_err_l1[h][g]    = sum_{d in g} |q_raw[h][d] - q_i8_scale[h] * q_i8[h][d]|
    alignas(64) int8_t q_i8_lo[kNumHeads][kPackedBytes]{};
    alignas(64) int8_t q_i8_hi[kNumHeads][kPackedBytes]{};
    float  q_i8_scale[kNumHeads]{};
    float  q_i8_bias[kNumHeads][kNumGroups]{};
    double q_i8_err_l1[kNumHeads][kNumGroups]{};
    alignas(16) float q_i8_err_l1_f32[kNumGroups][kNumHeads]{}; // [g][h] transposed for XMM FMA

    bool all_finite = true;
};

inline float ceil_f32_safe(double x) noexcept {
    if (!std::isfinite(x) || x < 0.0) return std::numeric_limits<float>::infinity();
    float f = static_cast<float>(x);
    if (static_cast<double>(f) < x) {
        f = std::nextafter(f, std::numeric_limits<float>::infinity());
    }
    return f;
}

inline void prepare_query(const float* q_in,
                          const float* iw_scaled,
                          PreparedQuery& pq) noexcept {
    pq.all_finite = true;
    pq.n_neg_heads = 0;
    pq.n_pos_heads = 0;
    pq.has_neg_weight = false;
    pq.w_abs_max = 0.0f;
    double wq_sum_all = 0.0;

    for (int h = 0; h < kNumHeads; ++h) {
        const float wh = iw_scaled[h];
        pq.w[h] = wh;
        if (!std::isfinite(wh)) {
            pq.all_finite = false;
        } else {
            const float aw = std::fabs(wh);
            if (aw > pq.w_abs_max) pq.w_abs_max = aw;
            if (wh < 0.0f) {
                pq.neg_heads[pq.n_neg_heads++] = h;
                pq.has_neg_weight = true;
            } else if (wh > 0.0f) {
                pq.pos_heads[pq.n_pos_heads++] = h;
            }
        }

        double q_sq = 0.0;
        float amax = 0.0f;
        const float* qh = q_in + static_cast<size_t>(h) * kHeadDim;
        for (int d = 0; d < kHeadDim; ++d) {
            const float v = qh[d];
            pq.q_raw[h][d] = v;
            if (!std::isfinite(v)) {
                pq.all_finite = false;
            } else {
                q_sq += static_cast<double>(v) * static_cast<double>(v);
                const float av = std::fabs(v);
                if (av > amax) amax = av;
            }
        }
        const double qn = std::sqrt(q_sq);
        pq.q_norm[h] = qn;
        pq.q_norm_f32[h] = ceil_f32_safe(qn * (1.0 + 1e-7));
        if (!std::isfinite(qn) || !std::isfinite(pq.q_norm_f32[h])) {
            pq.all_finite = false;
        } else if (std::isfinite(wh)) {
            wq_sum_all += std::fabs(static_cast<double>(wh)) * qn;
        }

        for (int g = 0; g < kNumGroups; ++g) {
            const int base = g * kGroupSize;
            for (int i = 0; i < 16; ++i) {
                pq.q_lo[h][g][i] = pq.q_raw[h][base + 2 * i + 0];
                pq.q_hi[h][g][i] = pq.q_raw[h][base + 2 * i + 1];
            }
        }

        // Quantize head h for VPDPBUSD signed i8 * unsigned u4 (0..15)
        const float sc = (amax > 0.0f && std::isfinite(amax)) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        pq.q_i8_scale[h] = sc;

        for (int g = 0; g < kNumGroups; ++g) {
            const int base = g * kGroupSize;
            double sum_qhat = 0.0;
            double err_l1   = 0.0;
            for (int i = 0; i < 16; ++i) {
                const float vlo = pq.q_raw[h][base + 2 * i + 0];
                const float vhi = pq.q_raw[h][base + 2 * i + 1];
                int qlo = (sc > 0.0f) ? static_cast<int>(std::lrint(vlo * inv_sc)) : 0;
                int qhi = (sc > 0.0f) ? static_cast<int>(std::lrint(vhi * inv_sc)) : 0;
                qlo = std::max(-127, std::min(127, qlo));
                qhi = std::max(-127, std::min(127, qhi));
                pq.q_i8_lo[h][g * 16 + i] = static_cast<int8_t>(qlo);
                pq.q_i8_hi[h][g * 16 + i] = static_cast<int8_t>(qhi);

                const double qh_lo = static_cast<double>(sc) * static_cast<double>(qlo);
                const double qh_hi = static_cast<double>(sc) * static_cast<double>(qhi);
                sum_qhat += qh_lo + qh_hi;
                err_l1 += std::fabs(static_cast<double>(vlo) - qh_lo)
                        + std::fabs(static_cast<double>(vhi) - qh_hi);
            }
            pq.q_i8_bias[h][g]   = static_cast<float>(-7.5 * sum_qhat);
            pq.q_i8_err_l1[h][g] = err_l1;
            pq.q_i8_err_l1_f32[g][h] = ceil_f32_safe(err_l1 * (1.0 + 1e-6));
        }
    }

    pq.w_abs_qnorm_sum = ceil_f32_safe(wq_sum_all * (1.0 + 1e-7));
    if (!std::isfinite(pq.w_abs_qnorm_sum)) pq.all_finite = false;

    // Precompute exact 4x4 signed Gram matrix in FP64 (once per query).
    for (int h = 0; h < kNumHeads; ++h) {
        const double wh = static_cast<double>(pq.w[h]);
        for (int k = h; k < kNumHeads; ++k) {
            const double wk = static_cast<double>(pq.w[k]);
            double dot_hk = 0.0;
            if (pq.all_finite) {
                for (int d = 0; d < kHeadDim; ++d) {
                    dot_hk += static_cast<double>(pq.q_raw[h][d]) *
                              static_cast<double>(pq.q_raw[k][d]);
                }
            }
            const double g_val = wh * wk * dot_hk;
            const double g_abs = std::fabs(wh * wk) * pq.q_norm[h] * pq.q_norm[k];
            pq.wq_gram[h][k] = g_val;
            pq.wq_gram[k][h] = g_val;
            pq.wq_gram_abs_bound[h][k] = g_abs;
            pq.wq_gram_abs_bound[k][h] = g_abs;
        }
    }

    // Precompute 16-subset (empty + 15 non-empty) exact combined norms ||sum_{h in T} w_h q_h||_2
    // directly in FP64 (immune to Gram-matrix cancellation) for AVX-512 Teilmengen-Schranke!
    for (int h = 0; h < kNumHeads; ++h) {
        const float wh = pq.w[h];
        const float aw = std::fabs(wh);
        for (int t = 0; t < 16; ++t) {
            const bool in_t = ((t >> h) & 1) != 0;
            pq.sub_w[h][t]     = in_t ? wh : 0.0f;
            pq.sub_w_abs[h][t] = in_t ? aw : 0.0f;
        }
    }
    pq.sub_norm[0]      = 0.0f;
    pq.sub_qnorm_sum[0] = 0.0f;
    if (pq.all_finite) {
        for (int t = 1; t < 16; ++t) {
            double qns = 0.0;
            double n2  = 0.0;
            double wq_vec[kHeadDim]{};
            for (int h = 0; h < kNumHeads; ++h) {
                if (!((t >> h) & 1)) continue;
                const double wh = static_cast<double>(pq.w[h]);
                qns += std::fabs(wh) * pq.q_norm[h];
                for (int d = 0; d < kHeadDim; ++d) {
                    wq_vec[d] += wh * static_cast<double>(pq.q_raw[h][d]);
                }
            }
            for (int d = 0; d < kHeadDim; ++d) {
                n2 += wq_vec[d] * wq_vec[d];
            }
            const double sn = std::sqrt(std::max(0.0, n2)) * (1.0 + 1e-7) + 1e-12 * qns;
            const float sn_f  = ceil_f32_safe(sn);
            const float qns_f = ceil_f32_safe(qns * (1.0 + 1e-7));
            if (!std::isfinite(sn_f) || !std::isfinite(qns_f)) {
                pq.all_finite = false;
                pq.sub_norm[t]      = std::numeric_limits<float>::infinity();
                pq.sub_qnorm_sum[t] = std::numeric_limits<float>::infinity();
            } else {
                pq.sub_norm[t]      = sn_f;
                pq.sub_qnorm_sum[t] = qns_f;
            }
        }
    } else {
        for (int t = 1; t < 16; ++t) {
            pq.sub_norm[t]      = std::numeric_limits<float>::infinity();
            pq.sub_qnorm_sum[t] = std::numeric_limits<float>::infinity();
        }
    }
}

// ============================================================================
// Single-Row Scorers (Scalar Reference, Exact AVX-512 FP32, AVX-512 VPDPBUSD)
// ============================================================================
inline float score_row_scalar(const float* q_raw,
                              const float* iw_scaled,
                              const uint8_t row[kRowBytesI4]) noexcept {
    float g_sc[kNumGroups];
    for (int g = 0; g < kNumGroups; ++g) {
        uint16_t h_sc = 0;
        std::memcpy(&h_sc, row + kPackedBytes + g * 2, sizeof(uint16_t));
        g_sc[g] = fp16_bits_to_f32(h_sc);
    }

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const float* q0 = q_raw + 0 * kHeadDim;
    const float* q1 = q_raw + 1 * kHeadDim;
    const float* q2 = q_raw + 2 * kHeadDim;
    const float* q3 = q_raw + 3 * kHeadDim;

    for (int g = 0; g < kNumGroups; ++g) {
        const float sc = g_sc[g];
        const int base = g * kGroupSize;
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        for (int i = 0; i < kGroupSize; i += 2) {
            const uint8_t b = row[(base + i) >> 1];
            const float k0 = (static_cast<float>(b & 0x0Fu) - 7.5f) * sc;
            const float k1 = (static_cast<float>((b >> 4) & 0x0Fu) - 7.5f) * sc;
            g0 += q0[base + i] * k0 + q0[base + i + 1] * k1;
            g1 += q1[base + i] * k0 + q1[base + i + 1] * k1;
            g2 += q2[base + i] * k0 + q2[base + i + 1] * k1;
            g3 += q3[base + i] * k0 + q3[base + i + 1] * k1;
        }
        d0 += g0;
        d1 += g1;
        d2 += g2;
        d3 += g3;
    }

    return iw_scaled[0] * (d0 > 0.0f ? d0 : 0.0f)
         + iw_scaled[1] * (d1 > 0.0f ? d1 : 0.0f)
         + iw_scaled[2] * (d2 > 0.0f ? d2 : 0.0f)
         + iw_scaled[3] * (d3 > 0.0f ? d3 : 0.0f);
}

#if NEMOCHONK_HAS_AVX512_IDX
// Fast 4-vector horizontal sum: returns [sum(a), sum(b), sum(c), sum(d)] in one __m128.
inline __m128 hsum4_ps(__m512 a, __m512 b, __m512 c, __m512 d) noexcept {
    const __m256 a2 = _mm256_add_ps(_mm512_castps512_ps256(a), _mm512_extractf32x8_ps(a, 1));
    const __m256 b2 = _mm256_add_ps(_mm512_castps512_ps256(b), _mm512_extractf32x8_ps(b, 1));
    const __m256 c2 = _mm256_add_ps(_mm512_castps512_ps256(c), _mm512_extractf32x8_ps(c, 1));
    const __m256 d2 = _mm256_add_ps(_mm512_castps512_ps256(d), _mm512_extractf32x8_ps(d, 1));
    const __m128 a1 = _mm_add_ps(_mm256_castps256_ps128(a2), _mm256_extractf128_ps(a2, 1));
    const __m128 b1 = _mm_add_ps(_mm256_castps256_ps128(b2), _mm256_extractf128_ps(b2, 1));
    const __m128 c1 = _mm_add_ps(_mm256_castps256_ps128(c2), _mm256_extractf128_ps(c2, 1));
    const __m128 d1 = _mm_add_ps(_mm256_castps256_ps128(d2), _mm256_extractf128_ps(d2, 1));
    const __m128 t0 = _mm_unpacklo_ps(a1, b1);
    const __m128 t1 = _mm_unpackhi_ps(a1, b1);
    const __m128 t2 = _mm_unpacklo_ps(c1, d1);
    const __m128 t3 = _mm_unpackhi_ps(c1, d1);
    const __m128 r0 = _mm_movelh_ps(t0, t2);
    const __m128 r1 = _mm_movehl_ps(t2, t0);
    const __m128 r2 = _mm_movelh_ps(t1, t3);
    const __m128 r3 = _mm_movehl_ps(t3, t1);
    return _mm_add_ps(_mm_add_ps(r0, r1), _mm_add_ps(r2, r3));
}
#endif

inline float score_row_exact_avx512(const PreparedQuery& pq,
                                    const uint8_t row[kRowBytesI4]) noexcept {
#if NEMOCHONK_HAS_AVX512_IDX
    // Convert all 4 FP16 group scales in one F16C instruction.
    uint64_t sc_bits = 0;
    std::memcpy(&sc_bits, row + kPackedBytes, sizeof(uint64_t));
    alignas(16) float g_sc[4];
    _mm_store_ps(g_sc, _mm_cvtph_ps(_mm_cvtsi64_si128(static_cast<int64_t>(sc_bits))));

    const __m512i mask0f = _mm512_set1_epi32(0x0F);
    const __m512  v75    = _mm512_set1_ps(7.5f);

    // Accumulate all 4 groups in full 512-bit ZMMs before reducing ONCE per head (2x faster on Zen 4!).
    // Bit-identical to score_block_exact_avx512.
    __m512 vd0 = _mm512_setzero_ps();
    __m512 vd1 = _mm512_setzero_ps();
    __m512 vd2 = _mm512_setzero_ps();
    __m512 vd3 = _mm512_setzero_ps();
    for (int g = 0; g < kNumGroups; ++g) {
        const __m128i b16  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + g * 16));
        const __m512i u32  = _mm512_cvtepu8_epi32(b16);
        const __m512  vsc  = _mm512_set1_ps(g_sc[g]);
        const __m512  k_lo = _mm512_mul_ps(
            _mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_and_si512(u32, mask0f)), v75), vsc);
        const __m512  k_hi = _mm512_mul_ps(
            _mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_srli_epi32(u32, 4)), v75), vsc);

        vd0 = _mm512_fmadd_ps(_mm512_load_ps(pq.q_lo[0][g]), k_lo,
              _mm512_fmadd_ps(_mm512_load_ps(pq.q_hi[0][g]), k_hi, vd0));
        vd1 = _mm512_fmadd_ps(_mm512_load_ps(pq.q_lo[1][g]), k_lo,
              _mm512_fmadd_ps(_mm512_load_ps(pq.q_hi[1][g]), k_hi, vd1));
        vd2 = _mm512_fmadd_ps(_mm512_load_ps(pq.q_lo[2][g]), k_lo,
              _mm512_fmadd_ps(_mm512_load_ps(pq.q_hi[2][g]), k_hi, vd2));
        vd3 = _mm512_fmadd_ps(_mm512_load_ps(pq.q_lo[3][g]), k_lo,
              _mm512_fmadd_ps(_mm512_load_ps(pq.q_hi[3][g]), k_hi, vd3));
    }

    const __m128 acc_d = hsum4_ps(vd0, vd1, vd2, vd3);
    const __m128 r     = _mm_mul_ps(_mm_loadu_ps(pq.w), _mm_max_ps(_mm_setzero_ps(), acc_d));
    const __m128 s1    = _mm_add_ps(r, _mm_movehl_ps(r, r));
    const __m128 s2    = _mm_add_ss(s1, _mm_shuffle_ps(s1, s1, 1));
    return _mm_cvtss_f32(s2);
#else
    return score_row_scalar(&pq.q_raw[0][0], pq.w, row);
#endif
}

// Fast single-row VPDPBUSD (_mm512_dpbusd_epi32) scorer:
//   - When out_ub == nullptr: returns approximate signed ReLU score.
//   - When out_ub != nullptr: also writes a mathematically certified 0-FN upper bound
//     accounting for per-head INT8 query quantization error!
inline float score_row_vnni_dpbusd(const PreparedQuery& pq,
                                   const uint8_t row[kRowBytesI4],
                                   float* out_ub = nullptr) noexcept {
#if NEMOCHONK_HAS_AVX512_VNNI_IDX
    uint64_t sc_bits = 0;
    std::memcpy(&sc_bits, row + kPackedBytes, sizeof(uint64_t));
    const __m128 sc_f4 = _mm_cvtph_ps(_mm_cvtsi64_si128(static_cast<int64_t>(sc_bits)));
    // Broadcast 4 group scales across the 16 int32 lanes: [g0*4, g1*4, g2*4, g3*4]
    const __m512i g_idx = _mm512_set_epi32(3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0);
    const __m512  sc16  = _mm512_permutexvar_ps(g_idx, _mm512_castps128_ps512(sc_f4));

    // Single 64-byte load of all 128 packed 4-bit nibbles (unsigned 0..15)!
    const __m512i bytes  = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(row));
    const __m512i mask0f = _mm512_set1_epi8(0x0F);
    const __m512i nib_lo = _mm512_and_si512(bytes, mask0f);
    const __m512i nib_hi = _mm512_and_si512(_mm512_srli_epi16(bytes, 4), mask0f);

    alignas(16) float g_sc[4];
    _mm_store_ps(g_sc, sc_f4);

    float approx_total = 0.0f;
    double ub_total = 0.0;
    bool nonfinite_sc = false;
    if (out_ub != nullptr) {
        for (int g = 0; g < kNumGroups; ++g) {
            if (!std::isfinite(g_sc[g]) || g_sc[g] < 0.0f) {
                nonfinite_sc = true;
                break;
            }
        }
    }

    for (int h = 0; h < kNumHeads; ++h) {
        const __m512i ql = _mm512_load_si512(reinterpret_cast<const __m512i*>(pq.q_i8_lo[h]));
        const __m512i qh = _mm512_load_si512(reinterpret_cast<const __m512i*>(pq.q_i8_hi[h]));
        __m512i acc = _mm512_setzero_si512();
        acc = _mm512_dpbusd_epi32(acc, nib_lo, ql);
        acc = _mm512_dpbusd_epi32(acc, nib_hi, qh);

        const float dot_raw = _mm512_reduce_add_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(acc), sc16));
        const float bias = pq.q_i8_bias[h][0] * g_sc[0]
                         + pq.q_i8_bias[h][1] * g_sc[1]
                         + pq.q_i8_bias[h][2] * g_sc[2]
                         + pq.q_i8_bias[h][3] * g_sc[3];
        const float dot_h = dot_raw * pq.q_i8_scale[h] + bias;
        approx_total += pq.w[h] * (dot_h > 0.0f ? dot_h : 0.0f);

        if (out_ub != nullptr && !nonfinite_sc) {
            double err_g = 0.0;
            for (int g = 0; g < kNumGroups; ++g) {
                err_g += static_cast<double>(g_sc[g]) * pq.q_i8_err_l1[h][g];
            }
            const double dh = static_cast<double>(dot_h);
            const double delta = (7.5 * err_g + 1e-4 * (std::fabs(dh) + 1.0)) * (1.0 + 1e-5);
            if (pq.w[h] >= 0.0f) {
                ub_total += static_cast<double>(pq.w[h]) * std::max(0.0, dh + delta);
            } else {
                ub_total += static_cast<double>(pq.w[h]) * std::max(0.0, dh - delta);
            }
        }
    }

    if (out_ub != nullptr) {
        if (nonfinite_sc || !pq.all_finite || !std::isfinite(ub_total)) {
            *out_ub = std::numeric_limits<float>::infinity();
        } else {
            float u = static_cast<float>(ub_total);
            if (static_cast<double>(u) < ub_total) {
                u = std::nextafter(u, std::numeric_limits<float>::infinity());
            }
            *out_ub = u;
        }
    }
    return approx_total;
#else
    // Scalar fallback for VPDPBUSD path: exact signed i8 * u4 math.
    float g_sc[kNumGroups];
    bool nonfinite_sc = false;
    for (int g = 0; g < kNumGroups; ++g) {
        uint16_t h_sc = 0;
        std::memcpy(&h_sc, row + kPackedBytes + g * 2, sizeof(uint16_t));
        g_sc[g] = fp16_bits_to_f32(h_sc);
        if (!std::isfinite(g_sc[g]) || g_sc[g] < 0.0f) nonfinite_sc = true;
    }
    float approx_total = 0.0f;
    double ub_total = 0.0;
    for (int h = 0; h < kNumHeads; ++h) {
        float dot_raw = 0.0f;
        float bias = 0.0f;
        double err_g = 0.0;
        for (int g = 0; g < kNumGroups; ++g) {
            int32_t gacc = 0;
            for (int i = 0; i < 16; ++i) {
                const uint8_t b = row[g * 16 + i];
                const int32_t nlo = static_cast<int32_t>(b & 0x0Fu);
                const int32_t nhi = static_cast<int32_t>((b >> 4) & 0x0Fu);
                gacc += nlo * static_cast<int32_t>(pq.q_i8_lo[h][g * 16 + i]);
                gacc += nhi * static_cast<int32_t>(pq.q_i8_hi[h][g * 16 + i]);
            }
            dot_raw += static_cast<float>(gacc) * g_sc[g];
            bias += pq.q_i8_bias[h][g] * g_sc[g];
            err_g += static_cast<double>(g_sc[g]) * pq.q_i8_err_l1[h][g];
        }
        const float dot_h = dot_raw * pq.q_i8_scale[h] + bias;
        approx_total += pq.w[h] * (dot_h > 0.0f ? dot_h : 0.0f);
        if (out_ub != nullptr && !nonfinite_sc) {
            const double dh = static_cast<double>(dot_h);
            const double delta = (7.5 * err_g + 1e-4 * (std::fabs(dh) + 1.0)) * (1.0 + 1e-5);
            if (pq.w[h] >= 0.0f) {
                ub_total += static_cast<double>(pq.w[h]) * std::max(0.0, dh + delta);
            } else {
                ub_total += static_cast<double>(pq.w[h]) * std::max(0.0, dh - delta);
            }
        }
    }
    if (out_ub != nullptr) {
        if (nonfinite_sc || !pq.all_finite || !std::isfinite(ub_total)) {
            *out_ub = std::numeric_limits<float>::infinity();
        } else {
            float u = static_cast<float>(ub_total);
            if (static_cast<double>(u) < ub_total) {
                u = std::nextafter(u, std::numeric_limits<float>::infinity());
            }
            *out_ub = u;
        }
    }
    return approx_total;
#endif
}

// Single-pass batch scorer for ExactF32 (up to kBlockSize = 256 tokens).
// Streams each 72 B row exactly ONCE with register-only FP16 scale broadcast,
// fmadd-fused (u - 7.5) * sc dequant, 8-row prefetching, and bit-identical hsum4_ps.
inline void score_block_exact_avx512(const PreparedQuery& pq,
                                     const uint8_t* block_rows,
                                     int32_t count,
                                     float* out_scores) noexcept {
#if NEMOCHONK_HAS_AVX512_IDX
    if (count <= 0) return;
    const __m512i mask0f = _mm512_set1_epi32(0x0F);
    const __m512  vn75   = _mm512_set1_ps(-7.5f);
    const __m128  vw     = _mm_loadu_ps(pq.w);
    const __m128  vz     = _mm_setzero_ps();

    const uint8_t* row = block_rows;
    for (int32_t t = 0; t < count; ++t, row += kRowBytesI4) {
#if defined(__GNUC__) || defined(__clang__)
        if (t + 8 < count) __builtin_prefetch(row + 8 * kRowBytesI4, 0, 1);
#endif
        uint64_t sc_bits = 0;
        std::memcpy(&sc_bits, row + kPackedBytes, sizeof(uint64_t));
        const __m128 sc4 = _mm_cvtph_ps(_mm_cvtsi64_si128(static_cast<int64_t>(sc_bits)));

        __m512 vd0 = _mm512_setzero_ps();
        __m512 vd1 = _mm512_setzero_ps();
        __m512 vd2 = _mm512_setzero_ps();
        __m512 vd3 = _mm512_setzero_ps();

        auto accum_group = [&](int g, const __m512& vsc) noexcept {
            const __m128i b16  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + g * 16));
            const __m512i u32  = _mm512_cvtepu8_epi32(b16);
            const __m512  vb   = _mm512_mul_ps(vn75, vsc);
            const __m512  k_lo = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_and_si512(u32, mask0f)), vsc, vb);
            const __m512  k_hi = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_srli_epi32(u32, 4)), vsc, vb);
            vd0 = _mm512_fmadd_ps(_mm512_load_ps(pq.q_lo[0][g]), k_lo,
                  _mm512_fmadd_ps(_mm512_load_ps(pq.q_hi[0][g]), k_hi, vd0));
            vd1 = _mm512_fmadd_ps(_mm512_load_ps(pq.q_lo[1][g]), k_lo,
                  _mm512_fmadd_ps(_mm512_load_ps(pq.q_hi[1][g]), k_hi, vd1));
            vd2 = _mm512_fmadd_ps(_mm512_load_ps(pq.q_lo[2][g]), k_lo,
                  _mm512_fmadd_ps(_mm512_load_ps(pq.q_hi[2][g]), k_hi, vd2));
            vd3 = _mm512_fmadd_ps(_mm512_load_ps(pq.q_lo[3][g]), k_lo,
                  _mm512_fmadd_ps(_mm512_load_ps(pq.q_hi[3][g]), k_hi, vd3));
        };
        accum_group(0, _mm512_broadcastss_ps(sc4));
        accum_group(1, _mm512_broadcastss_ps(_mm_shuffle_ps(sc4, sc4, 0x55)));
        accum_group(2, _mm512_broadcastss_ps(_mm_shuffle_ps(sc4, sc4, 0xAA)));
        accum_group(3, _mm512_broadcastss_ps(_mm_shuffle_ps(sc4, sc4, 0xFF)));

        const __m128 acc_d = hsum4_ps(vd0, vd1, vd2, vd3);
        const __m128 r     = _mm_mul_ps(vw, _mm_max_ps(vz, acc_d));
        const __m128 s1    = _mm_add_ps(r, _mm_movehl_ps(r, r));
        const __m128 s2    = _mm_add_ss(s1, _mm_shuffle_ps(s1, s1, 1));
        out_scores[t] = _mm_cvtss_f32(s2);
    }
#else
    for (int32_t t = 0; t < count; ++t) {
        out_scores[t] = score_row_scalar(&pq.q_raw[0][0], pq.w,
                                         block_rows + static_cast<size_t>(t) * kRowBytesI4);
    }
#endif
}

// Multi-query ExactF32 block scorer (NQ = 1..4): unpacks each 72 B row ONCE and
// keeps k_lo/k_hi in ZMM registers across all NQ queries, amortizing DRAM reads NQ x!
template <int NQ>
inline void score_block_multi_exact_avx512(const PreparedQuery* const* pqs,
                                           const uint8_t* block_rows,
                                           int32_t count,
                                           float* out_scores_stride_blk) noexcept {
    static_assert(NQ >= 1 && NQ <= 4, "NQ must be in [1, 4]");
#if NEMOCHONK_HAS_AVX512_IDX
    if (count <= 0) return;
    if constexpr (NQ == 1) {
        score_block_exact_avx512(*pqs[0], block_rows, count, out_scores_stride_blk);
        return;
    } else {
        const __m512i mask0f = _mm512_set1_epi32(0x0F);
        const __m512  v75    = _mm512_set1_ps(7.5f);
        const __m128  vz     = _mm_setzero_ps();
        __m128 vw[NQ];
        for (int i = 0; i < NQ; ++i) vw[i] = _mm_loadu_ps(pqs[i]->w);

        const uint8_t* row = block_rows;
        for (int32_t t = 0; t < count; ++t, row += kRowBytesI4) {
#if defined(__GNUC__) || defined(__clang__)
            if (t + 8 < count) {
                __builtin_prefetch(row + 8 * kRowBytesI4, 0, 1);
                __builtin_prefetch(row + 8 * kRowBytesI4 + 64, 0, 1);
            }
#endif
            uint64_t sc_bits = 0;
            std::memcpy(&sc_bits, row + kPackedBytes, sizeof(uint64_t));
            const __m128 sc4 = _mm_cvtph_ps(_mm_cvtsi64_si128(static_cast<int64_t>(sc_bits)));

            __m512 vd[NQ][kNumHeads];
            for (int i = 0; i < NQ; ++i) {
                vd[i][0] = _mm512_setzero_ps();
                vd[i][1] = _mm512_setzero_ps();
                vd[i][2] = _mm512_setzero_ps();
                vd[i][3] = _mm512_setzero_ps();
            }

            auto accum_g = [&](int g, const __m512& vsc) noexcept {
                const __m128i b16  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + g * 16));
                const __m512i u32  = _mm512_cvtepu8_epi32(b16);
                const __m512  k_lo = _mm512_mul_ps(
                    _mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_and_si512(u32, mask0f)), v75), vsc);
                const __m512  k_hi = _mm512_mul_ps(
                    _mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_srli_epi32(u32, 4)), v75), vsc);
                for (int i = 0; i < NQ; ++i) {
                    const PreparedQuery& pq = *pqs[i];
                    vd[i][0] = _mm512_fmadd_ps(_mm512_load_ps(pq.q_lo[0][g]), k_lo,
                               _mm512_fmadd_ps(_mm512_load_ps(pq.q_hi[0][g]), k_hi, vd[i][0]));
                    vd[i][1] = _mm512_fmadd_ps(_mm512_load_ps(pq.q_lo[1][g]), k_lo,
                               _mm512_fmadd_ps(_mm512_load_ps(pq.q_hi[1][g]), k_hi, vd[i][1]));
                    vd[i][2] = _mm512_fmadd_ps(_mm512_load_ps(pq.q_lo[2][g]), k_lo,
                               _mm512_fmadd_ps(_mm512_load_ps(pq.q_hi[2][g]), k_hi, vd[i][2]));
                    vd[i][3] = _mm512_fmadd_ps(_mm512_load_ps(pq.q_lo[3][g]), k_lo,
                               _mm512_fmadd_ps(_mm512_load_ps(pq.q_hi[3][g]), k_hi, vd[i][3]));
                }
            };
            accum_g(0, _mm512_broadcastss_ps(sc4));
            accum_g(1, _mm512_broadcastss_ps(_mm_shuffle_ps(sc4, sc4, 0x55)));
            accum_g(2, _mm512_broadcastss_ps(_mm_shuffle_ps(sc4, sc4, 0xAA)));
            accum_g(3, _mm512_broadcastss_ps(_mm_shuffle_ps(sc4, sc4, 0xFF)));

            for (int i = 0; i < NQ; ++i) {
                const __m128 acc_d = hsum4_ps(vd[i][0], vd[i][1], vd[i][2], vd[i][3]);
                const __m128 r     = _mm_mul_ps(vw[i], _mm_max_ps(vz, acc_d));
                const __m128 s1    = _mm_add_ps(r, _mm_movehl_ps(r, r));
                const __m128 s2    = _mm_add_ss(s1, _mm_shuffle_ps(s1, s1, 1));
                out_scores_stride_blk[i * kBlockSize + t] = _mm_cvtss_f32(s2);
            }
        }
    }
#else
    for (int i = 0; i < NQ; ++i) {
        score_block_exact_avx512(*pqs[i], block_rows, count, out_scores_stride_blk + i * kBlockSize);
    }
#endif
}

// Register-pinned single-pass VPDPBUSD batch scorer (up to kBlockSize = 256 tokens).
// All 4 heads x 128 dims of quantized query stay pinned in 8 ZMM registers!
inline void score_block_vnni_approx_dpbusd(const PreparedQuery& pq,
                                           const uint8_t* block_rows,
                                           int32_t count,
                                           float* out_scores) noexcept {
#if NEMOCHONK_HAS_AVX512_VNNI_IDX
    const __m512i ql0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(pq.q_i8_lo[0]));
    const __m512i qh0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(pq.q_i8_hi[0]));
    const __m512i ql1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(pq.q_i8_lo[1]));
    const __m512i qh1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(pq.q_i8_hi[1]));
    const __m512i ql2 = _mm512_load_si512(reinterpret_cast<const __m512i*>(pq.q_i8_lo[2]));
    const __m512i qh2 = _mm512_load_si512(reinterpret_cast<const __m512i*>(pq.q_i8_hi[2]));
    const __m512i ql3 = _mm512_load_si512(reinterpret_cast<const __m512i*>(pq.q_i8_lo[3]));
    const __m512i qh3 = _mm512_load_si512(reinterpret_cast<const __m512i*>(pq.q_i8_hi[3]));

    const __m512i mask0f = _mm512_set1_epi8(0x0F);
    const __m512i g_idx  = _mm512_set_epi32(3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0);
    const __m128  bc0    = _mm_set_ps(pq.q_i8_bias[3][0], pq.q_i8_bias[2][0], pq.q_i8_bias[1][0], pq.q_i8_bias[0][0]);
    const __m128  bc1    = _mm_set_ps(pq.q_i8_bias[3][1], pq.q_i8_bias[2][1], pq.q_i8_bias[1][1], pq.q_i8_bias[0][1]);
    const __m128  bc2    = _mm_set_ps(pq.q_i8_bias[3][2], pq.q_i8_bias[2][2], pq.q_i8_bias[1][2], pq.q_i8_bias[0][2]);
    const __m128  bc3    = _mm_set_ps(pq.q_i8_bias[3][3], pq.q_i8_bias[2][3], pq.q_i8_bias[1][3], pq.q_i8_bias[0][3]);
    const __m128  vqsc   = _mm_loadu_ps(pq.q_i8_scale);
    const __m128  vw     = _mm_loadu_ps(pq.w);
    const __m128  vz     = _mm_setzero_ps();

    const uint8_t* row = block_rows;
    for (int32_t t = 0; t < count; ++t, row += kRowBytesI4) {
#if defined(__GNUC__) || defined(__clang__)
        if (t + 12 < count) {
            __builtin_prefetch(row + 12 * kRowBytesI4, 0, 1);
            __builtin_prefetch(row + 12 * kRowBytesI4 + 64, 0, 1);
        }
#endif
        uint64_t sc_bits = 0;
        std::memcpy(&sc_bits, row + kPackedBytes, sizeof(uint64_t));
        const __m128 sc_f4 = _mm_cvtph_ps(_mm_cvtsi64_si128(static_cast<int64_t>(sc_bits)));
        const __m512 sc16  = _mm512_permutexvar_ps(g_idx, _mm512_castps128_ps512(sc_f4));

        const __m512i bytes  = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(row));
        const __m512i nib_lo = _mm512_and_si512(bytes, mask0f);
        const __m512i nib_hi = _mm512_and_si512(_mm512_srli_epi16(bytes, 4), mask0f);

        __m512i a0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), nib_lo, ql0);
        a0 = _mm512_dpbusd_epi32(a0, nib_hi, qh0);
        __m512i a1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), nib_lo, ql1);
        a1 = _mm512_dpbusd_epi32(a1, nib_hi, qh1);
        __m512i a2 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), nib_lo, ql2);
        a2 = _mm512_dpbusd_epi32(a2, nib_hi, qh2);
        __m512i a3 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), nib_lo, ql3);
        a3 = _mm512_dpbusd_epi32(a3, nib_hi, qh3);

        const __m128 raw4 = hsum4_ps(
            _mm512_mul_ps(_mm512_cvtepi32_ps(a0), sc16),
            _mm512_mul_ps(_mm512_cvtepi32_ps(a1), sc16),
            _mm512_mul_ps(_mm512_cvtepi32_ps(a2), sc16),
            _mm512_mul_ps(_mm512_cvtepi32_ps(a3), sc16));

        const __m128 bi4 = _mm_fmadd_ps(
            _mm_shuffle_ps(sc_f4, sc_f4, 0xFF), bc3,
            _mm_fmadd_ps(
                _mm_shuffle_ps(sc_f4, sc_f4, 0xAA), bc2,
                _mm_fmadd_ps(
                    _mm_shuffle_ps(sc_f4, sc_f4, 0x55), bc1,
                    _mm_mul_ps(_mm_shuffle_ps(sc_f4, sc_f4, 0x00), bc0))));
        const __m128 dot4 = _mm_fmadd_ps(raw4, vqsc, bi4);
        const __m128 r    = _mm_mul_ps(vw, _mm_max_ps(vz, dot4));
        const __m128 s1   = _mm_add_ps(r, _mm_movehl_ps(r, r));
        const __m128 s2   = _mm_add_ss(s1, _mm_shuffle_ps(s1, s1, 1));
        out_scores[t] = _mm_cvtss_f32(s2);
    }
#else
    for (int32_t t = 0; t < count; ++t) {
        out_scores[t] = score_row_vnni_dpbusd(pq, block_rows + static_cast<size_t>(t) * kRowBytesI4, nullptr);
    }
#endif
}

// Multi-query VPDPBUSD approximate scorer (NQ = 1..4): reads each 72 B row ONCE,
// unpacks nib_lo/nib_hi ONCE, amortizes DRAM bandwidth across NQ verify tokens!
template <int NQ>
inline void score_block_multi_vnni_approx_dpbusd(const PreparedQuery* const* pqs,
                                                 const uint8_t* block_rows,
                                                 int32_t count,
                                                 float* out_scores_stride_blk) noexcept {
    static_assert(NQ >= 1 && NQ <= 4, "NQ must be in [1, 4]");
#if NEMOCHONK_HAS_AVX512_VNNI_IDX
    if (count <= 0) return;
    if constexpr (NQ == 1) {
        score_block_vnni_approx_dpbusd(*pqs[0], block_rows, count, out_scores_stride_blk);
        return;
    } else {
        const __m512i mask0f = _mm512_set1_epi8(0x0F);
        const __m512i g_idx  = _mm512_set_epi32(3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0);
        const __m128  vz     = _mm_setzero_ps();
        __m128 bc0[NQ], bc1[NQ], bc2[NQ], bc3[NQ], vqsc[NQ], vw[NQ];
        for (int i = 0; i < NQ; ++i) {
            const PreparedQuery& pq = *pqs[i];
            bc0[i]  = _mm_set_ps(pq.q_i8_bias[3][0], pq.q_i8_bias[2][0], pq.q_i8_bias[1][0], pq.q_i8_bias[0][0]);
            bc1[i]  = _mm_set_ps(pq.q_i8_bias[3][1], pq.q_i8_bias[2][1], pq.q_i8_bias[1][1], pq.q_i8_bias[0][1]);
            bc2[i]  = _mm_set_ps(pq.q_i8_bias[3][2], pq.q_i8_bias[2][2], pq.q_i8_bias[1][2], pq.q_i8_bias[0][2]);
            bc3[i]  = _mm_set_ps(pq.q_i8_bias[3][3], pq.q_i8_bias[2][3], pq.q_i8_bias[1][3], pq.q_i8_bias[0][3]);
            vqsc[i] = _mm_loadu_ps(pq.q_i8_scale);
            vw[i]   = _mm_loadu_ps(pq.w);
        }

        const uint8_t* row = block_rows;
        for (int32_t t = 0; t < count; ++t, row += kRowBytesI4) {
#if defined(__GNUC__) || defined(__clang__)
            if (t + 10 < count) {
                __builtin_prefetch(row + 10 * kRowBytesI4, 0, 1);
                __builtin_prefetch(row + 10 * kRowBytesI4 + 64, 0, 1);
            }
#endif
            uint64_t sc_bits = 0;
            std::memcpy(&sc_bits, row + kPackedBytes, sizeof(uint64_t));
            const __m128 sc_f4 = _mm_cvtph_ps(_mm_cvtsi64_si128(static_cast<int64_t>(sc_bits)));
            const __m512 sc16  = _mm512_permutexvar_ps(g_idx, _mm512_castps128_ps512(sc_f4));
            const __m128 s0 = _mm_shuffle_ps(sc_f4, sc_f4, 0x00);
            const __m128 s1 = _mm_shuffle_ps(sc_f4, sc_f4, 0x55);
            const __m128 s2 = _mm_shuffle_ps(sc_f4, sc_f4, 0xAA);
            const __m128 s3 = _mm_shuffle_ps(sc_f4, sc_f4, 0xFF);

            const __m512i bytes  = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(row));
            const __m512i nib_lo = _mm512_and_si512(bytes, mask0f);
            const __m512i nib_hi = _mm512_and_si512(_mm512_srli_epi16(bytes, 4), mask0f);

            for (int i = 0; i < NQ; ++i) {
                const PreparedQuery& pq = *pqs[i];
                __m512i a0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), nib_lo, _mm512_load_si512(reinterpret_cast<const __m512i*>(pq.q_i8_lo[0])));
                a0 = _mm512_dpbusd_epi32(a0, nib_hi, _mm512_load_si512(reinterpret_cast<const __m512i*>(pq.q_i8_hi[0])));
                __m512i a1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), nib_lo, _mm512_load_si512(reinterpret_cast<const __m512i*>(pq.q_i8_lo[1])));
                a1 = _mm512_dpbusd_epi32(a1, nib_hi, _mm512_load_si512(reinterpret_cast<const __m512i*>(pq.q_i8_hi[1])));
                __m512i a2 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), nib_lo, _mm512_load_si512(reinterpret_cast<const __m512i*>(pq.q_i8_lo[2])));
                a2 = _mm512_dpbusd_epi32(a2, nib_hi, _mm512_load_si512(reinterpret_cast<const __m512i*>(pq.q_i8_hi[2])));
                __m512i a3 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), nib_lo, _mm512_load_si512(reinterpret_cast<const __m512i*>(pq.q_i8_lo[3])));
                a3 = _mm512_dpbusd_epi32(a3, nib_hi, _mm512_load_si512(reinterpret_cast<const __m512i*>(pq.q_i8_hi[3])));

                const __m128 raw4 = hsum4_ps(
                    _mm512_mul_ps(_mm512_cvtepi32_ps(a0), sc16),
                    _mm512_mul_ps(_mm512_cvtepi32_ps(a1), sc16),
                    _mm512_mul_ps(_mm512_cvtepi32_ps(a2), sc16),
                    _mm512_mul_ps(_mm512_cvtepi32_ps(a3), sc16));

                const __m128 bi4 = _mm_fmadd_ps(s3, bc3[i], _mm_fmadd_ps(s2, bc2[i], _mm_fmadd_ps(s1, bc1[i], _mm_mul_ps(s0, bc0[i]))));
                const __m128 dot4 = _mm_fmadd_ps(raw4, vqsc[i], bi4);
                const __m128 r    = _mm_mul_ps(vw[i], _mm_max_ps(vz, dot4));
                const __m128 t1   = _mm_add_ps(r, _mm_movehl_ps(r, r));
                const __m128 t2   = _mm_add_ss(t1, _mm_shuffle_ps(t1, t1, 1));
                out_scores_stride_blk[i * kBlockSize + t] = _mm_cvtss_f32(t2);
            }
        }
    }
#else
    for (int i = 0; i < NQ; ++i) {
        score_block_vnni_approx_dpbusd(*pqs[i], block_rows, count, out_scores_stride_blk + i * kBlockSize);
    }
#endif
}

// Vectorized register-pinned VPDPBUSD certified 0-FN upper-bound block scorer
// (eliminates per-row query reloads and scalar FP64 error loop in VnniScreenExactRefine!).
inline void score_block_vnni_ub_dpbusd(const PreparedQuery& pq,
                                       const uint8_t* block_rows,
                                       int32_t count,
                                       float* out_ubs) noexcept {
#if NEMOCHONK_HAS_AVX512_VNNI_IDX
    if (count <= 0) return;
    const float kInfF = std::numeric_limits<float>::infinity();
    if (!pq.all_finite) {
        for (int32_t t = 0; t < count; ++t) out_ubs[t] = kInfF;
        return;
    }

    const __m512i ql0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(pq.q_i8_lo[0]));
    const __m512i qh0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(pq.q_i8_hi[0]));
    const __m512i ql1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(pq.q_i8_lo[1]));
    const __m512i qh1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(pq.q_i8_hi[1]));
    const __m512i ql2 = _mm512_load_si512(reinterpret_cast<const __m512i*>(pq.q_i8_lo[2]));
    const __m512i qh2 = _mm512_load_si512(reinterpret_cast<const __m512i*>(pq.q_i8_hi[2]));
    const __m512i ql3 = _mm512_load_si512(reinterpret_cast<const __m512i*>(pq.q_i8_lo[3]));
    const __m512i qh3 = _mm512_load_si512(reinterpret_cast<const __m512i*>(pq.q_i8_hi[3]));

    const __m512i mask0f = _mm512_set1_epi8(0x0F);
    const __m512i g_idx  = _mm512_set_epi32(3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0);
    const __m128  bc0    = _mm_set_ps(pq.q_i8_bias[3][0], pq.q_i8_bias[2][0], pq.q_i8_bias[1][0], pq.q_i8_bias[0][0]);
    const __m128  bc1    = _mm_set_ps(pq.q_i8_bias[3][1], pq.q_i8_bias[2][1], pq.q_i8_bias[1][1], pq.q_i8_bias[0][1]);
    const __m128  bc2    = _mm_set_ps(pq.q_i8_bias[3][2], pq.q_i8_bias[2][2], pq.q_i8_bias[1][2], pq.q_i8_bias[0][2]);
    const __m128  bc3    = _mm_set_ps(pq.q_i8_bias[3][3], pq.q_i8_bias[2][3], pq.q_i8_bias[1][3], pq.q_i8_bias[0][3]);
    const __m128  ec0    = _mm_load_ps(pq.q_i8_err_l1_f32[0]);
    const __m128  ec1    = _mm_load_ps(pq.q_i8_err_l1_f32[1]);
    const __m128  ec2    = _mm_load_ps(pq.q_i8_err_l1_f32[2]);
    const __m128  ec3    = _mm_load_ps(pq.q_i8_err_l1_f32[3]);
    const __m128  vqsc   = _mm_loadu_ps(pq.q_i8_scale);
    const __m128  vw     = _mm_loadu_ps(pq.w);
    const __m128  vz     = _mm_setzero_ps();
    const __m128  vabs_m = _mm_castsi128_ps(_mm_set1_epi32(0x7FFFFFFF));
    const __m128  v75    = _mm_set1_ps(7.5f);
    const __m128  v1e4   = _mm_set1_ps(1e-4f);
    const __m128  v1     = _mm_set1_ps(1.0f);
    const __m128  vgrd   = _mm_set1_ps(1.0f + 2e-5f);
    const __m128  vtiny  = _mm_set1_ps(1e-30f);
    const __m128  vsign_w = _mm_set_ps(
        pq.w[3] < 0.0f ? -1.0f : 1.0f,
        pq.w[2] < 0.0f ? -1.0f : 1.0f,
        pq.w[1] < 0.0f ? -1.0f : 1.0f,
        pq.w[0] < 0.0f ? -1.0f : 1.0f);

    const uint8_t* row = block_rows;
    for (int32_t t = 0; t < count; ++t, row += kRowBytesI4) {
#if defined(__GNUC__) || defined(__clang__)
        if (t + 10 < count) __builtin_prefetch(row + 10 * kRowBytesI4, 0, 1);
#endif
        uint64_t sc_bits = 0;
        std::memcpy(&sc_bits, row + kPackedBytes, sizeof(uint64_t));
        // Branchless single-op non-finite / negative check across all 4 packed binary16 scales:
        // finite non-negative binary16 has bit 15 == 0 and (s & 0x7C00) + 0x0400 < 0x8000 (no lane carry!).
        constexpr uint64_t kSignMask = 0x8000800080008000ULL;
        constexpr uint64_t kExpMask  = 0x7C007C007C007C00ULL;
        constexpr uint64_t kExpAdd   = 0x0400040004000400ULL;
        if (__builtin_expect(((sc_bits | ((sc_bits & kExpMask) + kExpAdd)) & kSignMask) != 0ULL, 0)) {
            out_ubs[t] = kInfF;
            continue;
        }

        const __m128 sc_f4 = _mm_cvtph_ps(_mm_cvtsi64_si128(static_cast<int64_t>(sc_bits)));
        const __m512 sc16  = _mm512_permutexvar_ps(g_idx, _mm512_castps128_ps512(sc_f4));
        const __m128 fs0   = _mm_shuffle_ps(sc_f4, sc_f4, 0x00);
        const __m128 fs1   = _mm_shuffle_ps(sc_f4, sc_f4, 0x55);
        const __m128 fs2   = _mm_shuffle_ps(sc_f4, sc_f4, 0xAA);
        const __m128 fs3   = _mm_shuffle_ps(sc_f4, sc_f4, 0xFF);

        const __m512i bytes  = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(row));
        const __m512i nib_lo = _mm512_and_si512(bytes, mask0f);
        const __m512i nib_hi = _mm512_and_si512(_mm512_srli_epi16(bytes, 4), mask0f);

        __m512i a0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), nib_lo, ql0);
        a0 = _mm512_dpbusd_epi32(a0, nib_hi, qh0);
        __m512i a1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), nib_lo, ql1);
        a1 = _mm512_dpbusd_epi32(a1, nib_hi, qh1);
        __m512i a2 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), nib_lo, ql2);
        a2 = _mm512_dpbusd_epi32(a2, nib_hi, qh2);
        __m512i a3 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), nib_lo, ql3);
        a3 = _mm512_dpbusd_epi32(a3, nib_hi, qh3);

        const __m128 raw4 = hsum4_ps(
            _mm512_mul_ps(_mm512_cvtepi32_ps(a0), sc16),
            _mm512_mul_ps(_mm512_cvtepi32_ps(a1), sc16),
            _mm512_mul_ps(_mm512_cvtepi32_ps(a2), sc16),
            _mm512_mul_ps(_mm512_cvtepi32_ps(a3), sc16));

        const __m128 bi4  = _mm_fmadd_ps(fs3, bc3, _mm_fmadd_ps(fs2, bc2, _mm_fmadd_ps(fs1, bc1, _mm_mul_ps(fs0, bc0))));
        const __m128 err4 = _mm_fmadd_ps(fs3, ec3, _mm_fmadd_ps(fs2, ec2, _mm_fmadd_ps(fs1, ec1, _mm_mul_ps(fs0, ec0))));
        const __m128 dot4 = _mm_fmadd_ps(raw4, vqsc, bi4);
        const __m128 absd = _mm_and_ps(dot4, vabs_m);
        const __m128 dlt  = _mm_fmadd_ps(_mm_fmadd_ps(v75, err4, _mm_mul_ps(v1e4, _mm_add_ps(absd, v1))), vgrd, vtiny);
        const __m128 ub_h = _mm_mul_ps(vw, _mm_max_ps(vz, _mm_fmadd_ps(vsign_w, dlt, dot4)));
        const __m128 ab_h = _mm_and_ps(ub_h, vabs_m);

        const __m128 t1 = _mm_add_ps(ub_h, _mm_movehl_ps(ub_h, ub_h));
        const __m128 t2 = _mm_add_ss(t1, _mm_shuffle_ps(t1, t1, 1));
        const float sum_ub = _mm_cvtss_f32(t2);

        const __m128 aa1 = _mm_add_ps(ab_h, _mm_movehl_ps(ab_h, ab_h));
        const __m128 aa2 = _mm_add_ss(aa1, _mm_shuffle_ps(aa1, aa1, 1));
        const float sum_abs = _mm_cvtss_f32(aa2);

        // Branchless outward rounding (6e-6f >> 33 * u_f32; avoids std::nextafter libcall in hot loop!)
        const float ub_out = sum_ub + 6e-6f * sum_abs + 1e-30f;
        out_ubs[t] = __builtin_expect(std::isfinite(ub_out), 1) ? ub_out : kInfF;
    }
#else
    for (int32_t t = 0; t < count; ++t) {
        float ub = 0.0f;
        (void)score_row_vnni_dpbusd(pq, block_rows + static_cast<size_t>(t) * kRowBytesI4, &ub);
        out_ubs[t] = ub;
    }
#endif
}

// ============================================================================
// Stage-1 Certified 0-FN Block Bound Computation
//   1. compute_block_bounds_per_head_zero_fn : legacy per-head Cauchy-Schwarz sum
//   2. compute_block_bounds_subset15_zero_fn : Opus 5.6 15-subset-norm (+ empty)
//      single-ZMM AVX-512 Teilmengen-Schranke with feasible P/N masking,
//      negative-weights-first min/max butterfly, and Higham gamma_128 slack.
//      Mathematically 0 False Negatives [P], zero extra block-summary bytes!
//   3. compute_block_bounds_zero_fn          : defaults to SubsetNorm15 (100% API compat)
// Fail-closed to [-inf, +inf] on VAULTED_INF / MUTABLE_TAIL / NaN / Inf / neg radius.
// ============================================================================
inline void compute_block_centroid_dots(const PreparedQuery& pq,
                                        const Avx512BlockSummary& blk,
                                        float out_dc[kNumHeads],
                                        double& out_c_sq,
                                        bool& out_finite) noexcept {
#if NEMOCHONK_HAS_AVX512_IDX
    __m512 vc_sq = _mm512_setzero_ps();
    __m512 vd0 = _mm512_setzero_ps();
    __m512 vd1 = _mm512_setzero_ps();
    __m512 vd2 = _mm512_setzero_ps();
    __m512 vd3 = _mm512_setzero_ps();
    for (int d = 0; d < kHeadDim; d += 16) {
        const __m512 c = _mm512_loadu_ps(blk.centroid + d);
        vc_sq = _mm512_fmadd_ps(c, c, vc_sq);
        vd0 = _mm512_fmadd_ps(_mm512_load_ps(pq.q_raw[0] + d), c, vd0);
        vd1 = _mm512_fmadd_ps(_mm512_load_ps(pq.q_raw[1] + d), c, vd1);
        vd2 = _mm512_fmadd_ps(_mm512_load_ps(pq.q_raw[2] + d), c, vd2);
        vd3 = _mm512_fmadd_ps(_mm512_load_ps(pq.q_raw[3] + d), c, vd3);
    }
    const __m128 dc4 = hsum4_ps(vd0, vd1, vd2, vd3);
    _mm_storeu_ps(out_dc, dc4);
    out_c_sq = static_cast<double>(_mm512_reduce_add_ps(vc_sq));
    out_finite = std::isfinite(out_c_sq) &&
                 std::isfinite(out_dc[0]) && std::isfinite(out_dc[1]) &&
                 std::isfinite(out_dc[2]) && std::isfinite(out_dc[3]);
#else
    double c_sq = 0.0;
    double d_c[kNumHeads] = {0.0, 0.0, 0.0, 0.0};
    for (int d = 0; d < kHeadDim; ++d) {
        const double cv = static_cast<double>(blk.centroid[d]);
        if (!std::isfinite(cv)) {
            out_finite = false;
            return;
        }
        c_sq += cv * cv;
        d_c[0] += static_cast<double>(pq.q_raw[0][d]) * cv;
        d_c[1] += static_cast<double>(pq.q_raw[1][d]) * cv;
        d_c[2] += static_cast<double>(pq.q_raw[2][d]) * cv;
        d_c[3] += static_cast<double>(pq.q_raw[3][d]) * cv;
    }
    out_c_sq = c_sq;
    out_finite = std::isfinite(c_sq);
    for (int h = 0; h < kNumHeads; ++h) {
        out_dc[h] = static_cast<float>(d_c[h]);
        if (!std::isfinite(d_c[h]) || !std::isfinite(out_dc[h])) out_finite = false;
    }
#endif
}

inline void compute_block_bounds_per_head_zero_fn(const PreparedQuery& pq,
                                                  const Avx512BlockSummary& blk,
                                                  bool include_eps_i4,
                                                  double& out_lb,
                                                  double& out_ub) noexcept {
    constexpr double kInf = std::numeric_limits<double>::infinity();
    if (!pq.all_finite ||
        (blk.flags & (kFlagVaultedInf | kFlagMutableTail)) != 0u ||
        !std::isfinite(blk.radius_l2) || blk.radius_l2 < 0.0f ||
        !std::isfinite(blk.max_norm_l2) || blk.max_norm_l2 < 0.0f ||
        (include_eps_i4 && (!std::isfinite(blk.eps_i4_max) || blk.eps_i4_max < 0.0f))) {
        out_lb = -kInf;
        out_ub =  kInf;
        return;
    }

    float d_cf[kNumHeads];
    double c_sq = 0.0;
    bool dots_ok = false;
    compute_block_centroid_dots(pq, blk, d_cf, c_sq, dots_ok);
    if (!dots_ok) {
        out_lb = -kInf;
        out_ub =  kInf;
        return;
    }

    constexpr double kF32Guard = 1.0 + 1e-5;
    const double r_eff = static_cast<double>(blk.radius_l2)
                       + (include_eps_i4 ? static_cast<double>(blk.eps_i4_max) : 0.0);
    const double c_norm = std::sqrt(std::max(0.0, c_sq));
    const double k_norm_bound = std::max(
        c_norm,
        static_cast<double>(blk.max_norm_l2) + (include_eps_i4 ? static_cast<double>(blk.eps_i4_max) : 0.0));

    double lb_naive = 0.0;
    double ub_naive = 0.0;
    for (int h = 0; h < kNumHeads; ++h) {
        const double wh = static_cast<double>(pq.w[h]);
        const double dc = static_cast<double>(d_cf[h]);
        const double qn = pq.q_norm[h];
        const double eps = 4.0 * kGamma128 * qn * k_norm_bound + 4e-6 * (std::fabs(dc) + 1e-24) + 1e-30;
        const double delta = (r_eff * qn + eps) * kF32Guard;
        const double lo_h = std::max(0.0, dc - delta);
        const double hi_h = std::max(0.0, dc + delta);
        if (wh >= 0.0) {
            lb_naive += wh * lo_h;
            ub_naive += wh * hi_h;
        } else {
            lb_naive += wh * hi_h;
            ub_naive += wh * lo_h;
        }
    }

    if (!std::isfinite(lb_naive) || !std::isfinite(ub_naive)) {
        out_lb = -kInf;
        out_ub =  kInf;
        return;
    }
    out_lb = std::nextafter(lb_naive, -kInf);
    out_ub = std::nextafter(ub_naive,  kInf);
}

#if NEMOCHONK_HAS_AVX512_IDX
// Toggle bit `h` across the 16 lanes of a ZMM register (matches Opus 5.6 subset butterfly).
template <int H>
inline __m512 flip_subset_bit(__m512 g) noexcept {
    if constexpr (H == 0) return _mm512_permute_ps(g, 0xB1);
    else if constexpr (H == 1) return _mm512_permute_ps(g, 0x4E);
    else if constexpr (H == 2) return _mm512_shuffle_f32x4(g, g, 0xB1);
    else return _mm512_shuffle_f32x4(g, g, 0x4E);
}

inline __m512 flip_subset_bit_dyn(__m512 g, int h) noexcept {
    if (h == 0) return _mm512_permute_ps(g, 0xB1);
    if (h == 1) return _mm512_permute_ps(g, 0x4E);
    if (h == 2) return _mm512_shuffle_f32x4(g, g, 0xB1);
    return _mm512_shuffle_f32x4(g, g, 0x4E);
}
#endif

// Opus 5.6 Teilmengen-Schranke (15 non-empty subsets + empty set) evaluated in
// a single 512-bit ZMM register (~20 AVX-512 instructions, zero sqrts in loop!).
//   UB = max_{P in Feas(H+)} min_{N subseteq H-} [ dot(Q_{P U N}, c_b) + ||Q_{P U N}||_2 * r_eff + eps_higham ]
//   LB = min_{N in Feas(H-)} max_{P subseteq H+} [ dot(Q_{P U N}, c_b) - ||Q_{P U N}||_2 * r_eff - eps_higham ]
// Combined with per-head naive [lb_naive, ub_naive] so it is strictly <= per-head!
inline void compute_block_bounds_subset15_zero_fn(const PreparedQuery& pq,
                                                  const Avx512BlockSummary& blk,
                                                  bool include_eps_i4,
                                                  double& out_lb,
                                                  double& out_ub) noexcept {
    constexpr double kInf = std::numeric_limits<double>::infinity();
    if (!pq.all_finite ||
        (blk.flags & (kFlagVaultedInf | kFlagMutableTail)) != 0u ||
        !std::isfinite(blk.radius_l2) || blk.radius_l2 < 0.0f ||
        !std::isfinite(blk.max_norm_l2) || blk.max_norm_l2 < 0.0f ||
        (include_eps_i4 && (!std::isfinite(blk.eps_i4_max) || blk.eps_i4_max < 0.0f))) {
        out_lb = -kInf;
        out_ub =  kInf;
        return;
    }

    float d_cf[kNumHeads];
    double c_sq = 0.0;
    bool dots_ok = false;
    compute_block_centroid_dots(pq, blk, d_cf, c_sq, dots_ok);
    if (!dots_ok) {
        out_lb = -kInf;
        out_ub =  kInf;
        return;
    }

    constexpr double kF32Guard = 1.0 + 1e-5;
    const double r_eff_d = static_cast<double>(blk.radius_l2)
                         + (include_eps_i4 ? static_cast<double>(blk.eps_i4_max) : 0.0);
    const double c_norm = std::sqrt(std::max(0.0, c_sq)) * (1.0 + 1e-6);
    const double k_norm_bound = std::max(
        c_norm,
        static_cast<double>(blk.max_norm_l2) + (include_eps_i4 ? static_cast<double>(blk.eps_i4_max) : 0.0));
    const double eps_coef_d = 4.0 * kGamma128 * k_norm_bound * (1.0 + 1e-6);

    const float r_eff_f    = ceil_f32_safe(r_eff_d * (1.0 + 1e-6));
    const float eps_coef_f = ceil_f32_safe(eps_coef_d);
    if (!std::isfinite(r_eff_f) || !std::isfinite(eps_coef_f)) {
        out_lb = -kInf;
        out_ub =  kInf;
        return;
    }

    // Feasible head masks + per-head naive bounds (4 scalar iterations).
    static constexpr uint16_t kBit0[4] = {0x5555u, 0x3333u, 0x0F0Fu, 0x00FFu};
    static constexpr uint16_t kBit1[4] = {0xAAAAu, 0xCCCCu, 0xF0F0u, 0xFF00u};
    uint16_t feas_p = 0xFFFFu;
    uint16_t feas_n = 0xFFFFu;
    double lb_naive = 0.0;
    double ub_naive = 0.0;
    float max_abs_dc = 0.0f;

    for (int h = 0; h < kNumHeads; ++h) {
        const double wh = static_cast<double>(pq.w[h]);
        const double dc = static_cast<double>(d_cf[h]);
        const double adc = std::fabs(dc);
        if (static_cast<float>(adc) > max_abs_dc) max_abs_dc = static_cast<float>(adc);
        const double qn = pq.q_norm[h];
        const double eps = 4.0 * kGamma128 * qn * k_norm_bound + 4e-6 * adc + 1e-30;
        const double delta = (r_eff_d * qn + eps) * kF32Guard;
        const double lo_h = std::max(0.0, dc - delta);
        const double hi_h = std::max(0.0, dc + delta);
        if (wh > 0.0) {
            lb_naive += wh * lo_h;
            ub_naive += wh * hi_h;
            if (dc + delta <= 0.0)      feas_p &= kBit0[h]; // dead positive head
            else if (dc - delta >= 0.0) feas_p &= kBit1[h]; // always-active positive head
        } else if (wh < 0.0) {
            lb_naive += wh * hi_h;
            ub_naive += wh * lo_h;
            if (dc + delta <= 0.0)      feas_n &= kBit0[h]; // dead negative head
            else if (dc - delta >= 0.0) feas_n &= kBit1[h]; // always-active negative head
        }
    }

    // Overflow guard before single-precision 16-lane evaluation.
    const double max_lin_est = static_cast<double>(max_abs_dc) * static_cast<double>(pq.w_abs_max) * 4.0;
    const double max_slk_est = (static_cast<double>(r_eff_f) + static_cast<double>(eps_coef_f)) *
                               static_cast<double>(pq.w_abs_qnorm_sum);
    if (!std::isfinite(lb_naive) || !std::isfinite(ub_naive) ||
        max_lin_est > 1e33 || max_slk_est > 1e33) {
        out_lb = -kInf;
        out_ub =  kInf;
        return;
    }

#if NEMOCHONK_HAS_AVX512_IDX
    constexpr float kInfF = std::numeric_limits<float>::infinity();
    const __m512 v_slack_base = _mm512_fmadd_ps(
        _mm512_load_ps(pq.sub_qnorm_sum), _mm512_set1_ps(eps_coef_f),
        _mm512_mul_ps(_mm512_load_ps(pq.sub_norm), _mm512_set1_ps(r_eff_f)));

    __m512 v_lin     = _mm512_mul_ps(_mm512_load_ps(pq.sub_w[0]),     _mm512_set1_ps(d_cf[0]));
    __m512 v_abs_lin = _mm512_mul_ps(_mm512_load_ps(pq.sub_w_abs[0]), _mm512_set1_ps(std::fabs(d_cf[0])));
    v_lin     = _mm512_fmadd_ps(_mm512_load_ps(pq.sub_w[1]),     _mm512_set1_ps(d_cf[1]),           v_lin);
    v_abs_lin = _mm512_fmadd_ps(_mm512_load_ps(pq.sub_w_abs[1]), _mm512_set1_ps(std::fabs(d_cf[1])), v_abs_lin);
    v_lin     = _mm512_fmadd_ps(_mm512_load_ps(pq.sub_w[2]),     _mm512_set1_ps(d_cf[2]),           v_lin);
    v_abs_lin = _mm512_fmadd_ps(_mm512_load_ps(pq.sub_w_abs[2]), _mm512_set1_ps(std::fabs(d_cf[2])), v_abs_lin);
    v_lin     = _mm512_fmadd_ps(_mm512_load_ps(pq.sub_w[3]),     _mm512_set1_ps(d_cf[3]),           v_lin);
    v_abs_lin = _mm512_fmadd_ps(_mm512_load_ps(pq.sub_w_abs[3]), _mm512_set1_ps(std::fabs(d_cf[3])), v_abs_lin);

    // slack[t] = (||Q_T||_2 * r_eff + sum_{h in T} |w_h| ||q_h||_2 * eps_coef) * (1 + 1e-5)
    //          + 4e-6 * sum_{h in T} |w_h d_c[h]| + 1e-30
    const __m512 v_slack = _mm512_fmadd_ps(
        v_abs_lin, _mm512_set1_ps(4e-6f),
        _mm512_fmadd_ps(v_slack_base, _mm512_set1_ps(1.0f + 1e-5f), _mm512_set1_ps(1e-30f)));

    __m512 g_ub = _mm512_add_ps(v_lin, v_slack);
    __m512 g_lb = _mm512_sub_ps(v_lin, v_slack);

    // Upper bound: min over all N subseteq H- FIRST (innermost), then max over P in Feas(H+)!
    if (pq.has_neg_weight) {
        for (int32_t i = 0; i < pq.n_neg_heads; ++i) {
            const int h = pq.neg_heads[i];
            g_ub = _mm512_min_ps(g_ub, flip_subset_bit_dyn(g_ub, h));
        }
    }
    g_ub = _mm512_mask_blend_ps(static_cast<__mmask16>(feas_p), _mm512_set1_ps(-kInfF), g_ub);
    const double ub_joint = static_cast<double>(_mm512_reduce_max_ps(g_ub));

    // Lower bound: max over all P subseteq H+ FIRST (innermost), then min over N in Feas(H-)!
    double lb_joint;
    if (!pq.has_neg_weight) {
        lb_joint = static_cast<double>(_mm512_reduce_max_ps(g_lb));
    } else {
        for (int32_t i = 0; i < pq.n_pos_heads; ++i) {
            const int h = pq.pos_heads[i];
            g_lb = _mm512_max_ps(g_lb, flip_subset_bit_dyn(g_lb, h));
        }
        g_lb = _mm512_mask_blend_ps(static_cast<__mmask16>(feas_n), _mm512_set1_ps(kInfF), g_lb);
        lb_joint = static_cast<double>(_mm512_reduce_min_ps(g_lb));
    }
#else
    double ub_arr[16];
    double lb_arr[16];
    for (int t = 0; t < 16; ++t) {
        double lin = 0.0, abs_lin = 0.0;
        for (int h = 0; h < kNumHeads; ++h) {
            if (!((t >> h) & 1)) continue;
            const double term = static_cast<double>(pq.w[h]) * static_cast<double>(d_cf[h]);
            lin += term;
            abs_lin += std::fabs(term);
        }
        const double slk = (static_cast<double>(pq.sub_norm[t]) * r_eff_d +
                            static_cast<double>(pq.sub_qnorm_sum[t]) * eps_coef_d) * kF32Guard
                         + 4e-6 * abs_lin + 1e-30;
        ub_arr[t] = lin + slk;
        lb_arr[t] = lin - slk;
    }
    if (pq.has_neg_weight) {
        for (int32_t i = 0; i < pq.n_neg_heads; ++i) {
            const int bit = 1 << pq.neg_heads[i];
            for (int t = 0; t < 16; ++t) {
                const double m = std::min(ub_arr[t], ub_arr[t ^ bit]);
                if ((t & bit) == 0) {
                    ub_arr[t] = m;
                    ub_arr[t ^ bit] = m;
                }
            }
        }
    }
    double ub_joint = -kInf;
    for (int t = 0; t < 16; ++t) {
        if (((feas_p >> t) & 1u) != 0u && ub_arr[t] > ub_joint) ub_joint = ub_arr[t];
    }

    double lb_joint;
    if (!pq.has_neg_weight) {
        lb_joint = -kInf;
        for (int t = 0; t < 16; ++t) {
            if (lb_arr[t] > lb_joint) lb_joint = lb_arr[t];
        }
    } else {
        for (int32_t i = 0; i < pq.n_pos_heads; ++i) {
            const int bit = 1 << pq.pos_heads[i];
            for (int t = 0; t < 16; ++t) {
                const double m = std::max(lb_arr[t], lb_arr[t ^ bit]);
                if ((t & bit) == 0) {
                    lb_arr[t] = m;
                    lb_arr[t ^ bit] = m;
                }
            }
        }
        lb_joint = kInf;
        for (int t = 0; t < 16; ++t) {
            if (((feas_n >> t) & 1u) != 0u && lb_arr[t] < lb_joint) lb_joint = lb_arr[t];
        }
    }
#endif

    // Note: take min with per-head UB and max with per-head LB for absolute tightness.
    double lb_final = std::max(lb_naive, lb_joint);
    double ub_final = std::min(ub_naive, ub_joint);
    if (!std::isfinite(lb_final) || !std::isfinite(ub_final)) {
        out_lb = -kInf;
        out_ub =  kInf;
        return;
    }
    // Widen strictly outward by 1 ULP (plus relative FP32-slack safety when huge cancellation occurred).
    out_lb = std::nextafter(lb_final, -kInf);
    out_ub = std::nextafter(ub_final,  kInf);
}

inline void compute_block_bounds_zero_fn(const PreparedQuery& pq,
                                         const Avx512BlockSummary& blk,
                                         bool include_eps_i4,
                                         double& out_lb,
                                         double& out_ub) noexcept {
    compute_block_bounds_subset15_zero_fn(pq, blk, include_eps_i4, out_lb, out_ub);
}

inline void compute_block_bounds_zero_fn_mode(const PreparedQuery& pq,
                                              const Avx512BlockSummary& blk,
                                              bool include_eps_i4,
                                              BoundMode bound_mode,
                                              double& out_lb,
                                              double& out_ub) noexcept {
    if (bound_mode == BoundMode::PerHead) {
        compute_block_bounds_per_head_zero_fn(pq, blk, include_eps_i4, out_lb, out_ub);
    } else {
        compute_block_bounds_subset15_zero_fn(pq, blk, include_eps_i4, out_lb, out_ub);
    }
}

// ============================================================================
// Query Statistics & Layer Descriptor
// ============================================================================
struct QueryStats {
    int32_t total_blocks      = 0;
    int32_t active_blocks     = 0;
    int32_t skipped_blocks    = 0;
    int32_t super_skipped_blocks = 0; // W49: 256-token blocks never read by Stage-1 because Stage-0 pruned their superblock
    int64_t total_tokens      = 0;
    int64_t tokens_scored     = 0;
    int64_t tokens_refined    = 0; // ExactF32 rows evaluated in VnniScreenExactRefine
    int32_t top_count         = 0;
    double  tau_lb            = 0.0;

    double block_skip_ratio() const noexcept {
        return total_blocks > 0
                   ? static_cast<double>(skipped_blocks) / static_cast<double>(total_blocks)
                   : 0.0;
    }
    double token_skip_ratio() const noexcept {
        return total_tokens > 0
                   ? 1.0 - static_cast<double>(tokens_scored) / static_cast<double>(total_tokens)
                   : 0.0;
    }
};

struct LayerView {
    const uint8_t*            idx_k_bytes = nullptr; // [seq_len, 72] unpinned DDR5
    const Avx512BlockSummary* summaries   = nullptr; // [n_blocks]
    int32_t                   seq_len     = 0;
    int32_t                   n_blocks    = 0;
};

// ============================================================================
// Avx512SidIndexer: Persistent Thread Pool + Zero-Allocation Decode Queries
// ============================================================================
class Avx512SidIndexer {
public:
    explicit Avx512SidIndexer(int32_t num_threads = 16,
                              int32_t block_size = kBlockSize,
                              int32_t max_blocks_reserve = 0,
                              int32_t max_topk_reserve = kTopKDefault,
                              bool spin_wait = false,
                              uint32_t spin_polls = 0)                   // W46A: 0 = park (Astra #9 default), >0 = bounded PAUSE spin then park
        : num_threads_(std::max(1, std::min(num_threads, kMaxThreadsCap))),
          block_size_(std::max(1, block_size)),
          spin_wait_(spin_wait),
          spin_polls_(spin_polls) {
        // W49: production opt-ins without engine changes; defaults keep W46A behaviour (park, superblocks on).
        if (spin_polls_ == 0) spin_polls_ = env_spin_polls();
        super_enabled_ = env_superblocks_enabled();
        static_assert(std::atomic<double>::is_always_lock_free,
                      "Lock-free atomic<double> required for dynamic tau_global");
        if (max_blocks_reserve > 0 || max_topk_reserve > 0) {
            reserve_capacity(max_blocks_reserve, max_topk_reserve);
        }
        // W46A: per-worker private scratch exists before any thread can touch it.
        batch_workers_.resize(static_cast<size_t>(num_threads_));
        for (int32_t t = 0; t < num_threads_; ++t) batch_workers_[static_cast<size_t>(t)].reset(new BatchWorker());
        if (num_threads_ > 1) {
            workers_.reserve(static_cast<size_t>(num_threads_ - 1));
            for (int32_t tid = 1; tid < num_threads_; ++tid) {
                workers_.emplace_back([this, tid]() { worker_loop(tid); });
            }
        }
    }

    ~Avx512SidIndexer() {
        shutdown_.store(true, std::memory_order_release);
        job_epoch_.fetch_add(1, std::memory_order_release);
        job_epoch_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    Avx512SidIndexer(const Avx512SidIndexer&)            = delete;
    Avx512SidIndexer& operator=(const Avx512SidIndexer&) = delete;

    // Pre-allocate ALL internal scratch buffers so steady-state decode does 0 heap allocations.
    void reserve_capacity(int32_t max_blocks, int32_t max_topk = kTopKDefault) {
        const size_t nb = static_cast<size_t>(std::max(0, max_blocks));
        const size_t tk = static_cast<size_t>(std::max(1, max_topk));
        block_lbs_.resize(nb);
        block_ubs_.resize(nb);
        block_cnts_.resize(nb);
        tau_entries_.resize(nb);
        block_order_.resize(nb);
        stage1_list_.resize(nb);                                                   // W49 Stage-1 survivor list
        super_order_.resize(nb / static_cast<size_t>(kSuperChildren) + 1u);        // W49 superblock order
        seed_scores_.reserve(std::max<size_t>(tk * 4, static_cast<size_t>(num_threads_) * kBlockSize));
        thread_heaps_.resize(static_cast<size_t>(num_threads_));
        for (auto& h : thread_heaps_) {
            h.reserve(tk + 1);
        }
        merged_heap_.reserve(static_cast<size_t>(num_threads_) * tk + 1);
        reserved_blocks_ = static_cast<int32_t>(nb);
        reserved_topk_   = static_cast<int32_t>(tk);
    }

    int32_t num_threads() const noexcept { return num_threads_; }
    int32_t block_size() const noexcept { return block_size_; }

    // Bound mode: SubsetNorm15 (Opus 5.6 default, 0-FN) or PerHead (legacy A/B baseline).
    void set_bound_mode(BoundMode mode) noexcept { bound_mode_ = mode; }
    BoundMode bound_mode() const noexcept { return bound_mode_; }

    // Dynamic global tau raising via ub_b-DESC seed wave (default true, 0-FN).
    void set_dynamic_tau(bool enabled) noexcept { dynamic_tau_ = enabled; }
    bool dynamic_tau() const noexcept { return dynamic_tau_; }

    // W49 Level-0 superblock screen (4096-token groups of 16 blocks; exact 0-FN, see super_detail above).
    // Automatic for n_blocks >= 64; off => byte-identical W46A pipeline. NEFON_AVX512_SUPERBLOCKS=0 disables.
    void set_superblocks(bool enabled) noexcept { super_enabled_ = enabled; }
    bool superblocks() const noexcept { return super_enabled_; }

    // Zero-allocation single-layer Top-K query (provided reserve_capacity was called beforehand).
    // Returns number of indices written into out_top_idx (<= min(top_k, seq_len)).
    int32_t query_topk_single_layer(const float* q_f32,
                                    const float* iw_scaled,
                                    const uint8_t* idx_k_bytes,
                                    const Avx512BlockSummary* summaries,
                                    int32_t seq_len,
                                    int32_t n_blocks,
                                    int32_t top_k,
                                    int32_t* out_top_idx,
                                    float* out_top_scores = nullptr,
                                    QueryStats* out_stats = nullptr,
                                    ScoreMode mode = ScoreMode::ExactF32,
                                    bool enable_sid_skip = true,
                                    bool include_eps_i4 = false) {
        if (out_stats != nullptr) *out_stats = QueryStats{};
        if (q_f32 == nullptr || iw_scaled == nullptr || idx_k_bytes == nullptr ||
            out_top_idx == nullptr || seq_len <= 0 || top_k <= 0) {
            return 0;
        }

        const int32_t expected_blocks = (seq_len + block_size_ - 1) / block_size_;
        const int32_t eff_blocks = (summaries != nullptr && n_blocks > 0)
                                       ? std::min(n_blocks, expected_blocks)
                                       : expected_blocks;
        const int32_t eff_topk = std::min(top_k, seq_len);

        // Grow scratch ONLY if caller did not pre-reserve sufficient capacity.
        if (eff_blocks > reserved_blocks_ || eff_topk > reserved_topk_) {
            reserve_capacity(std::max(eff_blocks, reserved_blocks_),
                             std::max(eff_topk, reserved_topk_));
        }

        PreparedQuery pq;
        prepare_query(q_f32, iw_scaled, pq);

        // ---- Stage 1: Exact 0-FN Block Screening ----
        const bool use_skip = enable_sid_skip && (summaries != nullptr) &&
                              (seq_len > eff_topk) && pq.all_finite;
        const bool use_dyn_tau = use_skip && dynamic_tau_ && (mode != ScoreMode::VnniApprox);

        // ---- Stage 2 heaps: reset before any Stage-2 work (W49 runs the seed wave before Stage-1) ----
        for (int32_t t = 0; t < num_threads_; ++t) {
            thread_heaps_[static_cast<size_t>(t)].clear();
            thread_tokens_scored_[static_cast<size_t>(t)]  = 0;
            thread_tokens_refined_[static_cast<size_t>(t)] = 0;
            thread_blocks_skipped_[static_cast<size_t>(t)] = 0;
        }

        int32_t active_count  = 0;
        int32_t skipped_count = 0;
        double  tau_lb        = -std::numeric_limits<double>::infinity();
        int32_t super_skipped = 0;     // W49: children never read by Stage-1 (Stage-0 pruned their superblock)
        int32_t seed_n        = 0;     // W49: the super path runs the seed wave before Stage-1
        bool    use_super     = false; // W49

        if (!use_skip) {
            active_count = eff_blocks;
        } else {
            // ---- W49 Stage 0a: superblock screen (16x fewer summaries, V-Cache resident) ----
            int32_t n_super = 0;
            const Avx512BlockSummary* supers = (super_enabled_ && eff_blocks >= kSuperMinBlocks)
                ? superblock_view(summaries, eff_blocks, n_super) : nullptr;
            use_super = (supers != nullptr);
            if (use_super) {
                run_stage1_parallel(pq, supers, n_super * kSuperChildren * block_size_, n_super,
                                    include_eps_i4, bound_mode_, nullptr, /*summary_counts=*/true);
                tau_lb = compute_static_tau_lb(n_super, eff_topk);   // LB_super <= every token in it: valid K-th LB
                for (int32_t g = 0; g < n_super; ++g) {
                    const double ub = block_ubs_[static_cast<size_t>(g)];
                    const bool dead = block_cnts_[static_cast<size_t>(g)] > 0 && std::isfinite(tau_lb) &&
                                      std::isfinite(ub) && ub < tau_lb;
                    // pad: -1 = pruned, >= 0 = number of leading children already scored as seeds
                    super_order_[static_cast<size_t>(g)] =
                        {dead || !std::isfinite(ub) ? -std::numeric_limits<double>::infinity() : ub, g, dead ? -1 : 0};
                }
                // Nothing screenable, or a non-tail superblock is fail-closed (vaulted / NaN-scale child):
                // keep the W46A flow so the scoring order - and with it the heap's behaviour around NaN
                // scores - is unchanged. Production summaries are never fail-closed (is_vaulted=false).
                bool usable = true;
                for (int32_t g = 0; g < n_super; ++g) {
                    const BlockOrder& so = super_order_[static_cast<size_t>(g)];
                    if (so.blk == n_super - 1 || so.pad < 0) continue;   // tail group is fail-closed by design
                    if (!std::isfinite(so.ub)) usable = false;
                }
                use_super = usable;   // false => W46A flow below (list = all blocks, legacy seed wave)
                if (use_super) {
                // Seed wave from the highest-UB superblocks' children (any blocks warm tau; 0-FN), then
                // Stage 0b: the raised tau prunes every superblock whose UB falls below it.
                const int32_t blk_need0 = std::max(1, (eff_topk + block_size_ - 1) / block_size_);
                if (use_dyn_tau) {
                    const int32_t target_seed = std::min(
                        std::max(num_threads_, blk_need0 * 2),
                        std::max(1, (eff_topk * 2 + block_size_ - 1) / block_size_ + num_threads_));
                    int32_t alive_children = 0;
                    for (int32_t g = 0; g < n_super; ++g) {
                        if (super_order_[static_cast<size_t>(g)].pad >= 0) {
                            alive_children += std::min((g + 1) * kSuperChildren, eff_blocks) - g * kSuperChildren;
                        }
                    }
                    if (alive_children > target_seed * 2) {
                        const int32_t S = std::min(n_super, (target_seed + kSuperChildren - 1) / kSuperChildren + 1);
                        std::partial_sort(super_order_.begin(), super_order_.begin() + S, super_order_.begin() + n_super,
                                          [](const BlockOrder& a, const BlockOrder& b) { return a.ub > b.ub; });
                        for (int32_t r = 0; r < S && seed_n < target_seed; ++r) {
                            BlockOrder& so = super_order_[static_cast<size_t>(r)];
                            if (so.pad < 0) break;
                            const int32_t b0 = so.blk * kSuperChildren;
                            const int32_t b1 = std::min(b0 + kSuperChildren, eff_blocks);
                            for (int32_t b = b0; b < b1 && seed_n < target_seed; ++b) {
                                block_order_[static_cast<size_t>(seed_n++)] =
                                    {std::numeric_limits<double>::infinity(), b, 0};
                                ++so.pad;
                            }
                        }
                    }
                }
                if (seed_n > 0) {
                    run_stage2_parallel(pq, idx_k_bytes, seq_len, /*order_start=*/0, seed_n,
                                        eff_topk, mode, /*use_order=*/true, /*use_dyn_tau=*/false,
                                        /*chunk_override=*/1);
                    seed_scores_.clear();
                    bool any_nonfinite = false;
                    for (int32_t t = 0; t < num_threads_; ++t) {
                        for (const auto& tok : thread_heaps_[static_cast<size_t>(t)]) {
                            if (!std::isfinite(tok.score)) { any_nonfinite = true; break; }
                            seed_scores_.push_back(tok.score);
                        }
                        if (any_nonfinite) break;
                    }
                    if (!any_nonfinite && static_cast<int32_t>(seed_scores_.size()) >= eff_topk) {
                        std::nth_element(seed_scores_.begin(), seed_scores_.begin() + (eff_topk - 1),
                                         seed_scores_.end(), std::greater<float>());
                        const double seed_tau = static_cast<double>(seed_scores_[static_cast<size_t>(eff_topk - 1)]);
                        if (std::isfinite(seed_tau) && seed_tau > tau_lb) tau_lb = seed_tau;
                    }
                    tau_global_.store(tau_lb, std::memory_order_relaxed);
                    for (int32_t r = 0; r < n_super; ++r) {
                        BlockOrder& so = super_order_[static_cast<size_t>(r)];
                        if (so.pad < 0) continue;
                        const double ub = block_ubs_[static_cast<size_t>(so.blk)];
                        if (std::isfinite(tau_lb) && std::isfinite(ub) && ub < tau_lb) { so.pad = -1; so.ub = -std::numeric_limits<double>::infinity(); }
                    }
                }
                // Stage-1 list: children of alive superblocks minus the seed blocks; every other child gets
                // count 0 so the static tau, the prune loop and the stats treat it as skipped (never read).
                stage1_list_.clear();
                for (int32_t r = 0; r < n_super; ++r) {
                    const BlockOrder& so = super_order_[static_cast<size_t>(r)];
                    const int32_t b0 = so.blk * kSuperChildren;
                    const int32_t b1 = std::min(b0 + kSuperChildren, eff_blocks);
                    if (so.pad < 0) {
                        for (int32_t b = b0; b < b1; ++b) block_cnts_[static_cast<size_t>(b)] = 0;
                        super_skipped += b1 - b0;
                        continue;
                    }
                    for (int32_t b = b0 + so.pad; b < b1; ++b) stage1_list_.push_back(b);
                    for (int32_t b = b0; b < b0 + so.pad; ++b) block_cnts_[static_cast<size_t>(b)] = 0;   // scored as seeds
                }
                }
            }
            // ---- Stage 1: Exact 0-FN Block Screening of the surviving children (all blocks when Stage-0 is off) ----
            run_stage1_parallel(pq, summaries, seq_len,
                                use_super ? static_cast<int32_t>(stage1_list_.size()) : eff_blocks,
                                include_eps_i4, bound_mode_,
                                use_super ? stage1_list_.data() : nullptr, /*summary_counts=*/false);

            // Compute exact token-weighted static tau_lb (guaranteed <= true K-th score). Pruned children
            // carry count 0, so they are ignored; with Stage-0 both values are valid LBs => take the max.
            const double tau1 = compute_static_tau_lb(eff_blocks, eff_topk);
            tau_lb = use_super ? std::max(tau_lb, tau1) : tau1;

            // Strictly prune ONLY when ub_b < tau_lb (keeps exact ties & all fail-closed blocks!).
            active_count = seed_n;                       // W49: seed blocks already sit in block_order_[0..seed_n)
            const int32_t n_iter = use_super ? static_cast<int32_t>(stage1_list_.size()) : eff_blocks;
            for (int32_t i = 0; i < n_iter; ++i) {
                const int32_t b = use_super ? stage1_list_[static_cast<size_t>(i)] : i;
                const uint32_t c = block_cnts_[static_cast<size_t>(b)];
                if (c == 0) {
                    ++skipped_count;
                    continue;
                }
                const double ub = block_ubs_[static_cast<size_t>(b)];
                if (std::isfinite(tau_lb) && std::isfinite(ub) && ub < tau_lb) {
                    ++skipped_count;
                } else {
                    block_order_[static_cast<size_t>(active_count++)] = {ub, b, 0};
                }
            }
        }


        tau_global_.store(tau_lb, std::memory_order_relaxed);

        const int32_t blk_need = std::max(1, (eff_topk + block_size_ - 1) / block_size_);
        if (use_dyn_tau && active_count > 0 && !use_super) {   // W49: the super path seeded before Stage-1
            const int32_t target_seed = std::min(
                std::max(num_threads_, blk_need * 2),
                std::max(1, (eff_topk * 2 + block_size_ - 1) / block_size_ + num_threads_));
            if (active_count > target_seed * 2) {
                seed_n = target_seed;
                // Put finite highest-UB blocks first so Wave 1 immediately warms tau_global
                // to the TRUE K-th score; +inf fail-closed blocks stay safely in Wave 2!
                const int32_t head = std::min(active_count, std::max(64, seed_n * 8));
                std::partial_sort(
                    block_order_.begin(),
                    block_order_.begin() + head,
                    block_order_.begin() + active_count,
                    [](const BlockOrder& a, const BlockOrder& b) {
                        const double ka = std::isfinite(a.ub) ? a.ub : -std::numeric_limits<double>::infinity();
                        const double kb = std::isfinite(b.ub) ? b.ub : -std::numeric_limits<double>::infinity();
                        return ka > kb;
                    });
            }
        }
        if (seed_n > 0 && !use_super) {
            // Wave 1: 1 hot block per thread (~10 us) to jump tau_global straight to true K-th score!
            run_stage2_parallel(pq, idx_k_bytes, seq_len, /*order_start=*/0, seed_n,
                                eff_topk, mode, /*use_order=*/true, /*use_dyn_tau=*/false,
                                /*chunk_override=*/1);
            // Exact global seed tau across Wave-1 disjoint blocks (0-FN guaranteed!).
            seed_scores_.clear();
            bool any_nonfinite = false;
            for (int32_t t = 0; t < num_threads_; ++t) {
                for (const auto& tok : thread_heaps_[static_cast<size_t>(t)]) {
                    if (!std::isfinite(tok.score)) {
                        any_nonfinite = true;
                        break;
                    }
                    seed_scores_.push_back(tok.score);
                }
                if (any_nonfinite) break;
            }
            if (!any_nonfinite && static_cast<int32_t>(seed_scores_.size()) >= eff_topk) {
                std::nth_element(seed_scores_.begin(),
                                 seed_scores_.begin() + (eff_topk - 1),
                                 seed_scores_.end(),
                                 std::greater<float>());
                const double seed_tau = static_cast<double>(seed_scores_[static_cast<size_t>(eff_topk - 1)]);
                if (std::isfinite(seed_tau) && seed_tau > tau_lb) {
                    tau_lb = seed_tau;
                    tau_global_.store(tau_lb, std::memory_order_relaxed);
                }
            }
        }
        if (seed_n > 0) {
            // Wave 2: scan remaining blocks, dynamically skipping every ub_b < tau_global!
            run_stage2_parallel(pq, idx_k_bytes, seq_len, /*order_start=*/seed_n,
                                active_count - seed_n, eff_topk, mode,
                                /*use_order=*/true, /*use_dyn_tau=*/true,
                                /*chunk_override=*/0);
        } else {
            run_stage2_parallel(pq, idx_k_bytes, seq_len, /*order_start=*/0, active_count,
                                eff_topk, mode, /*use_order=*/use_skip, /*use_dyn_tau=*/use_dyn_tau,
                                /*chunk_override=*/0);
        }

        // ---- Exact Deterministic Merge: (score DESC, idx ASC) ----
        merged_heap_.clear();
        int64_t total_scored  = 0;
        int64_t total_refined = 0;
        int32_t dyn_skipped   = 0;
        for (int32_t t = 0; t < num_threads_; ++t) {
            total_scored  += thread_tokens_scored_[static_cast<size_t>(t)];
            total_refined += thread_tokens_refined_[static_cast<size_t>(t)];
            dyn_skipped   += thread_blocks_skipped_[static_cast<size_t>(t)];
            const auto& th = thread_heaps_[static_cast<size_t>(t)];
            merged_heap_.insert(merged_heap_.end(), th.begin(), th.end());
        }
        skipped_count += dyn_skipped;
        const int32_t final_active = std::max(0, active_count - dyn_skipped);
        const double final_tau = tau_global_.load(std::memory_order_relaxed);

        const int32_t out_n = static_cast<int32_t>(std::min<size_t>(merged_heap_.size(),
                                                                    static_cast<size_t>(eff_topk)));
        if (static_cast<size_t>(out_n) < merged_heap_.size()) {
            std::partial_sort(merged_heap_.begin(),
                              merged_heap_.begin() + out_n,
                              merged_heap_.end(),
                              is_better_token);
        } else {
            std::sort(merged_heap_.begin(), merged_heap_.end(), is_better_token);
        }

        for (int32_t i = 0; i < out_n; ++i) {
            out_top_idx[i] = merged_heap_[static_cast<size_t>(i)].idx;
            if (out_top_scores != nullptr) {
                out_top_scores[i] = merged_heap_[static_cast<size_t>(i)].score;
            }
        }

        if (out_stats != nullptr) {
            out_stats->total_blocks   = eff_blocks;
            out_stats->active_blocks  = final_active;
            out_stats->skipped_blocks = skipped_count;
            out_stats->super_skipped_blocks = super_skipped;   // W49
            out_stats->total_tokens   = seq_len;
            out_stats->tokens_scored  = total_scored;
            out_stats->tokens_refined = total_refined;
            out_stats->top_count      = out_n;
            out_stats->tau_lb         = final_tau;
        }
        return out_n;
    }

    // Multi-query batched Top-K (M = 1..16 per DRAM pass, arbitrary total M chunked in 16s).
    // Amortizes DDR5 index reads across verify tokens (up to 4-5.5x higher key*query/s!)
    // while keeping exact 0-FN Opus 5.6 15-subset-norm per-(block, query) pruning.
    //   q_batch:           [num_queries, 4, 128]
    //   iw_batch:          [num_queries, 4]
    //   out_top_idx_batch: [num_queries, top_k]
    //   out_top_scores_batch (optional): [num_queries, top_k]
    //   out_counts_batch (optional):     [num_queries]
    void query_topk_batch(const float* q_batch,
                          const float* iw_batch,
                          int32_t num_queries,
                          const uint8_t* idx_k_bytes,
                          const Avx512BlockSummary* summaries,
                          int32_t seq_len,
                          int32_t n_blocks,
                          int32_t top_k,
                          int32_t* out_top_idx_batch,
                          float* out_top_scores_batch = nullptr,
                          int32_t* out_counts_batch = nullptr,
                          QueryStats* out_agg_stats = nullptr,
                          ScoreMode mode = ScoreMode::ExactF32,
                          bool enable_sid_skip = true,
                          bool include_eps_i4 = false) {
        if (out_agg_stats != nullptr) *out_agg_stats = QueryStats{};
        if (q_batch == nullptr || iw_batch == nullptr || idx_k_bytes == nullptr ||
            out_top_idx_batch == nullptr || num_queries <= 0 || seq_len <= 0 || top_k <= 0) {
            return;
        }
        if (num_queries == 1) {
            const int32_t cnt = query_topk_single_layer(
                q_batch, iw_batch, idx_k_bytes, summaries, seq_len, n_blocks, top_k,
                out_top_idx_batch, out_top_scores_batch, out_agg_stats,
                mode, enable_sid_skip, include_eps_i4);
            if (out_counts_batch != nullptr) out_counts_batch[0] = cnt;
            return;
        }

        const int32_t expected_blocks = (seq_len + block_size_ - 1) / block_size_;
        const int32_t eff_blocks = (summaries != nullptr && n_blocks > 0)
                                       ? std::min(n_blocks, expected_blocks)
                                       : expected_blocks;
        const int32_t eff_topk = std::min(top_k, seq_len);
        if (eff_blocks > reserved_blocks_ || eff_topk > reserved_topk_) {
            reserve_capacity(std::max(eff_blocks, reserved_blocks_),
                             std::max(eff_topk, reserved_topk_));
        }

        for (int32_t q0 = 0; q0 < num_queries; q0 += kMaxBatchQ) {
            const int32_t mg = std::min(kMaxBatchQ, num_queries - q0);
            query_topk_batch_group(
                q_batch + static_cast<size_t>(q0) * kNumHeads * kHeadDim,
                iw_batch + static_cast<size_t>(q0) * kNumHeads,
                mg, idx_k_bytes, summaries, seq_len, eff_blocks, eff_topk,
                out_top_idx_batch + static_cast<size_t>(q0) * top_k,
                out_top_scores_batch ? (out_top_scores_batch + static_cast<size_t>(q0) * top_k) : nullptr,
                top_k,
                out_counts_batch ? (out_counts_batch + q0) : nullptr,
                out_agg_stats, mode, enable_sid_skip, include_eps_i4);
        }
    }

    // Zero-allocation 8-layer decode query (or arbitrary num_layers).
    // `q_all` is [num_layers, 4, 128]; `iw_all` is [num_layers, 4];
    // `out_top_idx_all` is [num_layers, top_k]; `out_top_scores_all` optional [num_layers, top_k].
    void query_topk_8layers(const float* q_all,
                            const float* iw_all,
                            const LayerView* layers,
                            int32_t num_layers,
                            int32_t top_k,
                            int32_t* out_top_idx_all,
                            float* out_top_scores_all = nullptr,
                            int32_t* out_counts_all = nullptr,
                            QueryStats* out_agg_stats = nullptr,
                            ScoreMode mode = ScoreMode::ExactF32,
                            bool enable_sid_skip = true,
                            bool include_eps_i4 = false) {
        if (out_agg_stats != nullptr) *out_agg_stats = QueryStats{};
        for (int32_t l = 0; l < num_layers; ++l) {
            QueryStats st;
            const int32_t cnt = query_topk_single_layer(
                q_all + static_cast<size_t>(l) * kNumHeads * kHeadDim,
                iw_all + static_cast<size_t>(l) * kNumHeads,
                layers[l].idx_k_bytes,
                layers[l].summaries,
                layers[l].seq_len,
                layers[l].n_blocks,
                top_k,
                out_top_idx_all + static_cast<size_t>(l) * top_k,
                out_top_scores_all ? (out_top_scores_all + static_cast<size_t>(l) * top_k) : nullptr,
                out_agg_stats ? &st : nullptr,
                mode,
                enable_sid_skip,
                include_eps_i4);
            if (out_counts_all != nullptr) out_counts_all[l] = cnt;
            if (out_agg_stats != nullptr) {
                out_agg_stats->total_blocks   += st.total_blocks;
                out_agg_stats->active_blocks  += st.active_blocks;
                out_agg_stats->skipped_blocks += st.skipped_blocks;
                out_agg_stats->total_tokens   += st.total_tokens;
                out_agg_stats->tokens_scored  += st.tokens_scored;
                out_agg_stats->tokens_refined += st.tokens_refined;
                out_agg_stats->top_count      += st.top_count;
            }
        }
    }

    // Convenience: process a DoorbellSlot query if pending, zero allocations.
    bool service_doorbell(DoorbellSlot& slot,
                          uint64_t& last_seen_seq,
                          const uint8_t* idx_k_bytes,
                          const Avx512BlockSummary* summaries,
                          ScoreMode mode = ScoreMode::ExactF32,
                          bool enable_sid_skip = true) {
        if (!slot.has_pending_query(last_seen_seq)) return false;
        last_seen_seq = slot.seq_gpu_to_cpu.load(std::memory_order_acquire);
        float q_f32[kNumHeads * kHeadDim];
        slot.unpack_query_f32(q_f32);
        QueryStats st;
        const int32_t cnt = query_topk_single_layer(
            q_f32, slot.iw_scaled, idx_k_bytes, summaries,
            slot.seq_len, slot.n_blocks, std::min(slot.top_k, kTopKDefault),
            slot.top_idx, slot.top_scores, &st, mode, enable_sid_skip);
        slot.signal_result_ready(
            static_cast<uint32_t>(cnt),
            static_cast<uint32_t>(st.active_blocks),
            static_cast<uint32_t>(st.skipped_blocks),
            static_cast<float>(st.tau_lb));
        return true;
    }

private:
    enum class JobKind : uint8_t {
        Stage1 = 0,
        Stage2 = 1,
        BatchStage1 = 2,
        BatchStage2 = 3,
        // W46A: the three formerly-serial phases of query_topk_batch_group run on the pool.
        BatchStaticTau = 4,   // per-query static tau from private TauEntry[eff_blocks]
        BatchPrune    = 5,    // contiguous block ranges, private skip[16], ordered survivors
        BatchMerge    = 6,    // whole queries per worker, private ScoredToken[P * eff_topk]
    };

    struct TauEntry {
        double   lb    = 0.0;
        uint32_t count = 0;
    };


    struct BlockOrder {
        double  ub  = 0.0;
        int32_t blk = 0;
        int32_t pad = 0;
    };

    static constexpr int32_t kMaxThreadsCap = 128;
    static constexpr int32_t kMaxBatchQ     = 16;
    // ---------------------------------------------------------------- W46A ----
    // Deterministic contiguous partition of N items over P workers (Astra #9 §2):
    //   worker t owns [floor(t*N/P), floor((t+1)*N/P)); the ranges tile [0, N) exactly, so no
    //   tail item is ever left unclaimed. Same partition for all three batch jobs.
    static inline void range_for(int32_t t, int32_t P, int32_t N, int32_t& lo, int32_t& hi) noexcept {
        lo = static_cast<int32_t>(static_cast<int64_t>(t) * N / P);
        hi = static_cast<int32_t>(static_cast<int64_t>(t + 1) * N / P);
    }

    // 64-byte aligned, separately allocated backing store. The size is rounded up to a multiple of
    // 64 B plus one trailing cache line of exclusive slack, so two workers' buffers never share a
    // line. reset() may throw (aligned new) and is only ever called from ensure_batch_scratch,
    // i.e. before any noexcept worker job runs.
    struct AlignedBuf {
        void*  p     = nullptr;
        size_t bytes = 0;
        AlignedBuf() = default;
        AlignedBuf(const AlignedBuf&)            = delete;
        AlignedBuf& operator=(const AlignedBuf&) = delete;
        ~AlignedBuf() { release(); }
        void release() noexcept {
            if (p) { ::operator delete(p, std::align_val_t{64}); p = nullptr; }
            bytes = 0;
        }
        void reset(size_t n_bytes) {
            const size_t need = ((n_bytes + 63) / 64) * 64 + 64;
            if (p != nullptr && need <= bytes) return;    // never shrink inside a query
            release();
            p = ::operator new(need, std::align_val_t{64});
            bytes = need;
        }
        template <class T> T* as() noexcept { return static_cast<T*>(p); }   // alignof(T) <= 64
    };

    // Per-worker private scratch: one record per worker thread, each obtained through `new`
    // (alignas(64) => over-aligned new => its own allocation). Every field has a single writer
    // (its worker) between the dispatch/release and done/acquire barriers, or the caller after
    // the done barrier. Nothing here is shared between workers => zero false sharing.
    struct alignas(64) BatchWorker {
        AlignedBuf tau_buf;                           // BatchStaticTau: TauEntry[eff_blocks]
        AlignedBuf order_buf;                         // BatchPrune:   BlockOrder[range] (ascending b)
        AlignedBuf heap_buf;                          // BatchMerge:   ScoredToken[P * eff_topk]
        std::array<int32_t, kMaxBatchQ> skip{};       // BatchPrune:   private per-query skip counts
        std::array<int32_t, kMaxBatchQ> out_n{};      // BatchMerge:   private per-query output count
        int32_t  n_order  = 0;                        // survivors written by the last BatchPrune
        int32_t  range_lo = 0, range_hi = 0;          // last block range (diagnostics only)
        int32_t  q_lo     = 0, q_hi     = 0;          // last query range (diagnostics only)
        int64_t  scored   = 0;                        // BatchStage2 telemetry (accumulated per group)
        int64_t  refined  = 0;
    };

    // One cache line per query tau: raise_atomic_tau on different queries no longer share a line.
    struct alignas(64) AlignAtomicF64 {
        std::atomic<double> v{ -std::numeric_limits<double>::infinity() };
    };

    static void heap_push_topk(std::vector<ScoredToken>& heap,
                               int32_t top_k,
                               float score,
                               int32_t idx) noexcept {
        const ScoredToken cand{score, idx};
        if (static_cast<int32_t>(heap.size()) < top_k) {
            heap.push_back(cand);
            std::push_heap(heap.begin(), heap.end(), is_better_token);
        } else if (is_better_token(cand, heap.front())) {
            std::pop_heap(heap.begin(), heap.end(), is_better_token);
            heap.back() = cand;
            std::push_heap(heap.begin(), heap.end(), is_better_token);
        }
    }

    // W49: the heap front is the WORST retained entry; a NaN-scored entry at the front must never block
    // finite candidates from entering (the `score >= worst` fast path), so report it as -inf.
    static float heap_worst_score(const std::vector<ScoredToken>& heap) noexcept {
        const float w = heap.front().score;
        return std::isnan(w) ? -std::numeric_limits<float>::infinity() : w;
    }

    static void raise_atomic_tau(std::atomic<double>& target, double cand) noexcept {
        if (!std::isfinite(cand)) return;
        double cur = target.load(std::memory_order_relaxed);
        while (cand > cur && !target.compare_exchange_weak(cur, cand, std::memory_order_relaxed)) {
        }
    }

    double compute_static_tau_lb(int32_t eff_blocks, int32_t eff_topk) noexcept {
        int32_t n_finite_lb = 0;
        for (int32_t b = 0; b < eff_blocks; ++b) {
            const uint32_t c = block_cnts_[static_cast<size_t>(b)];
            const double lb  = block_lbs_[static_cast<size_t>(b)];
            if (c > 0 && std::isfinite(lb)) {
                tau_entries_[static_cast<size_t>(n_finite_lb++)] = {lb, c};
            }
        }
        if (n_finite_lb == 0) return -std::numeric_limits<double>::infinity();

        auto desc = [](const TauEntry& a, const TauEntry& b) { return a.lb > b.lb; };
        const int32_t blk_need = std::max(1, (eff_topk + block_size_ - 1) / block_size_);
        const int32_t head = std::min(n_finite_lb, std::max(32, blk_need * 2));
        std::partial_sort(tau_entries_.begin(), tau_entries_.begin() + head,
                          tau_entries_.begin() + n_finite_lb, desc);
        int64_t covered = 0;
        for (int32_t i = 0; i < head; ++i) {
            covered += static_cast<int64_t>(tau_entries_[static_cast<size_t>(i)].count);
            if (covered >= eff_topk) {
                return tau_entries_[static_cast<size_t>(i)].lb;
            }
        }
        if (head < n_finite_lb) {
            std::sort(tau_entries_.begin() + head, tau_entries_.begin() + n_finite_lb, desc);
            for (int32_t i = head; i < n_finite_lb; ++i) {
                covered += static_cast<int64_t>(tau_entries_[static_cast<size_t>(i)].count);
                if (covered >= eff_topk) {
                    return tau_entries_[static_cast<size_t>(i)].lb;
                }
            }
        }
        return -std::numeric_limits<double>::infinity();
    }

    double compute_static_tau_lb_from(const double* lbs, int32_t eff_blocks, int32_t eff_topk) noexcept {
        int32_t n_finite_lb = 0;
        for (int32_t b = 0; b < eff_blocks; ++b) {
            const uint32_t c = block_cnts_[static_cast<size_t>(b)];
            const double lb  = lbs[b];
            if (c > 0 && std::isfinite(lb)) {
                tau_entries_[static_cast<size_t>(n_finite_lb++)] = {lb, c};
            }
        }
        if (n_finite_lb == 0) return -std::numeric_limits<double>::infinity();
        auto desc = [](const TauEntry& a, const TauEntry& b) { return a.lb > b.lb; };
        const int32_t blk_need = std::max(1, (eff_topk + block_size_ - 1) / block_size_);
        const int32_t head = std::min(n_finite_lb, std::max(32, blk_need * 2));
        std::partial_sort(tau_entries_.begin(), tau_entries_.begin() + head,
                          tau_entries_.begin() + n_finite_lb, desc);
        int64_t covered = 0;
        for (int32_t i = 0; i < head; ++i) {
            covered += static_cast<int64_t>(tau_entries_[static_cast<size_t>(i)].count);
            if (covered >= eff_topk) return tau_entries_[static_cast<size_t>(i)].lb;
        }
        if (head < n_finite_lb) {
            std::sort(tau_entries_.begin() + head, tau_entries_.begin() + n_finite_lb, desc);
            for (int32_t i = head; i < n_finite_lb; ++i) {
                covered += static_cast<int64_t>(tau_entries_[static_cast<size_t>(i)].count);
                if (covered >= eff_topk) return tau_entries_[static_cast<size_t>(i)].lb;
            }
        }
        return -std::numeric_limits<double>::infinity();
    }


    // W46A: identical arithmetic and order to compute_static_tau_lb_from (ascending block insertion,
    // finite check, weighted count, head partial_sort then sort, same comparator) but the sort
    // buffer is the calling worker's private TauEntry[eff_blocks] => identical tau per query.
    double compute_static_tau_lb_into(TauEntry* entries, const double* lbs,
                                      int32_t eff_blocks, int32_t eff_topk) noexcept {
        int32_t n_finite_lb = 0;
        for (int32_t b = 0; b < eff_blocks; ++b) {
            const uint32_t c = block_cnts_[static_cast<size_t>(b)];
            const double lb  = lbs[b];
            if (c > 0 && std::isfinite(lb)) {
                entries[static_cast<size_t>(n_finite_lb++)] = {lb, c};
            }
        }
        if (n_finite_lb == 0) return -std::numeric_limits<double>::infinity();

        auto desc = [](const TauEntry& a, const TauEntry& b) { return a.lb > b.lb; };
        const int32_t blk_need = std::max(1, (eff_topk + block_size_ - 1) / block_size_);
        const int32_t head = std::min(n_finite_lb, std::max(32, blk_need * 2));
        std::partial_sort(entries, entries + head, entries + n_finite_lb, desc);
        int64_t covered = 0;
        for (int32_t i = 0; i < head; ++i) {
            covered += static_cast<int64_t>(entries[i].count);
            if (covered >= eff_topk) return entries[i].lb;
        }
        if (head < n_finite_lb) {
            std::sort(entries + head, entries + n_finite_lb, desc);
            for (int32_t i = head; i < n_finite_lb; ++i) {
                covered += static_cast<int64_t>(entries[i].count);
                if (covered >= eff_topk) return entries[i].lb;
            }
        }
        return -std::numeric_limits<double>::infinity();
    }
    void ensure_batch_scratch(int32_t eff_blocks, int32_t eff_topk) {
        // W46A: LB/UB rows are padded to a multiple of 8 doubles (one 64-B line) so two Stage-1
        // workers writing adjacent blocks of different queries never share a cache line.
        batch_pitch_ = (eff_blocks + 7) & ~7;
        const size_t need_b = static_cast<size_t>(batch_pitch_) * kMaxBatchQ;
        if (batch_lbs_.size() < need_b) batch_lbs_.resize(need_b);
        if (batch_ubs_.size() < need_b) batch_ubs_.resize(need_b);
        if (batch_pqs_.size() < static_cast<size_t>(kMaxBatchQ)) batch_pqs_.resize(static_cast<size_t>(kMaxBatchQ));
        if (thread_batch_heaps_.size() < static_cast<size_t>(num_threads_)) {
            thread_batch_heaps_.resize(static_cast<size_t>(num_threads_));
        }
        for (auto& vec : thread_batch_heaps_) {
            if (vec.size() < static_cast<size_t>(kMaxBatchQ)) vec.resize(static_cast<size_t>(kMaxBatchQ));
            for (auto& h : vec) {
                if (static_cast<int32_t>(h.capacity()) < eff_topk + 1) h.reserve(static_cast<size_t>(eff_topk + 1));
            }
        }
        // W46A: per-worker private scratch, sized here (may throw) before any noexcept job runs.
        if (static_cast<int32_t>(batch_workers_.size()) < num_threads_) {
            batch_workers_.resize(static_cast<size_t>(num_threads_));
            for (int32_t t = 0; t < num_threads_; ++t) {
                if (!batch_workers_[static_cast<size_t>(t)]) batch_workers_[static_cast<size_t>(t)].reset(new BatchWorker());
            }
        }
        const size_t max_range = static_cast<size_t>((eff_blocks + num_threads_ - 1) / num_threads_ + 1);
        for (int32_t t = 0; t < num_threads_; ++t) {
            BatchWorker& w = *batch_workers_[static_cast<size_t>(t)];
            w.tau_buf.reset(static_cast<size_t>(eff_blocks) * sizeof(TauEntry));
            w.order_buf.reset(max_range * sizeof(BlockOrder));
            w.heap_buf.reset(static_cast<size_t>(num_threads_) * static_cast<size_t>(eff_topk) * sizeof(ScoredToken));
        }
    }

    void query_topk_batch_group(const float* q_grp,
                                const float* iw_grp,
                                int32_t mg,
                                const uint8_t* idx_k_bytes,
                                const Avx512BlockSummary* summaries,
                                int32_t seq_len,
                                int32_t eff_blocks,
                                int32_t eff_topk,
                                int32_t* out_idx_grp,
                                float* out_scores_grp,
                                int32_t out_stride_topk,
                                int32_t* out_cnt_grp,
                                QueryStats* out_agg_stats,
                                ScoreMode mode,
                                bool enable_sid_skip,
                                bool include_eps_i4) {
        ensure_batch_scratch(eff_blocks, eff_topk);

        bool any_finite = false;
        for (int32_t qi = 0; qi < mg; ++qi) {
            prepare_query(q_grp + static_cast<size_t>(qi) * kNumHeads * kHeadDim,
                          iw_grp + static_cast<size_t>(qi) * kNumHeads,
                          batch_pqs_[static_cast<size_t>(qi)]);
            if (batch_pqs_[static_cast<size_t>(qi)].all_finite) any_finite = true;
        }

        const bool use_skip = enable_sid_skip && (summaries != nullptr) && (seq_len > eff_topk) && any_finite;
        const bool use_dyn_tau = use_skip && dynamic_tau_ && (mode != ScoreMode::VnniApprox);

        int32_t active_blocks_cnt = 0;
        int32_t seed_n            = 0;     // W49: the super path runs the seed wave before Stage-1
        bool    use_super         = false; // W49
        int32_t super_skipped     = 0;     // W49: per query, children never read by Stage-1
        for (int32_t qi = 0; qi < mg; ++qi) {
            batch_tau_global_[static_cast<size_t>(qi)].v.store(
                -std::numeric_limits<double>::infinity(), std::memory_order_relaxed);
            batch_static_skipped_[static_cast<size_t>(qi)] = 0;
        }

        // W46A: publish EVERY input the workers read before the first dispatch (Astra #9 §2:
        // eff_blocks / eff_topk used to be assigned only after BatchStage1). Nothing below changes
        // until the group's last dispatch has returned.
        job_batch_q_        = mg;
        job_eff_blocks_     = eff_blocks;
        job_pitch_          = batch_pitch_;
        job_topk_           = eff_topk;
        job_seq_len_        = seq_len;
        job_include_eps_i4_ = include_eps_i4;
        job_bound_mode_     = bound_mode_;
        job_mode_           = mode;
        job_idx_k_bytes_    = idx_k_bytes;
        job_summaries_      = summaries;
        job_out_idx_        = out_idx_grp;
        job_out_scores_     = out_scores_grp;
        job_out_stride_     = out_stride_topk;
        job_out_cnt_        = out_cnt_grp;

        // W46A job 3 inputs are published below; the heaps/counters are reset before any Stage-2 work because
        // the W49 super path runs its seed wave before Stage-1.
        for (int32_t t = 0; t < num_threads_; ++t) {
            for (int32_t qi = 0; qi < mg; ++qi) {
                thread_batch_heaps_[static_cast<size_t>(t)][static_cast<size_t>(qi)].clear();
                thread_batch_skipped_[static_cast<size_t>(t)][static_cast<size_t>(qi)] = 0;
            }
            thread_tokens_scored_[static_cast<size_t>(t)]  = 0;
            thread_tokens_refined_[static_cast<size_t>(t)] = 0;
            batch_workers_[static_cast<size_t>(t)]->scored  = 0;          // W46A: private, accumulated over seed + main wave
            batch_workers_[static_cast<size_t>(t)]->refined = 0;
        }

        if (!use_skip) {
            active_blocks_cnt = eff_blocks;
            for (int32_t qi = 0; qi < mg; ++qi) {
                for (int32_t b = 0; b < eff_blocks; ++b) {
                    batch_ubs_[static_cast<size_t>(qi) * batch_pitch_ + b] =
                        std::numeric_limits<double>::infinity();
                }
            }
        } else {
            // ---- W49 Stage 0a: superblock screen (16x fewer summaries, V-Cache resident) ----
            int32_t n_super = 0;
            const Avx512BlockSummary* supers = (super_enabled_ && eff_blocks >= kSuperMinBlocks)
                ? superblock_view(summaries, eff_blocks, n_super) : nullptr;
            use_super = (supers != nullptr);
            if (use_super) {
                job_batch_q_        = mg;
                job_summaries_      = supers;
                job_seq_len_        = n_super * kSuperChildren * block_size_;
                job_include_eps_i4_ = include_eps_i4;
                job_bound_mode_     = bound_mode_;
                job_eff_blocks_     = n_super;
                job_block_list_     = nullptr;
                job_use_summary_counts_ = true;
                dispatch_and_wait(JobKind::BatchStage1, n_super);
                job_use_summary_counts_ = false;
                // W46A job 1 on the superblocks: per-query static tau0 (LB_super <= every token in it).
                dispatch_and_wait(JobKind::BatchStaticTau, mg);
                // super_order_[g] = {max finite ub over the queries that need it, g, pad: -1 pruned / >=0 seed children}
                for (int32_t g = 0; g < n_super; ++g) {
                    // needed iff at least one query cannot skip it; ub = max finite ub over those queries
                    bool needed = false;
                    double mx = -std::numeric_limits<double>::infinity();
                    if (block_cnts_[static_cast<size_t>(g)] > 0) {
                        for (int32_t qi = 0; qi < mg; ++qi) {
                            const double ub = batch_ubs_[static_cast<size_t>(qi) * batch_pitch_ + g];
                            const double t  = batch_tau_global_[static_cast<size_t>(qi)].v.load(std::memory_order_relaxed);
                            const bool can_skip = std::isfinite(t) && std::isfinite(ub) && ub < t;
                            if (!can_skip) {
                                needed = true;
                                if (std::isfinite(ub) && ub > mx) mx = ub;
                            }
                        }
                    }
                    super_order_[static_cast<size_t>(g)] = {mx, g, needed ? 0 : -1};
                }
                // Nothing screenable, or a non-tail superblock is fail-closed (vaulted / NaN-scale child):
                // keep the W46A flow so the scoring order - and with it the heap's behaviour around NaN
                // scores - is unchanged. Production summaries are never fail-closed (is_vaulted=false).
                bool usable = true;
                for (int32_t g = 0; g < n_super; ++g) {
                    const BlockOrder& so = super_order_[static_cast<size_t>(g)];
                    if (so.blk == n_super - 1 || so.pad < 0) continue;   // tail group is fail-closed by design
                    if (!std::isfinite(so.ub)) usable = false;
                }
                use_super = usable;   // false => W46A flow below (list = all blocks, legacy seed wave)
                if (use_super) {
                // Seed wave from the highest-UB superblocks' children (any blocks warm tau; 0-FN), then
                // Stage 0b: the raised per-query taus prune every superblock all queries can skip.
                const int32_t blk_need0 = std::max(1, (eff_topk + block_size_ - 1) / block_size_);
                if (use_dyn_tau) {
                    const int32_t target_seed = std::min(
                        std::max(num_threads_, blk_need0 * 2),
                        std::max(1, (eff_topk * 2 + block_size_ - 1) / block_size_ + num_threads_));
                    int32_t alive_children = 0;
                    for (int32_t g = 0; g < n_super; ++g) {
                        if (super_order_[static_cast<size_t>(g)].pad >= 0) {
                            alive_children += std::min((g + 1) * kSuperChildren, eff_blocks) - g * kSuperChildren;
                        }
                    }
                    if (alive_children > target_seed * 2) {
                        const int32_t S = std::min(n_super, (target_seed + kSuperChildren - 1) / kSuperChildren + 1);
                        std::partial_sort(super_order_.begin(), super_order_.begin() + S, super_order_.begin() + n_super,
                                          [](const BlockOrder& a, const BlockOrder& b) { return a.ub > b.ub; });
                        for (int32_t r = 0; r < S && seed_n < target_seed; ++r) {
                            BlockOrder& so = super_order_[static_cast<size_t>(r)];
                            if (so.pad < 0) break;
                            const int32_t b0 = so.blk * kSuperChildren;
                            const int32_t b1 = std::min(b0 + kSuperChildren, eff_blocks);
                            for (int32_t b = b0; b < b1 && seed_n < target_seed; ++b) {
                                block_order_[static_cast<size_t>(seed_n)] =
                                    {std::numeric_limits<double>::infinity(), b, 0};
                                // BatchStage2 skips a (query, block) when batch_ubs_ < tau even with dyn-tau off:
                                // seed blocks have no Stage-1 bound yet, so pin them to +inf for every query.
                                for (int32_t qi = 0; qi < mg; ++qi) {
                                    batch_ubs_[static_cast<size_t>(qi) * batch_pitch_ + b] = std::numeric_limits<double>::infinity();
                                }
                                ++seed_n;
                                ++so.pad;
                            }
                        }
                    }
                }
                if (seed_n > 0) {
                    job_batch_q_     = mg;
                    job_idx_k_bytes_ = idx_k_bytes;
                    job_seq_len_     = seq_len;
                    job_topk_        = eff_topk;
                    job_mode_        = mode;
                    job_use_order_   = true;
                    job_order_start_    = 0;
                    job_use_dyn_tau_    = false;
                    job_chunk_override_ = 1;
                    dispatch_and_wait(JobKind::BatchStage2, seed_n);
                    for (int32_t qi = 0; qi < mg; ++qi) {
                        if (!batch_pqs_[static_cast<size_t>(qi)].all_finite) continue;
                        seed_scores_.clear();
                        bool bad = false;
                        for (int32_t t = 0; t < num_threads_; ++t) {
                            for (const auto& tok : thread_batch_heaps_[static_cast<size_t>(t)][static_cast<size_t>(qi)]) {
                                if (!std::isfinite(tok.score)) { bad = true; break; }
                                seed_scores_.push_back(tok.score);
                            }
                            if (bad) break;
                        }
                        if (!bad && static_cast<int32_t>(seed_scores_.size()) >= eff_topk) {
                            std::nth_element(seed_scores_.begin(), seed_scores_.begin() + (eff_topk - 1),
                                             seed_scores_.end(), std::greater<float>());
                            const double stau = static_cast<double>(seed_scores_[static_cast<size_t>(eff_topk - 1)]);
                            raise_atomic_tau(batch_tau_global_[static_cast<size_t>(qi)].v, stau);
                        }
                    }
                    for (int32_t r = 0; r < n_super; ++r) {
                        BlockOrder& so = super_order_[static_cast<size_t>(r)];
                        if (so.pad < 0) continue;
                        bool dead = (block_cnts_[static_cast<size_t>(so.blk)] > 0);
                        for (int32_t qi = 0; qi < mg && dead; ++qi) {
                            const double ub = batch_ubs_[static_cast<size_t>(qi) * batch_pitch_ + so.blk];
                            const double t  = batch_tau_global_[static_cast<size_t>(qi)].v.load(std::memory_order_relaxed);
                            if (!(std::isfinite(t) && std::isfinite(ub) && ub < t)) dead = false;
                        }
                        if (dead) { so.pad = -1; so.ub = -std::numeric_limits<double>::infinity(); }
                    }
                }
                // Stage-1 list: children of alive superblocks minus the seed blocks; every other child gets
                // count 0 so the static tau, the prune job and the stats treat it as skipped (never read).
                stage1_list_.clear();
                for (int32_t r = 0; r < n_super; ++r) {
                    const BlockOrder& so = super_order_[static_cast<size_t>(r)];
                    const int32_t b0 = so.blk * kSuperChildren;
                    const int32_t b1 = std::min(b0 + kSuperChildren, eff_blocks);
                    if (so.pad < 0) {
                        for (int32_t b = b0; b < b1; ++b) block_cnts_[static_cast<size_t>(b)] = 0;
                        super_skipped += b1 - b0;
                        continue;
                    }
                    for (int32_t b = b0 + so.pad; b < b1; ++b) stage1_list_.push_back(b);
                    for (int32_t b = b0; b < b0 + so.pad; ++b) block_cnts_[static_cast<size_t>(b)] = 0;   // scored as seeds
                }
                }
            }
            // ---- W46A jobs on the surviving children (all blocks when Stage-0 is off) ----
            job_batch_q_        = mg;
            job_summaries_      = summaries;
            job_seq_len_        = seq_len;
            job_include_eps_i4_ = include_eps_i4;
            job_bound_mode_     = bound_mode_;
            job_eff_blocks_     = eff_blocks;
            job_block_list_     = use_super ? stage1_list_.data() : nullptr;
            job_use_summary_counts_ = false;
            const int32_t n_iter = use_super ? static_cast<int32_t>(stage1_list_.size()) : eff_blocks;
            dispatch_and_wait(JobKind::BatchStage1, n_iter);

            // W46A job 1 (replaces the serial per-query static tau): whole queries per worker, each
            // with its private TauEntry[eff_blocks]; per-query tau raised through batch_tau_global_.
            dispatch_and_wait(JobKind::BatchStaticTau, mg);

            // W46A job 2 (replaces the serial block prune): contiguous ranges per worker with private
            // skip[16] and ordered survivor lists; the caller concatenates the ranges in range order
            // (== ascending b, byte-identical block_order_) and sums the skip counts.
            const int32_t Pp = dispatch_and_wait(JobKind::BatchPrune, n_iter);
            active_blocks_cnt = seed_n;                       // W49: seed blocks already sit in block_order_[0..seed_n)
            for (int32_t t = 0; t < Pp; ++t) {
                const BatchWorker& w = *batch_workers_[static_cast<size_t>(t)];
                if (w.n_order > 0) {
                    std::memcpy(block_order_.data() + active_blocks_cnt, w.order_buf.p,
                                static_cast<size_t>(w.n_order) * sizeof(BlockOrder));
                    active_blocks_cnt += w.n_order;
                }
            }
            for (int32_t qi = 0; qi < mg; ++qi) {
                int32_t s = 0;
                for (int32_t t = 0; t < Pp; ++t) s += batch_workers_[static_cast<size_t>(t)]->skip[static_cast<size_t>(qi)];
                batch_static_skipped_[static_cast<size_t>(qi)] = s;
            }
            job_block_list_ = nullptr;
        }


        const int32_t blk_need = std::max(1, (eff_topk + block_size_ - 1) / block_size_);
        if (use_dyn_tau && active_blocks_cnt > 0 && !use_super) {   // W49: the super path seeded before Stage-1
            const int32_t target_seed = std::min(
                std::max(num_threads_, blk_need * 2),
                std::max(1, (eff_topk * 2 + block_size_ - 1) / block_size_ + num_threads_));
            if (active_blocks_cnt > target_seed * 2) {
                seed_n = target_seed;
                const int32_t head = std::min(active_blocks_cnt, std::max(64, seed_n * 8));
                std::partial_sort(
                    block_order_.begin(), block_order_.begin() + head,
                    block_order_.begin() + active_blocks_cnt,
                    [](const BlockOrder& a, const BlockOrder& b) { return a.ub > b.ub; });
            }
        }

        job_batch_q_     = mg;
        job_eff_blocks_  = eff_blocks;
        job_idx_k_bytes_ = idx_k_bytes;
        job_seq_len_     = seq_len;
        job_topk_        = eff_topk;
        job_mode_        = mode;
        job_use_order_   = use_skip;

        if (seed_n > 0 && !use_super) {   // W49: the super path already ran its seed wave
            job_order_start_    = 0;
            job_use_dyn_tau_    = false;
            job_chunk_override_ = 1;
            dispatch_and_wait(JobKind::BatchStage2, seed_n);

            for (int32_t qi = 0; qi < mg; ++qi) {
                if (!batch_pqs_[static_cast<size_t>(qi)].all_finite) continue;
                seed_scores_.clear();
                bool bad = false;
                for (int32_t t = 0; t < num_threads_; ++t) {
                    for (const auto& tok : thread_batch_heaps_[static_cast<size_t>(t)][static_cast<size_t>(qi)]) {
                        if (!std::isfinite(tok.score)) { bad = true; break; }
                        seed_scores_.push_back(tok.score);
                    }
                    if (bad) break;
                }
                if (!bad && static_cast<int32_t>(seed_scores_.size()) >= eff_topk) {
                    std::nth_element(seed_scores_.begin(), seed_scores_.begin() + (eff_topk - 1),
                                     seed_scores_.end(), std::greater<float>());
                    const double stau = static_cast<double>(seed_scores_[static_cast<size_t>(eff_topk - 1)]);
                    raise_atomic_tau(batch_tau_global_[static_cast<size_t>(qi)].v, stau);
                }
            }

            job_order_start_    = seed_n;
            job_use_dyn_tau_    = true;
            job_chunk_override_ = 0;
            dispatch_and_wait(JobKind::BatchStage2, active_blocks_cnt - seed_n);
        } else if (seed_n > 0) {
            // W49 super path: the seed wave already ran before Stage-1; scan the rest with dynamic pruning.
            job_order_start_    = seed_n;
            job_use_dyn_tau_    = true;
            job_chunk_override_ = 0;
            dispatch_and_wait(JobKind::BatchStage2, active_blocks_cnt - seed_n);
        } else {
            job_order_start_    = 0;
            job_use_dyn_tau_    = use_dyn_tau;
            job_chunk_override_ = 0;
            dispatch_and_wait(JobKind::BatchStage2, active_blocks_cnt);
        }

        int64_t total_scored  = 0;
        int64_t total_refined = 0;
        for (int32_t t = 0; t < num_threads_; ++t) {
            total_scored  += batch_workers_[static_cast<size_t>(t)]->scored;    // W46A: private counters
            total_refined += batch_workers_[static_cast<size_t>(t)]->refined;
        }

        // W46A job 3 (replaces the serial merge): whole queries per worker, each concatenating the
        // per-thread heaps in tid order into its private ScoredToken[P * eff_topk] and running the
        // identical partial_sort/sort with is_better_token; outputs are copied (staged), counts and
        // stats are reduced here by the caller in query order.
        const int32_t Pm = dispatch_and_wait(JobKind::BatchMerge, mg);
        for (int32_t qi = 0; qi < mg; ++qi) {
            int32_t skip_qi = batch_static_skipped_[static_cast<size_t>(qi)];
            for (int32_t t = 0; t < num_threads_; ++t) {
                skip_qi += thread_batch_skipped_[static_cast<size_t>(t)][static_cast<size_t>(qi)];
            }
            int32_t out_n = 0;
            if (out_cnt_grp) {
                out_n = out_cnt_grp[qi];
            } else {
                for (int32_t t = 0; t < Pm; ++t) {
                    int32_t lo, hi;
                    range_for(t, Pm, mg, lo, hi);
                    if (qi >= lo && qi < hi) {
                        out_n = batch_workers_[static_cast<size_t>(t)]->out_n[static_cast<size_t>(qi)];
                        break;
                    }
                }
            }
            if (out_agg_stats) {
                out_agg_stats->total_blocks   += eff_blocks;
                out_agg_stats->skipped_blocks += skip_qi;
                out_agg_stats->super_skipped_blocks += super_skipped;   // W49
                out_agg_stats->active_blocks  += std::max(0, eff_blocks - skip_qi);
                out_agg_stats->total_tokens   += seq_len;
                out_agg_stats->top_count      += out_n;
            }
        }
        if (out_agg_stats) {
            out_agg_stats->tokens_scored  += total_scored;
            out_agg_stats->tokens_refined += total_refined;
        }
    }

    void execute_stage1_worker(int32_t /*tid*/) noexcept {
        const int32_t total = job_total_items_;
        const int32_t chunk = std::max(16, total / (num_threads_ * 4 + 1));
        const BoundMode bmode = job_bound_mode_;
        const int32_t* list   = job_block_list_;          // W49: optional survivor list (null = 0..n-1)
        const bool sum_counts = job_use_summary_counts_;  // W49: superblock pass takes counts from the summaries
        for (;;) {
            const int32_t start = work_cursor_.fetch_add(chunk, std::memory_order_relaxed);
            if (start >= total) break;
            const int32_t end = std::min(total, start + chunk);
            for (int32_t i = start; i < end; ++i) {
                const int32_t b = list ? list[i] : i;
#if defined(__GNUC__) || defined(__clang__)
                if (i + 2 < end) __builtin_prefetch(job_summaries_ + (list ? list[i + 2] : i + 2), 0, 1);
#endif
                const int64_t tok_start = static_cast<int64_t>(b) * block_size_;
                const int64_t tok_rem   = static_cast<int64_t>(job_seq_len_) - tok_start;
                const uint32_t valid_c  = sum_counts
                    ? std::min<uint32_t>(job_summaries_[b].valid_count,
                                         static_cast<uint32_t>(kSuperChildren) * static_cast<uint32_t>(block_size_))
                    : (tok_rem > 0 ? static_cast<uint32_t>(std::min<int64_t>(tok_rem, block_size_)) : 0u);
                block_cnts_[static_cast<size_t>(b)] = valid_c;
                if (valid_c == 0) {
                    block_lbs_[static_cast<size_t>(b)] = -std::numeric_limits<double>::infinity();
                    block_ubs_[static_cast<size_t>(b)] = -std::numeric_limits<double>::infinity();
                    continue;
                }
                double lb = 0.0, ub = 0.0;
                compute_block_bounds_zero_fn_mode(*job_pq_, job_summaries_[b], job_include_eps_i4_, bmode, lb, ub);
                block_lbs_[static_cast<size_t>(b)] = lb;
                block_ubs_[static_cast<size_t>(b)] = ub;
            }
        }
    }
    void execute_batch_stage1_worker(int32_t /*tid*/) noexcept {
        const int32_t total = job_total_items_;
        const int32_t mg    = job_batch_q_;
        // W46A: chunk rounded up to a multiple of 8 blocks so that two workers never write the same
        // 64-B LB/UB line (row pitch is a multiple of 8 doubles).
        const int32_t chunk = (std::max(16, total / (num_threads_ * 4 + 1)) + 7) & ~7;
        const BoundMode bmode = job_bound_mode_;
        const int32_t* list   = job_block_list_;          // W49
        const bool sum_counts = job_use_summary_counts_;  // W49
        for (;;) {
            const int32_t start = work_cursor_.fetch_add(chunk, std::memory_order_relaxed);
            if (start >= total) break;
            const int32_t end = std::min(total, start + chunk);
            for (int32_t i = start; i < end; ++i) {
                const int32_t b = list ? list[i] : i;
#if defined(__GNUC__) || defined(__clang__)
                if (i + 2 < end) __builtin_prefetch(job_summaries_ + (list ? list[i + 2] : i + 2), 0, 1);
#endif
                const int64_t tok_start = static_cast<int64_t>(b) * block_size_;
                const int64_t tok_rem   = static_cast<int64_t>(job_seq_len_) - tok_start;
                const uint32_t valid_c  = sum_counts
                    ? std::min<uint32_t>(job_summaries_[b].valid_count,
                                         static_cast<uint32_t>(kSuperChildren) * static_cast<uint32_t>(block_size_))
                    : (tok_rem > 0 ? static_cast<uint32_t>(std::min<int64_t>(tok_rem, block_size_)) : 0u);
                block_cnts_[static_cast<size_t>(b)] = valid_c;
                if (valid_c == 0) {
                    for (int32_t qi = 0; qi < mg; ++qi) {
                        batch_lbs_[static_cast<size_t>(qi) * job_pitch_ + b] = -std::numeric_limits<double>::infinity();
                        batch_ubs_[static_cast<size_t>(qi) * job_pitch_ + b] = -std::numeric_limits<double>::infinity();
                    }
                    continue;
                }
                const Avx512BlockSummary& sum = job_summaries_[b];
                for (int32_t qi = 0; qi < mg; ++qi) {
                    double lb = 0.0, ub = 0.0;
                    compute_block_bounds_zero_fn_mode(batch_pqs_[static_cast<size_t>(qi)], sum,
                                                      job_include_eps_i4_, bmode, lb, ub);
                    batch_lbs_[static_cast<size_t>(qi) * job_pitch_ + b] = lb;
                    batch_ubs_[static_cast<size_t>(qi) * job_pitch_ + b] = ub;
                }
            }
        }
    }

    // ---- W46A job 1: static tau, whole queries per worker ------------------------------------------
    // Bit-identical to the former serial loop: compute_static_tau_lb_into has the same arithmetic
    // and ordering as compute_static_tau_lb_from, only the sort buffer is this worker's private
    // TauEntry[eff_blocks]. Non-finite queries keep the -inf tau (every block stays needed).
    void execute_batch_static_tau_worker(int32_t tid) noexcept {
        const int32_t P = job_workers_, mg = job_batch_q_, eff_blocks = job_eff_blocks_, eff_topk = job_topk_;
        const int32_t pitch = job_pitch_;
        BatchWorker& w = *batch_workers_[static_cast<size_t>(tid)];
        TauEntry* tau = w.tau_buf.as<TauEntry>();
        range_for(tid, P, mg, w.q_lo, w.q_hi);
        for (int32_t qi = w.q_lo; qi < w.q_hi; ++qi) {
            const double t = batch_pqs_[static_cast<size_t>(qi)].all_finite
                ? compute_static_tau_lb_into(tau, batch_lbs_.data() + static_cast<size_t>(qi) * pitch, eff_blocks, eff_topk)
                : -std::numeric_limits<double>::infinity();
            // W49: monotone raise (identical to the former store: tau starts at -inf; with superblocks the
            // seed wave may already have raised it, and both values are valid K-th-score lower bounds).
            raise_atomic_tau(batch_tau_global_[static_cast<size_t>(qi)].v, t);
        }
    }

    // ---- W46A job 2: prune, contiguous block ranges, private skip[], ordered survivors -----------
    // Same strict finite-checked ub < tau test as the serial loop; survivors are appended in
    // ascending b inside each range and the caller concatenates ranges in order => byte-identical
    // block_order_. skip[] is private per worker and summed by the caller (integers: order-free).
    void execute_batch_prune_worker(int32_t tid) noexcept {
        const int32_t P = job_workers_, mg = job_batch_q_, pitch = job_pitch_;
        BatchWorker& w = *batch_workers_[static_cast<size_t>(tid)];
        BlockOrder* order = w.order_buf.as<BlockOrder>();
        const int32_t* list = job_block_list_;     // W49: optional survivor list (null = 0..n-1)
        w.skip.fill(0);
        w.n_order = 0;
        range_for(tid, P, job_total_items_, w.range_lo, w.range_hi);
        for (int32_t i = w.range_lo; i < w.range_hi; ++i) {
            const int32_t b = list ? list[i] : i;
            if (block_cnts_[static_cast<size_t>(b)] == 0) {
                for (int32_t qi = 0; qi < mg; ++qi) ++w.skip[static_cast<size_t>(qi)];
                continue;
            }
            bool any_needed = false;
            double max_fin_ub = -std::numeric_limits<double>::infinity();
            for (int32_t qi = 0; qi < mg; ++qi) {
                const double ub = batch_ubs_[static_cast<size_t>(qi) * pitch + b];
                const double t  = batch_tau_global_[static_cast<size_t>(qi)].v.load(std::memory_order_relaxed);
                if (std::isfinite(t) && std::isfinite(ub) && ub < t) {
                    ++w.skip[static_cast<size_t>(qi)];
                } else {
                    any_needed = true;
                    if (std::isfinite(ub) && ub > max_fin_ub) max_fin_ub = ub;
                }
            }
            if (any_needed) order[w.n_order++] = {max_fin_ub, b, 0};
        }
    }

    void execute_stage2_worker(int32_t tid) noexcept {
        auto& heap = thread_heaps_[static_cast<size_t>(tid)];
        const int32_t total_items  = job_total_items_;
        const int32_t order_start  = job_order_start_;
        const int32_t top_k        = job_topk_;
        const int32_t seq_len      = job_seq_len_;
        const uint8_t* base        = job_idx_k_bytes_;
        const PreparedQuery& pq    = *job_pq_;
        const ScoreMode mode       = job_mode_;
        const bool use_order       = job_use_order_;
        const bool use_dyn_tau     = job_use_dyn_tau_;
        const int32_t chunk = (job_chunk_override_ > 0)
                                  ? job_chunk_override_
                                  : (use_dyn_tau
                                         ? std::max(1, std::min(64, total_items / (num_threads_ * 8 + 1)))
                                         : std::max(1, (total_items + num_threads_ * 4 - 1) / (num_threads_ * 4)));

        int64_t scored_local  = 0;
        int64_t refined_local = 0;
        int32_t skipped_local = 0;
        alignas(64) float blk_scores[kBlockSize];

        for (;;) {
            const int32_t start = work_cursor_.fetch_add(chunk, std::memory_order_relaxed);
            if (start >= total_items) break;
            const int32_t end = std::min(total_items, start + chunk);

            for (int32_t off = start; off < end; ++off) {
                const int32_t ai = order_start + off;
                int32_t b;
                if (use_order) {
                    const BlockOrder& ord = block_order_[static_cast<size_t>(ai)];
                    if (use_dyn_tau) {
                        const double cur_tau = tau_global_.load(std::memory_order_relaxed);
                        if (std::isfinite(cur_tau) && std::isfinite(ord.ub) && ord.ub < cur_tau) {
                            ++skipped_local;
                            continue;
                        }
                    }
                    b = ord.blk;
                } else {
                    b = ai;
                }

                const int64_t tok_start = static_cast<int64_t>(b) * block_size_;
                const int64_t tok_end   = std::min<int64_t>(seq_len, tok_start + block_size_);
                const int32_t cnt       = static_cast<int32_t>(tok_end - tok_start);
                const uint8_t* row      = base + static_cast<size_t>(tok_start) * kRowBytesI4;

                if (mode == ScoreMode::ExactF32 && cnt <= kBlockSize) {
                    score_block_exact_avx512(pq, row, cnt, blk_scores);
                    scored_local += cnt;
                    if (static_cast<int32_t>(heap.size()) < top_k) {
                        for (int32_t t = 0; t < cnt; ++t) {
                            heap_push_topk(heap, top_k, blk_scores[t], static_cast<int32_t>(tok_start + t));
                        }
                    } else {
                        float worst = heap_worst_score(heap);
                        for (int32_t t = 0; t < cnt; ++t) {
                            const float sc = blk_scores[t];
                            if (sc >= worst) {
                                heap_push_topk(heap, top_k, sc, static_cast<int32_t>(tok_start + t));
                                worst = heap_worst_score(heap);
                            }
                        }
                    }
                    if (use_dyn_tau && static_cast<int32_t>(heap.size()) >= top_k) {
                        raise_atomic_tau(tau_global_, static_cast<double>(heap.front().score));
                    }
                } else if (mode == ScoreMode::VnniApprox && cnt <= kBlockSize) {
                    score_block_vnni_approx_dpbusd(pq, row, cnt, blk_scores);
                    scored_local += cnt;
                    if (static_cast<int32_t>(heap.size()) < top_k) {
                        for (int32_t t = 0; t < cnt; ++t) {
                            heap_push_topk(heap, top_k, blk_scores[t], static_cast<int32_t>(tok_start + t));
                        }
                    } else {
                        float worst = heap_worst_score(heap);
                        for (int32_t t = 0; t < cnt; ++t) {
                            const float sc = blk_scores[t];
                            if (sc >= worst) {
                                heap_push_topk(heap, top_k, sc, static_cast<int32_t>(tok_start + t));
                                worst = heap_worst_score(heap);
                            }
                        }
                    }
                } else if (mode == ScoreMode::ExactF32) {
                    for (int64_t j = tok_start; j < tok_end; ++j, row += kRowBytesI4) {
                        const float sc = score_row_exact_avx512(pq, row);
                        heap_push_topk(heap, top_k, sc, static_cast<int32_t>(j));
                        ++scored_local;
                    }
                    if (use_dyn_tau && static_cast<int32_t>(heap.size()) >= top_k) {
                        raise_atomic_tau(tau_global_, static_cast<double>(heap.front().score));
                    }
                } else if (mode == ScoreMode::VnniApprox) {
                    for (int64_t j = tok_start; j < tok_end; ++j, row += kRowBytesI4) {
                        const float sc = score_row_vnni_dpbusd(pq, row, nullptr);
                        heap_push_topk(heap, top_k, sc, static_cast<int32_t>(j));
                        ++scored_local;
                    }
                } else if (cnt <= kBlockSize) {
                    // Vectorized VPDPBUSD certified 0-FN screen + ExactF32 refinement
                    score_block_vnni_ub_dpbusd(pq, row, cnt, blk_scores);
                    scored_local += cnt;
                    const double global_tau = tau_global_.load(std::memory_order_relaxed);
                    double dyn_tau = (static_cast<int32_t>(heap.size()) >= top_k)
                                         ? std::max(global_tau, static_cast<double>(heap.front().score))
                                         : global_tau;
                    for (int32_t t = 0; t < cnt; ++t) {
                        const float ub_row = blk_scores[t];
                        if (!std::isfinite(dyn_tau) || !std::isfinite(ub_row) ||
                            static_cast<double>(ub_row) >= dyn_tau) {
                            const float sc = score_row_exact_avx512(
                                pq, row + static_cast<size_t>(t) * kRowBytesI4);
                            heap_push_topk(heap, top_k, sc, static_cast<int32_t>(tok_start + t));
                            ++refined_local;
                            if (static_cast<int32_t>(heap.size()) >= top_k) {
                                dyn_tau = std::max(dyn_tau, static_cast<double>(heap.front().score));
                            }
                        }
                    }
                    if (use_dyn_tau && static_cast<int32_t>(heap.size()) >= top_k) {
                        raise_atomic_tau(tau_global_, static_cast<double>(heap.front().score));
                    }
                } else {
                    const double global_tau = tau_global_.load(std::memory_order_relaxed);
                    double dyn_tau = (static_cast<int32_t>(heap.size()) >= top_k)
                                         ? std::max(global_tau, static_cast<double>(heap.front().score))
                                         : global_tau;
                    for (int64_t j = tok_start; j < tok_end; ++j, row += kRowBytesI4) {
                        float ub_row = 0.0f;
                        score_row_vnni_dpbusd(pq, row, &ub_row);
                        ++scored_local;
                        if (!std::isfinite(dyn_tau) || !std::isfinite(ub_row) ||
                            static_cast<double>(ub_row) >= dyn_tau) {
                            const float sc = score_row_exact_avx512(pq, row);
                            heap_push_topk(heap, top_k, sc, static_cast<int32_t>(j));
                            ++refined_local;
                            if (static_cast<int32_t>(heap.size()) >= top_k) {
                                dyn_tau = std::max(dyn_tau, static_cast<double>(heap.front().score));
                            }
                        }
                    }
                    if (use_dyn_tau && static_cast<int32_t>(heap.size()) >= top_k) {
                        raise_atomic_tau(tau_global_, static_cast<double>(heap.front().score));
                    }
                }
            }
        }

        thread_tokens_scored_[static_cast<size_t>(tid)]  = scored_local;
        thread_tokens_refined_[static_cast<size_t>(tid)] = refined_local;
        thread_blocks_skipped_[static_cast<size_t>(tid)] = skipped_local;
    }

    void execute_batch_stage2_worker(int32_t tid) noexcept {
        auto& heaps = thread_batch_heaps_[static_cast<size_t>(tid)];
        auto& skips = thread_batch_skipped_[static_cast<size_t>(tid)];
        const int32_t total_items = job_total_items_;
        const int32_t order_start = job_order_start_;
        const int32_t mg          = job_batch_q_;
        const int32_t top_k       = job_topk_;
        const int32_t seq_len     = job_seq_len_;
        const uint8_t* base       = job_idx_k_bytes_;
        const ScoreMode mode      = job_mode_;
        const bool use_order      = job_use_order_;
        const bool use_dyn_tau    = job_use_dyn_tau_;
        const int32_t chunk = (job_chunk_override_ > 0)
                                  ? job_chunk_override_
                                  : (use_dyn_tau
                                         ? std::max(1, std::min(64, total_items / (num_threads_ * 8 + 1)))
                                         : std::max(1, (total_items + num_threads_ * 4 - 1) / (num_threads_ * 4)));

        int64_t scored_local  = 0;
        int64_t refined_local = 0;
        alignas(64) float blk_scores[4 * kBlockSize];

        for (;;) {
            const int32_t start = work_cursor_.fetch_add(chunk, std::memory_order_relaxed);
            if (start >= total_items) break;
            const int32_t end = std::min(total_items, start + chunk);

            for (int32_t off = start; off < end; ++off) {
                const int32_t ai = order_start + off;
                const int32_t b = use_order ? block_order_[static_cast<size_t>(ai)].blk : ai;

                const PreparedQuery* active_pqs[kMaxBatchQ];
                int32_t who[kMaxBatchQ];
                int32_t m = 0;
                for (int32_t qi = 0; qi < mg; ++qi) {
                    if (use_order) {
                        const double ub = batch_ubs_[static_cast<size_t>(qi) * job_pitch_ + b];
                        const double cur_tau = batch_tau_global_[static_cast<size_t>(qi)].v.load(std::memory_order_relaxed);
                        if (std::isfinite(cur_tau) && std::isfinite(ub) && ub < cur_tau) {
                            ++skips[static_cast<size_t>(qi)];
                            continue;
                        }
                    }
                    active_pqs[m] = &batch_pqs_[static_cast<size_t>(qi)];
                    who[m++] = qi;
                }
                if (m == 0) continue;

                const int64_t tok_start = static_cast<int64_t>(b) * block_size_;
                const int64_t tok_end   = std::min<int64_t>(seq_len, tok_start + block_size_);
                const int32_t cnt       = static_cast<int32_t>(tok_end - tok_start);
                const uint8_t* row      = base + static_cast<size_t>(tok_start) * kRowBytesI4;

                if (cnt <= kBlockSize && mode == ScoreMode::ExactF32) {
                    // Query-outer over the 18 KiB block (stays hot in 32 KiB L1D cache!):
                    // DDR5 is read ONCE by query 0; queries 1..m-1 hit L1D with zero query reload!
                    for (int32_t i = 0; i < m; ++i) {
                        const int32_t qi = who[i];
                        score_block_exact_avx512(*active_pqs[i], row, cnt, blk_scores);
                        scored_local += cnt;
                        auto& h = heaps[static_cast<size_t>(qi)];
                        if (static_cast<int32_t>(h.size()) < top_k) {
                            for (int32_t t = 0; t < cnt; ++t) {
                                heap_push_topk(h, top_k, blk_scores[t], static_cast<int32_t>(tok_start + t));
                            }
                        } else {
                            float worst = heap_worst_score(h);
                            for (int32_t t = 0; t < cnt; ++t) {
                                if (blk_scores[t] >= worst) {
                                    heap_push_topk(h, top_k, blk_scores[t], static_cast<int32_t>(tok_start + t));
                                    worst = heap_worst_score(h);
                                }
                            }
                        }
                        if (use_dyn_tau && batch_pqs_[static_cast<size_t>(qi)].all_finite &&
                            static_cast<int32_t>(h.size()) >= top_k) {
                            raise_atomic_tau(batch_tau_global_[static_cast<size_t>(qi)].v,
                                             static_cast<double>(h.front().score));
                        }
                    }
                } else if (cnt <= kBlockSize && mode == ScoreMode::VnniApprox) {
                    // Query-outer register-pinned VPDPBUSD over the 18 KiB L1D-resident block!
                    // All 8 query ZMMs stay pinned in registers (151.7 Mrow/s/core -> ~2.4 GKq/s @ 16T!).
                    for (int32_t i = 0; i < m; ++i) {
                        score_block_vnni_approx_dpbusd(*active_pqs[i], row, cnt, blk_scores);
                        scored_local += cnt;
                        auto& h = heaps[static_cast<size_t>(who[i])];
                        if (static_cast<int32_t>(h.size()) < top_k) {
                            for (int32_t t = 0; t < cnt; ++t) {
                                heap_push_topk(h, top_k, blk_scores[t], static_cast<int32_t>(tok_start + t));
                            }
                        } else {
                            float worst = heap_worst_score(h);
                            for (int32_t t = 0; t < cnt; ++t) {
                                if (blk_scores[t] >= worst) {
                                    heap_push_topk(h, top_k, blk_scores[t], static_cast<int32_t>(tok_start + t));
                                    worst = heap_worst_score(h);
                                }
                            }
                        }
                    }
                } else {
                    for (int32_t i = 0; i < m; ++i) {
                        const int32_t qi = who[i];
                        const PreparedQuery& pq = *active_pqs[i];
                        auto& h = heaps[static_cast<size_t>(qi)];
                        if (mode == ScoreMode::VnniScreenExactRefine && cnt <= kBlockSize) {
                            score_block_vnni_ub_dpbusd(pq, row, cnt, blk_scores);
                            scored_local += cnt;
                            const double global_tau = batch_tau_global_[static_cast<size_t>(qi)].v.load(std::memory_order_relaxed);
                            double dyn_tau = (static_cast<int32_t>(h.size()) >= top_k)
                                                 ? std::max(global_tau, static_cast<double>(h.front().score))
                                                 : global_tau;
                            for (int32_t t = 0; t < cnt; ++t) {
                                if (!std::isfinite(dyn_tau) || !std::isfinite(blk_scores[t]) ||
                                    static_cast<double>(blk_scores[t]) >= dyn_tau) {
                                    const float sc = score_row_exact_avx512(
                                        pq, row + static_cast<size_t>(t) * kRowBytesI4);
                                    heap_push_topk(h, top_k, sc, static_cast<int32_t>(tok_start + t));
                                    ++refined_local;
                                    if (static_cast<int32_t>(h.size()) >= top_k) {
                                        dyn_tau = std::max(dyn_tau, static_cast<double>(h.front().score));
                                    }
                                }
                            }
                            if (use_dyn_tau && batch_pqs_[static_cast<size_t>(qi)].all_finite &&
                                static_cast<int32_t>(h.size()) >= top_k) {
                                raise_atomic_tau(batch_tau_global_[static_cast<size_t>(qi)].v,
                                                 static_cast<double>(h.front().score));
                            }
                        } else {
                            for (int64_t j = tok_start; j < tok_end; ++j) {
                                const uint8_t* rj = base + static_cast<size_t>(j) * kRowBytesI4;
                                float sc = 0.0f;
                                if (mode == ScoreMode::VnniApprox) {
                                    sc = score_row_vnni_dpbusd(pq, rj, nullptr);
                                    ++scored_local;
                                    heap_push_topk(h, top_k, sc, static_cast<int32_t>(j));
                                } else if (mode == ScoreMode::ExactF32) {
                                    sc = score_row_exact_avx512(pq, rj);
                                    ++scored_local;
                                    heap_push_topk(h, top_k, sc, static_cast<int32_t>(j));
                                } else {
                                    float ub_row = 0.0f;
                                    score_row_vnni_dpbusd(pq, rj, &ub_row);
                                    ++scored_local;
                                    const double global_tau = batch_tau_global_[static_cast<size_t>(qi)].v.load(std::memory_order_relaxed);
                                    const double dyn_tau = (static_cast<int32_t>(h.size()) >= top_k)
                                                               ? std::max(global_tau, static_cast<double>(h.front().score))
                                                               : global_tau;
                                    if (!std::isfinite(dyn_tau) || !std::isfinite(ub_row) ||
                                        static_cast<double>(ub_row) >= dyn_tau) {
                                        sc = score_row_exact_avx512(pq, rj);
                                        ++refined_local;
                                        heap_push_topk(h, top_k, sc, static_cast<int32_t>(j));
                                    }
                                }
                            }
                            if (use_dyn_tau && mode != ScoreMode::VnniApprox &&
                                static_cast<int32_t>(h.size()) >= top_k) {
                                raise_atomic_tau(batch_tau_global_[static_cast<size_t>(qi)].v,
                                                 static_cast<double>(h.front().score));
                            }
                        }
                    }
                }
            }
        }

        // W46A: accumulate into the private per-worker counters (reset once per group by the
        // caller), so the seed wave's work is no longer overwritten by the main wave and no two
        // workers ever write the same cache line.
        batch_workers_[static_cast<size_t>(tid)]->scored  += scored_local;
        batch_workers_[static_cast<size_t>(tid)]->refined += refined_local;
    }

    // ---- W46A job 3: merge, whole queries per worker, private ScoredToken[P * eff_topk] ------------
    // Same concatenation order as the former serial loop (tid 0..P-1), same partial_sort/sort and
    // the same is_better_token comparator on that identical sequence => identical output. Caller
    // buffers are written through a plain (staged) copy, so they need no alignment.
    void execute_batch_merge_worker(int32_t tid) noexcept {
        const int32_t P = job_workers_, mg = job_batch_q_, eff_topk = job_topk_;
        BatchWorker& w = *batch_workers_[static_cast<size_t>(tid)];
        ScoredToken* merged = w.heap_buf.as<ScoredToken>();
        int32_t q_lo, q_hi;
        range_for(tid, P, mg, q_lo, q_hi);
        for (int32_t qi = q_lo; qi < q_hi; ++qi) {
            int32_t n = 0;
            for (int32_t t = 0; t < num_threads_; ++t) {   // Stage-2 producers == num_threads_, not the merge job's P
                const auto& th = thread_batch_heaps_[static_cast<size_t>(t)][static_cast<size_t>(qi)];
                if (!th.empty()) {
                    std::memcpy(merged + n, th.data(), static_cast<size_t>(th.size()) * sizeof(ScoredToken));
                    n += static_cast<int32_t>(th.size());
                }
            }
            const int32_t out_n = static_cast<int32_t>(
                std::min<size_t>(static_cast<size_t>(n), static_cast<size_t>(eff_topk)));
            if (static_cast<size_t>(out_n) < static_cast<size_t>(n)) {
                std::partial_sort(merged, merged + out_n, merged + n, is_better_token);
            } else {
                std::sort(merged, merged + n, is_better_token);
            }
            int32_t* dst_i = job_out_idx_ + static_cast<size_t>(qi) * job_out_stride_;
            float*   dst_s = job_out_scores_ ? (job_out_scores_ + static_cast<size_t>(qi) * job_out_stride_) : nullptr;
            for (int32_t i = 0; i < out_n; ++i) {
                dst_i[i] = merged[i].idx;
                if (dst_s) dst_s[i] = merged[i].score;
            }
            if (job_out_cnt_) job_out_cnt_[qi] = out_n;
            w.out_n[static_cast<size_t>(qi)] = out_n;
        }
    }

    void run_worker_job(JobKind kind, int32_t tid) noexcept {
        switch (kind) {
            case JobKind::Stage1:      execute_stage1_worker(tid); break;
            case JobKind::Stage2:      execute_stage2_worker(tid); break;
            case JobKind::BatchStage1: execute_batch_stage1_worker(tid); break;
            case JobKind::BatchStage2: execute_batch_stage2_worker(tid); break;
            case JobKind::BatchStaticTau: execute_batch_static_tau_worker(tid); break;
            case JobKind::BatchPrune:    execute_batch_prune_worker(tid);    break;
            case JobKind::BatchMerge:    execute_batch_merge_worker(tid);    break;
        }
    }

    // W46A: returns the effective worker count P (caller included). P == 1 on the inline path, where
    // worker 0 must cover the whole [0, N) range, so the batch jobs partition with job_workers_.
    int32_t dispatch_and_wait(JobKind kind, int32_t total_items) noexcept {
        if (total_items <= 0) return 1;
        job_kind_        = kind;
        job_total_items_ = total_items;
        work_cursor_.store(0, std::memory_order_relaxed);

        const int32_t active_workers = static_cast<int32_t>(workers_.size());
        if (active_workers == 0 || total_items < 8) {
            job_workers_ = 1;
            run_worker_job(kind, 0);
            return 1;
        }
        job_workers_ = active_workers + 1;

        workers_done_.store(0, std::memory_order_relaxed);
        job_epoch_.fetch_add(1, std::memory_order_release);
        job_epoch_.notify_all();   // W46A: always (parking and hybrid waiters need it; no-op for pure spinners)

        // Main thread participates as tid 0.
        run_worker_job(kind, 0);

        while (workers_done_.load(std::memory_order_acquire) < active_workers) {
            if (spin_wait_) {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
                _mm_pause();
#elif defined(__x86_64__) || defined(_M_X64)
                __builtin_ia32_pause();
#endif
            } else {
                std::this_thread::yield();
            }
        }
        return job_workers_;
    }

    void run_stage1_parallel(const PreparedQuery& pq,
                             const Avx512BlockSummary* summaries,
                             int32_t seq_len,
                             int32_t n_blocks,
                             bool include_eps_i4,
                             BoundMode bmode,
                             const int32_t* list = nullptr,       // W49: evaluate list[0..n_blocks) (null = 0..n_blocks-1)
                             bool summary_counts = false) noexcept {   // W49: counts from summary.valid_count
        job_pq_             = &pq;
        job_summaries_      = summaries;
        job_seq_len_        = seq_len;
        job_include_eps_i4_ = include_eps_i4;
        job_bound_mode_     = bmode;
        job_block_list_     = list;
        job_use_summary_counts_ = summary_counts;
        dispatch_and_wait(JobKind::Stage1, n_blocks);
    }

    void run_stage2_parallel(const PreparedQuery& pq,
                             const uint8_t* idx_k_bytes,
                             int32_t seq_len,
                             int32_t order_start,
                             int32_t total_items,
                             int32_t top_k,
                             ScoreMode mode,
                             bool use_order,
                             bool use_dyn_tau,
                             int32_t chunk_override) noexcept {
        job_pq_             = &pq;
        job_idx_k_bytes_    = idx_k_bytes;
        job_seq_len_        = seq_len;
        job_order_start_    = order_start;
        job_topk_           = top_k;
        job_mode_           = mode;
        job_use_order_      = use_order;
        job_use_dyn_tau_    = use_dyn_tau;
        job_chunk_override_ = chunk_override;
        dispatch_and_wait(JobKind::Stage2, total_items);
    }

    void worker_loop(int32_t tid) noexcept {
        hf::nemochonk::cpu_pin::pin_current_thread_to_vcache_ccd(tid);
        uint64_t seen_epoch = 0;
        for (;;) {
            if (spin_wait_) {
                uint32_t spins = 0;
                while (job_epoch_.load(std::memory_order_acquire) == seen_epoch) {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
                    _mm_pause();
#elif defined(__x86_64__) || defined(_M_X64)
                    __builtin_ia32_pause();
#endif
                    if (++spins > 500000u) {
                        std::this_thread::yield();
                        spins = 0;
                    }
                }
            } else if (spin_polls_ > 0) {
                // W46A hybrid (opt-in NEFON_AVX512_SPIN_POLLS): bounded PAUSE spin, then park.
                uint32_t polls = 0;
                while (job_epoch_.load(std::memory_order_acquire) == seen_epoch) {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
                    _mm_pause();
#elif defined(__x86_64__) || defined(_M_X64)
                    __builtin_ia32_pause();
#endif
                    if (++polls >= spin_polls_) {
                        job_epoch_.wait(seen_epoch, std::memory_order_acquire);
                        break;
                    }
                }
            } else {
                job_epoch_.wait(seen_epoch, std::memory_order_acquire);   // default: park (Astra #9)
            }

            const uint64_t cur_epoch = job_epoch_.load(std::memory_order_acquire);
            if (cur_epoch == seen_epoch) continue;
            seen_epoch = cur_epoch;

            if (shutdown_.load(std::memory_order_acquire)) break;

            run_worker_job(job_kind_, tid);

            workers_done_.fetch_add(1, std::memory_order_release);
        }
    }

    int32_t   num_threads_     = 1;
    int32_t   block_size_      = kBlockSize;
    int32_t   reserved_blocks_ = 0;
    int32_t   reserved_topk_   = 0;
    bool      spin_wait_       = false;
    uint32_t  spin_polls_      = 0;      // W46A: 0 = park (default), >0 = spin up to K PAUSE polls then park
    bool      dynamic_tau_     = true;
    bool      super_enabled_   = true;   // W49
    BoundMode bound_mode_      = BoundMode::SubsetNorm15;

    // Pre-allocated scratch buffers (zero allocations in steady-state decode!)
    std::vector<double>                                block_lbs_;
    std::vector<double>                                block_ubs_;
    std::vector<uint32_t>                              block_cnts_;
    std::vector<TauEntry>                              tau_entries_;
    std::vector<BlockOrder>                            block_order_;
    std::vector<int32_t>                               stage1_list_;        // W49: children evaluated by Stage-1
    std::vector<BlockOrder>                            super_order_;        // W49: {ub, superblock g, dead}
    std::vector<float>                                 seed_scores_;
    std::vector<std::vector<ScoredToken>>              thread_heaps_;
    std::vector<ScoredToken>                           merged_heap_;
    std::array<int64_t, kMaxThreadsCap>                thread_tokens_scored_{};
    std::array<int64_t, kMaxThreadsCap>                thread_tokens_refined_{};
    std::array<int32_t, kMaxThreadsCap>                thread_blocks_skipped_{};

    // Lazy-allocated scratch buffers for multi-query batching (M = 1..16).
    std::vector<PreparedQuery>                         batch_pqs_;
    std::vector<double>                                batch_lbs_;
    std::vector<double>                                batch_ubs_;
    std::vector<std::vector<std::vector<ScoredToken>>> thread_batch_heaps_;
    std::array<std::array<int32_t, kMaxBatchQ>, kMaxThreadsCap> thread_batch_skipped_{};
    std::array<int32_t, kMaxBatchQ>                    batch_static_skipped_{};
    alignas(64) std::array<AlignAtomicF64, kMaxBatchQ> batch_tau_global_{};   // W46A: one cache line per query tau
    int32_t                                   batch_pitch_ = 0;                // W46A: LB/UB row pitch (multiple of 8 doubles)
    std::vector<std::unique_ptr<BatchWorker>> batch_workers_;                  // W46A: per-worker private scratch, index == tid

    // Thread-pool coordination
    std::vector<std::thread> workers_;
    alignas(64) std::atomic<uint64_t> job_epoch_{0};
    alignas(64) std::atomic<int32_t>  work_cursor_{0};
    alignas(64) std::atomic<int32_t>  workers_done_{0};
    alignas(64) std::atomic<double>   tau_global_{-std::numeric_limits<double>::infinity()};
    std::atomic<bool>                 shutdown_{false};

    // Current job descriptor (immutable during worker execution)
    JobKind                   job_kind_           = JobKind::Stage1;
    int32_t                   job_total_items_    = 0;
    int32_t                   job_order_start_    = 0;
    int32_t                   job_seq_len_        = 0;
    int32_t                   job_topk_           = 0;
    int32_t                   job_batch_q_        = 0;
    int32_t                   job_eff_blocks_     = 0;
    int32_t                   job_chunk_override_ = 0;
    bool                      job_include_eps_i4_ = false;
    bool                      job_use_order_      = false;
    bool                      job_use_dyn_tau_    = false;
    BoundMode                 job_bound_mode_     = BoundMode::SubsetNorm15;
    ScoreMode                 job_mode_           = ScoreMode::ExactF32;
    const PreparedQuery*      job_pq_             = nullptr;
    const uint8_t*            job_idx_k_bytes_    = nullptr;
    const Avx512BlockSummary* job_summaries_      = nullptr;
    const int32_t*            job_block_list_     = nullptr;  // W49: Stage-1/Prune iterate list[0..n) (null = 0..n-1)
    bool                      job_use_summary_counts_ = false; // W49: valid_c from summary.valid_count (superblocks)
    int32_t                   job_pitch_          = 0;     // W46A: == batch_pitch_ for this group
    int32_t                   job_workers_        = 1;     // W46A: effective P of the current dispatch (1 on the inline path)
    int32_t                   job_out_stride_     = 0;     // W46A: BatchMerge outputs (published before dispatch)
    int32_t*                  job_out_idx_        = nullptr;
    float*                    job_out_scores_     = nullptr;
    int32_t*                  job_out_cnt_        = nullptr;
};

} // namespace hf::nemochonk::avx512_idx
