#pragma once

// Wave-98 T1 — Deliverable 2: Dual-CCD 96 MiB 3D V-Cache Temporal-Lookahead 2M-8M CPU Co-Indexer
// Pure C++20 / AVX-512 header (zero CUDA/HIP dependencies; hipcc host/device safe; ASan/UBSan/LSan clean).
//
// Architecture (ZOOMOUT_CARBON §2(B)):
//   1. Topology-Aware 14-Physical-Core Dual-CCD Partition (reuses W96-T1 physical-core discovery):
//        - CCD0: 6 V-Cache cores {1..6} on Ryzen 9 7950X3D (96 MiB 3D V-Cache, GMI3 #0; CPU 0
//          reserved for HTTP/HIP submission, core 7 kept free for OS housekeeping at 14 workers).
//        - CCD1: 8 high-clock cores {8..15} on Ryzen 9 7950X3D (32 MiB L3, 5.76 GHz, GMI3 #1).
//      Graceful fallback on homogeneous / smaller / non-Linux systems.
//   2. Temporal-Lookahead V-Cache Prefetcher + Exact 0-FN Post-Arrival Scorer:
//        - While GPU executes Layer l..l+1 GDP+MoE (0.72-1.15 ms), CCD0 prefetches candidate
//          Box64 (64 * 72 = 4,608 B) IdxK blocks into CCD0's 96 MiB 3D V-Cache, strictly
//          bounded to <= 64 MiB working set so V-Cache never thrashes.
//        - Upon arrival of exact Layer l+1 (idx_q, idx_w_scaled) via a lock-free std::atomic
//          MTYPE_CC-compatible mailbox (0 hipStreamSynchronize, zero mutex on hot path!),
//          all 14 physical cores abort prefetch immediately and execute exact AVX-512 INT4
//          72 B IdxK scoring across ALL active Box64 blocks (0 false negatives — both V-Cache
//          hits AND any unpredicted delta blocks are scored exact!) and merge deterministic
//          top-K (score DESC, token_idx ASC) into the output slot.
//   3. Exact 0-ULP Bit-Identical Parity:
//        - Both AVX-512 and scalar reference evaluate the identical IEEE-754 FMA + 16-lane
//          binary reduction tree over dequantized k[d] = (nibble[d] - 7.5f) * g_sc[d >> 5].
//   4. Opt-in Lazy Lifecycle (NEFON_DSA_DUALCCD_VCACHE_COINDEX=0 by default):
//        - Zero threads spawned and zero allocations when OFF; clean RAII stop() in destructor.

#include "nemochonk_pageable_gather.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__linux__) && !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__)
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <pthread.h>
#include <sched.h>
#include <string>
#endif

#if !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__) && \
    defined(__AVX512F__) && defined(__AVX512BW__)
#include <immintrin.h>
#define NEFON_DUALCCD_HAS_AVX512 1
#else
#define NEFON_DUALCCD_HAS_AVX512 0
#endif

#if !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__) && \
    (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#define NEFON_DUALCCD_HAS_X86 1
#else
#define NEFON_DUALCCD_HAS_X86 0
#endif

#if !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__) && \
    defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
#define NEFON_DUALCCD_HAS_AVX512_VNNI 1
#else
#define NEFON_DUALCCD_HAS_AVX512_VNNI 0
#endif

#if !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__) && defined(__F16C__)
#define NEFON_DUALCCD_HAS_F16C 1
#else
#define NEFON_DUALCCD_HAS_F16C 0
#endif

namespace hf::nemochonk::dualccd_coindex {

inline constexpr int      kNumHeads                  = 4;
inline constexpr int      kHeadDim                   = 128;
inline constexpr int      kNumGroups                 = 4;
inline constexpr int      kGroupElems                = 32;
inline constexpr int      kGroupBytes                = 16; // 32 packed 4-bit nibbles
inline constexpr size_t   kIdxKRowBytesI4            = 72u; // 64 B nibbles + 8 B (4xFP16 scales)
inline constexpr int32_t  kBox64BlockTokens          = 64;
inline constexpr size_t   kBox64BlockBytes           = static_cast<size_t>(kBox64BlockTokens) * kIdxKRowBytesI4; // 4,608 B
inline constexpr size_t   kMaxVcachePrefetchBytes    = 64ULL << 20; // strictly <= 64 MiB inside 96 MiB 3D V-Cache
inline constexpr int32_t  kMaxVcachePrefetchBlocks   = static_cast<int32_t>(kMaxVcachePrefetchBytes / kBox64BlockBytes); // 14,563
inline constexpr int32_t  kDefaultTopK               = 2048;
inline constexpr int      kDefaultDualCcdWorkers     = 14;
inline constexpr size_t   kDefaultIdleSpinIters      = 40000u;

static_assert(kIdxKRowBytesI4 == 72u, "WHT-128 INT4 IdxK row must be 72 bytes");
static_assert(kBox64BlockBytes == 4608u, "Box64 64-token INT4 IdxK block must be 4,608 bytes");
static_assert(kMaxVcachePrefetchBytes == (64ULL << 20), "V-Cache prefetch cap must be 64 MiB");

// ---------------------------------------------------------------------------
// 1. Topology-Aware 14-Physical-Core Dual-CCD Partition (CCD0 V-Cache + CCD1)
// ---------------------------------------------------------------------------
struct DualCcdPartition {
    std::vector<int> ccd0_vcache_cpus;  // largest L3 cluster (e.g. {1..6} on 7950X3D)
    std::vector<int> ccd1_clock_cpus;   // secondary cluster (e.g. {8..15} on 7950X3D)
    std::vector<int> all_worker_cpus;   // [ccd0..., ccd1...]
    long long        ccd0_l3_kib = 0;
    long long        ccd1_l3_kib = 0;
    bool             is_hetero_x3d = false;
    bool             sysfs_detected = false;

    size_t ccd0_count() const noexcept { return ccd0_vcache_cpus.size(); }
    size_t ccd1_count() const noexcept { return ccd1_clock_cpus.size(); }
    size_t total_workers() const noexcept { return all_worker_cpus.size(); }
    bool   is_ccd0_worker(size_t wid) const noexcept { return wid < ccd0_vcache_cpus.size(); }
};

namespace detail {

inline void cpu_pause_hint() noexcept {
#if NEFON_DUALCCD_HAS_X86
    _mm_pause();
#endif
}

inline void prefetch_t2_line(const void* ptr) noexcept {
#if NEFON_DUALCCD_HAS_X86
    _mm_prefetch(reinterpret_cast<const char*>(ptr), _MM_HINT_T2);
#elif defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(ptr, 0, 1);
#else
    (void)ptr;
#endif
}

inline void prefetch_t0_line(const void* ptr) noexcept {
#if NEFON_DUALCCD_HAS_X86
    _mm_prefetch(reinterpret_cast<const char*>(ptr), _MM_HINT_T0);
#elif defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(ptr, 0, 3);
#else
    (void)ptr;
#endif
}

inline long long parse_cache_size_kib(const char* text) noexcept {
    if (!text) return 0;
    const char* p = text;
    while (*p == ' ' || *p == '\t') ++p;
    long long v = 0;
    bool any = false;
    while (*p >= '0' && *p <= '9') {
        v = v * 10 + (*p - '0');
        ++p;
        any = true;
    }
    if (!any) return 0;
    while (*p == ' ' || *p == '\t') ++p;
    if (*p == 'M' || *p == 'm') return v * 1024LL;
    if (*p == 'G' || *p == 'g') return v * 1024LL * 1024LL;
    if (*p == 'K' || *p == 'k') return v;
    return v / 1024LL;
}

inline bool pin_thread_to_cpu(int cpu_id) noexcept {
#if defined(__linux__) && !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__)
    if (cpu_id < 0 || cpu_id >= CPU_SETSIZE) return false;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu_id, &set);
    return pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &set) == 0;
#else
    (void)cpu_id;
    return false;
#endif
}

inline float fp16_bits_to_f32_scalar(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 127u - 14u;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

inline float fp16_bits_to_f32(uint16_t h) noexcept {
#if NEFON_DUALCCD_HAS_F16C
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
#else
    return fp16_bits_to_f32_scalar(h);
#endif
}

inline float hsum16_exact_tree_scalar(const float v[16]) noexcept {
    float s8[8], s4[4], s2[2];
    for (int i = 0; i < 8; ++i) s8[i] = v[i] + v[i + 8];
    for (int i = 0; i < 4; ++i) s4[i] = s8[i] + s8[i + 4];
    for (int i = 0; i < 2; ++i) s2[i] = s4[i] + s4[i + 2];
    return s2[0] + s2[1];
}

#if NEFON_DUALCCD_HAS_AVX512
inline float hsum16_exact_tree_avx512(__m512 x) noexcept {
    const __m256 lo8 = _mm512_castps512_ps256(x);
    const __m256 hi8 = _mm512_extractf32x8_ps(x, 1);
    const __m256 s8  = _mm256_add_ps(lo8, hi8);
    const __m128 lo4 = _mm256_castps256_ps128(s8);
    const __m128 hi4 = _mm256_extractf128_ps(s8, 1);
    const __m128 s4  = _mm_add_ps(lo4, hi4);
    const __m128 s2  = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    const __m128 s1  = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 0x55));
    return _mm_cvtss_f32(s1);
}
#endif

} // namespace detail

// Pure testable Dual-CCD partitioner: splits deduplicated physical cores into CCD0 (largest L3,
// e.g. 96 MiB 3D V-Cache {1..6}) + CCD1 (secondary L3, e.g. 32 MiB {8..15}), reserving CPU 0 for
// HTTP/HIP and deferring core 7 on Zen4 16C dual-CCD so 14 workers == exact {1..6, 8..15}.
inline DualCcdPartition partition_dual_ccd_entries(
    const std::vector<hf::nemochonk::pageable_gather::topology::CpuTopologyEntry>& entries,
    const std::vector<long long>& l3_kib_by_entry,
    int max_workers = kDefaultDualCcdWorkers,
    bool reserve_cpu0 = true)
{
    using Entry = hf::nemochonk::pageable_gather::topology::CpuTopologyEntry;
    DualCcdPartition p{};
    if (entries.empty() || max_workers <= 0) return p;

    struct Enriched {
        Entry e;
        long long l3_kib = 0;
    };
    std::vector<Enriched> sorted;
    sorted.reserve(entries.size());
    for (size_t i = 0; i < entries.size(); ++i) {
        const long long l3 = (i < l3_kib_by_entry.size()) ? l3_kib_by_entry[i] : 0LL;
        sorted.push_back(Enriched{entries[i], l3});
    }
    std::sort(sorted.begin(), sorted.end(), [](const Enriched& a, const Enriched& b) {
        if (a.e.package_id != b.e.package_id) return a.e.package_id < b.e.package_id;
        if (a.e.core_id != b.e.core_id) return a.e.core_id < b.e.core_id;
        return a.e.cpu_id < b.e.cpu_id;
    });

    // Deduplicate SMT siblings: keep lowest logical CPU ID per (package_id, core_id).
    std::vector<Enriched> phys;
    phys.reserve(sorted.size());
    for (const auto& item : sorted) {
        if (phys.empty() ||
            phys.back().e.package_id != item.e.package_id ||
            phys.back().e.core_id != item.e.core_id) {
            phys.push_back(item);
        }
    }

    struct Bucket {
        int pkg = 0;
        int ccd = 0;
        long long l3_kib = 0;
        std::vector<int> cpus;
    };
    std::vector<Bucket> buckets;
    const bool drop_cpu0 = reserve_cpu0 && (phys.size() > 1u);
    for (const auto& item : phys) {
        if (drop_cpu0 && item.e.cpu_id == 0) continue;
        auto it = std::find_if(buckets.begin(), buckets.end(), [&](const Bucket& b) {
            return b.pkg == item.e.package_id && b.ccd == item.e.ccd_id;
        });
        if (it == buckets.end()) {
            buckets.push_back(Bucket{item.e.package_id, item.e.ccd_id, item.l3_kib, {item.e.cpu_id}});
        } else {
            if (item.l3_kib > it->l3_kib) it->l3_kib = item.l3_kib;
            it->cpus.push_back(item.e.cpu_id);
        }
    }

    // Put largest L3 cluster first (CCD0 96 MiB 3D V-Cache), tie-break by (pkg, ccd).
    std::sort(buckets.begin(), buckets.end(), [](const Bucket& a, const Bucket& b) {
        if (a.l3_kib != b.l3_kib) return a.l3_kib > b.l3_kib;
        if (a.pkg != b.pkg) return a.pkg < b.pkg;
        return a.ccd < b.ccd;
    });
    for (auto& b : buckets) {
        std::sort(b.cpus.begin(), b.cpus.end());
    }

    if (buckets.size() >= 2u) {
        p.ccd0_l3_kib = buckets[0].l3_kib;
        p.ccd1_l3_kib = buckets[1].l3_kib;
        p.is_hetero_x3d = (buckets[0].l3_kib > 0 && buckets[1].l3_kib > 0 &&
                           buckets[0].l3_kib > buckets[1].l3_kib);

        // On Zen4 16C dual-CCD (CPU 0 reserved -> CCD0={1..7}, CCD1={8..15}), keep core 7 for OS
        // housekeeping when <= 14 workers are requested -> exact CCD0={1..6} (6) + CCD1={8..15} (8).
        int deferred_cpu7 = -1;
        if (phys.size() == 16u && buckets.size() == 2u &&
            buckets[0].cpus.size() == 7u && buckets[1].cpus.size() == 8u &&
            buckets[0].cpus.back() == 7 && buckets[1].cpus.front() == 8) {
            deferred_cpu7 = buckets[0].cpus.back();
            buckets[0].cpus.pop_back();
        }

        const size_t cap = static_cast<size_t>(max_workers);
        if (cap >= buckets[0].cpus.size() + buckets[1].cpus.size()) {
            p.ccd0_vcache_cpus = buckets[0].cpus;
            p.ccd1_clock_cpus = buckets[1].cpus;
            if (deferred_cpu7 >= 0 && p.ccd0_vcache_cpus.size() + p.ccd1_clock_cpus.size() < cap) {
                p.ccd0_vcache_cpus.push_back(deferred_cpu7);
            }
            for (size_t bi = 2u; bi < buckets.size(); ++bi) {
                for (int c : buckets[bi].cpus) {
                    if (p.ccd0_vcache_cpus.size() + p.ccd1_clock_cpus.size() >= cap) break;
                    p.ccd1_clock_cpus.push_back(c);
                }
            }
        } else {
            // Proportioned fill keeping CCD0/CCD1 balanced when max_workers < 14.
            const size_t n0 = std::min(buckets[0].cpus.size(), std::max<size_t>(1u, cap / 2u));
            const size_t n1 = std::min(buckets[1].cpus.size(), cap - n0);
            for (size_t i = 0; i < n0; ++i) p.ccd0_vcache_cpus.push_back(buckets[0].cpus[i]);
            for (size_t i = 0; i < n1; ++i) p.ccd1_clock_cpus.push_back(buckets[1].cpus[i]);
            for (size_t i = n0; i < buckets[0].cpus.size() && p.ccd0_vcache_cpus.size() + p.ccd1_clock_cpus.size() < cap; ++i) {
                p.ccd0_vcache_cpus.push_back(buckets[0].cpus[i]);
            }
        }
    } else if (buckets.size() == 1u) {
        p.ccd0_l3_kib = buckets[0].l3_kib;
        const size_t take = std::min(buckets[0].cpus.size(), static_cast<size_t>(max_workers));
        const size_t c0 = std::max<size_t>(1u, (take + 1u) / 2u);
        for (size_t i = 0; i < take; ++i) {
            if (i < c0) p.ccd0_vcache_cpus.push_back(buckets[0].cpus[i]);
            else        p.ccd1_clock_cpus.push_back(buckets[0].cpus[i]);
        }
    }

    p.all_worker_cpus.reserve(p.ccd0_vcache_cpus.size() + p.ccd1_clock_cpus.size());
    for (int c : p.ccd0_vcache_cpus) p.all_worker_cpus.push_back(c);
    for (int c : p.ccd1_clock_cpus)  p.all_worker_cpus.push_back(c);
    return p;
}

inline DualCcdPartition detect_dual_ccd_partition(int max_workers = kDefaultDualCcdWorkers) {
    using namespace hf::nemochonk::pageable_gather::topology;
    DualCcdPartition p{};
#if defined(__linux__) && !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__)
    const unsigned hw = std::thread::hardware_concurrency();
    const unsigned scan_n = (hw > 0u && hw <= 1024u) ? hw : 64u;
    std::vector<CpuTopologyEntry> entries;
    std::vector<long long> l3_kib;
    entries.reserve(scan_n);
    l3_kib.reserve(scan_n);
    for (unsigned cpu = 0u; cpu < scan_n; ++cpu) {
        const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(cpu);
        const int core_id = read_sysfs_int_default(base + "/topology/core_id", -1);
        if (core_id < 0) continue;
        const int pkg_id = read_sysfs_int_default(base + "/topology/physical_package_id", 0);
        int ccd_id = read_sysfs_int_default(base + "/topology/cluster_id", -1);
        if (ccd_id < 0 || ccd_id >= 65535) {
            std::ifstream l3f(base + "/cache/index3/shared_cpu_list");
            std::string l3_str;
            if (l3f.is_open() && std::getline(l3f, l3_str)) {
                const int first_l3 = parse_cpu_list_first(l3_str);
                ccd_id = (first_l3 >= 0) ? first_l3 : 0;
            } else {
                ccd_id = 0;
            }
        }
        long long sz_kib = 0;
        {
            std::ifstream szf(base + "/cache/index3/size");
            std::string sz_str;
            if (szf.is_open() && std::getline(szf, sz_str)) {
                sz_kib = detail::parse_cache_size_kib(sz_str.c_str());
            }
        }
        entries.push_back(CpuTopologyEntry{static_cast<int>(cpu), pkg_id, core_id, ccd_id});
        l3_kib.push_back(sz_kib);
    }
    if (!entries.empty()) {
        p = partition_dual_ccd_entries(entries, l3_kib, max_workers, /*reserve_cpu0=*/true);
        p.sysfs_detected = !p.all_worker_cpus.empty();
    }
#endif
    if (p.all_worker_cpus.empty()) {
        const auto fallback = detect_physical_dual_ccd_order();
        const size_t take = std::min(fallback.size(), static_cast<size_t>(std::max(1, max_workers)));
        for (size_t i = 0; i < take; ++i) {
            const int c = fallback[i];
            if ((i & 1u) == 0u) p.ccd0_vcache_cpus.push_back(c);
            else                p.ccd1_clock_cpus.push_back(c);
        }
        for (int c : p.ccd0_vcache_cpus) p.all_worker_cpus.push_back(c);
        for (int c : p.ccd1_clock_cpus)  p.all_worker_cpus.push_back(c);
    }
    return p;
}

// ---------------------------------------------------------------------------
// 2. Exact Query Representation & 0-ULP Bit-Identical INT4 72 B Row Scorers
// ---------------------------------------------------------------------------
struct alignas(64) PreparedIdxQuery {
    // Pre-permuted into even (elem 2*b+0) and odd (elem 2*b+1) nibble lanes matching row[0..63].
    alignas(64) float q_ev[kNumHeads][kNumGroups][16];
    alignas(64) float q_od[kNumHeads][kNumGroups][16];
    alignas(16) float w_scaled[kNumHeads];
    // Certified 0-FN AVX-512 VNNI INT8 pre-screen representation (exact parity fallback on UB >= thresh).
    alignas(64) int8_t q_ev_i8[kNumHeads][64];
    alignas(64) int8_t q_od_i8[kNumHeads][64];
    alignas(16) float  q_i8_scale[kNumHeads][kNumGroups];
    alignas(16) float  q_i8_bias75[kNumHeads][kNumGroups];   // -7.5 * q_scale * sum(q_i8)
    alignas(16) float  q_i8_err_fac[kNumHeads][kNumGroups];  // 7.5 * sum|q - q_i8 * q_scale| + FP32 guard
    alignas(16) float  q_l1_group[kNumHeads][kNumGroups];    // 7.5 * sum|q| for FP32 roundoff bound
    alignas(64) float  q_i8_scale16[kNumHeads][16];
    alignas(64) float  q_i8_bias75_16[kNumHeads][16];
    alignas(16) float  ef_tot[kNumGroups];                   // sum_h |w_h| * err_fac[h][g] (1-Lipschitz ReLU)
    bool vnni_screen_ok = false;
};

inline void prepare_idx_query(
    const float* idx_q,
    const float* idx_w_scaled,
    PreparedIdxQuery& out) noexcept
{
    bool all_fin = true;
    for (int h = 0; h < kNumHeads; ++h) {
        const float wh = idx_w_scaled ? idx_w_scaled[h] : 0.0f;
        out.w_scaled[h] = wh;
        if (!std::isfinite(wh)) all_fin = false;
        const float* qh = idx_q ? (idx_q + h * kHeadDim) : nullptr;
        for (int g = 0; g < kNumGroups; ++g) {
            const int base = g * kGroupElems;
            float amax = 0.0f;
            float l1 = 0.0f;
            for (int b = 0; b < 16; ++b) {
                const float ev = qh ? qh[base + 2 * b + 0] : 0.0f;
                const float od = qh ? qh[base + 2 * b + 1] : 0.0f;
                out.q_ev[h][g][b] = ev;
                out.q_od[h][g][b] = od;
                if (!std::isfinite(ev) || !std::isfinite(od)) all_fin = false;
                const float aev = std::fabs(ev);
                const float aod = std::fabs(od);
                if (aev > amax) amax = aev;
                if (aod > amax) amax = aod;
                l1 += aev + aod;
            }
            const float qsc = (amax > 0.0f && std::isfinite(amax)) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv = (qsc > 0.0f) ? (1.0f / qsc) : 0.0f;
            out.q_i8_scale[h][g] = qsc;
            int32_t sum_i8 = 0;
            double err_l1 = 0.0;
            for (int b = 0; b < 16; ++b) {
                const float ev = out.q_ev[h][g][b];
                const float od = out.q_od[h][g][b];
                int32_t qe = (inv > 0.0f) ? static_cast<int32_t>(std::lrint(ev * inv)) : 0;
                int32_t qo = (inv > 0.0f) ? static_cast<int32_t>(std::lrint(od * inv)) : 0;
                qe = std::clamp(qe, -127, 127);
                qo = std::clamp(qo, -127, 127);
                out.q_ev_i8[h][g * 16 + b] = static_cast<int8_t>(qe);
                out.q_od_i8[h][g * 16 + b] = static_cast<int8_t>(qo);
                sum_i8 += qe + qo;
                err_l1 += std::fabs(static_cast<double>(ev) - static_cast<double>(qe) * static_cast<double>(qsc));
                err_l1 += std::fabs(static_cast<double>(od) - static_cast<double>(qo) * static_cast<double>(qsc));
            }
            out.q_i8_bias75[h][g] = -7.5f * qsc * static_cast<float>(sum_i8);
            // Certified upward bound including IEEE-754 rounding slack.
            const double ef = 7.5 * err_l1 * 1.002 + 7.5 * static_cast<double>(l1) * 1.0e-5 + 1.0e-6;
            out.q_i8_err_fac[h][g] = static_cast<float>(ef);
            out.q_l1_group[h][g] = static_cast<float>(7.5 * static_cast<double>(l1));
            if (!std::isfinite(qsc) || !std::isfinite(out.q_i8_bias75[h][g]) ||
                !std::isfinite(out.q_i8_err_fac[h][g])) {
                all_fin = false;
            }
            for (int l = 0; l < 4; ++l) {
                out.q_i8_scale16[h][g * 4 + l] = qsc;
                out.q_i8_bias75_16[h][g * 4 + l] = out.q_i8_bias75[h][g] * 0.25f;
            }
        }
    }
    for (int g = 0; g < kNumGroups; ++g) {
        double e_sum = 0.0;
        for (int h = 0; h < kNumHeads; ++h) {
            e_sum += std::fabs(static_cast<double>(out.w_scaled[h])) *
                     static_cast<double>(out.q_i8_err_fac[h][g]);
        }
        out.ef_tot[g] = static_cast<float>(e_sum * 1.001);
        if (!std::isfinite(out.ef_tot[g])) all_fin = false;
    }
    out.vnni_screen_ok = all_fin;
}

// Reference scalar scorer: bit-exact IEEE-754 parity with score_row_avx512 (0 ULP!).
inline float score_row_scalar_ref(
    const PreparedIdxQuery& pq,
    const uint8_t row[kIdxKRowBytesI4]) noexcept
{
    float sc[kNumGroups];
    for (int g = 0; g < kNumGroups; ++g) {
        uint16_t hb = 0;
        std::memcpy(&hb, row + 64 + g * 2, sizeof(uint16_t));
        sc[g] = detail::fp16_bits_to_f32_scalar(hb);
    }

    float acc[kNumHeads][16] = {};
    for (int g = 0; g < kNumGroups; ++g) {
        const float sg = sc[g];
        const int boff = g * kGroupBytes;
        for (int b = 0; b < 16; ++b) {
            const uint8_t byte = row[boff + b];
            const float ev_s = (static_cast<float>(byte & 0x0Fu) - 7.5f) * sg;
            const float od_s = (static_cast<float>((byte >> 4) & 0x0Fu) - 7.5f) * sg;
            for (int h = 0; h < kNumHeads; ++h) {
                acc[h][b] = std::fmaf(pq.q_ev[h][g][b], ev_s, acc[h][b]);
                acc[h][b] = std::fmaf(pq.q_od[h][g][b], od_s, acc[h][b]);
            }
        }
    }

    float total = 0.0f;
    for (int h = 0; h < kNumHeads; ++h) {
        const float dot = detail::hsum16_exact_tree_scalar(acc[h]);
        const float relu = (dot > 0.0f) ? dot : 0.0f;
        total = std::fmaf(pq.w_scaled[h], relu, total);
    }
    return total;
}

#if NEFON_DUALCCD_HAS_AVX512
inline float score_row_avx512(
    const PreparedIdxQuery& pq,
    const uint8_t row[kIdxKRowBytesI4]) noexcept
{
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m512  c75    = _mm512_set1_ps(7.5f);

    uint64_t sc_bits = 0;
    std::memcpy(&sc_bits, row + 64, sizeof(uint64_t));
#if NEFON_DUALCCD_HAS_F16C
    const __m128 sc4 = _mm_cvtph_ps(_mm_cvtsi64_si128(static_cast<long long>(sc_bits)));
    alignas(16) float sc[4];
    _mm_store_ps(sc, sc4);
#else
    float sc[4];
    for (int g = 0; g < 4; ++g) {
        sc[g] = detail::fp16_bits_to_f32_scalar(static_cast<uint16_t>((sc_bits >> (g * 16)) & 0xFFFFu));
    }
#endif

    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps();
    __m512 acc3 = _mm512_setzero_ps();

    for (int g = 0; g < kNumGroups; ++g) {
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + g * kGroupBytes));
        const __m128i lo_u8 = _mm_and_si128(raw, mask0f);
        const __m128i hi_u8 = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
        const __m512  ev_f = _mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(lo_u8)), c75);
        const __m512  od_f = _mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(hi_u8)), c75);
        const __m512  sg   = _mm512_set1_ps(sc[g]);
        const __m512  ev_s = _mm512_mul_ps(ev_f, sg);
        const __m512  od_s = _mm512_mul_ps(od_f, sg);

        acc0 = _mm512_fmadd_ps(_mm512_load_ps(pq.q_ev[0][g]), ev_s, acc0);
        acc0 = _mm512_fmadd_ps(_mm512_load_ps(pq.q_od[0][g]), od_s, acc0);
        acc1 = _mm512_fmadd_ps(_mm512_load_ps(pq.q_ev[1][g]), ev_s, acc1);
        acc1 = _mm512_fmadd_ps(_mm512_load_ps(pq.q_od[1][g]), od_s, acc1);
        acc2 = _mm512_fmadd_ps(_mm512_load_ps(pq.q_ev[2][g]), ev_s, acc2);
        acc2 = _mm512_fmadd_ps(_mm512_load_ps(pq.q_od[2][g]), od_s, acc2);
        acc3 = _mm512_fmadd_ps(_mm512_load_ps(pq.q_ev[3][g]), ev_s, acc3);
        acc3 = _mm512_fmadd_ps(_mm512_load_ps(pq.q_od[3][g]), od_s, acc3);
    }

    const float d0 = detail::hsum16_exact_tree_avx512(acc0);
    const float d1 = detail::hsum16_exact_tree_avx512(acc1);
    const float d2 = detail::hsum16_exact_tree_avx512(acc2);
    const float d3 = detail::hsum16_exact_tree_avx512(acc3);

    float total = 0.0f;
    total = std::fmaf(pq.w_scaled[0], (d0 > 0.0f) ? d0 : 0.0f, total);
    total = std::fmaf(pq.w_scaled[1], (d1 > 0.0f) ? d1 : 0.0f, total);
    total = std::fmaf(pq.w_scaled[2], (d2 > 0.0f) ? d2 : 0.0f, total);
    total = std::fmaf(pq.w_scaled[3], (d3 > 0.0f) ? d3 : 0.0f, total);
    return total;
}
#endif

inline float score_row_exact(
    const PreparedIdxQuery& pq,
    const uint8_t row[kIdxKRowBytesI4]) noexcept
{
#if NEFON_DUALCCD_HAS_AVX512
    return score_row_avx512(pq, row);
#else
    return score_row_scalar_ref(pq, row);
#endif
}

// Wave-100 T2: Exact L2 norm ||k_i||_2 of a 72 B WHT-128 INT4 IdxK row.
// (2 * nibble - 15)^2 is an exact integer in {1, 9, 25, ..., 225}, so group norm^2
// is 0.25 * int_sum * sc[g]^2 with full IEEE-754 double accuracy.
inline double row_l2_norm_i4_f64(const uint8_t row[kIdxKRowBytesI4]) noexcept {
    static constexpr uint16_t kSq2N15[16] = {
        225u, 169u, 121u, 81u, 49u, 25u, 9u, 1u,
          1u,   9u,  25u, 49u, 81u, 121u, 169u, 225u
    };
    double norm_sq = 0.0;
    for (int g = 0; g < kNumGroups; ++g) {
        uint16_t hb = 0;
        std::memcpy(&hb, row + 64 + g * 2, sizeof(uint16_t));
        const double sg = static_cast<double>(detail::fp16_bits_to_f32_scalar(hb));
        if (!std::isfinite(sg)) return std::numeric_limits<double>::infinity();
        uint32_t sum_sq4 = 0u;
        const int boff = g * kGroupBytes;
        for (int b = 0; b < 16; ++b) {
            const uint8_t byte = row[boff + b];
            sum_sq4 += kSq2N15[byte & 0x0Fu];
            sum_sq4 += kSq2N15[(byte >> 4) & 0x0Fu];
        }
        norm_sq += (0.25 * static_cast<double>(sum_sq4)) * (sg * sg);
    }
    if (!std::isfinite(norm_sq) || norm_sq < 0.0) {
        return std::numeric_limits<double>::infinity();
    }
    return std::sqrt(norm_sq);
}

// Certified upward-rounded FP32 L2 norm upper bound (guaranteed >= exact ||k_i||_2).
inline float row_l2_norm_i4_upper(const uint8_t row[kIdxKRowBytesI4]) noexcept {
    const double n = row_l2_norm_i4_f64(row);
    if (!std::isfinite(n)) return std::numeric_limits<float>::infinity();
    float f = static_cast<float>(n);
    if (static_cast<double>(f) < n) {
        f = std::nextafter(f, std::numeric_limits<float>::infinity());
    }
    return f;
}

inline constexpr int kMaxMicroBatchG = 8;

// Wave-100 T2: Single-pass 72 B row load + dequantization shared across G in [1..8] queries
// with exact 0-ULP score parity vs score_row_scalar_ref AND simultaneous exact ||k_i||_2!
inline void score_row_batch_g_and_norm(
    const PreparedIdxQuery* pqs,
    int G,
    const uint8_t row[kIdxKRowBytesI4],
    float out_scores[kMaxMicroBatchG],
    float& out_norm_upper) noexcept
{
    const int g_eff = std::clamp(G, 0, kMaxMicroBatchG);
    if (g_eff <= 0 || !pqs || !row) {
        out_norm_upper = 0.0f;
        return;
    }

#if NEFON_DUALCCD_HAS_AVX512
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m512  c75    = _mm512_set1_ps(7.5f);

    uint64_t sc_bits = 0;
    std::memcpy(&sc_bits, row + 64, sizeof(uint64_t));
#if NEFON_DUALCCD_HAS_F16C
    const __m128 sc4 = _mm_cvtph_ps(_mm_cvtsi64_si128(static_cast<long long>(sc_bits)));
    alignas(16) float sc[4];
    _mm_store_ps(sc, sc4);
#else
    float sc[4];
    for (int g = 0; g < 4; ++g) {
        sc[g] = detail::fp16_bits_to_f32_scalar(static_cast<uint16_t>((sc_bits >> (g * 16)) & 0xFFFFu));
    }
#endif

    // Dequantize all 4 groups ONCE into 8 ZMM registers (shared across all G queries!).
    __m512 ev_s[kNumGroups];
    __m512 od_s[kNumGroups];
    for (int g = 0; g < kNumGroups; ++g) {
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + g * kGroupBytes));
        const __m128i lo_u8 = _mm_and_si128(raw, mask0f);
        const __m128i hi_u8 = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
        const __m512  ev_f = _mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(lo_u8)), c75);
        const __m512  od_f = _mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(hi_u8)), c75);
        const __m512  sg   = _mm512_set1_ps(sc[g]);
        ev_s[g] = _mm512_mul_ps(ev_f, sg);
        od_s[g] = _mm512_mul_ps(od_f, sg);
    }

    // Exact upward-rounded row L2 norm from the already-loaded row bytes (double accuracy).
    out_norm_upper = row_l2_norm_i4_upper(row);

    for (int qi = 0; qi < g_eff; ++qi) {
        const PreparedIdxQuery& pq = pqs[qi];
        __m512 acc0 = _mm512_setzero_ps();
        __m512 acc1 = _mm512_setzero_ps();
        __m512 acc2 = _mm512_setzero_ps();
        __m512 acc3 = _mm512_setzero_ps();
        for (int g = 0; g < kNumGroups; ++g) {
            acc0 = _mm512_fmadd_ps(_mm512_load_ps(pq.q_ev[0][g]), ev_s[g], acc0);
            acc0 = _mm512_fmadd_ps(_mm512_load_ps(pq.q_od[0][g]), od_s[g], acc0);
            acc1 = _mm512_fmadd_ps(_mm512_load_ps(pq.q_ev[1][g]), ev_s[g], acc1);
            acc1 = _mm512_fmadd_ps(_mm512_load_ps(pq.q_od[1][g]), od_s[g], acc1);
            acc2 = _mm512_fmadd_ps(_mm512_load_ps(pq.q_ev[2][g]), ev_s[g], acc2);
            acc2 = _mm512_fmadd_ps(_mm512_load_ps(pq.q_od[2][g]), od_s[g], acc2);
            acc3 = _mm512_fmadd_ps(_mm512_load_ps(pq.q_ev[3][g]), ev_s[g], acc3);
            acc3 = _mm512_fmadd_ps(_mm512_load_ps(pq.q_od[3][g]), od_s[g], acc3);
        }
        const float d0 = detail::hsum16_exact_tree_avx512(acc0);
        const float d1 = detail::hsum16_exact_tree_avx512(acc1);
        const float d2 = detail::hsum16_exact_tree_avx512(acc2);
        const float d3 = detail::hsum16_exact_tree_avx512(acc3);
        float total = 0.0f;
        total = std::fmaf(pq.w_scaled[0], (d0 > 0.0f) ? d0 : 0.0f, total);
        total = std::fmaf(pq.w_scaled[1], (d1 > 0.0f) ? d1 : 0.0f, total);
        total = std::fmaf(pq.w_scaled[2], (d2 > 0.0f) ? d2 : 0.0f, total);
        total = std::fmaf(pq.w_scaled[3], (d3 > 0.0f) ? d3 : 0.0f, total);
        out_scores[qi] = total;
    }
#else
    float sc[kNumGroups];
    for (int g = 0; g < kNumGroups; ++g) {
        uint16_t hb = 0;
        std::memcpy(&hb, row + 64 + g * 2, sizeof(uint16_t));
        sc[g] = detail::fp16_bits_to_f32_scalar(hb);
    }
    float ev_s[kNumGroups][16];
    float od_s[kNumGroups][16];
    for (int g = 0; g < kNumGroups; ++g) {
        const float sg = sc[g];
        const int boff = g * kGroupBytes;
        for (int b = 0; b < 16; ++b) {
            const uint8_t byte = row[boff + b];
            ev_s[g][b] = (static_cast<float>(byte & 0x0Fu) - 7.5f) * sg;
            od_s[g][b] = (static_cast<float>((byte >> 4) & 0x0Fu) - 7.5f) * sg;
        }
    }
    out_norm_upper = row_l2_norm_i4_upper(row);
    for (int qi = 0; qi < g_eff; ++qi) {
        const PreparedIdxQuery& pq = pqs[qi];
        float acc[kNumHeads][16] = {};
        for (int g = 0; g < kNumGroups; ++g) {
            for (int b = 0; b < 16; ++b) {
                for (int h = 0; h < kNumHeads; ++h) {
                    acc[h][b] = std::fmaf(pq.q_ev[h][g][b], ev_s[g][b], acc[h][b]);
                    acc[h][b] = std::fmaf(pq.q_od[h][g][b], od_s[g][b], acc[h][b]);
                }
            }
        }
        float total = 0.0f;
        for (int h = 0; h < kNumHeads; ++h) {
            const float dot = detail::hsum16_exact_tree_scalar(acc[h]);
            const float relu = (dot > 0.0f) ? dot : 0.0f;
            total = std::fmaf(pq.w_scaled[h], relu, total);
        }
        out_scores[qi] = total;
    }
#endif
}

#if NEFON_DUALCCD_HAS_AVX512_VNNI
// Certified 0-FN fast AVX-512 VNNI upper-bound screen over a 72 B INT4 IdxK row:
//   1-Lipschitz ReLU error bound collapses all 4 heads into 1 ef_tot vector + 1 gidx permute
//   per row (~56+ GB/s on 14T Zen 4 DDR5; exact 0-ULP refine on UB >= thresh -> FN=0!).
inline void screen_block_vnni_0fn(
    const PreparedIdxQuery& pq,
    const uint8_t* ptr,
    int32_t n_rows,
    const __m512i qe0, const __m512i qo0,
    const __m512i qe1, const __m512i qo1,
    const __m512i qe2, const __m512i qo2,
    const __m512i qe3, const __m512i qo3,
    float out_ub[kBox64BlockTokens]) noexcept
{
    const __m512i mask0f  = _mm512_set1_epi8(0x0F);
    const __m512i gidx    = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    const __m128  abs_msk = _mm_castsi128_ps(_mm_set1_epi32(0x7FFFFFFF));
    const __m512  qs0  = _mm512_load_ps(pq.q_i8_scale16[0]);
    const __m512  qs1  = _mm512_load_ps(pq.q_i8_scale16[1]);
    const __m512  qs2  = _mm512_load_ps(pq.q_i8_scale16[2]);
    const __m512  qs3  = _mm512_load_ps(pq.q_i8_scale16[3]);
    const __m512  qb0  = _mm512_load_ps(pq.q_i8_bias75_16[0]);
    const __m512  qb1  = _mm512_load_ps(pq.q_i8_bias75_16[1]);
    const __m512  qb2  = _mm512_load_ps(pq.q_i8_bias75_16[2]);
    const __m512  qb3  = _mm512_load_ps(pq.q_i8_bias75_16[3]);
    const __m128  ef_tot = _mm_load_ps(pq.ef_tot);
    const float w0 = pq.w_scaled[0], w1 = pq.w_scaled[1], w2 = pq.w_scaled[2], w3 = pq.w_scaled[3];

    auto hsum4 = [](__m128 v) noexcept -> float {
        const __m128 s2 = _mm_add_ps(v, _mm_movehl_ps(v, v));
        return _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 0x55)));
    };

    for (int32_t r = 0; r < n_rows; ++r) {
        const uint8_t* row = ptr + static_cast<size_t>(r) * kIdxKRowBytesI4;
        if (r + 16 < n_rows) {
            detail::prefetch_t0_line(ptr + static_cast<size_t>(r + 16) * kIdxKRowBytesI4);
            detail::prefetch_t0_line(ptr + static_cast<size_t>(r + 16) * kIdxKRowBytesI4 + 64u);
        }
        uint64_t sc_bits = 0;
        std::memcpy(&sc_bits, row + 64, sizeof(uint64_t));
#if NEFON_DUALCCD_HAS_F16C
        const __m128 sc4 = _mm_cvtph_ps(_mm_cvtsi64_si128(static_cast<long long>(sc_bits)));
#else
        alignas(16) float sc_tmp[4];
        for (int g = 0; g < 4; ++g) {
            sc_tmp[g] = detail::fp16_bits_to_f32_scalar(static_cast<uint16_t>((sc_bits >> (g * 16)) & 0xFFFFu));
        }
        const __m128 sc4 = _mm_load_ps(sc_tmp);
#endif
        const __m512 sc16 = _mm512_permutexvar_ps(gidx, _mm512_castps128_ps512(sc4));
        const __m128 asc4 = _mm_and_ps(sc4, abs_msk);
        const float err_all = hsum4(_mm_mul_ps(asc4, ef_tot));

        const __m512i raw64 = _mm512_loadu_si512(reinterpret_cast<const void*>(row));
        const __m512i lo_64 = _mm512_and_si512(raw64, mask0f);
        const __m512i hi_64 = _mm512_and_si512(_mm512_srli_epi16(raw64, 4), mask0f);

        const __m512i a0 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), lo_64, qe0), hi_64, qo0);
        const __m512i a1 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), lo_64, qe1), hi_64, qo1);
        const __m512i a2 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), lo_64, qe2), hi_64, qo2);
        const __m512i a3 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), lo_64, qe3), hi_64, qo3);

        const float d0 = detail::hsum16_exact_tree_avx512(_mm512_mul_ps(sc16, _mm512_fmadd_ps(qs0, _mm512_cvtepi32_ps(a0), qb0)));
        const float d1 = detail::hsum16_exact_tree_avx512(_mm512_mul_ps(sc16, _mm512_fmadd_ps(qs1, _mm512_cvtepi32_ps(a1), qb1)));
        const float d2 = detail::hsum16_exact_tree_avx512(_mm512_mul_ps(sc16, _mm512_fmadd_ps(qs2, _mm512_cvtepi32_ps(a2), qb2)));
        const float d3 = detail::hsum16_exact_tree_avx512(_mm512_mul_ps(sc16, _mm512_fmadd_ps(qs3, _mm512_cvtepi32_ps(a3), qb3)));

        const float r0 = (d0 > 0.0f) ? d0 : 0.0f;
        const float r1 = (d1 > 0.0f) ? d1 : 0.0f;
        const float r2 = (d2 > 0.0f) ? d2 : 0.0f;
        const float r3 = (d3 > 0.0f) ? d3 : 0.0f;
        const float approx = w0 * r0 + w1 * r1 + w2 * r2 + w3 * r3;
        const float abs_sum = std::fabs(w0) * r0 + std::fabs(w1) * r1 + std::fabs(w2) * r2 + std::fabs(w3) * r3;
        const float ub = approx + err_all + abs_sum * 1.0e-4f + 1.0e-5f;
        out_ub[r] = std::isfinite(ub) ? ub : std::numeric_limits<float>::infinity();
    }
}
#endif

inline void score_block_exact(
    const PreparedIdxQuery& pq,
    const uint8_t* ptr,
    int32_t n_rows,
    float out_scores[kBox64BlockTokens]) noexcept
{
    for (int32_t r = 0; r < n_rows; ++r) {
        if (r + 8 < n_rows) {
            detail::prefetch_t0_line(ptr + static_cast<size_t>(r + 8) * kIdxKRowBytesI4);
            detail::prefetch_t0_line(ptr + static_cast<size_t>(r + 8) * kIdxKRowBytesI4 + 64u);
        }
        out_scores[r] = score_row_exact(pq, ptr + static_cast<size_t>(r) * kIdxKRowBytesI4);
    }
}

// ---------------------------------------------------------------------------
// 3. Deterministic Top-K Entry & Bounded Min-Heap Helper (score DESC, idx ASC)
// ---------------------------------------------------------------------------
struct TopKEntry {
    float   score = -std::numeric_limits<float>::infinity();
    int32_t idx   = std::numeric_limits<int32_t>::max();
};

// Returns true strictly when `a` ranks ahead of `b` (higher score, tie-break lower token_idx).
inline bool topk_better(const TopKEntry& a, const TopKEntry& b) noexcept {
    if (a.score != b.score) return a.score > b.score;
    return a.idx < b.idx;
}

inline void topk_push_bounded(std::vector<TopKEntry>& heap, int32_t cap, TopKEntry cand) noexcept {
    if (cap <= 0) return;
    if (static_cast<int32_t>(heap.size()) < cap) {
        heap.push_back(cand);
        std::push_heap(heap.begin(), heap.end(), topk_better);
        return;
    }
    if (topk_better(cand, heap.front())) {
        std::pop_heap(heap.begin(), heap.end(), topk_better);
        heap.back() = cand;
        std::push_heap(heap.begin(), heap.end(), topk_better);
    }
}

// Single-threaded exact reference scorer (zero threading, exact 0-ULP scalar math).
inline int32_t score_exact_single_threaded_ref(
    const float* idx_q,
    const float* idx_w_scaled,
    const uint8_t* idx_k_base,
    int32_t seq_len,
    int32_t topk,
    const int32_t* active_blocks,
    int32_t num_active_blocks,
    int32_t* out_topk_idx,
    float* out_topk_scores)
{
    if (!idx_q || !idx_w_scaled || !idx_k_base || seq_len <= 0 || topk <= 0) return 0;
    const int32_t eff_k = std::min(topk, seq_len);
    PreparedIdxQuery pq{};
    prepare_idx_query(idx_q, idx_w_scaled, pq);

    std::vector<TopKEntry> heap;
    heap.reserve(static_cast<size_t>(eff_k));

    const int32_t num_blocks = (seq_len + kBox64BlockTokens - 1) / kBox64BlockTokens;
    if (active_blocks == nullptr) {
        for (int32_t t = 0; t < seq_len; ++t) {
            const uint8_t* row = idx_k_base + static_cast<size_t>(t) * kIdxKRowBytesI4;
            topk_push_bounded(heap, eff_k, TopKEntry{score_row_scalar_ref(pq, row), t});
        }
    } else {
        std::vector<uint64_t> seen(static_cast<size_t>((num_blocks + 63) / 64), 0ULL);
        for (int32_t i = 0; i < num_active_blocks; ++i) {
            const int32_t blk = active_blocks[i];
            if (blk < 0 || blk >= num_blocks) continue;
            const uint64_t bit = 1ULL << (blk & 63);
            uint64_t& word = seen[static_cast<size_t>(blk >> 6)];
            if ((word & bit) != 0ULL) continue;
            word |= bit;
            const int32_t t0 = blk * kBox64BlockTokens;
            const int32_t t1 = std::min(seq_len, t0 + kBox64BlockTokens);
            for (int32_t t = t0; t < t1; ++t) {
                const uint8_t* row = idx_k_base + static_cast<size_t>(t) * kIdxKRowBytesI4;
                topk_push_bounded(heap, eff_k, TopKEntry{score_row_scalar_ref(pq, row), t});
            }
        }
    }

    std::sort(heap.begin(), heap.end(), topk_better);
    const int32_t out_n = static_cast<int32_t>(heap.size());
    for (int32_t i = 0; i < out_n; ++i) {
        if (out_topk_idx)    out_topk_idx[i] = heap[static_cast<size_t>(i)].idx;
        if (out_topk_scores) out_topk_scores[i] = heap[static_cast<size_t>(i)].score;
    }
    return out_n;
}

// ---------------------------------------------------------------------------
// 4. Lock-Free MTYPE_CC-Compatible Dual-CCD 96 MiB 3D V-Cache Co-Indexer
// ---------------------------------------------------------------------------
// Wave-100 T2: Per-query output descriptor for G<=8 batched BLP-Cert scan.
// For every block b in [0, num_blocks), populates exact top-1 / top-2 draft scores
// and shared block_max_norm_all[b] in ONE single pass over DDR5 IdxK.
struct BatchG8QueryOutput {
    std::vector<int32_t> shortlist_idx;      // sorted (score DESC, idx ASC), len <= k_sup
    std::vector<float>   shortlist_scores;   // exact draft scores of shortlist_idx
    std::vector<float>   blk_s_max_out;      // [num_blocks] exact max_{i in b \ S} s_draft(i) (-inf if empty)
    std::vector<float>   blk_norm_max_out;   // [num_blocks] certified upper bound max_{i in b \ S} ||k_i||_2
    int32_t              num_blocks = 0;
    int32_t              active_blocks_scanned = 0;
};

struct DualCcdCoIndexStats {
    size_t   ccd0_workers           = 0;
    size_t   ccd1_workers           = 0;
    long long ccd0_l3_kib           = 0;
    long long ccd1_l3_kib           = 0;
    bool     hetero_x3d             = false;
    bool     avx512_active          = (NEFON_DUALCCD_HAS_AVX512 != 0);
    uint64_t prefetch_rounds        = 0;
    uint64_t prefetch_blocks_issued = 0;
    uint64_t prefetch_bytes_touched = 0;
    uint64_t prefetch_aborts        = 0;
    uint64_t query_rounds           = 0;
    uint64_t rows_scored            = 0;
    uint64_t bytes_scored           = 0;
};

class DualCcdVcacheCoIndexer {
public:
    explicit DualCcdVcacheCoIndexer(
        int max_workers = kDefaultDualCcdWorkers,
        bool pin_threads = true,
        size_t idle_spin_iters = kDefaultIdleSpinIters)
        : max_workers_(std::max(1, max_workers)),
          pin_threads_(pin_threads),
          idle_spin_iters_(idle_spin_iters)
    {}

    ~DualCcdVcacheCoIndexer() noexcept {
        stop();
    }

    DualCcdVcacheCoIndexer(const DualCcdVcacheCoIndexer&) = delete;
    DualCcdVcacheCoIndexer& operator=(const DualCcdVcacheCoIndexer&) = delete;

    // Starts persistent Dual-CCD worker threads (idempotent).
    bool start() {
        if (started_.load(std::memory_order_acquire)) return true;
        partition_ = detect_dual_ccd_partition(max_workers_);
        if (partition_.all_worker_cpus.empty()) {
            partition_.ccd0_vcache_cpus.push_back(0);
            partition_.all_worker_cpus.push_back(0);
        }
        const size_t n_workers = partition_.total_workers();
        worker_heaps_.assign(n_workers, {});
        for (auto& h : worker_heaps_) h.reserve(kDefaultTopK);
        worker_batch_heaps_.assign(n_workers, {});
        merge_buf_.reserve(n_workers * static_cast<size_t>(kDefaultTopK));

        stop_.store(false, std::memory_order_release);
        prefetch_abort_.store(false, std::memory_order_release);
        active_prefetch_readers_.store(0, std::memory_order_release);
        query_gen_.store(0, std::memory_order_release);
        done_gen_.store(0, std::memory_order_release);
        prefetch_gen_.store(0, std::memory_order_release);
        workers_done_.store(0, std::memory_order_release);
        num_parked_.store(0, std::memory_order_release);
        query_next_blk_.store(0, std::memory_order_release);
        prefetch_next_idx_.store(0, std::memory_order_release);

        workers_.reserve(n_workers);
        for (size_t wid = 0; wid < n_workers; ++wid) {
            const int target_cpu = partition_.all_worker_cpus[wid];
            const bool is_ccd0 = partition_.is_ccd0_worker(wid);
            workers_.emplace_back([this, wid, target_cpu, is_ccd0]() {
                if (pin_threads_) {
                    (void)detail::pin_thread_to_cpu(target_cpu);
                }
                worker_loop(wid, is_ccd0);
            });
        }
        started_.store(true, std::memory_order_release);
        return true;
    }

    // Stops and joins all worker threads cleanly (0 leaked threads/memory; idempotent).
    void stop() noexcept {
        if (!started_.exchange(false, std::memory_order_acq_rel)) return;
        prefetch_abort_.exchange(true, std::memory_order_seq_cst);
        stop_.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(wait_mtx_);
            wait_cv_.notify_all();
        }
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
        workers_.clear();
        worker_heaps_.clear();
        worker_batch_heaps_.clear();
        merge_buf_.clear();
        active_block_list_.clear();
        active_block_bits_.clear();
        prefetch_block_list_.clear();
        batch_blk_top1_score_.clear();
        batch_blk_top1_idx_.clear();
        batch_blk_top2_score_.clear();
        batch_blk_norm_max_.clear();
    }

    bool running() const noexcept { return started_.load(std::memory_order_acquire); }
    const DualCcdPartition& partition() const noexcept { return partition_; }

    // Non-blocking temporal-lookahead V-Cache prefetch request executed exclusively by CCD0
    // (96 MiB 3D V-Cache cores). Strictly clamped to <= 64 MiB working set so V-Cache never
    // thrashes. Automatically aborted the instant submit_exact_query() arrives.
    bool submit_lookahead_prefetch(
        const uint8_t* idx_k_base,
        int32_t seq_len,
        const int32_t* pred_blocks,
        int32_t num_pred_blocks)
    {
        if (!started_.load(std::memory_order_acquire) || !idx_k_base || seq_len <= 0 ||
            !pred_blocks || num_pred_blocks <= 0) {
            return false;
        }
        // Abort any prior in-flight prefetch and wait for CCD0 readers to release the buffer.
        // Strict seq_cst Dekker handshake prevents x86-64 cross-CCD store-buffer reordering (W99-Carbon-2 P0-2).
        prefetch_abort_.exchange(true, std::memory_order_seq_cst);
        while (active_prefetch_readers_.load(std::memory_order_seq_cst) != 0u) {
            detail::cpu_pause_hint();
        }

        const int32_t num_blocks = (seq_len + kBox64BlockTokens - 1) / kBox64BlockTokens;
        const int32_t take_cap = std::min(num_pred_blocks, kMaxVcachePrefetchBlocks);
        prefetch_block_list_.clear();
        prefetch_block_list_.reserve(static_cast<size_t>(take_cap));
        for (int32_t i = 0; i < take_cap; ++i) {
            const int32_t b = pred_blocks[i];
            if (b >= 0 && b < num_blocks) {
                prefetch_block_list_.push_back(b);
            }
        }
        if (prefetch_block_list_.empty()) {
            prefetch_payload_.count = 0;
            // Keep prefetch_abort_ == true so no CCD0 worker enters execute_prefetch on an empty list.
            return false;
        }

        prefetch_payload_.idx_k_base = idx_k_base;
        prefetch_payload_.seq_len = seq_len;
        prefetch_payload_.count = static_cast<int32_t>(prefetch_block_list_.size());
        prefetch_next_idx_.store(0, std::memory_order_release);
        prefetch_rounds_.fetch_add(1, std::memory_order_relaxed);
        prefetch_blocks_issued_.fetch_add(
            static_cast<uint64_t>(prefetch_payload_.count), std::memory_order_relaxed);

        prefetch_abort_.store(false, std::memory_order_release);
        prefetch_gen_.fetch_add(1, std::memory_order_release);
        wake_parked_workers();
        return true;
    }

    // Cancels any active CCD0 temporal-lookahead prefetch and waits for release.
    void cancel_prefetch() noexcept {
        prefetch_abort_.exchange(true, std::memory_order_seq_cst);
        while (active_prefetch_readers_.load(std::memory_order_seq_cst) != 0u) {
            detail::cpu_pause_hint();
        }
    }

    // Lock-free atomic MTYPE_CC-compatible mailbox submission for exact Layer l+1 scoring.
    // All 14 physical cores (CCD0 + CCD1) score every active Box64 block (0 false negatives:
    // both V-Cache-hot hits and unpredicted non-prefetched blocks are scored exact!).
    // Caller must wait_done(prev_gen) before submitting the next query.
    uint64_t submit_exact_query(
        const float* idx_q,
        const float* idx_w_scaled,
        const uint8_t* idx_k_base,
        int32_t seq_len,
        int32_t topk,
        const int32_t* active_blocks,
        int32_t num_active_blocks,
        int32_t* out_topk_idx,
        float* out_topk_scores,
        int32_t* out_count)
    {
        if (!started_.load(std::memory_order_acquire)) {
            if (out_count) *out_count = 0;
            return done_gen_.load(std::memory_order_acquire);
        }
        // [W101-Audit P0-3] Serialize mailbox submission with score_batch_g8_blp_sync()
        // and rescan_violating_blocks_0fn() (released on return while workers run async).
        std::lock_guard<std::mutex> submit_lk(submit_mtx_);
        // Wait for any previous query on this single-slot mailbox.
        const uint64_t prev_q = query_gen_.load(std::memory_order_acquire);
        while (done_gen_.load(std::memory_order_acquire) != prev_q) {
            detail::cpu_pause_hint();
        }
        // Preempt any CCD0 lookahead prefetch immediately so all 14 cores join exact scoring.
        prefetch_abort_.exchange(true, std::memory_order_seq_cst);

        query_payload_.mode = JobMode::SingleExact;
        query_payload_.idx_k_base = idx_k_base;
        query_payload_.seq_len = seq_len;
        query_payload_.topk = (seq_len > 0 && topk > 0) ? std::min(topk, seq_len) : 0;
        query_payload_.out_topk_idx = out_topk_idx;
        query_payload_.out_topk_scores = out_topk_scores;
        query_payload_.out_count = out_count;

        if (!idx_q || !idx_w_scaled || !idx_k_base || query_payload_.topk <= 0) {
            query_payload_.total_blocks = 0;
            query_payload_.use_block_list = false;
        } else {
            prepare_idx_query(idx_q, idx_w_scaled, query_payload_.pq);
            const int32_t num_blocks = (seq_len + kBox64BlockTokens - 1) / kBox64BlockTokens;
            if (active_blocks == nullptr) {
                query_payload_.use_block_list = false;
                query_payload_.total_blocks = num_blocks;
            } else {
                const size_t words = static_cast<size_t>((num_blocks + 63) / 64);
                if (active_block_bits_.size() < words) active_block_bits_.resize(words, 0ULL);
                std::fill_n(active_block_bits_.data(), words, 0ULL);
                active_block_list_.clear();
                if (active_block_list_.capacity() < static_cast<size_t>(std::min(num_blocks, std::max(0, num_active_blocks)))) {
                    active_block_list_.reserve(static_cast<size_t>(std::min(num_blocks, std::max(0, num_active_blocks))));
                }
                for (int32_t i = 0; i < num_active_blocks; ++i) {
                    const int32_t b = active_blocks[i];
                    if (b < 0 || b >= num_blocks) continue;
                    const uint64_t bit = 1ULL << (b & 63);
                    uint64_t& w = active_block_bits_[static_cast<size_t>(b >> 6)];
                    if ((w & bit) != 0ULL) continue;
                    w |= bit;
                    active_block_list_.push_back(b);
                }
                query_payload_.use_block_list = true;
                query_payload_.total_blocks = static_cast<int32_t>(active_block_list_.size());
            }
        }

        query_next_blk_.store(0, std::memory_order_seq_cst);
        workers_done_.store(0, std::memory_order_seq_cst);
        query_rounds_.fetch_add(1, std::memory_order_relaxed);
        const uint64_t next_gen = prev_q + 1ULL;
        query_gen_.store(next_gen, std::memory_order_seq_cst);
        wake_parked_workers();
        return next_gen;
    }

    // Wave-100 T2: Single-pass G in [1..8] batched exact scan across all Dual-CCD workers!
    // Loads & dequantizes each 72 B IdxK row ONCE for all G queries simultaneously, emitting:
    //   - exact top-K_sup (default 4,096) shortlist S_q (score DESC, idx ASC)
    //   - exact per-block pruned upper bounds (blk_s_max_out[b], blk_norm_max_out[b]) over b \ S_q
    // Thread-safe via submit_mtx_ + strict std::memory_order_seq_cst handoff (0 TSan races).
    bool score_batch_g8_blp_sync(
        int G,
        const float* const* idx_q_ptrs,
        const float* const* idx_w_ptrs,
        const uint8_t* idx_k_base,
        int32_t seq_len,
        int32_t k_sup,
        const int32_t* active_blocks,
        int32_t num_active_blocks,
        BatchG8QueryOutput* out_queries)
    {
        if (!started_.load(std::memory_order_seq_cst) || G <= 0 || G > kMaxMicroBatchG ||
            !idx_q_ptrs || !idx_w_ptrs || !idx_k_base || seq_len <= 0 || k_sup <= 0 || !out_queries) {
            return false;
        }
        std::lock_guard<std::mutex> submit_lk(submit_mtx_);
        const uint64_t prev_q = query_gen_.load(std::memory_order_seq_cst);
        while (done_gen_.load(std::memory_order_seq_cst) != prev_q) {
            if (stop_.load(std::memory_order_seq_cst)) return false;
            detail::cpu_pause_hint();
        }
        prefetch_abort_.store(true, std::memory_order_seq_cst);

        const int32_t eff_k_sup = std::min(k_sup, seq_len);
        const int32_t num_blocks = (seq_len + kBox64BlockTokens - 1) / kBox64BlockTokens;

        query_payload_.mode = JobMode::BatchG8Blp;
        query_payload_.batch_g = G;
        query_payload_.idx_k_base = idx_k_base;
        query_payload_.seq_len = seq_len;
        query_payload_.topk = eff_k_sup;
        query_payload_.num_seq_blocks = num_blocks;
        query_payload_.batch_out = out_queries;
        for (int qi = 0; qi < G; ++qi) {
            prepare_idx_query(idx_q_ptrs[qi], idx_w_ptrs[qi], query_payload_.batch_pq[static_cast<size_t>(qi)]);
        }

        if (active_blocks == nullptr) {
            query_payload_.use_block_list = false;
            query_payload_.total_blocks = num_blocks;
        } else {
            const size_t words = static_cast<size_t>((num_blocks + 63) / 64);
            if (active_block_bits_.size() < words) active_block_bits_.resize(words, 0ULL);
            std::fill_n(active_block_bits_.data(), words, 0ULL);
            active_block_list_.clear();
            const size_t res_cap = static_cast<size_t>(std::min(num_blocks, std::max(0, num_active_blocks)));
            if (active_block_list_.capacity() < res_cap) active_block_list_.reserve(res_cap);
            for (int32_t i = 0; i < num_active_blocks; ++i) {
                const int32_t b = active_blocks[i];
                if (b < 0 || b >= num_blocks) continue;
                const uint64_t bit = 1ULL << (b & 63);
                uint64_t& w = active_block_bits_[static_cast<size_t>(b >> 6)];
                if ((w & bit) != 0ULL) continue;
                w |= bit;
                active_block_list_.push_back(b);
            }
            query_payload_.use_block_list = true;
            query_payload_.total_blocks = static_cast<int32_t>(active_block_list_.size());
        }

        const size_t total_g_blks = static_cast<size_t>(G) * static_cast<size_t>(num_blocks);
        batch_blk_top1_score_.assign(total_g_blks, -std::numeric_limits<float>::infinity());
        batch_blk_top1_idx_.assign(total_g_blks, -1);
        batch_blk_top2_score_.assign(total_g_blks, -std::numeric_limits<float>::infinity());
        batch_blk_norm_max_.assign(static_cast<size_t>(num_blocks), 0.0f);

        query_next_blk_.store(0, std::memory_order_seq_cst);
        workers_done_.store(0, std::memory_order_seq_cst);
        query_rounds_.fetch_add(1, std::memory_order_relaxed);
        const uint64_t next_gen = prev_q + 1ULL;
        query_gen_.store(next_gen, std::memory_order_seq_cst);
        wake_parked_workers();

        while (done_gen_.load(std::memory_order_seq_cst) < next_gen) {
            if (stop_.load(std::memory_order_seq_cst)) return false;
            detail::cpu_pause_hint();
        }
        return true;
    }

    // Wave-100 T2: Exact 0-FN localized block rescan over ONLY the violating blocks identified
    // by BLP-Cert, merging into the exact top-K heap seeded by the re-scored shortlist S.
    // Inline for small violating counts (< 128 blocks) to avoid thread wakeup overhead;
    // parallelized across all 14 Dual-CCD cores when >= 128 blocks violate.
    int32_t rescan_violating_blocks_0fn(
        const PreparedIdxQuery& pq_ver,
        const uint8_t* idx_k_base,
        int32_t seq_len,
        int32_t topk,
        const int32_t* violating_blocks,
        int32_t num_violating_blocks,
        const int32_t* shortlist_idx,
        int32_t shortlist_count,
        std::vector<TopKEntry>& in_out_heap)
    {
        if (!idx_k_base || seq_len <= 0 || topk <= 0) {
            return static_cast<int32_t>(in_out_heap.size());
        }
        const int32_t eff_k = std::min(topk, seq_len);
        if (!violating_blocks || num_violating_blocks <= 0) {
            std::sort(in_out_heap.begin(), in_out_heap.end(), topk_better);
            if (static_cast<int32_t>(in_out_heap.size()) > eff_k) {
                in_out_heap.resize(static_cast<size_t>(eff_k));
            }
            return static_cast<int32_t>(in_out_heap.size());
        }

        const int32_t num_blocks = (seq_len + kBox64BlockTokens - 1) / kBox64BlockTokens;
        // Build sorted shortlist copy for O(log K_sup) per-block 64-bit exclusion mask.
        std::vector<int32_t> sl_sorted;
        if (shortlist_idx && shortlist_count > 0) {
            sl_sorted.assign(shortlist_idx, shortlist_idx + shortlist_count);
            std::sort(sl_sorted.begin(), sl_sorted.end());
        }
        auto block_in_s_mask = [&](int32_t blk) noexcept -> uint64_t {
            if (sl_sorted.empty()) return 0ULL;
            const int32_t t0 = blk * kBox64BlockTokens;
            const int32_t t1 = t0 + kBox64BlockTokens;
            auto it = std::lower_bound(sl_sorted.begin(), sl_sorted.end(), t0);
            uint64_t mask = 0ULL;
            while (it != sl_sorted.end() && *it < t1) {
                mask |= (1ULL << (*it - t0));
                ++it;
            }
            return mask;
        };

        // Ensure in_out_heap is a valid bounded min-heap of size <= eff_k.
        if (static_cast<int32_t>(in_out_heap.size()) > eff_k) {
            std::partial_sort(in_out_heap.begin(), in_out_heap.begin() + eff_k,
                              in_out_heap.end(), topk_better);
            in_out_heap.resize(static_cast<size_t>(eff_k));
        }
        std::make_heap(in_out_heap.begin(), in_out_heap.end(), topk_better);

        if (num_violating_blocks < 128 || !started_.load(std::memory_order_seq_cst)) {
            uint64_t rows_done = 0;
            for (int32_t vi = 0; vi < num_violating_blocks; ++vi) {
                const int32_t blk = violating_blocks[vi];
                if (blk < 0 || blk >= num_blocks) continue;
                const uint64_t skip_mask = block_in_s_mask(blk);
                const int32_t t0 = blk * kBox64BlockTokens;
                const int32_t t1 = std::min(seq_len, t0 + kBox64BlockTokens);
                const int32_t n_rows = t1 - t0;
                const uint8_t* ptr = idx_k_base + static_cast<size_t>(t0) * kIdxKRowBytesI4;
                for (int32_t r = 0; r < n_rows; ++r) {
                    if ((skip_mask & (1ULL << r)) != 0ULL) continue;
                    const float sc = score_row_exact(pq_ver, ptr + static_cast<size_t>(r) * kIdxKRowBytesI4);
                    topk_push_bounded(in_out_heap, eff_k, TopKEntry{sc, t0 + r});
                    ++rows_done;
                }
            }
            if (rows_done > 0) {
                rows_scored_.fetch_add(rows_done, std::memory_order_relaxed);
                bytes_scored_.fetch_add(rows_done * kIdxKRowBytesI4, std::memory_order_relaxed);
            }
            std::sort(in_out_heap.begin(), in_out_heap.end(), topk_better);
            return static_cast<int32_t>(in_out_heap.size());
        }

        // Parallel 14-worker localized rescan for large drift spikes (>= 128 violating blocks).
        std::vector<int32_t> extra_idx(static_cast<size_t>(eff_k));
        std::vector<float>   extra_sc(static_cast<size_t>(eff_k));
        int32_t extra_n = 0;
        {
            std::lock_guard<std::mutex> submit_lk(submit_mtx_);
            const uint64_t prev_q = query_gen_.load(std::memory_order_seq_cst);
            while (done_gen_.load(std::memory_order_seq_cst) != prev_q) {
                if (stop_.load(std::memory_order_seq_cst)) break;
                detail::cpu_pause_hint();
            }
            prefetch_abort_.store(true, std::memory_order_seq_cst);

            query_payload_.mode = JobMode::SingleExact;
            query_payload_.pq = pq_ver;
            query_payload_.idx_k_base = idx_k_base;
            query_payload_.seq_len = seq_len;
            query_payload_.topk = eff_k;
            query_payload_.out_topk_idx = extra_idx.data();
            query_payload_.out_topk_scores = extra_sc.data();
            query_payload_.out_count = &extra_n;

            const size_t words = static_cast<size_t>((num_blocks + 63) / 64);
            if (active_block_bits_.size() < words) active_block_bits_.resize(words, 0ULL);
            std::fill_n(active_block_bits_.data(), words, 0ULL);
            active_block_list_.clear();
            for (int32_t i = 0; i < num_violating_blocks; ++i) {
                const int32_t b = violating_blocks[i];
                if (b < 0 || b >= num_blocks) continue;
                const uint64_t bit = 1ULL << (b & 63);
                uint64_t& w = active_block_bits_[static_cast<size_t>(b >> 6)];
                if ((w & bit) != 0ULL) continue;
                w |= bit;
                active_block_list_.push_back(b);
            }
            query_payload_.use_block_list = true;
            query_payload_.total_blocks = static_cast<int32_t>(active_block_list_.size());

            query_next_blk_.store(0, std::memory_order_seq_cst);
            workers_done_.store(0, std::memory_order_seq_cst);
            query_rounds_.fetch_add(1, std::memory_order_relaxed);
            const uint64_t next_gen = prev_q + 1ULL;
            query_gen_.store(next_gen, std::memory_order_seq_cst);
            wake_parked_workers();
            while (done_gen_.load(std::memory_order_seq_cst) < next_gen) {
                if (stop_.load(std::memory_order_seq_cst)) break;
                detail::cpu_pause_hint();
            }
        }
        // Merge non-shortlist winners from violating blocks into in_out_heap (deduplicating S).
        for (int32_t i = 0; i < extra_n; ++i) {
            const int32_t tid = extra_idx[static_cast<size_t>(i)];
            if (!sl_sorted.empty() && std::binary_search(sl_sorted.begin(), sl_sorted.end(), tid)) {
                continue;
            }
            topk_push_bounded(in_out_heap, eff_k, TopKEntry{extra_sc[static_cast<size_t>(i)], tid});
        }
        std::sort(in_out_heap.begin(), in_out_heap.end(), topk_better);
        return static_cast<int32_t>(in_out_heap.size());
    }

    bool poll_done(uint64_t gen) const noexcept {
        return done_gen_.load(std::memory_order_acquire) >= gen;
    }

    void wait_done(uint64_t gen) const noexcept {
        while (done_gen_.load(std::memory_order_acquire) < gen) {
            if (stop_.load(std::memory_order_acquire)) break;
            detail::cpu_pause_hint();
        }
    }

    int32_t score_exact_sync(
        const float* idx_q,
        const float* idx_w_scaled,
        const uint8_t* idx_k_base,
        int32_t seq_len,
        int32_t topk,
        const int32_t* active_blocks,
        int32_t num_active_blocks,
        int32_t* out_topk_idx,
        float* out_topk_scores)
    {
        int32_t out_n = 0;
        const uint64_t g = submit_exact_query(
            idx_q, idx_w_scaled, idx_k_base, seq_len, topk,
            active_blocks, num_active_blocks,
            out_topk_idx, out_topk_scores, &out_n);
        wait_done(g);
        return out_n;
    }

    DualCcdCoIndexStats stats() const noexcept {
        DualCcdCoIndexStats s{};
        s.ccd0_workers = partition_.ccd0_count();
        s.ccd1_workers = partition_.ccd1_count();
        s.ccd0_l3_kib = partition_.ccd0_l3_kib;
        s.ccd1_l3_kib = partition_.ccd1_l3_kib;
        s.hetero_x3d = partition_.is_hetero_x3d;
        s.prefetch_rounds = prefetch_rounds_.load(std::memory_order_relaxed);
        s.prefetch_blocks_issued = prefetch_blocks_issued_.load(std::memory_order_relaxed);
        s.prefetch_bytes_touched = prefetch_bytes_touched_.load(std::memory_order_relaxed);
        s.prefetch_aborts = prefetch_aborts_.load(std::memory_order_relaxed);
        s.query_rounds = query_rounds_.load(std::memory_order_relaxed);
        s.rows_scored = rows_scored_.load(std::memory_order_relaxed);
        s.bytes_scored = bytes_scored_.load(std::memory_order_relaxed);
        return s;
    }

    void reset_stats() noexcept {
        prefetch_rounds_.store(0, std::memory_order_relaxed);
        prefetch_blocks_issued_.store(0, std::memory_order_relaxed);
        prefetch_bytes_touched_.store(0, std::memory_order_relaxed);
        prefetch_aborts_.store(0, std::memory_order_relaxed);
        query_rounds_.store(0, std::memory_order_relaxed);
        rows_scored_.store(0, std::memory_order_relaxed);
        bytes_scored_.store(0, std::memory_order_relaxed);
    }

private:
    enum class JobMode : uint8_t {
        SingleExact = 0,
        BatchG8Blp  = 1,
    };

    struct PrefetchPayload {
        const uint8_t* idx_k_base = nullptr;
        int32_t        seq_len    = 0;
        int32_t        count      = 0;
    };

    struct QueryPayload {
        JobMode                                       mode            = JobMode::SingleExact;
        int                                           batch_g         = 0;
        PreparedIdxQuery                              pq{};
        std::array<PreparedIdxQuery, kMaxMicroBatchG> batch_pq{};
        const uint8_t*                                idx_k_base      = nullptr;
        int32_t                                       seq_len         = 0;
        int32_t                                       topk            = 0;
        int32_t                                       num_seq_blocks  = 0;
        int32_t                                       total_blocks    = 0;
        bool                                          use_block_list  = false;
        int32_t*                                      out_topk_idx    = nullptr;
        float*                                        out_topk_scores = nullptr;
        int32_t*                                      out_count       = nullptr;
        BatchG8QueryOutput*                           batch_out       = nullptr;
    };

    void wake_parked_workers() noexcept {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (num_parked_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(wait_mtx_);
            wait_cv_.notify_all();
        }
    }

    void execute_prefetch(uint64_t seen_query_gen) noexcept {
        const uint8_t* base = prefetch_payload_.idx_k_base;
        const int32_t seq_len = prefetch_payload_.seq_len;
        const int32_t cnt = prefetch_payload_.count;
        if (!base || seq_len <= 0 || cnt <= 0) return;

        uint64_t touched = 0;
        bool aborted = false;
        constexpr int32_t kBatch = 8;
        while (!prefetch_abort_.load(std::memory_order_acquire) &&
               !stop_.load(std::memory_order_acquire) &&
               query_gen_.load(std::memory_order_acquire) == seen_query_gen) {
            const int32_t i0 = prefetch_next_idx_.fetch_add(kBatch, std::memory_order_relaxed);
            if (i0 >= cnt) break;
            const int32_t i1 = std::min(cnt, i0 + kBatch);
            for (int32_t i = i0; i < i1; ++i) {
                if (prefetch_abort_.load(std::memory_order_acquire) ||
                    stop_.load(std::memory_order_acquire) ||
                    query_gen_.load(std::memory_order_acquire) != seen_query_gen) {
                    aborted = true;
                    break;
                }
                const int32_t blk = prefetch_block_list_[static_cast<size_t>(i)];
                const int32_t t0 = blk * kBox64BlockTokens;
                const int32_t t1 = std::min(seq_len, t0 + kBox64BlockTokens);
                const size_t blk_bytes = static_cast<size_t>(std::max(0, t1 - t0)) * kIdxKRowBytesI4;
                const uint8_t* ptr = base + static_cast<size_t>(t0) * kIdxKRowBytesI4;
                for (size_t off = 0; off < blk_bytes; off += 64u) {
                    detail::prefetch_t2_line(ptr + off);
                }
                touched += blk_bytes;
            }
            if (aborted) break;
        }
        if (touched > 0) prefetch_bytes_touched_.fetch_add(touched, std::memory_order_relaxed);
        if (aborted) prefetch_aborts_.fetch_add(1, std::memory_order_relaxed);
    }

    void execute_batch_g8_blp(size_t wid, uint64_t qgen) noexcept {
        const QueryPayload& qp = query_payload_;
        const int G = std::clamp(qp.batch_g, 1, kMaxMicroBatchG);
        const int32_t total_blks = qp.total_blocks;
        const int32_t num_seq_blks = qp.num_seq_blocks;
        const int32_t eff_k = qp.topk;
        const size_t n_workers = workers_.size();

        auto& w_heaps = worker_batch_heaps_[wid];
        for (int qi = 0; qi < G; ++qi) {
            auto& h = w_heaps[static_cast<size_t>(qi)];
            h.clear();
            if (eff_k > 0 && static_cast<int32_t>(h.capacity()) < eff_k) {
                h.reserve(static_cast<size_t>(eff_k));
            }
        }

        uint64_t local_rows = 0;
        if (eff_k > 0 && total_blks > 0 && qp.idx_k_base != nullptr) {
            const int32_t per_w = (total_blks + static_cast<int32_t>(n_workers) - 1) /
                                  static_cast<int32_t>(n_workers);
            const int32_t b0 = std::min(total_blks, static_cast<int32_t>(wid) * per_w);
            const int32_t b1 = std::min(total_blks, b0 + per_w);

            float row_sc[kMaxMicroBatchG];
            for (int32_t bi = b0; bi < b1; ++bi) {
                const int32_t blk = qp.use_block_list
                    ? active_block_list_[static_cast<size_t>(bi)]
                    : bi;
                const int32_t t0 = blk * kBox64BlockTokens;
                const int32_t t1 = std::min(qp.seq_len, t0 + kBox64BlockTokens);
                const int32_t n_rows = t1 - t0;
                const uint8_t* ptr = qp.idx_k_base + static_cast<size_t>(t0) * kIdxKRowBytesI4;

                float top1_s[kMaxMicroBatchG];
                int32_t top1_i[kMaxMicroBatchG];
                float top2_s[kMaxMicroBatchG];
                for (int qi = 0; qi < G; ++qi) {
                    top1_s[qi] = -std::numeric_limits<float>::infinity();
                    top1_i[qi] = -1;
                    top2_s[qi] = -std::numeric_limits<float>::infinity();
                }
                float blk_nmax = 0.0f;

                for (int32_t r = 0; r < n_rows; ++r) {
                    if (r + 8 < n_rows) {
                        detail::prefetch_t0_line(ptr + static_cast<size_t>(r + 8) * kIdxKRowBytesI4);
                        detail::prefetch_t0_line(ptr + static_cast<size_t>(r + 8) * kIdxKRowBytesI4 + 64u);
                    }
                    float r_norm = 0.0f;
                    score_row_batch_g_and_norm(
                        qp.batch_pq.data(), G,
                        ptr + static_cast<size_t>(r) * kIdxKRowBytesI4,
                        row_sc, r_norm);
                    if (r_norm > blk_nmax) blk_nmax = r_norm;
                    const int32_t tid = t0 + r;
                    for (int qi = 0; qi < G; ++qi) {
                        const float sc = row_sc[qi];
                        topk_push_bounded(w_heaps[static_cast<size_t>(qi)], eff_k, TopKEntry{sc, tid});
                        if (sc > top1_s[qi] || (sc == top1_s[qi] && (top1_i[qi] < 0 || tid < top1_i[qi]))) {
                            top2_s[qi] = top1_s[qi];
                            top1_s[qi] = sc;
                            top1_i[qi] = tid;
                        } else if (sc > top2_s[qi]) {
                            top2_s[qi] = sc;
                        }
                    }
                }
                batch_blk_norm_max_[static_cast<size_t>(blk)] = blk_nmax;
                for (int qi = 0; qi < G; ++qi) {
                    const size_t off = static_cast<size_t>(qi) * static_cast<size_t>(num_seq_blks) +
                                       static_cast<size_t>(blk);
                    batch_blk_top1_score_[off] = top1_s[qi];
                    batch_blk_top1_idx_[off]   = top1_i[qi];
                    batch_blk_top2_score_[off] = top2_s[qi];
                }
                local_rows += static_cast<uint64_t>(n_rows);
            }
        }
        if (local_rows > 0) {
            rows_scored_.fetch_add(local_rows, std::memory_order_relaxed);
            bytes_scored_.fetch_add(local_rows * kIdxKRowBytesI4, std::memory_order_relaxed);
        }

        const size_t finished = workers_done_.fetch_add(1, std::memory_order_seq_cst) + 1u;
        if (finished == n_workers) {
            // Merge each query qi in [0..G-1] into exact top-K_sup shortlist S_qi AND exact
            // per-block pruned upper bounds (blk_s_max_out[b], blk_norm_max_out[b]) over b \ S_qi!
            std::vector<uint8_t> cnt_in_s(static_cast<size_t>(num_seq_blks), 0u);
            std::vector<int32_t> touched_blks;
            touched_blks.reserve(static_cast<size_t>(std::min(eff_k, num_seq_blks)));
            std::vector<int32_t> sl_sorted;
            sl_sorted.reserve(static_cast<size_t>(eff_k));

            for (int qi = 0; qi < G; ++qi) {
                BatchG8QueryOutput& out = qp.batch_out[qi];
                out.num_blocks = num_seq_blks;
                out.active_blocks_scanned = total_blks;
                out.shortlist_idx.clear();
                out.shortlist_scores.clear();

                merge_buf_.clear();
                for (size_t w = 0; w < n_workers; ++w) {
                    const auto& wh = worker_batch_heaps_[w][static_cast<size_t>(qi)];
                    merge_buf_.insert(merge_buf_.end(), wh.begin(), wh.end());
                }
                const int32_t avail = static_cast<int32_t>(merge_buf_.size());
                const int32_t out_n = std::min(eff_k, avail);
                if (out_n > 0) {
                    if (out_n < avail) {
                        std::partial_sort(merge_buf_.begin(), merge_buf_.begin() + out_n,
                                          merge_buf_.end(), topk_better);
                    } else {
                        std::sort(merge_buf_.begin(), merge_buf_.end(), topk_better);
                    }
                    out.shortlist_idx.resize(static_cast<size_t>(out_n));
                    out.shortlist_scores.resize(static_cast<size_t>(out_n));
                    for (int32_t i = 0; i < out_n; ++i) {
                        out.shortlist_idx[static_cast<size_t>(i)] = merge_buf_[static_cast<size_t>(i)].idx;
                        out.shortlist_scores[static_cast<size_t>(i)] = merge_buf_[static_cast<size_t>(i)].score;
                    }
                }

                const size_t q_base = static_cast<size_t>(qi) * static_cast<size_t>(num_seq_blks);
                out.blk_s_max_out.assign(
                    batch_blk_top1_score_.begin() + static_cast<std::ptrdiff_t>(q_base),
                    batch_blk_top1_score_.begin() + static_cast<std::ptrdiff_t>(q_base + static_cast<size_t>(num_seq_blks)));
                out.blk_norm_max_out = batch_blk_norm_max_;

                // Exact exclusion of shortlist tokens S_qi from blk_s_max_out / blk_norm_max_out.
                touched_blks.clear();
                sl_sorted.assign(out.shortlist_idx.begin(), out.shortlist_idx.end());
                std::sort(sl_sorted.begin(), sl_sorted.end());
                for (int32_t tid : sl_sorted) {
                    const int32_t b = tid / kBox64BlockTokens;
                    if (b < 0 || b >= num_seq_blks) continue;
                    if (cnt_in_s[static_cast<size_t>(b)] == 0u) {
                        touched_blks.push_back(b);
                    }
                    ++cnt_in_s[static_cast<size_t>(b)];
                }

                const PreparedIdxQuery& pq = qp.batch_pq[static_cast<size_t>(qi)];
                for (int32_t b : touched_blks) {
                    const uint8_t c = cnt_in_s[static_cast<size_t>(b)];
                    const int32_t t0 = b * kBox64BlockTokens;
                    const int32_t t1 = std::min(qp.seq_len, t0 + kBox64BlockTokens);
                    const int32_t n_rows = t1 - t0;
                    if (static_cast<int32_t>(c) >= n_rows) {
                        // Entire block is inside shortlist S_qi -> zero pruned keys!
                        out.blk_s_max_out[static_cast<size_t>(b)] = -std::numeric_limits<float>::infinity();
                        out.blk_norm_max_out[static_cast<size_t>(b)] = 0.0f;
                    } else if (c == 1u) {
                        // Fast O(1) exact update: locate the single S_qi token in block b.
                        auto it = std::lower_bound(sl_sorted.begin(), sl_sorted.end(), t0);
                        const int32_t s_tid = (it != sl_sorted.end()) ? *it : -1;
                        if (s_tid == batch_blk_top1_idx_[q_base + static_cast<size_t>(b)]) {
                            out.blk_s_max_out[static_cast<size_t>(b)] =
                                batch_blk_top2_score_[q_base + static_cast<size_t>(b)];
                        }
                        // Else top1 is outside S_qi so blk_s_max_out[b] stays top1.
                        // blk_norm_max_out[b] = max_{i in b} ||k_i||_2 >= max_{i in b \ S} ||k_i||_2 (sound).
                    } else {
                        // >= 2 shortlist tokens in block b: rescan ONLY the remaining rows of this single block.
                        auto it = std::lower_bound(sl_sorted.begin(), sl_sorted.end(), t0);
                        uint64_t in_s_mask = 0ULL;
                        while (it != sl_sorted.end() && *it < t1) {
                            in_s_mask |= (1ULL << (*it - t0));
                            ++it;
                        }
                        float max_s = -std::numeric_limits<float>::infinity();
                        float max_n = 0.0f;
                        const uint8_t* ptr = qp.idx_k_base + static_cast<size_t>(t0) * kIdxKRowBytesI4;
                        for (int32_t r = 0; r < n_rows; ++r) {
                            if ((in_s_mask & (1ULL << r)) != 0ULL) continue;
                            const uint8_t* row = ptr + static_cast<size_t>(r) * kIdxKRowBytesI4;
                            const float sc = score_row_exact(pq, row);
                            const float nm = row_l2_norm_i4_upper(row);
                            if (sc > max_s) max_s = sc;
                            if (nm > max_n) max_n = nm;
                        }
                        out.blk_s_max_out[static_cast<size_t>(b)] = max_s;
                        out.blk_norm_max_out[static_cast<size_t>(b)] = max_n;
                    }
                    cnt_in_s[static_cast<size_t>(b)] = 0u;
                }
            }
            done_gen_.store(qgen, std::memory_order_seq_cst);
        }
    }

    void execute_query(size_t wid, uint64_t qgen) noexcept {
        if (query_payload_.mode == JobMode::BatchG8Blp) {
            execute_batch_g8_blp(wid, qgen);
            return;
        }
        const QueryPayload& qp = query_payload_;
        const int32_t total_blks = qp.total_blocks;
        const int32_t eff_k = qp.topk;
        auto& heap = worker_heaps_[wid];
        heap.clear();
        if (eff_k > 0 && static_cast<int32_t>(heap.capacity()) < eff_k) {
            heap.reserve(static_cast<size_t>(eff_k));
        }

        uint64_t local_rows = 0;
        const size_t n_workers = workers_.size();
        if (eff_k > 0 && total_blks > 0 && qp.idx_k_base != nullptr) {
            alignas(64) float blk_scores[kBox64BlockTokens];
#if NEFON_DUALCCD_HAS_AVX512_VNNI
            const bool use_vnni = qp.pq.vnni_screen_ok;
            const __m512i qe0 = use_vnni ? _mm512_load_si512(qp.pq.q_ev_i8[0]) : _mm512_setzero_si512();
            const __m512i qo0 = use_vnni ? _mm512_load_si512(qp.pq.q_od_i8[0]) : _mm512_setzero_si512();
            const __m512i qe1 = use_vnni ? _mm512_load_si512(qp.pq.q_ev_i8[1]) : _mm512_setzero_si512();
            const __m512i qo1 = use_vnni ? _mm512_load_si512(qp.pq.q_od_i8[1]) : _mm512_setzero_si512();
            const __m512i qe2 = use_vnni ? _mm512_load_si512(qp.pq.q_ev_i8[2]) : _mm512_setzero_si512();
            const __m512i qo2 = use_vnni ? _mm512_load_si512(qp.pq.q_od_i8[2]) : _mm512_setzero_si512();
            const __m512i qe3 = use_vnni ? _mm512_load_si512(qp.pq.q_ev_i8[3]) : _mm512_setzero_si512();
            const __m512i qo3 = use_vnni ? _mm512_load_si512(qp.pq.q_od_i8[3]) : _mm512_setzero_si512();
#endif
            auto score_range = [&](int32_t b0, int32_t b1) noexcept {
                for (int32_t bi = b0; bi < b1; ++bi) {
                    const int32_t blk = qp.use_block_list
                        ? active_block_list_[static_cast<size_t>(bi)]
                        : bi;
                    const int32_t t0 = blk * kBox64BlockTokens;
                    const int32_t t1 = std::min(qp.seq_len, t0 + kBox64BlockTokens);
                    const uint8_t* ptr = qp.idx_k_base + static_cast<size_t>(t0) * kIdxKRowBytesI4;
                    const int32_t n_rows = t1 - t0;
                    if (static_cast<int32_t>(heap.size()) < eff_k) {
                        score_block_exact(qp.pq, ptr, n_rows, blk_scores);
                        for (int32_t r = 0; r < n_rows; ++r) {
                            topk_push_bounded(heap, eff_k, TopKEntry{blk_scores[r], t0 + r});
                        }
                    } else {
#if NEFON_DUALCCD_HAS_AVX512_VNNI
                        if (use_vnni) {
                            screen_block_vnni_0fn(
                                qp.pq, ptr, n_rows, qe0, qo0, qe1, qo1, qe2, qo2, qe3, qo3, blk_scores);
                            float thresh = heap.front().score;
                            for (int32_t r = 0; r < n_rows; ++r) {
                                const float ub = blk_scores[r];
                                if (ub >= thresh) {
                                    // Certified 0-FN refine: exact 0-ULP score matching scalar reference!
                                    const float sc = score_row_exact(
                                        qp.pq, ptr + static_cast<size_t>(r) * kIdxKRowBytesI4);
                                    if (sc > thresh || (sc == thresh && (t0 + r) < heap.front().idx)) {
                                        std::pop_heap(heap.begin(), heap.end(), topk_better);
                                        heap.back() = TopKEntry{sc, t0 + r};
                                        std::push_heap(heap.begin(), heap.end(), topk_better);
                                        thresh = heap.front().score;
                                    }
                                }
                            }
                            local_rows += static_cast<uint64_t>(n_rows);
                            continue;
                        }
#endif
                        score_block_exact(qp.pq, ptr, n_rows, blk_scores);
                        float thresh = heap.front().score;
                        for (int32_t r = 0; r < n_rows; ++r) {
                            const float sc = blk_scores[r];
                            if (sc > thresh || (sc == thresh && (t0 + r) < heap.front().idx)) {
                                std::pop_heap(heap.begin(), heap.end(), topk_better);
                                heap.back() = TopKEntry{sc, t0 + r};
                                std::push_heap(heap.begin(), heap.end(), topk_better);
                                thresh = heap.front().score;
                            }
                        }
                    }
                    local_rows += static_cast<uint64_t>(n_rows);
                }
            };

            // Static contiguous partition eliminates GMI3 cross-CCD atomic fetch_add ping-pong
            // and maximizes Zen 4 sequential DDR5 hardware prefetch throughput!
            const int32_t per_w = (total_blks + static_cast<int32_t>(n_workers) - 1) /
                                  static_cast<int32_t>(n_workers);
            const int32_t b0 = std::min(total_blks, static_cast<int32_t>(wid) * per_w);
            const int32_t b1 = std::min(total_blks, b0 + per_w);
            if (b0 < b1) {
                score_range(b0, b1);
            }
        }
        if (local_rows > 0) {
            rows_scored_.fetch_add(local_rows, std::memory_order_relaxed);
            bytes_scored_.fetch_add(local_rows * kIdxKRowBytesI4, std::memory_order_relaxed);
        }

        const size_t finished = workers_done_.fetch_add(1, std::memory_order_acq_rel) + 1u;
        if (finished == n_workers) {
            // Last finishing worker merges all worker top-K lists deterministically.
            int32_t out_n = 0;
            if (eff_k > 0 && total_blks > 0) {
                merge_buf_.clear();
                for (size_t w = 0; w < n_workers; ++w) {
                    const auto& wh = worker_heaps_[w];
                    merge_buf_.insert(merge_buf_.end(), wh.begin(), wh.end());
                }
                const int32_t avail = static_cast<int32_t>(merge_buf_.size());
                out_n = std::min(eff_k, avail);
                if (out_n > 0) {
                    if (out_n < avail) {
                        std::partial_sort(merge_buf_.begin(), merge_buf_.begin() + out_n,
                                          merge_buf_.end(), topk_better);
                    } else {
                        std::sort(merge_buf_.begin(), merge_buf_.end(), topk_better);
                    }
                    for (int32_t i = 0; i < out_n; ++i) {
                        if (qp.out_topk_idx)    qp.out_topk_idx[i] = merge_buf_[static_cast<size_t>(i)].idx;
                        if (qp.out_topk_scores) qp.out_topk_scores[i] = merge_buf_[static_cast<size_t>(i)].score;
                    }
                }
            }
            if (qp.out_count) *qp.out_count = out_n;
            done_gen_.store(qgen, std::memory_order_seq_cst);
        }
    }

    void worker_loop(size_t wid, bool is_ccd0) noexcept {
        uint64_t last_q = 0;
        uint64_t last_p = 0;
        size_t idle_spins = 0;

        while (!stop_.load(std::memory_order_acquire)) {
            const uint64_t cur_q = query_gen_.load(std::memory_order_seq_cst);
            if (cur_q != last_q) {
                last_q = cur_q;
                idle_spins = 0;
                execute_query(wid, cur_q);
                continue;
            }

            if (is_ccd0 && !prefetch_abort_.load(std::memory_order_acquire)) {
                const uint64_t cur_p = prefetch_gen_.load(std::memory_order_acquire);
                if (cur_p != last_p) {
                    active_prefetch_readers_.fetch_add(1, std::memory_order_seq_cst);
                    // Re-check abort/gen after registering as a reader (strict seq_cst Dekker handshake).
                    if (!prefetch_abort_.load(std::memory_order_seq_cst) &&
                        !stop_.load(std::memory_order_acquire) &&
                        prefetch_gen_.load(std::memory_order_acquire) == cur_p) {
                        last_p = cur_p;
                        idle_spins = 0;
                        execute_prefetch(cur_q);
                    }
                    active_prefetch_readers_.fetch_sub(1, std::memory_order_release);
                    continue;
                }
            }

            if (idle_spins < idle_spin_iters_) {
                ++idle_spins;
                detail::cpu_pause_hint();
                continue;
            }

            std::unique_lock<std::mutex> lk(wait_mtx_);
            num_parked_.fetch_add(1, std::memory_order_seq_cst);
            wait_cv_.wait(lk, [&]() {
                return stop_.load(std::memory_order_acquire) ||
                       query_gen_.load(std::memory_order_acquire) != last_q ||
                       (is_ccd0 && !prefetch_abort_.load(std::memory_order_acquire) &&
                        prefetch_gen_.load(std::memory_order_acquire) != last_p);
            });
            num_parked_.fetch_sub(1, std::memory_order_relaxed);
            idle_spins = 0;
        }
    }

    int              max_workers_ = kDefaultDualCcdWorkers;
    bool             pin_threads_ = true;
    size_t           idle_spin_iters_ = kDefaultIdleSpinIters;
    DualCcdPartition partition_{};

    std::vector<std::thread>                                           workers_;
    std::vector<std::vector<TopKEntry>>                                worker_heaps_;
    std::vector<std::array<std::vector<TopKEntry>, kMaxMicroBatchG>>   worker_batch_heaps_;
    std::vector<TopKEntry>                                             merge_buf_;
    std::vector<int32_t>                                               active_block_list_;
    std::vector<uint64_t>                                              active_block_bits_;
    std::vector<int32_t>                                               prefetch_block_list_;
    std::vector<float>                                                 batch_blk_top1_score_;
    std::vector<int32_t>                                               batch_blk_top1_idx_;
    std::vector<float>                                                 batch_blk_top2_score_;
    std::vector<float>                                                 batch_blk_norm_max_;
    std::mutex                                                         submit_mtx_;

    PrefetchPayload prefetch_payload_{};
    QueryPayload    query_payload_{};

    // Cache-line-isolated lock-free mailbox atomics (zero false sharing across CCD0/CCD1).
    alignas(64) std::atomic<bool>     started_{false};
    alignas(64) std::atomic<bool>     stop_{false};
    alignas(64) std::atomic<uint64_t> query_gen_{0};
    alignas(64) std::atomic<uint64_t> done_gen_{0};
    alignas(64) std::atomic<int32_t>  query_next_blk_{0};
    alignas(64) std::atomic<size_t>   workers_done_{0};
    alignas(64) std::atomic<uint64_t> prefetch_gen_{0};
    alignas(64) std::atomic<bool>     prefetch_abort_{false};
    alignas(64) std::atomic<uint32_t> active_prefetch_readers_{0};
    alignas(64) std::atomic<int32_t>  prefetch_next_idx_{0};
    alignas(64) std::atomic<int>      num_parked_{0};

    std::mutex              wait_mtx_;
    std::condition_variable wait_cv_;

    alignas(64) std::atomic<uint64_t> prefetch_rounds_{0};
    std::atomic<uint64_t>             prefetch_blocks_issued_{0};
    std::atomic<uint64_t>             prefetch_bytes_touched_{0};
    std::atomic<uint64_t>             prefetch_aborts_{0};
    std::atomic<uint64_t>             query_rounds_{0};
    std::atomic<uint64_t>             rows_scored_{0};
    std::atomic<uint64_t>             bytes_scored_{0};
};

} // namespace hf::nemochonk::dualccd_coindex
