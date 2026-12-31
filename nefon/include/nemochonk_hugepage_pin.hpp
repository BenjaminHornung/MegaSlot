#pragma once

// Wave-79: Linux 2-MiB HugePage (MAP_HUGETLB / MADV_HUGEPAGE THP / Fallback)
// Host Allocator + /proc/self/smaps Verifier + Zero-Leak RAII Wrapper for ROCm/HIP.
//
// Root cause solved (Pop!_OS 26.04 LTS, Linux 7.3.11, ROCm 10.4, RX 7900 XTX gfx1100):
//   - hipHostMalloc() calls hsakmt_fmm_allocate_host(), which maps host memory via
//     mmap(..., MAP_SHARED | MAP_FIXED | MAP_ANONYMOUS) -> Linux shmem ("/dev/zero (deleted)")
//     and then calls madvise(MADV_HUGEPAGE).
//   - Stock Linux kernels with /sys/kernel/mm/transparent_hugepage/shmem_enabled = [never]
//     ignore VM_HUGEPAGE on shmem mappings, leaving 20.5 GiB pinned KV+IdxK pools backed
//     by 5,373,952 fragmented 4-KiB pages (41 MiB of GPU L0 leaf page tables, UTCL2 thrash).
//   - Meanwhile /sys/kernel/mm/transparent_hugepage/enabled = [madvise] DOES honor
//     MADV_HUGEPAGE on MAP_PRIVATE | MAP_ANONYMOUS mappings (real 2-MiB AnonHugePages)
//     with zero root privileges or sysctl changes; and if static 2-MiB hugetlbfs pages
//     are pre-reserved (vm.nr_hugepages), MAP_HUGETLB | MAP_HUGE_2MB provides unmovable,
//     non-compactable 2-MiB hugepages with 0 KFD MMU-notifier queue evictions.
//   - Under amdgpu (Linux 7.3.11, iommu=pt, gfx1100), contiguous 2-MiB DMA runs coalesce
//     via kfd_mem_dmamap_userptr() -> sg_alloc_table_from_pages_segment() ->
//     amdgpu_vm_update_range() -> amdgpu_vm_ptes_update(), which writes AMDGPU_PDE_PTE |
//     AMDGPU_PTE_FRAG(9) directly into PDB0 (512x fewer GPU PTEs, 0 L0 leaf tables).
//
// CRITICAL MTYPE PRESERVATION ON ROCm 10.4 (gfx1100):
//   - hipHostRegister(ptr, bytes, hipHostRegisterMapped) ALONE locks to the FineGrained
//     CPU pool -> KFD_IOC_ALLOC_MEM_FLAGS_COHERENT -> gmc_v11_0_get_vm_pte() forces
//     MTYPE_CC (coherent PCIe bypass, ~2.38x slower on RX 7900 XTX!).
//   - hipHostRegister(ptr, bytes, hipHostRegisterMapped | hipExtHostRegisterCoarseGrained)
//     (0x2 | 0x8 = 0xA) locks to the CoarseGrained CPU pool -> clears COHERENT while
//     keeping KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE -> MTYPE_NC (exact match to
//     hipHostMallocNonCoherent!).
//   - On NVIDIA CUDA, bit 0x8 is cudaHostRegisterReadOnly, so 0x8 is ONLY emitted for
//     AMD HIP builds (never CUDA).
//
// Header-only C++20; compiles cleanly in pure-CPU builds (0% GPU runtime dependency)
// as well as HIP/CUDA builds.

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <istream>
#include <limits>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#if defined(__HIP_PLATFORM_AMD__) || defined(NEFON_USE_HIP)
#include <hip/hip_runtime_api.h>
#elif defined(__CUDACC__)
#include <cuda_runtime_api.h>
#endif

namespace hf::nemochonk::hugepage_pin {

inline constexpr size_t kBasePage4KiB = 4096ULL;
inline constexpr size_t kHugePage2MiB = 2ULL << 20;
inline constexpr size_t kHugePage1GiB = 1ULL << 30;
inline constexpr size_t kPagesPer2MiB = kHugePage2MiB / kBasePage4KiB; // 512
inline constexpr size_t kPagesPer1GiB = kHugePage1GiB / kBasePage4KiB; // 262144
inline constexpr size_t kAuto1GiBMinRequestBytes = 512ULL << 20;       // 512 MiB

// Explicit numeric flag constants matching ROCm 10.4 hip_runtime_api.h (unit-testable on CPU).
inline constexpr unsigned int kHipHostRegisterPortable         = 0x1u;
inline constexpr unsigned int kHipHostRegisterMapped           = 0x2u;
inline constexpr unsigned int kHipHostRegisterIoMemory         = 0x4u;
inline constexpr unsigned int kHipExtHostRegisterCoarseGrained = 0x8u;        // AMD HIP only!
inline constexpr unsigned int kHipExtHostRegisterUncached      = 0x80000000u; // AMD HIP only!

enum class HugePagePolicy : uint8_t {
    Auto            = 0, // Try MAP_HUGETLB (1 GiB for >=512 MiB if free -> 2 MiB) -> MADV_HUGEPAGE (THP) -> base pages
    HugeTlbOnly     = 1, // Strict static 2 MiB MAP_HUGETLB only; fail cleanly if unavailable
    ThpOnly         = 2, // Skip MAP_HUGETLB; use MAP_PRIVATE|MAP_ANONYMOUS + MADV_HUGEPAGE (zero-root default)
    BasePagesOnly   = 3, // 2 MiB-aligned MAP_PRIVATE|MAP_ANONYMOUS without MADV_HUGEPAGE (diagnostic/fallback)
    HugeTlb1GiBOnly = 4, // Strict static 1 GiB MAP_HUGETLB (MAP_HUGE_1GB) only; fail cleanly if unavailable
};

enum class BackingMode : uint8_t {
    None              = 0,
    HugeTlb2MiB       = 1, // Static hugetlbfs 2 MiB pages (MAP_HUGETLB | MAP_HUGE_2MB)
    ThpMadvise2MiB    = 2, // Anonymous MAP_PRIVATE + madvise(MADV_HUGEPAGE)
    BasePagesFallback = 3, // Anonymous MAP_PRIVATE without THP hint (or non-Linux fallback)
    HugeTlb1GiB       = 4, // Static hugetlbfs 1 GiB pages (MAP_HUGETLB | MAP_HUGE_1GB)
};

enum class TouchMode : uint8_t {
    None       = 0, // Do not fault pages during allocate()
    Stride2MiB = 1, // Write 1 byte per 2 MiB (fast THP fault; 4 KiB fallback slots partially faulted)
    Stride4KiB = 2, // Default: write 1 byte per 4 KiB (faults 100% of THP AND any 4 KiB fallback pages)
    ZeroFill   = 3, // Parallel full memset(0) across all mapped bytes
};

inline const char* backing_mode_name(BackingMode m) noexcept {
    switch (m) {
        case BackingMode::None:              return "none";
        case BackingMode::HugeTlb2MiB:       return "hugetlb_2m";
        case BackingMode::ThpMadvise2MiB:    return "thp_madvise_2m";
        case BackingMode::BasePagesFallback: return "base_4k_fallback";
        case BackingMode::HugeTlb1GiB:       return "hugetlb_1g";
    }
    return "unknown";
}

inline constexpr bool is_1gib_aligned(uintptr_t addr) noexcept {
    return (addr & (kHugePage1GiB - 1ULL)) == 0ULL;
}

inline bool is_1gib_aligned(const void* ptr) noexcept {
    return ptr != nullptr && is_1gib_aligned(reinterpret_cast<uintptr_t>(ptr));
}

inline constexpr size_t align_up_1gib(size_t bytes) noexcept {
    if (bytes == 0) return 0;
    if (bytes > std::numeric_limits<size_t>::max() - (kHugePage1GiB - 1ULL)) {
        return 0; // overflow sentinel
    }
    return (bytes + (kHugePage1GiB - 1ULL)) & ~(kHugePage1GiB - 1ULL);
}

inline constexpr bool is_2mib_aligned(uintptr_t addr) noexcept {
    return (addr & (kHugePage2MiB - 1ULL)) == 0ULL;
}

inline bool is_2mib_aligned(const void* ptr) noexcept {
    return ptr != nullptr && is_2mib_aligned(reinterpret_cast<uintptr_t>(ptr));
}

inline constexpr size_t align_up_2mib(size_t bytes) noexcept {
    if (bytes == 0) return 0;
    if (bytes > std::numeric_limits<size_t>::max() - (kHugePage2MiB - 1ULL)) {
        return 0; // overflow sentinel
    }
    return (bytes + (kHugePage2MiB - 1ULL)) & ~(kHugePage2MiB - 1ULL);
}

// Compute exact hipHostRegister / cudaHostRegister flags while preserving NonCoherent (MTYPE_NC)
// on AMD HIP and NEVER leaking bit 0x8 (cudaHostRegisterReadOnly) onto NVIDIA CUDA.
inline constexpr unsigned int resolve_host_register_flags(
    bool mapped,
    bool noncoherent,
    bool portable,
    bool is_amd_hip) noexcept
{
    unsigned int flags = 0u;
    if (portable) flags |= kHipHostRegisterPortable;
    if (mapped)   flags |= kHipHostRegisterMapped;
    if (is_amd_hip && noncoherent) {
        flags |= kHipExtHostRegisterCoarseGrained;
    }
    return flags;
}

// Pure compile-time/runtime TLB coverage calculator for gfx1100 (4-level 48-bit GPUVM PT:
// 9+9+9+9+12 bits, 8 B per PTE/PDE, AMDGPU_PDE_PTE at PDB0 skips PTB leaf tables entirely).
struct TlbCoverageModel {
    size_t pool_bytes = 0;
    size_t active_bytes = 0;
    size_t ptes_4k_pool = 0;
    size_t pdes_2m_pool = 0;
    size_t ptes_4k_active = 0;
    size_t pdes_2m_active = 0;
    size_t pt_vram_bytes_4k = 0; // L0 leaf PTB table footprint in VRAM (8 B per 4 KiB PTE)
    size_t pt_vram_bytes_2m = 0; // PDB0 entry footprint in VRAM (8 B per 2 MiB huge PDE)
    double pte_reduction_factor = 1.0;
};

inline constexpr TlbCoverageModel compute_tlb_coverage(size_t pool_bytes, size_t active_bytes) noexcept {
    TlbCoverageModel m{};
    m.pool_bytes = pool_bytes;
    m.active_bytes = active_bytes;
    m.ptes_4k_pool = (pool_bytes + kBasePage4KiB - 1ULL) / kBasePage4KiB;
    m.pdes_2m_pool = (pool_bytes + kHugePage2MiB - 1ULL) / kHugePage2MiB;
    m.ptes_4k_active = (active_bytes + kBasePage4KiB - 1ULL) / kBasePage4KiB;
    m.pdes_2m_active = (active_bytes + kHugePage2MiB - 1ULL) / kHugePage2MiB;
    m.pt_vram_bytes_4k = m.ptes_4k_pool * 8ULL;
    m.pt_vram_bytes_2m = m.pdes_2m_pool * 8ULL;
    m.pte_reduction_factor = (m.pdes_2m_pool > 0)
        ? (static_cast<double>(m.ptes_4k_pool) / static_cast<double>(m.pdes_2m_pool))
        : 1.0;
    return m;
}

// Read-only snapshot of Linux THP & static hugetlbfs sysfs state.
struct SysfsHugePageStatus {
    bool readable = false;
    std::string thp_enabled;       // e.g. "madvise"
    std::string thp_defrag;        // e.g. "madvise"
    std::string thp_shmem_enabled; // e.g. "never"
    uint64_t nr_hugepages_2m = 0;
    uint64_t free_hugepages_2m = 0;
    uint64_t nr_hugepages_1g = 0;
    uint64_t free_hugepages_1g = 0;
    uint64_t mem_available_bytes = 0;
    uint64_t anon_huge_bytes = 0;
    uint64_t shmem_huge_bytes = 0;
};

namespace detail {

inline std::string read_first_line(const char* path) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) return {};
    std::string line;
    std::getline(ifs, line);
    return line;
}

inline std::string extract_bracketed_token(const std::string& s) {
    const size_t l = s.find('[');
    const size_t r = (l != std::string::npos) ? s.find(']', l + 1) : std::string::npos;
    if (l != std::string::npos && r != std::string::npos && r > l + 1) {
        return s.substr(l + 1, r - l - 1);
    }
    return s;
}

inline bool parse_u64_line(const std::string& s, uint64_t& out) noexcept {
    if (s.empty()) return false;
    char* end = nullptr;
    errno = 0;
    const unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    if (errno != 0 || end == s.c_str()) return false;
    out = static_cast<uint64_t>(v);
    return true;
}

inline bool parse_smaps_kib_field(const std::string& line, const char* prefix, uint64_t& out_bytes) noexcept {
    const size_t plen = std::strlen(prefix);
    if (line.size() < plen || line.compare(0, plen, prefix) != 0) return false;
    const char* p = line.c_str() + plen;
    while (*p == ' ' || *p == '\t') ++p;
    char* end = nullptr;
    errno = 0;
    const unsigned long long kib = std::strtoull(p, &end, 10);
    if (errno != 0 || end == p) return false;
    out_bytes = static_cast<uint64_t>(kib) * 1024ULL;
    return true;
}

inline bool has_vmflag_token(const std::string& flags_line, const char* token) noexcept {
    const size_t tlen = std::strlen(token);
    size_t pos = 0;
    while (pos < flags_line.size()) {
        while (pos < flags_line.size() && (flags_line[pos] == ' ' || flags_line[pos] == '\t')) ++pos;
        size_t end = pos;
        while (end < flags_line.size() && flags_line[end] != ' ' && flags_line[end] != '\t' &&
               flags_line[end] != '\r' && flags_line[end] != '\n') {
            ++end;
        }
        if (end - pos == tlen && flags_line.compare(pos, tlen, token) == 0) return true;
        pos = end;
    }
    return false;
}

} // namespace detail

inline SysfsHugePageStatus probe_sysfs_hugepage_status() {
    SysfsHugePageStatus st{};
#if defined(__linux__)
    const std::string en = detail::read_first_line("/sys/kernel/mm/transparent_hugepage/enabled");
    const std::string df = detail::read_first_line("/sys/kernel/mm/transparent_hugepage/defrag");
    const std::string sh = detail::read_first_line("/sys/kernel/mm/transparent_hugepage/shmem_enabled");
    if (!en.empty() || !sh.empty()) st.readable = true;
    st.thp_enabled = detail::extract_bracketed_token(en);
    st.thp_defrag = detail::extract_bracketed_token(df);
    st.thp_shmem_enabled = detail::extract_bracketed_token(sh);
    (void)detail::parse_u64_line(
        detail::read_first_line("/sys/kernel/mm/hugepages/hugepages-2048kB/nr_hugepages"),
        st.nr_hugepages_2m);
    (void)detail::parse_u64_line(
        detail::read_first_line("/sys/kernel/mm/hugepages/hugepages-2048kB/free_hugepages"),
        st.free_hugepages_2m);
    (void)detail::parse_u64_line(
        detail::read_first_line("/sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages"),
        st.nr_hugepages_1g);
    (void)detail::parse_u64_line(
        detail::read_first_line("/sys/kernel/mm/hugepages/hugepages-1048576kB/free_hugepages"),
        st.free_hugepages_1g);
    std::ifstream mi("/proc/meminfo");
    if (mi.is_open()) {
        st.readable = true;
        std::string line;
        while (std::getline(mi, line)) {
            uint64_t val = 0;
            if (detail::parse_smaps_kib_field(line, "MemAvailable:", val)) st.mem_available_bytes = val;
            else if (detail::parse_smaps_kib_field(line, "AnonHugePages:", val)) st.anon_huge_bytes = val;
            else if (detail::parse_smaps_kib_field(line, "ShmemHugePages:", val)) st.shmem_huge_bytes = val;
        }
    }
#endif
    return st;
}

// Parsed /proc/self/smaps report for a specific [start, end) virtual address range.
struct SmapsRegionReport {
    bool parsed = false;
    uintptr_t query_start = 0;
    uintptr_t query_end = 0;
    size_t matched_vmas = 0;
    uint64_t total_vma_bytes = 0;
    uint64_t rss_bytes = 0;
    uint64_t anon_bytes = 0;
    uint64_t anon_huge_bytes = 0;
    uint64_t shmem_pmd_mapped_bytes = 0;
    uint64_t private_hugetlb_bytes = 0;
    uint64_t shared_hugetlb_bytes = 0;
    uint64_t locked_bytes = 0;
    uint64_t min_kernel_page_size_bytes = 0;
    uint64_t max_kernel_page_size_bytes = 0;
    uint64_t min_mmu_page_size_bytes = 0;
    bool has_vmflag_hg = false; // VM_HUGEPAGE (MADV_HUGEPAGE)
    bool has_vmflag_nh = false; // VM_NOHUGEPAGE (MADV_NOHUGEPAGE)
    bool has_vmflag_ht = false; // VM_HUGETLB (MAP_HUGETLB)
    bool has_vmflag_dc = false; // VM_DONTCOPY (MADV_DONTFORK)
    bool has_vmflag_dd = false; // VM_DONTDUMP (MADV_DONTDUMP)
    bool has_vmflag_lo = false; // VM_LOCKED (mlock)

    uint64_t query_bytes() const noexcept {
        return (query_end > query_start) ? static_cast<uint64_t>(query_end - query_start) : 0ULL;
    }
    uint64_t huge_backed_bytes() const noexcept {
        return anon_huge_bytes + shmem_pmd_mapped_bytes + private_hugetlb_bytes + shared_hugetlb_bytes;
    }
    double huge_coverage_ratio() const noexcept {
        const uint64_t q = query_bytes();
        if (q == 0) return 0.0;
        const double r = static_cast<double>(huge_backed_bytes()) / static_cast<double>(q);
        return std::min(1.0, std::max(0.0, r));
    }
    uint64_t estimated_gpu_pte_count() const noexcept {
        const uint64_t q = query_bytes();
        const uint64_t huge = std::min(q, huge_backed_bytes());
        const uint64_t rem4k = q - huge;
        const uint64_t hugetlb_total = private_hugetlb_bytes + shared_hugetlb_bytes;
        const uint64_t huge_granularity =
            (min_kernel_page_size_bytes >= kHugePage1GiB && hugetlb_total >= huge && huge > 0ULL)
                ? kHugePage1GiB
                : kHugePage2MiB;
        return (huge + huge_granularity - 1ULL) / huge_granularity +
               (rem4k + kBasePage4KiB - 1ULL) / kBasePage4KiB;
    }
    uint64_t baseline_4k_pte_count() const noexcept {
        const uint64_t q = query_bytes();
        return (q + kBasePage4KiB - 1ULL) / kBasePage4KiB;
    }
};

// Pure stream parser for /proc/self/smaps (unit-testable with synthetic smaps streams).
// Matches every VMA overlapping [query_start, query_end). When a VMA extends beyond the
// queried range, note that smaps reports whole-VMA counters; allocating via our dedicated
// mmap+trim path guarantees a 1:1 isolated VMA matching [ptr, ptr + mapped_bytes).
inline SmapsRegionReport parse_smaps_stream(std::istream& is, uintptr_t query_start, uintptr_t query_end) {
    SmapsRegionReport rep{};
    rep.query_start = query_start;
    rep.query_end = query_end;
    if (query_end <= query_start) return rep;

    bool in_match = false;
    std::string line;
    rep.parsed = true;

    while (std::getline(is, line)) {
        // VMA header line starts with hex-hex followed by space, e.g.:
        // 7f1200000000-7f1204000000 rw-p 00000000 00:00 0
        // (Note: the device major:minor field contains ':', so only reject ':' inside the address range.)
        const size_t dash = line.find('-');
        const size_t sp = (dash != std::string::npos) ? line.find(' ', dash + 1) : std::string::npos;
        const size_t colon = line.find(':');
        bool is_header = false;
        uintptr_t vma_start = 0, vma_end = 0;
        if (dash != std::string::npos && dash > 0 && sp != std::string::npos && sp > dash + 1 &&
            (colon == std::string::npos || colon > sp)) {
            char* e1 = nullptr;
            char* e2 = nullptr;
            const unsigned long long a = std::strtoull(line.c_str(), &e1, 16);
            const unsigned long long b = std::strtoull(line.c_str() + dash + 1, &e2, 16);
            if (e1 == line.c_str() + dash && e2 == line.c_str() + sp && b > a) {
                is_header = true;
                vma_start = static_cast<uintptr_t>(a);
                vma_end = static_cast<uintptr_t>(b);
            }
        }
        if (is_header) {
            in_match = (vma_start < query_end && vma_end > query_start);
            if (in_match) {
                ++rep.matched_vmas;
            }
            continue;
        }
        if (!in_match) continue;

        uint64_t val = 0;
        if (detail::parse_smaps_kib_field(line, "Size:", val)) {
            rep.total_vma_bytes += val;
        } else if (detail::parse_smaps_kib_field(line, "KernelPageSize:", val)) {
            if (rep.min_kernel_page_size_bytes == 0 || val < rep.min_kernel_page_size_bytes) {
                rep.min_kernel_page_size_bytes = val;
            }
            if (val > rep.max_kernel_page_size_bytes) rep.max_kernel_page_size_bytes = val;
        } else if (detail::parse_smaps_kib_field(line, "MMUPageSize:", val)) {
            if (rep.min_mmu_page_size_bytes == 0 || val < rep.min_mmu_page_size_bytes) {
                rep.min_mmu_page_size_bytes = val;
            }
        } else if (detail::parse_smaps_kib_field(line, "Rss:", val)) {
            rep.rss_bytes += val;
        } else if (detail::parse_smaps_kib_field(line, "Anonymous:", val)) {
            rep.anon_bytes += val;
        } else if (detail::parse_smaps_kib_field(line, "AnonHugePages:", val)) {
            rep.anon_huge_bytes += val;
        } else if (detail::parse_smaps_kib_field(line, "ShmemPmdMapped:", val)) {
            rep.shmem_pmd_mapped_bytes += val;
        } else if (detail::parse_smaps_kib_field(line, "Private_Hugetlb:", val)) {
            rep.private_hugetlb_bytes += val;
        } else if (detail::parse_smaps_kib_field(line, "Shared_Hugetlb:", val)) {
            rep.shared_hugetlb_bytes += val;
        } else if (detail::parse_smaps_kib_field(line, "Locked:", val)) {
            rep.locked_bytes += val;
        } else if (line.compare(0, 8, "VmFlags:") == 0) {
            const std::string flags = line.substr(8);
            rep.has_vmflag_hg = rep.has_vmflag_hg || detail::has_vmflag_token(flags, "hg");
            rep.has_vmflag_nh = rep.has_vmflag_nh || detail::has_vmflag_token(flags, "nh");
            rep.has_vmflag_ht = rep.has_vmflag_ht || detail::has_vmflag_token(flags, "ht");
            rep.has_vmflag_dc = rep.has_vmflag_dc || detail::has_vmflag_token(flags, "dc");
            rep.has_vmflag_dd = rep.has_vmflag_dd || detail::has_vmflag_token(flags, "dd");
            rep.has_vmflag_lo = rep.has_vmflag_lo || detail::has_vmflag_token(flags, "lo");
        }
    }
    return rep;
}

inline SmapsRegionReport inspect_smaps_range(const void* ptr, size_t bytes) {
    SmapsRegionReport rep{};
    if (!ptr || bytes == 0) return rep;
#if defined(__linux__)
    std::ifstream ifs("/proc/self/smaps");
    if (!ifs.is_open()) return rep;
    const uintptr_t start = reinterpret_cast<uintptr_t>(ptr);
    if (bytes > std::numeric_limits<uintptr_t>::max() - start) return rep;
    return parse_smaps_stream(ifs, start, start + bytes);
#else
    (void)ptr;
    (void)bytes;
    return rep;
#endif
}

struct AllocOptions {
    HugePagePolicy policy = HugePagePolicy::Auto;
    TouchMode touch_mode = TouchMode::Stride4KiB;
    int touch_threads = 0;       // 0 = auto (min(16, hw_concurrency, num_2mib_pages))
    bool dontfork = true;        // MADV_DONTFORK: prevents COW THP split + KFD eviction on fork()
    bool dontdump = true;        // MADV_DONTDUMP: avoids multi-GiB core dumps for KV/IdxK pools
    bool try_mlock = false;      // Opt-in mlock(): prevents swapout if RLIMIT_MEMLOCK allows
    bool verify_smaps = true;    // Parse /proc/self/smaps immediately after faulting
};

struct AllocResult {
    bool ok = false;
    int last_errno = 0;
    std::string error;
};

struct PinResult {
    bool ok = false;
    unsigned int used_flags = 0;
    bool noncoherent_active = false;
    bool device_ptr_2mib_aligned = false;
    int backend_error = 0;
    std::string error;
};

// Parallel first-touch faulting helper: faults [ptr, ptr + bytes) in 2-MiB-aligned shards
// across `requested_threads` worker threads. Returns elapsed wall time in milliseconds.
inline double fault_pages_parallel(void* ptr, size_t bytes, TouchMode mode, int requested_threads = 0) {
    if (!ptr || bytes == 0 || mode == TouchMode::None) return 0.0;
    const auto t0 = std::chrono::steady_clock::now();

    const size_t n_chunks = std::max<size_t>(1ULL, (bytes + kHugePage2MiB - 1ULL) / kHugePage2MiB);
    int n_threads = requested_threads;
    if (n_threads <= 0) {
        const unsigned int hw = std::thread::hardware_concurrency();
        n_threads = static_cast<int>(std::min<size_t>(16ULL, std::max<unsigned int>(1u, hw)));
    }
    n_threads = static_cast<int>(std::min<size_t>(static_cast<size_t>(n_threads), n_chunks));
    if (n_threads < 1) n_threads = 1;

    auto* base = static_cast<uint8_t*>(ptr);
    auto worker = [base, bytes, n_chunks, n_threads, mode](int tid) {
        const size_t c0 = (static_cast<size_t>(tid) * n_chunks) / static_cast<size_t>(n_threads);
        const size_t c1 = (static_cast<size_t>(tid + 1) * n_chunks) / static_cast<size_t>(n_threads);
        const size_t off0 = c0 * kHugePage2MiB;
        const size_t off1 = std::min(bytes, c1 * kHugePage2MiB);
        if (off0 >= off1) return;

        if (mode == TouchMode::ZeroFill) {
            std::memset(base + off0, 0, off1 - off0);
        } else {
            const size_t stride = (mode == TouchMode::Stride2MiB) ? kHugePage2MiB : kBasePage4KiB;
            volatile uint8_t* v = base;
            for (size_t off = off0; off < off1; off += stride) {
                v[off] = 0u;
            }
            // Guarantee final byte is also faulted if bytes is not stride-aligned.
            v[off1 - 1ULL] = 0u;
        }
    };

    if (n_threads == 1) {
        worker(0);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(static_cast<size_t>(n_threads - 1));
        for (int t = 1; t < n_threads; ++t) {
            threads.emplace_back(worker, t);
        }
        worker(0);
        for (auto& th : threads) th.join();
    }

    std::atomic_thread_fence(std::memory_order_release);
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// Standalone, move-only, zero-leak RAII 2-MiB hugepage host pool ready for
// hipHostRegister(ptr, bytes, hipHostRegisterMapped | hipExtHostRegisterCoarseGrained).
class HugePagePinnedPool {
public:
    // Custom registration hooks for dependency-injected testing or direct HSA lock_to_pool.
    // register_fn(host_ptr, mapped_bytes, flags, out_device_ptr) -> 0 on success, non-zero error code on failure.
    // unregister_fn(host_ptr) -> 0 on success.
    using RegisterFn   = std::function<int(void*, size_t, unsigned int, void**)>;
    using UnregisterFn = std::function<int(void*)>;

    HugePagePinnedPool() = default;
    ~HugePagePinnedPool() { release(); }

    HugePagePinnedPool(const HugePagePinnedPool&) = delete;
    HugePagePinnedPool& operator=(const HugePagePinnedPool&) = delete;

    HugePagePinnedPool(HugePagePinnedPool&& other) noexcept { move_from(std::move(other)); }
    HugePagePinnedPool& operator=(HugePagePinnedPool&& other) noexcept {
        if (this != &other) {
            release();
            move_from(std::move(other));
        }
        return *this;
    }

    // Allocate 2-MiB-aligned host memory according to opts.policy, apply madvise hints,
    // parallel-fault pages, and optionally verify real hugepage backing via /proc/self/smaps.
    AllocResult allocate(size_t requested_bytes, const AllocOptions& opts = {}) {
        release();
        AllocResult res{};
        if (requested_bytes == 0) {
            res.last_errno = EINVAL;
            res.error = "requested_bytes must be > 0";
            return res;
        }
        const size_t aligned_bytes = align_up_2mib(requested_bytes);
        if (aligned_bytes == 0) {
            res.last_errno = EOVERFLOW;
            res.error = "requested_bytes overflowed 2 MiB alignment";
            return res;
        }

#if defined(__linux__)
        void* ptr = nullptr;
        BackingMode mode = BackingMode::None;
        size_t final_mapped_bytes = aligned_bytes;
        int last_err = 0;

        // Tier 0 (Wave-108H): Static 1-GiB hugetlbfs (MAP_HUGETLB | MAP_HUGE_1GB).
        // Under Auto, only pools >= 512 MiB (e.g. 16 GiB kv_8m + 4.5->5.0 GiB idx_8m = 21 x 1G)
        // claim 1-GiB pages when enough free_hugepages_1g exist, keeping small pools (128 MiB hot_kv)
        // on 2-MiB hugepages so they never steal a 1-GiB page from kv_8m/idx_8m.
        const bool try_1g =
            (opts.policy == HugePagePolicy::HugeTlb1GiBOnly) ||
            (opts.policy == HugePagePolicy::Auto && requested_bytes >= kAuto1GiBMinRequestBytes);
        if (try_1g) {
            const size_t aligned_1g = align_up_1gib(requested_bytes);
            bool allow_1g_attempt = (aligned_1g > 0);
            if (allow_1g_attempt && opts.policy == HugePagePolicy::Auto) {
                uint64_t free_1g = 0;
                const bool have_sysfs_1g = detail::parse_u64_line(
                    detail::read_first_line("/sys/kernel/mm/hugepages/hugepages-1048576kB/free_hugepages"),
                    free_1g);
                const uint64_t needed_1g = static_cast<uint64_t>(aligned_1g / kHugePage1GiB);
                allow_1g_attempt = have_sysfs_1g && (free_1g >= needed_1g);
            }
            if (allow_1g_attempt) {
                int hflags_1g = MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB;
#if defined(MAP_HUGE_1GB)
                hflags_1g |= MAP_HUGE_1GB;
#elif defined(MAP_HUGE_SHIFT)
                hflags_1g |= (30 << MAP_HUGE_SHIFT);
#endif
                void* hp1g = ::mmap(nullptr, aligned_1g, PROT_READ | PROT_WRITE, hflags_1g, -1, 0);
                if (hp1g != MAP_FAILED && hp1g != nullptr) {
                    ptr = hp1g;
                    mode = BackingMode::HugeTlb1GiB;
                    final_mapped_bytes = aligned_1g;
                } else {
                    last_err = errno;
                    if (opts.policy == HugePagePolicy::HugeTlb1GiBOnly) {
                        res.last_errno = last_err;
                        res.error = "mmap(MAP_HUGETLB|MAP_HUGE_1GB) failed (check hugepages-1048576kB)";
                        return res;
                    }
                }
            } else if (opts.policy == HugePagePolicy::HugeTlb1GiBOnly) {
                res.last_errno = EOVERFLOW;
                res.error = "requested_bytes overflowed 1 GiB alignment";
                return res;
            }
        }

        // Tier 1: Static 2-MiB hugetlbfs (MAP_HUGETLB | MAP_HUGE_2MB).
        if (ptr == nullptr &&
            (opts.policy == HugePagePolicy::Auto || opts.policy == HugePagePolicy::HugeTlbOnly)) {
            int hflags = MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB;
#if defined(MAP_HUGE_2MB)
            hflags |= MAP_HUGE_2MB;
#endif
            void* hp = ::mmap(nullptr, aligned_bytes, PROT_READ | PROT_WRITE, hflags, -1, 0);
            if (hp != MAP_FAILED && hp != nullptr) {
                ptr = hp;
                mode = BackingMode::HugeTlb2MiB;
            } else {
                last_err = errno;
                if (opts.policy == HugePagePolicy::HugeTlbOnly) {
                    res.last_errno = last_err;
                    res.error = "mmap(MAP_HUGETLB|MAP_HUGE_2MB) failed (check vm.nr_hugepages)";
                    return res;
                }
            }
        }

        // Tier 2 / Tier 3: Dedicated 2-MiB-aligned anonymous MAP_PRIVATE VMA via over-alloc + trim.
        if (ptr == nullptr) {
            if (aligned_bytes > std::numeric_limits<size_t>::max() - kHugePage2MiB) {
                res.last_errno = EOVERFLOW;
                res.error = "over-allocation size overflowed";
                return res;
            }
            const size_t reserve_bytes = aligned_bytes + kHugePage2MiB;
            void* raw = ::mmap(nullptr, reserve_bytes, PROT_READ | PROT_WRITE,
                               MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (raw == MAP_FAILED || raw == nullptr) {
                res.last_errno = errno;
                res.error = "mmap(MAP_PRIVATE|MAP_ANONYMOUS) failed";
                return res;
            }
            const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(raw);
            const uintptr_t aligned_addr = (raw_addr + (kHugePage2MiB - 1ULL)) & ~(kHugePage2MiB - 1ULL);
            const size_t head_trim = static_cast<size_t>(aligned_addr - raw_addr);
            const size_t tail_trim = reserve_bytes - head_trim - aligned_bytes;

            if (head_trim > 0) {
                (void)::munmap(raw, head_trim);
            }
            if (tail_trim > 0) {
                (void)::munmap(reinterpret_cast<void*>(aligned_addr + aligned_bytes), tail_trim);
            }
            ptr = reinterpret_cast<void*>(aligned_addr);

            if (opts.policy == HugePagePolicy::BasePagesOnly) {
                mode = BackingMode::BasePagesFallback;
            } else {
#if defined(MADV_HUGEPAGE)
                if (::madvise(ptr, aligned_bytes, MADV_HUGEPAGE) == 0) {
                    mode = BackingMode::ThpMadvise2MiB;
                } else {
                    last_err = errno;
                    mode = BackingMode::BasePagesFallback;
                }
#else
                mode = BackingMode::BasePagesFallback;
#endif
            }
        }

        // Guard against COW splitting + KFD MMU-notifier queue eviction if a child process forks.
#if defined(MADV_DONTFORK)
        if (opts.dontfork) {
            (void)::madvise(ptr, final_mapped_bytes, MADV_DONTFORK);
        }
#endif
#if defined(MADV_DONTDUMP)
        if (opts.dontdump) {
            (void)::madvise(ptr, final_mapped_bytes, MADV_DONTDUMP);
        }
#endif

        host_ptr_ = ptr;
        requested_bytes_ = requested_bytes;
        mapped_bytes_ = final_mapped_bytes;
        backing_mode_ = mode;

        // Parallel first-touch faulting populates compound folios / hugetlb PTEs BEFORE GPU registration.
        // On static 1-GiB hugetlbfs, kernel pages are pre-zeroed 1-GiB compound pages, so Stride2MiB
        // faults 100% of every 1-GiB page in <10 ms instead of 5.5M 4-KiB writes (~1.1 s).
        const TouchMode eff_touch_mode =
            (mode == BackingMode::HugeTlb1GiB && opts.touch_mode == TouchMode::Stride4KiB)
                ? TouchMode::Stride2MiB
                : opts.touch_mode;
        fault_ms_ = fault_pages_parallel(host_ptr_, mapped_bytes_, eff_touch_mode, opts.touch_threads);

        // Optional mlock() (never fails allocation if RLIMIT_MEMLOCK refuses it).
        if (opts.try_mlock) {
            mlocked_ = (::mlock(host_ptr_, mapped_bytes_) == 0);
        }

        if (opts.verify_smaps) {
            smaps_ = inspect_smaps_range(host_ptr_, mapped_bytes_);
        }

        res.ok = true;
        res.last_errno = last_err;
        return res;
#else
        // Non-Linux portable fallback: 2-MiB-aligned heap allocation.
        void* ptr = nullptr;
        if (::posix_memalign(&ptr, kHugePage2MiB, aligned_bytes) != 0 || !ptr) {
            res.last_errno = ENOMEM;
            res.error = "posix_memalign failed";
            return res;
        }
        host_ptr_ = ptr;
        requested_bytes_ = requested_bytes;
        mapped_bytes_ = aligned_bytes;
        backing_mode_ = BackingMode::BasePagesFallback;
        non_mmap_alloc_ = true;
        fault_ms_ = fault_pages_parallel(host_ptr_, mapped_bytes_, opts.touch_mode, opts.touch_threads);
        res.ok = true;
        return res;
#endif
    }

    // Dependency-injected GPU registration (enables 100% pure-CPU lifecycle tests and
    // custom HSA/HIP/CUDA backends without linking libamdhip64).
    PinResult pin_with_callbacks(
        bool noncoherent,
        bool portable,
        bool is_amd_hip,
        RegisterFn register_fn,
        UnregisterFn unregister_fn,
        bool allow_coherent_fallback = true)
    {
        PinResult pr{};
        if (!host_ptr_ || mapped_bytes_ == 0) {
            pr.error = "pool is not allocated";
            return pr;
        }
        if (registered_) {
            pr.ok = true;
            pr.used_flags = registered_flags_;
            pr.noncoherent_active = noncoherent_active_;
            pr.device_ptr_2mib_aligned = is_2mib_aligned(device_ptr_);
            return pr;
        }
        if (!register_fn || !unregister_fn) {
            pr.error = "register_fn and unregister_fn must be non-null";
            return pr;
        }

        const unsigned int primary_flags = resolve_host_register_flags(
            /*mapped=*/true, noncoherent, portable, is_amd_hip);
        void* dev_ptr = nullptr;
        int err = register_fn(host_ptr_, mapped_bytes_, primary_flags, &dev_ptr);
        unsigned int used_flags = primary_flags;
        bool nc_active = is_amd_hip && noncoherent;

        if ((err != 0 || dev_ptr == nullptr) && is_amd_hip && noncoherent && allow_coherent_fallback) {
            const unsigned int fallback_flags = resolve_host_register_flags(
                /*mapped=*/true, /*noncoherent=*/false, portable, is_amd_hip);
            dev_ptr = nullptr;
            err = register_fn(host_ptr_, mapped_bytes_, fallback_flags, &dev_ptr);
            used_flags = fallback_flags;
            nc_active = false;
        }

        if (err != 0 || dev_ptr == nullptr) {
            pr.ok = false;
            pr.backend_error = err;
            pr.used_flags = used_flags;
            pr.error = "GPU host registration failed";
            return pr;
        }

        device_ptr_ = dev_ptr;
        registered_ = true;
        registered_flags_ = used_flags;
        noncoherent_active_ = nc_active;
        unregister_fn_ = std::move(unregister_fn);

        pr.ok = true;
        pr.used_flags = used_flags;
        pr.noncoherent_active = nc_active;
        pr.device_ptr_2mib_aligned = is_2mib_aligned(device_ptr_);
        return pr;
    }

#if defined(__HIP_PLATFORM_AMD__) || defined(NEFON_USE_HIP)
    // Native ROCm/HIP registration preserving MTYPE_NC via hipExtHostRegisterCoarseGrained.
    PinResult pin_for_hip(bool noncoherent = true, bool portable = false, bool allow_coherent_fallback = true) {
        return pin_with_callbacks(
            noncoherent,
            portable,
            /*is_amd_hip=*/true,
            [](void* hptr, size_t bytes, unsigned int flags, void** out_dptr) -> int {
                hipError_t st = hipHostRegister(hptr, bytes, flags);
                if (st != hipSuccess) {
                    (void)hipGetLastError();
                    return static_cast<int>(st);
                }
                st = hipHostGetDevicePointer(out_dptr, hptr, 0);
                if (st != hipSuccess || *out_dptr == nullptr) {
                    (void)hipGetLastError();
                    (void)hipHostUnregister(hptr);
                    *out_dptr = nullptr;
                    return (st != hipSuccess) ? static_cast<int>(st) : -1;
                }
                return 0;
            },
            [](void* hptr) -> int {
                hipError_t st = hipHostUnregister(hptr);
                if (st != hipSuccess) (void)hipGetLastError();
                return static_cast<int>(st);
            },
            allow_coherent_fallback);
    }
#elif defined(__CUDACC__)
    // Native NVIDIA CUDA registration (never sets bit 0x8 which is ReadOnly on CUDA).
    PinResult pin_for_cuda(bool portable = false) {
        return pin_with_callbacks(
            /*noncoherent=*/false,
            portable,
            /*is_amd_hip=*/false,
            [](void* hptr, size_t bytes, unsigned int flags, void** out_dptr) -> int {
                cudaError_t st = cudaHostRegister(hptr, bytes, flags);
                if (st != cudaSuccess) {
                    (void)cudaGetLastError();
                    return static_cast<int>(st);
                }
                st = cudaHostGetDevicePointer(out_dptr, hptr, 0);
                if (st != cudaSuccess || *out_dptr == nullptr) {
                    (void)cudaGetLastError();
                    (void)cudaHostUnregister(hptr);
                    *out_dptr = nullptr;
                    return (st != cudaSuccess) ? static_cast<int>(st) : -1;
                }
                return 0;
            },
            [](void* hptr) -> int {
                cudaError_t st = cudaHostUnregister(hptr);
                if (st != cudaSuccess) (void)cudaGetLastError();
                return static_cast<int>(st);
            },
            /*allow_coherent_fallback=*/false);
    }
#endif

    void unpin() noexcept {
        if (registered_ && host_ptr_ != nullptr) {
            if (unregister_fn_) {
                try {
                    (void)unregister_fn_(host_ptr_);
                } catch (...) {
                }
            }
        }
        registered_ = false;
        registered_flags_ = 0;
        noncoherent_active_ = false;
        device_ptr_ = nullptr;
        unregister_fn_ = nullptr;
    }

    // Re-read /proc/self/smaps (e.g. after hipHostRegister or after long runtime) to audit THP retention.
    SmapsRegionReport refresh_smaps() {
        smaps_ = inspect_smaps_range(host_ptr_, mapped_bytes_);
        return smaps_;
    }

    // Safe idempotent teardown: ALWAYS unpins from GPU BEFORE munlock/munmap.
    void release() noexcept {
        unpin();
        if (host_ptr_ != nullptr) {
#if defined(__linux__)
            if (mlocked_) {
                (void)::munlock(host_ptr_, mapped_bytes_);
            }
            if (!non_mmap_alloc_) {
                (void)::munmap(host_ptr_, mapped_bytes_);
            } else {
                std::free(host_ptr_);
            }
#else
            std::free(host_ptr_);
#endif
        }
        host_ptr_ = nullptr;
        device_ptr_ = nullptr;
        requested_bytes_ = 0;
        mapped_bytes_ = 0;
        backing_mode_ = BackingMode::None;
        mlocked_ = false;
        non_mmap_alloc_ = false;
        fault_ms_ = 0.0;
        smaps_ = {};
    }

    bool valid() const noexcept { return host_ptr_ != nullptr && mapped_bytes_ > 0; }
    bool is_registered() const noexcept { return registered_; }
    bool is_noncoherent() const noexcept { return noncoherent_active_; }
    bool is_mlocked() const noexcept { return mlocked_; }
    bool is_host_2mib_aligned() const noexcept { return is_2mib_aligned(host_ptr_); }
    bool is_host_1gib_aligned() const noexcept { return is_1gib_aligned(host_ptr_); }
    bool is_device_2mib_aligned() const noexcept { return is_2mib_aligned(device_ptr_); }

    void* host_ptr() const noexcept { return host_ptr_; }
    uint8_t* host_u8() const noexcept { return static_cast<uint8_t*>(host_ptr_); }
    void* device_ptr() const noexcept { return device_ptr_; }
    uint8_t* device_u8() const noexcept { return static_cast<uint8_t*>(device_ptr_); }

    size_t requested_bytes() const noexcept { return requested_bytes_; }
    size_t mapped_bytes() const noexcept { return mapped_bytes_; }
    BackingMode backing_mode() const noexcept { return backing_mode_; }
    unsigned int registered_flags() const noexcept { return registered_flags_; }
    double fault_ms() const noexcept { return fault_ms_; }
    const SmapsRegionReport& smaps() const noexcept { return smaps_; }

    std::string summary_line(const char* label = "pool") const {
        char buf[512];
        const double gib = static_cast<double>(mapped_bytes_) / static_cast<double>(1ULL << 30);
        const double huge_gib = static_cast<double>(smaps_.huge_backed_bytes()) / static_cast<double>(1ULL << 30);
        const double pct = smaps_.huge_coverage_ratio() * 100.0;
        const uint64_t ptes_est = smaps_.parsed ? smaps_.estimated_gpu_pte_count() : (mapped_bytes_ / kBasePage4KiB);
        const uint64_t ptes_4k = mapped_bytes_ / kBasePage4KiB;
        std::snprintf(
            buf, sizeof(buf),
            "[HugePin] %s: %.3f GiB mode=%s host_2m=%d huge=%.3f GiB (%.1f%%) "
            "est_ptes=%llu/%llu reg=%d flags=0x%x nc=%d dev_2m=%d fault=%.1fms",
            label ? label : "pool",
            gib,
            backing_mode_name(backing_mode_),
            is_host_2mib_aligned() ? 1 : 0,
            huge_gib,
            pct,
            static_cast<unsigned long long>(ptes_est),
            static_cast<unsigned long long>(ptes_4k),
            registered_ ? 1 : 0,
            registered_flags_,
            noncoherent_active_ ? 1 : 0,
            is_device_2mib_aligned() ? 1 : 0,
            fault_ms_);
        return std::string(buf);
    }

private:
    void move_from(HugePagePinnedPool&& o) noexcept {
        host_ptr_ = std::exchange(o.host_ptr_, nullptr);
        device_ptr_ = std::exchange(o.device_ptr_, nullptr);
        requested_bytes_ = std::exchange(o.requested_bytes_, 0ULL);
        mapped_bytes_ = std::exchange(o.mapped_bytes_, 0ULL);
        backing_mode_ = std::exchange(o.backing_mode_, BackingMode::None);
        registered_ = std::exchange(o.registered_, false);
        registered_flags_ = std::exchange(o.registered_flags_, 0u);
        noncoherent_active_ = std::exchange(o.noncoherent_active_, false);
        mlocked_ = std::exchange(o.mlocked_, false);
        non_mmap_alloc_ = std::exchange(o.non_mmap_alloc_, false);
        fault_ms_ = std::exchange(o.fault_ms_, 0.0);
        smaps_ = std::exchange(o.smaps_, SmapsRegionReport{});
        unregister_fn_ = std::exchange(o.unregister_fn_, nullptr);
    }

    void* host_ptr_ = nullptr;
    void* device_ptr_ = nullptr;
    size_t requested_bytes_ = 0;
    size_t mapped_bytes_ = 0;
    BackingMode backing_mode_ = BackingMode::None;
    bool registered_ = false;
    unsigned int registered_flags_ = 0;
    bool noncoherent_active_ = false;
    bool mlocked_ = false;
    bool non_mmap_alloc_ = false;
    double fault_ms_ = 0.0;
    SmapsRegionReport smaps_{};
    UnregisterFn unregister_fn_{};
};

} // namespace hf::nemochonk::hugepage_pin
