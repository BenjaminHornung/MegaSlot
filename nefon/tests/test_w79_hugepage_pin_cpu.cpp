// Wave-79 pure-CPU unit & host-kernel verification test for nemochonk_hugepage_pin.hpp.
// 0% GPU execution: NEVER initializes HIP/CUDA or touches any live GPU server.
//
// Build & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -pthread -Iinclude tests/test_w79_hugepage_pin_cpu.cpp -o /tmp/test_w79_hugepage_pin_cpu && /tmp/test_w79_hugepage_pin_cpu

#include "nemochonk_hugepage_pin.hpp"

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#endif

using namespace hf::nemochonk::hugepage_pin;

namespace {

int g_checks = 0;
int g_fails = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

void test_math_and_flags() {
    // 2-MiB alignment & overflow guards
    check(align_up_2mib(0) == 0, "align_up_2mib(0) == 0");
    check(align_up_2mib(1) == kHugePage2MiB, "align_up_2mib(1) == 2 MiB");
    check(align_up_2mib(kHugePage2MiB) == kHugePage2MiB, "align_up_2mib(2 MiB) == 2 MiB");
    check(align_up_2mib(kHugePage2MiB + 1) == 2 * kHugePage2MiB, "align_up_2mib(2 MiB + 1) == 4 MiB");
    check(align_up_2mib(SIZE_MAX) == 0, "align_up_2mib(SIZE_MAX) overflow sentinel");
    check(is_2mib_aligned(uintptr_t(0x7e751ca00000ULL)), "0x7e751ca00000 is 2 MiB aligned");
    check(!is_2mib_aligned(uintptr_t(0x7e751ca01000ULL)), "0x7e751ca01000 is NOT 2 MiB aligned");

    // ROCm 10.4 hipHostRegister flag truth table (MTYPE_NC preservation vs CUDA ReadOnly safety)
    check(resolve_host_register_flags(true, true, false, true) ==
              (kHipHostRegisterMapped | kHipExtHostRegisterCoarseGrained),
          "AMD HIP noncoherent must set Mapped | CoarseGrained (0xA)");
    check(resolve_host_register_flags(true, false, false, true) == kHipHostRegisterMapped,
          "AMD HIP coherent must set Mapped only (0x2)");
    check(resolve_host_register_flags(true, true, true, true) ==
              (kHipHostRegisterPortable | kHipHostRegisterMapped | kHipExtHostRegisterCoarseGrained),
          "AMD HIP portable+noncoherent must set 0xB");
    check(resolve_host_register_flags(true, true, false, false) == kHipHostRegisterMapped,
          "NVIDIA CUDA must NEVER set bit 0x8 (ReadOnly) when noncoherent=true");

    // Exact 20.5 GiB (16.0 GiB KV + 4.5 GiB IdxK) TLB coverage math
    constexpr size_t kPoolBytes = (16ULL << 30) + (4608ULL << 20); // 20.5 GiB exact
    constexpr size_t kActiveIdxBytes = 8ULL * 335255ULL * 72ULL;    // 8 layers * 335,255 rows * 72 B
    const TlbCoverageModel m = compute_tlb_coverage(kPoolBytes, kActiveIdxBytes);
    check(m.ptes_4k_pool == 5373952ULL, "20.5 GiB == 5,373,952 4-KiB PTEs");
    check(m.pdes_2m_pool == 10496ULL, "20.5 GiB == 10,496 2-MiB PDE0s");
    check(m.pt_vram_bytes_4k == 41ULL << 20, "4-KiB leaf PT VRAM == 41.0 MiB");
    check(m.pt_vram_bytes_2m == 82ULL << 10, "2-MiB PDB0 VRAM == 82.0 KiB");
    check(m.pte_reduction_factor == 512.0, "PTE reduction factor == 512.0x");
}

void test_synthetic_smaps_parser() {
    const std::string fake_smaps =
        "7f0000000000-7f0000200000 rw-p 00000000 00:00 0 \n"
        "Size:               2048 kB\n"
        "KernelPageSize:        4 kB\n"
        "MMUPageSize:           4 kB\n"
        "Rss:                2048 kB\n"
        "Anonymous:          2048 kB\n"
        "AnonHugePages:         0 kB\n"
        "VmFlags: rd wr mr mw me ac sd \n"
        "7f0010000000-7f0014000000 rw-p 00000000 00:00 0 \n"
        "Size:              65536 kB\n"
        "KernelPageSize:        4 kB\n"
        "MMUPageSize:           4 kB\n"
        "Rss:               65536 kB\n"
        "Anonymous:         65536 kB\n"
        "AnonHugePages:     65536 kB\n"
        "ShmemPmdMapped:        0 kB\n"
        "Private_Hugetlb:       0 kB\n"
        "Shared_Hugetlb:        0 kB\n"
        "Locked:            65536 kB\n"
        "VmFlags: rd wr mr mw me lo dc ac dd sd hg \n"
        "7f0020000000-7f0024000000 rw-p 00000000 00:0f 12345 /anon_hugepage (deleted)\n"
        "Size:              65536 kB\n"
        "KernelPageSize:     2048 kB\n"
        "MMUPageSize:        2048 kB\n"
        "Rss:                   0 kB\n"
        "Anonymous:             0 kB\n"
        "AnonHugePages:         0 kB\n"
        "Private_Hugetlb:   65536 kB\n"
        "VmFlags: rd wr mr mw me dc dd ht \n";

    {
        std::istringstream iss(fake_smaps);
        const SmapsRegionReport r = parse_smaps_stream(iss, 0x7f0010000000ULL, 0x7f0014000000ULL);
        check(r.parsed && r.matched_vmas == 1, "synthetic THP VMA matched exactly 1 VMA");
        check(r.anon_huge_bytes == (64ULL << 20), "synthetic THP AnonHugePages == 64 MiB");
        check(r.huge_coverage_ratio() == 1.0, "synthetic THP coverage == 1.0");
        check(r.estimated_gpu_pte_count() == 32ULL, "synthetic 64 MiB THP -> 32 GPU PDE0s");
        check(r.baseline_4k_pte_count() == 16384ULL, "synthetic 64 MiB 4K baseline -> 16384 PTEs");
        check(r.has_vmflag_hg && r.has_vmflag_dc && r.has_vmflag_dd && r.has_vmflag_lo && !r.has_vmflag_nh,
              "synthetic THP VmFlags parsed hg/dc/dd/lo");
    }
    {
        std::istringstream iss(fake_smaps);
        const SmapsRegionReport r = parse_smaps_stream(iss, 0x7f0020000000ULL, 0x7f0024000000ULL);
        check(r.parsed && r.matched_vmas == 1, "synthetic hugetlb VMA matched");
        check(r.min_kernel_page_size_bytes == kHugePage2MiB, "synthetic hugetlb KernelPageSize == 2 MiB");
        check(r.private_hugetlb_bytes == (64ULL << 20), "synthetic hugetlb Private_Hugetlb == 64 MiB");
        check(r.huge_coverage_ratio() == 1.0 && r.has_vmflag_ht, "synthetic hugetlb ht & 100% coverage");
    }
}

void test_live_sysfs_and_allocations() {
    const SysfsHugePageStatus st = probe_sysfs_hugepage_status();
    std::printf("[INFO] sysfs: readable=%d thp.enabled=[%s] thp.defrag=[%s] thp.shmem_enabled=[%s] "
                "nr_huge_2m=%llu free_huge_2m=%llu mem_avail=%.2f GiB\n",
                st.readable ? 1 : 0,
                st.thp_enabled.c_str(),
                st.thp_defrag.c_str(),
                st.thp_shmem_enabled.c_str(),
                static_cast<unsigned long long>(st.nr_hugepages_2m),
                static_cast<unsigned long long>(st.free_hugepages_2m),
                static_cast<double>(st.mem_available_bytes) / static_cast<double>(1ULL << 30));
#if defined(__linux__)
    check(st.readable, "Linux sysfs THP/meminfo readable");
#endif

    // 1. Clean failure on HugeTlbOnly when static 2-MiB hugepages are not pre-reserved.
    if (st.free_hugepages_2m == 0) {
        HugePagePinnedPool strict_pool;
        AllocOptions opt;
        opt.policy = HugePagePolicy::HugeTlbOnly;
        const AllocResult r = strict_pool.allocate(4ULL << 20, opt);
        check(!r.ok && !strict_pool.valid(), "HugeTlbOnly fails cleanly when free_hugepages==0");
        check(r.last_errno == ENOMEM || r.last_errno == EPERM || r.last_errno == EINVAL,
              "HugeTlbOnly records valid kernel errno");
    }

    // 2. Auto policy fallback: falls back cleanly from MAP_HUGETLB -> MADV_HUGEPAGE THP.
    {
        HugePagePinnedPool auto_pool;
        AllocOptions opt;
        opt.policy = HugePagePolicy::Auto;
        opt.touch_mode = TouchMode::Stride4KiB;
        opt.verify_smaps = true;
        // Request non-2MiB-multiple size (31 MiB + 123 B) -> must round up to 32 MiB and align to 2 MiB.
        const AllocResult r = auto_pool.allocate((31ULL << 20) + 123ULL, opt);
        check(r.ok && auto_pool.valid(), "Auto 32 MiB allocation succeeded");
        check(auto_pool.mapped_bytes() == (32ULL << 20), "mapped_bytes rounded up to 32 MiB");
        check(auto_pool.is_host_2mib_aligned(), "host_ptr is strictly 2 MiB aligned");
        if (st.free_hugepages_2m == 0) {
            check(auto_pool.backing_mode() == BackingMode::ThpMadvise2MiB,
                  "Auto cleanly fell back to ThpMadvise2MiB when nr_hugepages==0");
        }
        std::printf("[INFO] %s\n", auto_pool.summary_line("auto_32m").c_str());
    }

    // 3. Real /proc/self/smaps verification of 64 MiB MAP_PRIVATE + MADV_HUGEPAGE vs
    //    MAP_SHARED | MAP_ANONYMOUS + MADV_HUGEPAGE (reproducing hsakmt's /dev/zero shmem bug!).
#if defined(__linux__)
    {
        constexpr size_t kBytes = 64ULL << 20;
        HugePagePinnedPool thp_pool;
        AllocOptions opt;
        opt.policy = HugePagePolicy::ThpOnly;
        opt.touch_mode = TouchMode::Stride4KiB;
        opt.dontfork = true;
        opt.dontdump = true;
        opt.verify_smaps = true;
        const AllocResult r = thp_pool.allocate(kBytes, opt);
        check(r.ok && thp_pool.valid(), "64 MiB ThpOnly allocation succeeded");
        check(thp_pool.is_host_2mib_aligned(), "64 MiB ThpOnly host_ptr 2-MiB aligned");
        const SmapsRegionReport& sm = thp_pool.smaps();
        std::printf("[INFO] %s | KernelPageSize=%llu B, Rss=%.1f MiB, AnonHuge=%.1f MiB, VmFlags(hg=%d dc=%d dd=%d)\n",
                    thp_pool.summary_line("thp_64m").c_str(),
                    static_cast<unsigned long long>(sm.min_kernel_page_size_bytes),
                    static_cast<double>(sm.rss_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(sm.anon_huge_bytes) / (1024.0 * 1024.0),
                    sm.has_vmflag_hg ? 1 : 0,
                    sm.has_vmflag_dc ? 1 : 0,
                    sm.has_vmflag_dd ? 1 : 0);

        check(sm.parsed && sm.matched_vmas == 1, "64 MiB ThpOnly isolated in exactly 1 VMA");
        check(sm.has_vmflag_hg, "64 MiB ThpOnly has VM_HUGEPAGE (hg)");
        check(sm.has_vmflag_dc, "64 MiB ThpOnly has VM_DONTCOPY (dc / MADV_DONTFORK)");
        check(sm.has_vmflag_dd, "64 MiB ThpOnly has VM_DONTDUMP (dd / MADV_DONTDUMP)");
        check(sm.rss_bytes == kBytes, "64 MiB ThpOnly 100% resident in RSS");
        if (st.thp_enabled == "madvise" || st.thp_enabled == "always") {
            check(sm.anon_huge_bytes >= (kBytes * 9) / 10,
                  "64 MiB ThpOnly achieved >=90% real AnonHugePages on Linux 7.3.11");
            check(sm.estimated_gpu_pte_count() <= 1638ULL,
                  "64 MiB ThpOnly reduces GPU PTEs >10x (expect 32 vs 16384 = 512x)");
        }

        // Write + readback integrity check across all 32 x 2-MiB hugepages
        auto* p64 = reinterpret_cast<uint64_t*>(thp_pool.host_ptr());
        const size_t n64 = kBytes / sizeof(uint64_t);
        for (size_t i = 0; i < n64; i += 512) {
            p64[i] = 0x5A5A000000000000ULL ^ static_cast<uint64_t>(i);
        }
        bool integrity_ok = true;
        for (size_t i = 0; i < n64; i += 512) {
            if (p64[i] != (0x5A5A000000000000ULL ^ static_cast<uint64_t>(i))) {
                integrity_ok = false;
                break;
            }
        }
        check(integrity_ok, "64 MiB ThpOnly read/write integrity verified");
    }

    // Side-by-side reproduction of ROCm hsakmt's MAP_SHARED|MAP_ANONYMOUS (/dev/zero) trap!
    if (st.thp_shmem_enabled == "never") {
        constexpr size_t kShmBytes = 8ULL << 20;
        const size_t reserve = kShmBytes + kHugePage2MiB;
        void* raw = ::mmap(nullptr, reserve, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
        check(raw != MAP_FAILED, "control MAP_SHARED|MAP_ANONYMOUS mmap succeeded");
        if (raw != MAP_FAILED) {
            const uintptr_t ra = reinterpret_cast<uintptr_t>(raw);
            const uintptr_t aa = (ra + (kHugePage2MiB - 1ULL)) & ~(kHugePage2MiB - 1ULL);
            if (aa > ra) (void)::munmap(raw, static_cast<size_t>(aa - ra));
            const size_t tail = reserve - static_cast<size_t>(aa - ra) - kShmBytes;
            if (tail > 0) (void)::munmap(reinterpret_cast<void*>(aa + kShmBytes), tail);
            void* shm_ptr = reinterpret_cast<void*>(aa);
#if defined(MADV_HUGEPAGE)
            (void)::madvise(shm_ptr, kShmBytes, MADV_HUGEPAGE);
#endif
            (void)fault_pages_parallel(shm_ptr, kShmBytes, TouchMode::Stride4KiB, 2);
            const SmapsRegionReport shm_sm = inspect_smaps_range(shm_ptr, kShmBytes);
            std::printf("[INFO] control_hsakmt_shmem_8m: Rss=%.1f MiB, ShmemPmdMapped=%.1f MiB, "
                        "AnonHuge=%.1f MiB, KernelPageSize=%llu B, VmFlags(hg=%d) [confirms shmem_enabled=never trap!]\n",
                        static_cast<double>(shm_sm.rss_bytes) / (1024.0 * 1024.0),
                        static_cast<double>(shm_sm.shmem_pmd_mapped_bytes) / (1024.0 * 1024.0),
                        static_cast<double>(shm_sm.anon_huge_bytes) / (1024.0 * 1024.0),
                        static_cast<unsigned long long>(shm_sm.min_kernel_page_size_bytes),
                        shm_sm.has_vmflag_hg ? 1 : 0);
            check(shm_sm.has_vmflag_hg, "control shmem VMA has hg flag set (just like PID 300773)");
            check(shm_sm.huge_backed_bytes() == 0,
                  "control shmem VMA gets 0 hugepages under shmem_enabled=never (reproduces :4481 bug!)");
            (void)::munmap(shm_ptr, kShmBytes);
        }
    }

    // 4. Parallel first-touch faulting speed benchmark (128 MiB: 1T vs 8T).
    {
        constexpr size_t kBenchBytes = 128ULL << 20;
        double ms_1t = 0.0, ms_8t = 0.0, ms_zero_8t = 0.0;
        double cov_1t = 0.0, cov_8t = 0.0, cov_zero = 0.0;
        {
            HugePagePinnedPool p;
            AllocOptions opt;
            opt.policy = HugePagePolicy::ThpOnly;
            opt.touch_mode = TouchMode::Stride4KiB;
            opt.touch_threads = 1;
            const AllocResult r = p.allocate(kBenchBytes, opt);
            check(r.ok, "128 MiB 1T THP alloc ok");
            ms_1t = p.fault_ms();
            cov_1t = p.smaps().huge_coverage_ratio() * 100.0;
        }
        {
            HugePagePinnedPool p;
            AllocOptions opt;
            opt.policy = HugePagePolicy::ThpOnly;
            opt.touch_mode = TouchMode::Stride4KiB;
            opt.touch_threads = 8;
            const AllocResult r = p.allocate(kBenchBytes, opt);
            check(r.ok, "128 MiB 8T THP alloc ok");
            ms_8t = p.fault_ms();
            cov_8t = p.smaps().huge_coverage_ratio() * 100.0;
        }
        {
            HugePagePinnedPool p;
            AllocOptions opt;
            opt.policy = HugePagePolicy::ThpOnly;
            opt.touch_mode = TouchMode::ZeroFill;
            opt.touch_threads = 8;
            const AllocResult r = p.allocate(kBenchBytes, opt);
            check(r.ok, "128 MiB 8T ZeroFill THP alloc ok");
            ms_zero_8t = p.fault_ms();
            cov_zero = p.smaps().huge_coverage_ratio() * 100.0;
        }
        const double gib = static_cast<double>(kBenchBytes) / static_cast<double>(1ULL << 30);
        std::printf("[BENCH] 128 MiB THP fault: 1T_stride4k=%.2f ms (%.2f GiB/s, huge=%.1f%%) | "
                    "8T_stride4k=%.2f ms (%.2f GiB/s, huge=%.1f%%) | "
                    "8T_zerofill=%.2f ms (%.2f GiB/s, huge=%.1f%%)\n",
                    ms_1t, gib / (ms_1t * 1e-3), cov_1t,
                    ms_8t, gib / (ms_8t * 1e-3), cov_8t,
                    ms_zero_8t, gib / (ms_zero_8t * 1e-3), cov_zero);
        check(ms_1t > 0.0 && ms_8t > 0.0 && ms_zero_8t > 0.0, "fault timers positive");
    }
#endif
}

void test_raii_and_mock_gpu_registration() {
    int reg_calls = 0;
    int unreg_calls = 0;
    unsigned int observed_flags = 0;
    void* observed_unreg_ptr = nullptr;
    std::vector<unsigned int> flag_history;

    // 1. NonCoherent HIP registration success + move semantics + clean single unregister on destroy
    {
        HugePagePinnedPool p1;
        AllocOptions opt;
        opt.policy = HugePagePolicy::ThpOnly;
        opt.touch_mode = TouchMode::Stride2MiB;
        const AllocResult ar = p1.allocate(4ULL << 20, opt);
        check(ar.ok && p1.valid(), "RAII 4 MiB alloc ok");
        void* const orig_host = p1.host_ptr();

        const PinResult pr = p1.pin_with_callbacks(
            /*noncoherent=*/true,
            /*portable=*/false,
            /*is_amd_hip=*/true,
            [&](void* hptr, size_t bytes, unsigned int flags, void** out_dptr) -> int {
                ++reg_calls;
                observed_flags = flags;
                check(hptr == orig_host && bytes == (4ULL << 20), "register callback gets exact aligned span");
                *out_dptr = reinterpret_cast<void*>(0x7e8000000000ULL); // 2-MiB aligned mock device ptr
                return 0;
            },
            [&](void* hptr) -> int {
                ++unreg_calls;
                observed_unreg_ptr = hptr;
                // Verify memory is STILL mapped when unregister runs (crucial teardown order!)
                const volatile uint8_t b = *static_cast<const volatile uint8_t*>(hptr);
                (void)b;
                return 0;
            });
        check(pr.ok && pr.noncoherent_active && pr.device_ptr_2mib_aligned, "mock HIP NonCoherent pin ok");
        check(observed_flags == (kHipHostRegisterMapped | kHipExtHostRegisterCoarseGrained),
              "mock HIP pin received flags 0xA (Mapped | CoarseGrained)");
        check(p1.is_registered() && p1.is_noncoherent() && p1.is_device_2mib_aligned(), "pool state reflects pin");

        // Move construct -> source must be empty and NOT unregister
        HugePagePinnedPool p2(std::move(p1));
        check(!p1.valid() && !p1.is_registered(), "moved-from pool is empty");
        check(p2.valid() && p2.host_ptr() == orig_host && p2.is_registered(), "moved-to pool owns allocation");
        check(unreg_calls == 0, "move does not trigger unregister");

        // Move assign -> target takes ownership
        HugePagePinnedPool p3;
        p3 = std::move(p2);
        check(!p2.valid() && p3.valid() && p3.host_ptr() == orig_host, "move-assign transfers ownership");
        check(unreg_calls == 0, "move-assign does not prematurely unregister");
        // p3 destructor runs at scope exit -> must unregister exactly once BEFORE munmap!
    }
    check(reg_calls == 1 && unreg_calls == 1 && observed_unreg_ptr != nullptr,
          "RAII destructor unregistered exactly once before munmap");

    // 2. Coherent fallback when CoarseGrained (0x8) is refused by an older runtime
    {
        flag_history.clear();
        int fallback_unreg = 0;
        HugePagePinnedPool p;
        check(p.allocate(4ULL << 20).ok, "fallback test alloc ok");
        const PinResult pr = p.pin_with_callbacks(
            /*noncoherent=*/true,
            /*portable=*/false,
            /*is_amd_hip=*/true,
            [&](void* hptr, size_t, unsigned int flags, void** out_dptr) -> int {
                flag_history.push_back(flags);
                if (flags & kHipExtHostRegisterCoarseGrained) return 1; // simulate older ROCm rejecting 0x8
                *out_dptr = hptr;
                return 0;
            },
            [&](void*) -> int { ++fallback_unreg; return 0; },
            /*allow_coherent_fallback=*/true);
        check(pr.ok && !pr.noncoherent_active, "coherent fallback succeeded cleanly");
        check(flag_history.size() == 2 && flag_history[0] == 0xAu && flag_history[1] == 0x2u,
              "fallback tried 0xA first, then 0x2");
        p.release();
        p.release(); // idempotent double release
        check(fallback_unreg == 1, "double release unregisters only once");
    }

    // 3. Hard failure leaves pool unpinned (zero leak)
    {
        int bad_unreg = 0;
        HugePagePinnedPool p;
        check(p.allocate(4ULL << 20).ok, "hard failure test alloc ok");
        const PinResult pr = p.pin_with_callbacks(
            /*noncoherent=*/true,
            /*portable=*/false,
            /*is_amd_hip=*/true,
            [](void*, size_t, unsigned int, void**) -> int { return 42; },
            [&](void*) -> int { ++bad_unreg; return 0; },
            /*allow_coherent_fallback=*/false);
        check(!pr.ok && pr.backend_error == 42 && !p.is_registered() && p.device_ptr() == nullptr,
              "failed registration leaves pool unpinned cleanly");
        p.release();
        check(bad_unreg == 0, "failed registration never calls unregister");
    }
}

} // namespace

int main() {
    test_math_and_flags();
    test_synthetic_smaps_parser();
    test_live_sysfs_and_allocations();
    test_raii_and_mock_gpu_registration();

    std::printf("test_w79_hugepage_pin_cpu: %d checks, %d failures\n", g_checks, g_fails);
    return (g_fails == 0) ? 0 : 1;
}
