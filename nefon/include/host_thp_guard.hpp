#pragma once

#include "env_compat.hpp"

// MADV_NOHUGEPAGE guard for Linux host-RAM pools.
//
// Long-running servers keep multi-GiB host pools (2 MB hugepage DMA rings,
// SSD-mmap n-gram table windows, Tier-2 cold KV, the Qwen4-Express warm expert
// RAM pool). When the kernel backs those regions with transparent huge pages,
// khugepaged merges/splits them in the background and every merge takes the
// per-mm THP lock, which shows up as multi-millisecond compaction stalls on
// exactly the pages the DMA engine is about to touch. Strata/PolyStrata `poly.16`
// pins those pools to 4 KB pages for that reason.
//
// This is a *hint* helper only:
//   - Linux + MADV_NOHUGEPAGE: issues the madvise, page-aligned as required.
//   - Windows / platforms without MADV_NOHUGEPAGE: no-op, reports "not applied".
//   - NEFON_ALLOW_THP=1: opt-out, keeps the upstream kernel THP behaviour.
//
// Header-only, allocation-free and CUDA-free so the engine, the Qwen4-Express
// expert pool and the pure CPU unit test (tests/test_poly_batch_spec_moe.cpp)
// share exactly this implementation.

#include <cstddef>
#include <cstdint>
#include <cstdlib>

#if defined(_WIN32)
#include "win_compat.hpp" // madvise() no-op shim + MADV_* constants
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace hf::hostmem {

// Conservative page granularity used when the caller does not know better.
// x86-64 / aarch64 Linux both use 4 KB base pages for anonymous memory.
inline constexpr size_t THP_GUARD_DEFAULT_PAGE = 4096;

// The address+length span that must be passed to madvise(): madvise() requires a
// page-aligned start address, so `ptr` is rounded down to the page boundary and
// the extra leading bytes are added to the length (rounded up to a full page).
struct GuardSpan {
    void*  addr = nullptr;
    size_t len  = 0;

    bool valid() const { return addr != nullptr && len != 0; }
};

// Page size used for rounding. Kept separate from the span maths so the unit
// test can drive it with an explicit value on any platform.
inline size_t host_page_size() noexcept {
#if defined(_WIN32)
    return THP_GUARD_DEFAULT_PAGE;
#else
    const long pg = ::sysconf(_SC_PAGESIZE);
    return (pg > 0) ? static_cast<size_t>(pg) : THP_GUARD_DEFAULT_PAGE;
#endif
}

// Pure arithmetic (no syscalls) so the alignment contract is unit-testable:
//   ptr = base + 100, bytes = 9000, page = 4096  ->  { base, 12288 }
// Rejects null pointers, zero lengths and non-power-of-two pages, and saturates
// instead of overflowing on absurd lengths.
inline GuardSpan no_thp_span(uintptr_t addr, size_t bytes, size_t page = 0) noexcept {
    GuardSpan s{};
    if (addr == 0 || bytes == 0) return s;
    if (page == 0) page = host_page_size();
    if (page == 0 || (page & (page - 1)) != 0) return s;

    const uintptr_t aligned = addr & ~static_cast<uintptr_t>(page - 1);
    const size_t lead  = static_cast<size_t>(addr - aligned);
    const size_t total = (bytes > SIZE_MAX - lead) ? SIZE_MAX : (bytes + lead);
    const size_t len   = (total > SIZE_MAX - (page - 1)) ? (total & ~(page - 1))
                                                         : ((total + page - 1) & ~(page - 1));
    if (len == 0) return s;
    s.addr = reinterpret_cast<void*>(aligned);
    s.len  = len;
    return s;
}

// True when the platform can actually enforce the hint.
inline bool thp_guard_supported() noexcept {
#if defined(_WIN32)
    return false;
#elif defined(MADV_NOHUGEPAGE)
    return true;
#else
    return false;
#endif
}

// NEFON_ALLOW_THP parsing, isolated from the environment so both the cached
// engine path and the unit test can exercise it. Any value other than an
// explicit "1" / "y" / "t" keeps the guard enabled (unset, empty, "0", "off").
inline bool parse_allow_thp(const char* value) noexcept {
    if (value == nullptr || *value == '\0') return false;
    const char c = *value;
    return c == '1' || c == 'y' || c == 'Y' || c == 't' || c == 'T';
}

// Cached opt-out for the hot allocation paths.
inline bool allow_thp() noexcept {
    static const bool allow = parse_allow_thp(hf::env::get("NEFON_ALLOW_THP"));
    return allow;
}

// Explicit-flag form: returns true only when madvise(MADV_NOHUGEPAGE) actually
// succeeded. `allow_thp_hint` skips the call entirely (zero syscalls when the
// user opted out, or on platforms without the hint).
inline bool advise_no_thp_ex(void* ptr, size_t bytes, size_t page, bool allow_thp_hint) noexcept {
    if (allow_thp_hint || ptr == nullptr || bytes == 0) return false;
    const GuardSpan s = no_thp_span(reinterpret_cast<uintptr_t>(ptr), bytes, page);
    if (!s.valid()) return false;
#if defined(_WIN32)
    (void)s; // Windows has no THP; nothing to disable.
    return false;
#elif defined(MADV_NOHUGEPAGE)
    return ::madvise(s.addr, s.len, MADV_NOHUGEPAGE) == 0;
#else
    (void)s;
    return false;
#endif
}

// Production entry point: honours NEFON_ALLOW_THP. Returns true when the hint
// was applied (Linux). Best-effort: a failure is reported, never thrown, because
// the guard is a latency hint and must not break a successful allocation.
inline bool advise_no_thp(void* ptr, size_t bytes, size_t page = 0) noexcept {
    return advise_no_thp_ex(ptr, bytes, page, allow_thp());
}

// Convenience for a caller that already resolved the opt-out once.
inline bool advise_no_thp_if_enabled(bool guard_enabled, void* ptr, size_t bytes) noexcept {
    return guard_enabled ? advise_no_thp(ptr, bytes) : false;
}

} // namespace hf::hostmem
