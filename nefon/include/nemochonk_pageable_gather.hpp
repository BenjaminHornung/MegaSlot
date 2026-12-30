#pragma once
/*
 * nemochonk_pageable_gather.hpp
 * =============================
 * Header-only C++20 (hipcc-safe, 0% GPU) Tiled Union Sparse-Gather Staging
 * for NemoChonk 8M-context pageable DDR5 KV caches (240 B/row EDEN K4V2 or
 * arbitrary row_bytes).
 *
 * Components in namespace hf::nemochonk::pageable_gather:
 *   1. GatherThreadPool
 *      - Lightweight persistent worker pool (std::mutex + std::condition_variable
 *        + generation counter with bounded hybrid spin-then-CV wait; ZERO
 *        std::thread spawn/join per chunk/layer and 0% idle CPU when sleeping).
 *      - Clean RAII shutdown, zero-allocation type-erased parallel_for dispatch,
 *        exception propagation, optional physical-core affinity pinning.
 *   2. ParallelDispatchHook
 *      - Optional callback hook allowing external pools (e.g., future
 *        SparseMqaThreadPool dispatch wrapper) to drive gather_rows_parallel
 *        without coupling this header to AVX-512 headers.
 *   3. PageableTiledGatherPlanner
 *      - Pre-allocated O(unique_cnt) sparse-reset global->local row map:
 *          * row_to_local_ : uint32_t[max_seq_len] (lazy; 0 B until ensure_capacity)
 *          * touched_rows_ : uint32_t[...] (exact unique global row IDs in tile)
 *          * remap_topk_   : int32_t[max_m * max_remap_stride]
 *          * tile_counts_  : int32_t[max_m]
 *      - ZERO heap allocations on hot path after ensure_capacity(...) (and
 *        optional one-time worker scratch init for parallel plan_next_tile).
 *      - reset_tile() clears ONLY touched_rows_ entries (NO memset of 32 MiB!).
 *      - Supports both sequential greedy tiling and optional lock-free 3-phase
 *        parallel tiling (passing GatherThreadPool* pool) with automatic fallback
 *        to exact sequential greedy tiling whenever unique_cnt > bounce_rows_cap.
 *   4. gather_rows_parallel(...)
 *      - Multi-threaded gather from unpinned pageable KV into contiguous bounce
 *        half with 5-line software prefetching (covers unaligned 240 B rows that
 *        straddle 64 B cache-line boundaries) and specialized 240 B K4V2 copy.
 *   5. ParallelIdxQueryHelper / run_parallel_queries(...)
 *      - Reuses the same persistent GatherThreadPool to parallelize the
 *        per-query CPU indexer loop (nemochonk_engine.cu:11066-11103).
 *        NOTE: Callers must build full block summaries once up to
 *        total_pos / blk_sz before invoking parallel queries, and must not
 *        concurrently mutate a shared tail block summary descriptor.
 */

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <span>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#if !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__)
#include <fstream>
#include <string>
#include <string_view>
#endif
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#define NC_PG_X86 1
#else
#define NC_PG_X86 0
#endif

namespace hf::nemochonk::pageable_gather {

// ============================================================================
// Constants & Sizing Helpers
// ============================================================================

inline constexpr std::size_t kDefaultK4V2RowBytes      = 240u;
inline constexpr std::size_t kDefaultGatherThreads     = 8u;
inline constexpr std::size_t kDefaultPrefetchAheadRows = 16u;
inline constexpr std::size_t kDefaultMinGatherChunk    = 256u;
inline constexpr std::size_t kDefaultBounceTotalBytes  = 16ULL * 1024ULL * 1024ULL;
inline constexpr std::size_t kDefaultSpinIters         = 25000u;
inline constexpr uint32_t    kEmptyRow                 = std::numeric_limits<uint32_t>::max();
inline constexpr uint32_t    kSeenRow                  = kEmptyRow - 1u;

// Returns the number of rows fitting in one half of a double-buffered bounce pool.
// E.g. compute_bounce_half_rows(16 MiB, 240) == 34,952.
inline constexpr int compute_bounce_half_rows(
    std::size_t total_bounce_bytes,
    std::size_t row_bytes) noexcept
{
    if (row_bytes == 0u) return 0;
    const std::size_t half_bytes = total_bounce_bytes / 2u;
    const std::size_t rows = half_bytes / row_bytes;
    return (rows > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        ? std::numeric_limits<int>::max()
        : static_cast<int>(rows);
}

// ============================================================================
// Platform Prefetch, Pause & Fixed-Width Row Copy Helpers
// ============================================================================

namespace topology {

struct CpuTopologyEntry {
    int cpu_id = 0;
    int package_id = 0;
    int core_id = 0;
    int ccd_id = 0;
};

inline int parse_cpu_list_first(const std::string& s) noexcept {
    int val = 0;
    bool any = false;
    for (char c : s) {
        if (c >= '0' && c <= '9') {
            val = val * 10 + (c - '0');
            any = true;
        } else if (any) {
            break;
        }
    }
    return any ? val : -1;
}

inline std::vector<int> zen4_32t_fallback_order() {
    // Dual-CCD Zen4 32T (CCD0: 0..7,16..23; CCD1: 8..15,24..31).
    // Reserves CPU 0 for HTTP/HIP submission; first 14 entries cover exactly
    // {1,2,3,4,5,6, 8,9,10,11,12,13,14,15} interleaved across CCD0 and CCD1
    // (zero SMT sibling collisions for any worker count <= 15).
    return {1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6, 13, 14, 15, 7};
}

inline std::vector<int> build_physical_dual_ccd_order(
    const std::vector<CpuTopologyEntry>& entries,
    bool reserve_cpu0 = true)
{
    if (entries.empty()) return {};
    std::vector<CpuTopologyEntry> sorted = entries;
    std::sort(sorted.begin(), sorted.end(), [](const CpuTopologyEntry& a, const CpuTopologyEntry& b) {
        if (a.package_id != b.package_id) return a.package_id < b.package_id;
        if (a.core_id != b.core_id) return a.core_id < b.core_id;
        return a.cpu_id < b.cpu_id;
    });

    // Deduplicate SMT siblings: pick lowest logical CPU ID per (package_id, core_id).
    std::vector<CpuTopologyEntry> phys;
    phys.reserve(sorted.size());
    for (const auto& e : sorted) {
        if (phys.empty() ||
            phys.back().package_id != e.package_id ||
            phys.back().core_id != e.core_id) {
            phys.push_back(e);
        }
    }

    // Group physical cores by (package_id, ccd_id).
    struct CcdBucket {
        int pkg = 0;
        int ccd = 0;
        std::vector<int> cpus;
    };
    std::vector<CcdBucket> buckets;
    const bool drop_cpu0 = reserve_cpu0 && phys.size() > 1u;
    for (const auto& e : phys) {
        if (drop_cpu0 && e.cpu_id == 0) continue;
        auto it = std::find_if(buckets.begin(), buckets.end(), [&](const CcdBucket& b) {
            return b.pkg == e.package_id && b.ccd == e.ccd_id;
        });
        if (it == buckets.end()) {
            buckets.push_back(CcdBucket{e.package_id, e.ccd_id, {e.cpu_id}});
        } else {
            it->cpus.push_back(e.cpu_id);
        }
    }
    std::sort(buckets.begin(), buckets.end(), [](const CcdBucket& a, const CcdBucket& b) {
        if (a.pkg != b.pkg) return a.pkg < b.pkg;
        return a.ccd < b.ccd;
    });
    for (auto& b : buckets) {
        std::sort(b.cpus.begin(), b.cpus.end());
    }

    // Match the Zen4 14-core dual-CCD layout {1..6, 8..15} first, keeping core 7
    // at index 14 (reserving CPU 0 for HIP/HTTP and CPU 7 for OS housekeeping at 14 workers).
    int deferred_cpu7 = -1;
    if (phys.size() == 16u && buckets.size() == 2u &&
        buckets[0].cpus.size() == 7u && buckets[1].cpus.size() == 8u &&
        buckets[0].cpus.back() == 7 && buckets[1].cpus.front() == 8) {
        deferred_cpu7 = buckets[0].cpus.back();
        buckets[0].cpus.pop_back();
    }

    std::vector<int> out;
    out.reserve(phys.size());
    size_t max_len = 0u;
    for (const auto& b : buckets) {
        if (b.cpus.size() > max_len) max_len = b.cpus.size();
    }
    for (size_t i = 0u; i < max_len; ++i) {
        for (const auto& b : buckets) {
            if (i < b.cpus.size()) {
                out.push_back(b.cpus[i]);
            }
        }
    }
    if (deferred_cpu7 >= 0) {
        out.push_back(deferred_cpu7);
    }
    return out;
}

#if defined(__linux__) && !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__)
inline int read_sysfs_int_default(const std::string& path, int def_val) noexcept {
    std::ifstream ifs(path);
    if (!ifs.is_open()) return def_val;
    int v = def_val;
    ifs >> v;
    return ifs.fail() ? def_val : v;
}

inline std::vector<int> detect_physical_dual_ccd_order(unsigned hw_hint = 0u) {
    const unsigned hw = (hw_hint > 0u) ? hw_hint : std::thread::hardware_concurrency();
    const unsigned scan_n = (hw > 0u && hw <= 1024u) ? hw : 64u;
    std::vector<CpuTopologyEntry> entries;
    entries.reserve(scan_n);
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
        entries.push_back(CpuTopologyEntry{static_cast<int>(cpu), pkg_id, core_id, ccd_id});
    }
    std::vector<int> order = build_physical_dual_ccd_order(entries, /*reserve_cpu0=*/true);
    if (order.empty() && hw >= 32u) {
        return zen4_32t_fallback_order();
    }
    return order;
}
#else
inline std::vector<int> detect_physical_dual_ccd_order(unsigned hw_hint = 0u) {
    const unsigned hw = (hw_hint > 0u) ? hw_hint : std::thread::hardware_concurrency();
    if (hw >= 32u) return zen4_32t_fallback_order();
    return {};
}
#endif

inline int resolve_gather_target_cpu(
    std::size_t tid,
    std::size_t num_threads,
    bool spread_ccds,
    bool physical_cores_mode,
    const std::vector<int>& phys_order,
    unsigned hw) noexcept
{
    if (hw == 0u) return -1;
    if (physical_cores_mode) {
        const std::size_t idx = (tid > 0u) ? (tid - 1u) : 0u;
        if (!phys_order.empty()) {
            return phys_order[idx % phys_order.size()];
        }
        if (hw >= 32u) {
            constexpr int kFallback[15] = {1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6, 13, 14, 15, 7};
            return kFallback[idx % 15u];
        }
    }
    int target_cpu = static_cast<int>(tid % hw);
    if (hw >= 32u && tid < 16u) {
        // Legacy WSL2 Hyper-V numbering (retained verbatim when NEFON_CPU_GATHER_PHYSICAL_CORES=0).
        if (spread_ccds && num_threads > 1u && num_threads <= 8u) {
            target_cpu = static_cast<int>((tid * 4u) % 32u);
        } else {
            target_cpu = static_cast<int>(tid * 2u);
        }
    }
    return target_cpu;
}

} // namespace topology

namespace detail {

inline void cpu_pause() noexcept {
#if NC_PG_X86
    _mm_pause();
#endif
}

inline void prefetch_read_t0(const void* ptr) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(ptr, 0, 3);
#else
    (void)ptr;
#endif
}

inline void prefetch_read_row_240(const uint8_t* ptr) noexcept {
    // 240 B rows are 16 B aligned (not 64 B aligned), so 3/4 of rows straddle
    // into a 5th 64 B cache line; prefetching +239 covers the tail cleanly.
    prefetch_read_t0(ptr + 0u);
    prefetch_read_t0(ptr + 64u);
    prefetch_read_t0(ptr + 128u);
    prefetch_read_t0(ptr + 192u);
    prefetch_read_t0(ptr + 239u);
}

inline void prefetch_read_row_generic(const uint8_t* ptr, std::size_t row_bytes) noexcept {
    if (row_bytes == 0u) return;
    for (std::size_t off = 0u; off < row_bytes; off += 64u) {
        prefetch_read_t0(ptr + off);
    }
    prefetch_read_t0(ptr + row_bytes - 1u);
}

inline void copy_row_240(uint8_t* dst, const uint8_t* src) noexcept {
    // Compile-time constant 240 B: GCC/Clang emit 4 overlapping AVX-512
    // vmovdqu64 (or AVX2) loads/stores with zero memcpy PLT overhead.
    std::memcpy(dst, src, kDefaultK4V2RowBytes);
}

inline void pin_thread_to_core(
    std::size_t tid,
    std::size_t num_threads,
    bool spread_ccds,
    bool physical_cores_mode = false,
    const std::vector<int>* cached_phys_order = nullptr) noexcept
{
#if defined(__linux__)
    const unsigned hw = std::thread::hardware_concurrency();
    if (hw == 0u) return;
    std::vector<int> local_order;
    const std::vector<int>& order =
        (cached_phys_order != nullptr) ? *cached_phys_order
        : (physical_cores_mode ? (local_order = topology::detect_physical_dual_ccd_order(hw))
                               : local_order);
    const int target_cpu = topology::resolve_gather_target_cpu(
        tid, num_threads, spread_ccds, physical_cores_mode, order, hw);
    if (target_cpu < 0) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(target_cpu, &set);
    (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#else
    (void)tid;
    (void)num_threads;
    (void)spread_ccds;
    (void)physical_cores_mode;
    (void)cached_phys_order;
#endif
}

} // namespace detail

// ============================================================================
// Persistent Lightweight Thread Pool (hybrid spin-then-CV + generation counter)
// ============================================================================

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

    explicit operator bool() const noexcept { return fn != nullptr; }
};

class GatherThreadPool {
public:
    explicit GatherThreadPool(
        std::size_t num_threads = kDefaultGatherThreads,
        bool pin_physical_cores = true,
        bool spread_ccds = false,
        std::size_t spin_iters = kDefaultSpinIters,
        bool use_physical_dual_ccd = false)
        : num_threads_(std::clamp<std::size_t>(num_threads, 1u, 65535u)),
          pin_physical_cores_(pin_physical_cores),
          spread_ccds_(spread_ccds),
          use_physical_dual_ccd_(use_physical_dual_ccd),
          spin_iters_(spin_iters)
    {
        if (pin_physical_cores_ && use_physical_dual_ccd_) {
            phys_dual_ccd_order_ = topology::detect_physical_dual_ccd_order();
        }
        if (num_threads_ > 1u) {
            workers_.reserve(num_threads_ - 1u);
            for (std::size_t tid = 1u; tid < num_threads_; ++tid) {
                workers_.emplace_back([this, tid]() { worker_loop(tid); });
            }
        }
        // Intentionally do NOT pin the caller thread (engine main thread) so we
        // never perturb CUDA/HIP driver or HTTP server thread scheduling.
    }

    ~GatherThreadPool() noexcept {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
            stop_atomic_.store(true, std::memory_order_release);
            const uint64_t next_gen = ++generation_;
            gen_word_.store(next_gen << 16, std::memory_order_release);
        }
        work_cv_.notify_all();
        for (auto& th : workers_) {
            if (th.joinable()) {
                th.join();
            }
        }
    }

    GatherThreadPool(const GatherThreadPool&) = delete;
    GatherThreadPool& operator=(const GatherThreadPool&) = delete;
    GatherThreadPool(GatherThreadPool&&) = delete;
    GatherThreadPool& operator=(GatherThreadPool&&) = delete;

    std::size_t num_threads() const noexcept { return num_threads_; }

    // Zero-allocation dispatch of [0, count) partitioned across up to num_threads_
    // workers (worker 0 runs synchronously on the calling thread).
    void dispatch_raw(
        std::size_t count,
        std::size_t min_chunk,
        ParallelTaskFn task,
        void* task_ctx)
    {
        if (count == 0u || task == nullptr) return;
        const std::size_t eff_min = std::max<std::size_t>(1u, min_chunk);
        const std::size_t max_chunks = (count + eff_min - 1u) / eff_min;
        const std::size_t active = std::min<std::size_t>(num_threads_, max_chunks);

        if (active <= 1u) {
            task(task_ctx, 0u, 0u, count);
            return;
        }

        // Serialize concurrent callers (strict lock order: dispatch_mtx_ -> mtx_).
        std::lock_guard<std::mutex> api_lk(dispatch_mtx_);

        const std::size_t chunk_size = (count + active - 1u) / active;
        cur_task_ = task;
        cur_task_ctx_ = task_ctx;
        cur_count_ = count;
        cur_chunk_ = chunk_size;
        rem_atomic_.store(active - 1u, std::memory_order_relaxed);
        has_exc_atomic_.store(false, std::memory_order_relaxed);

        bool need_notify = false;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            const uint64_t next_gen = ++generation_;
            const uint64_t word = (next_gen << 16) | static_cast<uint64_t>(active);
            gen_word_.store(word, std::memory_order_release);
            need_notify = (waiters_ > 0u);
        }
        if (need_notify) {
            work_cv_.notify_all();
        }

        std::exception_ptr caller_exc;
        try {
            const std::size_t end0 = std::min(chunk_size, count);
            task(task_ctx, 0u, 0u, end0);
        } catch (...) {
            caller_exc = std::current_exception();
        }

        // Bounded spin wait avoids kernel futex syscall overhead during active bursts.
        for (std::size_t s = 0u; s < spin_iters_; ++s) {
            if (rem_atomic_.load(std::memory_order_acquire) == 0u) break;
            detail::cpu_pause();
        }
        if (rem_atomic_.load(std::memory_order_acquire) != 0u) {
            std::unique_lock<std::mutex> lk(mtx_);
            caller_waiting_ = true;
            done_cv_.wait(lk, [this]() noexcept {
                return rem_atomic_.load(std::memory_order_acquire) == 0u;
            });
            caller_waiting_ = false;
        }

        std::exception_ptr worker_exc;
        if (has_exc_atomic_.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lk(mtx_);
            worker_exc = first_exception_;
            first_exception_ = nullptr;
            has_exc_atomic_.store(false, std::memory_order_relaxed);
        }

        cur_task_ = nullptr;
        cur_task_ctx_ = nullptr;

        if (caller_exc) std::rethrow_exception(caller_exc);
        if (worker_exc) std::rethrow_exception(worker_exc);
    }

    // Callable signature: fn(std::size_t tid, std::size_t begin, std::size_t end).
    template <typename Fn>
    void parallel_for(std::size_t count, std::size_t min_chunk, Fn&& fn) {
        using FnType = std::remove_reference_t<Fn>;
        struct Thunk {
            static void run(void* ctx, std::size_t tid, std::size_t begin, std::size_t end) {
                (*static_cast<FnType*>(ctx))(tid, begin, end);
            }
        };
        dispatch_raw(count, min_chunk, &Thunk::run, std::addressof(fn));
    }

    // Returns a reusable ParallelDispatchHook bound to this pool's lifetime.
    ParallelDispatchHook as_hook() noexcept {
        return ParallelDispatchHook{&hook_entry, this};
    }

private:
    static void hook_entry(
        void* user_ctx,
        std::size_t count,
        std::size_t min_chunk,
        ParallelTaskFn task,
        void* task_ctx)
    {
        static_cast<GatherThreadPool*>(user_ctx)->dispatch_raw(count, min_chunk, task, task_ctx);
    }

    void worker_loop(std::size_t tid) noexcept {
        if (pin_physical_cores_) {
            detail::pin_thread_to_core(
                tid, num_threads_, spread_ccds_, use_physical_dual_ccd_,
                use_physical_dual_ccd_ ? &phys_dual_ccd_order_ : nullptr);
        }
        uint64_t seen_gen = 0u;
        for (;;) {
            uint64_t word = 0u;
            bool woke = false;
            for (std::size_t s = 0u; s < spin_iters_; ++s) {
                word = gen_word_.load(std::memory_order_acquire);
                if ((word >> 16) != seen_gen || stop_atomic_.load(std::memory_order_acquire)) {
                    woke = true;
                    break;
                }
                detail::cpu_pause();
            }
            if (!woke) {
                std::unique_lock<std::mutex> lk(mtx_);
                ++waiters_;
                work_cv_.wait(lk, [this, seen_gen]() noexcept {
                    return stop_ || ((gen_word_.load(std::memory_order_relaxed) >> 16) != seen_gen);
                });
                --waiters_;
                if (stop_) return;
                word = gen_word_.load(std::memory_order_relaxed);
            } else if (stop_atomic_.load(std::memory_order_acquire)) {
                return;
            }

            seen_gen = (word >> 16);
            const std::size_t active = static_cast<std::size_t>(word & 0xFFFFu);
            if (tid >= active) continue;

            const ParallelTaskFn task = cur_task_;
            void* const task_ctx = cur_task_ctx_;
            const std::size_t chunk = cur_chunk_;
            const std::size_t count = cur_count_;
            const std::size_t begin = tid * chunk;
            const std::size_t end = std::min(begin + chunk, count);

            std::exception_ptr exc;
            if (begin < end && task != nullptr) {
                try {
                    task(task_ctx, tid, begin, end);
                } catch (...) {
                    exc = std::current_exception();
                }
            }

            if (exc) {
                std::lock_guard<std::mutex> lk(mtx_);
                if (!first_exception_) {
                    first_exception_ = exc;
                }
                has_exc_atomic_.store(true, std::memory_order_release);
            }
            if (rem_atomic_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
                bool notify_done = false;
                {
                    std::lock_guard<std::mutex> lk(mtx_);
                    notify_done = caller_waiting_;
                }
                if (notify_done) {
                    done_cv_.notify_one();
                }
            }
        }
    }

    std::size_t num_threads_ = 1u;
    bool pin_physical_cores_ = true;
    bool spread_ccds_ = true;
    bool use_physical_dual_ccd_ = false;
    std::vector<int> phys_dual_ccd_order_;
    std::size_t spin_iters_ = kDefaultSpinIters;

    std::mutex dispatch_mtx_;
    std::mutex mtx_;
    std::condition_variable work_cv_;
    std::condition_variable done_cv_;
    std::vector<std::thread> workers_;

    uint64_t generation_ = 0u;
    std::size_t waiters_ = 0u;
    bool caller_waiting_ = false;
    bool stop_ = false;

    std::atomic<uint64_t> gen_word_{0u};
    std::atomic<std::size_t> rem_atomic_{0u};
    std::atomic<bool> stop_atomic_{false};
    std::atomic<bool> has_exc_atomic_{false};

    ParallelTaskFn cur_task_ = nullptr;
    void* cur_task_ctx_ = nullptr;
    std::size_t cur_count_ = 0u;
    std::size_t cur_chunk_ = 0u;
    std::exception_ptr first_exception_ = nullptr;
};

// ============================================================================
// Tile Plan & O(unique_cnt) Sparse-Reset Dynamic Union Planner
// ============================================================================

struct TilePlan {
    int start_m = 0;
    int tile_m = 0;
    int unique_cnt = 0;
};

class PageableTiledGatherPlanner {
public:
    static constexpr uint32_t kEmpty = kEmptyRow;

    // Default-constructed planner allocates 0 bytes until ensure_capacity() is called.
    PageableTiledGatherPlanner() = default;

    // Lazily allocates/grows host-only buffers once; never shrinks or frees on hot path.
    // Call before entering the tiled prefill loop for 8M pageable KV caches.
    void ensure_capacity(
        int max_seq_len,
        int max_m,
        int topk_cap,
        int max_remap_stride = 0)
    {
        if (max_seq_len < 0 || max_m < 0 || topk_cap < 0 || max_remap_stride < 0) {
            throw std::invalid_argument("PageableTiledGatherPlanner::ensure_capacity: negative dimension");
        }
        if (static_cast<uint64_t>(max_seq_len) >= static_cast<uint64_t>(kSeenRow)) {
            throw std::invalid_argument("PageableTiledGatherPlanner::ensure_capacity: max_seq_len exceeds uint32 map range");
        }

        // Preserve any clean invariant before growing row_to_local_.
        if (last_plan_.unique_cnt > 0) {
            reset_tile();
        }

        const std::size_t seq_cap = static_cast<std::size_t>(max_seq_len);
        const std::size_t m_cap = static_cast<std::size_t>(max_m);
        const std::size_t k_cap = static_cast<std::size_t>(topk_cap);
        const std::size_t stride_cap = std::max(k_cap, static_cast<std::size_t>(max_remap_stride));

        if (m_cap > 0u && stride_cap > std::numeric_limits<std::size_t>::max() / m_cap) {
            throw std::overflow_error("PageableTiledGatherPlanner::ensure_capacity: remap buffer size overflow");
        }

        if (seq_cap > row_to_local_.size()) {
            row_to_local_.resize(seq_cap, kEmpty);
        }

        const std::size_t remap_need = m_cap * stride_cap;
        if (remap_need > remap_topk_.size()) {
            remap_topk_.resize(remap_need);
        }

        if (m_cap > tile_counts_.size()) {
            tile_counts_.resize(m_cap);
        }

        // touched_rows_ can never exceed min(max_seq_len, max_m * topk_cap).
        const std::size_t max_mk =
            (m_cap > 0u && k_cap > std::numeric_limits<std::size_t>::max() / m_cap)
                ? seq_cap
                : (m_cap * k_cap);
        const std::size_t touched_need = std::min(seq_cap, max_mk);
        if (touched_need > touched_rows_.size()) {
            touched_rows_.resize(touched_need);
        }

        max_seq_len_ = std::max(max_seq_len_, seq_cap);
        max_m_ = std::max(max_m_, m_cap);
        topk_cap_ = std::max(topk_cap_, k_cap);
        max_remap_stride_ = std::max(max_remap_stride_, stride_cap);
    }

    // Optional one-time pre-allocation for parallel plan_next_tile(..., pool) scratch
    // so even the very first parallel call performs 0 heap allocations.
    void ensure_parallel_scratch(int num_threads, int max_bounce_rows) {
        if (num_threads <= 1 || max_bounce_rows <= 0) return;
        const std::size_t nt = static_cast<std::size_t>(num_threads);
        const std::size_t per_w = static_cast<std::size_t>(max_bounce_rows);
        if (worker_touched_.size() < nt) {
            worker_touched_.resize(nt);
        }
        for (std::size_t t = 0u; t < nt; ++t) {
            if (worker_touched_[t].size() < per_w) {
                worker_touched_[t].resize(per_w);
            }
        }
        if (worker_counts_.size() < nt) {
            worker_counts_.resize(nt, 0u);
        }
        if (worker_offsets_.size() < nt) {
            worker_offsets_.resize(nt, 0u);
        }
    }

    // Clears ONLY the entries touched by the previous tile: O(unique_cnt), zero full memset.
    // Pass pool != nullptr to parallelize large resets (e.g. 1M/8M random cache lines).
    void reset_tile(GatherThreadPool* pool = nullptr) noexcept {
        const int u_cnt = last_plan_.unique_cnt;
        if (u_cnt > 0) {
            uint32_t* __restrict__ map = row_to_local_.data();
            const uint32_t* __restrict__ touched = touched_rows_.data();
            if (pool != nullptr && pool->num_threads() > 1u && u_cnt >= 4096) {
                pool->parallel_for(
                    static_cast<std::size_t>(u_cnt), 512u,
                    [map, touched]([[maybe_unused]] std::size_t tid, std::size_t begin, std::size_t end) noexcept {
                        for (std::size_t u = begin; u < end; ++u) {
                            map[touched[u]] = kEmpty;
                        }
                    });
            } else {
                for (int u = 0; u < u_cnt; ++u) {
                    map[touched[static_cast<std::size_t>(u)]] = kEmpty;
                }
            }
        }
        last_plan_.unique_cnt = 0;
        last_plan_.tile_m = 0;
        last_topk_stride_ = 0;
    }

    // Greedily builds the next union tile starting at start_m while
    //   unique_cnt + row_k <= bounce_rows_cap
    // guaranteeing tile_m >= 1 whenever topk_cap <= bounce_rows_cap (and start_m < M).
    // Out-of-range / negative / sentinel indices (< 0 or >= max_total_pos) are skipped
    // and remap_topk_ rows are compacted with exact updated tile_counts_[local_m].
    // Duplicate valid indices within/across queries reuse the same local ID and are
    // preserved in remap_topk_ so downstream attention matches direct lookup bit-exactly.
    //
    // When pool != nullptr (with pool->num_threads() > 1 and >= 8 queries remaining),
    // executes a fast 3-phase parallel union planner that admits the entire remaining
    // chunk in 1 tile whenever exact total_unique <= bounce_rows_cap; if total_unique
    // exceeds bounce_rows_cap, clears its marks in parallel and falls back to the exact
    // sequential greedy loop starting at start_m.
    TilePlan plan_next_tile(
        const int32_t* topk_idx,
        const int32_t* topk_counts,
        int M,
        int start_m,
        int topk_stride,
        int topk_cap,
        int max_total_pos,
        int bounce_rows_cap,
        GatherThreadPool* pool = nullptr)
    {
        if (last_plan_.unique_cnt > 0 || last_plan_.tile_m > 0) {
            reset_tile(pool);
        }
        if (M <= 0 || start_m >= M) {
            last_plan_ = TilePlan{start_m, 0, 0};
            return last_plan_;
        }
        if (start_m < 0 || topk_stride < 0 || topk_cap < 0 ||
            max_total_pos < 0 || bounce_rows_cap < 0) {
            throw std::invalid_argument("PageableTiledGatherPlanner::plan_next_tile: negative argument");
        }
        if (topk_cap > bounce_rows_cap) {
            throw std::invalid_argument("PageableTiledGatherPlanner::plan_next_tile: topk_cap exceeds bounce_rows_cap");
        }
        if (topk_cap > topk_stride) {
            throw std::invalid_argument("PageableTiledGatherPlanner::plan_next_tile: topk_cap exceeds topk_stride");
        }
        if (topk_cap > 0 && topk_idx == nullptr) {
            throw std::invalid_argument("PageableTiledGatherPlanner::plan_next_tile: null topk_idx with topk_cap > 0");
        }
        if (static_cast<std::size_t>(max_total_pos) > row_to_local_.size()) {
            throw std::invalid_argument("PageableTiledGatherPlanner::plan_next_tile: max_total_pos exceeds capacity");
        }
        if (max_m_ == 0u || tile_counts_.empty()) {
            throw std::invalid_argument("PageableTiledGatherPlanner::plan_next_tile: planner capacity is zero");
        }

        const std::size_t stride_sz = static_cast<std::size_t>(topk_stride);
        if (stride_sz > remap_topk_.size() && topk_cap > 0) {
            throw std::invalid_argument("PageableTiledGatherPlanner::plan_next_tile: topk_stride exceeds remap capacity");
        }

        const int max_rows_by_m = static_cast<int>(std::min<std::size_t>(
            static_cast<std::size_t>(M - start_m), tile_counts_.size()));
        const int max_rows_by_remap = (stride_sz > 0u)
            ? static_cast<int>(std::min<std::size_t>(
                  static_cast<std::size_t>(max_rows_by_m), remap_topk_.size() / stride_sz))
            : max_rows_by_m;
        const int avail_m = std::max(0, max_rows_by_remap);

        // Fast 3-phase lock-free parallel union path for multi-row chunks.
        if (pool != nullptr && pool->num_threads() > 1u &&
            avail_m >= 8 && topk_cap > 0 && bounce_rows_cap > 0) {
            if (try_plan_parallel_full_tile(
                    topk_idx, topk_counts, start_m, avail_m,
                    stride_sz, topk_cap, max_total_pos, bounce_rows_cap, *pool)) {
                return last_plan_;
            }
        }

        // Exact sequential greedy tile builder.
        uint32_t* __restrict__ map = row_to_local_.data();
        uint32_t* __restrict__ touched = touched_rows_.data();
        int32_t* __restrict__ remap_base = remap_topk_.data();
        int32_t* __restrict__ counts_base = tile_counts_.data();
        const std::size_t touched_cap = touched_rows_.size();
        const std::size_t remap_cap = remap_topk_.size();

        int unique_cnt = 0;
        int local_m = 0;
        constexpr int kPrefetchDist = 16;

        for (int m = start_m; m < M; ++m) {
            if (static_cast<std::size_t>(local_m) >= tile_counts_.size()) {
                break;
            }
            if (stride_sz > 0u &&
                static_cast<std::size_t>(local_m + 1) * stride_sz > remap_cap) {
                break;
            }

            int row_k = (topk_counts != nullptr) ? topk_counts[m] : topk_cap;
            if (row_k < 0) row_k = 0;
            if (row_k > topk_cap) row_k = topk_cap;

            // Guaranteed no overflow / no partial rollback needed when adding row m.
            if (row_k > bounce_rows_cap - unique_cnt) {
                break;
            }
            if (static_cast<std::size_t>(max_total_pos) > touched_cap &&
                static_cast<std::size_t>(row_k) > touched_cap - static_cast<std::size_t>(unique_cnt)) {
                break;
            }

            const int32_t* __restrict__ src_row =
                (topk_idx != nullptr) ? (topk_idx + static_cast<std::size_t>(m) * stride_sz) : nullptr;
            int32_t* __restrict__ dst_row = remap_base + static_cast<std::size_t>(local_m) * stride_sz;

            int out_k = 0;
            for (int j = 0; j < row_k; ++j) {
                if (j + kPrefetchDist < row_k) {
                    const int32_t pf = src_row[j + kPrefetchDist];
                    if (pf >= 0 && pf < max_total_pos) {
                        detail::prefetch_read_t0(map + static_cast<std::size_t>(pf));
                    }
                }
                const int32_t g_id = src_row[j];
                if (g_id < 0 || g_id >= max_total_pos) {
                    continue;
                }
                const uint32_t u_gid = static_cast<uint32_t>(g_id);
                uint32_t local_id = map[u_gid];
                if (local_id == kEmpty) {
                    local_id = static_cast<uint32_t>(unique_cnt);
                    map[u_gid] = local_id;
                    touched[unique_cnt] = u_gid;
                    ++unique_cnt;
                }
                dst_row[out_k++] = static_cast<int32_t>(local_id);
            }

            counts_base[local_m] = out_k;
            ++local_m;
        }

        last_topk_stride_ = stride_sz;
        last_plan_ = TilePlan{start_m, local_m, unique_cnt};
        return last_plan_;
    }

    TilePlan last_plan() const noexcept { return last_plan_; }
    int tile_m() const noexcept { return last_plan_.tile_m; }
    int unique_cnt() const noexcept { return last_plan_.unique_cnt; }
    std::size_t last_topk_stride() const noexcept { return last_topk_stride_; }

    const uint32_t* touched_rows_data() const noexcept { return touched_rows_.data(); }
    std::span<const uint32_t> touched_rows() const noexcept {
        return std::span<const uint32_t>(
            touched_rows_.data(), static_cast<std::size_t>(last_plan_.unique_cnt));
    }

    const int32_t* remap_topk_data() const noexcept { return remap_topk_.data(); }
    std::span<const int32_t> remap_topk() const noexcept {
        return std::span<const int32_t>(
            remap_topk_.data(),
            static_cast<std::size_t>(last_plan_.tile_m) * last_topk_stride_);
    }

    const int32_t* tile_counts_data() const noexcept { return tile_counts_.data(); }
    std::span<const int32_t> tile_counts() const noexcept {
        return std::span<const int32_t>(
            tile_counts_.data(), static_cast<std::size_t>(last_plan_.tile_m));
    }

    std::size_t row_to_local_capacity() const noexcept { return row_to_local_.size(); }
    std::size_t max_m_capacity() const noexcept { return max_m_; }
    std::size_t topk_capacity() const noexcept { return topk_cap_; }
    std::size_t remap_capacity_elems() const noexcept { return remap_topk_.size(); }

    std::size_t host_bytes_allocated() const noexcept {
        std::size_t bytes = row_to_local_.capacity() * sizeof(uint32_t)
                          + touched_rows_.capacity() * sizeof(uint32_t)
                          + remap_topk_.capacity() * sizeof(int32_t)
                          + tile_counts_.capacity() * sizeof(int32_t)
                          + worker_counts_.capacity() * sizeof(std::size_t)
                          + worker_offsets_.capacity() * sizeof(std::size_t);
        for (const auto& wv : worker_touched_) {
            bytes += wv.capacity() * sizeof(uint32_t);
        }
        return bytes;
    }

private:
    bool try_plan_parallel_full_tile(
        const int32_t* topk_idx,
        const int32_t* topk_counts,
        int start_m,
        int avail_m,
        std::size_t stride_sz,
        int topk_cap,
        int max_total_pos,
        int bounce_rows_cap,
        GatherThreadPool& pool)
    {
        const std::size_t max_threads = pool.num_threads();
        const std::size_t cap_w = static_cast<std::size_t>(bounce_rows_cap);
        const std::size_t touched_cap = touched_rows_.size();
        const std::size_t eff_limit = std::min(cap_w, touched_cap);
        if (eff_limit == 0u) return false;

        // Pre-allocate once; zero heap allocations on subsequent calls.
        ensure_parallel_scratch(static_cast<int>(max_threads), static_cast<int>(eff_limit));
        for (std::size_t t = 0u; t < max_threads; ++t) {
            worker_counts_[t] = 0u;
        }

        uint32_t* __restrict__ map = row_to_local_.data();
        std::atomic<bool> overflow{false};
        std::atomic<std::size_t> approx_unique{0u};
        constexpr int kPrefetchDist = 16;
        constexpr std::size_t kFlushBatch = 256u;

        // Phase 1: Parallel read-mostly mark into row_to_local_ (kEmpty -> kSeenRow).
        // Already-marked rows take a pure shared L1/L2/L3 read with zero atomics.
        // Skip map prefetching when row_to_local_ <= 8 MiB (<= 2M rows) to avoid
        // issuing millions of redundant prefetcht0 instructions inside 96 MiB L3.
        const bool prefetch_map = (max_total_pos > (2 * 1024 * 1024));
        auto run_phase1 = [&]<bool DoPrefetch>() noexcept {
            pool.parallel_for(
                static_cast<std::size_t>(avail_m), 1u,
                [&](std::size_t tid, std::size_t begin, std::size_t end) noexcept {
                    if (overflow.load(std::memory_order_relaxed)) {
                        worker_counts_[tid] = 0u;
                        return;
                    }
                    uint32_t* __restrict__ wbuf = worker_touched_[tid].data();
                    std::size_t wcnt = 0u;
                    std::size_t unpub = 0u;

                    for (std::size_t lm = begin; lm < end; ++lm) {
                        if (overflow.load(std::memory_order_relaxed)) break;
                        const int gm = start_m + static_cast<int>(lm);
                        int row_k = (topk_counts != nullptr) ? topk_counts[gm] : topk_cap;
                        if (row_k < 0) row_k = 0;
                        if (row_k > topk_cap) row_k = topk_cap;

                        const int32_t* __restrict__ src_row =
                            topk_idx + static_cast<std::size_t>(gm) * stride_sz;
                        for (int j = 0; j < row_k; ++j) {
                            if constexpr (DoPrefetch) {
                                if (j + kPrefetchDist < row_k) {
                                    const int32_t pf = src_row[j + kPrefetchDist];
                                    if (pf >= 0 && pf < max_total_pos) {
                                        detail::prefetch_read_t0(map + static_cast<std::size_t>(pf));
                                    }
                                }
                            }
                            const int32_t g_id = src_row[j];
                            if (g_id < 0 || g_id >= max_total_pos) continue;
                            const uint32_t u_gid = static_cast<uint32_t>(g_id);
                            if (__atomic_load_n(&map[u_gid], __ATOMIC_RELAXED) == kEmpty) {
                                // Check capacity strictly BEFORE CAS so zero kSeenRow ever leaks.
                                if (wcnt >= eff_limit) {
                                    overflow.store(true, std::memory_order_relaxed);
                                    break;
                                }
                                uint32_t expected = kEmpty;
                                if (__atomic_compare_exchange_n(
                                        &map[u_gid], &expected, kSeenRow,
                                        /*weak=*/false, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
                                    wbuf[wcnt++] = u_gid;
                                    if (++unpub == kFlushBatch) {
                                        const std::size_t tot =
                                            approx_unique.fetch_add(kFlushBatch, std::memory_order_relaxed) + kFlushBatch;
                                        unpub = 0u;
                                        if (tot > eff_limit) {
                                            overflow.store(true, std::memory_order_relaxed);
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    worker_counts_[tid] = wcnt;
                });
        };
        if (prefetch_map) {
            run_phase1.template operator()<true>();
        } else {
            run_phase1.template operator()<false>();
        }

        std::size_t total_unique = 0u;
        for (std::size_t t = 0u; t < max_threads; ++t) {
            worker_offsets_[t] = total_unique;
            total_unique += worker_counts_[t];
        }

        if (overflow.load(std::memory_order_relaxed) || total_unique > eff_limit) {
            // Parallel clean rollback of every kSeenRow we inserted, then let caller
            // run exact sequential greedy tiling starting at start_m.
            pool.parallel_for(
                max_threads, 1u,
                [&]([[maybe_unused]] std::size_t tid, std::size_t begin, std::size_t end) noexcept {
                    for (std::size_t w = begin; w < end; ++w) {
                        const uint32_t* __restrict__ wbuf = worker_touched_[w].data();
                        const std::size_t wcnt = worker_counts_[w];
                        for (std::size_t i = 0u; i < wcnt; ++i) {
                            map[wbuf[i]] = kEmpty;
                        }
                    }
                });
            return false;
        }

        // Phase 2: Assign exact contiguous local IDs [0..total_unique) and populate touched_rows_.
        uint32_t* __restrict__ touched = touched_rows_.data();
        pool.parallel_for(
            max_threads, 1u,
            [&]([[maybe_unused]] std::size_t tid, std::size_t begin, std::size_t end) noexcept {
                for (std::size_t w = begin; w < end; ++w) {
                    const uint32_t* __restrict__ wbuf = worker_touched_[w].data();
                    const std::size_t wcnt = worker_counts_[w];
                    const std::size_t off = worker_offsets_[w];
                    for (std::size_t i = 0u; i < wcnt; ++i) {
                        const uint32_t u_gid = wbuf[i];
                        const uint32_t loc = static_cast<uint32_t>(off + i);
                        touched[loc] = u_gid;
                        map[u_gid] = loc;
                    }
                }
            });

        // Phase 3: Pure read-only parallel remap into compacted remap_topk_ + tile_counts_.
        int32_t* __restrict__ remap_base = remap_topk_.data();
        int32_t* __restrict__ counts_base = tile_counts_.data();
        auto run_phase3 = [&]<bool DoPrefetch>() noexcept {
            pool.parallel_for(
                static_cast<std::size_t>(avail_m), 1u,
                [&]([[maybe_unused]] std::size_t tid, std::size_t begin, std::size_t end) noexcept {
                    for (std::size_t lm = begin; lm < end; ++lm) {
                        const int gm = start_m + static_cast<int>(lm);
                        int row_k = (topk_counts != nullptr) ? topk_counts[gm] : topk_cap;
                        if (row_k < 0) row_k = 0;
                        if (row_k > topk_cap) row_k = topk_cap;

                        const int32_t* __restrict__ src_row =
                            topk_idx + static_cast<std::size_t>(gm) * stride_sz;
                        int32_t* __restrict__ dst_row =
                            remap_base + lm * stride_sz;

                        int out_k = 0;
                        for (int j = 0; j < row_k; ++j) {
                            if constexpr (DoPrefetch) {
                                if (j + kPrefetchDist < row_k) {
                                    const int32_t pf = src_row[j + kPrefetchDist];
                                    if (pf >= 0 && pf < max_total_pos) {
                                        detail::prefetch_read_t0(map + static_cast<std::size_t>(pf));
                                    }
                                }
                            }
                            const int32_t g_id = src_row[j];
                            if (g_id < 0 || g_id >= max_total_pos) continue;
                            dst_row[out_k++] = static_cast<int32_t>(map[static_cast<uint32_t>(g_id)]);
                        }
                        counts_base[lm] = out_k;
                    }
                });
        };
        if (prefetch_map) {
            run_phase3.template operator()<true>();
        } else {
            run_phase3.template operator()<false>();
        }

        last_topk_stride_ = stride_sz;
        last_plan_ = TilePlan{start_m, avail_m, static_cast<int>(total_unique)};
        return true;
    }

    std::vector<uint32_t> row_to_local_;
    std::vector<uint32_t> touched_rows_;
    std::vector<int32_t>  remap_topk_;
    std::vector<int32_t>  tile_counts_;

    // Lazy per-worker scratch used only when plan_next_tile(..., pool) is called.
    std::vector<std::vector<uint32_t>> worker_touched_;
    std::vector<std::size_t>           worker_counts_;
    std::vector<std::size_t>           worker_offsets_;

    std::size_t max_seq_len_ = 0u;
    std::size_t max_m_ = 0u;
    std::size_t topk_cap_ = 0u;
    std::size_t max_remap_stride_ = 0u;
    std::size_t last_topk_stride_ = 0u;
    TilePlan last_plan_{};
};

// ============================================================================
// Parallel Multi-Threaded Gather (software-prefetched, 240 B specialized)
// ============================================================================

namespace detail {

struct GatherJobCtx {
    uint8_t* dst_bounce_half = nullptr;
    const uint8_t* src_pageable_kv = nullptr;
    const uint32_t* touched_rows = nullptr;
    std::size_t row_bytes = 0u;
    std::size_t src_row_count = 0u;
    std::size_t prefetch_ahead = kDefaultPrefetchAheadRows;
};

template <bool Fixed240, bool CheckBounds>
inline void gather_range_impl(
    const GatherJobCtx& job,
    std::size_t begin,
    std::size_t end) noexcept
{
    constexpr std::size_t kRb240 = kDefaultK4V2RowBytes;
    const std::size_t rb = Fixed240 ? kRb240 : job.row_bytes;
    const std::size_t pf_ahead = job.prefetch_ahead;
    const uint8_t* __restrict__ src_base = job.src_pageable_kv;
    uint8_t* __restrict__ dst_base = job.dst_bounce_half;
    const uint32_t* __restrict__ ids = job.touched_rows;
    const std::size_t src_cap = job.src_row_count;

    // Prime initial prefetch window.
    const std::size_t prime_end = std::min(end, begin + pf_ahead);
    for (std::size_t u = begin; u < prime_end; ++u) {
        const std::size_t g_id = static_cast<std::size_t>(ids[u]);
        if constexpr (CheckBounds) {
            if (g_id >= src_cap) continue;
        }
        const uint8_t* p = src_base + g_id * rb;
        if constexpr (Fixed240) {
            prefetch_read_row_240(p);
        } else {
            prefetch_read_row_generic(p, rb);
        }
    }

    for (std::size_t u = begin; u < end; ++u) {
        const std::size_t pf_u = u + pf_ahead;
        if (pf_u < end) {
            const std::size_t pf_gid = static_cast<std::size_t>(ids[pf_u]);
            if (!CheckBounds || pf_gid < src_cap) {
                const uint8_t* p = src_base + pf_gid * rb;
                if constexpr (Fixed240) {
                    prefetch_read_row_240(p);
                } else {
                    prefetch_read_row_generic(p, rb);
                }
            }
        }

        const std::size_t g_id = static_cast<std::size_t>(ids[u]);
        uint8_t* dst = dst_base + u * rb;
        if constexpr (CheckBounds) {
            if (g_id >= src_cap) {
                std::memset(dst, 0, rb);
                continue;
            }
        }
        const uint8_t* src = src_base + g_id * rb;
        if constexpr (Fixed240) {
            copy_row_240(dst, src);
        } else {
            std::memcpy(dst, src, rb);
        }
    }
}

inline void gather_dispatch_task(
    void* task_ctx,
    [[maybe_unused]] std::size_t tid,
    std::size_t begin,
    std::size_t end) noexcept
{
    const auto& job = *static_cast<const GatherJobCtx*>(task_ctx);
    const bool fixed240 = (job.row_bytes == kDefaultK4V2RowBytes);
    const bool check_bounds = (job.src_row_count > 0u);
    if (fixed240) {
        if (check_bounds) {
            gather_range_impl<true, true>(job, begin, end);
        } else {
            gather_range_impl<true, false>(job, begin, end);
        }
    } else {
        if (check_bounds) {
            gather_range_impl<false, true>(job, begin, end);
        } else {
            gather_range_impl<false, false>(job, begin, end);
        }
    }
}

} // namespace detail

// Dispatches via optional callback hook (single-threaded if hook.fn == nullptr).
inline void gather_rows_parallel(
    uint8_t* dst_bounce_half,
    const uint8_t* src_pageable_kv,
    const uint32_t* touched_rows,
    int unique_cnt,
    std::size_t row_bytes,
    ParallelDispatchHook dispatch_hook,
    std::size_t prefetch_ahead = kDefaultPrefetchAheadRows,
    std::size_t min_chunk = kDefaultMinGatherChunk,
    std::size_t src_row_count = 0u)
{
    if (unique_cnt <= 0 || row_bytes == 0u) return;
    if (dst_bounce_half == nullptr || src_pageable_kv == nullptr || touched_rows == nullptr) {
        throw std::invalid_argument("gather_rows_parallel: null pointer with unique_cnt > 0");
    }

    detail::GatherJobCtx ctx{
        dst_bounce_half,
        src_pageable_kv,
        touched_rows,
        row_bytes,
        src_row_count,
        std::min<std::size_t>(prefetch_ahead, 64u)
    };
    const std::size_t count = static_cast<std::size_t>(unique_cnt);
    if (dispatch_hook) {
        dispatch_hook.fn(dispatch_hook.user_ctx, count, min_chunk, &detail::gather_dispatch_task, &ctx);
    } else {
        detail::gather_dispatch_task(&ctx, 0u, 0u, count);
    }
}

// Dispatches via a persistent GatherThreadPool (if pool == nullptr, runs single-threaded).
inline void gather_rows_parallel(
    uint8_t* dst_bounce_half,
    const uint8_t* src_pageable_kv,
    const uint32_t* touched_rows,
    int unique_cnt,
    std::size_t row_bytes,
    GatherThreadPool* pool,
    std::size_t prefetch_ahead = kDefaultPrefetchAheadRows,
    std::size_t min_chunk = kDefaultMinGatherChunk,
    std::size_t src_row_count = 0u)
{
    ParallelDispatchHook hook = (pool != nullptr) ? pool->as_hook() : ParallelDispatchHook{};
    gather_rows_parallel(
        dst_bounce_half, src_pageable_kv, touched_rows, unique_cnt, row_bytes,
        hook, prefetch_ahead, min_chunk, src_row_count);
}

inline void gather_rows_parallel(
    uint8_t* dst_bounce_half,
    const uint8_t* src_pageable_kv,
    const uint32_t* touched_rows,
    int unique_cnt,
    std::size_t row_bytes,
    GatherThreadPool& pool,
    std::size_t prefetch_ahead = kDefaultPrefetchAheadRows,
    std::size_t min_chunk = kDefaultMinGatherChunk,
    std::size_t src_row_count = 0u)
{
    gather_rows_parallel(
        dst_bounce_half, src_pageable_kv, touched_rows, unique_cnt, row_bytes,
        pool.as_hook(), prefetch_ahead, min_chunk, src_row_count);
}

// Convenience wrapper gathering the planner's current tile.
inline void gather_planned_tile(
    const PageableTiledGatherPlanner& planner,
    uint8_t* dst_bounce_half,
    const uint8_t* src_pageable_kv,
    std::size_t row_bytes,
    GatherThreadPool& pool,
    std::size_t prefetch_ahead = kDefaultPrefetchAheadRows,
    std::size_t min_chunk = kDefaultMinGatherChunk,
    std::size_t src_row_count = 0u)
{
    gather_rows_parallel(
        dst_bounce_half, src_pageable_kv,
        planner.touched_rows_data(), planner.unique_cnt(),
        row_bytes, pool, prefetch_ahead, min_chunk, src_row_count);
}

// ============================================================================
// Parallel CPU Indexer Query Helper (reuses persistent GatherThreadPool)
// ============================================================================

class ParallelIdxQueryHelper {
public:
    explicit ParallelIdxQueryHelper(GatherThreadPool& pool) noexcept : pool_(pool) {}

    // Executes query_fn(m) or query_fn(tid, m) for all m in [0, M) across pool_.
    // Intended to replace the serial loop at nemochonk_engine.cu:11066-11103:
    //   1) Build all missing full block summaries ONCE up to total_pos / blk_sz.
    //   2) Do not concurrently mutate a shared tail block summary inside query_fn.
    template <typename QueryFn>
    void run_parallel_queries(int M, QueryFn&& query_fn, std::size_t min_chunk = 1u) const {
        if (M <= 0) return;
        pool_.parallel_for(
            static_cast<std::size_t>(M),
            std::max<std::size_t>(1u, min_chunk),
            [&query_fn]([[maybe_unused]] std::size_t tid, std::size_t begin, std::size_t end) {
                for (std::size_t m = begin; m < end; ++m) {
                    if constexpr (std::is_invocable_v<QueryFn&, std::size_t, int>) {
                        query_fn(tid, static_cast<int>(m));
                    } else {
                        query_fn(static_cast<int>(m));
                    }
                }
            });
    }

    template <typename QueryFn>
    static void run_parallel_queries(
        GatherThreadPool& pool,
        int M,
        QueryFn&& query_fn,
        std::size_t min_chunk = 1u)
    {
        ParallelIdxQueryHelper helper(pool);
        helper.run_parallel_queries(M, std::forward<QueryFn>(query_fn), min_chunk);
    }

private:
    GatherThreadPool& pool_;
};

template <typename QueryFn>
inline void run_parallel_queries(
    GatherThreadPool& pool,
    int M,
    QueryFn&& query_fn,
    std::size_t min_chunk = 1u)
{
    ParallelIdxQueryHelper::run_parallel_queries(pool, M, std::forward<QueryFn>(query_fn), min_chunk);
}

} // namespace hf::nemochonk::pageable_gather
