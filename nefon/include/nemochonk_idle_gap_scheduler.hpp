#pragma once

// ============================================================================
// Wave-98 T3: Preemptible Tool-Call Idle-Gap Background Scheduler
//
// Strictly gated by NEFON_IDLE_GAP_SCHEDULER=1 (default "0").
// Delay after last active request completes is NEFON_IDLE_GAP_DELAY_MS
// (clamped to [50, 5000], default 250 ms).
//
// Key guarantees:
//   - 0 background threads spawned when disabled (or until a task is enqueued).
//   - Single low-priority background thread (best-effort SCHED_IDLE on Linux).
//   - Strict zero-overlap preemption (< 1 ms latency): every active request
//     increments active_requests_, raises preempt_flag_, and waits for any
//     bounded in-flight micro-chunk (<= 256 KiB / <= 1 ms) to exit before
//     proceeding.
//   - Clean RAII join in destructor.
//   - Pluggable priority queue for:
//       (1) CoW sparse NVMe prefix flush       (TaskKind::CowNvmePrefixFlush)
//       (2) Super4096/Box64 summary maint.     (TaskKind::SummaryMaintenance)
//       (3) OpticPak mmap prefetch / staging   (TaskKind::OpticPakPrefetch)
// ============================================================================

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

namespace hf {
namespace nemochonk {
namespace idle_gap {

inline constexpr int     kMinDelayMs     = 50;
inline constexpr int     kMaxDelayMs     = 5000;
inline constexpr int     kDefaultDelayMs = 250;
inline constexpr size_t  kMaxSliceBytes  = 256u * 1024u; // 256 KiB bounded micro-chunk
inline constexpr int64_t kMaxSliceUs     = 1000;         // 1 ms slice budget

enum class TaskKind : uint8_t {
    CowNvmePrefixFlush = 0, // Priority 1: CoW sparse NVMe prefix flush
    SummaryMaintenance = 1, // Priority 2: Super4096 / Box64 summary maintenance
    OpticPakPrefetch   = 2, // Priority 3: OpticPak mmap prefetch / cassette staging
};

inline const char* task_kind_name(TaskKind k) noexcept {
    switch (k) {
        case TaskKind::CowNvmePrefixFlush: return "cow_nvme_prefix_flush";
        case TaskKind::SummaryMaintenance: return "summary_maintenance";
        case TaskKind::OpticPakPrefetch:   return "opticpak_prefetch";
    }
    return "unknown";
}

enum class TaskPriority : uint8_t {
    High   = 0,
    Normal = 1,
    Low    = 2,
};

inline TaskPriority default_priority_for_kind(TaskKind k) noexcept {
    switch (k) {
        case TaskKind::CowNvmePrefixFlush: return TaskPriority::High;
        case TaskKind::SummaryMaintenance: return TaskPriority::Normal;
        case TaskKind::OpticPakPrefetch:   return TaskPriority::Low;
    }
    return TaskPriority::Normal;
}

enum class StepResult : uint8_t {
    Done      = 0,
    Yield     = 1,
    Preempted = 2,
};

struct TaskContext {
    const std::atomic<bool>* preempt_flag = nullptr;
    const std::atomic<int>*  active_requests = nullptr;
    const std::atomic<bool>* stop_flag = nullptr;
    size_t   max_slice_bytes = kMaxSliceBytes;
    int64_t  max_slice_us    = kMaxSliceUs;
    uint64_t slice_index     = 0u;
    size_t   cursor_bytes    = 0u;

    bool should_preempt() const noexcept {
        return (preempt_flag && preempt_flag->load(std::memory_order_acquire)) ||
               (active_requests && active_requests->load(std::memory_order_acquire) > 0) ||
               (stop_flag && stop_flag->load(std::memory_order_acquire));
    }
};

using TaskStepFn = std::function<StepResult(TaskContext&)>;

struct Stats {
    bool     enabled = false;
    int      delay_ms = kDefaultDelayMs;
    uint64_t tasks_completed = 0u;
    uint64_t tasks_preempted = 0u;
    uint64_t idle_windows_harvested = 0u;
    double   avg_preempt_us = 0.0;
    double   max_preempt_us = 0.0;
    uint64_t preempt_events = 0u;
    size_t   queued_tasks = 0u;
    bool     thread_started = false;
};

inline int clamp_delay_ms(int ms) noexcept {
    return std::clamp(ms, kMinDelayMs, kMaxDelayMs);
}

inline bool parse_bool_env(const char* s) noexcept {
    if (!s || s[0] == '\0') return false;
    return s[0] == '1' || s[0] == 't' || s[0] == 'T' || s[0] == 'y' || s[0] == 'Y';
}

inline int parse_delay_ms_env(const char* s) noexcept {
    if (!s || s[0] == '\0') return kDefaultDelayMs;
    char* endp = nullptr;
    const long v = std::strtol(s, &endp, 10);
    if (endp == s || *endp != '\0') return kDefaultDelayMs;
    return clamp_delay_ms(static_cast<int>(v));
}

class IdleGapScheduler {
public:
    IdleGapScheduler() noexcept = default;
    ~IdleGapScheduler() { stop(); }

    IdleGapScheduler(const IdleGapScheduler&) = delete;
    IdleGapScheduler& operator=(const IdleGapScheduler&) = delete;

    void configure(bool enabled, int delay_ms) noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        delay_ms_ = clamp_delay_ms(delay_ms);
        delay_ns_ = static_cast<int64_t>(delay_ms_) * 1000000LL;
        enabled_.store(enabled, std::memory_order_release);
        if (!enabled) {
            preempt_flag_.store(true, std::memory_order_release);
            cv_.notify_all();
        } else if (active_requests_.load(std::memory_order_acquire) == 0) {
            last_request_end_ns_ = steady_now_ns();
            preempt_flag_.store(false, std::memory_order_release);
            cv_.notify_one();
        }
    }

    bool enabled() const noexcept { return enabled_.load(std::memory_order_acquire); }
    int delay_ms() const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        return delay_ms_;
    }

    bool thread_started() const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        return thread_started_;
    }

    bool should_preempt() const noexcept {
        return preempt_flag_.load(std::memory_order_acquire) ||
               active_requests_.load(std::memory_order_acquire) > 0 ||
               stop_flag_.load(std::memory_order_acquire);
    }

    // Enqueue a bounded, preemptible background task.
    // Lazily spawns the single background thread on first enqueue when enabled.
    bool enqueue(TaskKind kind, std::string name, TaskStepFn step, TaskPriority prio) {
        if (!step) return false;
        std::lock_guard<std::mutex> lk(mtx_);
        if (!enabled_.load(std::memory_order_acquire) || stop_flag_.load(std::memory_order_acquire)) {
            return false;
        }
        QueuedTask qt;
        qt.kind = kind;
        qt.priority = prio;
        qt.seq_id = next_seq_id_++;
        qt.name = std::move(name);
        qt.step = std::move(step);
        queue_.push(std::move(qt));
        if (!thread_started_) {
            stop_requested_ = false;
            worker_ = std::thread([this]() { worker_loop(); });
            thread_started_ = true;
        }
        cv_.notify_one();
        return true;
    }

    bool enqueue(TaskKind kind, std::string name, TaskStepFn step) {
        return enqueue(kind, std::move(name), std::move(step), default_priority_for_kind(kind));
    }

    // Called at start of every incoming inference request.
    // Guarantees strictly zero concurrent overlap between active request and background slice.
    void on_request_begin() noexcept {
        if (!enabled_.load(std::memory_order_acquire)) return;
        std::unique_lock<std::mutex> lk(mtx_);
        active_requests_.fetch_add(1, std::memory_order_acq_rel);
        preempt_flag_.store(true, std::memory_order_release);
        in_idle_window_ = false;
        if (bg_running_.load(std::memory_order_acquire)) {
            const int64_t t0 = steady_now_ns();
            bg_done_cv_.wait(lk, [this]() {
                return !bg_running_.load(std::memory_order_acquire);
            });
            const int64_t dt_ns = std::max<int64_t>(0, steady_now_ns() - t0);
            total_preempt_ns_ += static_cast<uint64_t>(dt_ns);
            if (static_cast<uint64_t>(dt_ns) > max_preempt_ns_) {
                max_preempt_ns_ = static_cast<uint64_t>(dt_ns);
            }
            ++preempt_events_;
        }
    }

    void on_request_end() noexcept {
        if (!enabled_.load(std::memory_order_acquire)) return;
        std::lock_guard<std::mutex> lk(mtx_);
        const int prev = active_requests_.load(std::memory_order_relaxed);
        if (prev <= 0) return;
        if (active_requests_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            last_request_end_ns_ = steady_now_ns();
            if (!stop_requested_ && enabled_.load(std::memory_order_relaxed)) {
                preempt_flag_.store(false, std::memory_order_release);
                cv_.notify_one();
            }
        }
    }

    class RequestGuard {
    public:
        explicit RequestGuard(IdleGapScheduler& s) noexcept : sched_(s) {
            if (sched_.enabled()) {
                active_ = true;
                sched_.on_request_begin();
            }
        }
        ~RequestGuard() noexcept {
            if (active_) {
                active_ = false;
                sched_.on_request_end();
            }
        }
        RequestGuard(const RequestGuard&) = delete;
        RequestGuard& operator=(const RequestGuard&) = delete;

    private:
        IdleGapScheduler& sched_;
        bool active_ = false;
    };

    void stop() noexcept {
        std::thread to_join;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_requested_ = true;
            stop_flag_.store(true, std::memory_order_release);
            preempt_flag_.store(true, std::memory_order_release);
            cv_.notify_all();
            if (worker_.joinable()) {
                to_join = std::move(worker_);
            }
            thread_started_ = false;
        }
        if (to_join.joinable()) {
            to_join.join();
        }
    }

    Stats stats() const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        Stats s;
        s.enabled = enabled_.load(std::memory_order_relaxed);
        s.delay_ms = delay_ms_;
        s.tasks_completed = tasks_completed_;
        s.tasks_preempted = tasks_preempted_;
        s.idle_windows_harvested = idle_windows_harvested_;
        s.preempt_events = preempt_events_;
        s.avg_preempt_us = (preempt_events_ > 0u)
            ? (static_cast<double>(total_preempt_ns_) / static_cast<double>(preempt_events_) / 1000.0)
            : 0.0;
        s.max_preempt_us = static_cast<double>(max_preempt_ns_) / 1000.0;
        s.queued_tasks = queue_.size();
        s.thread_started = thread_started_;
        return s;
    }

private:
    struct QueuedTask {
        TaskKind     kind = TaskKind::SummaryMaintenance;
        TaskPriority priority = TaskPriority::Normal;
        uint64_t     seq_id = 0u;
        uint64_t     slice_index = 0u;
        size_t       cursor_bytes = 0u;
        std::string  name;
        TaskStepFn   step;
    };

    struct TaskCmp {
        bool operator()(const QueuedTask& a, const QueuedTask& b) const noexcept {
            if (a.priority != b.priority) {
                return static_cast<uint8_t>(a.priority) > static_cast<uint8_t>(b.priority);
            }
            return a.seq_id > b.seq_id;
        }
    };

    static int64_t steady_now_ns() noexcept {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    static void lower_thread_priority() noexcept {
#if defined(__linux__)
        sched_param sp{};
        sp.sched_priority = 0;
        (void)pthread_setschedparam(pthread_self(), SCHED_IDLE, &sp);
        (void)pthread_setname_np(pthread_self(), "mslot-idlegap");
#endif
    }

    void worker_loop() {
        lower_thread_priority();
        while (true) {
            QueuedTask task;
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_.wait(lk, [this]() {
                    return stop_requested_ ||
                           (!queue_.empty() &&
                            enabled_.load(std::memory_order_acquire) &&
                            active_requests_.load(std::memory_order_acquire) == 0 &&
                            !preempt_flag_.load(std::memory_order_acquire));
                });
                if (stop_requested_) break;
                if (queue_.empty() || !enabled_.load(std::memory_order_acquire) ||
                    active_requests_.load(std::memory_order_acquire) > 0 ||
                    preempt_flag_.load(std::memory_order_acquire)) {
                    continue;
                }

                const int64_t now_ns = steady_now_ns();
                const int64_t ready_ns = last_request_end_ns_ + delay_ns_;
                if (now_ns < ready_ns) {
                    const auto wait_dur = std::chrono::nanoseconds(ready_ns - now_ns);
                    cv_.wait_for(lk, wait_dur, [this]() {
                        return stop_requested_ ||
                               !enabled_.load(std::memory_order_acquire) ||
                               active_requests_.load(std::memory_order_acquire) > 0 ||
                               preempt_flag_.load(std::memory_order_acquire);
                    });
                    continue;
                }

                if (!in_idle_window_) {
                    in_idle_window_ = true;
                    ++idle_windows_harvested_;
                }

                task = std::move(const_cast<QueuedTask&>(queue_.top()));
                queue_.pop();
                bg_running_.store(true, std::memory_order_release);
            }

            TaskContext ctx;
            ctx.preempt_flag = &preempt_flag_;
            ctx.active_requests = &active_requests_;
            ctx.stop_flag = &stop_flag_;
            ctx.max_slice_bytes = kMaxSliceBytes;
            ctx.max_slice_us = kMaxSliceUs;
            ctx.slice_index = task.slice_index;
            ctx.cursor_bytes = task.cursor_bytes;

            StepResult res = StepResult::Done;
            try {
                res = task.step(ctx);
            } catch (...) {
                // Fail-safe: never crash the server from a background maintenance slice.
                res = StepResult::Done;
            }

            task.slice_index = ctx.slice_index + 1u;
            task.cursor_bytes = ctx.cursor_bytes;

            {
                std::lock_guard<std::mutex> lk(mtx_);
                bg_running_.store(false, std::memory_order_release);
                bg_done_cv_.notify_all();

                if (res == StepResult::Done) {
                    ++tasks_completed_;
                    if (queue_.empty()) {
                        in_idle_window_ = false;
                    }
                } else {
                    const bool preempted = (res == StepResult::Preempted) ||
                                           preempt_flag_.load(std::memory_order_acquire) ||
                                           active_requests_.load(std::memory_order_acquire) > 0;
                    if (preempted && !stop_requested_) {
                        ++tasks_preempted_;
                        in_idle_window_ = false;
                    }
                    queue_.push(std::move(task));
                }
            }
        }
    }

    mutable std::mutex mtx_;
    std::condition_variable cv_;
    std::condition_variable bg_done_cv_;
    std::priority_queue<QueuedTask, std::vector<QueuedTask>, TaskCmp> queue_;
    std::thread worker_;

    std::atomic<bool> enabled_{false};
    std::atomic<bool> preempt_flag_{false};
    std::atomic<int>  active_requests_{0};
    std::atomic<bool> bg_running_{false};
    std::atomic<bool> stop_flag_{false};

    int      delay_ms_ = kDefaultDelayMs;
    int64_t  delay_ns_ = static_cast<int64_t>(kDefaultDelayMs) * 1000000LL;
    int64_t  last_request_end_ns_ = 0;
    bool     stop_requested_ = false;
    bool     thread_started_ = false;
    bool     in_idle_window_ = false;
    uint64_t next_seq_id_ = 1u;

    uint64_t tasks_completed_ = 0u;
    uint64_t tasks_preempted_ = 0u;
    uint64_t idle_windows_harvested_ = 0u;
    uint64_t total_preempt_ns_ = 0u;
    uint64_t max_preempt_ns_ = 0u;
    uint64_t preempt_events_ = 0u;
};

} // namespace idle_gap
} // namespace nemochonk
} // namespace hf
