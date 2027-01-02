#pragma once
// ============================================================================
// Wave-151-A: AQL-2 Non-Blocking Async Submit + Low-Latency BatchDecode Wait
//             + Bounded SIGTERM Shutdown Join Guard
//
// Header-only C++20, zero <regex>, zero HIP/HSA dependencies.
// Compiles cleanly under -Wall -Wextra -Werror -Wpedantic -UNDEBUG.
//
// Pillar 1 (AQL-2 Async Submit / Wait Split):
//   - Gates under NEFON_B4_AQL2_ASYNC_SUBMIT (default "0" = legacy sync).
//   - Replaces 7 ms /dev/kfd HSA_WAIT_STATE_BLOCKED sleep on BatchDecode with
//     bounded microsecond HSA_WAIT_STATE_ACTIVE spin + 50 us micro-yield.
//   - Provides 1-step pipelined AsyncReplayStateMachine + thread-local drain
//     hook registry so NefonAqlBridgePage (4 KiB fixed layout, zero new fields)
//     and BridgeStreamTracker deterministically drain pending work before any
//     D2H read, H2D write, dirty-stream sync, or teardown (0 RAW/WAW, 0 leaks).
//
// Pillar 2 (Bounded SIGTERM Shutdown):
//   - Gates under NEFON_SHUTDOWN_JOIN_TIMEOUT_MS (default "2000", [50..30000]).
//   - BoundedJoinGuard waits on a shared_ptr<DoneSignal> with timeout before
//     detaching cleanly and logging a loud diagnostic warning instead of
//     deadlocking SIGTERM forever on a stalled GPU/Pro7 worker call.
// ============================================================================

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

namespace hf {
namespace nemochonk {
namespace w151a {

// ============================================================================
// 0. Environment Flags & Parsing
// ============================================================================

inline constexpr const char* kEnvAql2AsyncSubmit = "NEFON_B4_AQL2_ASYNC_SUBMIT";
inline constexpr const char* kEnvShutdownJoinTimeoutMs = "NEFON_SHUTDOWN_JOIN_TIMEOUT_MS";

inline constexpr uint64_t kDefaultShutdownJoinTimeoutMs = 2000ULL;
inline constexpr uint64_t kMinShutdownJoinTimeoutMs = 50ULL;
inline constexpr uint64_t kMaxShutdownJoinTimeoutMs = 30000ULL;
inline constexpr uint64_t kWatchdogSlackMs = 500ULL;

inline constexpr uint64_t kDefaultBatchDecodeActiveSpinNs = 150'000ULL;  // 150 us
inline constexpr uint64_t kDefaultBatchDecodeMicroYieldNs = 50'000ULL;   // 50 us
inline constexpr uint64_t kDefaultAsyncWaitTimeoutNs = 2'000'000'000ULL; // 2 s

inline bool parse_bool_env(const char* v) noexcept {
    if (!v || v[0] == '\0') return false;
    return std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 ||
           std::strcmp(v, "TRUE") == 0 || std::strcmp(v, "on") == 0 ||
           std::strcmp(v, "yes") == 0;
}

inline uint64_t parse_shutdown_join_timeout_ms(const char* v) noexcept {
    if (!v || v[0] == '\0') return kDefaultShutdownJoinTimeoutMs;
    char* end = nullptr;
    const long long parsed = std::strtoll(v, &end, 10);
    if (end == v || *end != '\0' || parsed <= 0) {
        return kDefaultShutdownJoinTimeoutMs;
    }
    const uint64_t uval = static_cast<uint64_t>(parsed);
    return std::clamp(uval, kMinShutdownJoinTimeoutMs, kMaxShutdownJoinTimeoutMs);
}

inline uint64_t compute_watchdog_deadline_ms(uint64_t join_timeout_ms) noexcept {
    const uint64_t clamped = std::clamp(join_timeout_ms, kMinShutdownJoinTimeoutMs, kMaxShutdownJoinTimeoutMs);
    return std::min<uint64_t>(clamped + kWatchdogSlackMs, kMaxShutdownJoinTimeoutMs + kWatchdogSlackMs);
}

// Thread-safe test override (-1 = read env, 0 = force off, 1 = force on).
inline std::atomic<int>& aql2_async_submit_test_override() noexcept {
    static std::atomic<int> ov{-1};
    return ov;
}

inline bool aql2_async_submit_enabled() noexcept {
    const int ov = aql2_async_submit_test_override().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return parse_bool_env(std::getenv(kEnvAql2AsyncSubmit));
}

inline uint64_t shutdown_join_timeout_ms() noexcept {
    return parse_shutdown_join_timeout_ms(std::getenv(kEnvShutdownJoinTimeoutMs));
}

// ============================================================================
// 1. Per-Step Telemetry (Aql2AsyncStats)
// ============================================================================

struct Aql2AsyncStatsSnapshot {
    uint64_t async_submits = 0u;
    uint64_t deferred_drains = 0u;
    uint64_t pipeline_prev_drains = 0u;
    uint64_t d2h_barrier_drains = 0u;
    uint64_t h2d_barrier_drains = 0u;
    uint64_t teardown_drains = 0u;
    uint64_t avoided_blocked_sleeps = 0u;
    uint64_t active_poll_waits = 0u;
    uint64_t micro_yield_sleeps = 0u;
    uint64_t wait_timeouts = 0u;
    uint64_t not_submitted_fallbacks = 0u;
    uint64_t total_wait_us = 0u;
    uint64_t max_wait_us = 0u;
};

struct Aql2AsyncStats {
    std::atomic<uint64_t> async_submits{0u};
    std::atomic<uint64_t> deferred_drains{0u};
    std::atomic<uint64_t> pipeline_prev_drains{0u};
    std::atomic<uint64_t> d2h_barrier_drains{0u};
    std::atomic<uint64_t> h2d_barrier_drains{0u};
    std::atomic<uint64_t> teardown_drains{0u};
    std::atomic<uint64_t> avoided_blocked_sleeps{0u};
    std::atomic<uint64_t> active_poll_waits{0u};
    std::atomic<uint64_t> micro_yield_sleeps{0u};
    std::atomic<uint64_t> wait_timeouts{0u};
    std::atomic<uint64_t> not_submitted_fallbacks{0u};
    std::atomic<uint64_t> total_wait_us{0u};
    std::atomic<uint64_t> max_wait_us{0u};

    void record_wait_us(uint64_t wait_us) noexcept {
        total_wait_us.fetch_add(wait_us, std::memory_order_relaxed);
        uint64_t prev = max_wait_us.load(std::memory_order_relaxed);
        while (wait_us > prev &&
               !max_wait_us.compare_exchange_weak(prev, wait_us, std::memory_order_relaxed)) {
        }
    }

    Aql2AsyncStatsSnapshot snapshot() const noexcept {
        Aql2AsyncStatsSnapshot s{};
        s.async_submits = async_submits.load(std::memory_order_relaxed);
        s.deferred_drains = deferred_drains.load(std::memory_order_relaxed);
        s.pipeline_prev_drains = pipeline_prev_drains.load(std::memory_order_relaxed);
        s.d2h_barrier_drains = d2h_barrier_drains.load(std::memory_order_relaxed);
        s.h2d_barrier_drains = h2d_barrier_drains.load(std::memory_order_relaxed);
        s.teardown_drains = teardown_drains.load(std::memory_order_relaxed);
        s.avoided_blocked_sleeps = avoided_blocked_sleeps.load(std::memory_order_relaxed);
        s.active_poll_waits = active_poll_waits.load(std::memory_order_relaxed);
        s.micro_yield_sleeps = micro_yield_sleeps.load(std::memory_order_relaxed);
        s.wait_timeouts = wait_timeouts.load(std::memory_order_relaxed);
        s.not_submitted_fallbacks = not_submitted_fallbacks.load(std::memory_order_relaxed);
        s.total_wait_us = total_wait_us.load(std::memory_order_relaxed);
        s.max_wait_us = max_wait_us.load(std::memory_order_relaxed);
        return s;
    }

    void reset() noexcept {
        async_submits.store(0u, std::memory_order_relaxed);
        deferred_drains.store(0u, std::memory_order_relaxed);
        pipeline_prev_drains.store(0u, std::memory_order_relaxed);
        d2h_barrier_drains.store(0u, std::memory_order_relaxed);
        h2d_barrier_drains.store(0u, std::memory_order_relaxed);
        teardown_drains.store(0u, std::memory_order_relaxed);
        avoided_blocked_sleeps.store(0u, std::memory_order_relaxed);
        active_poll_waits.store(0u, std::memory_order_relaxed);
        micro_yield_sleeps.store(0u, std::memory_order_relaxed);
        wait_timeouts.store(0u, std::memory_order_relaxed);
        not_submitted_fallbacks.store(0u, std::memory_order_relaxed);
        total_wait_us.store(0u, std::memory_order_relaxed);
        max_wait_us.store(0u, std::memory_order_relaxed);
    }
};

inline Aql2AsyncStats& global_aql2_async_stats() noexcept {
    static Aql2AsyncStats stats{};
    return stats;
}

// ============================================================================
// 2. Drain Reasons & Thread-Local Pending Drain Hook Registry
// ============================================================================

enum class DrainReason : uint8_t {
    PipelinePrev = 0,
    D2hBarrier = 1,
    H2dBarrier = 2,
    Teardown = 3,
    Explicit = 4,
};

inline void record_drain_reason(Aql2AsyncStats& stats, DrainReason reason) noexcept {
    stats.deferred_drains.fetch_add(1u, std::memory_order_relaxed);
    switch (reason) {
        case DrainReason::PipelinePrev:
            stats.pipeline_prev_drains.fetch_add(1u, std::memory_order_relaxed);
            break;
        case DrainReason::D2hBarrier:
            stats.d2h_barrier_drains.fetch_add(1u, std::memory_order_relaxed);
            break;
        case DrainReason::H2dBarrier:
            stats.h2d_barrier_drains.fetch_add(1u, std::memory_order_relaxed);
            break;
        case DrainReason::Teardown:
            stats.teardown_drains.fetch_add(1u, std::memory_order_relaxed);
            break;
        case DrainReason::Explicit:
            break;
    }
}

using DrainHookFn = bool (*)(void* ctx, DrainReason reason, char* err_buf, size_t err_cap) noexcept;

struct PendingDrainEntry {
    void* ctx = nullptr;
    DrainHookFn fn = nullptr;
};

struct PendingDrainRegistry {
    static constexpr size_t kMaxHooks = 8u;
    std::array<PendingDrainEntry, kMaxHooks> entries{};
    size_t count = 0u;
};

inline PendingDrainRegistry& tls_pending_drain_registry() noexcept {
    thread_local PendingDrainRegistry reg{};
    return reg;
}

inline bool has_pending_drain() noexcept {
    return tls_pending_drain_registry().count != 0u;
}

inline bool register_pending_drain(void* ctx, DrainHookFn fn) noexcept {
    if (ctx == nullptr || fn == nullptr) return false;
    auto& reg = tls_pending_drain_registry();
    for (size_t i = 0u; i < reg.count; ++i) {
        if (reg.entries[i].ctx == ctx) {
            reg.entries[i].fn = fn;
            return true;
        }
    }
    if (reg.count >= PendingDrainRegistry::kMaxHooks) return false;
    reg.entries[reg.count++] = PendingDrainEntry{ctx, fn};
    return true;
}

inline void unregister_pending_drain(void* ctx) noexcept {
    if (ctx == nullptr) return;
    auto& reg = tls_pending_drain_registry();
    for (size_t i = 0u; i < reg.count; ++i) {
        if (reg.entries[i].ctx == ctx) {
            for (size_t j = i + 1u; j < reg.count; ++j) {
                reg.entries[j - 1u] = reg.entries[j];
            }
            reg.entries[--reg.count] = PendingDrainEntry{};
            return;
        }
    }
}

// Drains all pending async replay hooks on the calling thread in FIFO order.
// Copies entries out before invoking so callbacks may safely unregister themselves.
inline bool drain_pending_all(DrainReason reason,
                              char* err_buf = nullptr,
                              size_t err_cap = 0u) noexcept {
    auto& reg = tls_pending_drain_registry();
    if (reg.count == 0u) return true;
    std::array<PendingDrainEntry, PendingDrainRegistry::kMaxHooks> snapshot = reg.entries;
    const size_t n = reg.count;
    reg.count = 0u;
    bool all_ok = true;
    for (size_t i = 0u; i < n; ++i) {
        if (snapshot[i].ctx == nullptr || snapshot[i].fn == nullptr) continue;
        char local_err[256] = {};
        const bool ok = snapshot[i].fn(snapshot[i].ctx, reason, local_err, sizeof(local_err));
        if (!ok && all_ok) {
            all_ok = false;
            if (err_buf != nullptr && err_cap > 0u) {
                const size_t len = std::min(std::strlen(local_err), err_cap - 1u);
                std::memcpy(err_buf, local_err, len);
                err_buf[len] = '\0';
            }
        }
    }
    return all_ok;
}

inline bool drain_pending_all_str(DrainReason reason, std::string* err = nullptr) noexcept {
    if (!has_pending_drain()) return true;
    char buf[256] = {};
    const bool ok = drain_pending_all(reason, buf, sizeof(buf));
    if (!ok && err != nullptr) {
        try {
            *err = buf;
        } catch (...) {
        }
    }
    return ok;
}

// ============================================================================
// 3. Low-Latency BatchDecode Wait (ZERO 7 ms /dev/kfd BLOCKED Sleep)
// ============================================================================

struct BatchDecodeWaitConfig {
    uint64_t active_spin_ns = kDefaultBatchDecodeActiveSpinNs; // 150 us active poll
    uint64_t micro_yield_ns = kDefaultBatchDecodeMicroYieldNs; // 50 us host micro-yield
};

inline uint64_t ns_to_ticks_sat(uint64_t ns, uint64_t freq_hz) noexcept {
    if (ns == 0u || freq_hz == 0u) return 0u;
    const __uint128_t prod = static_cast<__uint128_t>(ns) * static_cast<__uint128_t>(freq_hz);
    const __uint128_t ticks = prod / 1'000'000'000ULL;
    const uint64_t max_u64 = std::numeric_limits<uint64_t>::max();
    return (ticks > max_u64) ? max_u64 : static_cast<uint64_t>(ticks);
}

inline uint64_t ticks_to_ns_sat(uint64_t ticks, uint64_t freq_hz) noexcept {
    if (ticks == 0u || freq_hz == 0u) return 0u;
    const __uint128_t prod = static_cast<__uint128_t>(ticks) * 1'000'000'000ULL;
    const __uint128_t ns = prod / freq_hz;
    const uint64_t max_u64 = std::numeric_limits<uint64_t>::max();
    return (ns > max_u64) ? max_u64 : static_cast<uint64_t>(ns);
}

// Bounded low-latency completion wait for BatchDecode:
//   - NEVER invokes HSA_WAIT_STATE_BLOCKED (/dev/kfd 7 ms kernel sleep).
//   - Alternates short HSA_WAIT_STATE_ACTIVE spins (150 us) with bounded
//     micro-yields (50 us) until completion (signal < 1) or monotonic deadline.
//   - On timeout, calls `on_timeout_inactivate()` and returns false so caller
//     quarantines as SubmittedUnknown.
template <typename NowTicksFn, typename PollActiveFn, typename YieldFn, typename TimeoutFn>
inline bool wait_batch_decode_no_blocked_sleep(uint64_t timeout_ns,
                                               uint64_t timestamp_freq_hz,
                                               NowTicksFn&& now_ticks_fn,
                                               PollActiveFn&& poll_active_fn,
                                               YieldFn&& yield_fn,
                                               TimeoutFn&& on_timeout_inactivate,
                                               Aql2AsyncStats* stats = nullptr,
                                               const BatchDecodeWaitConfig& cfg = {}) noexcept {
    Aql2AsyncStats* st = (stats != nullptr) ? stats : &global_aql2_async_stats();
    st->avoided_blocked_sleeps.fetch_add(1u, std::memory_order_relaxed);

    const uint64_t eff_timeout_ns = (timeout_ns == 0u) ? kDefaultAsyncWaitTimeoutNs : timeout_ns;
    const uint64_t freq = (timestamp_freq_hz == 0u) ? 1'000'000'000ULL : timestamp_freq_hz;
    const uint64_t total_ticks = ns_to_ticks_sat(eff_timeout_ns, freq);
    const uint64_t spin_ticks_cfg = std::max<uint64_t>(1u, ns_to_ticks_sat(cfg.active_spin_ns, freq));
    const uint64_t start_ticks = now_ticks_fn();

    auto elapsed_ticks = [&]() noexcept -> uint64_t {
        const uint64_t now = now_ticks_fn();
        return (now >= start_ticks) ? (now - start_ticks) : 0u;
    };

    for (;;) {
        const uint64_t el = elapsed_ticks();
        const uint64_t rem = (el < total_ticks) ? (total_ticks - el) : 0u;
        const uint64_t spin_ticks = std::min(spin_ticks_cfg, rem);

        const int64_t got = poll_active_fn(spin_ticks);
        if (got < 1) {
            st->active_poll_waits.fetch_add(1u, std::memory_order_relaxed);
            st->record_wait_us(ticks_to_ns_sat(elapsed_ticks(), freq) / 1000ULL);
            return true;
        }

        const uint64_t el_after = elapsed_ticks();
        if (el_after >= total_ticks) {
            const int64_t final_poll = poll_active_fn(0u);
            if (final_poll < 1) {
                st->active_poll_waits.fetch_add(1u, std::memory_order_relaxed);
                st->record_wait_us(ticks_to_ns_sat(elapsed_ticks(), freq) / 1000ULL);
                return true;
            }
            st->wait_timeouts.fetch_add(1u, std::memory_order_relaxed);
            st->record_wait_us(ticks_to_ns_sat(el_after, freq) / 1000ULL);
            on_timeout_inactivate();
            return false;
        }

        const uint64_t rem_ns = ticks_to_ns_sat(total_ticks - el_after, freq);
        const uint64_t sleep_ns = std::min(cfg.micro_yield_ns, rem_ns);
        if (sleep_ns > 0u) {
            st->micro_yield_sleeps.fetch_add(1u, std::memory_order_relaxed);
            yield_fn(sleep_ns);
        }
    }
}

inline void default_micro_yield_ns(uint64_t ns) noexcept {
    if (ns > 0u) {
        std::this_thread::sleep_for(std::chrono::nanoseconds(ns));
    } else {
        std::this_thread::yield();
    }
}

// ============================================================================
// 4. 1-Step Pipelined Async Replay State Machine
// ============================================================================

enum class AsyncReplayState : uint8_t {
    Idle = 0,
    InFlight = 1,
    Poisoned = 2,
};

enum class AsyncStepOutcome : uint8_t {
    NotSubmitted = 0,     // Safe pre-submit failure; eager fallback allowed
    Completed = 1,        // Submitted (or drained) cleanly
    SubmittedUnknown = 2, // Timeout / post-submit failure; quarantine required
};

class AsyncReplayStateMachine {
public:
    AsyncReplayState state() const noexcept { return state_; }
    bool is_idle() const noexcept { return state_ == AsyncReplayState::Idle; }
    bool is_in_flight() const noexcept { return state_ == AsyncReplayState::InFlight; }
    bool is_poisoned() const noexcept { return state_ == AsyncReplayState::Poisoned; }
    uint64_t submitted_seq() const noexcept { return submitted_seq_; }
    uint64_t completed_seq() const noexcept { return completed_seq_; }

    void reset_for_init() noexcept {
        state_ = AsyncReplayState::Idle;
        submitted_seq_ = 0u;
        completed_seq_ = 0u;
    }

    void mark_poisoned() noexcept { state_ = AsyncReplayState::Poisoned; }

    // Ensures any prior in-flight step is drained before emitting the next step
    // (1-step pipelining). Never allows overwriting a live ring slot.
    template <typename WaitFn, typename EmitFn>
    AsyncStepOutcome submit_pipelined(WaitFn&& wait_prev_fn,
                                      EmitFn&& emit_fn,
                                      Aql2AsyncStats* stats = nullptr) noexcept {
        Aql2AsyncStats* st = (stats != nullptr) ? stats : &global_aql2_async_stats();
        if (state_ == AsyncReplayState::Poisoned) {
            return AsyncStepOutcome::SubmittedUnknown;
        }
        if (state_ == AsyncReplayState::InFlight) {
            const AsyncStepOutcome drain_res = drain_if_pending(DrainReason::PipelinePrev, wait_prev_fn, st);
            if (drain_res != AsyncStepOutcome::Completed) {
                return AsyncStepOutcome::SubmittedUnknown;
            }
        }
        const AsyncStepOutcome emit_res = emit_fn();
        if (emit_res == AsyncStepOutcome::Completed) {
            state_ = AsyncReplayState::InFlight;
            ++submitted_seq_;
            st->async_submits.fetch_add(1u, std::memory_order_relaxed);
            return AsyncStepOutcome::Completed;
        }
        if (emit_res == AsyncStepOutcome::NotSubmitted) {
            state_ = AsyncReplayState::Idle;
            st->not_submitted_fallbacks.fetch_add(1u, std::memory_order_relaxed);
            return AsyncStepOutcome::NotSubmitted;
        }
        state_ = AsyncReplayState::Poisoned;
        return AsyncStepOutcome::SubmittedUnknown;
    }

    // Idempotent drain: no-op when Idle (0 double-waits), quarantines on failure.
    template <typename WaitFn>
    AsyncStepOutcome drain_if_pending(DrainReason reason,
                                      WaitFn&& wait_fn,
                                      Aql2AsyncStats* stats = nullptr) noexcept {
        Aql2AsyncStats* st = (stats != nullptr) ? stats : &global_aql2_async_stats();
        if (state_ == AsyncReplayState::Poisoned) {
            return AsyncStepOutcome::SubmittedUnknown;
        }
        if (state_ == AsyncReplayState::Idle) {
            return AsyncStepOutcome::Completed;
        }
        const bool ok = wait_fn();
        if (ok) {
            state_ = AsyncReplayState::Idle;
            completed_seq_ = submitted_seq_;
            record_drain_reason(*st, reason);
            return AsyncStepOutcome::Completed;
        }
        state_ = AsyncReplayState::Poisoned;
        return AsyncStepOutcome::SubmittedUnknown;
    }

private:
    AsyncReplayState state_ = AsyncReplayState::Idle;
    uint64_t submitted_seq_ = 0u;
    uint64_t completed_seq_ = 0u;
};

// ============================================================================
// 5. Pillar 2: Bounded SIGTERM Thread Join Guard
// ============================================================================

enum class JoinStatus : uint8_t {
    NotJoinable = 0,
    Joined = 1,
    TimedOutDetached = 2,
};

struct JoinOutcome {
    JoinStatus status = JoinStatus::NotJoinable;
    uint64_t elapsed_ms = 0u;
};

class BoundedJoinGuard {
public:
    struct DoneSignal {
        std::mutex mu;
        std::condition_variable cv;
        bool done = false;

        void notify_done() noexcept {
            {
                std::lock_guard<std::mutex> lk(mu);
                done = true;
            }
            cv.notify_all();
        }

        bool is_done() const noexcept {
            std::lock_guard<std::mutex> lk(const_cast<std::mutex&>(mu));
            return done;
        }

        bool wait_for(std::chrono::milliseconds timeout) noexcept {
            std::unique_lock<std::mutex> lk(mu);
            return cv.wait_for(lk, timeout, [this]() { return done; });
        }
    };

    // RAII helper captured in the worker lambda so notify_done() always fires,
    // even if the worker throws an exception.
    struct ScopedDoneNotifier {
        std::shared_ptr<DoneSignal> sig;
        ~ScopedDoneNotifier() {
            if (sig) sig->notify_done();
        }
    };

    static JoinOutcome join_with_timeout(std::thread& th,
                                         const std::shared_ptr<DoneSignal>& signal,
                                         uint64_t timeout_ms,
                                         const char* label = "worker") noexcept {
        JoinOutcome out{};
        if (!th.joinable()) {
            out.status = JoinStatus::NotJoinable;
            return out;
        }
        const uint64_t eff_ms = (timeout_ms == 0u) ? kDefaultShutdownJoinTimeoutMs : timeout_ms;
        const auto t0 = std::chrono::steady_clock::now();

        bool finished = false;
        if (signal) {
            finished = signal->wait_for(std::chrono::milliseconds(eff_ms));
        }

        const auto t1 = std::chrono::steady_clock::now();
        out.elapsed_ms = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count());

        if (finished) {
            th.join();
            out.status = JoinStatus::Joined;
            return out;
        }

        std::fprintf(stderr,
                     "[megaslot-shutdown] WARNING: %s did not exit within %llu ms "
                     "(elapsed=%llu ms); detaching thread to prevent SIGTERM deadlock!\n",
                     (label != nullptr) ? label : "worker",
                     static_cast<unsigned long long>(eff_ms),
                     static_cast<unsigned long long>(out.elapsed_ms));
        std::fflush(stderr);
        th.detach();
        out.status = JoinStatus::TimedOutDetached;
        return out;
    }
};

} // namespace w151a
} // namespace nemochonk
} // namespace hf
