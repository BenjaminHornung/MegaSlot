// ============================================================================
// Wave-151-A CPU Verification Suite (0% GPU, ASan+UBSan, -Wpedantic -Werror)
//
// Tests:
//   1. Env parsing defaults & clamping (NEFON_B4_AQL2_ASYNC_SUBMIT="0",
//      NEFON_SHUTDOWN_JOIN_TIMEOUT_MS="2000" [50..30000], watchdog deadline).
//   2. 10,000 simulated 1-step pipelined async decode steps:
//      - Back-to-back async submits (pipeline_prev drains prevent ring overwrite)
//      - Async submit + D2H barrier drain (read_argmax / complete_aql_launch)
//      - Async submit + H2D barrier drain (write_batch_pkt / prepare_aql_launch)
//      - Teardown drain (DrainReason::Teardown)
//      - Assert 0 RAW hazards, 0 WAW hazards, 0 double-waits, 0 dangling signals.
//   3. NotSubmitted eager fallback (stays Idle, no quarantine, fallback legal).
//   4. SubmittedUnknown quarantine (timeout -> Poisoned, rejects future submits).
//   5. Zero 7 ms /dev/kfd BLOCKED sleep on async BatchDecode:
//      - AdaptiveWaitTracker::compute_plan(BatchDecode) off vs on
//      - AdaptiveWaitTracker::wait_lt_one(BatchDecode) with async on: 0 Blocked calls
//      - wait_batch_decode_no_blocked_sleep: active polls, micro-yields, timeout path
//   6. NefonAqlBridgePage fixed 4 KiB layout + automatic D2H/H2D drain hooks.
//   7. BridgeStreamTracker deterministic drain on H2D/dirty/D2H barriers.
//   8. Multi-threaded BoundedJoinGuard:
//      - Normal worker thread joins in < 5 ms (JoinStatus::Joined)
//      - Deadlocked worker thread releases cleanly in < 150 ms (timeout=100 ms,
//        JoinStatus::TimedOutDetached) with zero UAF after guard scope exits.
//      - Exception-safe ScopedDoneNotifier releases waiter even on throw.
// ============================================================================

#include "nemochonk_aql2_bridge.hpp"
#include "nemochonk_w151_a_aql2_async_and_shutdown.hpp"

#include <atomic>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace w81 = hf::nemochonk::aql2_w81;
namespace w151a = hf::nemochonk::w151a;

static void test_env_and_watchdog_defaults() {
    assert(!w151a::parse_bool_env(nullptr));
    assert(!w151a::parse_bool_env(""));
    assert(!w151a::parse_bool_env("0"));
    assert(!w151a::parse_bool_env("false"));
    assert(w151a::parse_bool_env("1"));
    assert(w151a::parse_bool_env("true"));
    assert(w151a::parse_bool_env("TRUE"));
    assert(w151a::parse_bool_env("on"));
    assert(w151a::parse_bool_env("yes"));

    assert(w151a::parse_shutdown_join_timeout_ms(nullptr) == 2000ULL);
    assert(w151a::parse_shutdown_join_timeout_ms("") == 2000ULL);
    assert(w151a::parse_shutdown_join_timeout_ms("0") == 2000ULL);
    assert(w151a::parse_shutdown_join_timeout_ms("-10") == 2000ULL);
    assert(w151a::parse_shutdown_join_timeout_ms("abc") == 2000ULL);
    assert(w151a::parse_shutdown_join_timeout_ms("123ms") == 2000ULL);
    assert(w151a::parse_shutdown_join_timeout_ms("10") == 50ULL);
    assert(w151a::parse_shutdown_join_timeout_ms("1500") == 1500ULL);
    assert(w151a::parse_shutdown_join_timeout_ms("2000") == 2000ULL);
    assert(w151a::parse_shutdown_join_timeout_ms("999999") == 30000ULL);

    assert(w151a::compute_watchdog_deadline_ms(2000ULL) == 2500ULL);
    assert(w151a::compute_watchdog_deadline_ms(10ULL) == 550ULL);
    assert(w151a::compute_watchdog_deadline_ms(30000ULL) == 30500ULL);

    w151a::aql2_async_submit_test_override().store(0, std::memory_order_relaxed);
    assert(!w151a::aql2_async_submit_enabled());
    w151a::aql2_async_submit_test_override().store(1, std::memory_order_relaxed);
    assert(w151a::aql2_async_submit_enabled());
    w151a::aql2_async_submit_test_override().store(-1, std::memory_order_relaxed);
    std::printf("[PASS] test_env_and_watchdog_defaults\n");
}

static void test_10000_step_pipelined_async_fsm() {
    w151a::Aql2AsyncStats stats{};
    w151a::AsyncReplayStateMachine fsm{};
    fsm.reset_for_init();

    // Simulated 1-slot ring / bridge page to prove ZERO RAW/WAW/double-wait.
    bool gpu_in_flight = false;
    uint64_t gpu_step_id = 0u;
    uint64_t gpu_completed_step = 0u;
    uint64_t raw_hazards = 0u;
    uint64_t waw_hazards = 0u;
    uint64_t double_waits = 0u;
    uint64_t total_waits = 0u;

    auto wait_gpu = [&]() noexcept -> bool {
        if (!gpu_in_flight) {
            ++double_waits;
            return false;
        }
        gpu_in_flight = false;
        gpu_completed_step = gpu_step_id;
        ++total_waits;
        return true;
    };

    constexpr uint64_t kSteps = 10'000ULL;
    for (uint64_t step = 1u; step <= kSteps; ++step) {
        auto emit_gpu = [&]() noexcept -> w151a::AsyncStepOutcome {
            if (gpu_in_flight) {
                ++waw_hazards;
                return w151a::AsyncStepOutcome::SubmittedUnknown;
            }
            gpu_in_flight = true;
            gpu_step_id = step;
            return w151a::AsyncStepOutcome::Completed;
        };

        const auto sub = fsm.submit_pipelined(wait_gpu, emit_gpu, &stats);
        assert(sub == w151a::AsyncStepOutcome::Completed);
        assert(fsm.is_in_flight());
        assert(gpu_in_flight);

        // Mix all drain patterns across the 10,000 steps.
        const uint64_t mode = step % 4u;
        if (mode == 0u) {
            // D2H barrier drain + redundant drain (must NOT double-wait).
            assert(fsm.drain_if_pending(w151a::DrainReason::D2hBarrier, wait_gpu, &stats) ==
                   w151a::AsyncStepOutcome::Completed);
            if (gpu_completed_step != step) ++raw_hazards;
            assert(fsm.drain_if_pending(w151a::DrainReason::Explicit, wait_gpu, &stats) ==
                   w151a::AsyncStepOutcome::Completed);
            assert(fsm.is_idle());
        } else if (mode == 1u) {
            // H2D barrier drain before next write.
            assert(fsm.drain_if_pending(w151a::DrainReason::H2dBarrier, wait_gpu, &stats) ==
                   w151a::AsyncStepOutcome::Completed);
            if (gpu_completed_step != step) ++raw_hazards;
            assert(fsm.is_idle());
        } else if (mode == 2u) {
            // Back-to-back async submit: next iteration drains via PipelinePrev!
            assert(fsm.is_in_flight());
        } else {
            // Teardown barrier drain.
            assert(fsm.drain_if_pending(w151a::DrainReason::Teardown, wait_gpu, &stats) ==
                   w151a::AsyncStepOutcome::Completed);
            if (gpu_completed_step != step) ++raw_hazards;
            assert(fsm.is_idle());
        }
    }

    // Final teardown drain ensures 0 dangling in-flight signals.
    assert(fsm.drain_if_pending(w151a::DrainReason::Teardown, wait_gpu, &stats) ==
           w151a::AsyncStepOutcome::Completed);
    assert(fsm.is_idle());
    assert(!gpu_in_flight);
    assert(gpu_completed_step == kSteps);
    assert(raw_hazards == 0u);
    assert(waw_hazards == 0u);
    assert(double_waits == 0u);
    assert(total_waits == kSteps);

    const auto snap = stats.snapshot();
    assert(snap.async_submits == kSteps);
    assert(snap.deferred_drains == kSteps);
    assert(snap.d2h_barrier_drains == 2500u);
    assert(snap.h2d_barrier_drains == 2500u);
    assert(snap.pipeline_prev_drains == 2500u);
    assert(snap.teardown_drains == 2500u);
    assert(snap.not_submitted_fallbacks == 0u);
    assert(snap.wait_timeouts == 0u);
    std::printf("[PASS] test_10000_step_pipelined_async_fsm (submits=%llu drains=%llu raw=0 waw=0 double_wait=0)\n",
                static_cast<unsigned long long>(snap.async_submits),
                static_cast<unsigned long long>(snap.deferred_drains));
}

static void test_not_submitted_and_quarantine() {
    w151a::Aql2AsyncStats stats{};
    w151a::AsyncReplayStateMachine fsm{};
    fsm.reset_for_init();

    // 1. NotSubmitted (0 packets rung): safe eager fallback, stays Idle!
    const auto ns_oc = fsm.submit_pipelined(
        []() noexcept { return true; },
        []() noexcept { return w151a::AsyncStepOutcome::NotSubmitted; },
        &stats);
    assert(ns_oc == w151a::AsyncStepOutcome::NotSubmitted);
    assert(fsm.is_idle());
    assert(!fsm.is_poisoned());
    assert(stats.not_submitted_fallbacks.load() == 1u);

    // 2. Subsequent healthy submit works immediately.
    assert(fsm.submit_pipelined(
               []() noexcept { return true; },
               []() noexcept { return w151a::AsyncStepOutcome::Completed; },
               &stats) == w151a::AsyncStepOutcome::Completed);
    assert(fsm.is_in_flight());

    // 3. Timeout during drain -> SubmittedUnknown + permanent Poisoned quarantine!
    assert(fsm.drain_if_pending(
               w151a::DrainReason::D2hBarrier,
               []() noexcept { return false; },
               &stats) == w151a::AsyncStepOutcome::SubmittedUnknown);
    assert(fsm.is_poisoned());

    // 4. Future submits MUST be rejected with SubmittedUnknown (never emit on poisoned queue!).
    bool emit_called = false;
    const auto rejected = fsm.submit_pipelined(
        []() noexcept { return true; },
        [&emit_called]() noexcept {
            emit_called = true;
            return w151a::AsyncStepOutcome::Completed;
        },
        &stats);
    assert(rejected == w151a::AsyncStepOutcome::SubmittedUnknown);
    assert(!emit_called);
    assert(fsm.is_poisoned());
    std::printf("[PASS] test_not_submitted_and_quarantine\n");
}

static void test_zero_7ms_blocked_sleep_batch_decode() {
    w81::AdaptiveWaitTracker tracker{};
    constexpr uint64_t kFreqHz = 1'000'000'000ULL;

    // Legacy mode (flag=0): BatchDecode keeps existing 7 ms seed & BLOCKED Phase 1.
    w151a::aql2_async_submit_test_override().store(0, std::memory_order_relaxed);
    const auto legacy_plan = tracker.compute_plan(w81::GraphKind::BatchDecode, 2'000'000'000ULL, kFreqHz);
    assert(!legacy_plan.use_active_first);
    assert(legacy_plan.phase1_blocked_ticks > 6'000'000ULL);

    // Async mode (flag=1): BatchDecode uses active-first with ZERO BLOCKED sleep!
    w151a::aql2_async_submit_test_override().store(1, std::memory_order_relaxed);
    const auto async_plan = tracker.compute_plan(w81::GraphKind::BatchDecode, 2'000'000'000ULL, kFreqHz);
    assert(async_plan.use_active_first);
    assert(async_plan.phase1_blocked_ticks == 0u);
    assert(async_plan.active_window_ticks == w151a::kDefaultBatchDecodeActiveSpinNs);

    // Simulate wait_lt_one(BatchDecode) completing after 4 active polls (no Blocked!).
    uint64_t sim_now_ns = 0u;
    uint64_t blocked_calls = 0u;
    uint64_t active_calls = 0u;
    w151a::global_aql2_async_stats().reset();

    const bool ok = tracker.wait_lt_one(
        w81::GraphKind::BatchDecode,
        10'000'000ULL,
        kFreqHz,
        [&]() { return sim_now_ns; },
        [&](uint64_t wait_ticks, w81::WaitState st) -> int64_t {
            if (st == w81::WaitState::Blocked) {
                ++blocked_calls;
                return 1;
            }
            ++active_calls;
            sim_now_ns += std::min<uint64_t>(wait_ticks, 50'000ULL);
            return (active_calls >= 3u) ? 0 : 1;
        },
        []() { assert(false && "unexpected timeout"); });
    assert(ok);
    assert(blocked_calls == 0u);
    assert(active_calls == 3u);
    assert(w151a::global_aql2_async_stats().avoided_blocked_sleeps.load() == 1u);

    // Direct test of wait_batch_decode_no_blocked_sleep verifying micro-yields & timeout quarantine.
    w151a::Aql2AsyncStats local_stats{};
    uint64_t fake_now = 0u;
    uint64_t polls = 0u;
    uint64_t yields = 0u;
    bool timed_out = false;
    const bool t_ok = w151a::wait_batch_decode_no_blocked_sleep(
        500'000ULL, // 500 us deadline
        kFreqHz,
        [&]() noexcept { return fake_now; },
        [&](uint64_t spin_ticks) noexcept -> int64_t {
            ++polls;
            fake_now += spin_ticks;
            return 1; // never completes
        },
        [&](uint64_t sleep_ns) noexcept {
            assert(sleep_ns <= w151a::kDefaultBatchDecodeMicroYieldNs);
            ++yields;
            fake_now += sleep_ns;
        },
        [&]() noexcept { timed_out = true; },
        &local_stats);
    assert(!t_ok);
    assert(timed_out);
    assert(polls >= 2u);
    assert(yields >= 1u);
    assert(local_stats.wait_timeouts.load() == 1u);
    assert(local_stats.avoided_blocked_sleeps.load() == 1u);

    w151a::aql2_async_submit_test_override().store(-1, std::memory_order_relaxed);
    std::printf("[PASS] test_zero_7ms_blocked_sleep_batch_decode (blocked=0 active=%llu yields=%llu)\n",
                static_cast<unsigned long long>(active_calls),
                static_cast<unsigned long long>(yields));
}

static void test_bridge_page_and_stream_tracker_drains() {
    static_assert(sizeof(w81::NefonAqlBridgePage) == 4096u);
    static_assert(alignof(w81::NefonAqlBridgePage) == 4096u);

    alignas(4096) w81::NefonAqlBridgePage page{};
    struct MockSession {
        bool in_flight = false;
        int32_t gpu_result[4] = {0, 0, 0, 0};
        uint64_t drain_count = 0u;
        w151a::DrainReason last_reason = w151a::DrainReason::Explicit;
        bool fail_drain = false;
    } mock{};

    auto drain_fn = [](void* ctx, w151a::DrainReason reason, char* err_buf, size_t err_cap) noexcept -> bool {
        auto* m = static_cast<MockSession*>(ctx);
        m->last_reason = reason;
        ++m->drain_count;
        if (m->fail_drain) {
            const char msg[] = "simulated timeout";
            if (err_buf && err_cap > sizeof(msg)) std::memcpy(err_buf, msg, sizeof(msg));
            return false;
        }
        m->in_flight = false;
        return true;
    };

    // 1. D2H read_argmax drains pending async submit before memcpy!
    mock.in_flight = true;
    mock.gpu_result[0] = 391;
    mock.gpu_result[1] = 42;
    std::memcpy(page.d2h.argmax, mock.gpu_result, 2u * sizeof(int32_t));
    assert(w151a::register_pending_drain(&mock, drain_fn));
    int32_t out[2] = {0, 0};
    assert(page.read_argmax(out, 2));
    assert(mock.drain_count == 1u);
    assert(mock.last_reason == w151a::DrainReason::D2hBarrier);
    assert(!mock.in_flight);
    assert(out[0] == 391 && out[1] == 42);
    assert(!w151a::has_pending_drain());

    // 2. H2D write_batch_pkt drains pending async submit before overwrite!
    mock.in_flight = true;
    assert(w151a::register_pending_drain(&mock, drain_fn));
    uint8_t dummy_pkt[16] = {1, 2, 3, 4};
    assert(page.write_batch_pkt(dummy_pkt, sizeof(dummy_pkt)));
    assert(mock.drain_count == 2u);
    assert(mock.last_reason == w151a::DrainReason::H2dBarrier);
    assert(!mock.in_flight);

    // 3. BridgeStreamTracker drains on H2D/dirty prepare_aql_launch and on D2H complete_aql_launch!
    w81::BridgeStreamTracker bst{};
    mock.in_flight = true;
    assert(w151a::register_pending_drain(&mock, drain_fn));
    assert(bst.prepare_aql_launch(/*bridge_active=*/true, /*caller_needs_h2d=*/true, false, []() { return true; }));
    assert(mock.drain_count == 3u);
    assert(mock.last_reason == w151a::DrainReason::H2dBarrier);

    mock.in_flight = true;
    assert(w151a::register_pending_drain(&mock, drain_fn));
    bst.complete_aql_launch(/*bridge_active=*/true, /*caller_needs_d2h=*/true);
    assert(mock.drain_count == 4u);
    assert(mock.last_reason == w151a::DrainReason::D2hBarrier);

    // 4. Failed drain on read_argmax returns false (no stale memcpy!).
    mock.in_flight = true;
    mock.fail_drain = true;
    assert(w151a::register_pending_drain(&mock, drain_fn));
    int32_t stale[2] = {-1, -1};
    assert(!page.read_argmax(stale, 2));
    assert(stale[0] == -1 && stale[1] == -1);
    assert(!w151a::has_pending_drain());

    std::printf("[PASS] test_bridge_page_and_stream_tracker_drains (drains=%llu)\n",
                static_cast<unsigned long long>(mock.drain_count));
}

static void test_bounded_join_guard_multithreaded() {
    // 1. Normal worker thread joins in < 5 ms (typically < 1 ms).
    {
        auto sig = std::make_shared<w151a::BoundedJoinGuard::DoneSignal>();
        std::atomic<bool> stop{false};
        std::thread th([sig, &stop]() {
            w151a::BoundedJoinGuard::ScopedDoneNotifier n{sig};
            while (!stop.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
        });
        stop.store(true, std::memory_order_release);
        const auto res = w151a::BoundedJoinGuard::join_with_timeout(th, sig, 200u, "NormalWorker");
        assert(res.status == w151a::JoinStatus::Joined);
        assert(res.elapsed_ms < 5u);
        assert(!th.joinable());
    }

    // 2. Deadlocked worker thread releases cleanly within < 150 ms (timeout=100 ms)!
    std::shared_ptr<std::mutex> gate_mu = std::make_shared<std::mutex>();
    std::shared_ptr<std::condition_variable> gate_cv = std::make_shared<std::condition_variable>();
    std::shared_ptr<std::atomic<bool>> release_stuck = std::make_shared<std::atomic<bool>>(false);
    {
        auto sig = std::make_shared<w151a::BoundedJoinGuard::DoneSignal>();
        std::thread stuck([sig, gate_mu, gate_cv, release_stuck]() {
            w151a::BoundedJoinGuard::ScopedDoneNotifier n{sig};
            std::unique_lock<std::mutex> lk(*gate_mu);
            gate_cv->wait(lk, [&]() { return release_stuck->load(std::memory_order_acquire); });
        });
        const auto res = w151a::BoundedJoinGuard::join_with_timeout(stuck, sig, 100u, "StuckWorker");
        assert(res.status == w151a::JoinStatus::TimedOutDetached);
        assert(res.elapsed_ms >= 90u && res.elapsed_ms < 150u);
        assert(!stuck.joinable());
    }
    // Unblock detached thread cleanly so ASan/LSan doesn't keep it parked until exit.
    {
        std::lock_guard<std::mutex> lk(*gate_mu);
        release_stuck->store(true, std::memory_order_release);
    }
    gate_cv->notify_all();
    std::this_thread::sleep_for(std::chrono::milliseconds(10));

    // 3. Exception-safe ScopedDoneNotifier releases joiner even when worker throws.
    {
        auto sig = std::make_shared<w151a::BoundedJoinGuard::DoneSignal>();
        std::thread throwing([sig]() {
            try {
                w151a::BoundedJoinGuard::ScopedDoneNotifier n{sig};
                throw std::runtime_error("boom");
            } catch (const std::runtime_error&) {
            }
        });
        const auto res = w151a::BoundedJoinGuard::join_with_timeout(throwing, sig, 200u, "ThrowingWorker");
        assert(res.status == w151a::JoinStatus::Joined);
    }

    // 4. Non-joinable thread returns NotJoinable immediately.
    {
        std::thread empty;
        const auto res = w151a::BoundedJoinGuard::join_with_timeout(empty, nullptr, 100u, "EmptyWorker");
        assert(res.status == w151a::JoinStatus::NotJoinable);
    }

    std::printf("[PASS] test_bounded_join_guard_multithreaded\n");
}

int main() {
    test_env_and_watchdog_defaults();
    test_10000_step_pipelined_async_fsm();
    test_not_submitted_and_quarantine();
    test_zero_7ms_blocked_sleep_batch_decode();
    test_bridge_page_and_stream_tracker_drains();
    test_bounded_join_guard_multithreaded();
    std::printf("ALL Wave-151-A CPU TESTS PASSED.\n");
    return 0;
}
