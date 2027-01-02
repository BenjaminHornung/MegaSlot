// Wave-152-B CPU test: AQL-2 Turbo Spin (NEFON_B4_AQL2_TURBO_SPIN_US) 0-yield fast-step proof,
// BridgeStreamTracker redundant cudaStreamSynchronize skip, w124 Zero-Exec graph_entry matching,
// kernarg-flush decision table, and Op 20 Diff-Cache-KV host-side IPC client round-trip against an
// in-memory /dev/shm mock sidecar speaking the exact pro7_ipc_protocol.hpp ABI.
//
// 0% GPU. Runs under g++ -O1 -fsanitize=address,undefined and clang++ -O3
// (-std=c++20 -Wall -Wextra -Werror -Wpedantic -UNDEBUG).

#include "nemochonk_w152_b_aql2_turbo_and_op20_client.hpp"
#include "nemochonk_aql2_bridge.hpp"
#include "nemochonk_w124_decode.hpp"
#include "nemochonk_pro7_ipc_client.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace ps = hf::pro7_sidecar;
namespace w151a = hf::nemochonk::w151a;
namespace w152b = hf::nemochonk::w152b;
namespace aql2 = hf::nemochonk::aql2_w81;

static int g_pass = 0;
static int g_fail = 0;

static void check(bool cond, const char* expr, int line) noexcept {
    if (cond) {
        ++g_pass;
        return;
    }
    ++g_fail;
    std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
    std::fflush(stderr);
}
#define CHECK(expr) check((expr), #expr, __LINE__)

// ============================================================================
// Part A: AQL-2 Turbo Spin
// ============================================================================

static void test_turbo_spin_env_parse_and_override() {
    CHECK(w152b::kDefaultTurboSpinUs == 400ULL);
    CHECK(w152b::kMaxTurboSpinUs == 5000ULL);
    CHECK(w152b::kTurboMicroYieldNs == 50'000ULL);
    CHECK(w152b::parse_turbo_spin_us(nullptr) == 400ULL);
    CHECK(w152b::parse_turbo_spin_us("") == 400ULL);
    CHECK(w152b::parse_turbo_spin_us("0") == 0ULL);
    CHECK(w152b::parse_turbo_spin_us("400") == 400ULL);
    CHECK(w152b::parse_turbo_spin_us("5000") == 5000ULL);
    CHECK(w152b::parse_turbo_spin_us("99999") == 5000ULL);   // clamp high
    CHECK(w152b::parse_turbo_spin_us("-5") == 400ULL);       // negative -> default
    CHECK(w152b::parse_turbo_spin_us("abc") == 400ULL);      // malformed -> default
    CHECK(w152b::parse_turbo_spin_us("12x") == 400ULL);      // trailing garbage -> default
    CHECK(w152b::parse_turbo_spin_us(" 400") == 400ULL);     // leading space -> strtoll skips it, ok

    // Test override wins over env; reset restores env path.
    w152b::aql2_turbo_spin_us_test_override().store(250, std::memory_order_relaxed);
    CHECK(w152b::aql2_turbo_spin_us() == 250ULL);
    const auto cfg = w152b::resolve_batch_decode_wait_config();
    CHECK(cfg.active_spin_ns == 250'000ULL);
    CHECK(cfg.micro_yield_ns == 50'000ULL);
    w152b::aql2_turbo_spin_us_test_override().store(-1, std::memory_order_relaxed);
    CHECK(w152b::aql2_turbo_spin_us() == 400ULL); // env unset -> default

    // Pure helpers.
    CHECK(w152b::step_fits_turbo_spin(400'000ULL, 400'000ULL));
    CHECK(!w152b::step_fits_turbo_spin(400'001ULL, 400'000ULL));
    CHECK(w152b::turbo_yield_upper_bound(300'000ULL, 400'000ULL, 50'000ULL) == 0ULL);
    CHECK(w152b::turbo_yield_upper_bound(5'000'000ULL, 400'000ULL, 50'000ULL) == 11ULL);
    CHECK(w152b::turbo_yield_upper_bound(6'500'000ULL, 400'000ULL, 50'000ULL) == 14ULL);

    // Settings registry entries.
    const auto* s1 = hf::settings::find_spec("NEFON_B4_AQL2_TURBO_SPIN_US");
    CHECK(s1 != nullptr);
    CHECK(s1 && s1->type == hf::settings::Type::Int);
    CHECK(s1 && std::string(s1->default_value) == "400");
    CHECK(s1 && s1->has_range && s1->min_value == 0.0 && s1->max_value == 5000.0);
    const auto* s2 = hf::settings::find_spec("NEFON_PRO7_DIFFCACHE_CLIENT_ENABLE");
    CHECK(s2 != nullptr);
    CHECK(s2 && s2->type == hf::settings::Type::Bool);
    CHECK(s2 && std::string(s2->default_value) == "0");
}

// Drives the REAL w151a::wait_batch_decode_no_blocked_sleep with a deterministic fake clock
// (1 tick = 1 ns). poll_active_fn advances the clock by exactly spin_ticks unless the step
// completes first (then it advances to the completion instant). yield_fn advances by sleep_ns
// (zero-jitter model) and counts. This isolates the (spin, yield) cadence from OS noise.
struct FakeWaitState {
    uint64_t now = 0ULL;
    uint64_t step_ns = 0ULL;
    uint64_t polls = 0ULL;
    uint64_t yields = 0ULL;
    uint64_t spin_ticks_sum = 0ULL;
    bool timeout_cb = false;
};

static bool run_fake_wait(FakeWaitState& f, uint64_t timeout_ns, const w151a::BatchDecodeWaitConfig& cfg,
                          w151a::Aql2AsyncStats& stats) {
    return w151a::wait_batch_decode_no_blocked_sleep(
        timeout_ns,
        1'000'000'000ULL, // 1 tick = 1 ns
        [&f]() noexcept -> uint64_t { return f.now; },
        [&f](uint64_t spin_ticks) noexcept -> int64_t {
            ++f.polls;
            f.spin_ticks_sum += spin_ticks;
            if (f.step_ns <= f.now) return 0; // completed during the previous yield
            const uint64_t end = f.now + spin_ticks;
            if (f.step_ns <= end) {
                f.now = f.step_ns; // signal fires mid-spin; HSA_WAIT_STATE_ACTIVE returns at once
                return 0;
            }
            f.now = end;
            return 1; // still >= 1 (not done)
        },
        [&f](uint64_t sleep_ns) noexcept { ++f.yields; f.now += sleep_ns; },
        [&f]() noexcept { f.timeout_cb = true; },
        &stats,
        cfg);
}

static void test_turbo_spin_zero_yield_fast_steps() {
    const w151a::BatchDecodeWaitConfig turbo = [] {
        w151a::BatchDecodeWaitConfig c{};
        c.active_spin_ns = 400'000ULL;
        c.micro_yield_ns = 50'000ULL;
        return c;
    }();
    const w151a::BatchDecodeWaitConfig legacy = w151a::BatchDecodeWaitConfig{}; // W151-A: 150 us / 50 us
    CHECK(legacy.active_spin_ns == w152b::kLegacyW151ActiveSpinNs);

    // Fast step 300 us: turbo completes inside ONE pure spin -> 0 yields, 0 OS wakeup jitter.
    {
        FakeWaitState f{}; f.step_ns = 300'000ULL;
        w151a::Aql2AsyncStats st{};
        CHECK(run_fake_wait(f, 2'000'000'000ULL, turbo, st));
        CHECK(f.yields == 0ULL);
        CHECK(f.polls == 1ULL);
        CHECK(f.now == 300'000ULL);
        CHECK(!f.timeout_cb);
        CHECK(st.active_poll_waits.load() == 1ULL);
        CHECK(st.micro_yield_sleeps.load() == 0ULL);
        CHECK(st.avoided_blocked_sleeps.load() == 1ULL);
    }
    // Edge: exactly 400 us still fits (<=).
    {
        FakeWaitState f{}; f.step_ns = 400'000ULL;
        w151a::Aql2AsyncStats st{};
        CHECK(run_fake_wait(f, 2'000'000'000ULL, turbo, st));
        CHECK(f.yields == 0ULL);
        CHECK(f.polls == 1ULL);
    }
    // Same 300 us step under the W151-A legacy 150 us window: 1 yield (the jitter path turbo removes).
    {
        FakeWaitState f{}; f.step_ns = 300'000ULL;
        w151a::Aql2AsyncStats st{};
        CHECK(run_fake_wait(f, 2'000'000'000ULL, legacy, st));
        CHECK(f.yields == 1ULL);
        CHECK(f.polls == 2ULL);
        CHECK(f.now == 300'000ULL); // observed on time (yield was pre-completion)
        CHECK(st.micro_yield_sleeps.load() == 1ULL);
    }
    // 401 us: one yield past the window, then completion on the next poll.
    {
        FakeWaitState f{}; f.step_ns = 400'001ULL;
        w151a::Aql2AsyncStats st{};
        CHECK(run_fake_wait(f, 2'000'000'000ULL, turbo, st));
        CHECK(f.yields == 1ULL);
        CHECK(f.polls == 2ULL);
        CHECK(f.now == 450'000ULL); // completion landed inside the 50 us yield: observed 49 us late
    }
    // Slow step 5 ms: bounded yields == turbo_yield_upper_bound (11), never 100 (50 us each).
    {
        FakeWaitState f{}; f.step_ns = 5'000'000ULL;
        w151a::Aql2AsyncStats st{};
        CHECK(run_fake_wait(f, 2'000'000'000ULL, turbo, st));
        CHECK(f.yields == 11ULL);
        CHECK(f.yields <= w152b::turbo_yield_upper_bound(5'000'000ULL, 400'000ULL, 50'000ULL));
        CHECK(f.polls == 12ULL);
        CHECK(f.now == 5'000'000ULL);
    }
    // Full 6.5 ms decode step: bounded yields == 14, poll count bounded.
    {
        FakeWaitState f{}; f.step_ns = 6'500'000ULL;
        w151a::Aql2AsyncStats st{};
        CHECK(run_fake_wait(f, 2'000'000'000ULL, turbo, st));
        CHECK(f.yields == 14ULL);
        CHECK(f.yields <= w152b::turbo_yield_upper_bound(6'500'000ULL, 400'000ULL, 50'000ULL));
        CHECK(f.polls == 15ULL);
    }
    // Timeout path: step 10 ms vs 2 ms deadline -> on_timeout fired, wait_timeouts == 1, returns false.
    {
        FakeWaitState f{}; f.step_ns = 10'000'000ULL;
        w151a::Aql2AsyncStats st{};
        CHECK(!run_fake_wait(f, 2'000'000ULL, turbo, st));
        CHECK(f.timeout_cb);
        CHECK(st.wait_timeouts.load() == 1ULL);
        CHECK(st.active_poll_waits.load() == 0ULL);
    }
    // Turbo 0 us (NEFON_B4_AQL2_TURBO_SPIN_US=0): yields every poll (1 ns spin), still completes.
    {
        w151a::BatchDecodeWaitConfig z{};
        z.active_spin_ns = 0ULL;
        z.micro_yield_ns = 50'000ULL;
        FakeWaitState f{}; f.step_ns = 120'000ULL;
        w151a::Aql2AsyncStats st{};
        CHECK(run_fake_wait(f, 2'000'000'000ULL, z, st));
        CHECK(f.yields == 3ULL); // 1ns,50us,1ns,50us,1ns,50us,1ns -> done at ~120001
        CHECK(f.now >= 120'000ULL);
    }
    // resolve_batch_decode_wait_config honors the override end-to-end.
    {
        w152b::aql2_turbo_spin_us_test_override().store(1000, std::memory_order_relaxed);
        const auto c = w152b::resolve_batch_decode_wait_config();
        CHECK(c.active_spin_ns == 1'000'000ULL);
        CHECK(c.micro_yield_ns == 50'000ULL);
        FakeWaitState f{}; f.step_ns = 900'000ULL;
        w151a::Aql2AsyncStats st{};
        CHECK(run_fake_wait(f, 2'000'000'000ULL, c, st));
        CHECK(f.yields == 0ULL); // 900 us now fits a 1000 us spin
        w152b::aql2_turbo_spin_us_test_override().store(-1, std::memory_order_relaxed);
    }
}

// ============================================================================
// Part B: BridgeStreamTracker redundant cudaStreamSynchronize skip
// ============================================================================

struct MockAsyncSession {
    std::atomic<uint32_t> drain_count{0};
    std::atomic<bool> in_flight{false};
    std::atomic<bool> fail_drain{false};
    w151a::DrainReason last_reason = w151a::DrainReason::Explicit;
};

static bool mock_drain_fn(void* ctx, w151a::DrainReason reason, char* err_buf, size_t err_cap) noexcept {
    auto* m = static_cast<MockAsyncSession*>(ctx);
    m->last_reason = reason;
    m->drain_count.fetch_add(1u, std::memory_order_relaxed);
    if (m->fail_drain.load()) {
        if (err_buf && err_cap > 0u) { std::strncpy(err_buf, "mock drain failed", err_cap - 1u); err_buf[err_cap - 1u] = '\0'; }
        return false;
    }
    m->in_flight.store(false);
    return true;
}

static void test_bridge_tracker_redundant_sync_skip() {
    int sync_calls = 0;
    auto sync_ok = [&]() { ++sync_calls; return true; };

    // B1: clean stream, !bridge_active, no H2D/memset -> NO cudaStreamSynchronize (redundant skip).
    {
        aql2::BridgeStreamTracker t{};
        t.mark_hip_stream_clean();
        CHECK(t.prepare_aql_launch(false, false, false, sync_ok));
        CHECK(sync_calls == 0);
        CHECK(t.stats().executed_stream_syncs == 0u);
        CHECK(t.stats().skipped_redundant_stream_syncs == 1u);
        CHECK(t.stats().skipped_stream_syncs == 1u);
        CHECK(!t.hip_stream_dirty());
    }
    // B2: dirty stream, !bridge_active -> sync executed exactly once (unchanged).
    {
        aql2::BridgeStreamTracker t{};
        CHECK(t.hip_stream_dirty());
        CHECK(t.prepare_aql_launch(false, false, false, sync_ok));
        CHECK(sync_calls == 1);
        CHECK(t.stats().executed_stream_syncs == 1u);
        CHECK(t.stats().skipped_redundant_stream_syncs == 0u);
        CHECK(!t.hip_stream_dirty());
    }
    // B3: clean stream but caller needs H2D copy -> sync still executed.
    {
        aql2::BridgeStreamTracker t{};
        t.mark_hip_stream_clean();
        CHECK(t.prepare_aql_launch(false, true, false, sync_ok));
        CHECK(sync_calls == 2);
        CHECK(t.stats().executed_stream_syncs == 1u);
        CHECK(t.stats().skipped_redundant_stream_syncs == 0u);
    }
    // B4: clean stream but caller needs V4 memset -> sync executed.
    {
        aql2::BridgeStreamTracker t{};
        t.mark_hip_stream_clean();
        CHECK(t.prepare_aql_launch(false, false, true, sync_ok));
        CHECK(sync_calls == 3);
        CHECK(t.stats().executed_stream_syncs == 1u);
        CHECK(t.stats().skipped_redundant_stream_syncs == 0u);
    }
    // B5: bridge_active + clean -> legacy fast path (not counted as redundant).
    {
        aql2::BridgeStreamTracker t{};
        t.mark_hip_stream_clean();
        CHECK(t.prepare_aql_launch(true, false, false, sync_ok));
        CHECK(sync_calls == 3);
        CHECK(t.stats().skipped_stream_syncs == 1u);
        CHECK(t.stats().skipped_redundant_stream_syncs == 0u);
        CHECK(t.stats().skipped_h2d_copies == 1u);
    }
    // B6: pending async drain runs (H2dBarrier) BEFORE the redundant skip; stream_sync_fn never called.
    {
        aql2::BridgeStreamTracker t{};
        t.mark_hip_stream_clean();
        MockAsyncSession m{};
        m.in_flight.store(true);
        CHECK(w151a::register_pending_drain(&m, mock_drain_fn));
        CHECK(t.prepare_aql_launch(false, false, false, sync_ok));
        CHECK(m.drain_count.load() == 1u);
        CHECK(m.last_reason == w151a::DrainReason::H2dBarrier);
        CHECK(!m.in_flight.load());
        CHECK(sync_calls == 3);
        CHECK(t.stats().skipped_redundant_stream_syncs == 1u);
        CHECK(!w151a::has_pending_drain()); // registry cleared by drain
    }
    // B7: failed drain -> false, dirty stays true, sync_fn not called.
    {
        aql2::BridgeStreamTracker t{};
        t.mark_hip_stream_clean();
        MockAsyncSession m{};
        m.in_flight.store(true);
        m.fail_drain.store(true);
        CHECK(w151a::register_pending_drain(&m, mock_drain_fn));
        CHECK(!t.prepare_aql_launch(false, false, false, sync_ok));
        CHECK(t.hip_stream_dirty());
        CHECK(sync_calls == 3);
        CHECK(t.stats().skipped_redundant_stream_syncs == 0u);
        w151a::unregister_pending_drain(&m);
    }
    // B8: Wave-81 zero-sync regression matrix is bit-identical for bridge_active=true.
    {
        aql2::BridgeStreamTracker tracker;
        int sc = 0;
        auto ok = [&]() { ++sc; return true; };
        auto fail = [&]() { ++sc; return false; };
        CHECK(tracker.hip_stream_dirty());
        CHECK(tracker.prepare_aql_launch(true, false, false, ok));
        tracker.complete_aql_launch(true, false);
        CHECK(sc == 1 && !tracker.hip_stream_dirty());
        for (int i = 0; i < 100; ++i) {
            CHECK(tracker.prepare_aql_launch(true, false, false, ok)); // verify
            tracker.complete_aql_launch(true, false);
            CHECK(tracker.prepare_aql_launch(true, false, false, ok)); // draft
            tracker.complete_aql_launch(true, false);
        }
        CHECK(sc == 1);
        CHECK(tracker.stats().executed_stream_syncs == 1u);
        CHECK(tracker.stats().skipped_stream_syncs == 200u);
        CHECK(tracker.stats().skipped_redundant_stream_syncs == 0u);
        CHECK(tracker.stats().skipped_h2d_copies == 201u);
        CHECK(tracker.stats().skipped_v4_memsets == 201u);
        CHECK(tracker.stats().skipped_d2h_copies == 201u);
        CHECK(tracker.prepare_aql_launch(true, false, false, ok));
        tracker.complete_aql_launch(true, /*caller_needs_d2h_copy=*/true);
        CHECK(tracker.hip_stream_dirty());
        CHECK(!tracker.prepare_aql_launch(true, false, false, fail));
        CHECK(tracker.hip_stream_dirty());
        CHECK(tracker.prepare_aql_launch(true, false, false, ok));
        CHECK(!tracker.hip_stream_dirty());
        CHECK(tracker.stats().executed_stream_syncs == 2u); // failed sync is not counted as executed
    }
}

// ============================================================================
// Part C: w124 graph_entry Zero-Exec matching (nullptr-safe)
// ============================================================================

struct FakeSession { int id = 0; };
struct FakeSlot {
    std::unique_ptr<FakeSession> session;
    bool want_replay() const noexcept { return session != nullptr; }
};
struct ZeroExecEntry {
    void* exec = nullptr;
    int key = 0;
    uint64_t last_use = 0;
    FakeSlot aql{};
    bool is_live() const noexcept { return exec != nullptr || aql.want_replay(); }
    bool is_zero_exec() const noexcept { return exec == nullptr && aql.want_replay(); }
};
struct LegacyEntry {
    void* exec = nullptr;
    int key = 0;
    uint64_t last_use = 0;
};
static_assert(!std::is_same_v<ZeroExecEntry, LegacyEntry>);

static void test_w124_zero_exec_graph_entry() {
    static_assert(hf::nemochonk::w124::entry_is_live(LegacyEntry{}) == false);
    static_assert(hf::nemochonk::w124::entry_is_zero_exec(LegacyEntry{}) == false);

    // C1: legacy entry type (no is_live) keeps the exact W124 behavior.
    {
        std::vector<LegacyEntry> cache(3);
        int destroyed = 0;
        auto destroy = [&](void* p) { CHECK(p != nullptr); ++destroyed; };
        int a = 1, b = 2;
        auto& e0 = hf::nemochonk::w124::graph_entry(cache, 7, true, destroy);
        CHECK(e0.exec == nullptr && e0.key == 7);
        e0.exec = &a; e0.last_use = 1;
        auto& hit = hf::nemochonk::w124::graph_entry(cache, 7, true, destroy);
        CHECK(&hit == &e0 && hit.exec == &a && destroyed == 0); // hit via exec
        auto& e1 = hf::nemochonk::w124::graph_entry(cache, 8, true, destroy);
        CHECK(&e1 == &cache[1] && destroyed == 0);               // dead slot chosen, no eviction
        e1.exec = &b; e1.last_use = 2;
        auto& e2 = hf::nemochonk::w124::graph_entry(cache, 9, true, destroy);
        CHECK(&e2 == &cache[2] && destroyed == 0);               // last dead slot, still no eviction
        e2.exec = &b; e2.last_use = 3;
        int evicted = -1;
        auto& e3 = hf::nemochonk::w124::graph_entry(cache, 10, true, destroy, &evicted);
        CHECK(&e3 == &e0 && destroyed == 1 && evicted == 7);     // all live: LRU victim = oldest (key 7)
        CHECK(e3.key == 10 && e3.exec == nullptr);
    }
    // C2: zero-exec slot (exec == nullptr && want_replay) MATCHES on key; no eviction, destroy never called.
    {
        std::vector<ZeroExecEntry> cache(3);
        int destroyed = 0;
        auto destroy = [&](void* p) { CHECK(p != nullptr); ++destroyed; };
        auto& e0 = hf::nemochonk::w124::graph_entry(cache, 11, true, destroy);
        e0.aql.session = std::make_unique<FakeSession>(FakeSession{42});
        CHECK(e0.exec == nullptr && e0.is_live() && e0.is_zero_exec());
        auto& hit = hf::nemochonk::w124::graph_entry(cache, 11, true, destroy);
        CHECK(&hit == &e0);
        CHECK(hit.aql.want_replay() && hit.aql.session->id == 42); // same session, untouched
        CHECK(destroyed == 0);
    }
    // C3: [zero-exec(K1), dead] -> lookup K2 picks the DEAD slot, never the live zero-exec slot.
    {
        std::vector<ZeroExecEntry> cache(2);
        int destroyed = 0;
        auto destroy = [&](void* p) { CHECK(p != nullptr); ++destroyed; };
        auto& e0 = hf::nemochonk::w124::graph_entry(cache, 1, true, destroy);
        e0.aql.session = std::make_unique<FakeSession>(FakeSession{1});
        e0.last_use = 100;
        bool ev_ze = true;
        auto& e1 = hf::nemochonk::w124::graph_entry(cache, 2, true, destroy, static_cast<int*>(nullptr), &ev_ze);
        CHECK(&e1 == &cache[1]);
        CHECK(ev_ze == false);
        CHECK(destroyed == 0);
        CHECK(cache[0].is_zero_exec() && cache[0].key == 1); // zero-exec slot intact
    }
    // C4: all live, oldest is zero-exec -> evicted; evicted_zero_exec=true; destroy NOT called (exec null);
    //     the slot is reset through *pick = {} which drops the AQL session (unique_ptr) cleanly.
    {
        std::vector<ZeroExecEntry> cache(3);
        int destroyed = 0;
        auto destroy = [&](void* p) { CHECK(p != nullptr); ++destroyed; };
        static int g1 = 1, g2 = 2;
        auto& e0 = hf::nemochonk::w124::graph_entry(cache, 10, true, destroy);
        e0.aql.session = std::make_unique<FakeSession>(FakeSession{10});
        e0.last_use = 1; // oldest
        auto& e1 = hf::nemochonk::w124::graph_entry(cache, 11, true, destroy);
        e1.exec = &g1; e1.last_use = 5;
        auto& e2 = hf::nemochonk::w124::graph_entry(cache, 12, true, destroy);
        e2.exec = &g2; e2.last_use = 9;
        int evicted_key = -1;
        bool ev_ze = false;
        auto& e3 = hf::nemochonk::w124::graph_entry(cache, 13, true, destroy, &evicted_key, &ev_ze);
        CHECK(&e3 == &e0);
        CHECK(evicted_key == 10);
        CHECK(ev_ze == true);
        CHECK(destroyed == 0);          // never destroy(nullptr)
        CHECK(!e3.is_live() && e3.key == 13 && e3.exec == nullptr && !e3.aql.want_replay());
        CHECK(e1.exec == &g1 && e2.exec == &g2); // others untouched
    }
    // C5: all live with exec -> oldest evicted via destroy(ptr) exactly once; evicted_zero_exec=false.
    {
        std::vector<ZeroExecEntry> cache(2);
        int destroyed = 0;
        void* destroyed_ptr = nullptr;
        auto destroy = [&](void* p) { CHECK(p != nullptr); ++destroyed; destroyed_ptr = p; };
        static int h1 = 1, h2 = 2;
        auto& e0 = hf::nemochonk::w124::graph_entry(cache, 20, true, destroy);
        e0.exec = &h1; e0.last_use = 3;
        auto& e1 = hf::nemochonk::w124::graph_entry(cache, 21, true, destroy);
        e1.exec = &h2; e1.last_use = 4;
        bool ev_ze = true;
        auto& e2 = hf::nemochonk::w124::graph_entry(cache, 22, true, destroy, static_cast<int*>(nullptr), &ev_ze);
        CHECK(&e2 == &e0 && destroyed == 1 && destroyed_ptr == static_cast<void*>(&h1));
        CHECK(ev_ze == false);
    }
    // C6: mixed live (exec) + zero-exec: a zero-exec with a NEWER last_use is not the victim.
    {
        std::vector<ZeroExecEntry> cache(2);
        int destroyed = 0;
        auto destroy = [&](void* p) { CHECK(p != nullptr); ++destroyed; };
        static int k1 = 1;
        auto& e0 = hf::nemochonk::w124::graph_entry(cache, 30, true, destroy);
        e0.exec = &k1; e0.last_use = 1; // oldest, has exec
        auto& e1 = hf::nemochonk::w124::graph_entry(cache, 31, true, destroy);
        e1.aql.session = std::make_unique<FakeSession>(FakeSession{31});
        e1.last_use = 50;
        bool ev_ze = true;
        auto& e2 = hf::nemochonk::w124::graph_entry(cache, 32, true, destroy, static_cast<int*>(nullptr), &ev_ze);
        CHECK(&e2 == &e0 && destroyed == 1 && ev_ze == false);
        CHECK(cache[1].is_zero_exec() && cache[1].key == 31);
    }
    // C7: enabled=false scans only slot 0 (legacy semantics preserved).
    {
        std::vector<ZeroExecEntry> cache(3);
        auto destroy = [&](void*) {};
        auto& e0 = hf::nemochonk::w124::graph_entry(cache, 40, false, destroy);
        e0.aql.session = std::make_unique<FakeSession>(FakeSession{40});
        auto& e1 = hf::nemochonk::w124::graph_entry(cache, 41, false, destroy);
        CHECK(&e1 == &cache[0]); // only slot 0 considered; zero-exec slot 0 is the victim
        CHECK(!e1.is_live() && e1.key == 41);
    }
}

// ============================================================================
// Part D: kernarg flush decision table + KernargSlabFlushTracker
// ============================================================================

static void test_kernarg_flush_decision_table() {
    // D1: truth table.
    CHECK(!w152b::should_flush_kernarg_slab(false, true, true));   // host slab: never
    CHECK(!w152b::should_flush_kernarg_slab(false, false, false));
    CHECK(!w152b::should_flush_kernarg_slab(true, false, true));   // VRAM + clean + skip opt => ZERO flush
    CHECK(w152b::should_flush_kernarg_slab(true, true, true));     // VRAM + dirty => flush
    CHECK(w152b::should_flush_kernarg_slab(true, false, false));   // legacy opt-out: always
    CHECK(w152b::should_flush_kernarg_slab(true, true, false));
    // (ReplayQueueOptions::skip_clean_kernarg_flush defaults to true; asserted by test_w85 under HSA headers.)

    // D2: 64 consecutive submits with zero dirty args => 0 PCIe BAR flush callbacks.
    aql2::KernargSlabFlushTracker tr{};
    int flushes = 0;
    for (int i = 0; i < 64; ++i) {
        if (w152b::should_flush_kernarg_slab(true, tr.is_dirty(), true)) {
            tr.flush_if_dirty([&]() { ++flushes; });
        }
    }
    CHECK(flushes == 0);
    CHECK(tr.stats().flushes_executed == 0u);
    // mark_dirty (e.g. init_slab_defaults) => exactly one flush on the next submit, then clean again.
    tr.mark_dirty();
    CHECK(tr.is_dirty());
    int executed = 0;
    tr.flush_if_dirty([&]() { ++flushes; ++executed; });
    CHECK(flushes == 1 && executed == 1 && !tr.is_dirty());
    CHECK(tr.stats().flushes_executed == 1u);
    tr.flush_if_dirty([&]() { ++flushes; });
    CHECK(flushes == 1);
    CHECK(tr.stats().flushes_skipped >= 1u);
}

// ============================================================================
// Part E: Op 20 Diff-Cache-KV IPC client round-trip (in-memory /dev/shm mock sidecar)
// ============================================================================

#if defined(__linux__)
struct TempShmSegment {
    std::string posix_name;
    std::string fs_path;
    int fd = -1;
    uint8_t* ptr = nullptr;
    size_t bytes = ps::Pro7ShmLayout::kTotalBytes;
    bool unlinked = false;

    explicit TempShmSegment(const char* tag) {
        const auto ns = static_cast<unsigned long long>(
            std::chrono::steady_clock::now().time_since_epoch().count());
        posix_name = "/w152b_pro7_" + std::string(tag) + "_" +
                     std::to_string(static_cast<unsigned long long>(::getpid())) + "_" + std::to_string(ns);
        fs_path = "/dev/shm" + posix_name;
        fd = ::shm_open(posix_name.c_str(), O_RDWR | O_CREAT | O_EXCL, 0600);
        if (fd < 0) return;
        if (::ftruncate(fd, static_cast<off_t>(bytes)) != 0) { cleanup(); return; }
        void* p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (p == MAP_FAILED) { cleanup(); return; }
        ptr = static_cast<uint8_t*>(p);
        std::memset(ptr, 0, ps::Pro7ShmLayout::kQoSlabOffset);
    }
    ps::Pro7ShmHeader* header() const noexcept {
        return reinterpret_cast<ps::Pro7ShmHeader*>(ptr + ps::Pro7ShmLayout::kHeaderOffset);
    }
    ps::Pro7CmdRing* init_cmd_ring() const noexcept {
        return ps::Pro7CmdRing::init_in_place(ptr + ps::Pro7ShmLayout::kCmdRingOffset, ps::Pro7ShmLayout::kCmdRingRegion);
    }
    ps::Pro7RspRing* init_rsp_ring() const noexcept {
        return ps::Pro7RspRing::init_in_place(ptr + ps::Pro7ShmLayout::kRspRingOffset, ps::Pro7ShmLayout::kRspRingRegion);
    }
    uint8_t* qo_slab() const noexcept { return ptr + ps::Pro7ShmLayout::kQoSlabOffset; }
    void cleanup() noexcept {
        if (ptr) { ::munmap(ptr, bytes); ptr = nullptr; }
        if (fd >= 0) { ::close(fd); fd = -1; }
        if (!unlinked && !posix_name.empty()) { (void)::shm_unlink(posix_name.c_str()); unlinked = true; }
    }
    ~TempShmSegment() { cleanup(); }
};

static uint64_t mono_ns() noexcept {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count());
}

// Mirrors megaslot-pro7-sidecar's Op 20 handler: two-stage validation (validate_cmd +
// pro7_validate_diffcache_hdr_and_spans), then aux = (spans << 16) | tokens, reserved = bytes_patched,
// t_gpu_start/end CLOCK_MONOTONIC_RAW. Also answers HELLO (PingRttBench echo) + ConfigureSlots.
struct MockSidecar {
    TempShmSegment& seg;
    ps::Pro7CmdRing* cmd_ring = nullptr;
    ps::Pro7RspRing* rsp_ring = nullptr;
    uint32_t caps = 0u;
    uint64_t max_ctx = 6'201'031ULL;
    std::atomic<uint32_t> cur_num_slots{1u};
    std::atomic<uint64_t> cur_slot_stride{0ULL};

    std::atomic<bool> stop{false};
    std::atomic<bool> reject_op20{false};
    std::atomic<bool> corrupt_echo_aux{false};
    std::atomic<uint64_t> op20_cmds{0};
    std::atomic<uint64_t> op20_ok{0};
    std::atomic<uint64_t> op20_bad_desc{0};
    std::atomic<uint64_t> hello_cmds{0};
    std::atomic<uint64_t> configure_cmds{0};
    std::atomic<uint32_t> last_op20_flags{0};
    std::atomic<uint32_t> last_op20_layer{0};
    std::atomic<uint32_t> last_op20_n_tokens{0};
    std::atomic<uint32_t> last_op20_payload_bytes{0};
    std::atomic<uint32_t> last_op20_past_len{0};
    std::atomic<uint32_t> last_hdr_crc32{0};
    std::atomic<uint32_t> last_hdr_slot_id{0};
    std::atomic<uint32_t> last_hdr_num_layers{0};
    std::atomic<uint32_t> last_hdr_flags{0};
    std::atomic<uint64_t> last_aux{0};
    std::atomic<uint64_t> last_bytes_patched{0};
    std::atomic<uint64_t> last_row_payload_hash{0};
    std::thread thr;

    MockSidecar(TempShmSegment& s, uint32_t cap_bits, uint64_t max_tokens) : seg(s), caps(cap_bits), max_ctx(max_tokens) {
        auto* hdr = seg.header();
        hdr->magic0 = ps::kShmMagic0;
        hdr->magic1 = ps::kShmMagic1;
        hdr->abi_ver = ps::kShmAbiVer;
        hdr->flags = caps;
        hdr->arena_bytes = ps::kArenaBytes;
        hdr->max_ctx = max_tokens;
        hdr->k_pro = 0u;
        hdr->server_pid = static_cast<uint32_t>(::getpid());
        hdr->sidecar_pid = static_cast<uint32_t>(::getpid());
        hdr->shutdown_flag.store(0u, std::memory_order_relaxed);
        hdr->ready_flag.store(1u, std::memory_order_release);
        cur_slot_stride.store(max_tokens);
        cmd_ring = seg.init_cmd_ring();
        rsp_ring = seg.init_rsp_ring();
        thr = std::thread([this]() { run(); });
    }
    ~MockSidecar() {
        stop.store(true, std::memory_order_release);
        if (thr.joinable()) thr.join();
    }

    static uint64_t fnv1a(const uint8_t* p, size_t n) noexcept {
        uint64_t h = 1469598103934665603ULL;
        for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ULL; }
        return h;
    }

    void run() {
        while (!stop.load(std::memory_order_acquire)) {
            ps::Pro7CmdDesc cmd{};
            if (!cmd_ring->try_pop(cmd)) {
                std::this_thread::yield();
                continue;
            }
            ps::Pro7RspDesc rsp{};
            rsp.seq = cmd.seq;
            rsp.payload_offset = cmd.payload_offset;
            rsp.layer = cmd.layer;
            rsp.status = static_cast<uint32_t>(ps::Pro7Status::Ok);
            const auto op = static_cast<ps::Pro7Opcode>(cmd.opcode);
            const uint64_t t0 = mono_ns();
            rsp.t_gpu_start = t0;
            rsp.t_gpu_end = t0 + 1ULL;

            if (op == ps::Pro7Opcode::PingRttBench) {
                hello_cmds.fetch_add(1u, std::memory_order_relaxed);
                rsp.payload_bytes = cmd.payload_bytes; // echo bytes stay in the qo slot
                rsp.aux = corrupt_echo_aux.load() ? (cmd.aux ^ 1u) : cmd.aux;
            } else if (op == ps::Pro7Opcode::ConfigureSlots) {
                configure_cmds.fetch_add(1u, std::memory_order_relaxed);
                const auto plan = ps::Pro7SlotPartitionPlan::build(max_ctx, cmd.n_tokens);
                cur_num_slots.store(plan.num_slots);
                cur_slot_stride.store(plan.slot_stride);
                rsp.payload_bytes = 0u;
                rsp.aux = plan.slot_stride; // client checks rsp.aux == plan.slot_stride
            } else if (op == ps::Pro7Opcode::DiffCacheKvRefresh) {
                op20_cmds.fetch_add(1u, std::memory_order_relaxed);
                last_op20_flags.store(cmd.flags);
                last_op20_layer.store(cmd.layer);
                last_op20_n_tokens.store(cmd.n_tokens);
                last_op20_payload_bytes.store(cmd.payload_bytes);
                last_op20_past_len.store(cmd.past_len);
                const uint32_t n_slots = cur_num_slots.load();
                const uint64_t stride = cur_slot_stride.load();
                bool ok = !reject_op20.load() &&
                    ps::validate_cmd(cmd, ps::Pro7ShmLayout::kQoSlabBytes, ps::Pro7ShmLayout::kAppendSlabBytes,
                                     max_ctx, n_slots, stride, caps);
                if (ok) {
                    const uint8_t* req_ptr = seg.qo_slab() + cmd.payload_offset;
                    ps::Pro7DiffCacheKvHdr d_hdr{};
                    std::memcpy(&d_hdr, req_ptr, sizeof(d_hdr));
                    last_hdr_crc32.store(d_hdr.crc32);
                    last_hdr_slot_id.store(d_hdr.slot_id);
                    last_hdr_num_layers.store(d_hdr.num_layers);
                    last_hdr_flags.store(d_hdr.flags);
                    const uint64_t avail_span_bytes = cmd.payload_bytes - sizeof(ps::Pro7DiffCacheKvHdr);
                    const uint32_t max_spans_avail = static_cast<uint32_t>(
                        std::min<uint64_t>(avail_span_bytes / sizeof(ps::Pro7DiffSpan), ps::kDiffCacheMaxSpans));
                    const auto* spans_ptr = reinterpret_cast<const ps::Pro7DiffSpan*>(req_ptr + sizeof(ps::Pro7DiffCacheKvHdr));
                    if (ps::pro7_validate_diffcache_hdr_and_spans(d_hdr, spans_ptr, max_spans_avail, cmd,
                                                                  n_slots, stride, ps::kK4V2RowBytes)) {
                        const uint32_t total_spans = d_hdr.num_dirty_spans + d_hdr.num_border_spans;
                        const uint64_t meta_b = ps::diffcache_meta_bytes(total_spans);
                        uint64_t bytes_patched = 0ULL;
                        if (cmd.payload_bytes > meta_b) {
                            // sidecar copies count*240 per span per layer from row_src (sequential)
                            for (uint32_t li = 0u; li < d_hdr.num_layers; ++li) {
                                for (uint32_t si = 0u; si < total_spans; ++si) {
                                    bytes_patched += static_cast<uint64_t>(spans_ptr[si].count) * ps::kK4V2RowBytes;
                                }
                            }
                            last_row_payload_hash.store(fnv1a(req_ptr + meta_b, static_cast<size_t>(bytes_patched)));
                        }
                        op20_ok.fetch_add(1u, std::memory_order_relaxed);
                        rsp.aux = (static_cast<uint64_t>(total_spans) << 16) | (d_hdr.total_refresh_tokens & 0xFFFFu);
                        rsp.reserved = bytes_patched;
                        last_aux.store(rsp.aux);
                        last_bytes_patched.store(bytes_patched);
                    } else {
                        ok = false;
                    }
                }
                if (!ok) {
                    op20_bad_desc.fetch_add(1u, std::memory_order_relaxed);
                    rsp.status = static_cast<uint32_t>(ps::Pro7Status::BadDesc);
                }
                rsp.payload_bytes = 0u;
            } else if (op == ps::Pro7Opcode::Shutdown) {
                ps::sign_rsp(rsp);
                while (!rsp_ring->try_push(rsp) && !stop.load(std::memory_order_acquire)) {}
                break;
            } else {
                rsp.status = static_cast<uint32_t>(ps::Pro7Status::BadDesc);
            }
            ps::sign_rsp(rsp);
            while (!rsp_ring->try_push(rsp) && !stop.load(std::memory_order_acquire)) {}
        }
    }
};

static uint32_t ref_crc32(const void* data, size_t n) noexcept { // independent re-implementation
    const auto* p = static_cast<const uint8_t*>(data);
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0u; i < n; ++i) {
        crc ^= p[i];
        for (int b = 0; b < 8; ++b) crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
    }
    return ~crc;
}

static void test_op20_diffcache_client_roundtrip() {
    // CRC-32 reference sanity ("123456789" -> 0xCBF43926) on both the protocol + the independent impl.
    CHECK(ps::pro7_crc32_bytes("123456789", 9u) == 0xCBF43926u);
    CHECK(ref_crc32("123456789", 9u) == 0xCBF43926u);
    CHECK(static_cast<uint16_t>(ps::Pro7Opcode::DiffCacheKvRefresh) == 20u);
    CHECK(ps::kPro7FlagDiffDirtyPlusBorder == 0xC000u);
    CHECK(ps::diffcache_meta_bytes(3u) == 256u + 64u);
    CHECK(w152b::diffcache_cmd_flags(false, false) == 0x4000u);
    CHECK(w152b::diffcache_cmd_flags(true, false) == 0xC000u);
    CHECK(w152b::diffcache_cmd_flags(true, true) == (0xC000u | ps::kPro7FlagMultiSlot));
    CHECK(w152b::diffcache_bytes_saved_vs_full(1000u, 250u, 8u) == 750ULL * 8ULL * 240ULL);
    CHECK(w152b::diffcache_bytes_saved_vs_full(10u, 20u, 8u) == 0ULL);

    TempShmSegment seg("op20");
    CHECK(seg.ptr != nullptr);
    if (!seg.ptr) return;
    MockSidecar sidecar(seg, ps::kPro7CapDiffCacheKv | ps::kPro7CapMultiSlot, 6'201'031ULL);

    hf::nemochonk::pro7_ipc::Pro7IpcClient client;
    CHECK(client.connect(seg.fs_path, 2000u));
    CHECK(client.supports_diffcache_kv());
    CHECK(sidecar.hello_cmds.load() == 1u);

    struct EnvGuard {
        const char* n = "NEFON_PRO7_DIFFCACHE_CLIENT_ENABLE";
        char* prev = ::getenv(n) ? ::strdup(::getenv(n)) : nullptr;
        EnvGuard() { ::setenv(n, "1", 1); }
        ~EnvGuard() { if (prev) { ::setenv(n, prev, 1); ::free(prev); } else ::unsetenv(n); }
    } env_guard;

    const uint32_t window = 4096u;
    const uint32_t base = 0u;
    // E2a: 2 dirty + 1 border spans (0xC000), deliberately UNSORTED on input; meta-only.
    {
        ps::Pro7DiffSpan in[3] = {
            {100u, 8u, ps::kDiffSpanFlagBorder},   // block 6 gets 8 <= max_border_per_block 9
            {4090u, 6u, ps::kDiffSpanFlagDirty},
            {600u, 32u, ps::kDiffSpanFlagDirty},
        };
        w152b::Pro7DiffCacheRefreshRequest req{};
        req.layer = ps::kLayerAll;
        req.spans = in;
        req.n_spans = 3u;
        req.block_size = 16u;
        req.max_border_per_block = 9u;
        req.base_kv_pos = base;
        req.window_len = window;
        w152b::Pro7DiffCacheRefreshResult res{};
        CHECK(client.diffcache_kv_refresh_slot(req, &res));
        CHECK(res.refreshed_spans == 3u);
        CHECK(res.refreshed_tokens == 8u + 6u + 32u);
        CHECK(res.cmd_flags == 0xC000u);
        CHECK(res.num_layers == ps::kDsaLayers);
        CHECK(res.payload_bytes == 256u + 64u);
        CHECK(res.bytes_patched == 0ULL); // meta-only
        CHECK(res.sidecar_rtt_ns >= 1ULL);
        const uint64_t expect_saved = w152b::diffcache_bytes_saved_vs_full(window, 46u, 8u);
        CHECK(res.bytes_saved_vs_full == expect_saved);
        // Independent CRC-32 over the SORTED span array equals what the sidecar saw in the header.
        ps::Pro7DiffSpan sorted[3] = {in[2], in[0], in[1]};
        std::sort(sorted, sorted + 3, [](const auto& a, const auto& b) { return a.token_pos < b.token_pos; });
        CHECK(res.crc32 == ref_crc32(sorted, sizeof(sorted)));
        CHECK(sidecar.last_hdr_crc32.load() == res.crc32);
        CHECK(sidecar.last_aux.load() == ((3ULL << 16) | 46ULL));
        CHECK(sidecar.last_op20_flags.load() == 0xC000u);
        CHECK(sidecar.last_op20_layer.load() == ps::kLayerAll);
        CHECK(sidecar.last_op20_n_tokens.load() == 46u);
        CHECK(sidecar.last_hdr_num_layers.load() == 8u);
        CHECK(sidecar.last_hdr_flags.load() == 0xC000u);
        CHECK(sidecar.op20_ok.load() == 1u && sidecar.op20_bad_desc.load() == 0u);
        auto st = client.diffcache_stats();
        CHECK(st.calls == 1u && st.tokens_refreshed == 46u && st.border_calls == 1u);
        CHECK(st.bytes_saved_vs_full == expect_saved && st.fallbacks == 0u && st.rejected_local == 0u);
    }
    // E2b: dirty-only -> flags 0x4000; single layer -> num_layers 1.
    {
        ps::Pro7DiffSpan in[2] = {{10u, 4u, ps::kDiffSpanFlagDirty}, {500u, 8u, ps::kDiffSpanFlagDirty}};
        w152b::Pro7DiffCacheRefreshRequest req{};
        req.layer = 3u;
        req.spans = in; req.n_spans = 2u; req.block_size = 16u; req.max_border_per_block = 9u;
        req.base_kv_pos = base; req.window_len = window;
        w152b::Pro7DiffCacheRefreshResult res{};
        CHECK(client.diffcache_kv_refresh_slot(req, &res));
        CHECK(res.cmd_flags == 0x4000u);
        CHECK(res.num_layers == 1u);
        CHECK(res.refreshed_spans == 2u && res.refreshed_tokens == 12u);
        CHECK(sidecar.last_op20_layer.load() == 3u);
        CHECK(sidecar.last_hdr_flags.load() == 0x4000u);
        CHECK(sidecar.op20_ok.load() == 2u);
    }
    // E2c: with K4V2 row payload (full payload) -> sidecar computes bytes_patched; rows arrive byte-exact.
    {
        ps::Pro7DiffSpan in[2] = {{10u, 4u, ps::kDiffSpanFlagDirty}, {500u, 8u, ps::kDiffSpanFlagDirty}};
        const uint32_t layers = ps::kDsaLayers;
        const size_t rows = static_cast<size_t>(layers) * 12u;
        std::vector<uint8_t> kv(rows * ps::kK4V2RowBytes);
        for (size_t i = 0; i < kv.size(); ++i) kv[i] = static_cast<uint8_t>((i * 131u + 7u) & 0xFFu);
        w152b::Pro7DiffCacheRefreshRequest req{};
        req.layer = ps::kLayerAll;
        req.spans = in; req.n_spans = 2u; req.block_size = 16u; req.max_border_per_block = 9u;
        req.base_kv_pos = base; req.window_len = window;
        req.kv_rows = kv.data();
        w152b::Pro7DiffCacheRefreshResult res{};
        CHECK(client.diffcache_kv_refresh_slot(req, &res));
        const uint64_t expect_patched = static_cast<uint64_t>(12u) * layers * ps::kK4V2RowBytes;
        CHECK(res.bytes_patched == expect_patched);
        CHECK(sidecar.last_bytes_patched.load() == expect_patched);
        CHECK(sidecar.last_row_payload_hash.load() == MockSidecar::fnv1a(kv.data(), kv.size()));
        CHECK(res.payload_bytes == ps::diffcache_kv_payload_bytes(2u, layers, 12u));
        CHECK(sidecar.op20_ok.load() == 3u);
    }
    // E2d: strided rows (row_stride = 256) are packed to 240 B rows before staging.
    {
        ps::Pro7DiffSpan in[1] = {{20u, 3u, ps::kDiffSpanFlagDirty}};
        const size_t rows = 3u;
        std::vector<uint8_t> kv_strided(rows * 256u, 0xEEu);
        std::vector<uint8_t> kv_packed(rows * ps::kK4V2RowBytes);
        for (size_t r = 0; r < rows; ++r) {
            for (size_t b = 0; b < ps::kK4V2RowBytes; ++b) {
                const uint8_t v = static_cast<uint8_t>((r * 17u + b) & 0xFFu);
                kv_strided[r * 256u + b] = v;
                kv_packed[r * ps::kK4V2RowBytes + b] = v;
            }
        }
        w152b::Pro7DiffCacheRefreshRequest req{};
        req.layer = 2u;
        req.spans = in; req.n_spans = 1u; req.block_size = 16u; req.max_border_per_block = 9u;
        req.base_kv_pos = base; req.window_len = window;
        req.kv_rows = kv_strided.data();
        req.row_stride = 256u;
        w152b::Pro7DiffCacheRefreshResult res{};
        CHECK(client.diffcache_kv_refresh_slot(req, &res));
        CHECK(res.bytes_patched == rows * ps::kK4V2RowBytes);
        CHECK(sidecar.last_row_payload_hash.load() == MockSidecar::fnv1a(kv_packed.data(), kv_packed.size()));
        CHECK(sidecar.op20_ok.load() == 4u);
    }
    // E3: local rejects never reach the ring (op20_cmds unchanged), each bumps rejected_local + fallbacks.
    {
        const uint64_t before_cmds = sidecar.op20_cmds.load();
        auto st0 = client.diffcache_stats();
        w152b::Pro7DiffCacheRefreshRequest req{};
        req.layer = ps::kLayerAll; req.block_size = 16u; req.max_border_per_block = 9u;
        req.base_kv_pos = base; req.window_len = window;
        w152b::Pro7DiffCacheRefreshResult res{};

        ps::Pro7DiffSpan overlap[2] = {{10u, 10u, ps::kDiffSpanFlagDirty}, {15u, 5u, ps::kDiffSpanFlagDirty}};
        req.spans = overlap; req.n_spans = 2u;
        CHECK(!client.diffcache_kv_refresh_slot(req, &res));
        ps::Pro7DiffSpan oob[1] = {{4090u, 10u, ps::kDiffSpanFlagDirty}}; // 4100 > window
        req.spans = oob; req.n_spans = 1u;
        CHECK(!client.diffcache_kv_refresh_slot(req, &res));
        ps::Pro7DiffSpan zero[1] = {{10u, 0u, ps::kDiffSpanFlagDirty}};
        req.spans = zero; req.n_spans = 1u;
        CHECK(!client.diffcache_kv_refresh_slot(req, &res));
        req.spans = nullptr; req.n_spans = 0u;
        CHECK(!client.diffcache_kv_refresh_slot(req, &res));
        ps::Pro7DiffSpan badflag[1] = {{10u, 4u, 0x4u}};
        req.spans = badflag; req.n_spans = 1u;
        CHECK(!client.diffcache_kv_refresh_slot(req, &res));
        ps::Pro7DiffSpan ok1[1] = {{10u, 4u, ps::kDiffSpanFlagDirty}};
        req.spans = ok1; req.n_spans = 1u; req.block_size = 12u; // not pow2
        CHECK(!client.diffcache_kv_refresh_slot(req, &res));
        req.block_size = 16u; req.window_len = static_cast<uint32_t>(client.slot_stride()) ; req.base_kv_pos = 1u; // base+win > stride
        CHECK(!client.diffcache_kv_refresh_slot(req, &res));
        req.base_kv_pos = base; req.window_len = window; req.layer = ps::kDsaLayers; // 8 is not a layer
        CHECK(!client.diffcache_kv_refresh_slot(req, &res));
        req.layer = ps::kLayerAll;
        // max_border_per_block violated (border span 10 tokens with cap 9) -> sidecar validator fails locally.
        ps::Pro7DiffSpan border_cap[1] = {{0u, 10u, ps::kDiffSpanFlagBorder}};
        req.spans = border_cap; req.n_spans = 1u;
        CHECK(!client.diffcache_kv_refresh_slot(req, &res));
        CHECK(sidecar.op20_cmds.load() == before_cmds); // NOTHING reached the ring
        auto st1 = client.diffcache_stats();
        CHECK(st1.rejected_local == st0.rejected_local + 9u);
        CHECK(st1.fallbacks == st0.fallbacks + 9u);
        CHECK(st1.calls == st0.calls);
    }
    // E2e: border span exactly at the cap (9) passes.
    {
        ps::Pro7DiffSpan in[2] = {{0u, 9u, ps::kDiffSpanFlagBorder}, {300u, 5u, ps::kDiffSpanFlagDirty}};
        w152b::Pro7DiffCacheRefreshRequest req{};
        req.layer = ps::kLayerAll; req.spans = in; req.n_spans = 2u; req.block_size = 16u; req.max_border_per_block = 9u;
        req.base_kv_pos = base; req.window_len = window;
        w152b::Pro7DiffCacheRefreshResult res{};
        CHECK(client.diffcache_kv_refresh_slot(req, &res));
        CHECK(res.cmd_flags == 0xC000u && res.refreshed_tokens == 14u);
        CHECK(sidecar.op20_ok.load() == 5u);
    }
    // E8: multi-slot: configure 2 slots, refresh slot 1 layer 4 -> MultiSlot flag, hdr.slot_id == 1.
    {
        CHECK(client.configure_slots(2u));
        CHECK(sidecar.configure_cmds.load() == 1u);
        const uint64_t stride2 = client.slot_stride();
        CHECK(stride2 > 0ULL && stride2 < 6'201'031ULL);
        ps::Pro7DiffSpan in[1] = {{8u, 3u, ps::kDiffSpanFlagDirty}};
        w152b::Pro7DiffCacheRefreshRequest req{};
        req.slot_id = 1u; req.layer = 4u; req.spans = in; req.n_spans = 1u; req.block_size = 16u;
        req.max_border_per_block = 9u; req.base_kv_pos = 0u;
        req.window_len = static_cast<uint32_t>(std::min<uint64_t>(4096u, stride2));
        w152b::Pro7DiffCacheRefreshResult res{};
        CHECK(client.diffcache_kv_refresh_slot(req, &res));
        CHECK(res.cmd_flags == (0x4000u | ps::kPro7FlagMultiSlot));
        CHECK(sidecar.last_op20_flags.load() == res.cmd_flags);
        CHECK(sidecar.last_op20_layer.load() == ps::pack_layer_slot(4u, 1u));
        CHECK(sidecar.last_hdr_slot_id.load() == 1u);
        CHECK(sidecar.last_hdr_num_layers.load() == 1u);
        CHECK(sidecar.last_hdr_flags.load() == 0x4000u); // hdr.flags = cmd.flags & DiffMask (MultiSlot stays in cmd)
        CHECK(sidecar.op20_ok.load() == 6u);
        // window beyond the per-slot stride -> local reject
        req.window_len = static_cast<uint32_t>(stride2) + 1u;
        CHECK(!client.diffcache_kv_refresh_slot(req, &res));
        // slot 2 out of range -> local reject
        req.window_len = 16u; req.slot_id = 2u;
        CHECK(!client.diffcache_kv_refresh_slot(req, &res));
    }
    // E6: sidecar rejects (BadDesc) -> false, rpc error recorded (opcode 20), fallback++.
    {
        sidecar.reject_op20.store(true);
        ps::Pro7DiffSpan in[1] = {{8u, 3u, ps::kDiffSpanFlagDirty}};
        w152b::Pro7DiffCacheRefreshRequest req{};
        req.slot_id = 0u; req.layer = 4u; req.spans = in; req.n_spans = 1u; req.block_size = 16u;
        req.max_border_per_block = 9u; req.base_kv_pos = 0u; req.window_len = 16u;
        auto st0 = client.diffcache_stats();
        w152b::Pro7DiffCacheRefreshResult res{};
        CHECK(!client.diffcache_kv_refresh_slot(req, &res));
        sidecar.reject_op20.store(false);
        CHECK(sidecar.op20_bad_desc.load() == 1u);
        auto st1 = client.diffcache_stats();
        CHECK(st1.fallbacks == st0.fallbacks + 1u);
        CHECK(st1.rejected_local == st0.rejected_local); // transport/sidecar failure, not local
        CHECK(client.stats(true).last_error_opcode == 20u);
        CHECK(client.stats(true).last_error_status == static_cast<uint32_t>(ps::Pro7Status::BadDesc));
        // client stays connected and recovers on the next call.
        CHECK(client.diffcache_kv_refresh_slot(req, &res));
        CHECK(sidecar.op20_ok.load() == 7u);
    }
    // E7: Pro7Stats snapshot carries the Op 20 counters and agrees with diffcache_stats().
    {
        const auto s = client.stats(true);
        const auto d = client.diffcache_stats();
        CHECK(s.diffcache_calls == d.calls);
        CHECK(s.diffcache_tokens_refreshed == d.tokens_refreshed);
        CHECK(s.diffcache_bytes_saved_vs_full == d.bytes_saved_vs_full);
        CHECK(s.diffcache_fallbacks == d.fallbacks);
        CHECK(s.diffcache_bytes_patched == d.bytes_patched);
        CHECK(s.diffcache_border_calls == d.border_calls);
        CHECK(s.diffcache_rejected_local == d.rejected_local);
        CHECK(d.calls == 7u);
        CHECK(d.border_calls == 2u); // E2a + E2e
        CHECK(d.fallbacks >= 12u);
        CHECK(s.remote_calls >= d.calls);
        CHECK(s.query_calls >= d.calls);
    }
    // E5: env opt-in OFF -> silent false, no ring traffic, no fallback bump (mirrors Op 12/16/17).
    {
        ::unsetenv("NEFON_PRO7_DIFFCACHE_CLIENT_ENABLE");
        ps::Pro7DiffSpan in[1] = {{8u, 3u, ps::kDiffSpanFlagDirty}};
        w152b::Pro7DiffCacheRefreshRequest req{};
        req.layer = 4u; req.spans = in; req.n_spans = 1u; req.block_size = 16u; req.max_border_per_block = 9u;
        req.base_kv_pos = 0u; req.window_len = 16u;
        const uint64_t before = sidecar.op20_cmds.load();
        auto st0 = client.diffcache_stats();
        CHECK(!client.diffcache_kv_refresh_slot(req));
        CHECK(sidecar.op20_cmds.load() == before);
        CHECK(client.diffcache_stats().fallbacks == st0.fallbacks);
        // ...but check_env_optin=false bypasses the env gate (engine wiring decides).
        w152b::Pro7DiffCacheRefreshResult res{};
        CHECK(client.diffcache_kv_refresh_slot(req, &res, /*check_env_optin=*/false));
        CHECK(sidecar.op20_cmds.load() == before + 1u);
        ::setenv("NEFON_PRO7_DIFFCACHE_CLIENT_ENABLE", "1", 1);
    }
    client.disconnect(false);

    // E4: sidecar WITHOUT kPro7CapDiffCacheKv -> fail-closed: never reaches the ring.
    {
        TempShmSegment seg2("nocap");
        CHECK(seg2.ptr != nullptr);
        if (!seg2.ptr) return;
        MockSidecar nocap(seg2, ps::kPro7CapMultiSlot, 6'201'031ULL);
        hf::nemochonk::pro7_ipc::Pro7IpcClient c2;
        CHECK(c2.connect(seg2.fs_path, 2000u));
        CHECK(!c2.supports_diffcache_kv());
        ps::Pro7DiffSpan in[1] = {{8u, 3u, ps::kDiffSpanFlagDirty}};
        w152b::Pro7DiffCacheRefreshRequest req{};
        req.layer = 4u; req.spans = in; req.n_spans = 1u; req.block_size = 16u; req.max_border_per_block = 9u;
        req.base_kv_pos = 0u; req.window_len = 16u;
        w152b::Pro7DiffCacheRefreshResult res{};
        CHECK(!c2.diffcache_kv_refresh_slot(req, &res));
        CHECK(nocap.op20_cmds.load() == 0u); // never left the host
        CHECK(nocap.hello_cmds.load() == 1u);
        const auto d = c2.diffcache_stats();
        CHECK(d.calls == 0u && d.fallbacks == 1u && d.rejected_local == 1u);
        // Disconnected client also fail-closed.
        c2.disconnect(false);
        CHECK(!c2.diffcache_kv_refresh_slot(req, &res, /*check_env_optin=*/false));
        CHECK(c2.diffcache_stats().fallbacks == 2u);
    }
}
#endif // __linux__

// ============================================================================
// Part F: pure helper edges
// ============================================================================

static void test_pure_helper_edges() {
    // sort_and_validate_diff_spans: stable sort by token_pos, exact token sum, per-kind counts.
    {
        ps::Pro7DiffSpan in[4] = {
            {50u, 5u, ps::kDiffSpanFlagBorder}, {10u, 4u, ps::kDiffSpanFlagDirty},
            {30u, 6u, ps::kDiffSpanFlagDirty},  {20u, 10u, ps::kDiffSpanFlagBorder},
        };
        std::vector<ps::Pro7DiffSpan> out;
        uint32_t nd = 0u, nb = 0u, tt = 0u;
        CHECK(w152b::sort_and_validate_diff_spans(in, 4u, 0u, 100u, out, nd, nb, tt));
        CHECK(out.size() == 4u && out[0].token_pos == 10u && out[1].token_pos == 20u && out[2].token_pos == 30u && out[3].token_pos == 50u);
        CHECK(nd == 2u && nb == 2u && tt == 25u);
        // n > kDiffCacheMaxSpans
        CHECK(!w152b::sort_and_validate_diff_spans(in, ps::kDiffCacheMaxSpans + 1u, 0u, 100u, out, nd, nb, tt));
        // window_len == 0
        CHECK(!w152b::sort_and_validate_diff_spans(in, 4u, 0u, 0u, out, nd, nb, tt));
        // base > 0 window check
        CHECK(!w152b::sort_and_validate_diff_spans(in, 4u, 15u, 100u, out, nd, nb, tt)); // span at 10 < base
        // touching spans (hi == next lo) are NOT overlapping
        ps::Pro7DiffSpan touch[2] = {{10u, 5u, ps::kDiffSpanFlagDirty}, {15u, 5u, ps::kDiffSpanFlagDirty}};
        CHECK(w152b::sort_and_validate_diff_spans(touch, 2u, 0u, 100u, out, nd, nb, tt));
        CHECK(tt == 10u);
    }
    // build_diffcache_hdr + the sidecar validator agree (pure round-trip, no SHM).
    {
        ps::Pro7DiffSpan sp[2] = {{10u, 4u, ps::kDiffSpanFlagDirty}, {500u, 8u, ps::kDiffSpanFlagBorder}};
        w152b::Pro7DiffCacheRefreshRequest req{};
        req.layer = ps::kLayerAll; req.block_size = 16u; req.max_border_per_block = 9u; req.window_len = 4096u;
        const auto hdr = w152b::build_diffcache_hdr(req, sp, 2u, 1u, 1u, 12u, ps::kDsaLayers, 0xC000u);
        CHECK(hdr.magic == ps::kDiffCacheMagic && hdr.version == ps::kDiffCacheVersion);
        CHECK(hdr.crc32 == ref_crc32(sp, sizeof(sp)));
        CHECK(hdr.checksum == ps::splitmix64_hash_bytes(&hdr, 248u));
        ps::Pro7CmdDesc cmd{};
        cmd.seq = 1u; cmd.payload_offset = 0u; cmd.payload_bytes = static_cast<uint32_t>(ps::diffcache_meta_bytes(2u));
        cmd.layer = ps::kLayerAll; cmd.n_tokens = 12u; cmd.past_len = 0u; cmd.flags = 0xC000u;
        cmd.opcode = static_cast<uint16_t>(ps::Pro7Opcode::DiffCacheKvRefresh);
        ps::sign_cmd(cmd);
        CHECK(ps::pro7_validate_diffcache_hdr_and_spans(hdr, sp, 2u, cmd, 1u, 6'201'031ULL));
        // tamper one span byte -> CRC mismatch -> rejected
        ps::Pro7DiffSpan bad[2] = {sp[0], sp[1]};
        bad[1].count = 9u;
        CHECK(!ps::pro7_validate_diffcache_hdr_and_spans(hdr, bad, 2u, cmd, 1u, 6'201'031ULL));
    }
    // decode_diffcache_rsp: exact span/token split, RTT clamp, bytes_saved.
    {
        ps::Pro7RspDesc rsp{};
        rsp.aux = (3ULL << 16) | 54ULL;
        rsp.reserved = 123456ULL;
        rsp.t_gpu_start = 1000ULL;
        rsp.t_gpu_end = 2500ULL;
        const auto r = w152b::decode_diffcache_rsp(rsp, 8u, 4096u, 0xC000u, 320u, 0xDEADBEEFu);
        CHECK(r.refreshed_spans == 3u && r.refreshed_tokens == 54u && r.bytes_patched == 123456ULL);
        CHECK(r.sidecar_rtt_ns == 1500ULL);
        CHECK(r.cmd_flags == 0xC000u && r.payload_bytes == 320u && r.crc32 == 0xDEADBEEFu && r.num_layers == 8u);
        CHECK(r.bytes_saved_vs_full == w152b::diffcache_bytes_saved_vs_full(4096u, 54u, 8u));
        rsp.t_gpu_end = 900ULL; // non-monotonic sidecar clock -> clamped to 0, never underflows
        CHECK(w152b::decode_diffcache_rsp(rsp, 8u, 4096u, 0xC000u, 320u, 0u).sidecar_rtt_ns == 0ULL);
    }
}

int main() {
    test_turbo_spin_env_parse_and_override();
    test_turbo_spin_zero_yield_fast_steps();
    test_bridge_tracker_redundant_sync_skip();
    test_w124_zero_exec_graph_entry();
    test_kernarg_flush_decision_table();
    test_op20_diffcache_client_roundtrip();
    test_pure_helper_edges();
    if (g_fail != 0) {
        std::fprintf(stderr, "Wave-152-B CPU TESTS FAILED: %d checks passed, %d FAILED.\n", g_pass, g_fail);
        return 1;
    }
    std::printf("ALL Wave-152-B CPU TESTS PASSED (%d checks).\n", g_pass);
    return 0;
}
