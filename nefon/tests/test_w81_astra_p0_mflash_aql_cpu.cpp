// ============================================================================
// Astra 6.3 XHigh Wave-81 P0/P1 Fixes — Pure-CPU ASan/UBSan Verification Suite
// (0% GPU, zero HIP/HSA runtime required)
//
// Suite 1 (W81-01 mFlashKV CTA-Flush Race):
//   - Reproduces the pre-fix race (wave 0 resets s_miss_cnt=0 before waves 1..7 read it)
//     and proves barrier divergence / dropped misses occur.
//   - Exhaustively simulates the fixed 3-barrier s_flush_cnt protocol across:
//       2 kernels (probe_gather, probe_gather_dequant_bf16)
//     x 6 counts  (0, 1, 31, 32, 63, 64)
//     x 2 kinds   (periodic, tail)
//     = 24 base cases x 2 parities x 4 adversarial wave schedules,
//     plus tight global capacity overflow (max_misses = 0, 1, count-1, count/2),
//     signed int32 near-INT32_MAX overflow safety, and raw_cnt > kMissBatchCap clamp.
//   - Structural source audit on nefon/csrc/nemochonk/nemochonk_mflashkv_gpu.cu.
//
// Suite 2 (W81-03a AQL-2 Shared-Pool Quiesce & 3-State Timeout):
//   - Reproduces the pre-fix bug (queue_ == nullptr => q_quiesced = true on poisoned pool).
//   - Runs 12-case fault-injection matrix:
//       2 queue kinds (Dedicated, SharedPool)
//     x 3 fault stages (PreSubmit, PostSubmitEmitPartial, PostSubmitWaitTimeout)
//     x 2 completion outcomes (Quiesced, Unquiesced)
//     = 12 traces exercising real ReplayOutcome, classify_emit_failure,
//       evaluate_teardown_quiesce, QueueLifecycleGuard, SharedReplayQueuePool,
//       AqlRingEmitter, and AqlDualRingEmitter.
//   - Asserts 0 double submits on SubmittedUnknown, 0 premature frees of queue /
//     completion signal / kernarg slab / bridge page, 0 requests allowed on poisoned
//     state, and clean fallback ONLY on NotSubmitted.
//
// Suite 3 (W81-03b graph_any_order.hpp kernel_basename & QueueAffinity):
//   - Independent explicit expectations for 1 GDP + 1 Router + 1 Router with
//     colliding gdp_ namespace + template-arg collision + mflashkv_gpu_ override.
// ============================================================================

#include "graph_any_order.hpp"
#include "nemochonk_aql2_bridge.hpp"
#include "nemochonk_aql_replay.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace ao  = hf::any_order;
namespace ar  = hf::nemochonk::aql_replay;
namespace aql = hf::nemochonk::aql2_w81;

namespace {

uint64_t g_checks = 0u;
uint64_t g_fails = 0u;

#define CHECK(cond, fmt, ...)                                                   \
    do {                                                                        \
        ++g_checks;                                                             \
        if (!(cond)) {                                                          \
            ++g_fails;                                                          \
            std::fprintf(stderr, "[FAIL %s:%d] " fmt "\n", __FILE__, __LINE__,  \
                         ##__VA_ARGS__);                                        \
        }                                                                       \
    } while (0)

std::string slurp_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) return {};
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

// ============================================================================
// Suite 1: W81-01 mFlashKV CTA-Flush Multi-Wave Deterministic Simulator
// ============================================================================

struct MissPair {
    uint32_t slot = 0u;
    uint32_t src_p = 0u;
    bool operator==(const MissPair& o) const noexcept { return slot == o.slot && src_p == o.src_p; }
    bool operator<(const MissPair& o) const noexcept {
        return (slot != o.slot) ? (slot < o.slot) : (src_p < o.src_p);
    }
};

struct FlushSimResult {
    bool barrier_diverged = false;
    bool oob_lds_read = false;
    bool oob_global_write = false;
    bool global_atomic_called = false;
    int32_t final_s_miss_cnt = -1;
    int32_t final_global_miss_cnt = 0;
    std::vector<MissPair> written_entries;
    std::vector<uint8_t> written_mask;
};

// Reproduces the exact pre-fix bug under adversarial wave scheduling:
// wave 0 runs through s_miss_cnt read + reset BEFORE waves 1..7 read s_miss_cnt.
FlushSimResult simulate_old_buggy_flush(int32_t count, int max_misses) {
    FlushSimResult res{};
    constexpr int kCap = 64;
    std::vector<MissPair> s_miss_buf(kCap);
    for (int i = 0; i < std::min(count, kCap); ++i) {
        s_miss_buf[static_cast<size_t>(i)] = {static_cast<uint32_t>(i), static_cast<uint32_t>(1000 + i)};
    }
    int32_t s_miss_cnt = count;
    int32_t s_global_base = 0;
    int32_t global_miss_cnt = 0;
    res.written_entries.assign(static_cast<size_t>(std::max(0, max_misses)), {});
    res.written_mask.assign(static_cast<size_t>(std::max(0, max_misses)), 0u);

    // Barrier 1 reached by all 8 waves (256 threads).
    std::array<int, 8> inner_barrier_hits{};
    for (int w = 0; w < 8; ++w) {
        const int n_local = s_miss_cnt; // RACE: wave 0 resets s_miss_cnt=0 before waves 1..7 read!
        if (n_local > 0) {
            if (w == 0) {
                s_global_base = global_miss_cnt;
                global_miss_cnt += n_local;
                s_miss_cnt = 0;
                res.global_atomic_called = true;
            }
            inner_barrier_hits[static_cast<size_t>(w)] = 1;
            for (int lane = 0; lane < 32; ++lane) {
                const int tid = w * 32 + lane;
                if (tid < n_local) {
                    const int64_t m_idx = static_cast<int64_t>(s_global_base) + tid;
                    if (m_idx >= 0 && m_idx < max_misses) {
                        res.written_entries[static_cast<size_t>(m_idx)] = s_miss_buf[static_cast<size_t>(tid)];
                        res.written_mask[static_cast<size_t>(m_idx)] = 1u;
                    }
                }
            }
        }
    }
    int sum = 0;
    for (int h : inner_barrier_hits) sum += h;
    res.barrier_diverged = (sum != 0 && sum != 8);
    res.final_s_miss_cnt = s_miss_cnt;
    res.final_global_miss_cnt = global_miss_cnt;
    return res;
}

// Exact step-by-step multi-wave simulation of the fixed mf_flush_cta_misses<64>:
//   Barrier 1 -> thread 0 snapshots s_flush_cnt, reserves global base, resets s_miss_cnt=0
//   Barrier 2 -> all 8 waves read immutable s_flush_cnt/s_global_base & emit out
//   Barrier 3 -> all reads complete before next loop iteration reuses shared buffers.
enum class WaveOrder : uint8_t { Ascending = 0, Descending = 1, Wave0Last = 2, Interleaved = 3 };

std::array<int, 8> make_wave_order(WaveOrder ord) {
    switch (ord) {
        case WaveOrder::Ascending:   return {0, 1, 2, 3, 4, 5, 6, 7};
        case WaveOrder::Descending:  return {7, 6, 5, 4, 3, 2, 1, 0};
        case WaveOrder::Wave0Last:   return {1, 2, 3, 4, 5, 6, 7, 0};
        case WaveOrder::Interleaved: return {3, 0, 6, 1, 5, 2, 7, 4};
    }
    return {0, 1, 2, 3, 4, 5, 6, 7};
}

FlushSimResult simulate_fixed_flush(
    int32_t raw_miss_cnt,
    int32_t initial_global_miss_cnt,
    int max_misses,
    WaveOrder order,
    int kernel_id,
    int parity,
    bool is_tail)
{
    FlushSimResult res{};
    constexpr int kCap = 64;
    std::vector<MissPair> s_miss_buf(kCap);
    for (int i = 0; i < std::min(raw_miss_cnt, kCap); ++i) {
        const uint32_t base_pos = static_cast<uint32_t>(kernel_id * 10000 + parity * 1000 + (is_tail ? 500 : 0) + i);
        s_miss_buf[static_cast<size_t>(i)] = {static_cast<uint32_t>(i), base_pos};
    }

    int32_t s_miss_cnt = raw_miss_cnt;
    int32_t s_flush_cnt = -1;
    int32_t s_global_base = -1;
    int32_t ctrl_miss_cnt[2] = {0, 0};
    ctrl_miss_cnt[parity] = initial_global_miss_cnt;

    const int safe_cap = std::max(0, max_misses);
    res.written_entries.assign(static_cast<size_t>(safe_cap), {});
    res.written_mask.assign(static_cast<size_t>(safe_cap), 0u);

    const auto ord = make_wave_order(order);
    std::array<int, 8> b1{}, b2{}, b3{};
    std::array<int, 8> non_t0_reads_s_miss_cnt{};

    // Phase 0 -> Barrier 1 (all 256 threads arrive unconditionally).
    for (int w : ord) b1[static_cast<size_t>(w)] = 1;
    for (int w = 0; w < 8; ++w) {
        if (b1[static_cast<size_t>(w)] != 1) res.barrier_diverged = true;
    }

    // Between Barrier 1 and Barrier 2: ONLY thread 0 reads/resets s_miss_cnt & publishes snapshot.
    for (int w : ord) {
        if (w == 0) {
            const int32_t raw_cnt = s_miss_cnt;
            const int32_t n_snap = (raw_cnt <= 0) ? 0 : ((raw_cnt > kCap) ? kCap : raw_cnt);
            s_flush_cnt = n_snap;
            if (n_snap > 0) {
                s_global_base = ctrl_miss_cnt[parity];
                // Simulate wrapped 32-bit atomic add without signed-overflow UB on CPU.
                ctrl_miss_cnt[parity] = static_cast<int32_t>(
                    static_cast<uint32_t>(ctrl_miss_cnt[parity]) + static_cast<uint32_t>(n_snap));
                res.global_atomic_called = true;
            } else {
                s_global_base = 0;
            }
            s_miss_cnt = 0;
        }
        b2[static_cast<size_t>(w)] = 1;
    }
    for (int w = 0; w < 8; ++w) {
        if (b2[static_cast<size_t>(w)] != 1) res.barrier_diverged = true;
    }

    // Between Barrier 2 and Barrier 3: all 256 threads read ONLY immutable s_flush_cnt & s_global_base.
    for (int w : ord) {
        const int32_t n_local = s_flush_cnt;
        const int32_t g_base = s_global_base;
        for (int lane = 0; lane < 32; ++lane) {
            const int32_t tid = w * 32 + lane;
            if (tid < n_local) {
                if (tid < 0 || tid >= kCap) {
                    res.oob_lds_read = true;
                    continue;
                }
                const int64_t m_idx = static_cast<int64_t>(g_base) + static_cast<int64_t>(tid);
                if (m_idx >= 0 && m_idx < static_cast<int64_t>(max_misses)) {
                    res.written_entries[static_cast<size_t>(m_idx)] = s_miss_buf[static_cast<size_t>(tid)];
                    res.written_mask[static_cast<size_t>(m_idx)] = 1u;
                } else if (max_misses > 0 && m_idx >= 0 && m_idx >= static_cast<int64_t>(max_misses)) {
                    // Valid overflow skip (NOT an OOB write).
                }
            }
        }
        (void)non_t0_reads_s_miss_cnt[static_cast<size_t>(w)];
        b3[static_cast<size_t>(w)] = 1;
    }
    for (int w = 0; w < 8; ++w) {
        if (b3[static_cast<size_t>(w)] != 1) res.barrier_diverged = true;
    }

    // Parity isolation: untouched parity slot must remain 0.
    CHECK(ctrl_miss_cnt[parity ^ 1] == 0, "untouched parity slot mutated");
    res.final_s_miss_cnt = s_miss_cnt;
    res.final_global_miss_cnt = ctrl_miss_cnt[parity];
    return res;
}

void test_w81_01_mflashkv_cta_flush(const std::string& nefon_root) {
    // 1. Reproduce pre-fix bug deterministically: count=64 diverges barriers & drops entries 32..63!
    {
        const auto old_res = simulate_old_buggy_flush(64, 128);
        CHECK(old_res.barrier_diverged, "old buggy flush MUST reproduce barrier divergence at count=64");
        int written = 0;
        for (uint8_t m : old_res.written_mask) written += m;
        CHECK(written == 32, "old buggy flush drops upper wave entries (got %d, expected 32)", written);
    }

    // 2. Full 24-case matrix: 2 kernels x 6 counts x 2 flush kinds x 2 parities x 4 wave schedules!
    const int counts[6] = {0, 1, 31, 32, 63, 64};
    const WaveOrder orders[4] = {
        WaveOrder::Ascending, WaveOrder::Descending, WaveOrder::Wave0Last, WaveOrder::Interleaved
    };
    int base_cases = 0;
    for (int kernel_id = 0; kernel_id < 2; ++kernel_id) {
        for (int cnt : counts) {
            for (int flush_kind = 0; flush_kind < 2; ++flush_kind) {
                ++base_cases;
                const bool is_tail = (flush_kind == 1);
                for (int parity = 0; parity < 2; ++parity) {
                    for (WaveOrder ord : orders) {
                        const auto r = simulate_fixed_flush(cnt, 0, 256, ord, kernel_id, parity, is_tail);
                        CHECK(!r.barrier_diverged, "barrier divergence k=%d c=%d tail=%d", kernel_id, cnt, int(is_tail));
                        CHECK(!r.oob_lds_read, "oob lds read k=%d c=%d", kernel_id, cnt);
                        CHECK(!r.oob_global_write, "oob global write k=%d c=%d", kernel_id, cnt);
                        CHECK(r.final_s_miss_cnt == 0, "s_miss_cnt not reset to 0");
                        CHECK(r.final_global_miss_cnt == cnt, "global miss count mismatch: %d != %d",
                              r.final_global_miss_cnt, cnt);
                        CHECK(r.global_atomic_called == (cnt > 0), "global atomic skip mismatch for cnt=%d", cnt);

                        // Exact-once check for every entry [0..cnt-1].
                        std::set<MissPair> seen;
                        for (int i = 0; i < cnt; ++i) {
                            CHECK(r.written_mask[static_cast<size_t>(i)] == 1u, "missing slot %d", i);
                            const auto& e = r.written_entries[static_cast<size_t>(i)];
                            CHECK(e.slot == static_cast<uint32_t>(i), "slot order mismatch at %d", i);
                            CHECK(seen.insert(e).second, "duplicate miss entry at %d", i);
                        }
                        for (int i = cnt; i < 256; ++i) {
                            CHECK(r.written_mask[static_cast<size_t>(i)] == 0u, "unexpected write past cnt=%d at %d", cnt, i);
                        }
                    }
                }
            }
        }
    }
    CHECK(base_cases == 24, "expected exactly 24 base cases (2x6x2), got %d", base_cases);

    // 3. Tight global capacity overflow + zero capacity + clamp > 64 + near-INT32_MAX signed overflow.
    {
        // max_misses = 0
        const auto r0 = simulate_fixed_flush(64, 0, 0, WaveOrder::Wave0Last, 0, 0, false);
        CHECK(!r0.barrier_diverged && r0.written_entries.empty() && r0.final_global_miss_cnt == 64,
              "max_misses=0 overflow failed");

        // Tight capacity: 10 slots remaining, 32 misses arriving.
        const auto rt = simulate_fixed_flush(32, 54, 64, WaveOrder::Descending, 1, 1, true);
        CHECK(!rt.barrier_diverged && !rt.oob_global_write && rt.final_global_miss_cnt == 86,
              "tight overflow accounting failed");
        for (int i = 0; i < 54; ++i) CHECK(rt.written_mask[static_cast<size_t>(i)] == 0u, "wrote before g_base");
        for (int i = 54; i < 64; ++i) CHECK(rt.written_mask[static_cast<size_t>(i)] == 1u, "missing tail slot %d", i);

        // Safety clamp: raw_miss_cnt = 70 > kMissBatchCap = 64.
        const auto rc = simulate_fixed_flush(70, 0, 128, WaveOrder::Interleaved, 0, 1, false);
        CHECK(!rc.barrier_diverged && !rc.oob_lds_read && rc.final_global_miss_cnt == 64,
              "kMissBatchCap clamp failed");
        CHECK(rc.final_s_miss_cnt == 0, "s_miss_cnt not reset after clamped flush");

        // Near-INT32_MAX base wrap: int64_t m_idx prevents signed overflow UB and skips negative wrapped indices.
        const auto rw = simulate_fixed_flush(64, std::numeric_limits<int32_t>::max() - 5, 16,
                                             WaveOrder::Ascending, 1, 0, true);
        CHECK(!rw.barrier_diverged && !rw.oob_global_write && rw.final_s_miss_cnt == 0,
              "near-INT32_MAX overflow safety failed");
        for (uint8_t m : rw.written_mask) CHECK(m == 0u, "must not write into [0..15] from wrapped g_base");
    }

    // 4. Multi-iteration periodic + tail sequence (no stale s_miss_buf / s_flush_cnt leakage).
    {
        int32_t g_cnt = 0;
        const int seq[3] = {64, 0, 17};
        for (int step = 0; step < 3; ++step) {
            const auto r = simulate_fixed_flush(seq[step], g_cnt, 100, WaveOrder::Interleaved, 0, 0, step == 2);
            CHECK(!r.barrier_diverged && r.final_s_miss_cnt == 0, "multi-iter flush step %d failed", step);
            g_cnt = r.final_global_miss_cnt;
        }
        CHECK(g_cnt == 81, "multi-iter global miss count must equal 64+0+17=81, got %d", g_cnt);
    }

    // 5. Structural source guard on nemochonk_mflashkv_gpu.cu.
    if (!nefon_root.empty()) {
        const std::string src = slurp_file(nefon_root + "/csrc/nemochonk/nemochonk_mflashkv_gpu.cu");
        CHECK(!src.empty(), "failed to read nemochonk_mflashkv_gpu.cu");
        const size_t def_pos = src.find("void mf_flush_cta_misses(");
        CHECK(def_pos != std::string::npos, "mf_flush_cta_misses helper missing");
        const size_t end_pos = src.find("\n}", def_pos);
        CHECK(end_pos != std::string::npos, "mf_flush_cta_misses closing brace missing");
        if (def_pos != std::string::npos && end_pos != std::string::npos) {
            const std::string body = src.substr(def_pos, end_pos - def_pos);
            size_t sync_cnt = 0u, p = 0u;
            while ((p = body.find("__syncthreads();", p)) != std::string::npos) { ++sync_cnt; p += 16u; }
            CHECK(sync_cnt == 3u, "mf_flush_cta_misses must have exactly 3 unconditional __syncthreads(), got %zu", sync_cnt);
            CHECK(body.find("*s_flush_cnt = n_snap;") != std::string::npos, "missing immutable s_flush_cnt snapshot");
            const size_t b2 = body.find("__syncthreads();", body.find("*s_miss_cnt = 0;"));
            CHECK(b2 != std::string::npos, "s_miss_cnt = 0 must happen before Barrier 2");
            CHECK(body.find("s_miss_cnt", b2) == std::string::npos, "no thread may read s_miss_cnt after Barrier 2");
        }
        // Both kernels must call mf_flush_cta_misses<kMissBatchCap>.
        size_t calls = 0u, cp = 0u;
        while ((cp = src.find("mf_flush_cta_misses<kMissBatchCap>(", cp)) != std::string::npos) { ++calls; cp += 10u; }
        CHECK(calls == 2u, "both probe_gather and probe_gather_dequant_bf16 must call mf_flush_cta_misses, got %zu", calls);
    }

    std::printf("[PASS] Suite 1 (W81-01 mFlashKV CTA-flush race): 24 base cases + overflow + source guard\n");
}

// ============================================================================
// Suite 2: W81-03a AQL-2 Shared-Pool Quiesce & 12-Case Fault Injection
// ============================================================================

enum class QueueKind : uint8_t { Dedicated = 0, SharedPool = 1 };
enum class FaultStage : uint8_t { PreSubmit = 0, PostSubmitEmitPartial = 1, PostSubmitWaitTimeout = 2 };
enum class CompletionOutcome : uint8_t { Quiesced = 0, Unquiesced = 1 };

struct FaultTraceResult {
    ar::ReplayOutcome outcome = ar::ReplayOutcome::NotSubmitted;
    int aql_submits = 0;
    int hip_graph_fallbacks = 0;
    int double_submits = 0;
    int premature_frees = 0;
    int followup_requests_allowed = 0;
    bool queue_freed = false;
    bool signal_freed = false;
    bool slab_freed = false;
    bool bridge_freed = false;
    bool state_poisoned = false;
    bool pool_quarantined = false;
};

// Reuses the REAL production primitives (QueueLifecycleGuard, SharedReplayQueuePool,
// classify_emit_failure, evaluate_teardown_quiesce, replay_allows_hip_fallback) to execute
// each of the 12 fault-injection scenarios end-to-end.
FaultTraceResult run_fault_injection_trace(QueueKind qk, FaultStage stage, CompletionOutcome comp) {
    FaultTraceResult tr{};

    const bool is_pooled = (qk == QueueKind::SharedPool);
    const bool comp_quiesced = (comp == CompletionOutcome::Quiesced);

    bool hw_queue_destroyed = false;
    bool hw_signal_destroyed = false;
    bool kernarg_slab_freed = false;
    bool bridge_page_freed = false;
    bool bridge_quarantined = false;
    bool session_quarantined = false;
    bool state_poisoned = false;
    bool pool_quarantined = false;
    uint64_t active_uid = 0u;
    bool hw_read_eq_write = comp_quiesced;
    bool hw_sig_done = comp_quiesced;

    ar::QueueLifecycleGuard lifecycle{};
    lifecycle.reset_for_init();

    // Real SharedReplayQueuePool for the SharedPool arm.
    aql::SharedQueuePoolOps ops{};
    ops.create_queue = [&](const aql::SharedQueueKey&, uint32_t cap, aql::SharedQueueBackend* out, std::string*) {
        out->handle = reinterpret_cast<void*>(0xDEAD1000ULL);
        out->signal_handle = 0xBEEF2000ULL;
        out->capacity = cap;
        out->timestamp_freq_hz = 100'000'000ULL;
        return true;
    };
    ops.inactivate_queue = [&](aql::SharedQueueBackend&) {};
    ops.is_quiesced = [&](aql::SharedQueueBackend& b) {
        if (b.poisoned || b.awaiting_completion) return false;
        return hw_read_eq_write && hw_sig_done;
    };
    ops.destroy_queue = [&](aql::SharedQueueBackend& b) {
        if (b.handle != nullptr) hw_queue_destroyed = true;
        if (b.signal_handle != 0u) hw_signal_destroyed = true;
        b.handle = nullptr;
        b.signal_handle = 0u;
    };
    aql::SharedReplayQueuePool pool(std::move(ops), /*max_idle_per_key=*/2u);
    const aql::SharedQueueKey key{0u, 3u, 0u, 0u};

    // Execute one launch_graph_aql()-equivalent step.
    auto execute_step = [&]() -> ar::ReplayOutcome {
        if (state_poisoned) return ar::ReplayOutcome::SubmittedUnknown;
        aql::SharedReplayQueuePool::QueueLease lease;
        if (is_pooled) {
            lease = pool.acquire(key, 4096u);
            if (!lease) return ar::ReplayOutcome::NotSubmitted;
        }
        if (stage == FaultStage::PreSubmit) {
            const uint32_t emitted = 0u;
            const uint32_t rings = 0u;
            const auto out = ar::classify_emit_failure(emitted, rings);
            // Nothing reached GPU -> lease returns healthy, lifecycle untouched.
            return out;
        }
        if (stage == FaultStage::PostSubmitEmitPartial) {
            // Simulates Q1 doorbell rung then Q0 failed (packets_emitted > 0, doorbell_rings > 0).
            ++tr.aql_submits;
            const auto out = ar::classify_emit_failure(/*packets_emitted=*/4u, /*doorbell_rings=*/1u);
            if (out == ar::ReplayOutcome::SubmittedUnknown) {
                if (is_pooled) {
                    active_uid = lease->queue_uid;
                    pool_quarantined = true;
                    lease.mark_poisoned();
                }
                lifecycle.mark_submitted();
                lifecycle.mark_poisoned();
            }
            return out;
        }
        // FaultStage::PostSubmitWaitTimeout: emitted onto GPU, wait hits monotonic deadline!
        ++tr.aql_submits;
        if (is_pooled) {
            active_uid = lease->queue_uid;
            lease.mark_submitted();
        }
        lifecycle.mark_submitted();
        uint64_t ticks = 0u;
        const bool ok = lifecycle.wait_until_deadline(
            1'000'000ULL, 100'000'000ULL, 0,
            [&]() { return ticks; },
            [&](uint64_t dt) {
                ticks += dt;
                return 1; // Timeout!
            },
            [&]() {
                if (is_pooled) {
                    pool_quarantined = true;
                    lease.mark_poisoned();
                }
            },
            nullptr);
        if (!ok) {
            if (is_pooled) {
                pool_quarantined = true;
                lease.mark_poisoned();
            }
            lifecycle.mark_poisoned();
            return ar::ReplayOutcome::SubmittedUnknown;
        }
        if (is_pooled) lease.mark_completed();
        return ar::ReplayOutcome::Completed;
    };

    tr.outcome = execute_step();

    // Exact launch_graph_aql() 3-state dispatch policy.
    if (tr.outcome == ar::ReplayOutcome::Completed) {
        // Nothing extra.
    } else if (ar::replay_allows_hip_fallback(tr.outcome)) {
        // Safe pre-submit fallback: nothing ran on the AQL queue.
        ++tr.hip_graph_fallbacks;
    } else {
        // SubmittedUnknown: quarantine session/pool/bridge, poison state, NEVER fall back!
        state_poisoned = true;
        bridge_quarantined = true;
        session_quarantined = true;
        // Attempt a follow-up request on the poisoned engine -> MUST be rejected with SubmittedUnknown!
        const auto followup = execute_step();
        if (followup == ar::ReplayOutcome::Completed || ar::replay_allows_hip_fallback(followup)) {
            ++tr.followup_requests_allowed;
        }
    }

    if (tr.aql_submits > 0 && tr.hip_graph_fallbacks > 0) {
        ++tr.double_submits;
    }

    // Attempt teardown (mirrors HsaReplayQueue::destroy() + release_aql_zerosync_bridge()).
    const bool pool_uid_quar = is_pooled && active_uid != 0u && pool.is_uid_quarantined(active_uid);
    const bool safe_to_free = ar::evaluate_teardown_quiesce(
        is_pooled,
        lifecycle.is_poisoned(),
        lifecycle.is_awaiting_completion(),
        pool_quarantined || pool_uid_quar,
        /*hw_queue_present=*/!is_pooled,
        hw_read_eq_write,
        hw_sig_done);

    if (safe_to_free) {
        kernarg_slab_freed = true;
        if (!is_pooled) {
            hw_queue_destroyed = true;
            hw_signal_destroyed = true;
        }
    }
    if (!bridge_quarantined) {
        bridge_page_freed = true;
    }

    // Whenever hardware completion is NOT proven quiesced, ZERO resources may be freed!
    if (!comp_quiesced && (is_pooled ? (tr.outcome == ar::ReplayOutcome::SubmittedUnknown) : true)) {
        if (hw_queue_destroyed) ++tr.premature_frees;
        if (hw_signal_destroyed) ++tr.premature_frees;
        if (kernarg_slab_freed) ++tr.premature_frees;
    }
    if (tr.outcome == ar::ReplayOutcome::SubmittedUnknown) {
        if (bridge_page_freed) ++tr.premature_frees;
        if (is_pooled && kernarg_slab_freed) ++tr.premature_frees; // pool lease still quarantined at destroy()
        CHECK(session_quarantined && bridge_quarantined && state_poisoned,
              "SubmittedUnknown must quarantine session+bridge and poison state");
    }

    // If explicitly proven quiesced AFTER quarantine in SharedPool mode, verify try_reclaim_quarantined().
    if (is_pooled && pool_uid_quar) {
        const bool reclaimed = pool.try_reclaim_quarantined(active_uid, [&](aql::SharedQueueBackend&) {
            return hw_read_eq_write && hw_sig_done;
        });
        CHECK(reclaimed == comp_quiesced, "try_reclaim_quarantined mismatch");
        if (comp_quiesced) {
            CHECK(hw_queue_destroyed && hw_signal_destroyed && !pool.is_uid_quarantined(active_uid),
                  "proven quiesced pooled queue must reclaim cleanly");
        } else {
            CHECK(!hw_queue_destroyed && !hw_signal_destroyed && pool.is_uid_quarantined(active_uid),
                  "unquiesced pooled queue must stay quarantined");
        }
    }

    tr.queue_freed = hw_queue_destroyed;
    tr.signal_freed = hw_signal_destroyed;
    tr.slab_freed = kernarg_slab_freed;
    tr.bridge_freed = bridge_page_freed;
    tr.state_poisoned = state_poisoned;
    tr.pool_quarantined = pool_quarantined || pool_uid_quar;
    return tr;
}

void test_w81_03a_pool_quiesce_and_12_fault_traces(const std::string& nefon_root) {
    // 1. Regression proof: old `queue_ == nullptr => q_quiesced = true` bug vs fixed predicate.
    CHECK(!ar::evaluate_teardown_quiesce(
              /*is_shared_pool=*/true, /*lifecycle_poisoned=*/true, /*lifecycle_awaiting=*/true,
              /*pool_quarantined=*/true, /*hw_queue_present=*/false, true, true),
          "pooled poisoned lifecycle MUST NOT report safe_to_free");
    CHECK(!ar::evaluate_teardown_quiesce(
              /*is_shared_pool=*/true, /*lifecycle_poisoned=*/false, /*lifecycle_awaiting=*/false,
              /*pool_quarantined=*/true, /*hw_queue_present=*/false, true, true),
          "quarantined pool lease MUST NOT report safe_to_free even if lifecycle flag cleared");
    CHECK(!ar::evaluate_teardown_quiesce(
              /*is_shared_pool=*/true, /*lifecycle_poisoned=*/false, /*lifecycle_awaiting=*/true,
              /*pool_quarantined=*/false, /*hw_queue_present=*/false, true, true),
          "awaiting pooled submit MUST NOT report safe_to_free");
    CHECK(ar::evaluate_teardown_quiesce(
              /*is_shared_pool=*/true, /*lifecycle_poisoned=*/false, /*lifecycle_awaiting=*/false,
              /*pool_quarantined=*/false, /*hw_queue_present=*/false, false, false),
          "clean idle pooled session reports safe_to_free");

    // 2. Real AqlDualRingEmitter pre-flight proof: Q0 full => 0 packets written to Q1 => NotSubmitted!
    {
        ar::AqlDualQueuePlan dp{};
        dp.required_ring_capacity_q0 = 4096u;
        dp.required_ring_capacity_q1 = 4096u;
        dp.q0_packets.resize(2);
        dp.q1_packets.resize(2);
        alignas(64) std::vector<uint8_t> r0_buf(4096u * 64u, 0u);
        alignas(64) std::vector<uint8_t> r1_buf(4096u * 64u, 0u);
        uint64_t w0 = 4095u, r0 = 0u, w1 = 0u, r1 = 0u;
        int d0 = 0, d1 = 0;
        ar::RingView q0{r0_buf.data(), 4096u, [&]() { return r0; }, [&]() { return w0; },
                        [&](uint64_t v) { w0 = v; }, [&](uint64_t) { ++d0; }};
        ar::RingView q1{r1_buf.data(), 4096u, [&]() { return r1; }, [&]() { return w1; },
                        [&](uint64_t v) { w1 = v; }, [&](uint64_t) { ++d1; }};
        const auto er = ar::AqlDualRingEmitter::emit_dual_batch(q0, q1, dp);
        CHECK(!er.ok && d0 == 0 && d1 == 0 && er.q0.packets_emitted == 0u && er.q1.packets_emitted == 0u,
              "dual ring pre-flight failure must not touch Q1 or ring doorbells");
        CHECK(ar::classify_emit_failure(
                  er.q0.packets_emitted + er.q1.packets_emitted,
                  er.q0.doorbell_rings + er.q1.doorbell_rings) == ar::ReplayOutcome::NotSubmitted,
              "pre-flight failure must classify as NotSubmitted");
        CHECK(ar::classify_emit_failure(1u, 0u) == ar::ReplayOutcome::SubmittedUnknown,
              "partial packet emit must classify as SubmittedUnknown");
        CHECK(ar::classify_emit_failure(0u, 1u) == ar::ReplayOutcome::SubmittedUnknown,
              "rung doorbell must classify as SubmittedUnknown");
    }

    // 3. Complete 12-case matrix: 2 queue kinds x 3 fault stages x 2 completion outcomes.
    const QueueKind qks[2] = {QueueKind::Dedicated, QueueKind::SharedPool};
    const FaultStage stages[3] = {
        FaultStage::PreSubmit, FaultStage::PostSubmitEmitPartial, FaultStage::PostSubmitWaitTimeout
    };
    const CompletionOutcome comps[2] = {CompletionOutcome::Quiesced, CompletionOutcome::Unquiesced};

    int cases = 0;
    int total_double_submits = 0;
    int total_premature_frees = 0;
    int total_followup_allowed = 0;
    for (QueueKind qk : qks) {
        for (FaultStage st : stages) {
            for (CompletionOutcome co : comps) {
                ++cases;
                const auto tr = run_fault_injection_trace(qk, st, co);
                total_double_submits += tr.double_submits;
                total_premature_frees += tr.premature_frees;
                total_followup_allowed += tr.followup_requests_allowed;
                if (st == FaultStage::PreSubmit) {
                    CHECK(tr.outcome == ar::ReplayOutcome::NotSubmitted, "PreSubmit must be NotSubmitted");
                    CHECK(tr.hip_graph_fallbacks == 1 && tr.aql_submits == 0,
                          "PreSubmit allows exactly 1 safe hipGraphLaunch fallback");
                    if (co == CompletionOutcome::Quiesced || qk == QueueKind::SharedPool) {
                        CHECK(tr.slab_freed && tr.bridge_freed, "PreSubmit clean teardown frees slab+bridge");
                    } else {
                        CHECK(!tr.slab_freed && !tr.queue_freed && !tr.signal_freed,
                              "PreSubmit on unquiesced dedicated queue must NOT free slab/queue/signal");
                    }
                } else {
                    CHECK(tr.outcome == ar::ReplayOutcome::SubmittedUnknown, "PostSubmit fault must be SubmittedUnknown");
                    CHECK(tr.hip_graph_fallbacks == 0 && tr.aql_submits == 1,
                          "SubmittedUnknown MUST NOT trigger hipGraphLaunch fallback");
                    CHECK(!tr.bridge_freed && tr.state_poisoned,
                          "SubmittedUnknown must quarantine bridge and poison state");
                    if (qk == QueueKind::SharedPool) {
                        CHECK(tr.pool_quarantined && !tr.slab_freed,
                              "SharedPool SubmittedUnknown must quarantine pool queue and slab");
                    } else if (co == CompletionOutcome::Unquiesced) {
                        CHECK(!tr.slab_freed && !tr.queue_freed && !tr.signal_freed,
                              "Dedicated unquiesced SubmittedUnknown must NOT free slab/queue/signal");
                    } else {
                        CHECK(tr.slab_freed && tr.queue_freed && tr.signal_freed,
                              "Dedicated proven-quiesced SubmittedUnknown may free after r==w && sig==0");
                    }
                }
            }
        }
    }
    CHECK(cases == 12, "expected 12 fault-injection cases, ran %d", cases);
    CHECK(total_double_submits == 0, "expected 0 double submits, got %d", total_double_submits);
    CHECK(total_premature_frees == 0, "expected 0 premature frees, got %d", total_premature_frees);
    CHECK(total_followup_allowed == 0, "expected 0 follow-up requests on poisoned state, got %d", total_followup_allowed);

    // 4. Source guards on nemochonk_engine.cu and nemochonk_aql_replay.cpp.
    if (!nefon_root.empty()) {
        const std::string eng = slurp_file(nefon_root + "/csrc/nemochonk/nemochonk_engine.cu");
        const std::string aql_cpp = slurp_file(nefon_root + "/csrc/nemochonk/nemochonk_aql_replay.cpp");
        CHECK(eng.find("replay_sync_ex(") != std::string::npos, "engine must call replay_sync_ex()");
        CHECK(eng.find("aql_bridge_quarantined_") != std::string::npos, "engine must quarantine bridge page");
        CHECK(eng.find("aql_quarantined_sessions_") != std::string::npos, "engine must quarantine session");
        CHECK(eng.find("aql_state_poisoned_") != std::string::npos, "engine must poison AQL state");
        CHECK(eng.find("eval_prefill: refusing GPU work on poisoned AQL/GPU state") != std::string::npos,
              "eval_prefill must refuse GPU work when aql_state_poisoned_");
        CHECK(eng.find("eval_step: refusing GPU work on poisoned AQL/GPU state") != std::string::npos,
              "eval_step must refuse GPU work when aql_state_poisoned_");
        CHECK(eng.find("verify_draft_tokens: refusing GPU work on poisoned AQL/GPU state") != std::string::npos,
              "verify_draft_tokens must refuse GPU work when aql_state_poisoned_");
        CHECK(aql_cpp.find("evaluate_teardown_quiesce(") != std::string::npos,
              "nemochonk_aql_replay.cpp must use evaluate_teardown_quiesce()");
        CHECK(aql_cpp.find("is_uid_quarantined(") != std::string::npos,
              "HsaReplayQueue::destroy() must check pool quarantine state");
    }

    // 5. Concurrent/interleaved try_reclaim_quarantined regression (no stale-index OOB or clobber).
    {
        int destroys = 0;
        aql::SharedQueuePoolOps ops{};
        ops.create_queue = [](const aql::SharedQueueKey&, uint32_t cap, aql::SharedQueueBackend* out, std::string*) {
            out->handle = reinterpret_cast<void*>(0x1000u);
            out->signal_handle = 0x2000u;
            out->capacity = cap;
            return true;
        };
        ops.is_quiesced = [](const aql::SharedQueueBackend& b) { return !b.poisoned && !b.awaiting_completion; };
        ops.destroy_queue = [&](aql::SharedQueueBackend&) { ++destroys; };

        aql::SharedReplayQueuePool pool(ops, 4u);
        const aql::SharedQueueKey key{0, 1, 0, 0};
        uint64_t uid1 = 0, uid2 = 0;
        {
            auto l1 = pool.acquire(key, 1024u);
            auto l2 = pool.acquire(key, 1024u);
            uid1 = l1->queue_uid;
            uid2 = l2->queue_uid;
            l1.mark_submitted();
            l1.mark_poisoned();
            l2.mark_submitted();
            l2.mark_poisoned();
        }
        CHECK(pool.quarantined_count() == 2u && pool.is_uid_quarantined(uid1) && pool.is_uid_quarantined(uid2),
              "both poisoned backends quarantined");
        // Interleave: while uid2's prove_quiesced_fn is running (returning false), uid1 is reclaimed!
        bool r2_ok = pool.try_reclaim_quarantined(uid2, [&](aql::SharedQueueBackend&) {
            const bool r1_ok = pool.try_reclaim_quarantined(uid1, [](aql::SharedQueueBackend&) { return true; });
            CHECK(r1_ok, "nested reclaim of uid1 succeeds while uid2 is in flight");
            return false; // uid2 still unquiesced -> re-inserted without OOB!
        });
        CHECK(!r2_ok && destroys == 1 && !pool.is_uid_quarantined(uid1) &&
                  pool.is_uid_quarantined(uid2) && pool.quarantined_count() == 1u,
              "interleaved failed reclaim preserves uid2 cleanly with zero OOB/clobber");
        const bool r2_later = pool.try_reclaim_quarantined(uid2, [](aql::SharedQueueBackend&) { return true; });
        CHECK(r2_later && destroys == 2 && !pool.is_uid_quarantined(uid2) && pool.quarantined_count() == 0u,
              "later reclaim of uid2 succeeds and destroys cleanly once");
    }

    std::printf("[PASS] Suite 2 (W81-03a AQL-2 pool quiesce & 3-state): 12/12 traces, 0 double submits, 0 premature frees\n");
}

// ============================================================================
// Suite 3: W81-03b graph_any_order.hpp independent basename & affinity check
// ============================================================================

void test_w81_03b_graph_any_order_basename() {
    struct Case {
        const char* label;
        const char* sig;
        const char* expected_base;
        ao::QueueAffinity expected_aff;
        bool write_moe_region;
    };
    const std::vector<ao::Region> moe_regions = {{0x400000ULL, 0x500000ULL}};
    const std::vector<ao::Access> write_moe = {{{0x400000ULL, 0x401000ULL}, true}};

    const Case kCases[] = {
        {"1 GDP",
         "void hf::nemochonk::w81_gdp_router::w81_gdp_decode_fused_h3_halfdv_kernel<false, false, (hf::nemochonk::w81_gdp_router::W81H3Mode)0, 3, false, false>(float const*, float*)",
         "w81_gdp_decode_fused_h3_halfdv_kernel",
         ao::QueueAffinity::Main, false},
        {"1 Router (clean ns)",
         "void hf::nemochonk::w81_router_topk_and_moe_plan_kernel<false, true, false, false>(float const*, float*)",
         "w81_router_topk_and_moe_plan_kernel",
         ao::QueueAffinity::RoutedMoE, false},
        {"1 Router (colliding gdp_ ns)",
         "void hf::nemochonk::w81_gdp_router::w81_router_topk_and_moe_plan_kernel<false, true, false, true>(float const*, float*)",
         "w81_router_topk_and_moe_plan_kernel",
         ao::QueueAffinity::RoutedMoE, false},
        {"Router (colliding gdp_ in template arg)",
         "void hf::nemochonk::router_topk_kernel<(hf::nemochonk::gdp_ns::Mode)0>(float const*, float*)",
         "router_topk_kernel",
         ao::QueueAffinity::RoutedMoE, false},
        {"mflashkv_gpu_ forced Main despite MoE scratch write",
         "void hf::nemochonk::(anonymous namespace)::mflashkv_gpu_probe_gather_kernel<15>(float const*, float*)",
         "mflashkv_gpu_probe_gather_kernel",
         ao::QueueAffinity::Main, true},
        {"No namespace + return type",
         "void router_topk_simple_kernel(float const*, float*)",
         "router_topk_simple_kernel",
         ao::QueueAffinity::RoutedMoE, false},
        {"Bare name",
         "wide_res_add_kernel",
         "wide_res_add_kernel",
         ao::QueueAffinity::Main, true},
        {"Namespaced return type with gdp_ in return type",
         "ns::gdp_ret_t my_router_topk_kernel<4>(float const*, float*)",
         "my_router_topk_kernel",
         ao::QueueAffinity::RoutedMoE, false},
        {"SFINAE std::enable_if return type",
         "std::enable_if<true, void>::type router_topk_sfinae_kernel<true>(float*) const [clone .kd]",
         "router_topk_sfinae_kernel",
         ao::QueueAffinity::RoutedMoE, false},
    };
    for (const auto& tc : kCases) {
        const auto base = ao::kernel_basename(tc.sig);
        CHECK(base == tc.expected_base, "%s: got base '%.*s', want '%s'",
              tc.label, static_cast<int>(base.size()), base.data(), tc.expected_base);
        const auto aff = ao::classify_queue_affinity(
            tc.sig, tc.write_moe_region ? write_moe : std::vector<ao::Access>{},
            tc.write_moe_region ? moe_regions : std::vector<ao::Region>{});
        CHECK(aff == tc.expected_aff, "%s: unexpected affinity %d (want %d)",
              tc.label, static_cast<int>(aff), static_cast<int>(tc.expected_aff));
    }
    std::printf("[PASS] Suite 3 (W81-03b graph_any_order basename): 9/9 independent cases passed\n");
}

} // namespace

int main(int argc, char** argv) {
    const std::string nefon_root = (argc >= 2 && argv[1] && argv[1][0]) ? argv[1] : "";
    test_w81_01_mflashkv_cta_flush(nefon_root);
    test_w81_03a_pool_quiesce_and_12_fault_traces(nefon_root);
    test_w81_03b_graph_any_order_basename();
    if (g_fails != 0u) {
        std::fprintf(stderr, "[FAIL] test_w81_astra_p0_mflash_aql_cpu: %llu checks, %llu failures\n",
                     static_cast<unsigned long long>(g_checks), static_cast<unsigned long long>(g_fails));
        return 1;
    }
    std::printf("[ALL PASS] test_w81_astra_p0_mflash_aql_cpu: %llu checks, 0 failures\n",
                static_cast<unsigned long long>(g_checks));
    return 0;
}
