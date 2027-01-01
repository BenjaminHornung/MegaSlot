#pragma once

// ============================================================================
// Wave-117 Track C: XTX/host-side 432K Pro VII decode-round phase profiler
//
// Pure C++20 header (no HIP/CUDA). It is shared by nemochonk_engine.cu,
// nemochonk_http_server.cpp and the CPU ASan+UBSan test
// test_w117_c_432k_xtx_turbo_cpu.cpp.
//
// NEFON_PRO7_XTX_PHASE_TIMING=0 is the default. When it is off, each
// instrumentation point costs a single relaxed load of `enabled` and never
// reads the clock. When it is on, each phase keeps total ns, call count and
// max ns in relaxed atomics, so /api/stats can read them from another thread
// without taking a lock.
//
// Phases (host wall time on the engine thread):
//   stage_d2h    wait for Pre-Pro7 graph + Q/IdxQ/W D2H (event or stream sync),
//                or the eager memcpy+sync inside pro7_try_attend_and_merge_decode_layer.
//                Wave-120 B audit [C] of the 1,038 us live average (424 calls): in the
//                segmented path this is ONE cudaEventSynchronize(ev_pro7_q_ready_) on a
//                cudaEventDisableTiming event recorded right after the Pre-Pro7 graph and
//                the pinned/in-graph D2H. The in-order stream makes it drain the previous DSA
//                layer's Post graph + the Pre-Pro7 graph (MoE pre-dispatch, DSA QKV/Idx GEMMs,
//                KV/IdxK stores): an unavoidable XTX compute wait (the host cannot issue the
//                Pro VII RPC before Q is resident), not an unpinned copy and not a redundant
//                sync (Mid-MoE is already enqueued before the wait).
//   stage_sync_wait  (W120 B) the blocking sync itself: XTX compute drain
//   stage_copy       (W120 B) explicit pinned D2H enqueue cost (0 calls when staged in-graph);
//                with NEFON_PRO7_STAGE_D2H_OPT=1 in explicit-copy mode it is the GPU D2H
//                completion window between ev_pro7_pre_done_ and ev_pro7_q_ready_ instead
//   join_upload  pro7_join_upload() inside the decode layer
//   append_rpc   synchronous (non-pipelined) AppendKvChunk RPCs
//   decode_rpc   DsaDecodeStep / ROLM-r2 / pipelined Append+Decode pair RPC
//   graph_launch host enqueue cost of Pre/Mid/Post-Pro7 segmented graph launches
//   tail_commit  host enqueue cost of the post-trunk tail graph (in-graph commit/Step-0)
// Counters:
//   seg_hits     DSA layers served by the segmented Pre/Mid/Post-Pro7 graph path
//   eager_layers DSA layers of a pro7_remote() step that ran the eager run_block_multi path
//   pipelined    decode layers that used the pipelined Append+Decode pair
//   sync_appends decode layers that fell back to a serialized AppendKvChunk RPC
//   direct_out   decode layers whose O/LSE were unpacked straight into the caller's buffer
// ============================================================================

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>

namespace hf {
namespace nemochonk {
namespace w117c {

enum class XtxPhase : int {
    StageD2h = 0,
    JoinUpload,
    AppendRpc,
    DecodeRpc,
    GraphLaunch,
    TailCommit,
    // Wave-120 B: honest split of stage_d2h (both appended AFTER the original six so the
    // /api/stats ordinals of every existing phase are unchanged). stage_d2h remains the
    // backward-compatible total. See the audit block below for what each one measures.
    StageSyncWait,
    StageCopy,
    kCount
};

inline constexpr int kNumXtxPhases = static_cast<int>(XtxPhase::kCount);

inline constexpr const char* xtx_phase_name(XtxPhase p) noexcept {
    switch (p) {
        case XtxPhase::StageD2h:    return "stage_d2h";
        case XtxPhase::JoinUpload:  return "join_upload";
        case XtxPhase::AppendRpc:   return "append_rpc";
        case XtxPhase::DecodeRpc:   return "decode_rpc";
        case XtxPhase::GraphLaunch: return "graph_launch";
        case XtxPhase::TailCommit:  return "tail_commit";
        case XtxPhase::StageSyncWait: return "stage_sync_wait"; // Wave-120 B
        case XtxPhase::StageCopy:    return "stage_copy";       // Wave-120 B
        default:                    return "unknown";
    }
}

enum class XtxCounter : int {
    SegHits = 0,
    EagerLayers,
    Pipelined,
    SyncAppends,
    DirectOut,
    kCount
};

inline constexpr int kNumXtxCounters = static_cast<int>(XtxCounter::kCount);

struct XtxPhaseStat {
    uint64_t total_ns = 0;
    uint64_t calls    = 0;
    uint64_t max_ns   = 0;
    constexpr double total_us() const noexcept { return static_cast<double>(total_ns) / 1000.0; }
    constexpr double avg_us() const noexcept {
        return calls ? (static_cast<double>(total_ns) / 1000.0) / static_cast<double>(calls) : 0.0;
    }
    constexpr double max_us() const noexcept { return static_cast<double>(max_ns) / 1000.0; }
};

struct XtxPhaseSnapshot {
    bool enabled = false;
    std::array<XtxPhaseStat, kNumXtxPhases> phase{};
    std::array<uint64_t, kNumXtxCounters> counter{};
    const XtxPhaseStat& at(XtxPhase p) const noexcept { return phase[static_cast<size_t>(p)]; }
    uint64_t count(XtxCounter c) const noexcept { return counter[static_cast<size_t>(c)]; }
};

class XtxPhaseTimer {
public:
    void configure(bool enabled) noexcept {
        reset();
        enabled_.store(enabled, std::memory_order_relaxed);
    }
    bool enabled() const noexcept { return enabled_.load(std::memory_order_relaxed); }

    void reset() noexcept {
        for (auto& p : phase_) {
            p.total_ns.store(0, std::memory_order_relaxed);
            p.calls.store(0, std::memory_order_relaxed);
            p.max_ns.store(0, std::memory_order_relaxed);
        }
        for (auto& c : counter_) c.store(0, std::memory_order_relaxed);
    }

    void record_ns(XtxPhase p, uint64_t ns) noexcept {
        const int i = static_cast<int>(p);
        if (i < 0 || i >= kNumXtxPhases || !enabled()) return;
        auto& s = phase_[static_cast<size_t>(i)];
        s.total_ns.fetch_add(ns, std::memory_order_relaxed);
        s.calls.fetch_add(1, std::memory_order_relaxed);
        uint64_t prev = s.max_ns.load(std::memory_order_relaxed);
        while (ns > prev && !s.max_ns.compare_exchange_weak(prev, ns, std::memory_order_relaxed)) {
        }
    }

    void bump(XtxCounter c, uint64_t n = 1) noexcept {
        const int i = static_cast<int>(c);
        if (i < 0 || i >= kNumXtxCounters || !enabled()) return;
        counter_[static_cast<size_t>(i)].fetch_add(n, std::memory_order_relaxed);
    }

    XtxPhaseSnapshot snapshot() const noexcept {
        XtxPhaseSnapshot s{};
        s.enabled = enabled();
        for (int i = 0; i < kNumXtxPhases; ++i) {
            const auto& p = phase_[static_cast<size_t>(i)];
            s.phase[static_cast<size_t>(i)] = XtxPhaseStat{
                p.total_ns.load(std::memory_order_relaxed),
                p.calls.load(std::memory_order_relaxed),
                p.max_ns.load(std::memory_order_relaxed)};
        }
        for (int i = 0; i < kNumXtxCounters; ++i) {
            s.counter[static_cast<size_t>(i)] = counter_[static_cast<size_t>(i)].load(std::memory_order_relaxed);
        }
        return s;
    }

private:
    struct AtomicStat {
        std::atomic<uint64_t> total_ns{0};
        std::atomic<uint64_t> calls{0};
        std::atomic<uint64_t> max_ns{0};
    };
    std::atomic<bool> enabled_{false};
    std::array<AtomicStat, kNumXtxPhases> phase_{};
    std::array<std::atomic<uint64_t>, kNumXtxCounters> counter_{};
};

// RAII scope: reads the clock only when the timer is enabled at construction.
class ScopedXtxPhase {
public:
    ScopedXtxPhase(XtxPhaseTimer& t, XtxPhase p) noexcept
        : t_(t), p_(p), on_(t.enabled()) {
        if (on_) t0_ = std::chrono::steady_clock::now();
    }
    ~ScopedXtxPhase() { stop(); }
    void stop() noexcept {
        if (!on_) return;
        on_ = false;
        const auto dt = std::chrono::steady_clock::now() - t0_;
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(dt).count();
        t_.record_ns(p_, ns > 0 ? static_cast<uint64_t>(ns) : 0u);
    }
    ScopedXtxPhase(const ScopedXtxPhase&) = delete;
    ScopedXtxPhase& operator=(const ScopedXtxPhase&) = delete;

private:
    XtxPhaseTimer& t_;
    XtxPhase p_;
    bool on_;
    std::chrono::steady_clock::time_point t0_{};
};

// ---------------------------------------------------------------------------
// Decode-layer routing helpers (they mirror the engine predicates exactly so
// the CPU test can pin the branch taken at 432K)
// ---------------------------------------------------------------------------

// Mirrors nemochonk_engine.cu pro7_try_attend_and_merge_decode_layer():
//   need_append_now            = !dsa_read_only && remote_end > synced
//   can_pipeline_append_query  = pipeline_flag && need_append_now && !use_rolm_r2 && hot_prefix_end < remote_end
enum class Pro7AppendRoute : int { None = 0, Pipelined, SyncThenDecode };

struct Pro7AppendRouteInput {
    bool     pipeline_flag  = true;   // NEFON_PRO7_PIPELINE_APPEND_QUERY (engine default 1)
    bool     dsa_read_only  = false;
    bool     use_rolm_r2    = false;
    uint32_t synced         = 0;
    uint32_t remote_end     = 0;
    int      hot_prefix_end = 0;
};

inline constexpr Pro7AppendRoute classify_pro7_append_route(const Pro7AppendRouteInput& in) noexcept {
    const bool need_append_now = !in.dsa_read_only && (in.remote_end > in.synced);
    if (!need_append_now) return Pro7AppendRoute::None;
    const bool can_pipe = in.pipeline_flag && !in.use_rolm_r2 &&
                          (static_cast<int64_t>(in.hot_prefix_end) < static_cast<int64_t>(in.remote_end));
    return can_pipe ? Pro7AppendRoute::Pipelined : Pro7AppendRoute::SyncThenDecode;
}

// W117-C zero-copy O/LSE: with no hot-prefix merge, the remote result is the final
// result. The RPC can unpack fp16->f32 straight into the caller's buffer, which
// saves an M*16*256*4 B (64 KiB at M=4) plus M*16*4 B copy per DSA layer.
// Callers only read out_o/out_lse when the call returns true (verified at all 5 call
// sites), so partial writes on failure stay invisible. The kill switch is
// NEFON_PRO7_DIRECT_OUT=0.
inline constexpr bool pro7_direct_out_ok(bool flag, int hot_prefix_end,
                                         const void* out_o, const void* out_lse) noexcept {
    return flag && hot_prefix_end == 0 && out_o != nullptr && out_lse != nullptr;
}

// Classifies how a DSA block of a pro7_remote() decode/verify step executed.
enum class Pro7DsaLayerPath : int { NotRemote = 0, SegmentedGraph, Eager };

inline constexpr Pro7DsaLayerPath classify_pro7_dsa_layer_path(
    bool pro7_remote_step, bool is_gdp, bool has_batch_pkt, int M, int max_decode_m,
    bool seg_graph_served) noexcept {
    if (!pro7_remote_step || is_gdp || has_batch_pkt || M < 1 || M > max_decode_m) {
        return Pro7DsaLayerPath::NotRemote;
    }
    return seg_graph_served ? Pro7DsaLayerPath::SegmentedGraph : Pro7DsaLayerPath::Eager;
}

// Amdahl bound: end-to-end tok/s after Pro VII per-layer savings, given a measured
// baseline. It supports the report's [H] claim that 546->399 us/layer cannot by
// itself lift 114-123 tok/s to 150-180 tok/s.
inline constexpr double amdahl_tok_s(double base_tok_s, double tokens_per_round,
                                     double saved_us_per_round) noexcept {
    if (base_tok_s <= 0.0 || tokens_per_round <= 0.0) return 0.0;
    const double round_us = tokens_per_round * 1e6 / base_tok_s;
    const double new_round_us = round_us - saved_us_per_round;
    return new_round_us > 0.0 ? tokens_per_round * 1e6 / new_round_us : 0.0;
}

} // namespace w117c
} // namespace nemochonk
} // namespace hf
