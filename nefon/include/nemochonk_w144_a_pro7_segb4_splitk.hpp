#pragma once

// ============================================================================
// Wave-144-A (INV-24A Part 2): `segB4` 9-segment B=4 spill-graph policy + Pro-VII
// remote split-K `M=12` online-LSE merge contract + telemetry.
//
// Blueprint: scratch/w143_invention/02_inv24a_pro7_splitk_m12_and_inv4a_blueprint.md
//   §1.1 G1  : the Pro-VII RPC is fail-closed under `cudaStreamBeginCapture` by construction
//              (nemochonk_engine.cu `w51_stream_is_capturing(stream_)` guards). UNTOUCHED.
//   §1.2(1) : `seg8m` keeps the RPC out of every graph by running it BETWEEN captured GDP
//              segments. `B=4` has no such path: `B4SpillGraphReject::Pro7WouldDispatch`
//              (w123) and `B4VramIdxStepReject::Pro7WouldDispatch` (w129a) hard-reject the
//              whole-body graph whenever Pro-VII would serve, forcing the eager body.
//   §4.1    : the `(O_rem, m_rem, l_rem)` online-LSE merge (`pro7_ipc::merge_local_remote_lse_f32`)
//              is the established contract -- INV-24A is a REWIRE, not new math.
//
// This header is the pure-C++ single source of truth for:
//   1. the 9-segment boundary state machine (8 DSA layers => 9 captured non-DSA segments,
//      the eager DSA block + Pro-VII RPC lives in the gap between consecutive segments),
//   2. the step-level fail-closed policy (`M <= kMaxDecodeM=12`, Pro-VII connected, not inside a
//      compacted V4 pass, spilled disjoint packet, remote intent present, ...),
//   3. a bounded LRU graph cache (cap <= 32, honours NEFON_SEG8M_GRAPH_CACHE_CAP, full sweep for
//      the W140-C `destroy_all_graph_caches_for_vram_heal()` healer => zero VRAM leak),
//   4. the split-K resolver + the FP64-internal online-LSE merge (bit-identical math to
//      `pro7_ipc::merge_local_remote_lse_f32`; the CPU test cross-checks both),
//   5. lock-free telemetry counters.
//
// Zero external dependencies (no HIP/CUDA runtime headers, NO <regex>).
// Pure C++20 for direct CPU ASan+UBSan unit testing and GPU translation unit inclusion.
// ============================================================================

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace hf::nemochonk::w144a {

// ---------------------------------------------------------------------------
// 0. Constants (mirror pro7_ipc_protocol.hpp; the CPU test asserts equality)
// ---------------------------------------------------------------------------
inline constexpr const char* kB4SegPro7SplitkEnv   = "NEFON_B4_SEG_PRO7_SPLITK";
inline constexpr const char* kSeg8mGraphCacheCapEnv = "NEFON_SEG8M_GRAPH_CACHE_CAP";

inline constexpr int    kSegB4DsaLayers    = 8;                      // kDsaLayers
inline constexpr int    kSegB4NumSegments  = kSegB4DsaLayers + 1;    // 9 segments around the 8 DSA layers
inline constexpr int    kSegB4MaxDecodeM   = 12;                     // kMaxDecodeM (W143-D, ABI v2)
inline constexpr int    kSegB4CacheCapMax  = 32;                     // bounded LRU cap <= 32
inline constexpr int    kSegB4QHeads       = 16;                     // kQHeads
inline constexpr int    kSegB4HeadDim      = 256;                    // kHeadDim
inline constexpr float  kSegB4ParityTol    = 1e-5f;                  // FP32 merge parity bound
inline constexpr float  kEmptyLseSentinel  = -1.7e38f;               // == pro7_ipc::kEmptyLseSentinel

// Exact wire bytes of ONE decode RPC (pro7_ipc_protocol.hpp: fp16 Q/Q_idx, fp32 W_proj, fp16 O, fp32 LSE).
[[nodiscard]] constexpr uint64_t wire_bytes_per_layer(uint32_t m) noexcept {
    // req: 8,192*M (q_attn fp16) + 1,024*M (q_idx fp16) + 16*M (w_proj fp32) = 9,232*M
    // rsp: 8,192*M (o fp16) + 64*M (lse fp32)                                 = 8,256*M
    return 17488ull * m;
}
[[nodiscard]] constexpr uint64_t wire_bytes_per_step(uint32_t m) noexcept {
    return static_cast<uint64_t>(kSegB4DsaLayers) * wire_bytes_per_layer(m);
}
// INV-24A split-K = 2 RPCs per layer (prefix [0,hot) + tail [hot,end)), still << the raw KV gather.
[[nodiscard]] constexpr uint64_t wire_bytes_splitk_per_step(uint32_t m) noexcept {
    return 2ull * wire_bytes_per_step(m);
}
static_assert(wire_bytes_per_step(12u) == 1678848ull, "W144-A: M=12 wire = 1.601 MiB/step (blueprint §2.4)");
static_assert(wire_bytes_splitk_per_step(12u) == 3357696ull, "W144-A: M=12 split-K wire = 2x 1.601 MiB");

// ---------------------------------------------------------------------------
// 1. Telemetry (lock-free; read by /api/stats). Bumped by the engine only.
// ---------------------------------------------------------------------------
inline std::atomic<uint64_t> w144a_segb4_steps{0};             // steps that ran the 9-segment executor
inline std::atomic<uint64_t> w144a_segb4_segments_replayed{0}; // captured segment graphs launched
inline std::atomic<uint64_t> w144a_segb4_pro7_rpcs{0};         // RPCs executed in a segB4 gap (never under capture)
inline std::atomic<uint64_t> w144a_segb4_fallbacks{0};         // remote-intent steps that fell back to eager/legacy
inline std::atomic<uint64_t> w144a_segb4_captures{0};          // new segment graph captures
inline std::atomic<uint64_t> w144a_segb4_evictions{0};         // bounded-cache evictions

inline void reset_telemetry() noexcept {
    w144a_segb4_steps.store(0, std::memory_order_relaxed);
    w144a_segb4_segments_replayed.store(0, std::memory_order_relaxed);
    w144a_segb4_pro7_rpcs.store(0, std::memory_order_relaxed);
    w144a_segb4_fallbacks.store(0, std::memory_order_relaxed);
    w144a_segb4_captures.store(0, std::memory_order_relaxed);
    w144a_segb4_evictions.store(0, std::memory_order_relaxed);
}

// ---------------------------------------------------------------------------
// 2. 9-segment boundary plan: pure function over the block list
// ---------------------------------------------------------------------------
struct SegB4BlockSpec {
    bool is_dsa     = false;  // NemoChonkBlockSpec: !is_gdp && dsa_ordinal >= 0
    int  dsa_ordinal = -1;    // 0..7 for DSA blocks
};

// One captured non-DSA segment. Block range [lo, hi) (hi may equal lo for an empty segment when
// two DSA layers are adjacent). `rpc_after_layer` = the DSA layer whose eager block + RPC sits
// between this segment and the next (0..7), or -1 for the last segment (index 8).
struct SegB4Segment {
    int lo = 0;
    int hi = 0;
    int rpc_after_layer = -1;
};

struct SegB4Plan {
    bool valid = false;
    int  n_segments = 0;                 // == kSegB4NumSegments (9) when valid
    int  n_blocks = 0;
    int  dsa_block[kSegB4DsaLayers] = {}; // block index of DSA layer i
    SegB4Segment seg[kSegB4NumSegments];
};

// Builds the 9-segment plan. Fail-closed (valid=false) unless the block list carries EXACTLY
// kSegB4DsaLayers DSA blocks with strictly ascending ordinals 0..7 (every DSA layer present once,
// in order). Non-DSA blocks are grouped into maximal runs between consecutive DSA blocks.
[[nodiscard]] inline SegB4Plan segb4_build_plan(const SegB4BlockSpec* blocks, int n_blocks) noexcept {
    SegB4Plan p{};
    p.n_blocks = n_blocks;
    if (!blocks || n_blocks <= 0) return p;
    int n_dsa = 0;
    for (int b = 0; b < n_blocks; ++b) {
        if (!blocks[b].is_dsa) continue;
        if (n_dsa >= kSegB4DsaLayers) return p;                       // too many DSA layers
        if (blocks[b].dsa_ordinal != n_dsa) return p;                 // ordinals must be 0..7 ascending
        p.dsa_block[n_dsa++] = b;
    }
    if (n_dsa != kSegB4DsaLayers) return p;
    int prev_end = 0;
    for (int i = 0; i < kSegB4DsaLayers; ++i) {
        p.seg[i].lo = prev_end;
        p.seg[i].hi = p.dsa_block[i];
        p.seg[i].rpc_after_layer = i;
        prev_end = p.dsa_block[i] + 1;
    }
    p.seg[kSegB4DsaLayers].lo = prev_end;
    p.seg[kSegB4DsaLayers].hi = n_blocks;
    p.seg[kSegB4DsaLayers].rpc_after_layer = -1;
    p.n_segments = kSegB4NumSegments;
    p.valid = true;
    return p;
}

// Segment index owning block `b` (a non-DSA block), or -1 when b is a DSA block / out of range /
// the plan is invalid.
[[nodiscard]] constexpr int segb4_segment_of_block(const SegB4Plan& p, int b) noexcept {
    if (!p.valid || b < 0 || b >= p.n_blocks) return -1;
    for (int i = 0; i < kSegB4NumSegments; ++i) {
        if (b >= p.seg[i].lo && b < p.seg[i].hi) return i;
    }
    return -1;  // DSA block
}

// ---------------------------------------------------------------------------
// 3. Boundary state machine: the RPC must NEVER run inside an open capture
// ---------------------------------------------------------------------------
enum class SegB4BoundaryState : uint8_t { Idle = 0, SegmentOpen, RpcGap, Done, Invalid };
enum class SegB4BoundaryEvent : uint8_t {
    BeginStep = 0, CloseSegment, OpenCapture, CloseCapture, Pro7Rpc, DsaFallback, EndStep,
};

struct SegB4Boundary {
    SegB4BoundaryState state = SegB4BoundaryState::Idle;
    int index = -1;          // open segment (SegmentOpen) or gap index (RpcGap)
    int capture_depth = 0;   // > 0 while cudaStreamBeginCapture is active
    int segments = 0;        // segments closed so far
    int rpcs = 0;            // RPCs executed inside a gap
    int fallbacks = 0;       // DSA blocks that ran locally (RPC rejected / disconnected)
};

[[nodiscard]] constexpr const char* segb4_boundary_state_name(SegB4BoundaryState s) noexcept {
    switch (s) {
        case SegB4BoundaryState::Idle:        return "idle";
        case SegB4BoundaryState::SegmentOpen: return "segment_open";
        case SegB4BoundaryState::RpcGap:      return "rpc_gap";
        case SegB4BoundaryState::Done:        return "done";
        case SegB4BoundaryState::Invalid:     return "invalid";
    }
    return "unknown";
}

// Pure transition. Any out-of-order event, a nested capture, a CloseSegment while capturing, or
// an RPC while capturing (capture_depth > 0) drives the machine to Invalid (fail-closed).
[[nodiscard]] constexpr SegB4Boundary segb4_boundary_step(SegB4Boundary b, SegB4BoundaryEvent e) noexcept {
    using S = SegB4BoundaryState;
    using E = SegB4BoundaryEvent;
    switch (b.state) {
        case S::Idle:
            if (e == E::BeginStep) return {S::SegmentOpen, 0, 0, 0, 0, 0};
            break;
        case S::SegmentOpen:
            if (e == E::OpenCapture) {
                if (b.capture_depth != 0) break;                       // nested capture
                b.capture_depth = 1;
                return b;
            }
            if (e == E::CloseCapture) {
                if (b.capture_depth != 1) break;
                b.capture_depth = 0;
                return b;
            }
            if (e == E::CloseSegment) {
                if (b.capture_depth != 0) break;                       // segment closed under capture
                ++b.segments;
                if (b.index + 1 < kSegB4NumSegments) { b.state = S::RpcGap; return b; }
                b.state = S::Done;
                return b;
            }
            break;
        case S::RpcGap:
            if (b.capture_depth != 0) break;                           // RPC under capture
            if (e == E::Pro7Rpc)    { ++b.rpcs;       b.state = S::SegmentOpen; ++b.index; return b; }
            if (e == E::DsaFallback) { ++b.fallbacks; b.state = S::SegmentOpen; ++b.index; return b; }
            break;
        case S::Done:
            if (e == E::EndStep)    { b.state = S::Idle; return b; }
            break;
        case S::Invalid:
            return b;
    }
    b.state = S::Invalid;
    return b;
}

// A completed step is valid iff it returned to Idle with all 9 segments closed and at most 8 RPCs.
[[nodiscard]] constexpr bool segb4_boundary_step_valid(const SegB4Boundary& b) noexcept {
    return b.state == SegB4BoundaryState::Idle && b.capture_depth == 0 &&
           b.segments == kSegB4NumSegments && b.rpcs + b.fallbacks <= kSegB4DsaLayers &&
           b.rpcs >= 0 && b.fallbacks >= 0;
}

// ---------------------------------------------------------------------------
// 4. Step-level fail-closed policy
// ---------------------------------------------------------------------------
enum class SegB4StepReject : uint8_t {
    None = 0,
    Disabled = 1,            // NEFON_B4_SEG_PRO7_SPLITK=0 (default)
    Pro7Disconnected = 2,    // sidecar not connected: RPC cannot run
    MOutOfRange = 3,         // M < 1 or M > kMaxDecodeM (12)
    PairCompactActive = 4,   // b4_pair_compact_.active (W143-C compacted V4 pass)
    NotSpilled = 5,          // W49A spilled host tier not active
    SlabMode = 6,            // legacy NEFON_BATCH_SLAB_MODE
    NotDisjointPkt = 7,      // packet is not per-slot disjoint
    NoRemoteIntent = 8,      // Pro VII would NOT dispatch: the W123 whole-body graph serves (no segB4 needed)
    StreamCapturing = 9,     // step evaluated inside a capture
    AuditDumper = 10,
    CpuMqaRuntime = 11,
    HsrVramOnly = 12,
    BadDsaLayerCount = 13,   // cfg_.num_dsa_layers != 8
    BadPlan = 14,            // segb4_build_plan rejected the block list
    Count = 15,
};
inline constexpr const char* kSegB4StepRejectStr[static_cast<int>(SegB4StepReject::Count)] = {
    "none", "disabled", "pro7_disconnected", "m_out_of_range", "pair_compact_active",
    "not_spilled", "slab_mode", "not_disjoint_pkt", "no_remote_intent", "stream_capturing",
    "audit_dumper", "cpu_mqa_runtime", "hsr_vram_only", "bad_dsa_layer_count", "bad_plan",
};
[[nodiscard]] inline constexpr const char* segb4_step_reject_name(SegB4StepReject r) noexcept {
    const int i = static_cast<int>(r);
    return (i >= 0 && i < static_cast<int>(SegB4StepReject::Count)) ? kSegB4StepRejectStr[i] : "out_of_range";
}

struct SegB4StepInput {
    bool opt_in = false;                  // w144a_segb4_enabled_ (NEFON_B4_SEG_PRO7_SPLITK=1)
    bool pro7_connected = false;          // pro7_ipc_connected()
    bool w123_eligible = false;           // W123 gate eligible for THIS packet (after segB4 tolerance)
    bool pro7_remote_intent = false;      // W123/w129a: Pro VII would serve this packet
    int  M = 0;                           // rows this step
    int  max_decode_m = kSegB4MaxDecodeM; // kMaxDecodeM
    bool pair_compact_active = false;     // b4_pair_compact_.active
    bool w49a_spilled_active = false;     // w49a_batch_spilled_host_active()
    bool batch_slab_mode = false;         // batch_slab_mode_
    bool pkt_slab_mode = false;           // h_batch_pkt_->slab_mode != 0
    bool stream_capturing = false;        // w51_stream_is_capturing(stream_)
    bool audit_enabled = false;           // audit_dumper_.enabled()
    bool cpu_mqa_runtime = false;         // cpu_mqa_runtime_active()
    bool hsr_vram_only_dsa_mode = false;  // hsr_vram_only_dsa_mode_
    int  num_dsa_layers = 0;              // cfg_.num_dsa_layers
    const SegB4BlockSpec* blocks = nullptr;
    int  n_blocks = 0;
    int  raw_cache_cap = 0;               // NEFON_SEG8M_GRAPH_CACHE_CAP (already seg8m-clamped)
};

struct SegB4StepPlan {
    bool eligible = false;
    SegB4StepReject reject = SegB4StepReject::Disabled;
    SegB4Plan plan{};
    int cache_cap = kSegB4CacheCapMax;
};

// segB4 caches are ALWAYS bounded (never uncapped): 0/unset => 32, >0 => min(raw, 32).
[[nodiscard]] constexpr int clamp_segb4_cache_cap(int raw) noexcept {
    return (raw <= 0) ? kSegB4CacheCapMax : (raw > kSegB4CacheCapMax ? kSegB4CacheCapMax : raw);
}
static_assert(clamp_segb4_cache_cap(0) == 32);
static_assert(clamp_segb4_cache_cap(-5) == 32);
static_assert(clamp_segb4_cache_cap(8) == 8);
static_assert(clamp_segb4_cache_cap(32) == 32);
static_assert(clamp_segb4_cache_cap(4096) == 32);

// Telemetry precedence is top-to-bottom; the first failing condition wins.
[[nodiscard]] inline SegB4StepPlan evaluate_segb4_step(const SegB4StepInput& in) noexcept {
    using R = SegB4StepReject;
    SegB4StepPlan out{};
    out.cache_cap = clamp_segb4_cache_cap(in.raw_cache_cap);
    if (!in.opt_in)                     { out.reject = R::Disabled;           return out; }
    if (!in.pro7_connected)             { out.reject = R::Pro7Disconnected;   return out; }
    if (in.M < 1 || in.M > in.max_decode_m) { out.reject = R::MOutOfRange;   return out; }
    if (in.pair_compact_active)         { out.reject = R::PairCompactActive;  return out; }
    if (!in.w49a_spilled_active)        { out.reject = R::NotSpilled;         return out; }
    if (in.batch_slab_mode)             { out.reject = R::SlabMode;           return out; }
    if (!in.pkt_slab_mode)              { out.reject = R::NotDisjointPkt;     return out; }
    // segB4 exists to keep a would-be remote step graphed: without the W123 gate the capture
    // invariants (GPU idx, mapped pointers, no CPU MQA) are unproven; without remote intent the
    // W123 whole-body graph is strictly better. Both fall back to the legacy path untouched.
    if (!in.w123_eligible || !in.pro7_remote_intent) { out.reject = R::NoRemoteIntent; return out; }
    if (in.stream_capturing)            { out.reject = R::StreamCapturing;    return out; }
    if (in.audit_enabled)               { out.reject = R::AuditDumper;        return out; }
    if (in.cpu_mqa_runtime)             { out.reject = R::CpuMqaRuntime;      return out; }
    if (in.hsr_vram_only_dsa_mode)      { out.reject = R::HsrVramOnly;        return out; }
    if (in.num_dsa_layers != kSegB4DsaLayers) { out.reject = R::BadDsaLayerCount; return out; }
    out.plan = segb4_build_plan(in.blocks, in.n_blocks);
    if (!out.plan.valid)                { out.reject = R::BadPlan;            return out; }
    out.eligible = true;
    out.reject = R::None;
    return out;
}

// Maximal capturable run [b, end) of plain blocks starting at b: stops at the first DSA block.
// The engine additionally stops at V4 pair starts (pair-aware walk) before calling this.
[[nodiscard]] constexpr int segb4_run_end(const SegB4Plan& p, int b) noexcept {
    if (!p.valid || b < 0 || b >= p.n_blocks) return b;
    const int s = segb4_segment_of_block(p, b);
    if (s < 0) return b;  // b is a DSA block: nothing to capture
    return p.seg[s].hi;
}

// ---------------------------------------------------------------------------
// 5. Bounded LRU graph cache (front = LRU, back = MRU). `Exec` is a nullable handle
//    (cudaGraphExec_t in the engine). Eviction hands the handle back to the caller, which
//    owns destruction; `sweep()` is the W140-C full-scope heal entry point.
// ---------------------------------------------------------------------------
template <typename Key, typename Exec>
class SegB4GraphCache {
public:
    explicit SegB4GraphCache(int cap = kSegB4CacheCapMax) noexcept : cap_(clamp_segb4_cache_cap(cap)) {}

    [[nodiscard]] int cap() const noexcept { return cap_; }
    [[nodiscard]] size_t size() const noexcept { return entries_.size(); }
    [[nodiscard]] uint64_t evictions() const noexcept { return evictions_; }

    // Clamp to [1, 32]. Never drops a live entry: a shrink below the current size is rounded
    // back up (call sweep() first if a smaller bound is required on a populated cache).
    void set_cap(int cap) noexcept {
        cap_ = clamp_segb4_cache_cap(cap);
        if (entries_.size() > static_cast<size_t>(cap_)) {
            cap_ = static_cast<int>(entries_.size());
        }
    }

    // LRU hit: moves the entry to the MRU tail. Returns false on miss.
    bool get(const Key& key, Exec* out) noexcept {
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].key == key) {
                if (out) *out = entries_[i].exec;
                if (i + 1 != entries_.size()) {
                    Entry e = entries_[i];
                    entries_.erase(entries_.begin() + static_cast<std::ptrdiff_t>(i));
                    entries_.push_back(e);
                }
                return true;
            }
        }
        return false;
    }

    // Inserts (key, exec) at the MRU tail. A duplicate key replaces its previous exec (handed
    // back via *evicted) so a key can never alias two live execs. At cap, the LRU entry's exec is
    // written to *evicted (if non-null) for the caller to destroy; the cache never destroys.
    void put(const Key& key, Exec exec, Exec* evicted) noexcept {
        if (evicted) *evicted = Exec{};
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].key == key) {
                if (evicted) *evicted = entries_[i].exec;
                Entry e = entries_[i];
                e.exec = exec;
                entries_.erase(entries_.begin() + static_cast<std::ptrdiff_t>(i));
                entries_.push_back(e);
                return;
            }
        }
        if (entries_.size() >= static_cast<size_t>(cap_)) {
            if (evicted) *evicted = entries_.front().exec;
            entries_.erase(entries_.begin());
            ++evictions_;
        }
        entries_.push_back(Entry{key, exec});
    }

    // Destroys and forgets EVERY cached exec (W140-C destroy_all_graph_caches_for_vram_heal()).
    template <typename Destroy>
    void sweep(Destroy destroy) noexcept {
        for (auto& e : entries_) {
            if (e.exec != Exec{}) destroy(e.exec);
            e.exec = Exec{};
        }
        entries_.clear();
    }

private:
    struct Entry {
        Key key{};
        Exec exec{};
    };
    int cap_;
    uint64_t evictions_ = 0;
    std::vector<Entry> entries_;
};

// ---------------------------------------------------------------------------
// 6. INV-24A remote split-K resolver + online-LSE merge
// ---------------------------------------------------------------------------
struct SegB4SplitK {
    bool     valid = false;
    uint32_t prefix_end = 0;    // Pro-VII serves [0, prefix_end) with a NON-causal decode RPC
    uint32_t remote_end = 0;    // ... and [prefix_end, remote_end) with the regular (causal) RPC
    uint32_t wire_bytes = 0;    // 2 RPCs x 8 layers
};

// Rows of the prefix [0, hot) visible to query row m. With the regular causal decode RPC
// (`cmd.past_len = max_pos - M`, kernel mask `tok > past_len + m`) row m would see only
// hot - M + m + 1 rows (< hot for m < M-1): WRONG for a prefix partition whose keys all precede
// every query position. The prefix RPC therefore MUST run without kPro7FlagCausal.
// Rows of the prefix [0, hot) visible to query row m (m in [0, M)). With the regular causal
// decode RPC the client sets `cmd.past_len = max_pos - M` and the gfx906 kernel masks
// `tok > past_len + m`, so row m would see only hot - M + m + 1 rows (< hot for every m < M-1):
// WRONG for a prefix partition whose keys all precede every query position. The prefix RPC
// therefore MUST run WITHOUT kPro7FlagCausal (then every row sees all `hot` rows).
[[nodiscard]] constexpr uint32_t prefix_rows_visible(uint32_t hot, uint32_t m, uint32_t M, bool causal) noexcept {
    if (!causal) return hot;
    const int64_t visible = static_cast<int64_t>(hot) - static_cast<int64_t>(M) + static_cast<int64_t>(m) + 1;
    return (visible > 0) ? static_cast<uint32_t>(visible) : 0u;
}
static_assert(prefix_rows_visible(65536u, 11u, 12u, false) == 65536u);
static_assert(prefix_rows_visible(65536u, 0u, 12u, true) == 65525u);   // 11 rows short of the prefix
static_assert(prefix_rows_visible(65536u, 11u, 12u, true) == 65536u);  // only the last row sees it all

// Valid iff the legacy decode layer would have PCIe-gathered a hot prefix (0 < hot < remote_end)
// for an in-range M. hot == 0 => legacy direct_out (no split). hot >= remote_end => degenerate.
[[nodiscard]] constexpr SegB4SplitK resolve_splitk(
    uint32_t hot_prefix_end, uint32_t remote_end, uint32_t M, bool flag,
    uint32_t max_decode_m = static_cast<uint32_t>(kSegB4MaxDecodeM)) noexcept {
    SegB4SplitK sk{};
    if (!flag || M == 0u || M > max_decode_m) return sk;
    if (hot_prefix_end == 0u || hot_prefix_end >= remote_end) return sk;
    sk.valid = true;
    sk.prefix_end = hot_prefix_end;
    sk.remote_end = remote_end;
    sk.wire_bytes = static_cast<uint32_t>(wire_bytes_splitk_per_step(M));
    return sk;
}

[[nodiscard]] inline bool segb4_is_empty_lse(float lse) noexcept {
    return (!std::isfinite(lse) && lse < 0.0f) || (lse <= kEmptyLseSentinel);
}

// Bit-identical math to pro7_ipc::merge_local_remote_lse_f32 (FP64 internal, empty partitions
// with -inf / -FLT_MAX sentinel, safe for in-place aliasing). The CPU test cross-checks both.
inline void merge_local_remote_lse_f32(
    const float* o_local,  const float* lse_local,
    const float* o_remote, const float* lse_remote,
    float* o_out, float* lse_out, size_t rows, size_t head_dim) noexcept
{
    if (!lse_local || !lse_remote || !o_out || !lse_out || rows == 0u || head_dim == 0u) return;
    const float neg_inf = -std::numeric_limits<float>::infinity();
    for (size_t r = 0; r < rows; ++r) {
        const float ll_f = lse_local[r];
        const float lr_f = lse_remote[r];
        const bool loc_empty = segb4_is_empty_lse(ll_f) || (o_local == nullptr);
        const bool rem_empty = segb4_is_empty_lse(lr_f) || (o_remote == nullptr);
        float* dst = o_out + r * head_dim;
        if (loc_empty && rem_empty) {
            std::fill_n(dst, head_dim, 0.0f);
            lse_out[r] = neg_inf;
            continue;
        }
        if (rem_empty) {
            const float* src = o_local + r * head_dim;
            if (dst != src) std::memmove(dst, src, head_dim * sizeof(float));
            lse_out[r] = ll_f;
            continue;
        }
        if (loc_empty) {
            const float* src = o_remote + r * head_dim;
            if (dst != src) std::memmove(dst, src, head_dim * sizeof(float));
            lse_out[r] = lr_f;
            continue;
        }
        const double ll = static_cast<double>(ll_f);
        const double lr = static_cast<double>(lr_f);
        const double m = (ll >= lr) ? ll : lr;
        const double wl = std::exp(ll - m);
        const double wr = std::exp(lr - m);
        const double sum_w = wl + wr;
        const double inv_w = (sum_w > 0.0) ? (1.0 / sum_w) : 0.0;
        const float* sl = o_local + r * head_dim;
        const float* sr = o_remote + r * head_dim;
        for (size_t d = 0; d < head_dim; ++d) {
            dst[d] = static_cast<float>((wl * static_cast<double>(sl[d]) + wr * static_cast<double>(sr[d])) * inv_w);
        }
        lse_out[r] = static_cast<float>(m + std::log(sum_w));
    }
}

}  // namespace hf::nemochonk::w144a
