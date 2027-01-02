// Wave-144-A (INV-24A Part 2): CPU-only verification of the segB4 9-segment B=4 spill-graph
// policy, the Pro7WouldDispatch tolerance (W123 / W129A) gated on seg_pro7_splitk, the bounded
// LRU graph cache, and the Pro-VII remote split-K M=12 online-LSE (O_rem, m_rem, l_rem) merge.
// 0% GPU. ASan+UBSan, -UNDEBUG, -Wall -Wextra -Werror -Wpedantic.
//
//   [T1] settings_registry: names unique, NEFON_B4_SEG_PRO7_SPLITK Bool / default "0".
//   [T2] constants mirror pro7_ipc_protocol.hpp (kMaxDecodeM=12, ABI v2, 1.601 MiB/step wire).
//   [T3] 9-segment plan over the Core v7.5-S topology + fail-closed topologies.
//   [T4] boundary state machine: the RPC can NEVER run inside an open capture.
//   [T5] step policy: fail-closed on M > 12 / pro7_disconnected / b4_pair_compact_.active / ...
//   [T6] W123 B4SpillGraphReject::Pro7WouldDispatch tolerated ONLY when seg_pro7_splitk=true.
//   [T7] W129A B4VramIdxStepReject::Pro7WouldDispatch likewise.
//   [T8] bounded LRU cache: cap <= 32, eviction order, duplicate replace, W140-C full sweep.
//   [T9] online-LSE merge: FP32 parity <= 1e-5 over [-80,+80], empty partitions, M=1..12, and
//        bit-for-bit vs pro7_ipc::merge_local_remote_lse_f32; split-K resolver + causal proof.
//   [T10] telemetry counters.

#include "nemochonk_pro7_ipc_client.hpp"      // pro7_ipc::merge_local_remote_lse_f32 (reference), protocol constants
#include "nemochonk_w123_b4_spill_graphs.hpp"
#include "nemochonk_w129_a_vram_idx_mtp_tau.hpp"
#include "nemochonk_w144_a_pro7_segb4_splitk.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <set>
#include <string_view>
#include <vector>

namespace ps = hf::pro7_sidecar;
namespace w = hf::nemochonk::w144a;
namespace w123 = hf::nemochonk::w123;
namespace w129a = hf::nemochonk::w129a;
using S = w::SegB4BoundaryState;
using E = w::SegB4BoundaryEvent;

static int g_pass = 0;
static int g_fail = 0;
static void check(bool cond, const char* expr, int line) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL [line %d]: %s\n", line, expr);
    }
}
#define CHECK(expr) check((expr), #expr, __LINE__)

// Deterministic 64-bit LCG (xorshift64*), so every run is reproducible.
static uint64_t g_rng = 0x9E3779B97F4A7C15ull;
static uint64_t rnd() {
    uint64_t x = g_rng;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    g_rng = x;
    return x * 0x2545F4914F6CDD1Dull;
}
static double rnd_uniform(double lo, double hi) {
    return lo + (hi - lo) * (static_cast<double>(rnd() >> 11) / 9007199254740992.0);
}

// ---- [T1] ---------------------------------------------------------------------------------------
void test_settings_registry() {
    std::set<std::string_view> names;
    bool saw = false, saw_cap = false;
    for (const auto& spec : hf::settings::registry()) {
        CHECK(names.insert(std::string_view(spec.name)).second);
        if (std::string_view(spec.name) == w::kB4SegPro7SplitkEnv) {
            saw = true;
            CHECK(spec.type == hf::settings::Type::Bool);
            CHECK(std::string_view(spec.default_value) == "0");
            CHECK(!spec.reserved);
            CHECK(std::strstr(spec.doc, "Pro7WouldDispatch") != nullptr);
            CHECK(std::strstr(spec.doc, "M > 12") != nullptr);
            CHECK(std::strstr(spec.doc, "NEFON_SEG8M_GRAPH_CACHE_CAP") != nullptr);
        }
        if (std::string_view(spec.name) == w::kSeg8mGraphCacheCapEnv) saw_cap = true;
    }
    CHECK(saw);
    CHECK(saw_cap);
    std::printf("[T1] settings_registry: %zu unique settings, NEFON_B4_SEG_PRO7_SPLITK Bool/\"0\"\n", names.size());
}

// ---- [T2] ---------------------------------------------------------------------------------------
void test_constants() {
    CHECK(w::kSegB4DsaLayers == 8);
    CHECK(w::kSegB4NumSegments == 9);
    CHECK(w::kSegB4MaxDecodeM == 12);
    CHECK(w::kSegB4CacheCapMax == 32);
    CHECK(w::kSegB4MaxDecodeM == static_cast<int>(ps::kMaxDecodeM));           // W143-D M=12
    CHECK(ps::kShmAbiVer == 2u);                                                // W143-D ABI v2
    CHECK(w::kSegB4DsaLayers == static_cast<int>(ps::kDsaLayers));
    CHECK(w::kSegB4QHeads == static_cast<int>(ps::kQHeads));
    CHECK(w::kSegB4HeadDim == static_cast<int>(ps::kHeadDim));
    CHECK(w::kEmptyLseSentinel == hf::nemochonk::pro7_ipc::kEmptyLseSentinel);
    CHECK(ps::decode_req_bytes(12u) == 110784ull);                              // 31,616 B <= 32,768 B LDS budget (W143-D)
    CHECK(ps::decode_rsp_bytes(12u) == 99072ull);
    for (uint32_t m = 1; m <= 12u; ++m) {
        CHECK(w::wire_bytes_per_layer(m) == ps::wire_bytes_per_layer(m));
        CHECK(w::wire_bytes_per_step(m) == ps::wire_bytes_per_step(m));
    }
    CHECK(w::wire_bytes_per_step(12u) == 1678848ull);                           // 1.601 MiB/step
    CHECK(w::wire_bytes_splitk_per_step(12u) == 2ull * 1678848ull);
    // ... versus the raw PCIe KV gather the blueprint replaces: 120-240 MiB per step at 64K-128K hot prefix.
    const uint64_t gather_64k = 65536ull * 240ull * 8ull;
    CHECK(gather_64k == 125829120ull);
    CHECK(w::wire_bytes_splitk_per_step(12u) * 30ull < gather_64k);            // > 30x fewer bytes
    std::printf("[T2] constants: kMaxDecodeM=12, ABI v2, M=12 wire 1,678,848 B/step, split-K 3,357,696 B\n");
}

// ---- [T3] ---------------------------------------------------------------------------------------
// Core v7.5-S / seg8m non-V4 GDP segment starts {0,4,8,13,18,23,28,33,37} => DSA blocks at
// 4, 8, 13, 18, 23, 28, 33, 37 (32 GDP + 8 DSA = 40 blocks).
static std::vector<w::SegB4BlockSpec> core_topology() {
    static const int dsa_at[8] = {4, 8, 13, 18, 23, 28, 33, 37};
    std::vector<w::SegB4BlockSpec> b(40);
    int n_dsa = 0;
    for (int i = 0; i < 40; ++i) {
        b[static_cast<size_t>(i)].is_dsa = (n_dsa < 8 && dsa_at[n_dsa] == i);
        b[static_cast<size_t>(i)].dsa_ordinal = b[static_cast<size_t>(i)].is_dsa ? n_dsa : -1;
        if (b[static_cast<size_t>(i)].is_dsa) ++n_dsa;
    }
    return b;
}

void test_plan() {
    const auto blocks = core_topology();
    const w::SegB4Plan p = w::segb4_build_plan(blocks.data(), static_cast<int>(blocks.size()));
    CHECK(p.valid);
    CHECK(p.n_segments == 9);
    CHECK(p.n_blocks == 40);
    static const int lo[9] = {0, 5, 9, 14, 19, 24, 29, 34, 38};
    static const int hi[9] = {4, 8, 13, 18, 23, 28, 33, 37, 40};
    for (int i = 0; i < 9; ++i) {
        CHECK(p.seg[i].lo == lo[i]);
        CHECK(p.seg[i].hi == hi[i]);
        CHECK(p.seg[i].rpc_after_layer == (i < 8 ? i : -1));
        if (i < 8) CHECK(p.dsa_block[i] == hi[i]);  // the DSA block closing segment i (segment 8 has none)
    }
    CHECK(p.dsa_block[7] == 37);
    int covered = 0;
    for (int b = 0; b < 40; ++b) {
        const int s = w::segb4_segment_of_block(p, b);
        if (blocks[static_cast<size_t>(b)].is_dsa) {
            CHECK(s == -1);
            CHECK(w::segb4_run_end(p, b) == b);  // a DSA block captures nothing
        } else {
            CHECK(s >= 0 && s < 9);
            CHECK(b >= p.seg[s].lo && b < p.seg[s].hi);
            CHECK(w::segb4_run_end(p, b) == p.seg[s].hi);
            ++covered;
        }
    }
    CHECK(covered == 32);  // every GDP block belongs to exactly one segment
    // Whole-plan replay: segment i's run end is the DSA block, then the DSA block itself is a boundary.
    for (int s = 0; s < 9; ++s) {
        int b = p.seg[s].lo;
        if (b < p.seg[s].hi) CHECK(w::segb4_run_end(p, b) == p.seg[s].hi);
    }
    CHECK(w::segb4_segment_of_block(p, -1) == -1);
    CHECK(w::segb4_segment_of_block(p, 40) == -1);

    // Adjacent DSA layers => an EMPTY segment (lo == hi) is legal (nothing to capture there).
    {
        std::vector<w::SegB4BlockSpec> b(10);
        for (int i = 0; i < 8; ++i) { b[static_cast<size_t>(i)].is_dsa = true; b[static_cast<size_t>(i)].dsa_ordinal = i; }
        const auto q = w::segb4_build_plan(b.data(), 10);
        CHECK(q.valid && q.n_segments == 9);
        for (int i = 0; i < 8; ++i) CHECK(q.seg[i].lo == q.seg[i].hi);  // 8 empty segments (incl. [dsa7+1, dsa7) = [7,7))
        CHECK(q.seg[7].lo == 7 && q.seg[7].hi == 7);
        CHECK(q.seg[8].lo == 8 && q.seg[8].hi == 10);                  // only the tail segment is non-empty
        CHECK(w::segb4_run_end(q, 8) == 10);
        CHECK(w::segb4_run_end(q, 9) == 10);
    }

    // Fail-closed topologies.
    auto reject = [&](std::vector<w::SegB4BlockSpec> b, const char* why) {
        const auto q = w::segb4_build_plan(b.data(), static_cast<int>(b.size()));
        CHECK(!q.valid); CHECK(q.n_segments == 0); std::printf("      plan rejected (%s)\n", why);
    };
    {
        auto b = core_topology(); b[4].is_dsa = false; b[4].dsa_ordinal = -1; reject(b, "7 DSA layers");
    }
    {
        auto b = core_topology(); b[39].is_dsa = true; b[39].dsa_ordinal = 8; reject(b, "9 DSA layers");
    }
    {
        auto b = core_topology(); std::swap(b[4].dsa_ordinal, b[8].dsa_ordinal); reject(b, "non-ascending ordinals");
    }
    {
        auto b = core_topology(); b[8].dsa_ordinal = 0; reject(b, "duplicate ordinal");
    }
    { reject({}, "null / empty"); }
    {
        const auto q = w::segb4_build_plan(nullptr, 40);
        CHECK(!q.valid);
    }
    { std::vector<w::SegB4BlockSpec> b(40, w::SegB4BlockSpec{}); reject(b, "no DSA layer"); }
    std::printf("[T3] plan: 9 segments {0-4,5-8,9-13,14-18,19-23,24-28,29-33,34-37,38-40}, 6 fail-closed topologies\n");
}

// ---- [T4] ---------------------------------------------------------------------------------------
static S step(w::SegB4Boundary& b, E e) { b = w::segb4_boundary_step(b, e); return b.state; }

void test_boundary_machine() {
    // Canonical 9-segment step: per segment i in 0..7: [0..3 captures], close, RPC; segment 8: captures, close.
    {
        w::SegB4Boundary b{};
        CHECK(b.state == S::Idle);
        CHECK(step(b, E::BeginStep) == S::SegmentOpen && b.index == 0);
        for (int i = 0; i < 8; ++i) {
            for (int c = 0; c <= i % 4; ++c) { CHECK(step(b, E::OpenCapture) == S::SegmentOpen && b.capture_depth == 1);
                                               CHECK(step(b, E::CloseCapture) == S::SegmentOpen && b.capture_depth == 0); }
            CHECK(step(b, E::CloseSegment) == S::RpcGap && b.index == i && b.segments == i + 1);
            CHECK(step(b, E::Pro7Rpc) == S::SegmentOpen && b.index == i + 1 && b.rpcs == i + 1);
        }
        for (int c = 0; c < 2; ++c) { CHECK(step(b, E::OpenCapture) == S::SegmentOpen); CHECK(step(b, E::CloseCapture) == S::SegmentOpen); }
        CHECK(step(b, E::CloseSegment) == S::Done && b.segments == 9);
        CHECK(step(b, E::EndStep) == S::Idle);
        CHECK(w::segb4_boundary_step_valid(b));
        CHECK(b.rpcs == 8 && b.fallbacks == 0);
    }
    // THE invariant: an RPC while a capture is open => Invalid (fail-closed).
    // THE invariant: an RPC while a capture is open => Invalid (fail-closed), by direct construction.
    {
        w::SegB4Boundary gap{}; step(gap, E::BeginStep); step(gap, E::CloseSegment);
        CHECK(gap.state == S::RpcGap && gap.capture_depth == 0);
        w::SegB4Boundary under = gap; under.capture_depth = 1;        // a capture is (illegally) still open
        CHECK(step(under, E::Pro7Rpc) == S::Invalid);                  // RPC under capture
        CHECK(step(under, E::DsaFallback) == S::Invalid);
        CHECK(step(gap, E::OpenCapture) == S::Invalid);                // a capture can never open inside the gap
        CHECK(step(gap, E::CloseSegment) == S::Invalid);               // nor close a segment twice
        // Closing a segment while capturing (the realistic protocol slip) poisons the step for good.
        w::SegB4Boundary c{}; step(c, E::BeginStep); step(c, E::OpenCapture);
        CHECK(step(c, E::CloseSegment) == S::Invalid);
        CHECK(step(c, E::CloseCapture) == S::Invalid);
        CHECK(step(c, E::Pro7Rpc) == S::Invalid);
        CHECK(!w::segb4_boundary_step_valid(c));
    }
    {
        w::SegB4Boundary b{}; step(b, E::BeginStep); step(b, E::OpenCapture); step(b, E::OpenCapture);
        CHECK(b.state == S::Invalid);                               // nested capture
    }
    {
        w::SegB4Boundary b{}; step(b, E::BeginStep); step(b, E::CloseCapture);
        CHECK(b.state == S::Invalid);                               // close without open
    }
    {
        w::SegB4Boundary b{}; step(b, E::BeginStep); step(b, E::Pro7Rpc);
        CHECK(b.state == S::Invalid);                               // RPC inside an open segment (not a gap)
    }
    {
        w::SegB4Boundary b{}; step(b, E::BeginStep); step(b, E::EndStep);
        CHECK(b.state == S::Invalid);                               // EndStep before Done
    }
    {
        w::SegB4Boundary b{}; step(b, E::BeginStep);
        for (int i = 0; i < 8; ++i) { step(b, E::CloseSegment); step(b, E::Pro7Rpc); }
        step(b, E::CloseSegment); CHECK(b.state == S::Done);
        CHECK(step(b, E::CloseSegment) == S::Invalid);              // a 10th segment does not exist
    }
    {
        w::SegB4Boundary b{}; step(b, E::CloseSegment); CHECK(b.state == S::Invalid);  // no step begun
        w::SegB4Boundary c{}; step(c, E::BeginStep); step(c, E::OpenCapture); step(c, E::CloseCapture);
        step(c, E::CloseCapture); CHECK(c.state == S::Invalid);     // double close
    }
    // All-local step (Pro VII rejected every layer): still a valid 9-segment step, fallbacks == 8.
    {
        w::SegB4Boundary b{}; step(b, E::BeginStep);
        for (int i = 0; i < 8; ++i) { step(b, E::CloseSegment); CHECK(step(b, E::DsaFallback) == S::SegmentOpen); }
        step(b, E::CloseSegment); step(b, E::EndStep);
        CHECK(w::segb4_boundary_step_valid(b)); CHECK(b.rpcs == 0 && b.fallbacks == 8);
    }
    // Mixed: some layers remote, some local.
    {
        w::SegB4Boundary b{}; step(b, E::BeginStep);
        for (int i = 0; i < 8; ++i) { step(b, E::CloseSegment); step(b, (i % 2) ? E::DsaFallback : E::Pro7Rpc); }
        step(b, E::CloseSegment); step(b, E::EndStep);
        CHECK(w::segb4_boundary_step_valid(b)); CHECK(b.rpcs == 4 && b.fallbacks == 4);
    }
    // Invalid is absorbing.
    {
        w::SegB4Boundary b{}; step(b, E::BeginStep); step(b, E::Pro7Rpc);
        CHECK(b.state == S::Invalid);
        CHECK(step(b, E::BeginStep) == S::Invalid); CHECK(step(b, E::EndStep) == S::Invalid);
        CHECK(!w::segb4_boundary_step_valid(b));
    }
    // Randomized valid interleavings: 0..5 captures per segment, random RPC/local per gap.
    {
        int valid_steps = 0;
        for (int trial = 0; trial < 2000; ++trial) {
            w::SegB4Boundary b{}; step(b, E::BeginStep);
            for (int i = 0; i < 9; ++i) {
                const int ncap = static_cast<int>(rnd() % 6u);
                for (int c = 0; c < ncap; ++c) { step(b, E::OpenCapture); step(b, E::CloseCapture); }
                CHECK(b.state == S::SegmentOpen && b.capture_depth == 0);
                step(b, E::CloseSegment);
                if (i < 8) step(b, (rnd() & 1u) ? E::Pro7Rpc : E::DsaFallback);
            }
            CHECK(b.state == S::Done);
            step(b, E::EndStep);
            CHECK(w::segb4_boundary_step_valid(b));
            CHECK(b.rpcs + b.fallbacks == 8);
            ++valid_steps;
        }
        CHECK(valid_steps == 2000);
    }
    // Names (telemetry strings are stable).
    CHECK(std::strcmp(w::segb4_boundary_state_name(S::Idle), "idle") == 0);
    CHECK(std::strcmp(w::segb4_boundary_state_name(S::RpcGap), "rpc_gap") == 0);
    CHECK(std::strcmp(w::segb4_boundary_state_name(S::Invalid), "invalid") == 0);
    std::printf("[T4] boundary machine: RPC-under-capture / nested / out-of-order => Invalid; 2000 random valid steps\n");
}

// ---- [T5] ---------------------------------------------------------------------------------------
static w::SegB4StepInput base_step(const std::vector<w::SegB4BlockSpec>& blocks) {
    w::SegB4StepInput in{};
    in.opt_in = true;
    in.pro7_connected = true;
    in.w123_eligible = true;
    in.pro7_remote_intent = true;
    in.M = 12;
    in.max_decode_m = 12;
    in.pair_compact_active = false;
    in.w49a_spilled_active = true;
    in.batch_slab_mode = false;
    in.pkt_slab_mode = true;
    in.stream_capturing = false;
    in.audit_enabled = false;
    in.cpu_mqa_runtime = false;
    in.hsr_vram_only_dsa_mode = false;
    in.num_dsa_layers = 8;
    in.blocks = blocks.data();
    in.n_blocks = static_cast<int>(blocks.size());
    in.raw_cache_cap = 0;
    return in;
}

void test_step_policy() {
    using R = w::SegB4StepReject;
    const auto blocks = core_topology();
    const auto base = base_step(blocks);
    {
        const auto p = w::evaluate_segb4_step(base);
        CHECK(p.eligible); CHECK(p.reject == R::None); CHECK(p.plan.valid); CHECK(p.cache_cap == 32);
    }
    // M ceiling: 1..12 eligible, 0 and 13 not.
    for (int m = 1; m <= 12; ++m) { auto in = base; in.M = m; CHECK(w::evaluate_segb4_step(in).eligible); }
    { auto in = base; in.M = 13; const auto p = w::evaluate_segb4_step(in); CHECK(!p.eligible && p.reject == R::MOutOfRange); }
    { auto in = base; in.M = 0;  const auto p = w::evaluate_segb4_step(in); CHECK(!p.eligible && p.reject == R::MOutOfRange); }
    { auto in = base; in.M = 13; in.max_decode_m = 16; CHECK(w::evaluate_segb4_step(in).eligible); }  // bound follows the protocol constant
    { auto in = base; in.M = 12; in.max_decode_m = 8; CHECK(w::evaluate_segb4_step(in).reject == R::MOutOfRange); }
    // Each remaining fail-closed gate, one at a time.
    struct Mut { const char* name; R reject; void (*fn)(w::SegB4StepInput&); };
    const Mut muts[] = {
        {"disabled", R::Disabled, [](w::SegB4StepInput& in) { in.opt_in = false; }},
        {"pro7_disconnected", R::Pro7Disconnected, [](w::SegB4StepInput& in) { in.pro7_connected = false; }},
        {"pair_compact_active", R::PairCompactActive, [](w::SegB4StepInput& in) { in.pair_compact_active = true; }},
        {"not_spilled", R::NotSpilled, [](w::SegB4StepInput& in) { in.w49a_spilled_active = false; }},
        {"slab_mode", R::SlabMode, [](w::SegB4StepInput& in) { in.batch_slab_mode = true; }},
        {"not_disjoint_pkt", R::NotDisjointPkt, [](w::SegB4StepInput& in) { in.pkt_slab_mode = false; }},
        {"no_remote_intent", R::NoRemoteIntent, [](w::SegB4StepInput& in) { in.pro7_remote_intent = false; }},
        {"no_remote_intent", R::NoRemoteIntent, [](w::SegB4StepInput& in) { in.w123_eligible = false; }},
        {"stream_capturing", R::StreamCapturing, [](w::SegB4StepInput& in) { in.stream_capturing = true; }},
        {"audit_dumper", R::AuditDumper, [](w::SegB4StepInput& in) { in.audit_enabled = true; }},
        {"cpu_mqa_runtime", R::CpuMqaRuntime, [](w::SegB4StepInput& in) { in.cpu_mqa_runtime = true; }},
        {"hsr_vram_only", R::HsrVramOnly, [](w::SegB4StepInput& in) { in.hsr_vram_only_dsa_mode = true; }},
        {"bad_dsa_layer_count", R::BadDsaLayerCount, [](w::SegB4StepInput& in) { in.num_dsa_layers = 7; }},
        {"bad_plan", R::BadPlan, [](w::SegB4StepInput& in) { in.n_blocks = 7; }},
    };
    for (const auto& m : muts) {
        auto in = base; m.fn(in);
        const auto p = w::evaluate_segb4_step(in);
        CHECK(!p.eligible);
        CHECK(p.reject == m.reject);
        CHECK(std::strcmp(w::segb4_step_reject_name(p.reject), m.name) == 0);
        CHECK(!p.plan.valid);  // no plan is ever published on a rejected step
    }
    CHECK(std::strcmp(w::segb4_step_reject_name(static_cast<R>(99)), "out_of_range") == 0);
    // Default OFF dominates everything: a perfect step with opt_in=false is Disabled.
    { auto in = base; in.opt_in = false; in.pro7_connected = false; in.M = 99;
      CHECK(w::evaluate_segb4_step(in).reject == R::Disabled); }
    // Precedence: first failing gate wins (top-to-bottom).
    { auto in = base; in.pro7_connected = false; in.M = 99; in.pair_compact_active = true;
      CHECK(w::evaluate_segb4_step(in).reject == R::Pro7Disconnected); }
    { auto in = base; in.M = 99; in.pair_compact_active = true; CHECK(w::evaluate_segb4_step(in).reject == R::MOutOfRange); }
    { auto in = base; in.pair_compact_active = true; in.w49a_spilled_active = false;
      CHECK(w::evaluate_segb4_step(in).reject == R::PairCompactActive); }
    { auto in = base; in.w49a_spilled_active = false; in.stream_capturing = true; CHECK(w::evaluate_segb4_step(in).reject == R::NotSpilled); }
    // Cache cap honours NEFON_SEG8M_GRAPH_CACHE_CAP (raw) but is always bounded <= 32.
    { auto in = base; in.raw_cache_cap = 4096; CHECK(w::evaluate_segb4_step(in).cache_cap == 32); }
    { auto in = base; in.raw_cache_cap = 8;    CHECK(w::evaluate_segb4_step(in).cache_cap == 8); }
    { auto in = base; in.raw_cache_cap = 1;    CHECK(w::evaluate_segb4_step(in).cache_cap == 1); }
    { auto in = base; in.raw_cache_cap = -3;   CHECK(w::evaluate_segb4_step(in).cache_cap == 32); }
    // The plan in the step result is the real plan (segments usable by the executor).
    { const auto p = w::evaluate_segb4_step(base); CHECK(p.plan.seg[0].lo == 0 && p.plan.seg[8].hi == 40); }
    std::printf("[T5] step policy: M 1..12 eligible, 14 single-gate rejects + precedence + cap clamp\n");
}

// ---- [T6] ---------------------------------------------------------------------------------------
// Live-like W49A spilled layout (mirrors test_w123_f), rows ABOVE the 393,216 crossover so the
// actual-dispatch mirror pro7_b4_layer_would_dispatch() is true.
static w123::B4SpillGraphEligibilityInput w123_input(int base_len, int M, int step) {
    constexpr int kStride = 2097152, kSlots = 4, kTopk = 2048, kHotCap = 32768, kMinPos = 393216;
    constexpr uint32_t kPro7Slots = 4;
    constexpr uint64_t kPro7Stride = 1550208ull;
    constexpr size_t kIdxRowBytes = 72;
    w123::B4SpillGraphEligibilityInput in{};
    in.opt_in = true; in.w49a_spilled_active = true; in.hot_vram_tier_active = false; in.batch_slab_mode = false;
    in.pkt_slab_mode = true; in.audit_enabled = false; in.cpu_mqa_runtime = false;
    in.max_batch_slots = kSlots; in.batch_slot_cap = kStride; in.max_spec_m = 16;
    in.gpu_idx_opt_in = true; in.idx_int4 = true; in.dev_kv_ptr_ok = true; in.dev_idx_ptr_ok = true;
    in.kv_row_offset = 0; in.pageable_slot_cap = kStride;
    static std::array<int32_t, 16> gdp_slots{}, slot_phys_base{}, row_lens{}, row_last_pos{};
    for (int m = 0; m < M; ++m) {
        const int slot = (step > 0) ? (m / step) : (m % kSlots);
        const int len = base_len + ((step > 0) ? (m % step) : 0) + m;
        gdp_slots[static_cast<size_t>(m)] = slot;
        slot_phys_base[static_cast<size_t>(m)] = slot * kStride;
        row_lens[static_cast<size_t>(m)] = len;
        row_last_pos[static_cast<size_t>(m)] = len - 1;
    }
    in.idx_layer_bytes = size_t(kSlots) * size_t(kStride) * kIdxRowBytes;
    in.idx_row_bytes = kIdxRowBytes;
    in.gdp_slots = gdp_slots.data(); in.slot_phys_base = slot_phys_base.data();
    in.row_lens = row_lens.data(); in.row_last_pos = row_last_pos.data();
    in.M = M;
    w123::Pro7B4LayerDispatchInput& p = in.pro7;
    p.pro7_b4_multi_slot_active = true; p.pkt_slab_mode = true; p.kv_mode_k4v2 = true; p.idx_int4 = true;
    p.shape_ok = true; p.M = M; p.mapped_ptrs_ok = true; p.call_site_ok = true; p.dev_scratch_ok = true;
    p.slot_phys_stride = static_cast<uint64_t>(kStride);
    p.gdp_slots = in.gdp_slots; p.row_lens = in.row_lens; p.dsa_topk = kTopk; p.slot_hot_vram_cap = kHotCap;
    p.pro7_min_pos = kMinPos; p.pro7_num_slots = kPro7Slots; p.pro7_slot_stride = kPro7Stride;
    p.hot_vram_tier_active = false;
    return in;
}

void test_w123_tolerance() {
    using R = w123::B4SpillGraphReject;
    // Below the crossover: no dispatch, legacy eligible (pro7_remote_intent must stay false).
    {
        auto in = w123_input(50000, 4, 1);
        CHECK(!w123::pro7_b4_layer_would_dispatch(in.pro7));
        for (int tol = 0; tol < 2; ++tol) {
            in.seg_pro7_splitk = (tol != 0);
            const auto e = w123::resolve_b4_spilled_graph_eligibility(in);
            CHECK(e.eligible && e.reject == R::None && e.phys_stride == 2097152);
            CHECK(e.pro7_remote_intent == false);
        }
    }
    // Above the crossover (400K rows): legacy hard reject, tolerated ONLY with seg_pro7_splitk.
    {
        auto in = w123_input(400000, 4, 1);
        CHECK(w123::pro7_b4_layer_would_dispatch(in.pro7));
        in.seg_pro7_splitk = false;
        const auto legacy = w123::resolve_b4_spilled_graph_eligibility(in);
        CHECK(!legacy.eligible && legacy.reject == R::Pro7WouldDispatch && legacy.phys_stride == 0);
        CHECK(legacy.pro7_remote_intent == false);
        in.seg_pro7_splitk = true;
        const auto tol = w123::resolve_b4_spilled_graph_eligibility(in);
        CHECK(tol.eligible && tol.reject == R::None && tol.phys_stride == 2097152);
        CHECK(tol.pro7_remote_intent == true);          // engine MUST route to segB4 / eager, never whole-body capture
    }
    // M > kMaxPro7Slots (12 rows): the batch RPC can never fire, no dispatch, legacy eligible, intent false.
    {
        auto in = w123_input(400000, 12, 3);
        CHECK(!w123::pro7_b4_layer_would_dispatch(in.pro7));
        in.seg_pro7_splitk = true;
        const auto e = w123::resolve_b4_spilled_graph_eligibility(in);
        CHECK(e.eligible && e.pro7_remote_intent == false);
    }
    // The tolerance lifts ONLY the Pro7WouldDispatch gate: every earlier gate still rejects.
    {
        auto in = w123_input(400000, 4, 1);
        in.seg_pro7_splitk = true;
        in.opt_in = false;
        CHECK(w123::resolve_b4_spilled_graph_eligibility(in).reject == R::Disabled);
        in.opt_in = true; in.cpu_mqa_runtime = true;
        CHECK(w123::resolve_b4_spilled_graph_eligibility(in).reject == R::CpuMqaRuntime);
        in.cpu_mqa_runtime = false; in.gpu_idx_opt_in = false;
        CHECK(w123::resolve_b4_spilled_graph_eligibility(in).reject == R::GpuIdxDisabled);
        in.gpu_idx_opt_in = true; in.hot_vram_tier_active = true;
        CHECK(w123::resolve_b4_spilled_graph_eligibility(in).reject == R::HotTierActive);
    }
    // Default-constructed input: tolerance off (bit-identical legacy defaults).
    {
        w123::B4SpillGraphEligibilityInput in{};
        CHECK(in.seg_pro7_splitk == false);
        w123::B4SpillGraphEligibility e{};
        CHECK(e.pro7_remote_intent == false);
    }
    // Reject strings / count unchanged (telemetry histogram stays stable).
    CHECK(w123::kB4SpillGraphRejectCount == 15);
    CHECK(std::strcmp(w123::kB4SpillGraphRejectStr[12], "pro7_would_dispatch") == 0);
    std::printf("[T6] W123: Pro7WouldDispatch legacy reject at 400K rows; tolerated (pro7_remote_intent=1) ONLY with seg_pro7_splitk\n");
}

// ---- [T7] ---------------------------------------------------------------------------------------
void test_w129a_tolerance() {
    using R = w129a::B4VramIdxStepReject;
    constexpr int kHostCap = 2097152, kVramCap = 131072, kTopK = 2048;
    int32_t gdp_slots[4] = {0, 1, 2, 3}, host_base[4], host_wp[4], rlens[4], rlast[4];
    for (int s = 0; s < 4; ++s) {
        host_base[s] = s * kHostCap; rlast[s] = 100000 + s; rlens[s] = rlast[s] + 1; host_wp[s] = host_base[s] + rlast[s];
    }
    auto make = [&]() -> w129a::B4VramIdxStepInput {
        w129a::B4VramIdxStepInput sin{};
        sin.pool_active = true; sin.w49a_spilled_active = true; sin.disjoint_slot_mode = true; sin.pkt_slab_mode = true;
        sin.idx_int4 = true; sin.idx_row_bytes = w129a::kB4VramIdxRowBytes; sin.pro7_would_dispatch = false;
        sin.M = 4; sin.num_slots = 4; sin.pageable_slot_cap = kHostCap; sin.vram_slot_cap = kVramCap; sin.topk_cap = kTopK;
        sin.gdp_slots = gdp_slots; sin.slot_phys_base = host_base; sin.write_pos = host_wp; sin.row_lens = rlens; sin.row_last_pos = rlast;
        return sin;
    };
    {
        auto sin = make();
        const auto p = w129a::evaluate_b4_vram_idx_step(sin);
        CHECK(p.eligible && p.reject == R::None && p.pro7_remote_intent == false);
        CHECK(p.remapped_slot_phys_base[1] == kVramCap);  // real plan computed
    }
    {
        auto sin = make(); sin.pro7_would_dispatch = true; sin.seg_pro7_splitk = false;
        const auto p = w129a::evaluate_b4_vram_idx_step(sin);
        CHECK(!p.eligible && p.reject == R::Pro7WouldDispatch && p.pro7_remote_intent == false);
    }
    {
        auto sin = make(); sin.pro7_would_dispatch = true; sin.seg_pro7_splitk = true;
        const auto p = w129a::evaluate_b4_vram_idx_step(sin);
        CHECK(p.eligible && p.reject == R::None);
        CHECK(p.pro7_remote_intent == true);
        CHECK(p.slot_mask == 0xFu);                        // the remapped packet / write-through plan is real
        CHECK(p.remapped_slot_phys_base[3] == 3 * kVramCap);
        CHECK(p.remapped_write_pos[2] == 2 * kVramCap + rlast[2]);
    }
    // Tolerance lifts only that gate: a shape error still rejects first.
    {
        auto sin = make(); sin.pro7_would_dispatch = true; sin.seg_pro7_splitk = true; sin.M = 0;
        CHECK(w129a::evaluate_b4_vram_idx_step(sin).reject == R::BadFormatOrShape);
        sin = make(); sin.pro7_would_dispatch = true; sin.seg_pro7_splitk = true; sin.pool_active = false;
        CHECK(w129a::evaluate_b4_vram_idx_step(sin).reject == R::PoolInactive);
    }
    {
        w129a::B4VramIdxStepInput sin{}; CHECK(sin.seg_pro7_splitk == false);
        w129a::B4VramIdxStepPlan p{}; CHECK(p.pro7_remote_intent == false);
    }
    std::printf("[T7] W129A: Pro7WouldDispatch legacy reject; tolerated (pro7_remote_intent=1, plan intact) ONLY with seg_pro7_splitk\n");
}

// ---- [T8] ---------------------------------------------------------------------------------------
void test_bounded_cache() {
    struct Key { int id = 0; int lo = 0; int hi = 0; bool operator==(const Key&) const = default; };
    using Cache = w::SegB4GraphCache<Key, int*>;
    int destroyed = 0;
    auto del = [&](int* p) { ++destroyed; delete p; };
    // Cap clamp: 0 => 32, 4096 => 32, 8 => 8, -1 => 32.
    CHECK(Cache(0).cap() == 32); CHECK(Cache(4096).cap() == 32); CHECK(Cache(8).cap() == 8); CHECK(Cache(-1).cap() == 32);
    CHECK(w::clamp_segb4_cache_cap(33) == 32); CHECK(w::clamp_segb4_cache_cap(1) == 1);
    {
        Cache c(4);
        CHECK(c.size() == 0);
        int* ev = nullptr;
        c.put(Key{1, 0, 4}, new int(1), &ev); CHECK(ev == nullptr);
        c.put(Key{2, 5, 8}, new int(2), &ev); CHECK(ev == nullptr);
        c.put(Key{3, 9, 13}, new int(3), &ev); CHECK(ev == nullptr);
        c.put(Key{4, 14, 18}, new int(4), &ev); CHECK(ev == nullptr);
        CHECK(c.size() == 4 && c.evictions() == 0);
        // Touch key 1 (LRU -> MRU), then insert: key 2 is the LRU and must be evicted (handed back, not destroyed).
        int* out = nullptr;
        CHECK(c.get(Key{1, 0, 4}, &out) && *out == 1);
        CHECK(c.get(Key{9, 9, 9}, &out) == false);  // miss
        c.put(Key{5, 19, 23}, new int(5), &ev);
        CHECK(ev != nullptr && *ev == 2);
        CHECK(c.size() == 4 && c.evictions() == 1);
        CHECK(c.get(Key{2, 5, 8}, &out) == false);  // gone
        CHECK(c.get(Key{1, 0, 4}, &out) && *out == 1);
        CHECK(c.get(Key{5, 19, 23}, &out) && *out == 5);
        delete ev; ev = nullptr;
        // Duplicate key replaces the exec and hands the OLD one back (never two live execs for one key).
        c.put(Key{3, 9, 13}, new int(33), &ev);
        CHECK(ev != nullptr && *ev == 3 && c.size() == 4);
        CHECK(c.get(Key{3, 9, 13}, &out) && *out == 33);
        delete ev; ev = nullptr;
        // Key equality is full (lo/hi differ => distinct entry).
        c.put(Key{3, 9, 14}, new int(34), &ev);      // evicts the LRU (key 4)
        CHECK(ev != nullptr && *ev == 4);
        delete ev;
        // W140-C full-scope sweep: every live exec destroyed exactly once, cache empty, eviction count kept.
        const uint64_t evictions_before = c.evictions();
        c.sweep(del);
        CHECK(destroyed == 4);  // keys 1, 33, 5, 34 (key 2 / 3 / 4 were handed back and deleted above)
        CHECK(c.size() == 0);
        CHECK(c.evictions() == evictions_before);
        c.sweep(del);  // idempotent
        CHECK(destroyed == 4);
    }
    // Never exceeds the cap under a long random workload; LRU order is exact.
    {
        Cache c(3);
        std::vector<Key> order;  // front = LRU
        int live = 0;
        for (int i = 0; i < 2000; ++i) {
            Key k{static_cast<int>(rnd() % 6u), 0, 0};
            int* out = nullptr;
            if (c.get(k, &out)) {
                auto it = std::find(order.begin(), order.end(), k);
                CHECK(it != order.end());
                order.erase(it); order.push_back(k);
            } else {
                int* ev = nullptr;
                c.put(k, new int(k.id), &ev); ++live;
                if (ev) { delete ev; --live; order.erase(order.begin()); }  // the cache evicted its (and our) LRU front
                order.push_back(k);
            }
            CHECK(static_cast<int>(c.size()) == static_cast<int>(order.size()));
            CHECK(c.size() <= 3);
            CHECK(static_cast<int>(c.size()) == live);
        }
        const int in_cache = live;               // == c.size() at loop exit (asserted every iteration above)
        const int destroyed_before = destroyed;
        c.sweep(del);                            // W140-C: destroys exactly what was live, nothing more, nothing less
        CHECK(c.size() == 0);
        CHECK(destroyed == destroyed_before + in_cache);
        CHECK(in_cache >= 0 && in_cache <= 3);
    }
    // set_cap never drops a live entry (rounds a shrink back up to the current size).
    {
        Cache c(8);
        int* ev = nullptr;
        for (int i = 0; i < 5; ++i) c.put(Key{i, 0, 0}, new int(i), &ev);
        CHECK(ev == nullptr);
        c.set_cap(2);
        CHECK(c.cap() == 5 && c.size() == 5);  // shrink refused below live size
        c.set_cap(4096);
        CHECK(c.cap() == 32);
        c.sweep(del);
        c.set_cap(2);
        CHECK(c.cap() == 2);
    }
    std::printf("[T8] bounded LRU cache: cap<=32, exact LRU eviction (handle handed back), dup replace, W140-C sweep\n");
}

// ---- [T9] ---------------------------------------------------------------------------------------
// Exact flash-attention (O, lse) of one partition in FP64: scores s[n], values V[n][D].
static void partition_o_lse(const std::vector<double>& s, const std::vector<double>& v, int n, int D,
                            std::vector<double>& o, double& lse) {
    double m = -std::numeric_limits<double>::infinity();
    for (int i = 0; i < n; ++i) m = std::max(m, s[static_cast<size_t>(i)]);
    double sum = 0.0;
    for (int i = 0; i < n; ++i) sum += std::exp(s[static_cast<size_t>(i)] - m);
    o.assign(static_cast<size_t>(D), 0.0);
    for (int i = 0; i < n; ++i) {
        const double w = std::exp(s[static_cast<size_t>(i)] - m);
        for (int d = 0; d < D; ++d) o[static_cast<size_t>(d)] += w * v[static_cast<size_t>(i) * static_cast<size_t>(D) + static_cast<size_t>(d)];
    }
    for (int d = 0; d < D; ++d) o[static_cast<size_t>(d)] /= sum;
    lse = m + std::log(sum);
}

void test_online_lse_merge() {
    using hf::nemochonk::pro7_ipc::merge_local_remote_lse_f32;
    constexpr int D = w::kSegB4HeadDim;  // 256
    const float tol = w::kSegB4ParityTol;
    double worst_o = 0.0, worst_lse = 0.0;
    // [T9a] True split-K parity: partition A (prefix [0,hot)) + B (tail) vs monolithic, M=1..12, lse in [-80,+80].
    for (int M = 1; M <= 12; ++M) {
        const int rows = M * w::kSegB4QHeads;
        std::vector<float> oa(static_cast<size_t>(rows) * D), ob(oa.size()), oo(oa.size());
        std::vector<float> la(static_cast<size_t>(rows)), lb(la.size()), lo(la.size());
        for (const double bias : {-78.0, -40.0, 0.0, 40.0, 76.0}) {
            for (int r = 0; r < rows; ++r) {
                const int n_a = 1 + static_cast<int>(rnd() % 16u), n_b = 1 + static_cast<int>(rnd() % 16u);
                std::vector<double> s_a(static_cast<size_t>(n_a)), s_b(static_cast<size_t>(n_b));
                std::vector<double> v_a(static_cast<size_t>(n_a) * D), v_b(static_cast<size_t>(n_b) * D);
                std::vector<double> s_all(static_cast<size_t>(n_a + n_b)), v_all(static_cast<size_t>(n_a + n_b) * D);
                for (int i = 0; i < n_a; ++i) s_a[static_cast<size_t>(i)] = rnd_uniform(-1.0, 1.0) + bias;
                for (int i = 0; i < n_b; ++i) s_b[static_cast<size_t>(i)] = rnd_uniform(-1.0, 1.0) + bias;
                for (auto& x : v_a) x = rnd_uniform(-1.0, 1.0);
                for (auto& x : v_b) x = rnd_uniform(-1.0, 1.0);
                std::copy(s_a.begin(), s_a.end(), s_all.begin());
                std::copy(s_b.begin(), s_b.end(), s_all.begin() + n_a);
                std::copy(v_a.begin(), v_a.end(), v_all.begin());
                std::copy(v_b.begin(), v_b.end(), v_all.begin() + static_cast<std::ptrdiff_t>(n_a) * D);
                std::vector<double> o_a, o_b, o_ref;
                double l_a = 0.0, l_b = 0.0, l_ref = 0.0;
                partition_o_lse(s_a, v_a, n_a, D, o_a, l_a);
                partition_o_lse(s_b, v_b, n_b, D, o_b, l_b);
                partition_o_lse(s_all, v_all, n_a + n_b, D, o_ref, l_ref);
                CHECK(l_ref >= -81.0 && l_ref <= 82.0);  // the [-80,+80] band really is exercised
                for (int d = 0; d < D; ++d) {
                    oa[static_cast<size_t>(r) * D + static_cast<size_t>(d)] = static_cast<float>(o_a[static_cast<size_t>(d)]);
                    ob[static_cast<size_t>(r) * D + static_cast<size_t>(d)] = static_cast<float>(o_b[static_cast<size_t>(d)]);
                }
                la[static_cast<size_t>(r)] = static_cast<float>(l_a);
                lb[static_cast<size_t>(r)] = static_cast<float>(l_b);
                w::merge_local_remote_lse_f32(oa.data(), la.data(), ob.data(), lb.data(), oo.data(), lo.data(),
                                              static_cast<size_t>(rows), static_cast<size_t>(D));
                for (int d = 0; d < D; ++d) {
                    const double err = std::fabs(static_cast<double>(oo[static_cast<size_t>(r) * D + static_cast<size_t>(d)]) - o_ref[static_cast<size_t>(d)]);
                    worst_o = std::max(worst_o, err);
                    CHECK(err <= tol);
                }
                const double lerr = std::fabs(static_cast<double>(lo[static_cast<size_t>(r)]) - l_ref);
                worst_lse = std::max(worst_lse, lerr);
                CHECK(lerr <= tol);
            }
        }
    }
    // The merge is FP64-internal, so the residual is the FP32 quantization of the kernel-supplied (O, LSE)
    // inputs: at |lse| ~ 80 the FP32 ULP is 2^-23 * 2^6 = 7.6e-6, hence |dLSE| ~ 7.5e-6 and |dO| ~ 3e-6,
    // both inside the 1e-5 parity bound. (Reported, not hidden.)
    CHECK(worst_o <= tol);
    CHECK(worst_lse <= tol);
    CHECK(worst_lse > 0.0);  // the test really compares against the FP64 monolithic reference
    // [T9b] Extreme disparity (prefix +80 vs tail -80): the tail weight underflows, O == O_prefix.
    {
        std::vector<float> oa(static_cast<size_t>(D), 0.25f), ob(static_cast<size_t>(D), -0.75f), oo(static_cast<size_t>(D));
        float la = 80.0f, lb = -80.0f, lo = 0.0f;
        w::merge_local_remote_lse_f32(oa.data(), &la, ob.data(), &lb, oo.data(), &lo, 1u, static_cast<size_t>(D));
        for (int d = 0; d < D; ++d) CHECK(std::fabs(oo[static_cast<size_t>(d)] - 0.25f) <= tol);
        CHECK(std::fabs(lo - 80.0f) <= tol);
    }
    // [T9c] Empty partitions: -inf, -FLT_MAX sentinel, null local O => exact passthrough / zero, 0 NaNs.
    {
        const float ninf = -std::numeric_limits<float>::infinity();
        const float fltmax_neg = -std::numeric_limits<float>::max();
        std::vector<float> oa(static_cast<size_t>(D), 0.5f), ob(static_cast<size_t>(D), -0.5f), oo(static_cast<size_t>(D));
        // (lse_local, lse_remote, o_local) => expected result. -FLT_MAX IS empty (<= -1.7e38 sentinel).
        const float ninf_v = ninf;
        const float la_v[4] = {ninf_v, fltmax_neg, 3.0f, 3.0f};
        const float lb_v[4] = {ninf_v, 7.0f, ninf_v, 7.0f};
        const bool null_local[4] = {false, false, false, true};
        for (int c = 0; c < 4; ++c) {
            float la = la_v[c], lb = lb_v[c], lo_tmp = 0.0f;
            const float* pa = null_local[c] ? nullptr : oa.data();
            w::merge_local_remote_lse_f32(pa, &la, ob.data(), &lb, oo.data(), &lo_tmp, 1u, static_cast<size_t>(D));
            if (c == 0) { for (int d = 0; d < D; ++d) CHECK(oo[static_cast<size_t>(d)] == 0.0f); CHECK(lo_tmp == ninf); }  // both empty
            if (c == 1) { for (int d = 0; d < D; ++d) CHECK(oo[static_cast<size_t>(d)] == -0.5f); CHECK(lo_tmp == 7.0f); } // -FLT_MAX local is empty => remote
            if (c == 2) { for (int d = 0; d < D; ++d) CHECK(oo[static_cast<size_t>(d)] == 0.5f); CHECK(lo_tmp == 3.0f); }   // remote empty => local passthrough
            if (c == 3) { for (int d = 0; d < D; ++d) CHECK(oo[static_cast<size_t>(d)] == -0.5f); CHECK(lo_tmp == 7.0f); } // null local O => empty => remote
        }
    }
    // [T9d] In-place aliasing: o_out == o_local, o_out == o_remote, lse_out == lse_local.
    {
        std::vector<float> oa(static_cast<size_t>(D)), ob(static_cast<size_t>(D));
        for (int d = 0; d < D; ++d) { oa[static_cast<size_t>(d)] = static_cast<float>(d) / 256.0f; ob[static_cast<size_t>(d)] = -oa[static_cast<size_t>(d)]; }
        float la = 1.5f, lb = 1.25f;
        std::vector<float> oa_copy = oa, ob_copy = ob;
        w::merge_local_remote_lse_f32(oa.data(), &la, ob.data(), &lb, oa.data(), &la, 1u, static_cast<size_t>(D));  // alias local
        const double m = std::max(1.5, 1.25), wl = std::exp(1.5 - m), wr = std::exp(1.25 - m);
        for (int d = 0; d < D; ++d) {
            const double ref = (wl * oa_copy[static_cast<size_t>(d)] + wr * ob_copy[static_cast<size_t>(d)]) / (wl + wr);
            CHECK(std::fabs(static_cast<double>(oa[static_cast<size_t>(d)]) - ref) <= tol);
        }
        CHECK(std::fabs(static_cast<double>(la) - (m + std::log(wl + wr))) <= tol);
        oa = oa_copy; la = 1.5f; lb = 1.25f;
        w::merge_local_remote_lse_f32(oa.data(), &la, ob.data(), &lb, ob.data(), &lb, 1u, static_cast<size_t>(D));  // alias remote
        for (int d = 0; d < D; ++d) {
            const double ref = (wl * oa_copy[static_cast<size_t>(d)] + wr * ob_copy[static_cast<size_t>(d)]) / (wl + wr);
            CHECK(std::fabs(static_cast<double>(ob[static_cast<size_t>(d)]) - ref) <= tol);
        }
        CHECK(std::fabs(static_cast<double>(lb) - (m + std::log(wl + wr))) <= tol);
        // Degenerate: rows == 0 / null => no-op, no crash.
        w::merge_local_remote_lse_f32(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0u, D);
    }
    // [T9e] Bit-for-bit vs pro7_ipc::merge_local_remote_lse_f32 on random (incl. sentinel) inputs.
    {
        const int rows = 12 * w::kSegB4QHeads;
        std::vector<float> oa(static_cast<size_t>(rows) * D), ob(oa.size()), o1(oa.size()), o2(oa.size());
        std::vector<float> la(static_cast<size_t>(rows)), lb(la.size()), l1(la.size()), l2(la.size());
        for (auto& x : oa) x = static_cast<float>(rnd_uniform(-1.0, 1.0));
        for (auto& x : ob) x = static_cast<float>(rnd_uniform(-1.0, 1.0));
        for (int r = 0; r < rows; ++r) {
            const uint64_t k = rnd() % 10u;
            la[static_cast<size_t>(r)] = (k == 0) ? -std::numeric_limits<float>::infinity() : ((k == 1) ? -std::numeric_limits<float>::max() : static_cast<float>(rnd_uniform(-80.0, 80.0)));
            lb[static_cast<size_t>(r)] = (k == 2) ? -std::numeric_limits<float>::infinity() : ((k == 3) ? -1.7e38f : static_cast<float>(rnd_uniform(-80.0, 80.0)));
        }
        w::merge_local_remote_lse_f32(oa.data(), la.data(), ob.data(), lb.data(), o1.data(), l1.data(), static_cast<size_t>(rows), static_cast<size_t>(D));
        merge_local_remote_lse_f32(oa.data(), la.data(), ob.data(), lb.data(), o2.data(), l2.data(), static_cast<size_t>(rows), static_cast<size_t>(D));
        CHECK(std::memcmp(o1.data(), o2.data(), o1.size() * sizeof(float)) == 0);   // bit-identical O
        CHECK(std::memcmp(l1.data(), l2.data(), l1.size() * sizeof(float)) == 0);   // bit-identical LSE
        CHECK(w::segb4_is_empty_lse(-1.7e38f) == hf::nemochonk::pro7_ipc::is_empty_lse(-1.7e38f));
        CHECK(w::segb4_is_empty_lse(-std::numeric_limits<float>::infinity()));
        CHECK(w::segb4_is_empty_lse(-std::numeric_limits<float>::max()));
        CHECK(!w::segb4_is_empty_lse(-80.0f));
    }
    // [T9f] Split-K resolver + the causal under-see proof (why the prefix RPC must be non-causal).
    {
        CHECK(w::resolve_splitk(65536u, 65548u, 12u, true).valid);
        CHECK(w::resolve_splitk(65536u, 65548u, 12u, true).prefix_end == 65536u);
        CHECK(w::resolve_splitk(65536u, 65548u, 12u, true).wire_bytes == 3357696u);
        CHECK(!w::resolve_splitk(65536u, 65548u, 12u, false).valid);     // flag off
        CHECK(!w::resolve_splitk(0u, 65548u, 12u, true).valid);          // no hot prefix (legacy direct_out)
        CHECK(!w::resolve_splitk(65548u, 65548u, 12u, true).valid);      // degenerate
        CHECK(!w::resolve_splitk(65549u, 65548u, 12u, true).valid);      // hot > remote_end
        CHECK(!w::resolve_splitk(65536u, 65548u, 13u, true).valid);      // M > 12
        CHECK(!w::resolve_splitk(65536u, 65548u, 0u, true).valid);
        CHECK(w::resolve_splitk(65536u, 65548u, 12u, true, 16u).valid);  // explicit bound
        CHECK(w::resolve_splitk(65536u, 65548u, 12u, true, 8u).valid == false);
        // prefix_rows_visible: non-causal sees all `hot` rows for every m; causal under-sees by M-1-m.
        for (uint32_t m = 0; m < 12u; ++m) {
            CHECK(w::prefix_rows_visible(65536u, m, 12u, false) == 65536u);
            CHECK(w::prefix_rows_visible(65536u, m, 12u, true) == 65536u - 12u + m + 1u);
            CHECK(w::prefix_rows_visible(65536u, m, 12u, true) < 65536u || m == 11u);
        }
        CHECK(w::prefix_rows_visible(5u, 0u, 12u, true) == 0u);  // underflow-safe
    }
    std::printf("[T9] online-LSE merge: split-K parity worst |dO|=%.2e |dLSE|=%.2e (tol 1e-5), M=1..12, lse in [-80,+80], "
                "empty/alias/sentinel OK, bit-identical to pro7_ipc::merge_local_remote_lse_f32\n", worst_o, worst_lse);
}

// ---- [T10] --------------------------------------------------------------------------------------
void test_telemetry() {
    w::reset_telemetry();
    CHECK(w::w144a_segb4_steps.load() == 0 && w::w144a_segb4_segments_replayed.load() == 0 &&
          w::w144a_segb4_pro7_rpcs.load() == 0 && w::w144a_segb4_fallbacks.load() == 0);
    w::w144a_segb4_steps.fetch_add(3); w::w144a_segb4_pro7_rpcs.fetch_add(8); w::w144a_segb4_fallbacks.fetch_add(1);
    CHECK(w::w144a_segb4_steps.load() == 3 && w::w144a_segb4_pro7_rpcs.load() == 8 && w::w144a_segb4_fallbacks.load() == 1);
    w::reset_telemetry();
    CHECK(w::w144a_segb4_steps.load() == 0 && w::w144a_segb4_pro7_rpcs.load() == 0 && w::w144a_segb4_fallbacks.load() == 0);
    std::printf("[T10] telemetry counters present + reset\n");
}

int main() {
    std::printf("Wave-144-A (INV-24A Part 2) segB4 + Pro-VII remote split-K M=12 online-LSE -- CPU test\n");
    test_settings_registry();
    test_constants();
    test_plan();
    test_boundary_machine();
    test_step_policy();
    test_w123_tolerance();
    test_w129a_tolerance();
    test_bounded_cache();
    test_online_lse_merge();
    test_telemetry();
    std::printf("\n==== W144-A: %d checks PASS, %d FAIL ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
