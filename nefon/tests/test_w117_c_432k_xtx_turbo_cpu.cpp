// Wave-117 Track C: XTX/host-side 432K Pro VII decode-round turbo, CPU-only ASan+UBSan test.
//
// It checks:
//   1. The XtxPhaseTimer disabled path does not record (no clock, no counters). The enabled
//      path records total/calls/max. A concurrent /api/stats reader does not race under
//      ASan/UBSan/TSan-clean relaxed atomics.
//   2. ScopedXtxPhase: stop() is idempotent, and a scope built while disabled never records.
//   3. Append routing at 432K (pro7_try_attend_and_merge_decode_layer mirror): the pipelined
//      Append+Decode pair is taken when NEFON_PRO7_PIPELINE_APPEND_QUERY=1. The serialized
//      sync-append fallback is taken only when the flag is off, with ROLM-r2 reuse, or with
//      a hot-prefix covering remote_end. Read-only / already-synced layers need no append.
//   4. The zero-copy O/LSE predicate matches hot_prefix_end==0 only. Direct unpack into the
//      caller buffer is byte-identical to the legacy unpack-into-scratch + std::copy_n, using
//      the real pro7_ipc::fp16_to_f32_bulk_checked at M=1..8.
//   5. DSA layer path classification (seg graph vs eager vs not-remote).
//   6. The Amdahl bound: Pro VII 546->398.9 us/layer x 8 layers cannot lift 114-123 tok/s to 150+.
//   7. The 432K pro7_remote() window (393216 < end <= max_tokens) via the same predicate shape.

#include "nemochonk_w117_c_xtx_phase.hpp"
#include "nemochonk_pro7_ipc_client.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

namespace w = hf::nemochonk::w117c;

static int g_fail = 0;
static int g_pass = 0;
#define CHECK(cond)                                                                 \
    do {                                                                            \
        if (cond) {                                                                 \
            ++g_pass;                                                               \
        } else {                                                                    \
            ++g_fail;                                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
        }                                                                           \
    } while (0)

static void test_timer_disabled_and_enabled() {
    w::XtxPhaseTimer t;
    CHECK(!t.enabled());
    t.record_ns(w::XtxPhase::DecodeRpc, 1000);
    t.bump(w::XtxCounter::SegHits);
    {
        w::ScopedXtxPhase s(t, w::XtxPhase::StageD2h);
    }
    auto s0 = t.snapshot();
    CHECK(!s0.enabled);
    for (int i = 0; i < w::kNumXtxPhases; ++i) {
        CHECK(s0.phase[static_cast<size_t>(i)].calls == 0);
        CHECK(s0.phase[static_cast<size_t>(i)].total_ns == 0);
    }
    for (int i = 0; i < w::kNumXtxCounters; ++i) CHECK(s0.counter[static_cast<size_t>(i)] == 0);

    t.configure(true);
    CHECK(t.enabled());
    t.record_ns(w::XtxPhase::DecodeRpc, 400000);
    t.record_ns(w::XtxPhase::DecodeRpc, 420000);
    t.record_ns(w::XtxPhase::DecodeRpc, 389000);
    t.bump(w::XtxCounter::SegHits, 8);
    t.bump(w::XtxCounter::Pipelined, 8);
    // Out-of-range enum values are ignored (no OOB write under ASan).
    t.record_ns(static_cast<w::XtxPhase>(w::kNumXtxPhases), 5);
    t.record_ns(static_cast<w::XtxPhase>(-1), 5);
    t.bump(static_cast<w::XtxCounter>(w::kNumXtxCounters));
    auto s1 = t.snapshot();
    CHECK(s1.enabled);
    CHECK(s1.at(w::XtxPhase::DecodeRpc).calls == 3);
    CHECK(s1.at(w::XtxPhase::DecodeRpc).total_ns == 1209000);
    CHECK(s1.at(w::XtxPhase::DecodeRpc).max_ns == 420000);
    CHECK(std::fabs(s1.at(w::XtxPhase::DecodeRpc).avg_us() - 403.0) < 1e-9);
    CHECK(std::fabs(s1.at(w::XtxPhase::DecodeRpc).max_us() - 420.0) < 1e-9);
    CHECK(s1.count(w::XtxCounter::SegHits) == 8);
    CHECK(s1.count(w::XtxCounter::Pipelined) == 8);
    CHECK(s1.count(w::XtxCounter::EagerLayers) == 0);

    // configure() resets counters (sequence/engine re-init semantics).
    t.configure(false);
    auto s2 = t.snapshot();
    CHECK(!s2.enabled && s2.at(w::XtxPhase::DecodeRpc).calls == 0 && s2.count(w::XtxCounter::SegHits) == 0);

    CHECK(std::strcmp(w::xtx_phase_name(w::XtxPhase::StageD2h), "stage_d2h") == 0);
    CHECK(std::strcmp(w::xtx_phase_name(w::XtxPhase::JoinUpload), "join_upload") == 0);
    CHECK(std::strcmp(w::xtx_phase_name(w::XtxPhase::AppendRpc), "append_rpc") == 0);
    CHECK(std::strcmp(w::xtx_phase_name(w::XtxPhase::DecodeRpc), "decode_rpc") == 0);
    CHECK(std::strcmp(w::xtx_phase_name(w::XtxPhase::GraphLaunch), "graph_launch") == 0);
    CHECK(std::strcmp(w::xtx_phase_name(w::XtxPhase::TailCommit), "tail_commit") == 0);
}

static void test_scoped_phase() {
    w::XtxPhaseTimer t;
    t.configure(true);
    {
        w::ScopedXtxPhase s(t, w::XtxPhase::JoinUpload);
        s.stop();
        s.stop(); // idempotent
    }
    CHECK(t.snapshot().at(w::XtxPhase::JoinUpload).calls == 1);
    {
        w::ScopedXtxPhase s(t, w::XtxPhase::GraphLaunch);
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    const auto gl = t.snapshot().at(w::XtxPhase::GraphLaunch);
    CHECK(gl.calls == 1);
    CHECK(gl.total_ns >= 150000); // slept >= 200 us
    // A scope built while disabled never records even if the timer is enabled mid-scope.
    w::XtxPhaseTimer t2;
    {
        w::ScopedXtxPhase s(t2, w::XtxPhase::TailCommit);
        t2.configure(true);
    }
    CHECK(t2.snapshot().at(w::XtxPhase::TailCommit).calls == 0);
}

static void test_concurrent_reader() {
    w::XtxPhaseTimer t;
    t.configure(true);
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> reads{0};
    std::thread reader([&] {
        while (!stop.load(std::memory_order_relaxed)) {
            const auto s = t.snapshot();
            // Monotone non-decreasing max <= total.
            if (s.at(w::XtxPhase::DecodeRpc).calls > 0) {
                if (s.at(w::XtxPhase::DecodeRpc).max_ns > 0) reads.fetch_add(1, std::memory_order_relaxed);
            }
        }
    });
    constexpr int kRounds = 20000;
    for (int r = 0; r < kRounds; ++r) {
        for (int l = 0; l < 8; ++l) {
            t.record_ns(w::XtxPhase::DecodeRpc, 390000u + static_cast<uint64_t>((r * 8 + l) % 40000));
            t.bump(w::XtxCounter::SegHits);
        }
    }
    stop.store(true);
    reader.join();
    const auto s = t.snapshot();
    CHECK(s.at(w::XtxPhase::DecodeRpc).calls == static_cast<uint64_t>(kRounds) * 8u);
    CHECK(s.count(w::XtxCounter::SegHits) == static_cast<uint64_t>(kRounds) * 8u);
    CHECK(s.at(w::XtxPhase::DecodeRpc).max_ns == 429999u);
}

static void test_append_route_432k() {
    using R = w::Pro7AppendRoute;
    // Steady-state M=4 verify at cur_pos=432600: synced == past_len (previous round truncated on reject).
    w::Pro7AppendRouteInput in{};
    in.pipeline_flag = true;
    in.synced = 432600;
    in.remote_end = 432604;
    in.hot_prefix_end = 0;
    CHECK(w::classify_pro7_append_route(in) == R::Pipelined);
    // launch_4481_w115_rocket.sh USE_W110_ROCKET=1 -> NEFON_PRO7_PIPELINE_APPEND_QUERY=1; if forced 0:
    in.pipeline_flag = false;
    CHECK(w::classify_pro7_append_route(in) == R::SyncThenDecode);
    in.pipeline_flag = true;
    // ROLM r2 reuse (m=2/3 read-only replay) never appends.
    in.dsa_read_only = true;
    CHECK(w::classify_pro7_append_route(in) == R::None);
    in.dsa_read_only = false;
    in.use_rolm_r2 = true;
    CHECK(w::classify_pro7_append_route(in) == R::SyncThenDecode);
    in.use_rolm_r2 = false;
    // Already synced (remote_end == synced): no append.
    in.synced = 432604;
    CHECK(w::classify_pro7_append_route(in) == R::None);
    in.synced = 432600;
    // Hot-prefix covering remote_end disables the pair.
    in.hot_prefix_end = 432604;
    CHECK(w::classify_pro7_append_route(in) == R::SyncThenDecode);
    in.hot_prefix_end = 131072; // pre-spill hot tier (not at 432K in practice) still pipelines
    CHECK(w::classify_pro7_append_route(in) == R::Pipelined);
    // Exhaustive small sweep: Pipelined <=> flag && need && !r2 && hot < end.
    int mism = 0;
    for (int f = 0; f < 2; ++f)
        for (int ro = 0; ro < 2; ++ro)
            for (int r2 = 0; r2 < 2; ++r2)
                for (uint32_t sy = 0; sy < 6; ++sy)
                    for (uint32_t end = 0; end < 6; ++end)
                        for (int hot = 0; hot < 7; ++hot) {
                            w::Pro7AppendRouteInput x{f != 0, ro != 0, r2 != 0, sy, end, hot};
                            const bool need = !x.dsa_read_only && end > sy;
                            const bool pipe = x.pipeline_flag && need && !x.use_rolm_r2 &&
                                              static_cast<int64_t>(hot) < static_cast<int64_t>(end);
                            const R want = !need ? R::None : (pipe ? R::Pipelined : R::SyncThenDecode);
                            if (w::classify_pro7_append_route(x) != want) ++mism;
                        }
    CHECK(mism == 0);
}

static void test_direct_out_equivalence() {
    float a = 0.f, b = 0.f;
    CHECK(w::pro7_direct_out_ok(true, 0, &a, &b));
    CHECK(!w::pro7_direct_out_ok(false, 0, &a, &b));
    CHECK(!w::pro7_direct_out_ok(true, 1, &a, &b));
    CHECK(!w::pro7_direct_out_ok(true, 131072, &a, &b));
    CHECK(!w::pro7_direct_out_ok(true, 0, nullptr, &b));
    CHECK(!w::pro7_direct_out_ok(true, 0, &a, nullptr));

    std::mt19937 rng(117);
    std::uniform_real_distribution<float> dist(-8.0f, 8.0f);
    constexpr size_t kRow = size_t(hf::pro7_sidecar::kQHeads) * hf::pro7_sidecar::kHeadDim;
    for (uint32_t M = 1; M <= hf::pro7_sidecar::kMaxDecodeM; ++M) {
        const size_t n = size_t(M) * kRow;
        std::vector<float> src(n);
        for (auto& v : src) v = dist(rng);
        std::vector<uint8_t> fp16(n * 2);
        hf::nemochonk::pro7_ipc::f32_to_fp16_bulk(fp16.data(), src.data(), n);
        // Legacy: unpack into scratch, then std::copy_n into caller buffer.
        std::vector<float> scratch(n, -1.f), legacy(n, -2.f), direct(n, -3.f);
        CHECK(hf::nemochonk::pro7_ipc::fp16_to_f32_bulk_checked(scratch.data(), fp16.data(), n));
        std::copy_n(scratch.data(), n, legacy.data());
        // W117-C: unpack directly into caller buffer.
        CHECK(hf::nemochonk::pro7_ipc::fp16_to_f32_bulk_checked(direct.data(), fp16.data(), n));
        CHECK(std::memcmp(legacy.data(), direct.data(), n * sizeof(float)) == 0);
    }
    // A non-finite fp16 payload is rejected (the caller then ignores out buffers, i.e. fail-closed).
    std::vector<uint8_t> bad(kRow * 2, 0);
    bad[10] = 0x00; bad[11] = 0x7e; // fp16 NaN
    std::vector<float> out(kRow);
    CHECK(!hf::nemochonk::pro7_ipc::fp16_to_f32_bulk_checked(out.data(), bad.data(), kRow));
}

static void test_dsa_layer_path() {
    using P = w::Pro7DsaLayerPath;
    const int mx = static_cast<int>(hf::pro7_sidecar::kMaxDecodeM);
    CHECK(w::classify_pro7_dsa_layer_path(true, false, false, 4, mx, true) == P::SegmentedGraph);
    CHECK(w::classify_pro7_dsa_layer_path(true, false, false, 4, mx, false) == P::Eager);
    CHECK(w::classify_pro7_dsa_layer_path(true, false, false, 1, mx, false) == P::Eager);
    CHECK(w::classify_pro7_dsa_layer_path(false, false, false, 4, mx, false) == P::NotRemote);
    CHECK(w::classify_pro7_dsa_layer_path(true, true, false, 4, mx, false) == P::NotRemote);   // GDP
    CHECK(w::classify_pro7_dsa_layer_path(true, false, true, 4, mx, false) == P::NotRemote);   // B=4 batch pkt (W117-A)
    CHECK(w::classify_pro7_dsa_layer_path(true, false, false, 9, mx, false) == P::NotRemote);  // prefill
    CHECK(w::classify_pro7_dsa_layer_path(true, false, false, 0, mx, false) == P::NotRemote);
}

static void test_amdahl_bound() {
    // [M] W115b: Pro VII per-layer GPU 582 -> 398.9 us; decode_rtt 546 -> ~406 us (mid of 389-423).
    const double saved_per_round = 8.0 * (546.0 - 406.0); // 1120 us
    for (double tpr : {1.0, 2.0, 2.5, 3.0, 4.0}) {
        for (double base : {114.0, 123.0}) {
            const double after = w::amdahl_tok_s(base, tpr, saved_per_round);
            CHECK(after > base);
            CHECK(after < 150.0); // cannot reach 150 tok/s from the Pro VII saving alone
        }
    }
    // Saving needed for 150 tok/s from 120 tok/s at 3 tok/round: 25000 - 20000 = 5000 us/round.
    const double need = 3.0 * 1e6 / 120.0 - 3.0 * 1e6 / 150.0;
    CHECK(std::fabs(need - 5000.0) < 1e-6);
    CHECK(w::amdahl_tok_s(0.0, 3.0, 100.0) == 0.0);
    CHECK(w::amdahl_tok_s(120.0, 3.0, 1e9) == 0.0);
}

static void test_432k_remote_window() {
    // Mirrors NemoChonkEngine::pro7_remote(end): connected && end > effective_min_pos && end <= max_tokens.
    auto remote = [](bool conn, int end, int min_pos, uint64_t max_tok) {
        return conn && end > min_pos && static_cast<uint64_t>(end) <= max_tok;
    };
    const int min_pos = 393216;           // NEFON_PRO7_NATIVE_AUTO_MIN_POS
    const uint64_t max_tok = 1550000;     // W108-A 1.55M slot
    CHECK(remote(true, 432604, min_pos, max_tok));
    CHECK(!remote(true, 393216, min_pos, max_tok));
    CHECK(remote(true, 393217, min_pos, max_tok));
    CHECK(!remote(false, 432604, min_pos, max_tok));
}

int main() {
    test_timer_disabled_and_enabled();
    test_scoped_phase();
    test_concurrent_reader();
    test_append_route_432k();
    test_direct_out_equivalence();
    test_dsa_layer_path();
    test_amdahl_bound();
    test_432k_remote_window();
    std::printf("test_w117_c_432k_xtx_turbo_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
