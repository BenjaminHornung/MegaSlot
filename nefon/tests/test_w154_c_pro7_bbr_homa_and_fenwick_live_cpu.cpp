// ============================================================================
// CPU-only unit test for Wave-154-C:
//   Pillar 1: Live opt-in wiring of W153-D BBRv1+CoDel + Homa SRPT pacing &
//             W153-B MstepAppendCoalescer in Pro7IpcClient (0% overhead when OFF,
//             exact 64-B AppendChunkHdr wire ABI preserved, <= 192-tok / <= 64 KiB
//             adaptive chunk cap under standing queue pressure > 400 us).
//   Pillar 2: Live opt-in 112.00 KiB SeqlockFenwickTree<14336> shadow accumulator
//             (exact uint64_t parity, 0 wrap-around at 9.7B+ hits, torn-read-free
//             concurrent snapshot_layer_totals()).
//
// Zero GPU calls; pure ISO C++20; clean under GCC ASan+UBSan and Clang -O3.
// ============================================================================

#include "nemochonk_pro7_ipc_client.hpp"
#include "nemochonk_w154_c_pro7_bbr_homa_and_fenwick_live.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace ps = hf::pro7_sidecar;
namespace p7 = hf::nemochonk::pro7_ipc;
namespace w153b = hf::nemochonk::w153b;
namespace w153c = hf::nemochonk::w153c;
namespace w153d = hf::nemochonk::w153d;
namespace w154c = hf::nemochonk::w154c;

static int g_checks = 0;
static int g_fails = 0;

#define CHECK(cond)                                                                          \
    do {                                                                                     \
        ++g_checks;                                                                          \
        if (!(cond)) {                                                                       \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);           \
            ++g_fails;                                                                       \
        }                                                                                    \
    } while (0)

// ============================================================================
// Part A: Static ABI, Geometry & Helper Invariants
// ============================================================================
static void test_static_invariants_and_helpers() {
    static_assert(sizeof(ps::AppendChunkHdr) == 64u);
    static_assert(sizeof(w153b::AppendChunkHdr) == 64u);
    static_assert(sizeof(ps::AppendChunkHdr) == sizeof(w153b::AppendChunkHdr));
    static_assert(w153c::SeqlockFenwickTree<14336>::kTreeBytes == 114688u);
    static_assert(w154c::FenwickExpertHitTracker<>::tree_bytes() == 112u * 1024u);
    static_assert(w154c::FenwickExpertHitTracker<>::total_experts() == 28u * 512u);
    static_assert(w154c::kP0PreemptiveChunkTokens <= 256u);

    const uint64_t p0_wire = ps::append_payload_bytes(w154c::kP0PreemptiveChunkTokens, 0u, false);
    CHECK(p0_wire == 60032ull);
    CHECK(p0_wire <= 65536ull);

    CHECK(w154c::classify_pro7_rpc(w154c::Pro7RpcKind::Decode, 8192u) ==
          w154c::Pro7RpcPriorityClass::P0SmallDecode);
    CHECK(w154c::classify_pro7_rpc(w154c::Pro7RpcKind::DiffCache, 4096u) ==
          w154c::Pro7RpcPriorityClass::P0SmallDecode);
    CHECK(w154c::classify_pro7_rpc(w154c::Pro7RpcKind::DiffCache, 131072u) ==
          w154c::Pro7RpcPriorityClass::P2DiffCache);
    CHECK(w154c::classify_pro7_rpc(w154c::Pro7RpcKind::Append, 1024ull * 1024ull) ==
          w154c::Pro7RpcPriorityClass::P3BulkAppend);
    CHECK(w154c::classify_pro7_rpc(w154c::Pro7RpcKind::Append, p0_wire) ==
          w154c::Pro7RpcPriorityClass::P1Control);

    CHECK(w154c::compute_adaptive_chunk_tokens(false, true, 5000.0) == 4096u);
    CHECK(w154c::compute_adaptive_chunk_tokens(true, false, 100.0) == 4096u);
    CHECK(w154c::compute_adaptive_chunk_tokens(true, false, 350.0) == 1024u);
    CHECK(w154c::compute_adaptive_chunk_tokens(true, false, 450.0) == w154c::kP0PreemptiveChunkTokens);
    CHECK(w154c::compute_adaptive_chunk_tokens(true, true, 50.0) == w154c::kP0PreemptiveChunkTokens);
}

// ============================================================================
// Part B: Deterministic BBRv1+CoDel + Homa SRPT + MstepCoalescer Observer
// ============================================================================
static void test_pacing_observer_codel_and_homa() {
    w154c::Pro7PacingObserver obs;
    // Default OFF: zero overhead, no-op observation.
    auto s0 = obs.snapshot();
    CHECK(!s0.bbr_codel_enabled);
    CHECK(!s0.homa_srpt_enabled);
    CHECK(!s0.mstep_coalesce_enabled);
    CHECK(s0.adaptive_chunk_tokens == 4096u);
    obs.observe_rpc(w154c::Pro7RpcKind::Append, 1024u * 1024u, 900.0, 1000.0);
    CHECK(obs.snapshot().observed_rpcs == 0u);
    CHECK(obs.adaptive_chunk_tokens() == 4096u);

    // Enable BBRv1+CoDel + Homa SRPT.
    obs.set_bbr_codel_enabled(true);
    obs.set_homa_srpt_enabled(true);
    CHECK(obs.any_enabled());

    // Fast P0 decode RPCs (< 400 us SLA).
    double now_us = 1000.0;
    for (int i = 0; i < 8; ++i) {
        obs.observe_rpc(w154c::Pro7RpcKind::Decode, 16384u, 280.0, now_us);
        now_us += 500.0;
    }
    auto s_fast = obs.snapshot();
    CHECK(s_fast.observed_rpcs == 8u);
    CHECK(s_fast.decode_rpcs == 8u);
    CHECK(s_fast.p0_rpcs == 8u);
    CHECK(s_fast.p0_sla_ok == 8u);
    CHECK(s_fast.p0_sla_miss == 0u);
    CHECK(s_fast.p0_sla_margin_us == 120.0);
    CHECK(s_fast.unscheduled_rpcs == 8u);
    CHECK(s_fast.est_bw_gbps > 0.0);
    CHECK(s_fast.min_rtt_us > 0.0 && s_fast.min_rtt_us <= 280.0);
    CHECK(s_fast.cwnd_bytes >= 65536u);
    CHECK(s_fast.adaptive_chunk_tokens == 4096u);
    CHECK(!s_fast.queue_pressure_active);

    // Drive sustained standing queue pressure (> 400 us sojourn) past CoDel 10 ms interval!
    for (int i = 0; i < 30; ++i) {
        obs.observe_rpc(w154c::Pro7RpcKind::Append, 1'280'000u, 950.0, now_us);
        now_us += 1000.0; // 30 ms total > 10 ms CoDel interval
    }
    auto s_press = obs.snapshot();
    CHECK(s_press.append_rpcs == 30u);
    CHECK(s_press.p3_rpcs == 30u);
    CHECK(s_press.queue_pressure_active);
    CHECK(s_press.codel_dropping);
    CHECK(s_press.codel_drop_events > 0u);
    CHECK(s_press.codel_throttles > 0u);
    CHECK(s_press.codel_pacing_mult < 1.0);
    CHECK(s_press.adaptive_chunk_tokens == w154c::kP0PreemptiveChunkTokens);
    CHECK(s_press.adaptive_chunk_tokens <= 256u);

    // Verify P0 SLA miss accounting.
    obs.observe_rpc(w154c::Pro7RpcKind::Decode, 16384u, 520.0, now_us);
    auto s_miss = obs.snapshot();
    CHECK(s_miss.p0_sla_miss == 1u);
    CHECK(s_miss.p0_sla_margin_us < 0.0);

    // Recovery after queue drains (sojourn < 400 us).
    obs.observe_rpc(w154c::Pro7RpcKind::Decode, 16384u, 290.0, now_us + 1000.0);
    auto s_rec = obs.snapshot();
    CHECK(!s_rec.codel_dropping);
    CHECK(!s_rec.queue_pressure_active);
    CHECK(s_rec.adaptive_chunk_tokens == 4096u);

    // Concurrent lock-free reader stress test while writer updates observer.
    obs.reset_state();
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> reads{0u};
    std::thread reader1([&]() {
        uint64_t prev_obs = 0u;
        while (!stop.load(std::memory_order_acquire)) {
            const auto snap = obs.snapshot();
            CHECK(snap.observed_rpcs >= prev_obs);
            prev_obs = snap.observed_rpcs;
            CHECK(snap.p0_sla_ok + snap.p0_sla_miss == snap.p0_rpcs);
            CHECK(std::isfinite(snap.est_bw_gbps) && std::isfinite(snap.min_rtt_us));
            CHECK(snap.adaptive_chunk_tokens >= 192u && snap.adaptive_chunk_tokens <= 4096u);
            reads.fetch_add(1u, std::memory_order_relaxed);
        }
    });
    std::thread reader2([&]() {
        while (!stop.load(std::memory_order_acquire)) {
            const auto snap = obs.snapshot();
            CHECK(snap.append_rpcs + snap.decode_rpcs + snap.diffcache_rpcs <= snap.observed_rpcs);
            reads.fetch_add(1u, std::memory_order_relaxed);
        }
    });
    double t = 0.0;
    for (int i = 0; i < 4000; ++i) {
        if ((i & 3) == 0) {
            obs.observe_rpc(w154c::Pro7RpcKind::Decode, 16384u, 260.0 + (i % 250), t);
        } else {
            obs.observe_rpc(w154c::Pro7RpcKind::Append, 1'048'576u, 320.0 + (i % 700), t);
        }
        t += 50.0;
    }
    stop.store(true, std::memory_order_release);
    reader1.join();
    reader2.join();
    CHECK(reads.load() > 10u);
    CHECK(obs.snapshot().observed_rpcs == 4000u);

    // MstepAppendCoalescer opt-in telemetry.
    obs.set_mstep_coalesce_enabled(true);
    obs.record_mstep_commit(4u, 4u, 2u, 0u, false);   // 16 drafted, 12 committed, 4 dropped, rollback!
    obs.record_mstep_commit(4u, 4u, 3u, 12u, true);   // 16 drafted, 16 committed, 0 dropped, flush!
    auto sm = obs.snapshot();
    CHECK(sm.mstep_coalesce_enabled);
    CHECK(sm.mstep_steps_observed == 2u);
    CHECK(sm.mstep_drafted_tokens == 32u);
    CHECK(sm.mstep_committed_tokens == 28u);
    CHECK(sm.mstep_speculative_dropped == 4u);
    CHECK(sm.mstep_truncates_eliminated == 32u); // 8 layers * 4 batch sequences
    CHECK(sm.mstep_coalesced_rpcs >= 1u);
    CHECK(sm.mstep_coalesced_wire_bytes > 0u);
}

// ============================================================================
// Part C: Live Pro7IpcClient + In-Memory /dev/shm Mock Sidecar Round-Trip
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
        posix_name = "/w154c_pro7_" + std::string(tag) + "_" +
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
    uint8_t* append_slab() const noexcept { return ptr + ps::Pro7ShmLayout::kAppendSlabOffset; }
    void cleanup() noexcept {
        if (ptr) { ::munmap(ptr, bytes); ptr = nullptr; }
        if (fd >= 0) { ::close(fd); fd = -1; }
        if (!unlinked && !posix_name.empty()) { (void)::shm_unlink(posix_name.c_str()); unlinked = true; }
    }
    ~TempShmSegment() { cleanup(); }
};

struct MockPro7Server {
    TempShmSegment& seg;
    ps::Pro7CmdRing* cmd_ring = nullptr;
    ps::Pro7RspRing* rsp_ring = nullptr;
    std::atomic<bool> stop{false};
    std::atomic<uint32_t> inject_append_delay_us{0u};
    std::atomic<uint32_t> inject_decode_delay_us{0u};
    std::vector<uint32_t> append_chunk_sizes;
    std::vector<uint32_t> append_past_lens;
    std::vector<uint8_t> captured_kv;
    std::atomic<uint64_t> append_count{0u};
    std::atomic<uint64_t> decode_count{0u};
    std::atomic<uint64_t> diffcache_count{0u};
    std::atomic<uint64_t> hdr_bad_count{0u};
    std::mutex rec_mu;
    std::thread thr;

    explicit MockPro7Server(TempShmSegment& s) : seg(s) {
        auto* hdr = seg.header();
        hdr->magic0 = ps::kShmMagic0;
        hdr->magic1 = ps::kShmMagic1;
        hdr->abi_ver = ps::kShmAbiVer;
        hdr->flags = ps::kPro7CapMultiSlot | ps::kPro7CapDiffCacheKv;
        hdr->arena_bytes = ps::kArenaBytes;
        hdr->max_ctx = 6'201'031ULL;
        hdr->k_pro = 0u;
        hdr->server_pid = static_cast<uint32_t>(::getpid());
        hdr->sidecar_pid = static_cast<uint32_t>(::getpid());
        hdr->shutdown_flag.store(0u, std::memory_order_relaxed);
        hdr->ready_flag.store(1u, std::memory_order_release);
        cmd_ring = seg.init_cmd_ring();
        rsp_ring = seg.init_rsp_ring();
        thr = std::thread([this]() { run(); });
    }
    ~MockPro7Server() {
        stop.store(true, std::memory_order_release);
        if (thr.joinable()) thr.join();
    }

    static void busy_wait_us(uint32_t us) noexcept {
        if (us == 0u) return;
        const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(us);
        while (std::chrono::steady_clock::now() < until) {
            std::this_thread::yield();
        }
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

            if (op == ps::Pro7Opcode::PingRttBench) {
                rsp.payload_bytes = cmd.payload_bytes;
                rsp.aux = cmd.aux;
            } else if (op == ps::Pro7Opcode::AppendKvChunk) {
                busy_wait_us(inject_append_delay_us.load(std::memory_order_relaxed));
                ps::AppendChunkHdr ahdr{};
                std::memcpy(&ahdr, seg.append_slab() + cmd.payload_offset, sizeof(ahdr));
                if (ahdr.n_tok != cmd.n_tokens || ahdr.n_skv != 0u) {
                    hdr_bad_count.fetch_add(1u, std::memory_order_relaxed);
                    rsp.status = static_cast<uint32_t>(ps::Pro7Status::BadDesc);
                } else {
                    std::lock_guard<std::mutex> lk(rec_mu);
                    append_chunk_sizes.push_back(ahdr.n_tok);
                    append_past_lens.push_back(cmd.past_len);
                    const uint8_t* kv_src = seg.append_slab() + cmd.payload_offset + sizeof(ahdr);
                    const size_t kv_bytes = static_cast<size_t>(ahdr.n_tok) * ps::kK4V2RowBytes;
                    captured_kv.insert(captured_kv.end(), kv_src, kv_src + kv_bytes);
                }
                append_count.fetch_add(1u, std::memory_order_relaxed);
                rsp.payload_bytes = 0u;
            } else if (op == ps::Pro7Opcode::DsaDecodeStep) {
                busy_wait_us(inject_decode_delay_us.load(std::memory_order_relaxed));
                const uint64_t rsp_b = ps::decode_rsp_bytes(cmd.n_tokens);
                std::memset(seg.qo_slab() + cmd.payload_offset, 0, static_cast<size_t>(rsp_b));
                rsp.payload_bytes = static_cast<uint32_t>(rsp_b);
                decode_count.fetch_add(1u, std::memory_order_relaxed);
            } else if (op == ps::Pro7Opcode::DiffCacheKvRefresh) {
                ps::Pro7DiffCacheKvHdr dh{};
                std::memcpy(&dh, seg.qo_slab() + cmd.payload_offset, sizeof(dh));
                rsp.payload_bytes = 0u;
                const uint32_t total_spans = dh.num_dirty_spans + dh.num_border_spans;
                rsp.aux = (total_spans << 16u) | (dh.total_refresh_tokens & 0xFFFFu);
                rsp.reserved = uint64_t{dh.total_refresh_tokens} * dh.num_layers * ps::kK4V2RowBytes;
                diffcache_count.fetch_add(1u, std::memory_order_relaxed);
            } else {
                rsp.status = static_cast<uint32_t>(ps::Pro7Status::BadDesc);
            }
            ps::sign_rsp(rsp);
            while (!rsp_ring->try_push(rsp) && !stop.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
        }
    }
};

static void test_pro7_client_live_pacing_and_wire_abi() {
    // 1. Default OFF: 4608 tokens split as [4096, 512] untouched, 0 observer activity.
    ::unsetenv("NEFON_OCULINK_BBR_CODEL_CTRL");
    ::unsetenv("NEFON_B4_HOMA_SRPT_SCHED");
    ::unsetenv("NEFON_PRO7_OCULINK_COALESCE_MSTEP");

    {
        TempShmSegment seg("off");
        CHECK(seg.ptr != nullptr);
        MockPro7Server srv(seg);
        p7::Pro7IpcClient client;
        CHECK(client.connect(seg.posix_name, 500u, 2500u));
        auto s0 = client.pro7_bbr_homa_stats();
        CHECK(!s0.bbr_codel_enabled && !s0.homa_srpt_enabled && !s0.mstep_coalesce_enabled);
        CHECK(client.pro7_adaptive_append_chunk_tokens() == 4096u);

        constexpr uint32_t kTotal = 4608u;
        std::vector<uint8_t> kv(static_cast<size_t>(kTotal) * ps::kK4V2RowBytes, 0x3Cu);
        std::vector<uint8_t> idx(static_cast<size_t>(kTotal) * ps::kIdxI4RowBytes, 0x5Au);
        srv.inject_append_delay_us.store(900u, std::memory_order_relaxed);
        CHECK(client.append_kv_rows_slot(0u, 0u, 0u, kTotal, kv.data(), idx.data()));
        {
            std::lock_guard<std::mutex> lk(srv.rec_mu);
            CHECK(srv.append_chunk_sizes.size() == 2u);
            if (srv.append_chunk_sizes.size() == 2u) {
                CHECK(srv.append_chunk_sizes[0] == 4096u);
                CHECK(srv.append_chunk_sizes[1] == 512u);
            }
        }
        CHECK(client.pro7_bbr_homa_stats().observed_rpcs == 0u);
        CHECK(srv.hdr_bad_count.load() == 0u);
        client.disconnect(false);
    }

    // 2. Opt-in ON via env vars: standing queue pressure (> 400 us) caps chunks to 192 tokens (<= 256, <= 64 KiB)!
    ::setenv("NEFON_OCULINK_BBR_CODEL_CTRL", "1", 1);
    ::setenv("NEFON_B4_HOMA_SRPT_SCHED", "1", 1);
    ::setenv("NEFON_PRO7_OCULINK_COALESCE_MSTEP", "1", 1);

    {
        TempShmSegment seg("on");
        CHECK(seg.ptr != nullptr);
        MockPro7Server srv(seg);
        p7::Pro7IpcClient client;
        CHECK(client.connect(seg.posix_name, 500u, 2500u));
        auto s_conn = client.pro7_bbr_homa_stats();
        CHECK(s_conn.bbr_codel_enabled && s_conn.homa_srpt_enabled && s_conn.mstep_coalesce_enabled);

        // Fast DsaDecodeStep RPC (P0).
        std::vector<float> q(16u * 256u, 0.25f);
        std::vector<float> w(4u, 0.25f);
        std::vector<float> out_o(16u * 256u, 0.0f);
        std::vector<float> out_lse(16u, 0.0f);
        CHECK(client.attend_remote_dsa_slot(0u, 0u, 1u, q.data(), w.data(), 1024u, out_o.data(), out_lse.data()));

        // Op 20 DiffCacheKvRefresh RPC.
        ps::Pro7DiffSpan span{};
        span.token_pos = 0u;
        span.count = 32u;
        span.span_flags = ps::kDiffSpanFlagDirty;
        hf::nemochonk::w152b::Pro7DiffCacheRefreshRequest dreq{};
        dreq.slot_id = 0u;
        dreq.layer = 0u;
        dreq.base_kv_pos = 0u;
        dreq.window_len = 256u;
        dreq.block_size = 64u;
        dreq.spans = &span;
        dreq.n_spans = 1u;
        hf::nemochonk::w152b::Pro7DiffCacheRefreshResult dres{};
        CHECK(client.diffcache_kv_refresh_slot(dreq, &dres, false));

        // Append 4608 unique-byte rows under 900 us standing pressure -> chunk 0 = 4096,
        // triggers pressure (> 400 us sojourn), remaining 512 sliced as [192, 192, 128]!
        constexpr uint32_t kTotal = 4608u;
        std::vector<uint8_t> kv(static_cast<size_t>(kTotal) * ps::kK4V2RowBytes);
        for (size_t i = 0; i < kv.size(); ++i) kv[i] = static_cast<uint8_t>((i * 31u + 7u) & 0xFFu);
        std::vector<uint8_t> idx(static_cast<size_t>(kTotal) * ps::kIdxI4RowBytes, 0xA5u);

        srv.inject_append_delay_us.store(900u, std::memory_order_relaxed);
        CHECK(client.append_kv_rows_slot(0u, 0u, 0u, kTotal, kv.data(), idx.data()));
        {
            std::lock_guard<std::mutex> lk(srv.rec_mu);
            CHECK(srv.append_chunk_sizes.size() == 4u);
            if (srv.append_chunk_sizes.size() == 4u) {
                CHECK(srv.append_chunk_sizes[0] == 4096u);
                CHECK(srv.append_chunk_sizes[1] == 192u);
                CHECK(srv.append_chunk_sizes[2] == 192u);
                CHECK(srv.append_chunk_sizes[3] == 128u);
                CHECK(srv.append_past_lens[0] == 0u);
                CHECK(srv.append_past_lens[1] == 4096u);
                CHECK(srv.append_past_lens[2] == 4288u);
                CHECK(srv.append_past_lens[3] == 4480u);
            }
            CHECK(srv.captured_kv.size() == kv.size());
            CHECK(std::memcmp(srv.captured_kv.data(), kv.data(), kv.size()) == 0);
        }
        CHECK(srv.hdr_bad_count.load() == 0u);

        // Verify live lock-free telemetry snapshot.
        auto st = client.pro7_bbr_homa_stats();
        CHECK(st.decode_rpcs == 1u);
        CHECK(st.diffcache_rpcs == 1u);
        CHECK(st.append_rpcs == 4u);
        CHECK(st.p0_rpcs >= 2u);
        CHECK(st.p3_rpcs >= 1u);
        CHECK(st.queue_pressure_active);
        CHECK(st.adaptive_chunk_tokens == w154c::kP0PreemptiveChunkTokens);
        CHECK(st.pressure_capped_chunks == 3u);
        CHECK(st.est_bw_gbps > 0.0);
        CHECK(st.min_rtt_us > 0.0);
        CHECK(st.cwnd_bytes >= 65536u);

        // Record M-step speculative commit via Pro7IpcClient.
        client.record_pro7_mstep_commit(2u, 4u, 2u, 0u, true);
        auto sm = client.pro7_bbr_homa_stats();
        CHECK(sm.mstep_steps_observed == 1u);
        CHECK(sm.mstep_committed_tokens == 6u);
        CHECK(sm.mstep_speculative_dropped == 2u);
        CHECK(sm.mstep_truncates_eliminated == 16u);
        CHECK(sm.mstep_coalesced_rpcs == 1u);

        client.disconnect(false);
    }

    ::unsetenv("NEFON_OCULINK_BBR_CODEL_CTRL");
    ::unsetenv("NEFON_B4_HOMA_SRPT_SCHED");
    ::unsetenv("NEFON_PRO7_OCULINK_COALESCE_MSTEP");
}
#endif

// ============================================================================
// Part D: Live 112.00 KiB SeqlockFenwickTree<14336> Parity, 9.7B+ & SWMR Test
// ============================================================================
static void test_fenwick_tracker_parity_overflow_and_swmr() {
    auto tracker = std::make_unique<w154c::FenwickExpertHitTracker<>>();
    std::vector<uint64_t> legacy(w154c::kDefaultTotalMoeExperts, 0u);

    CHECK(tracker->tree_bytes() == 114688u);
    CHECK(tracker->total_experts() == 14336u);

    // Fail-closed bounds checks.
    CHECK(!tracker->record_hit(28u, 0u, 1u));
    CHECK(!tracker->record_hit(0u, 512u, 1u));
    CHECK(!tracker->record_hit(0u, 0u, 0u));
    CHECK(tracker->layer_hit_sum(28u) == 0u);
    CHECK(tracker->expert_hit_count(28u, 0u) == 0u);

    // 1. Single record_hit across all 28 layers.
    for (std::size_t l = 0; l < 28u; ++l) {
        const std::size_t e = (l * 19u + 7u) % 512u;
        const uint64_t d = static_cast<uint64_t>(l + 3u);
        CHECK(tracker->record_hit(l, e, d));
        legacy[l * 512u + e] += d;
    }

    // 2. M=1 batch flush (includes invalid -1 and 512 IDs to verify fail-closed filtering).
    const int32_t m1_ids[] = {0, 5, 5, 127, 511, -1, 512, 256};
    CHECK(tracker->record_batch_hits(3u, m1_ids, sizeof(m1_ids) / sizeof(m1_ids[0]), 1u) == 6u);
    for (int32_t e : m1_ids) {
        if (e >= 0 && e < 512) legacy[3u * 512u + static_cast<std::size_t>(e)] += 1u;
    }

    // 3. M>1 grouped verify/prefill counts flush.
    std::array<int, 512> counts{};
    counts[2] = 17;
    counts[100] = 42;
    counts[511] = 9;
    const int hit_list[] = {2, 100, 511, -5, 999};
    CHECK(tracker->record_layer_counts(14u, counts.data(), hit_list, 5u) == 3u);
    legacy[14u * 512u + 2u] += 17u;
    legacy[14u * 512u + 100u] += 42u;
    legacy[14u * 512u + 511u] += 9u;

    // 4. Bit-for-bit parity check across every layer, expert, and snapshot_layer_totals()!
    uint64_t expected_total = 0u;
    const auto snap = tracker->snapshot_layer_totals();
    for (std::size_t l = 0; l < 28u; ++l) {
        uint64_t expected_layer = 0u;
        for (std::size_t e = 0; e < 512u; ++e) {
            expected_layer += legacy[l * 512u + e];
            if (legacy[l * 512u + e] != 0u) {
                CHECK(tracker->expert_hit_count(l, e) == legacy[l * 512u + e]);
            }
        }
        CHECK(tracker->layer_hit_sum(l) == expected_layer);
        CHECK(snap[l] == expected_layer);
        expected_total += expected_layer;
    }
    CHECK(tracker->total_hits() == expected_total);

    // 5. 9.7B+ hits test (zero 32-bit wrap-around!).
    tracker->reset();
    CHECK(tracker->total_hits() == 0u);
    constexpr uint64_t kHugePerLayer = 350'000'000ULL; // 28 * 350M = 9.8B > 9.7B > 2^32!
    for (std::size_t l = 0; l < 28u; ++l) {
        CHECK(tracker->record_hit(l, l * 7u, kHugePerLayer));
    }
    CHECK(tracker->total_hits() == 28ULL * kHugePerLayer);
    const auto huge_snap = tracker->snapshot_layer_totals();
    for (std::size_t l = 0; l < 28u; ++l) {
        CHECK(huge_snap[l] == kHugePerLayer);
    }

    // 6. Concurrent SWMR torn-read-free stress test (1 writer + 2 lock-free readers).
    tracker->reset();
    std::atomic<bool> stop{false};
    std::atomic<int> readers_started{0};
    std::atomic<uint64_t> reader_snaps{0u};
    auto reader_fn = [&]() {
        readers_started.fetch_add(1, std::memory_order_release);
        uint64_t prev_total = 0u;
        while (!stop.load(std::memory_order_acquire)) {
            uint64_t retries = 0u;
            const auto lsnap = tracker->snapshot_layer_totals(&retries);
            uint64_t sum = 0u;
            for (uint64_t v : lsnap) sum += v;
            CHECK(sum >= prev_total);
            prev_total = sum;
            // Also verify direct total_hits() is >= epoch sum (monotone writer).
            CHECK(tracker->total_hits() >= sum);
            reader_snaps.fetch_add(1u, std::memory_order_relaxed);
        }
    };
    std::thread r1(reader_fn);
    std::thread r2(reader_fn);
    while (readers_started.load(std::memory_order_acquire) < 2) {
        std::this_thread::yield();
    }

    uint64_t written_total = 0u;
    for (uint64_t step = 0; step < 5000u; ++step) {
        std::array<w154c::FenwickExpertHitTracker<>::Update, 4> batch{};
        for (std::size_t k = 0; k < 4u; ++k) {
            const std::size_t l = static_cast<std::size_t>((step * 5u + k * 7u) % 28u);
            const std::size_t e = static_cast<std::size_t>((step * 37u + k * 13u) % 512u);
            batch[k] = {w154c::FenwickExpertHitTracker<>::flat_index(l, e), k + 1u};
            written_total += (k + 1u);
        }
        CHECK(tracker->record_batch_updates(batch.data(), batch.size()) == batch.size());
        if ((step & 63u) == 0u) std::this_thread::yield();
    }
    while (reader_snaps.load(std::memory_order_relaxed) < 20u) {
        std::this_thread::yield();
    }
    stop.store(true, std::memory_order_release);
    r1.join();
    r2.join();

    CHECK(reader_snaps.load() >= 20u);
    CHECK(tracker->total_hits() == written_total);
    const auto final_snap = tracker->snapshot_layer_totals();
    uint64_t final_sum = 0u;
    for (uint64_t v : final_snap) final_sum += v;
    CHECK(final_sum == written_total);
}

int main() {
    test_static_invariants_and_helpers();
    test_pacing_observer_codel_and_homa();
#if defined(__linux__)
    test_pro7_client_live_pacing_and_wire_abi();
#endif
    test_fenwick_tracker_parity_overflow_and_swmr();

    std::printf("[W154-C] checks=%d fails=%d\n", g_checks, g_fails);
    return (g_fails == 0) ? 0 : 1;
}
