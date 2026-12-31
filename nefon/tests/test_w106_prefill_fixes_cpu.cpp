// ============================================================================
// Wave-106: Prefill Fixes Standalone C++20 Unit Tests (0% GPU, ASan+UBSan)
//
// Covers:
//   1. settings_registry.hpp uniqueness + safe defaults for all new W106 knobs
//   2. Fix 1: NEFON_PRO7_STREAM_MIN_TOKENS helper, namespace integrity
//      (pack_kv256 inside hf::nemochonk::pro7_ipc), and real POSIX SHM mock
//      sidecar loopback exercising non-blocking final-chunk upload after
//      Token-0 logits, join before first decode RPC, cancel unwind guard,
//      reset/truncate/prefix-restore serialization, and fail-closed disconnect
//   3. Fix 2: hf::nemochonk::v4_tail_snap::plan() edge cases + ladder_drain split
//   4. Fix 3: graph_any_order.hpp kMoeBranchScratchMinCapBytes (72 MiB + 4 KiB),
//      PREFILL_CHUNK=1024 (92.5 MiB) coexistence, alignment sweep [0..4095],
//      and RegionTable split/affinity tagging disjointness
//
// Compile & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined
//       -Inefon/include -Inefon/pro7_sidecar
//       nefon/tests/test_w106_prefill_fixes_cpu.cpp -pthread -lrt -o /tmp/test_w106
// ============================================================================

#include "graph_any_order.hpp"
#include "nemochonk_pro7_ipc_client.hpp"
#include "nemochonk_v4_tail_snap_align.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_set>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* expr, int line) noexcept {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

// ---------------------------------------------------------------------------
// Suite 1: settings_registry.hpp uniqueness & safe defaults
// ---------------------------------------------------------------------------
void test_settings_registry() {
    const auto& reg = hf::settings::registry();
    CHECK(!reg.empty());

    std::unordered_set<std::string> seen;
    int dupes = 0;
    const hf::settings::Spec* s_pro7_stream = nullptr;
    const hf::settings::Spec* s_pro7_min = nullptr;
    const hf::settings::Spec* s_v4_snap = nullptr;
    const hf::settings::Spec* s_level_order = nullptr;

    for (const auto& sp : reg) {
        const std::string name(sp.name);
        if (!seen.insert(name).second) {
            ++dupes;
            std::fprintf(stderr, "[FAIL] duplicate settings_registry key: %s\n", sp.name);
        }
        if (name == "NEFON_PRO7_STREAM_PREFILL") s_pro7_stream = &sp;
        if (name == "NEFON_PRO7_STREAM_MIN_TOKENS") s_pro7_min = &sp;
        if (name == "NEFON_V4_TAIL_SNAP_ALIGN") s_v4_snap = &sp;
        if (name == "NEFON_GRAPH_LEVEL_ORDER") s_level_order = &sp;
    }
    CHECK(dupes == 0);

    CHECK(s_pro7_stream != nullptr);
    if (s_pro7_stream) {
        CHECK(s_pro7_stream->type == hf::settings::Type::Bool);
        CHECK(std::string(s_pro7_stream->default_value) == "0");
    }

    CHECK(s_pro7_min != nullptr);
    if (s_pro7_min) {
        CHECK(s_pro7_min->type == hf::settings::Type::Int);
        CHECK(std::string(s_pro7_min->default_value) == "-1");
        CHECK(s_pro7_min->has_range);
        CHECK(s_pro7_min->min_value == -1.0);
        CHECK(s_pro7_min->max_value == 8388608.0);
    }

    CHECK(s_v4_snap != nullptr);
    if (s_v4_snap) {
        CHECK(s_v4_snap->type == hf::settings::Type::Int);
        CHECK(std::string(s_v4_snap->default_value) == "0");
        CHECK(s_v4_snap->has_range);
        CHECK(s_v4_snap->min_value == 0.0);
        CHECK(s_v4_snap->max_value == 16384.0);
    }

    CHECK(s_level_order != nullptr);
    if (s_level_order) {
        CHECK(s_level_order->type == hf::settings::Type::Bool);
        CHECK(std::string(s_level_order->default_value) == "0");
    }
}

// ---------------------------------------------------------------------------
// Suite 2: Fix 1 — Pro7 stream threshold + namespace + async loopback IPC
// ---------------------------------------------------------------------------
struct MockShmSidecar {
    std::string path;
    int fd = -1;
    uint8_t* ptr = nullptr;
    size_t bytes = hf::pro7_sidecar::Pro7ShmLayout::kTotalBytes;
    hf::pro7_sidecar::Pro7ShmHeader* hdr = nullptr;
    hf::pro7_sidecar::Pro7CmdRing* cmd_ring = nullptr;
    hf::pro7_sidecar::Pro7RspRing* rsp_ring = nullptr;
    uint8_t* qo_slab = nullptr;
    std::atomic<bool> stop{false};
    std::atomic<bool> gate_append{false};
    std::atomic<bool> append_entered{false};
    std::atomic<bool> release_append{true};
    std::atomic<bool> fail_append{false};
    std::atomic<uint32_t> append_count{0};
    std::atomic<uint32_t> reset_count{0};
    std::atomic<uint32_t> decode_count{0};
    std::atomic<uint32_t> max_concurrent_ops{0};
    std::atomic<bool> saw_append_after_reset{false};
    std::atomic<bool> saw_decode_while_append_gated{false};
    std::thread srv;

    bool start() {
        path = "/dev/shm/megaslot_w106_test_" + std::to_string(::getpid()) + "_" +
               std::to_string(reinterpret_cast<uintptr_t>(this));
        fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_EXCL, 0600);
        if (fd < 0) return false;
        if (::ftruncate(fd, static_cast<off_t>(bytes)) != 0) return false;
        void* p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (p == MAP_FAILED) return false;
        ptr = static_cast<uint8_t*>(p);
        std::memset(ptr, 0, bytes);

        hdr = reinterpret_cast<hf::pro7_sidecar::Pro7ShmHeader*>(
            ptr + hf::pro7_sidecar::Pro7ShmLayout::kHeaderOffset);
        cmd_ring = reinterpret_cast<hf::pro7_sidecar::Pro7CmdRing*>(
            ptr + hf::pro7_sidecar::Pro7ShmLayout::kCmdRingOffset);
        rsp_ring = reinterpret_cast<hf::pro7_sidecar::Pro7RspRing*>(
            ptr + hf::pro7_sidecar::Pro7ShmLayout::kRspRingOffset);
        qo_slab = ptr + hf::pro7_sidecar::Pro7ShmLayout::kQoSlabOffset;

        hdr->magic0 = hf::pro7_sidecar::kShmMagic0;
        hdr->magic1 = hf::pro7_sidecar::kShmMagic1;
        hdr->abi_ver = hf::pro7_sidecar::kShmAbiVer;
        hdr->arena_bytes = 16ull * hf::pro7_sidecar::kGiB;
        hdr->max_ctx = 65536ull;
        hdr->k_pro = 0u;
        hdr->shutdown_flag.store(0u, std::memory_order_release);
        hdr->ready_flag.store(1u, std::memory_order_release);

        srv = std::thread([this]() { run(); });
        return true;
    }

    void shutdown() {
        stop.store(true, std::memory_order_release);
        if (hdr) hdr->shutdown_flag.store(1u, std::memory_order_release);
        if (srv.joinable()) srv.join();
        if (ptr) {
            ::munmap(ptr, bytes);
            ptr = nullptr;
        }
        hdr = nullptr;
        cmd_ring = nullptr;
        rsp_ring = nullptr;
        qo_slab = nullptr;
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
        if (!path.empty()) {
            ::unlink(path.c_str());
            path.clear();
        }
    }

    ~MockShmSidecar() { shutdown(); }

    void run() {
        while (!stop.load(std::memory_order_acquire)) {
            hf::pro7_sidecar::Pro7CmdDesc cmd{};
            if (!cmd_ring->try_pop(cmd)) {
                std::this_thread::yield();
                continue;
            }
            hf::pro7_sidecar::Pro7RspDesc rsp{};
            rsp.seq = cmd.seq;
            rsp.layer = cmd.layer;
            rsp.payload_offset = cmd.payload_offset;
            rsp.aux = cmd.aux;
            rsp.status = static_cast<uint32_t>(hf::pro7_sidecar::Pro7Status::Ok);

            const auto op = static_cast<hf::pro7_sidecar::Pro7Opcode>(cmd.opcode);
            if (op == hf::pro7_sidecar::Pro7Opcode::PingRttBench) {
                rsp.payload_bytes = cmd.payload_bytes;
            } else if (op == hf::pro7_sidecar::Pro7Opcode::AppendKvChunk) {
                append_count.fetch_add(1u, std::memory_order_relaxed);
                if (gate_append.load(std::memory_order_acquire)) {
                    append_entered.store(true, std::memory_order_release);
                    while (!release_append.load(std::memory_order_acquire) &&
                           !stop.load(std::memory_order_acquire)) {
                        std::this_thread::sleep_for(std::chrono::microseconds(200));
                    }
                }
                if (fail_append.load(std::memory_order_acquire)) {
                    rsp.status = static_cast<uint32_t>(hf::pro7_sidecar::Pro7Status::BadDesc);
                }
                rsp.payload_bytes = 0u;
            } else if (op == hf::pro7_sidecar::Pro7Opcode::ResetSeq) {
                reset_count.fetch_add(1u, std::memory_order_relaxed);
                rsp.payload_bytes = 0u;
            } else if (op == hf::pro7_sidecar::Pro7Opcode::DsaDecodeStep) {
                if (gate_append.load(std::memory_order_acquire) &&
                    !release_append.load(std::memory_order_acquire)) {
                    saw_decode_while_append_gated.store(true, std::memory_order_release);
                }
                decode_count.fetch_add(1u, std::memory_order_relaxed);
                const uint64_t rsp_bytes = hf::pro7_sidecar::decode_rsp_bytes(cmd.n_tokens);
                uint8_t* out = qo_slab + cmd.payload_offset;
                std::memset(out, 0, static_cast<size_t>(rsp_bytes));
                const float lse_val = 1.0f;
                const size_t lse_off = static_cast<size_t>(hf::pro7_sidecar::decode_attn_out_bytes(cmd.n_tokens));
                for (size_t i = 0; i < static_cast<size_t>(cmd.n_tokens) * hf::pro7_sidecar::kQHeads; ++i) {
                    std::memcpy(out + lse_off + i * sizeof(float), &lse_val, sizeof(float));
                }
                rsp.payload_bytes = static_cast<uint32_t>(rsp_bytes);
            }
            hf::pro7_sidecar::sign_rsp(rsp);
            while (!rsp_ring->try_push(rsp) && !stop.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
        }
    }
};

// Minimal mirror of the engine's Wave-106 async upload state machine.
struct UploadHarness {
    hf::nemochonk::pro7_ipc::Pro7IpcClient client;
    std::array<uint32_t, hf::pro7_sidecar::kDsaLayers> synced_rows{};
    std::thread upload_thread;
    std::vector<uint8_t> kv_buf;
    std::vector<uint8_t> idx_buf;

    UploadHarness(uint32_t max_rows)
        : kv_buf(size_t(hf::pro7_sidecar::kDsaLayers) * max_rows * 256u, 0x5Au),
          idx_buf(size_t(hf::pro7_sidecar::kDsaLayers) * max_rows * hf::pro7_sidecar::kIdxI4RowBytes, 0x33u) {}

    void join_upload() noexcept {
        if (upload_thread.joinable()) {
            try { upload_thread.join(); } catch (...) {}
        }
    }

    ~UploadHarness() {
        join_upload();
        client.disconnect(false);
    }

    void start_upload(uint32_t end_pos) {
        join_upload();
        auto fn = [this, end_pos]() noexcept {
            try {
                const size_t kv_layer = (kv_buf.size() / hf::pro7_sidecar::kDsaLayers);
                const size_t idx_layer = (idx_buf.size() / hf::pro7_sidecar::kDsaLayers);
                for (uint32_t l = 0; l < hf::pro7_sidecar::kDsaLayers; ++l) {
                    const uint32_t start = synced_rows[l];
                    if (start >= end_pos) continue;
                    const uint32_t cnt = end_pos - start;
                    if (!client.append_kv_rows(
                            l, start, cnt,
                            kv_buf.data() + size_t(l) * kv_layer + size_t(start) * 256u,
                            idx_buf.data() + size_t(l) * idx_layer + size_t(start) * hf::pro7_sidecar::kIdxI4RowBytes,
                            256u)) {
                        client.disconnect(false);
                        break;
                    }
                    synced_rows[l] = end_pos;
                }
            } catch (...) {
                client.disconnect(false);
            }
        };
        upload_thread = std::thread(std::move(fn));
    }
};

struct CancelledSentinel {};

void test_fix1_pro7_stream_and_async() {
    using namespace hf::nemochonk::pro7_ipc;

    // 1. Threshold helper checks
    CHECK(effective_stream_min_tokens(-1, 0) == 0);
    CHECK(effective_stream_min_tokens(-1, 2048) == 2048);
    CHECK(effective_stream_min_tokens(-1, 24576) == 24576);
    CHECK(effective_stream_min_tokens(-1, 131072) == 131072);
    CHECK(effective_stream_min_tokens(0, 24576) == 0);
    CHECK(effective_stream_min_tokens(24576, 0) == 24576);
    CHECK(effective_stream_min_tokens(4096, 131072) == 4096);
    CHECK(effective_stream_min_tokens(8388608, 2048) == 8388608);

    // 2. Namespace integrity: pack_kv256 must still reside inside hf::nemochonk::pro7_ipc
    std::array<uint8_t, 256> src{};
    for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<uint8_t>(i);
    std::array<uint8_t, 240> dst{};
    hf::nemochonk::pro7_ipc::pack_kv256(dst.data(), src.data(), 1u);
    CHECK(std::memcmp(dst.data(), src.data(), 240u) == 0);

    // 3. Real POSIX SHM loopback: non-blocking final-chunk upload after Token-0 logits
    MockShmSidecar srv;
    CHECK(srv.start());
    if (!srv.ptr) return;

    {
        UploadHarness h(128u);
        CHECK(h.client.connect(srv.path, 500u));

        // Gate AppendKvChunk on the mock sidecar so we prove start_upload() returns BEFORE append finishes.
        srv.append_entered.store(false, std::memory_order_release);
        srv.release_append.store(false, std::memory_order_release);
        srv.gate_append.store(true, std::memory_order_release);

        const uint32_t target_rows = 64u;
        h.start_upload(target_rows);

        // Wait until sidecar is inside the gated append RPC (proving background thread ran without blocking caller).
        const auto wait_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (!srv.append_entered.load(std::memory_order_acquire) &&
               std::chrono::steady_clock::now() < wait_deadline) {
            std::this_thread::yield();
        }
        CHECK(srv.append_entered.load(std::memory_order_acquire));
        CHECK(h.upload_thread.joinable());

        // Simulate Token-0 return having already happened while append is still in flight;
        // launch a decode thread that joins first before issuing attend_remote_dsa().
        std::atomic<bool> decode_done{false};
        std::atomic<bool> decode_ok{false};
        std::thread dec_th([&]() {
            h.join_upload();  // exact contract of pro7_try_attend_and_merge_decode_layer()
            for (uint32_t sr : h.synced_rows) {
                CHECK(sr == target_rows);
            }
            std::vector<float> qa(hf::pro7_sidecar::kQHeads * hf::pro7_sidecar::kHeadDim, 0.0f);
            std::vector<float> wp(hf::pro7_sidecar::kIdxHeads, 0.25f);
            std::vector<float> out_o(hf::pro7_sidecar::kQHeads * hf::pro7_sidecar::kHeadDim, 0.0f);
            std::vector<float> out_lse(hf::pro7_sidecar::kQHeads, 0.0f);
            const bool ok = h.client.attend_remote_dsa(0u, 1u, qa.data(), wp.data(), target_rows,
                                                       out_o.data(), out_lse.data(), nullptr, 64u, 0u);
            decode_ok.store(ok, std::memory_order_release);
            decode_done.store(true, std::memory_order_release);
        });

        // While append is gated, decode must stay blocked on join_upload() and never enter sidecar.
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        CHECK(!decode_done.load(std::memory_order_acquire));
        CHECK(!srv.saw_decode_while_append_gated.load(std::memory_order_acquire));

        // Release append: all 8 layers complete, then decode completes cleanly.
        srv.release_append.store(true, std::memory_order_release);
        dec_th.join();
        CHECK(decode_done.load(std::memory_order_acquire));
        CHECK(decode_ok.load(std::memory_order_acquire));
        CHECK(srv.append_count.load(std::memory_order_relaxed) == hf::pro7_sidecar::kDsaLayers);
        CHECK(srv.decode_count.load(std::memory_order_relaxed) == 1u);

        // 4. Cancel unwind guard: exception thrown while upload is in flight joins cleanly.
        srv.append_entered.store(false, std::memory_order_release);
        srv.release_append.store(false, std::memory_order_release);
        srv.gate_append.store(true, std::memory_order_release);
        bool caught = false;
        std::atomic<bool> releaser_done{false};
        std::thread releaser([&]() {
            const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(2);
            while (!srv.append_entered.load(std::memory_order_acquire) &&
                   std::chrono::steady_clock::now() < dl) {
                std::this_thread::yield();
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            srv.release_append.store(true, std::memory_order_release);
            releaser_done.store(true, std::memory_order_release);
        });
        try {
            const int uncaught0 = std::uncaught_exceptions();
            struct Pro7UnwindGuard {
                UploadHarness& uh;
                int uncaught;
                ~Pro7UnwindGuard() noexcept {
                    if (std::uncaught_exceptions() > uncaught) uh.join_upload();
                }
            } guard{h, uncaught0};
            h.start_upload(96u);
            throw CancelledSentinel{};
        } catch (const CancelledSentinel&) {
            caught = true;
        }
        releaser.join();
        CHECK(caught);
        CHECK(releaser_done.load(std::memory_order_acquire));
        CHECK(!h.upload_thread.joinable());
        for (uint32_t sr : h.synced_rows) CHECK(sr == 96u);

        // 5. Reset/truncate/restore serialization: join completes before reset_sequence().
        srv.gate_append.store(false, std::memory_order_release);
        h.start_upload(128u);
        h.join_upload();
        CHECK(h.client.reset_sequence());
        h.synced_rows.fill(0u);
        CHECK(srv.reset_count.load(std::memory_order_relaxed) == 1u);

        // 6. Fail-closed append error disconnects client without terminating.
        srv.fail_append.store(true, std::memory_order_release);
        h.start_upload(32u);
        h.join_upload();
        CHECK(!h.client.connected());
        CHECK(h.synced_rows[0] == 0u);
    }

    srv.shutdown();
}

// ---------------------------------------------------------------------------
// Suite 3: Fix 2 — V4 tail snap align planner & ladder_drain split
// ---------------------------------------------------------------------------
void test_fix2_v4_tail_snap_and_ladder_drain() {
    using hf::nemochonk::v4_tail_snap::plan;

    // Default off (min_tail_tokens == 0)
    {
        const auto p = plan(0, 576, 320, 512, true, 256, 0);
        CHECK(p.v4_tail_start == 320 && !p.aligned);
    }
    // Invalid scratch rows / no snap target
    {
        const auto p1 = plan(0, 576, 320, 512, true, 0, 64);
        CHECK(p1.v4_tail_start == 320 && !p1.aligned);
        const auto p2 = plan(0, 576, 320, 512, false, 256, 64);
        CHECK(p2.v4_tail_start == 320 && !p2.aligned);
    }
    // Exact 256 boundary or prompt shorter than 256
    {
        const auto p1 = plan(0, 512, 256, 512, true, 256, 64);
        CHECK(p1.v4_tail_start == 256 && !p1.aligned);
        const auto p2 = plan(0, 100, 0, 0, true, 256, 64);
        CHECK(p2.v4_tail_start == 0 && !p2.aligned);
    }
    // Already at or past boundary
    {
        const auto p1 = plan(0, 600, 512, 512, true, 256, 64);
        CHECK(p1.v4_tail_start == 512 && !p1.aligned);
        const auto p2 = plan(0, 600, 520, 512, true, 256, 64);
        CHECK(p2.v4_tail_start == 520 && !p2.aligned);
    }
    // 576-token prompt (tail=256 -> v4_tail_start=320, final_aligned=512, tail_after=64)
    {
        const auto p1 = plan(0, 576, 320, 512, true, 256, 64);
        CHECK(p1.v4_tail_start == 512 && p1.aligned);
        const auto p2 = plan(0, 576, 320, 512, true, 256, 128);
        CHECK(p2.v4_tail_start == 320 && !p2.aligned);
    }
    // 441-token prompt (Wave-62 reset v4_tail_start=0, final_aligned=256, tail_after=185)
    {
        const auto p1 = plan(0, 441, 0, 256, true, 256, 128);
        CHECK(p1.v4_tail_start == 256 && p1.aligned);
        const auto p2 = plan(0, 441, 0, 256, true, 256, 186);
        CHECK(p2.v4_tail_start == 0 && !p2.aligned);
    }
    // 10,826-token prompt (v4_tail_start=10570, final_aligned=10752, tail_after=74)
    {
        const auto p1 = plan(0, 10826, 10570, 10752, true, 256, 64);
        CHECK(p1.v4_tail_start == 10752 && p1.aligned);
        const auto p2 = plan(0, 10826, 10570, 10752, true, 256, 128);
        CHECK(p2.v4_tail_start == 10570 && !p2.aligned);
    }
    // Tail exceeds v4_scratch_rows -> must decline
    {
        const auto p = plan(0, 511, 0, 256, true, 200, 128);
        CHECK(p.v4_tail_start == 0 && !p.aligned);
    }
    // Incremental prefill (cur_pos > 0)
    {
        const auto p1 = plan(256, 700, 444, 512, true, 256, 128);
        CHECK(p1.v4_tail_start == 512 && p1.aligned);
        const auto p2 = plan(512, 700, 512, 512, true, 256, 64);
        CHECK(p2.v4_tail_start == 512 && !p2.aligned);
    }

    // ladder_drain telemetry split clamp contract (matches eval_prefill_impl timed_prefix_save)
    auto split_ms = [](double total, double raw_drain) {
        const double drain = std::clamp(raw_drain, 0.0, total);
        return std::pair<double, double>{total - drain, drain};
    };
    {
        const auto [lad, dr] = split_ms(140.0, 138.0);
        CHECK(lad == 2.0 && dr == 138.0);
        const auto [lad2, dr2] = split_ms(10.0, 15.0);
        CHECK(lad2 == 0.0 && dr2 == 10.0);
        const auto [lad3, dr3] = split_ms(10.0, -1.0);
        CHECK(lad3 == 10.0 && dr3 == 0.0);
    }
}

// ---------------------------------------------------------------------------
// Suite 4: Fix 3 — init_moe_branch_scratch / level-order budget logic
// ---------------------------------------------------------------------------
void test_fix3_moe_branch_scratch_budget() {
    using namespace hf::any_order;

    static_assert(kSmallPassScratchStartBytes == (40ULL << 20));
    static_assert(kMoeBranchPartBytes == (16ULL << 20));
    static_assert(kMoeBranchScratchMinCapBytes == (72ULL << 20) + 4096ULL);
    static_assert(kMoeBranchScratchMinCapBytes < (96ULL << 20));

    // PREFILL_CHUNK=1024 scratch_bf16 = 92.5 MiB keeps level order (was dropped under old 96 MiB floor).
    const size_t chunk1024_bytes = static_cast<size_t>(92.5 * 1024.0 * 1024.0);
    CHECK(chunk1024_bytes >= kMoeBranchScratchMinCapBytes);
    CHECK(chunk1024_bytes < (6ULL * kMoeBranchPartBytes));  // old 96 MiB floor

    // Exhaustive misalignment proof: for every base misalignment in [0..4095],
    // cap == kMoeBranchScratchMinCapBytes keeps [base, base+40 MiB), pool_ws (16 MiB),
    // and d_moe_branch_scratch_ (16 MiB) strictly pairwise disjoint and in-bounds.
    constexpr uintptr_t kDummyBase = 0x700000000000ULL;
    bool all_ok = true;
    for (uintptr_t mis = 0; mis < 4096; ++mis) {
        const uintptr_t base = kDummyBase + mis;
        const uintptr_t end = base + kMoeBranchScratchMinCapBytes;
        const uintptr_t pool_ws = (end - 2 * kMoeBranchPartBytes) & ~uintptr_t(4095);
        const uintptr_t moe_sc = pool_ws + kMoeBranchPartBytes;
        const bool ok =
            ((pool_ws & uintptr_t(4095)) == 0) &&
            (pool_ws >= base + kSmallPassScratchStartBytes) &&
            (moe_sc == pool_ws + kMoeBranchPartBytes) &&
            (moe_sc + kMoeBranchPartBytes <= end);
        if (!ok) {
            all_ok = false;
            break;
        }
    }
    CHECK(all_ok);

    // Tightness: ceil_4k(base + 40 MiB) needs +4095 slop; at +4094 (MinCap - 2) and mis = 1,
    // pool_ws rounds down 1 byte below base + kSmallPassScratchStartBytes.
    {
        const uintptr_t base = kDummyBase + 1ULL;
        const uintptr_t end = base + (kMoeBranchScratchMinCapBytes - 2ULL);
        const uintptr_t pool_ws = (end - 2 * kMoeBranchPartBytes) & ~uintptr_t(4095);
        CHECK(pool_ws < base + kSmallPassScratchStartBytes);
    }

    // RegionTable split + affinity tagging at 92.5 MiB (PREFILL_CHUNK=1024).
    RegionTable rt;
    void* base_ptr = reinterpret_cast<void*>(kDummyBase);
    rt.add(base_ptr, chunk1024_bytes);
    const uintptr_t end = kDummyBase + chunk1024_bytes;
    const uintptr_t pool_ws_addr = (end - 2 * kMoeBranchPartBytes) & ~uintptr_t(4095);
    const void* pool_ws = reinterpret_cast<const void*>(pool_ws_addr);
    const void* moe_sc = reinterpret_cast<const void*>(pool_ws_addr + kMoeBranchPartBytes);

    CHECK(rt.split(pool_ws));
    CHECK(rt.split(moe_sc));
    rt.tag_affinity(pool_ws, kMoeBranchPartBytes, QueueAffinity::RoutedMoE);
    rt.tag_affinity(moe_sc, kMoeBranchPartBytes, QueueAffinity::RoutedMoE);

    Region r_front{}, r_pool{}, r_moe{};
    CHECK(rt.find(base_ptr, r_front));
    CHECK(rt.find(pool_ws, r_pool));
    CHECK(rt.find(moe_sc, r_moe));
    CHECK(r_front.hi == pool_ws_addr);
    CHECK(r_front.hi - r_front.lo >= kSmallPassScratchStartBytes);
    CHECK(r_pool.lo == pool_ws_addr && r_pool.hi == pool_ws_addr + kMoeBranchPartBytes);
    CHECK(r_moe.lo == pool_ws_addr + kMoeBranchPartBytes && r_moe.hi == end);

    const auto aff = rt.affinity_regions(QueueAffinity::RoutedMoE);
    CHECK(aff.size() == 2u);
    rt.clear_affinities();
    CHECK(rt.affinity_regions(QueueAffinity::RoutedMoE).empty());
}

} // namespace

int main() {
    test_settings_registry();
    test_fix1_pro7_stream_and_async();
    test_fix2_v4_tail_snap_and_ladder_drain();
    test_fix3_moe_branch_scratch_budget();
    std::printf("[W106 Prefill Fixes CPU] PASS=%d FAIL=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
