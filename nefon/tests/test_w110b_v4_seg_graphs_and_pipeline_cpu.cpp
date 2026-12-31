// ============================================================================
// Wave-110 Track B CPU ASan+UBSan Unit Test Suite (0% GPU):
//   (a) V4 Segmented XTX HIP Graphs planner, eligibility, key differentiation,
//       c2_r3 fusion, invalidation, & 40-block schedule coverage
//       (M=1..8, micro m=1..3, macro r=1..2, pro7_remote=true/false, fail-closed)
//   (b) Pipelined Pro VII AppendKvChunk + DsaDecodeStep real POSIX /dev/shm
//       loopback (strict FIFO ordering, multi-chunk tail pipelining, timeout on
//       append, timeout on query after append, status error on append w/ clean
//       ring drain, status error on query, exact append/decode RTT accounting)
//   (c) W109-D / W110-B step0-empty-eos effort=none [THINK] (34) & [/THINK] (35)
//       suppression + simulated logit rescue proof
//   (d) Settings registry parity for NEFON_V4_SEGMENT_GRAPHS and
//       NEFON_PRO7_PIPELINE_APPEND_QUERY
//
// Build & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined
//       -Inefon/include -Inefon/pro7_sidecar
//       nefon/tests/test_w110b_v4_seg_graphs_and_pipeline_cpu.cpp -pthread
//       -o /tmp/test_w110b_cpu && /tmp/test_w110b_cpu
// ============================================================================

#include "nemochonk_pro7_ipc_client.hpp"
#include "nemochonk_w110b_v4_seg_graphs.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <mutex>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

#define CHECK(expr)                                                              \
    do {                                                                         \
        if (expr) {                                                              \
            ++g_pass;                                                            \
        } else {                                                                 \
            ++g_fail;                                                            \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #expr); \
        }                                                                        \
    } while (0)

// Production helpers live in nemochonk_w110b_v4_seg_graphs.hpp (used directly by
// nemochonk_http_server.hpp / nemochonk_http_server.cpp).
inline bool check_should_guard_step0_empty_eos(
    bool guard_enabled,
    int64_t next_tok,
    int64_t eos_tok_id,
    bool has_tools,
    bool has_grammar,
    int max_tokens,
    const std::vector<std::string>& stop_sequences) noexcept
{
    if (!guard_enabled || eos_tok_id < 0 || next_tok != eos_tok_id) return false;
    if (has_tools || has_grammar || max_tokens <= 0 || !stop_sequences.empty()) return false;
    return true;
}

// ============================================================================
// (a) V4 Segmented XTX HIP Graphs Planner, Eligibility, Keys, & Invalidation
// ============================================================================
void test_v4_seg_graphs_planner() {
    using namespace hf::nemochonk::w110b_v4_seg;

    auto make_base_elig = []() {
        V4SegGraphEligibilityInput in{};
        in.seg8m_graphs_enabled = true;
        in.v4_seg_graphs_enabled = true;
        in.pageable_8m_runtime_active = true;
        in.pro7_remote = true;
        in.v4_loop_enabled = true;
        in.save_spec_hist = true;
        in.moe_trunk_gpu_direct = true;
        in.M = 4;
        in.verify_buf_rows = 8;
        in.v4_scratch_rows = 8;
        return in;
    };

    // 1. Eligible across M=1..8 for both pro7_remote=true and pro7_remote=false (on pageable_8m)
    for (int m = 1; m <= 8; ++m) {
        for (bool p7 : {false, true}) {
            auto in = make_base_elig();
            in.M = m;
            in.pro7_remote = p7;
            in.save_spec_hist = (m > 1);
            CHECK(evaluate_v4_seg_graphs_eligible(in).eligible);
        }
    }

    // 2. Pro VII active even if pageable_8m_runtime_active == false (e.g. custom PRO7_MIN_POS < HOT)
    {
        auto in = make_base_elig();
        in.pageable_8m_runtime_active = false;
        in.pro7_remote = true;
        CHECK(evaluate_v4_seg_graphs_eligible(in).eligible);
        in.pro7_remote = false;
        CHECK(!evaluate_v4_seg_graphs_eligible(in).eligible);
    }

    // 3. Fail-closed edge cases (EVERY guard must reject!)
    {
        auto check_reject = [&](auto mutate) {
            auto in = make_base_elig();
            mutate(in);
            const auto r = evaluate_v4_seg_graphs_eligible(in);
            CHECK(!r.eligible);
        };
        check_reject([](auto& i) { i.seg8m_graphs_enabled = false; });
        check_reject([](auto& i) { i.v4_seg_graphs_enabled = false; }); // V4 enabled -> must obey NEFON_V4_SEGMENT_GRAPHS=0
        check_reject([](auto& i) { i.v4_prefill_k1_bypass = true; });
        check_reject([](auto& i) { i.M = 0; });
        check_reject([](auto& i) { i.M = 9; });
        check_reject([](auto& i) { i.M = 5; i.v4_scratch_rows = 4; });
        check_reject([](auto& i) { i.M = 5; i.verify_buf_rows = 4; });
        check_reject([](auto& i) { i.gdp_wy_shadow_single_active = true; i.save_spec_hist = true; });
        check_reject([](auto& i) { i.decode_bucket_prof_enabled = true; });
        check_reject([](auto& i) { i.moe_trunk_gpu_direct = false; });
        check_reject([](auto& i) { i.audit_dumper_enabled = true; });
        check_reject([](auto& i) { i.cder_dynamic_active = true; });
        check_reject([](auto& i) { i.do_dbg = true; });
        check_reject([](auto& i) { i.kv_prefetch_active = true; });
        check_reject([](auto& i) { i.prof_this_chunk = true; });
        check_reject([](auto& i) { i.mflashkv_enabled = true; i.mflashkv_async_lookahead = false; });
        check_reject([](auto& i) { i.eg_looper_enabled = true; });
        // Wave-111C: under v4_seg_graphs_enabled=true, spectral_anchor (fixed device ptrs) and
        // cancel_check (polled between every segment/pair boundary) stay eligible; legacy rollback
        // (v4_seg_graphs_enabled=false, v4_loop_enabled=false) still rejects both.
        check_reject([](auto& i) { i.v4_loop_enabled = false; i.v4_seg_graphs_enabled = false; i.gdp_spectral_anchor_armed = true; });
        check_reject([](auto& i) { i.dsa_cycle_span_mask_armed = true; });
        check_reject([](auto& i) { i.dsa_tool_tombstone_armed = true; });
        check_reject([](auto& i) { i.v4_loop_enabled = false; i.v4_seg_graphs_enabled = false; i.has_cancel_check = true; });
        check_reject([](auto& i) { i.active_tree_verify = true; });
        check_reject([](auto& i) { i.has_mm_overrides = true; });
        check_reject([](auto& i) { i.in_v4_macro_r2 = true; }); // macro r=2 dynamic escape -> fail closed!
    }

    // 4. Per-DSA-block Pre/Post-Pro7 eligibility
    auto make_dsa_elig = []() {
        V4SegDsaGraphEligibilityInput in{};
        in.seg_graphs_eligible = true;
        in.v4_seg_graphs_enabled = true;
        in.pro7_remote = true;
        in.kv_native = true;
        in.idx_native = true;
        in.dsa_use_dpos = true;
        in.has_d_dsa_pos = true;
        in.has_indexer = true;
        in.use_sparse = true;
        in.is_k4v2 = true;
        in.idx_int4 = true;
        in.has_h_kv_pageable = true;
        in.has_h_idx_pageable = true;
        in.moe_trunk_gpu_direct = true;
        in.M = 4;
        in.max_decode_m = 8;
        in.total_pos = 203217;
        in.dsa_topk = 2048;
        in.qo = 3;
        in.idx_o = 3;
        in.num_indexer_layers = 8;
        return in;
    };
    CHECK(evaluate_v4_seg_dsa_graph_eligible(make_dsa_elig()).eligible);
    {
        auto check_dsa_reject = [&](auto mutate) {
            auto in = make_dsa_elig();
            mutate(in);
            CHECK(!evaluate_v4_seg_dsa_graph_eligible(in).eligible);
        };
        check_dsa_reject([](auto& i) { i.pro7_remote = false; });
        check_dsa_reject([](auto& i) { i.kv_native = false; });
        check_dsa_reject([](auto& i) { i.idx_native = false; });
        check_dsa_reject([](auto& i) { i.dsa_use_dpos = false; });
        check_dsa_reject([](auto& i) { i.has_d_dsa_pos = false; });
        check_dsa_reject([](auto& i) { i.is_k4v2 = false; });
        check_dsa_reject([](auto& i) { i.idx_int4 = false; });
        check_dsa_reject([](auto& i) { i.batch_slab_mode = true; });
        check_dsa_reject([](auto& i) { i.has_batch_pkt = true; });
        check_dsa_reject([](auto& i) { i.has_per_head_alpha = true; });
        check_dsa_reject([](auto& i) { i.kv_logm_active = true; });
        check_dsa_reject([](auto& i) { i.in_v4_macro_r2 = true; });
        check_dsa_reject([](auto& i) { i.pending_wr_armed = true; });
        check_dsa_reject([](auto& i) { i.total_pos = 2048; });
        check_dsa_reject([](auto& i) { i.idx_o = 2; });
        check_dsa_reject([](auto& i) { i.kv_row_offset = 64; });
        check_dsa_reject([](auto& i) { i.M = 9; });
    }

    // 5. Fused c2_r3 inside Stage 13 eligibility
    {
        V4SegC2R3FuseInput ci{};
        ci.v4_bank_bf16 = true;
        ci.pass_bank_bf16_mode = true;
        ci.wide_res_fp24 = true;
        ci.is_last_pass = false;
        ci.micro_pass = 2;
        ci.eff_k_micro = 3;
        ci.restore_rows = true;
        ci.fused_bf16_mask_wr = true;
        ci.p_disjoint_planes = true;
        ci.mixed_disjoint_all = true;
        ci.v4_fuse_reentry = true;
        ci.has_m3_bank = true;
        ci.pair_graph_on = true;
        ci.v4_seg_graphs_enabled = true;
        CHECK(v4_seg_can_fuse_c2_r3(ci));
        ci.v4_seg_graphs_enabled = false;
        CHECK(!v4_seg_can_fuse_c2_r3(ci)); // legacy rollback keeps c2_r3 off under pair_graph_on
        ci.v4_seg_graphs_enabled = true;
        ci.eff_k_micro = 2;
        CHECK(!v4_seg_can_fuse_c2_r3(ci));
        ci.eff_k_micro = 3;
        ci.halt_gate_ok = true;
        CHECK(!v4_seg_can_fuse_c2_r3(ci));
    }

    // 6. Key equality & differentiation (Pre, Post, Tail) + Invalidation snapshot
    {
        V4SegDsaPreGraphKey k1{};
        k1.block_idx = 3; k1.M = 4; k1.dsa_read_only = false; k1.need_idx_query = true;
        V4SegDsaPreGraphKey k2 = k1;
        CHECK(k1 == k2);
        k2.dsa_read_only = true;
        CHECK(!(k1 == k2));
        k2 = k1; k2.need_idx_query = false;
        CHECK(!(k1 == k2));
        k2 = k1; k2.lora_variant = 2;
        CHECK(!(k1 == k2));

        V4SegDsaPostGraphKey p1{};
        p1.block_idx = 3; p1.M = 4; p1.v4_speed_role = 1;
        V4SegDsaPostGraphKey p2 = p1;
        CHECK(p1 == p2);
        p2.v4_speed_role = 2;
        CHECK(!(p1 == p2));
        p2 = p1; p2.next_r1 = reinterpret_cast<const void*>(0x1000);
        CHECK(!(p1 == p2));

        V4SegTailGraphKey t1{};
        t1.M = 4; t1.n_out = 4; t1.leapstep_active = true; t1.fused_argmax = true;
        V4SegTailGraphKey t2 = t1;
        CHECK(t1 == t2);
        t2.banned_tok = 34;
        CHECK(!(t1 == t2));

        V4SegInvalidationSnapshot s0{};
        V4SegInvalidationSnapshot s1{};
        s1.lora_variant = 1; s1.v4_class_hi = 0xAABB;
        CHECK(!v4_seg_graphs_need_invalidation(s0, s1)); // initial sentinel -> no spurious destroy
        CHECK(!v4_seg_graphs_need_invalidation(s1, s1));
        V4SegInvalidationSnapshot s2 = s1;
        s2.hot_vram_tier_active = true;
        CHECK(v4_seg_graphs_need_invalidation(s1, s2));
        s2 = s1; s2.decensor_in_think = true;
        CHECK(v4_seg_graphs_need_invalidation(s1, s2));
        s2 = s1; s2.kv_native_ptr = reinterpret_cast<const void*>(0x2000);
        CHECK(v4_seg_graphs_need_invalidation(s1, s2));
    }

    // 7. 40-block schedule coverage across micro m=1..3, macro r=1..2, v4_active=true/false
    for (int k_micro : {1, 2, 3}) {
        auto in = make_base_elig();
        const auto plan = build_v4_seg_block_plan(in, /*v4_active_here=*/true, k_micro, /*dsa_pro7_graphed=*/true);
        CHECK(plan.total_blocks_covered == 40);
        CHECK(plan.eager_blocks == 0);
        CHECK(plan.gdp_blocks_graphed == 24 + 8 * k_micro);
        CHECK(plan.dsa_passes_graphed == 8 * k_micro);
    }
    {
        // effort=none (v4_active_here=false): 24 non-pair GDP + 8 single pair-start GDP + 8 DSA Pro7 = 40/40 graphed, 0 eager!
        auto in = make_base_elig();
        const auto plan = build_v4_seg_block_plan(in, /*v4_active_here=*/false, 1, /*dsa_pro7_graphed=*/true);
        CHECK(plan.total_blocks_covered == 40);
        CHECK(plan.eager_blocks == 0);
        CHECK(plan.gdp_blocks_graphed == 32);
        CHECK(plan.dsa_passes_graphed == 8);
    }
    {
        // macro r=2 dynamic escape -> fail closed to 100% eager!
        auto in = make_base_elig();
        in.in_v4_macro_r2 = true;
        const auto plan = build_v4_seg_block_plan(in, /*v4_active_here=*/true, 3, /*dsa_pro7_graphed=*/false);
        CHECK(plan.total_blocks_covered == 40);
        CHECK(plan.gdp_blocks_graphed == 0);
        CHECK(plan.dsa_passes_graphed == 0);
        CHECK(plan.eager_blocks == 40);
    }
}

// ============================================================================
// (b) Pipelined Pro VII Append + Query Real POSIX /dev/shm Loopback Test
// ============================================================================
struct TempShm {
    std::string fs_path;
    int fd = -1;
    uint8_t* ptr = nullptr;
    size_t bytes = hf::pro7_sidecar::Pro7ShmLayout::kTotalBytes;

    explicit TempShm(const char* tag) {
        char buf[128];
        std::snprintf(buf, sizeof(buf), "/dev/shm/megaslot_w110b_%s_%d.shm",
                      tag, static_cast<int>(::getpid()));
        fs_path = buf;
        (void)::unlink(fs_path.c_str());
        fd = ::open(fs_path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
        if (fd < 0) return;
        if (::ftruncate(fd, static_cast<off_t>(bytes)) != 0) {
            ::close(fd); fd = -1; return;
        }
        void* p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (p == MAP_FAILED) {
            ::close(fd); fd = -1; return;
        }
        ptr = static_cast<uint8_t*>(p);
        std::memset(ptr, 0, hf::pro7_sidecar::Pro7ShmLayout::kQoSlabOffset);
    }
    ~TempShm() {
        if (ptr) ::munmap(ptr, bytes);
        if (fd >= 0) ::close(fd);
        if (!fs_path.empty()) (void)::unlink(fs_path.c_str());
    }
};

struct PipelineMockSidecar {
    using namespace_t = int;
    TempShm& shm;
    hf::pro7_sidecar::Pro7ShmHeader* hdr = nullptr;
    hf::pro7_sidecar::Pro7CmdRing* cmd_ring = nullptr;
    hf::pro7_sidecar::Pro7RspRing* rsp_ring = nullptr;
    uint8_t* qo_slab = nullptr;
    uint8_t* app_slab = nullptr;

    std::atomic<bool> stop{false};
    std::atomic<bool> stall_append{false};
    std::atomic<bool> stall_decode{false};
    std::atomic<uint32_t> inject_append_status{0u};
    std::atomic<uint32_t> inject_decode_status{0u};
    std::atomic<uint64_t> append_delay_us{0ull};
    std::atomic<uint64_t> decode_delay_us{0ull};
    std::atomic<uint64_t> fifo_order_violations{0ull};
    std::atomic<uint64_t> max_inflight_observed{0ull};
    std::atomic<uint64_t> append_cmds{0ull};
    std::atomic<uint64_t> decode_cmds{0ull};

    std::mutex mu;
    std::array<uint32_t, hf::pro7_sidecar::kDsaLayers> past_len{};
    std::array<std::vector<uint8_t>, hf::pro7_sidecar::kDsaLayers> kv_rows;
    std::thread thr;

    explicit PipelineMockSidecar(TempShm& s, uint64_t max_ctx = 6201031ull) : shm(s) {
        using namespace hf::pro7_sidecar;
        hdr = new (shm.ptr + Pro7ShmLayout::kHeaderOffset) Pro7ShmHeader{};
        cmd_ring = Pro7CmdRing::init_in_place(shm.ptr + Pro7ShmLayout::kCmdRingOffset, Pro7ShmLayout::kCmdRingRegion);
        rsp_ring = Pro7RspRing::init_in_place(shm.ptr + Pro7ShmLayout::kRspRingOffset, Pro7ShmLayout::kRspRingRegion);
        qo_slab = shm.ptr + Pro7ShmLayout::kQoSlabOffset;
        app_slab = shm.ptr + Pro7ShmLayout::kAppendSlabOffset;

        hdr->magic0 = kShmMagic0;
        hdr->magic1 = kShmMagic1;
        hdr->abi_ver = kShmAbiVer;
        hdr->flags = kPro7CapMultiSlot | kPro7CapRolmR2 | kPro7CapPrefillOffload;
        hdr->arena_bytes = kArenaBytes;
        hdr->max_ctx = max_ctx;
        hdr->k_pro = 0u;
        hdr->sidecar_pid = static_cast<uint32_t>(::getpid());
        hdr->ready_flag.store(1u, std::memory_order_release);
        hdr->shutdown_flag.store(0u, std::memory_order_release);
    }

    void start() {
        thr = std::thread([this]() { run(); });
    }
    void join() {
        stop.store(true, std::memory_order_release);
        if (thr.joinable()) thr.join();
    }
    ~PipelineMockSidecar() { join(); }

    void run() {
        using namespace hf::pro7_sidecar;
        while (!stop.load(std::memory_order_acquire)) {
            Pro7CmdDesc cmd{};
            if (!cmd_ring->try_pop(cmd)) {
                std::this_thread::sleep_for(std::chrono::microseconds(20));
                continue;
            }
            const auto op = static_cast<Pro7Opcode>(cmd.opcode);
            Pro7RspDesc rsp{};
            rsp.seq = cmd.seq;
            rsp.layer = cmd.layer;
            rsp.status = static_cast<uint32_t>(Pro7Status::Ok);

            if (op == Pro7Opcode::PingRttBench) {
                rsp.payload_offset = cmd.payload_offset;
                rsp.payload_bytes = cmd.payload_bytes;
                rsp.aux = cmd.aux;
            } else if (op == Pro7Opcode::ResetSeq) {
                std::lock_guard<std::mutex> lk(mu);
                for (uint32_t l = 0; l < kDsaLayers; ++l) {
                    past_len[l] = (cmd.past_len == 0u) ? 0u : std::min(past_len[l], cmd.past_len);
                }
            } else if (op == Pro7Opcode::AppendKvChunk) {
                append_cmds.fetch_add(1u, std::memory_order_relaxed);
                if (stall_append.load(std::memory_order_acquire)) {
                    // Simulate hung append until stop
                    while (!stop.load(std::memory_order_acquire)) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(2));
                    }
                    return;
                }
                const uint64_t d_us = append_delay_us.load(std::memory_order_relaxed);
                if (d_us > 0u) std::this_thread::sleep_for(std::chrono::microseconds(d_us));
                const uint32_t inj = inject_append_status.exchange(0u, std::memory_order_acq_rel);
                rsp.payload_offset = cmd.payload_offset;
                rsp.payload_bytes = 0u;
                if (inj != 0u) {
                    rsp.status = inj;
                } else {
                    const uint32_t l = unpack_layer(cmd.layer);
                    const uint8_t* pay = app_slab + cmd.payload_offset;
                    AppendChunkHdr ah{};
                    std::memcpy(&ah, pay, sizeof(ah));
                    const uint8_t* src_kv = pay + sizeof(ah);
                    std::lock_guard<std::mutex> lk(mu);
                    const uint32_t end_pos = cmd.past_len + ah.n_tok;
                    if (kv_rows[l].size() < static_cast<size_t>(end_pos) * kK4V2RowBytes) {
                        kv_rows[l].resize(static_cast<size_t>(end_pos) * kK4V2RowBytes, 0u);
                    }
                    std::memcpy(kv_rows[l].data() + static_cast<size_t>(cmd.past_len) * kK4V2RowBytes,
                                src_kv, static_cast<size_t>(ah.n_tok) * kK4V2RowBytes);
                    if (end_pos > past_len[l]) past_len[l] = end_pos;
                }
            } else if (op == Pro7Opcode::DsaDecodeStep) {
                decode_cmds.fetch_add(1u, std::memory_order_relaxed);
                if (stall_decode.load(std::memory_order_acquire)) {
                    while (!stop.load(std::memory_order_acquire)) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(2));
                    }
                    return;
                }
                const uint64_t d_us = decode_delay_us.load(std::memory_order_relaxed);
                if (d_us > 0u) std::this_thread::sleep_for(std::chrono::microseconds(d_us));
                const uint32_t inj = inject_decode_status.exchange(0u, std::memory_order_acq_rel);
                const uint32_t l = unpack_layer(cmd.layer);
                const uint32_t M = cmd.n_tokens;
                const uint32_t req_end =
                    (cmd.flags & kPro7FlagCausal) ? (cmd.past_len + M) : cmd.past_len;
                rsp.payload_offset = cmd.payload_offset;
                if (inj != 0u) {
                    rsp.status = inj;
                    rsp.payload_bytes = 0u;
                } else {
                    // Verify FIFO invariant: appended rows MUST already be visible in kv_rows[l]!
                    uint8_t last_marker = 0u;
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        if (past_len[l] < req_end) {
                            fifo_order_violations.fetch_add(1u, std::memory_order_relaxed);
                        } else if (req_end > 0u) {
                            last_marker = kv_rows[l][static_cast<size_t>(req_end - 1u) * kK4V2RowBytes];
                        }
                    }
                    const uint64_t rsp_b = decode_rsp_bytes(M);
                    uint8_t* out_p = qo_slab + cmd.payload_offset;
                    const size_t q_elems = static_cast<size_t>(M) * kQHeads * kHeadDim;
                    const float marker_f = static_cast<float>(last_marker) * 0.25f;
                    const uint16_t marker_h = pro7_f32_to_fp16(marker_f);
                    for (size_t i = 0; i < q_elems; ++i) {
                        std::memcpy(out_p + i * sizeof(uint16_t), &marker_h, sizeof(uint16_t));
                    }
                    uint8_t* lse_p = out_p + decode_attn_out_bytes(M);
                    const float lse_v = 1.5f;
                    for (size_t i = 0; i < static_cast<size_t>(M) * kQHeads; ++i) {
                        std::memcpy(lse_p + i * sizeof(float), &lse_v, sizeof(float));
                    }
                    rsp.payload_bytes = static_cast<uint32_t>(rsp_b);
                    if (cmd.flags & kPro7FlagStashTopk) {
                        rsp.reserved = static_cast<uint64_t>(0x100u + cmd.seq);
                    }
                }
            } else if (op == Pro7Opcode::Shutdown) {
                sign_rsp(rsp);
                (void)rsp_ring->try_push(rsp);
                return;
            }
            sign_rsp(rsp);
            while (!rsp_ring->try_push(rsp) && !stop.load(std::memory_order_acquire)) {
                std::this_thread::sleep_for(std::chrono::microseconds(10));
            }
        }
    }
};

void test_pipelined_append_query_loopback() {
    using namespace hf::pro7_sidecar;
    using namespace hf::nemochonk::pro7_ipc;

    // 1. Happy path: strict FIFO ordering + 2-in-flight pipelining + multi-chunk tail + RTT accounting
    {
        TempShm shm("pipe_ok");
        CHECK(shm.ptr != nullptr);
        PipelineMockSidecar sidecar(shm);
        sidecar.append_delay_us.store(800ull); // 0.8 ms
        sidecar.decode_delay_us.store(1200ull); // 1.2 ms
        sidecar.start();

        Pro7IpcClient client;
        CHECK(client.connect(shm.fs_path, 500u, 1000u));

        constexpr uint32_t M = 4u;
        std::vector<float> q_f32(M * kQHeads * kHeadDim, 0.5f);
        std::vector<float> qi_f32(M * kIdxHeads * kIdxDim, 0.25f);
        std::vector<float> w_f32(M * kIdxHeads, 1.0f);
        std::vector<float> o_out(M * kQHeads * kHeadDim, 0.0f);
        std::vector<float> lse_out(M * kQHeads, 0.0f);

        // Run 8 layers (including layer 0 with > kMaxAppendChunkTokens bulk + pipelined tail)
        for (uint32_t l = 0u; l < kDsaLayers; ++l) {
            const uint32_t cnt = (l == 0u) ? (kMaxAppendChunkTokens + M) : M;
            const size_t stride = (l & 1u) ? 256u : 240u;
            std::vector<uint8_t> kv(static_cast<size_t>(cnt) * stride, 0u);
            std::vector<uint8_t> idx(static_cast<size_t>(cnt) * kIdxI4RowBytes, 0x5Au);
            const uint8_t marker = static_cast<uint8_t>(10u + l * 3u);
            kv[static_cast<size_t>(cnt - 1u) * stride] = marker;

            uint32_t stash_gen = 0u;
            bool append_ok = false;
            const bool ok = client.append_and_attend_remote_dsa(
                l, 0u, cnt, kv.data(), idx.data(), stride,
                M, q_f32.data(), w_f32.data(), cnt,
                o_out.data(), lse_out.data(), qi_f32.data(),
                kDefaultTopK, 0u,
                kPro7FlagEden | kPro7FlagCausal | kPro7FlagStashTopk,
                -1, -1, &stash_gen, &append_ok);
            CHECK(ok);
            CHECK(append_ok);
            CHECK(stash_gen != 0u);
            const float expected_val = static_cast<float>(marker) * 0.25f;
            CHECK(std::fabs(o_out[0] - expected_val) < 1e-2f);
            CHECK(std::fabs(lse_out[0] - 1.5f) < 1e-5f);
        }
        CHECK(sidecar.fifo_order_violations.load() == 0u);
        CHECK(sidecar.append_cmds.load() == kDsaLayers + 1u); // layer 0 chunked (2) + layers 1..7 (7)
        CHECK(sidecar.decode_cmds.load() == kDsaLayers);

        const Pro7Stats st = client.stats(true);
        CHECK(st.append_calls == kDsaLayers + 1u);
        CHECK(st.decode_calls == kDsaLayers);
        CHECK(st.remote_calls == (kDsaLayers + 1u) + kDsaLayers);
        CHECK(st.append_rtt_us >= 500.0);
        CHECK(st.decode_rtt_us >= 800.0);
        CHECK(st.remote_timeouts == 0u);
        CHECK(st.fallback_count == 0u);
        client.disconnect(true);
        sidecar.join();
    }

    // 2. Status error on AppendKvChunk -> MUST drain rsp2 cleanly so ring stays 100% synced!
    {
        TempShm shm("pipe_app_err");
        CHECK(shm.ptr != nullptr);
        PipelineMockSidecar sidecar(shm);
        sidecar.start();

        Pro7IpcClient client;
        CHECK(client.connect(shm.fs_path, 500u, 1000u));

        constexpr uint32_t M = 2u;
        std::vector<uint8_t> kv(M * kK4V2RowBytes, 7u);
        std::vector<uint8_t> idx(M * kIdxI4RowBytes, 3u);
        std::vector<float> q(M * kQHeads * kHeadDim, 0.1f);
        std::vector<float> w(M * kIdxHeads, 1.0f);
        std::vector<float> o(M * kQHeads * kHeadDim, 0.0f);
        std::vector<float> lse(M * kQHeads, 0.0f);

        sidecar.inject_append_status.store(static_cast<uint32_t>(Pro7Status::OobSeq));
        bool append_ok = true;
        const bool ok_fail = client.append_and_attend_remote_dsa(
            0u, 0u, M, kv.data(), idx.data(), kK4V2RowBytes,
            M, q.data(), w.data(), M, o.data(), lse.data(), nullptr,
            kDefaultTopK, 0u, kPro7FlagEden | kPro7FlagCausal, -1, -1, nullptr, &append_ok);
        CHECK(!ok_fail);
        CHECK(!append_ok);
        CHECK(client.connected()); // clean ring drain -> NOT disconnected!
        CHECK(client.stats(true).last_error_opcode == static_cast<uint32_t>(Pro7Opcode::AppendKvChunk));
        CHECK(client.stats(true).last_error_status == static_cast<uint32_t>(Pro7Status::OobSeq));

        // Prove ring is 100% synchronized: immediate follow-up pipelined call succeeds cleanly!
        kv[kK4V2RowBytes] = 44u;
        append_ok = false;
        const bool ok_next = client.append_and_attend_remote_dsa(
            0u, 0u, M, kv.data(), idx.data(), kK4V2RowBytes,
            M, q.data(), w.data(), M, o.data(), lse.data(), nullptr,
            kDefaultTopK, 0u, kPro7FlagEden | kPro7FlagCausal, -1, -1, nullptr, &append_ok);
        CHECK(ok_next);
        CHECK(append_ok);
        CHECK(std::fabs(o[0] - 11.0f) < 1e-2f); // 44 * 0.25 == 11.0
        client.disconnect(true);
        sidecar.join();
    }

    // 3. Status error on DsaDecodeStep after AppendKvChunk succeeded -> out_append_ok == true!
    {
        TempShm shm("pipe_dec_err");
        CHECK(shm.ptr != nullptr);
        PipelineMockSidecar sidecar(shm);
        sidecar.start();

        Pro7IpcClient client;
        CHECK(client.connect(shm.fs_path, 500u, 1000u));

        constexpr uint32_t M = 2u;
        std::vector<uint8_t> kv(M * kK4V2RowBytes, 9u);
        std::vector<uint8_t> idx(M * kIdxI4RowBytes, 1u);
        std::vector<float> q(M * kQHeads * kHeadDim, 0.1f);
        std::vector<float> w(M * kIdxHeads, 1.0f);
        std::vector<float> o(M * kQHeads * kHeadDim, 0.0f);
        std::vector<float> lse(M * kQHeads, 0.0f);

        sidecar.inject_decode_status.store(static_cast<uint32_t>(Pro7Status::OverflowFallback));
        bool append_ok = false;
        const bool ok = client.append_and_attend_remote_dsa(
            1u, 0u, M, kv.data(), idx.data(), kK4V2RowBytes,
            M, q.data(), w.data(), M, o.data(), lse.data(), nullptr,
            kDefaultTopK, 0u, kPro7FlagEden | kPro7FlagCausal, -1, -1, nullptr, &append_ok);
        CHECK(!ok);
        CHECK(append_ok); // Append committed on Pro VII -> engine MUST advance pro7_synced_rows_!
        CHECK(client.connected());
        CHECK(client.stats(true).last_error_opcode == static_cast<uint32_t>(Pro7Opcode::DsaDecodeStep));
        CHECK(client.stats(true).last_error_status == static_cast<uint32_t>(Pro7Status::OverflowFallback));
        client.disconnect(true);
        sidecar.join();
    }

    // 4. Timeout on AppendKvChunk -> fail-closed disconnect, out_append_ok == false, remote_timeouts == 1
    {
        TempShm shm("pipe_app_to");
        CHECK(shm.ptr != nullptr);
        PipelineMockSidecar sidecar(shm);
        sidecar.start();

        Pro7IpcClient client;
        CHECK(client.connect(shm.fs_path, 40u, 250u)); // clamped append_timeout_ms = 250 ms

        constexpr uint32_t M = 1u;
        std::vector<uint8_t> kv(M * kK4V2RowBytes, 1u);
        std::vector<uint8_t> idx(M * kIdxI4RowBytes, 1u);
        std::vector<float> q(M * kQHeads * kHeadDim, 0.1f);
        std::vector<float> w(M * kIdxHeads, 1.0f);
        std::vector<float> o(M * kQHeads * kHeadDim, 0.0f);
        std::vector<float> lse(M * kQHeads, 0.0f);

        sidecar.stall_append.store(true, std::memory_order_release);
        bool append_ok = true;
        const bool ok = client.append_and_attend_remote_dsa(
            0u, 0u, M, kv.data(), idx.data(), kK4V2RowBytes,
            M, q.data(), w.data(), M, o.data(), lse.data(), nullptr,
            kDefaultTopK, 0u, kPro7FlagEden, -1, -1, nullptr, &append_ok);
        CHECK(!ok);
        CHECK(!append_ok);
        CHECK(!client.connected());
        const Pro7Stats st = client.stats(true);
        CHECK(st.remote_timeouts == 1u);
        CHECK(st.last_error_timed_out);
        CHECK(st.last_error_opcode == static_cast<uint32_t>(Pro7Opcode::AppendKvChunk));
        sidecar.join();
    }

    // 5. Timeout on DsaDecodeStep after AppendKvChunk succeeded -> out_append_ok == true, fail-closed disconnect
    {
        TempShm shm("pipe_dec_to");
        CHECK(shm.ptr != nullptr);
        PipelineMockSidecar sidecar(shm);
        sidecar.start();

        Pro7IpcClient client;
        CHECK(client.connect(shm.fs_path, 40u, 250u)); // decode timeout = 40 ms

        constexpr uint32_t M = 1u;
        std::vector<uint8_t> kv(M * kK4V2RowBytes, 2u);
        std::vector<uint8_t> idx(M * kIdxI4RowBytes, 2u);
        std::vector<float> q(M * kQHeads * kHeadDim, 0.1f);
        std::vector<float> w(M * kIdxHeads, 1.0f);
        std::vector<float> o(M * kQHeads * kHeadDim, 0.0f);
        std::vector<float> lse(M * kQHeads, 0.0f);

        sidecar.stall_decode.store(true, std::memory_order_release);
        bool append_ok = false;
        const bool ok = client.append_and_attend_remote_dsa(
            0u, 0u, M, kv.data(), idx.data(), kK4V2RowBytes,
            M, q.data(), w.data(), M, o.data(), lse.data(), nullptr,
            kDefaultTopK, 0u, kPro7FlagEden, -1, -1, nullptr, &append_ok);
        CHECK(!ok);
        CHECK(append_ok);
        CHECK(!client.connected());
        const Pro7Stats st = client.stats(true);
        CHECK(st.remote_timeouts == 1u);
        CHECK(st.last_error_timed_out);
        CHECK(st.last_error_opcode == static_cast<uint32_t>(Pro7Opcode::DsaDecodeStep));
        sidecar.join();
    }
}

// ============================================================================
// (c) W109-D / W110-B step0-empty-eos effort=none [THINK] Suppression
// ============================================================================
void test_step0_empty_eos_effort_none_think_suppression() {
    using hf::nemochonk::w110b_v4_seg::step0_empty_eos_suppresses_think;
    using hf::nemochonk::w110b_v4_seg::append_step0_empty_eos_biases;
    constexpr int32_t kEosId = 2;
    constexpr int64_t kThinkOpen = 34;
    constexpr int64_t kThinkClose = 35;
    constexpr int kVocab = 131072;

    CHECK(step0_empty_eos_suppresses_think("none"));
    CHECK(step0_empty_eos_suppresses_think("NONE"));
    CHECK(step0_empty_eos_suppresses_think("None"));
    CHECK(!step0_empty_eos_suppresses_think("low"));
    CHECK(!step0_empty_eos_suppresses_think("medium"));
    CHECK(!step0_empty_eos_suppresses_think("high"));
    CHECK(!step0_empty_eos_suppresses_think("max"));
    CHECK(!step0_empty_eos_suppresses_think(""));

    const std::vector<std::string> no_stops;
    CHECK(check_should_guard_step0_empty_eos(true, kEosId, kEosId, false, false, 128, no_stops));
    CHECK(!check_should_guard_step0_empty_eos(true, 42, kEosId, false, false, 128, no_stops));

    // GPU bias list under effort=none must suppress EOS (2), [THINK] (34), AND [/THINK] (35)
    {
        std::vector<int32_t> ids = {34, 99};
        std::vector<float> vals = {0.5f, -1.0f}; // pre-existing bias on 34 must be overwritten to -1e9!
        append_step0_empty_eos_biases(kEosId, "none", kThinkOpen, kThinkClose, kVocab, ids, vals);
        auto find_bias = [&](int32_t t, float& out) {
            for (size_t i = 0; i < ids.size(); ++i) {
                if (ids[i] == t) { out = vals[i]; return true; }
            }
            return false;
        };
        float b_eos = 0.0f, b_open = 0.0f, b_close = 0.0f, b_other = 0.0f;
        CHECK(find_bias(kEosId, b_eos) && b_eos <= -1.0e8f);
        CHECK(find_bias(static_cast<int32_t>(kThinkOpen), b_open) && b_open <= -1.0e8f);
        CHECK(find_bias(static_cast<int32_t>(kThinkClose), b_close) && b_close <= -1.0e8f);
        CHECK(find_bias(99, b_other) && std::fabs(b_other - (-1.0f)) < 1e-6f);
        // No duplicate 34 entry!
        int cnt34 = 0;
        for (int32_t x : ids) if (x == 34) ++cnt34;
        CHECK(cnt34 == 1);

        // Simulated greedy argmax rescue: logits rank EOS (10.0) > [THINK] (9.5) > [/THINK] (9.0) > "Hello" (8.0)
        std::vector<float> logits(128, -5.0f);
        logits[kEosId] = 10.0f;
        logits[kThinkOpen] = 9.5f;
        logits[kThinkClose] = 9.0f;
        logits[77] = 8.0f;
        for (size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] >= 0 && ids[i] < static_cast<int32_t>(logits.size())) {
                logits[static_cast<size_t>(ids[i])] += vals[i];
            }
        }
        const int best = static_cast<int>(std::max_element(logits.begin(), logits.end()) - logits.begin());
        CHECK(best == 77); // Rescued cleanly to content token 77, NEVER [THINK] (34) or [/THINK] (35)!
    }

    // Non-none effort (e.g. effort=max): suppresses ONLY EOS, keeps [THINK] (34) allowed!
    {
        std::vector<int32_t> ids;
        std::vector<float> vals;
        append_step0_empty_eos_biases(kEosId, "max", kThinkOpen, kThinkClose, kVocab, ids, vals);
        CHECK(ids.size() == 1u && ids[0] == kEosId && vals[0] <= -1.0e8f);
    }
}

// ============================================================================
// (d) Settings Registry Registration Parity (W110-B + W111-C)
// ============================================================================
void test_settings_registry_w110b() {
    for (const char* name : {
             "NEFON_V4_SEGMENT_GRAPHS",
             "NEFON_PRO7_PIPELINE_APPEND_QUERY",
             "NEFON_V4_SEG_MOE_PRO7_OVERLAP",
             "NEFON_V4_SEG_TAIL_INGRAPH_COMMIT",
             "NEFON_V4_SEG_IN_GRAPH_STAGING"}) {
        const auto* sp = hf::settings::find_spec(name);
        CHECK(sp != nullptr);
        if (sp) {
            CHECK(std::string_view(sp->default_value) == "1");
        }
    }
}

// ============================================================================
// (e) Wave-111C: 411K Real-HTTP Eligibility, Mid-MoE || Pro VII Overlap,
//     In-Graph Tail Keys, SpecDepth Coexistence, & /health Telemetry Snapshot
// ============================================================================
void test_w111c_411k_pro7_xtx_seg_graph_fixes() {
    using namespace hf::nemochonk::w110b_v4_seg;

    // 1. Real-HTTP 411,199-token effort=max decode/verify eligibility (even with cancel lambda
    //    or 64-step spectral-anchor pulse armed!)
    {
        V4SegGraphEligibilityInput in{};
        in.seg8m_graphs_enabled = true;
        in.v4_seg_graphs_enabled = true;
        in.pageable_8m_runtime_active = true;
        in.pro7_remote = true;
        in.v4_loop_enabled = true;
        in.save_spec_hist = true;
        in.moe_trunk_gpu_direct = true;
        in.has_cancel_check = true;
        in.gdp_spectral_anchor_armed = true;
        in.M = 4;
        in.verify_buf_rows = 4;
        in.v4_scratch_rows = 256;
        const auto r = evaluate_v4_seg_graphs_eligible(in);
        CHECK(r.eligible);
        CHECK(std::string_view(r.reason) == "ok");

        // SpecDepth Easy_1x1_M4 vs Med_3x1_M4 schedule parity (40/40 blocks graphed, 0 eager!)
        const auto easy_plan = build_v4_seg_block_plan(in, /*v4_active_here=*/false, 1, /*dsa_pro7_graphed=*/true);
        const auto med_plan  = build_v4_seg_block_plan(in, /*v4_active_here=*/true,  3, /*dsa_pro7_graphed=*/true);
        CHECK(easy_plan.total_blocks_covered == 40 && easy_plan.eager_blocks == 0);
        CHECK(easy_plan.gdp_blocks_graphed == 32 && easy_plan.dsa_passes_graphed == 8);
        CHECK(med_plan.total_blocks_covered == 40 && med_plan.eager_blocks == 0);
        CHECK(med_plan.gdp_blocks_graphed == 48 && med_plan.dsa_passes_graphed == 24);

        // Switching between Easy_1x1_M4 and Med_3x1_M4 does NOT invalidate seg8m caches
        V4SegInvalidationSnapshot s_easy{};
        s_easy.lora_variant = 0; s_easy.v4_class_hi = 0x1234; s_easy.hot_vram_tier_active = false;
        V4SegInvalidationSnapshot s_med = s_easy;
        CHECK(!v4_seg_graphs_need_invalidation(s_easy, s_med));
    }

    // 2. Dual-GPU Mid-MoE || Pro VII Async Hardware Overlap eligibility (fail-closed)
    {
        auto make_ov = []() {
            V4SegMoeOverlapEligibilityInput in{};
            in.overlap_enabled = true;
            in.is_moe = true;
            in.v4_skip_ffn = false;
            in.need_routed_finish = true;
            in.v4_speed_lc_m2 = false;
            in.pro7_hot_end = 0;
            in.has_ev_q_ready = true;
            in.stream_capturing = false;
            in.moe_trunk_gpu_direct = true;
            return in;
        };
        // m=1 full 512E MoE overlap eligible
        CHECK(evaluate_v4_seg_moe_overlap_eligible(make_ov()).eligible);
        // m=2,3 LC-dMoE overlap eligible
        {
            auto in = make_ov();
            in.need_routed_finish = false;
            in.v4_speed_lc_m2 = true;
            CHECK(evaluate_v4_seg_moe_overlap_eligible(in).eligible);
        }
        // Fail-closed rejection cases
        auto check_ov_reject = [&](auto mutate, std::string_view expected_reason) {
            auto in = make_ov();
            mutate(in);
            const auto r = evaluate_v4_seg_moe_overlap_eligible(in);
            CHECK(!r.eligible);
            CHECK(std::string_view(r.reason) == expected_reason);
        };
        check_ov_reject([](auto& i) { i.overlap_enabled = false; }, "overlap_disabled");
        check_ov_reject([](auto& i) { i.is_moe = false; }, "not_moe");
        check_ov_reject([](auto& i) { i.v4_skip_ffn = true; }, "skip_ffn");
        check_ov_reject([](auto& i) { i.need_routed_finish = false; i.v4_speed_lc_m2 = false; }, "no_routed_work");
        check_ov_reject([](auto& i) { i.pro7_hot_end = 131072; }, "hot_prefix_merge_active");
        check_ov_reject([](auto& i) { i.has_ev_q_ready = false; }, "no_event");
        check_ov_reject([](auto& i) { i.stream_capturing = true; }, "stream_capturing");
        check_ov_reject([](auto& i) { i.moe_trunk_gpu_direct = false; }, "moe_not_gpu_direct");
    }

    // 3. Structural key differentiation for W111-C Pre/Mid-MoE/Post/Tail caches
    {
        V4SegDsaPreGraphKey pre1{};
        pre1.block_idx = 3; pre1.M = 4; pre1.in_graph_d2h = true;
        pre1.pro7_q_dst = reinterpret_cast<const void*>(0x1000);
        V4SegDsaPreGraphKey pre2 = pre1;
        CHECK(pre1 == pre2);
        pre2.in_graph_d2h = false;
        CHECK(!(pre1 == pre2));
        pre2 = pre1; pre2.pro7_q_dst = reinterpret_cast<const void*>(0x2000);
        CHECK(!(pre1 == pre2));

        V4SegDsaMidMoeGraphKey mid1{};
        mid1.block_idx = 3; mid1.M = 4; mid1.v4_speed_role = 1; mid1.v4_w80_fused = true;
        V4SegDsaMidMoeGraphKey mid2 = mid1;
        CHECK(mid1 == mid2);
        mid2.v4_speed_role = 2;
        CHECK(!(mid1 == mid2));
        mid2 = mid1; mid2.lora_variant = 1;
        CHECK(!(mid1 == mid2));

        V4SegDsaPostGraphKey post1{};
        post1.block_idx = 3; post1.M = 4; post1.moe_overlapped = true; post1.in_graph_h2d = true;
        post1.pro7_o_src = reinterpret_cast<const void*>(0x3000);
        V4SegDsaPostGraphKey post2 = post1;
        CHECK(post1 == post2);
        post2.moe_overlapped = false;
        CHECK(!(post1 == post2));
        post2 = post1; post2.in_graph_h2d = false;
        CHECK(!(post1 == post2));

        V4SegTailGraphKey tail1{};
        tail1.M = 4; tail1.n_out = 4; tail1.mtp_mode = 5; tail1.deltalog_active = true;
        tail1.ingraph_nowait = true; tail1.ingraph_step0 = true; tail1.step0_regime = 0x13;
        tail1.sample_temp = 0.6f; tail1.lora_variant = 1;
        V4SegTailGraphKey tail2 = tail1;
        CHECK(tail1 == tail2);
        tail2.mtp_mode = 2;
        CHECK(!(tail1 == tail2));
        tail2 = tail1; tail2.ingraph_step0 = false;
        CHECK(!(tail1 == tail2));
        tail2 = tail1; tail2.step0_regime = 0x23;
        CHECK(!(tail1 == tail2));
        tail2 = tail1; tail2.sample_temp = 0.8f;
        CHECK(!(tail1 == tail2));
        tail2 = tail1; tail2.ingraph_nowait = false;
        CHECK(!(tail1 == tail2));
    }

    // 4. /health Telemetry Snapshot invariants
    {
        V4SegTelemetrySnapshot tel{};
        CHECK(!tel.v4_seg_enabled);
        CHECK(tel.hits == 0 && tel.misses == 0);
        CHECK(std::string_view(tel.last_reject_reason) == "none");
        CHECK(std::string_view(tel.dsa_last_reject_reason) == "none");
        CHECK(tel.moe_overlap_launches == 0);
        CHECK(tel.tail_ingraph_commits == 0 && tel.tail_ingraph_step0 == 0);
        CHECK(tel.captures_total == 0 && tel.launches_total == 0);
    }
}

} // namespace

int main() {
    test_v4_seg_graphs_planner();
    test_pipelined_append_query_loopback();
    test_step0_empty_eos_effort_none_think_suppression();
    test_settings_registry_w110b();
    test_w111c_411k_pro7_xtx_seg_graph_fixes();
    std::printf("[W110-B + W111-C CPU ASan+UBSan] passed=%d failed=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
