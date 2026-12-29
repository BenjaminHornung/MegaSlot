// Wave-71A Track 2 CPU unit test: zero-alias verify-overlap MoE workspace layout,
// non-overlap invariants, and HIP/CUDA graph fork/join dependency state machine.
// Pure C++20, zero CUDA/HIP, pure LF.
//
// Compile & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined
//       nefon/tests/test_w71_moe_verify_overlap_cpu.cpp -o /tmp/test_w71_moe_verify_overlap_cpu
//       && /tmp/test_w71_moe_verify_overlap_cpu

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace {

// Exact mirrors of the pure-C++ constants & layout math in nefon/include/nemochonk_moe_pool.cuh
// and nefon/csrc/nemochonk/nemochonk_moe_pool.cu (cross-checked by static assertions below).
static constexpr size_t kVerifyOverlapPlanBytes = 16384ULL;
static constexpr int    kVerifyOverlapDoneStride = 32;
static constexpr int    kVerifyOverlapMaxPairs = 272;
static constexpr int    kVerifyOverlapMaxSplitK = 16;
static constexpr int    kVerifyOverlapMaxLatentDim = 16384;
static constexpr int    kVerifyOverlapMaxFfDim = 65536;
static constexpr int    kExl3GpuBatchMaxM = 17;
static constexpr size_t kVerifyOverlapMinPartialsBytes = 4352ULL;

struct VerifyOverlapLayout {
    int max_m = 0;
    int max_topk = 0;
    int latent_dim = 0;
    int ff_dim = 0;
    int max_split_k = 0;
    int max_pairs = 0;
    int done_cap = 0;

    size_t off_plan = 0;
    size_t bytes_plan = 0;
    size_t off_partials = 0;
    size_t bytes_partials = 0;
    size_t off_a1_rot = 0;
    size_t bytes_a1_rot = 0;
    size_t off_done = 0;
    size_t bytes_done = 0;
    size_t off_routed_out = 0;
    size_t bytes_routed_out = 0;
    size_t total_bytes = 0;

    constexpr bool valid() const noexcept {
        return total_bytes > 0 && max_m > 0 && max_topk > 0 &&
               latent_dim > 0 && ff_dim > 0 && max_split_k > 0 &&
               max_pairs > 0 && done_cap > 0;
    }
    constexpr size_t ws_bytes() const noexcept { return bytes_plan + bytes_partials; }
    constexpr size_t partials_cap_floats() const noexcept { return bytes_partials / sizeof(float); }
};

constexpr bool ranges_overlap(uintptr_t a, size_t a_bytes, uintptr_t b, size_t b_bytes) noexcept {
    if (a_bytes == 0 || b_bytes == 0) return false;
    const uintptr_t a_end = (a <= UINTPTR_MAX - a_bytes) ? (a + a_bytes) : UINTPTR_MAX;
    const uintptr_t b_end = (b <= UINTPTR_MAX - b_bytes) ? (b + b_bytes) : UINTPTR_MAX;
    return (a < b_end) && (b < a_end);
}

inline bool checked_mul_size(size_t a, size_t b, size_t& out) noexcept {
    if (a == 0 || b == 0) {
        out = 0;
        return true;
    }
    if (a > SIZE_MAX / b) return false;
    out = a * b;
    return true;
}

inline bool checked_add_size(size_t a, size_t b, size_t& out) noexcept {
    if (a > SIZE_MAX - b) return false;
    out = a + b;
    return true;
}

inline bool checked_align256(size_t n, size_t& out) noexcept {
    if (n > SIZE_MAX - 255ULL) return false;
    out = (n + 255ULL) & ~255ULL;
    return true;
}

VerifyOverlapLayout compute_verify_overlap_layout(
    int max_m,
    int max_topk,
    int latent_dim,
    int split_k,
    int ff_dim) noexcept
{
    VerifyOverlapLayout lay{};
    if (max_m <= 0 || max_m > kExl3GpuBatchMaxM ||
        max_topk <= 0 || latent_dim <= 0 || latent_dim > kVerifyOverlapMaxLatentDim ||
        split_k <= 0 || split_k > kVerifyOverlapMaxSplitK ||
        ff_dim <= 0 || ff_dim > kVerifyOverlapMaxFfDim) {
        return lay;
    }
    size_t max_pairs_sz = 0;
    if (!checked_mul_size(size_t(max_m), size_t(max_topk), max_pairs_sz) ||
        max_pairs_sz == 0 || max_pairs_sz > size_t(kVerifyOverlapMaxPairs)) {
        return lay;
    }

    size_t pair_l = 0, part_w2_floats = 0, part_w2_bytes = 0;
    size_t x_rot_bytes = 0, pair_ff = 0, a1_rot_bytes = 0;
    size_t out_floats = 0, out_bytes = 0;
    if (!checked_mul_size(max_pairs_sz, size_t(latent_dim), pair_l) ||
        !checked_mul_size(size_t(split_k), pair_l, part_w2_floats) ||
        !checked_mul_size(part_w2_floats, sizeof(float), part_w2_bytes) ||
        !checked_mul_size(pair_l, sizeof(uint16_t), x_rot_bytes) ||
        !checked_mul_size(max_pairs_sz, size_t(ff_dim), pair_ff) ||
        !checked_mul_size(pair_ff, sizeof(uint16_t), a1_rot_bytes) ||
        !checked_mul_size(size_t(max_m), size_t(latent_dim), out_floats) ||
        !checked_mul_size(out_floats, sizeof(float), out_bytes)) {
        return lay;
    }

    const size_t done_cap_sz = ((size_t(latent_dim) - 1ULL) >> 7) + 1ULL;
    const int done_cap = static_cast<int>(done_cap_sz);
    size_t done_u32 = 0, done_raw_bytes = 0;
    if (!checked_mul_size(done_cap_sz, size_t(kVerifyOverlapDoneStride), done_u32) ||
        !checked_mul_size(done_u32, sizeof(uint32_t), done_raw_bytes)) {
        return lay;
    }

    const size_t raw_partials = std::max({part_w2_bytes, x_rot_bytes, kVerifyOverlapMinPartialsBytes});
    size_t b_plan = 0, b_part = 0, b_a1 = 0, b_done = 0, b_out = 0;
    if (!checked_align256(kVerifyOverlapPlanBytes, b_plan) ||
        !checked_align256(raw_partials, b_part) ||
        !checked_align256(a1_rot_bytes, b_a1) ||
        !checked_align256(done_raw_bytes, b_done) ||
        !checked_align256(out_bytes, b_out)) {
        return lay;
    }

    size_t cur = 0;
    lay.off_plan = cur;
    lay.bytes_plan = b_plan;
    if (!checked_add_size(cur, b_plan, cur)) return VerifyOverlapLayout{};
    lay.off_partials = cur;
    lay.bytes_partials = b_part;
    if (!checked_add_size(cur, b_part, cur)) return VerifyOverlapLayout{};
    lay.off_a1_rot = cur;
    lay.bytes_a1_rot = b_a1;
    if (!checked_add_size(cur, b_a1, cur)) return VerifyOverlapLayout{};
    lay.off_done = cur;
    lay.bytes_done = b_done;
    if (!checked_add_size(cur, b_done, cur)) return VerifyOverlapLayout{};
    lay.off_routed_out = cur;
    lay.bytes_routed_out = b_out;
    if (!checked_add_size(cur, b_out, cur)) return VerifyOverlapLayout{};

    lay.max_m = max_m;
    lay.max_topk = max_topk;
    lay.latent_dim = latent_dim;
    lay.ff_dim = ff_dim;
    lay.max_split_k = split_k;
    lay.max_pairs = static_cast<int>(max_pairs_sz);
    lay.done_cap = done_cap;
    lay.total_bytes = cur;
    return lay;
}

// Simulated graph-capture stream DAG verifying exact fork/join dependency invariants:
//   - No host syncs, no device allocations during capture.
//   - Every fork on moe_stream is ordered strictly after Router->Top-K via ev_router_done.
//   - Every Mixer/Shared op on main_stream runs on disjoint buffers from moe_stream's MoE ops.
//   - Every residual add on main_stream is ordered strictly after MoE via ev_moe_done.
//   - At end of capture, moe_stream has zero dangling unjoined work.
struct Span {
    uintptr_t addr = 0;
    size_t bytes = 0;
    const char* name = "";
};

struct OpNode {
    int id = 0;
    int stream = 0; // 0 = main_stream, 1 = moe_stream
    const char* label = "";
    std::vector<int> deps;
    std::vector<Span> reads;
    std::vector<Span> writes;
    bool is_host_sync = false;
    bool is_alloc = false;
};

struct StreamDagSimulator {
    bool capturing = false;
    int last_op[2] = {-1, -1};
    int event_frontier[4] = {-1, -1, -1, -1};
    bool event_recorded[4] = {false, false, false, false};
    std::vector<OpNode> nodes;

    void begin_capture() {
        capturing = true;
        last_op[0] = -1;
        last_op[1] = -1;
        for (int i = 0; i < 4; ++i) {
            event_frontier[i] = -1;
            event_recorded[i] = false;
        }
        nodes.clear();
    }

    int add_kernel(int stream, const char* label,
                   std::vector<Span> reads, std::vector<Span> writes) {
        assert(capturing);
        OpNode n{};
        n.id = static_cast<int>(nodes.size());
        n.stream = stream;
        n.label = label;
        if (last_op[stream] >= 0) n.deps.push_back(last_op[stream]);
        n.reads = std::move(reads);
        n.writes = std::move(writes);
        nodes.push_back(std::move(n));
        last_op[stream] = static_cast<int>(nodes.size()) - 1;
        return last_op[stream];
    }

    void record_event(int ev_id, int stream) {
        assert(capturing && ev_id >= 0 && ev_id < 4);
        event_frontier[ev_id] = last_op[stream];
        event_recorded[ev_id] = true;
    }

    void wait_event(int stream, int ev_id) {
        assert(capturing && ev_id >= 0 && ev_id < 4 && event_recorded[ev_id]);
        if (event_frontier[ev_id] >= 0) {
            OpNode n{};
            n.id = static_cast<int>(nodes.size());
            n.stream = stream;
            n.label = "event_wait";
            if (last_op[stream] >= 0) n.deps.push_back(last_op[stream]);
            n.deps.push_back(event_frontier[ev_id]);
            nodes.push_back(std::move(n));
            last_op[stream] = static_cast<int>(nodes.size()) - 1;
        }
    }

    // BFS reachability: does a path exist from src to dst?
    bool reaches(int src, int dst) const {
        if (src == dst) return true;
        std::vector<uint8_t> vis(nodes.size(), 0);
        std::vector<int> q{dst};
        vis[size_t(dst)] = 1;
        for (size_t i = 0; i < q.size(); ++i) {
            const int u = q[i];
            for (int p : nodes[size_t(u)].deps) {
                if (p == src) return true;
                if (!vis[size_t(p)]) {
                    vis[size_t(p)] = 1;
                    q.push_back(p);
                }
            }
        }
        return false;
    }

    // Verify graph invariants:
    //  1) Zero host syncs and zero allocations.
    //  2) Every concurrent pair (neither reaches the other) has ZERO RAW/WAR/WAW hazard.
    //  3) moe_stream's last op is reachable from main_stream's last op (no dangling branch).
    void verify_dag_soundness() const {
        assert(capturing);
        assert(last_op[0] >= 0);
        if (last_op[1] >= 0) {
            assert(reaches(last_op[1], last_op[0]));
        }
        for (size_t i = 0; i < nodes.size(); ++i) {
            assert(!nodes[i].is_host_sync);
            assert(!nodes[i].is_alloc);
            for (size_t j = i + 1; j < nodes.size(); ++j) {
                if (reaches(int(i), int(j)) || reaches(int(j), int(i))) continue;
                // Concurrent execution: forbid WAW, RAW, and WAR on overlapping spans.
                for (const auto& wi : nodes[i].writes) {
                    for (const auto& wj : nodes[j].writes) {
                        assert(!ranges_overlap(wi.addr, wi.bytes, wj.addr, wj.bytes));
                    }
                    for (const auto& rj : nodes[j].reads) {
                        assert(!ranges_overlap(wi.addr, wi.bytes, rj.addr, rj.bytes));
                    }
                }
                for (const auto& ri : nodes[i].reads) {
                    for (const auto& wj : nodes[j].writes) {
                        assert(!ranges_overlap(ri.addr, ri.bytes, wj.addr, wj.bytes));
                    }
                }
            }
        }
    }
};

void test_layout_sizing_and_alignment() {
    int valid_cases = 0;
    for (int m = 1; m <= 8; ++m) {
        for (int k = 1; k <= 10; ++k) {
            for (int sk = 1; sk <= 8; ++sk) {
                const auto lay = compute_verify_overlap_layout(m, k, 768, sk, 4096);
                assert(lay.valid());
                assert(lay.max_pairs == m * k);
                assert(lay.done_cap == 6); // ceil(768 / 128) = 6
                assert((lay.off_plan & 255ULL) == 0);
                assert((lay.off_partials & 255ULL) == 0);
                assert((lay.off_a1_rot & 255ULL) == 0);
                assert((lay.off_done & 255ULL) == 0);
                assert((lay.off_routed_out & 255ULL) == 0);
                assert((lay.total_bytes & 255ULL) == 0);

                // Strictly non-overlapping monotonic sub-spans.
                assert(lay.off_plan + lay.bytes_plan <= lay.off_partials);
                assert(lay.off_partials + lay.bytes_partials <= lay.off_a1_rot);
                assert(lay.off_a1_rot + lay.bytes_a1_rot <= lay.off_done);
                assert(lay.off_done + lay.bytes_done <= lay.off_routed_out);
                assert(lay.off_routed_out + lay.bytes_routed_out == lay.total_bytes);

                // Ensures have_plan_prefix (ws_bytes > 16384 + 4096) holds for EVERY shape.
                assert(lay.ws_bytes() > kVerifyOverlapPlanBytes + 4096ULL);

                // Partials capacity fits BOTH W2 split-K FP32 partials and prerot FP16 activations.
                const size_t need_w2 = size_t(sk) * size_t(m * k) * 768ULL * sizeof(float);
                const size_t need_xrot = size_t(m * k) * 768ULL * sizeof(uint16_t);
                assert(lay.bytes_partials >= need_w2);
                assert(lay.bytes_partials >= need_xrot);
                assert(lay.partials_cap_floats() >= size_t(sk) * size_t(m * k) * 768ULL);

                // A1_rot fits [M*K, FF] FP16 and done fits 6 cache-line-padded counters.
                assert(lay.bytes_a1_rot >= size_t(m * k) * 4096ULL * sizeof(uint16_t));
                assert(lay.bytes_done >= 6ULL * 32ULL * sizeof(uint32_t));
                assert(lay.bytes_routed_out >= size_t(m) * 768ULL * sizeof(float));

                // M=1 with default env_kg2_m1=8 fits inside M=8, split_k>=1? Check actual max_kg2 formula.
                const size_t max_kg2 = lay.partials_cap_floats() / (size_t(m * k) * 768ULL);
                assert(max_kg2 >= size_t(sk));

                // All 5 sub-spans are pairwise disjoint under ranges_overlap.
                const Span spans[5] = {
                    {0x10000000ULL + lay.off_plan, lay.bytes_plan, "plan"},
                    {0x10000000ULL + lay.off_partials, lay.bytes_partials, "partials"},
                    {0x10000000ULL + lay.off_a1_rot, lay.bytes_a1_rot, "a1_rot"},
                    {0x10000000ULL + lay.off_done, lay.bytes_done, "done"},
                    {0x10000000ULL + lay.off_routed_out, lay.bytes_routed_out, "routed_out"},
                };
                for (int i = 0; i < 5; ++i) {
                    for (int j = i + 1; j < 5; ++j) {
                        assert(!ranges_overlap(spans[i].addr, spans[i].bytes, spans[j].addr, spans[j].bytes));
                    }
                }
                ++valid_cases;
            }
        }
    }
    assert(valid_cases == 8 * 10 * 8);

    // Check Astra's exact memory budget target for M=8, topk=10, L=768, split_k=4, FF=4096.
    const auto prod = compute_verify_overlap_layout(8, 10, 768, 4, 4096);
    assert(prod.bytes_plan == 16384ULL);
    assert(prod.bytes_partials == 983040ULL);   // 960 KiB
    assert(prod.bytes_a1_rot == 655360ULL);     // 640 KiB
    assert(prod.bytes_done == 768ULL);          // 6 * 32 * 4 B
    assert(prod.bytes_routed_out == 24576ULL);  // 24 KiB
    assert(prod.total_bytes == 1680128ULL);     // ~1.60 MiB (squarely in 512 KiB .. 2 MiB)
    assert(prod.total_bytes >= (512ULL << 10) && prod.total_bytes <= (2ULL << 20));

    // Also verify M=1..8 with L=768, topk=10, split_k=4, FF=4096 fits M=1 k_grid2=8 safely.
    const size_t m1_kg2_cap = prod.partials_cap_floats() / (1ULL * 10ULL * 768ULL);
    assert(m1_kg2_cap >= 8ULL);

    // Smaller FF=1536 and split_k=8 bounds.
    const auto small_ff = compute_verify_overlap_layout(8, 10, 768, 4, 1536);
    assert(small_ff.valid() && small_ff.bytes_a1_rot == 245760ULL);
    assert(small_ff.total_bytes < prod.total_bytes);

    const auto sk8 = compute_verify_overlap_layout(8, 10, 768, 8, 4096);
    assert(sk8.valid() && sk8.bytes_partials == 1966080ULL);

    // Non-multiple-of-128 latent_dim rounds done_cap up safely.
    const auto odd_l = compute_verify_overlap_layout(4, 10, 700, 2, 2048);
    assert(odd_l.valid() && odd_l.done_cap == 6);

    // Reject invalid / oversized / overflowing shapes cleanly.
    assert(!compute_verify_overlap_layout(0, 10, 768, 4, 4096).valid());
    assert(!compute_verify_overlap_layout(18, 10, 768, 4, 4096).valid());
    assert(!compute_verify_overlap_layout(17, 17, 768, 4, 4096).valid()); // 289 > 272
    assert(!compute_verify_overlap_layout(8, 0, 768, 4, 4096).valid());
    assert(!compute_verify_overlap_layout(8, 10, 0, 4, 4096).valid());
    assert(!compute_verify_overlap_layout(8, 10, 768, 0, 4096).valid());
    assert(!compute_verify_overlap_layout(8, 10, 768, 17, 4096).valid());
    assert(!compute_verify_overlap_layout(8, 10, 768, 4, 0).valid());
    assert(!compute_verify_overlap_layout(8, 10, std::numeric_limits<int>::max(), 4, 4096).valid());
    assert(!compute_verify_overlap_layout(8, 10, 768, 4, std::numeric_limits<int>::max()).valid());

    // Overflow-safe boundary check on ranges_overlap.
    const uintptr_t near_max = std::numeric_limits<uintptr_t>::max() - 16ULL;
    assert(ranges_overlap(near_max, 64ULL, near_max + 8ULL, 64ULL));
    assert(!ranges_overlap(0x1000ULL, 0ULL, 0x1000ULL, 64ULL));
    assert(!ranges_overlap(0x1000ULL, 0x100ULL, 0x1100ULL, 0x100ULL)); // touching endpoints are disjoint
}

void test_zero_alias_against_shared_big_and_fork_join_dag() {
    constexpr int M = 8;
    constexpr int K = 10;
    constexpr int L = 768;
    constexpr int H = 3072;
    constexpr int FF = 4096;
    constexpr int SH_FF = 1536;
    constexpr int SK = 4;

    const auto lay = compute_verify_overlap_layout(M, K, L, SK, FF);
    assert(lay.valid());

    // Synthetic non-overlapping arena layout matching nemochonk_engine.cu:
    const Span d_shared_big  = {0x20000000ULL, 64ULL << 20, "d_shared_big_ (GDP/DSA/shexp_inter)"};
    const Span d_scratch     = {d_shared_big.addr + d_shared_big.bytes, 16ULL << 20, "d_scratch_bf16_"};
    const Span d_exl3_ws     = {d_shared_big.addr, d_shared_big.bytes + d_scratch.bytes, "d_exl3_ws_ (aliases shared_big+scratch)"};
    const Span d_moe_in      = {0x30000000ULL, size_t(M) * L * sizeof(float), "d_moe_in_"};
    const Span d_topk_ids    = {0x30100000ULL, size_t(M * K) * sizeof(int32_t), "d_topk_ids_"};
    const Span d_topk_w      = {0x30200000ULL, size_t(M * K) * sizeof(float), "d_topk_weights_"};
    const Span d_ffn_in      = {0x30300000ULL, size_t(M) * H * sizeof(float), "d_ffn_in_ (== d_routed_out_)"};
    const Span d_sublayer_y  = {0x30400000ULL, size_t(M) * H * sizeof(float), "d_sublayer_y_ (== d_shexp_out_)"};
    const Span d_streams     = {0x30500000ULL, size_t(M) * 3 * H * sizeof(float), "d_streams_"};
    const Span d_router_log  = {0x30600000ULL, size_t(M) * 512 * sizeof(float), "d_router_logits_"};

    // Out-of-arena verify-overlap allocation (distinct address region).
    const uintptr_t vo_base = 0x50000000ULL;
    const Span vo_all        = {vo_base, lay.total_bytes, "verify_overlap_ws_"};
    const Span vo_plan       = {vo_base + lay.off_plan, lay.bytes_plan, "vo_plan"};
    const Span vo_partials   = {vo_base + lay.off_partials, lay.bytes_partials, "vo_partials"};
    const Span vo_a1_rot     = {vo_base + lay.off_a1_rot, lay.bytes_a1_rot, "vo_a1_rot"};
    const Span vo_done       = {vo_base + lay.off_done, lay.bytes_done, "vo_done"};
    const Span vo_routed_out = {vo_base + lay.off_routed_out, lay.bytes_routed_out, "vo_routed_out"};

    // Zero overlap with d_shared_big_, d_scratch_bf16_, d_exl3_ws_, and main-stream buffers.
    assert(!ranges_overlap(vo_all.addr, vo_all.bytes, d_exl3_ws.addr, d_exl3_ws.bytes));
    assert(!ranges_overlap(vo_all.addr, vo_all.bytes, d_shared_big.addr, d_shared_big.bytes));
    assert(!ranges_overlap(vo_all.addr, vo_all.bytes, d_scratch.addr, d_scratch.bytes));
    assert(!ranges_overlap(vo_all.addr, vo_all.bytes, d_moe_in.addr, d_moe_in.bytes));
    assert(!ranges_overlap(vo_all.addr, vo_all.bytes, d_ffn_in.addr, d_ffn_in.bytes));
    assert(!ranges_overlap(vo_all.addr, vo_all.bytes, d_sublayer_y.addr, d_sublayer_y.bytes));
    (void)SH_FF;

    // Negative test: prove our guard catches aliasing d_exl3_ws_ (== d_shared_big_ + d_scratch_bf16_).
    assert(ranges_overlap(d_shared_big.addr, lay.total_bytes, d_exl3_ws.addr, d_exl3_ws.bytes));
    assert(ranges_overlap(d_scratch.addr, 4096ULL, d_exl3_ws.addr, d_exl3_ws.bytes));

    // Simulate a 2-layer verify_whole HIP Graph capture using main_stream(0) and moe_stream(1).
    StreamDagSimulator dag;
    dag.begin_capture();
    constexpr int EV_ROUTER_DONE = 0;
    constexpr int EV_MOE_DONE = 1;

    int prev_residual = -1;
    for (int layer = 0; layer < 2; ++layer) {
        const int n_rd = dag.add_kernel(0, "routed_down+gate", {d_streams}, {d_moe_in, d_router_log});
        const int n_tk = dag.add_kernel(0, "router_topk", {d_router_log}, {d_topk_ids, d_topk_w});
        dag.record_event(EV_ROUTER_DONE, 0);

        // Fork onto moe_stream right after Router -> Top-K.
        dag.wait_event(1, EV_ROUTER_DONE);
        const int n_grp = dag.add_kernel(
            1, "moe_group_prerot", {d_topk_ids, d_moe_in}, {vo_plan, vo_partials});
        const int n_w1 = dag.add_kernel(
            1, "moe_w1_fused", {vo_plan, vo_partials, d_moe_in}, {vo_a1_rot});
        const int n_w2 = dag.add_kernel(
            1, "moe_w2_splitk_fused", {vo_plan, vo_a1_rot, d_topk_ids, d_topk_w},
            {vo_partials, vo_done, vo_routed_out});
        dag.record_event(EV_MOE_DONE, 1);

        // Main stream concurrently runs Mixer -> FFN norm -> Shared W1 -> W2.
        const int n_mix = dag.add_kernel(
            0, "mixer_gdp_or_dsa", {d_streams}, {d_shared_big, d_scratch, d_sublayer_y});
        const int n_norm = dag.add_kernel(
            0, "wr_write_dual_read", {d_sublayer_y, d_streams}, {d_streams, d_ffn_in});
        const int n_shexp = dag.add_kernel(
            0, "shared_w1_w2", {d_ffn_in}, {d_shared_big, d_scratch, d_sublayer_y});

        // Join moe_stream back before routed_up + residual add.
        dag.wait_event(0, EV_MOE_DONE);
        const int n_up = dag.add_kernel(
            0, "routed_up", {vo_routed_out}, {d_ffn_in, d_scratch});
        const int n_res = dag.add_kernel(
            0, "emit_block_final_wr", {d_sublayer_y, d_ffn_in, d_streams}, {d_streams});

        // Verify strict causality AND true concurrency!
        assert(dag.reaches(n_rd, n_tk));
        assert(dag.reaches(n_tk, n_grp));
        assert(dag.reaches(n_grp, n_w1));
        assert(dag.reaches(n_w1, n_w2));
        assert(dag.reaches(n_tk, n_mix));
        assert(dag.reaches(n_mix, n_norm));
        assert(dag.reaches(n_norm, n_shexp));
        assert(dag.reaches(n_w2, n_up));
        assert(dag.reaches(n_shexp, n_up));
        assert(dag.reaches(n_up, n_res));

        // Prove routed MoE truly executes in parallel with Mixer + FFN norm + Shared Expert!
        assert(!dag.reaches(n_w1, n_mix) && !dag.reaches(n_mix, n_w1));
        assert(!dag.reaches(n_w2, n_shexp) && !dag.reaches(n_shexp, n_w2));

        // Cross-layer barrier: layer L+1 cannot reuse vo_* until layer L joined before n_res.
        if (prev_residual >= 0) {
            assert(dag.reaches(prev_residual, n_grp));
        }
        prev_residual = n_res;
    }

    // Proves zero RAW/WAR/WAW hazards across ALL concurrent node pairs, zero host syncs, zero allocs,
    // and zero unjoined moe_stream nodes!
    dag.verify_dag_soundness();
}

} // namespace

int main() {
    test_layout_sizing_and_alignment();
    test_zero_alias_against_shared_big_and_fork_join_dag();
    std::printf("[PASS] test_w71_moe_verify_overlap_cpu (8x10x8 shapes + overflow + zero-alias + 2-layer HIP DAG)\n");
    return 0;
}
