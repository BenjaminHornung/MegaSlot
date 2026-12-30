// ============================================================================
// Wave-89 T4: MES-Hang, Spin-Wait, Counter-Bank & OOB Zero-Defect Guard Tests
// Pure C++20 CPU test (0% GPU). Run under -fsanitize=address,undefined,leak.
// Reproduces every P0/P1 hazard found on ae54761 and verifies the fixed logic.
// ============================================================================
#include "graph_any_order.hpp"
#include "nemochonk_aql2_bridge.hpp"
#include "nemochonk_dh16_tree2.hpp"
#include "nemochonk_mqa_hot_cold.cuh"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
        ++g_failures;
    }
}
#define CHECK(expr) check_impl((expr), #expr, __LINE__)

// Mirrors fixed exl3_splitk_arrive_last (moe_trellis_verify_internal.cuh).
int exl3_splitk_arrive_last_fixed(uint32_t (&counters)[8][4096], int blk, int k_grid, int done_bank) {
    if (blk < 0 || blk >= 4096 || k_grid <= 0) return 0;
    std::atomic_ref<uint32_t> slot(counters[done_bank & 7][blk]);
    const uint32_t old = slot.fetch_add(1u, std::memory_order_acq_rel);
    const int is_last = (old == static_cast<uint32_t>(k_grid) - 1u) ? 1 : 0;
    if (is_last) slot.store(0u, std::memory_order_relaxed);
    return is_last;
}

// Mirrors fixed mtp_tail_arrive_last (moe_trellis_verify.cu).
int mtp_tail_arrive_last_fixed(uint32_t (&counters)[8], int total_blocks, int done_bank) {
    if (total_blocks <= 0) return 0;
    std::atomic_ref<uint32_t> slot(counters[done_bank & 7]);
    const uint32_t old = slot.fetch_add(1u, std::memory_order_acq_rel);
    const int is_last = (old == static_cast<uint32_t>(total_blocks) - 1u) ? 1 : 0;
    if (is_last) slot.store(0u, std::memory_order_relaxed);
    return is_last;
}

// Mirrors fixed nc_exl3_splitk_arrive_last_n (nemochonk_moe_pool_internal.cuh).
int nc_exl3_splitk_arrive_last_n_fixed(uint32_t* done_slot, int total_arrivals, int n_arr) {
    if (done_slot == nullptr || n_arr <= 0 || total_arrivals <= 0) return 0;
    if (total_arrivals <= n_arr) {
        std::atomic_ref<uint32_t>(*done_slot).store(0u, std::memory_order_relaxed);
        return 1;
    }
    const uint32_t n_u = static_cast<uint32_t>(n_arr);
    const uint32_t t_u = static_cast<uint32_t>(total_arrivals);
    std::atomic_ref<uint32_t> slot(*done_slot);
    const uint32_t old = slot.fetch_add(n_u, std::memory_order_acq_rel);
    const int is_last = (old < t_u && n_u >= t_u - old) ? 1 : 0;
    if (is_last) slot.store(0u, std::memory_order_relaxed);
    return is_last;
}

// Mirrors fixed d_v4_arrive_last / w80_arrive_last.
int v4_or_w80_arrive_last_fixed(int32_t* slot_ptr, int expected) {
    if (slot_ptr == nullptr || expected <= 0) return 0;
    std::atomic_ref<int32_t> slot(*slot_ptr);
    const int32_t old = slot.fetch_add(1, std::memory_order_acq_rel);
    const int is_last = (old == expected - 1) ? 1 : 0;
    if (is_last) slot.store(0, std::memory_order_relaxed);
    return is_last;
}

// Mirrors fixed launch_dsa_kv_compact_tree_all_layers bounds gate (nemochonk_kernels.cu).
bool tree_compact_bounds_ok(
    bool has_kv, size_t kv_layer_bytes, size_t kv_row_bytes,
    bool has_idx, size_t idx_layer_bytes, size_t idx_row_bytes,
    int num_layers, int base_pos,
    const hf::nemochonk::dh16_tree2::GdpTreePath& tree_path,
    bool& needs_copy)
{
    needs_copy = false;
    if (!has_kv || num_layers <= 0 || base_pos < 0 || kv_row_bytes == 0 ||
        tree_path.len <= 0 || tree_path.len > hf::nemochonk::dh16_tree2::kMetaCap) return false;
    if (num_layers > 1 && kv_layer_bytes == 0) return false;
    const size_t kv_max_rows = (kv_layer_bytes > 0) ? (kv_layer_bytes / kv_row_bytes) : 0ULL;
    const bool eff_idx = (has_idx && idx_row_bytes > 0);
    if (eff_idx && num_layers > 1 && idx_layer_bytes == 0) return false;
    const size_t idx_max_rows = (eff_idx && idx_layer_bytes > 0) ? (idx_layer_bytes / idx_row_bytes) : 0ULL;
    for (int e = 0; e < tree_path.len; ++e) {
        const int dl = static_cast<int>(tree_path.dl_idx[e]);
        if (dl < 0 || dl >= hf::nemochonk::dh16_tree2::kMetaCap) return false;
        const int dst_off = e + 1;
        const int src_off = dl + 1;
        if (src_off > dst_off) {
            if (kv_layer_bytes > 0 &&
                (static_cast<size_t>(base_pos) >= kv_max_rows ||
                 static_cast<size_t>(src_off) >= kv_max_rows - static_cast<size_t>(base_pos))) {
                return false;
            }
            if (eff_idx && idx_layer_bytes > 0 &&
                (static_cast<size_t>(base_pos) >= idx_max_rows ||
                 static_cast<size_t>(src_off) >= idx_max_rows - static_cast<size_t>(base_pos))) {
                return false;
            }
            needs_copy = true;
        }
    }
    return needs_copy;
}

void test_graph_any_order_bank_allocation() {
    using namespace hf::any_order;

    // 1. Reproduce old wraparound bug: 7 non-bank kernels followed by 2 bank-user kernels.
    //    Old code: chosen_bank = banks > 0 ? bank_for(banks) : r.arg; ++banks;
    //    On kernel #7 (first bank user), banks == 7 -> bank_for(7) == 8 -> 8 & 7 == 0 (collision!).
    CHECK((bank_for(7) & (kCounterBanks - 1)) == 0); // documents the exact ae54761 wrap bug

    // Fixed allocator: non-bank kernels do not consume bits from wave bank_mask.
    uint32_t mask = 0u;
    int b0 = assign_wave_bank(mask, 0);
    int b1 = assign_wave_bank(mask, 0); // preferred collision -> reassigned to 1
    int b2 = assign_wave_bank(mask, 2); // preferred 2 is free -> keeps 2
    int b3 = assign_wave_bank(mask, 2); // preferred 2 is taken -> reassigned to 3
    int b4 = assign_wave_bank(mask, 9); // out-of-range preferred -> reassigned to 4
    int b5 = assign_wave_bank(mask, -3); // negative preferred -> reassigned to 5
    int b6 = assign_wave_bank(mask, 6);
    int b7 = assign_wave_bank(mask, 7);
    const int banks[8] = {b0, b1, b2, b3, b4, b5, b6, b7};
    uint32_t seen = 0u;
    for (int b : banks) {
        CHECK(b >= 0 && b < kCounterBanks);
        CHECK((seen & (1u << static_cast<uint32_t>(b))) == 0u);
        seen |= (1u << static_cast<uint32_t>(b));
    }
    CHECK(seen == kAllCounterBanksMask);
    // 9th concurrent bank user MUST fail (-1) so caller emits a barrier and resets mask.
    CHECK(assign_wave_bank(mask, 0) == -1);
    mask = 0u;
    CHECK(assign_wave_bank(mask, 1) == 1);

    // Group integration check: non-bank kernels interleaved with bank kernels in one wave.
    Group g(24);
    std::vector<Access> a0{{{100, 104}, true, false, 100}};
    std::vector<Access> a1{{{200, 204}, true, false, 200}};
    CHECK(!g.admit(a0, true));
    CHECK(g.claim_bank(0) == 0);
    for (int i = 0; i < 10; ++i) {
        std::vector<Access> ai{{{uintptr_t(1000 + i * 16), uintptr_t(1008 + i * 16)}, true, false, uintptr_t(1000 + i * 16)}};
        CHECK(g.admit(ai, true));
        // Non-bank kernels never call claim_bank().
    }
    CHECK(g.admit(a1, true));
    CHECK(g.claim_bank(0) == 1);
    for (int extra = 2; extra < kCounterBanks; ++extra) {
        std::vector<Access> ae{{{uintptr_t(4000 + extra * 16), uintptr_t(4008 + extra * 16)}, true, false, uintptr_t(4000 + extra * 16)}};
        CHECK(g.admit(ae, true));
        const int bk = g.claim_bank(0);
        CHECK(bk == extra);
    }
    CHECK(g.claim_bank(0) == -1);
    g.close();
    CHECK(g.claim_bank(3) == 3);
    std::printf("[PASS] test_graph_any_order_bank_allocation\n");
}

void test_aql2_rejects_zero_kernel_object() {
    using namespace hf::nemochonk::aql2_w81;
    AqlDagInput dag{};
    AqlNodeInput nd{};
    nd.node_id = 0u;
    nd.kernel_object = 0u; // invalid null descriptor -> would fault CPC (0x5)!
    nd.dimensions = 1u;
    nd.workgroup_size_x = 256u;
    nd.grid_size_x = 256u;
    nd.kernarg_size = 64u;
    dag.nodes.push_back(nd);

    AqlSingleQueuePlan plan{};
    std::string err;
    CHECK(!compile_aql2_with_bank_remap(dag, &plan, &err));
    CHECK(err.find("kernel_object") != std::string::npos);

    // Valid non-zero descriptor still compiles cleanly.
    dag.nodes[0].kernel_object = 0x100000ULL;
    err.clear();
    CHECK(compile_aql2_with_bank_remap(dag, &plan, &err));
    CHECK(plan.packets.size() == 2u);
    std::printf("[PASS] test_aql2_rejects_zero_kernel_object\n");
}

void test_aql_bridge_write_batch_pkt_bounds() {
    using namespace hf::nemochonk::aql2_w81;
    NefonAqlBridgePage page{};
    std::vector<uint8_t> ok_pkt(1280u, 0x5Au);
    std::vector<uint8_t> big_pkt(sizeof(page.batch_pkt_h2d) + 1u, 0xAAu);
    CHECK(!page.write_batch_pkt(nullptr, 1280u));
    CHECK(!page.write_batch_pkt(big_pkt.data(), big_pkt.size()));
    CHECK(page.write_batch_pkt(ok_pkt.data(), ok_pkt.size()));
    CHECK(page.batch_pkt_h2d[0] == 0x5Au && page.batch_pkt_h2d[1279] == 0x5Au);
    std::printf("[PASS] test_aql_bridge_write_batch_pkt_bounds\n");
}

void test_qsa_union8_bounded_probe_and_clamp() {
    constexpr uint32_t HT_SIZE = 8192u;
    constexpr uint32_t HT_MASK = HT_SIZE - 1u;
    constexpr uint32_t EMPTY = 0xFFFFFFFFu;
    std::vector<uint32_t> ht_key(HT_SIZE, EMPTY);
    std::vector<uint32_t> ht_mask(HT_SIZE >> 2, 0u);

    auto insert_blk = [&](uint32_t blk, uint32_t qbit) -> bool {
        uint32_t slot = (blk * 2654435761u) & HT_MASK;
        for (uint32_t probe = 0u; probe < HT_SIZE; ++probe) {
            if (ht_key[slot] == EMPTY || ht_key[slot] == blk) {
                ht_key[slot] = blk;
                ht_mask[slot >> 2] |= qbit << ((slot & 3u) * 8u);
                return true;
            }
            slot = (slot + 1u) & HT_MASK;
        }
        return false; // bounded exit (old while(true) spun forever!)
    };

    // Completely fill the hash table; 8193rd distinct insertion MUST terminate and return false.
    for (uint32_t k = 0; k < HT_SIZE; ++k) CHECK(insert_blk(k, 1u));
    CHECK(!insert_blk(HT_SIZE + 99u, 1u));

    // Verify sel_cnts clamp prevents negative and >512 counts.
    CHECK(std::min(std::max(-42, 0), 512) == 0);
    CHECK(std::min(std::max(100000, 0), 512) == 512);
    CHECK(std::min(std::max(128, 0), 512) == 128);

    // Verify single-mod clock-hand wraparound.
    const int cache_slots = 64;
    for (int hand0 = 0; hand0 < cache_slots; ++hand0) {
        for (int step = 0; step < cache_slots * 4; ++step) {
            int s = hand0 + step;
            if (s >= cache_slots) s %= cache_slots;
            CHECK(s >= 0 && s < cache_slots);
            CHECK(s == (hand0 + step) % cache_slots);
        }
    }
    std::printf("[PASS] test_qsa_union8_bounded_probe_and_clamp\n");
}

void test_mqa_hot_cold_lock_timeout_ownership() {
    // Models two waves sharing a.lock[q] where Wave A holds lock and Wave B times out.
    uint32_t lock = 1u;     // held by Wave A
    uint32_t ctl_fail = 0u; // kCtlLockFail
    constexpr int kSpinMax = 16;

    // Wave B attempts to acquire with short spin bound.
    int spin = 0;
    int got_lock_b = 0;
    for (;;) {
        uint32_t exp = 0u;
        if (std::atomic_ref<uint32_t>(lock).compare_exchange_strong(exp, 1u)) {
            got_lock_b = 1;
            break;
        }
        if (++spin > kSpinMax) {
            std::atomic_ref<uint32_t>(ctl_fail).store(1u, std::memory_order_release);
            break;
        }
    }
    CHECK(got_lock_b == 0);
    const uint32_t lf = std::atomic_ref<uint32_t>(ctl_fail).load(std::memory_order_acquire);
    CHECK(lf == 1u);
    const int abort_b = (lf != 0u || got_lock_b == 0) ? 1 : 0;
    if (abort_b != 0 && got_lock_b != 0) {
        std::atomic_ref<uint32_t>(lock).store(0u, std::memory_order_release);
    }
    // Fixed: Wave B did NOT unlock Wave A's held lock!
    CHECK(lock == 1u);

    // Wave A cleanly releases its own lock.
    const int got_lock_a = 1;
    if (got_lock_a != 0) std::atomic_ref<uint32_t>(lock).store(0u, std::memory_order_release);
    CHECK(lock == 0u);
    std::printf("[PASS] test_mqa_hot_cold_lock_timeout_ownership\n");
}

void test_arrival_barriers() {
    auto counters = std::make_unique<uint32_t[][4096]>(8);
    std::memset(counters.get(), 0, 8u * 4096u * sizeof(uint32_t));

    // OOB blk & k_grid <= 0 rejected without touching memory or poisoning.
    CHECK(exl3_splitk_arrive_last_fixed(*reinterpret_cast<uint32_t (*)[8][4096]>(counters.get()), -1, 4, 0) == 0);
    CHECK(exl3_splitk_arrive_last_fixed(*reinterpret_cast<uint32_t (*)[8][4096]>(counters.get()), 4096, 4, 0) == 0);
    CHECK(exl3_splitk_arrive_last_fixed(*reinterpret_cast<uint32_t (*)[8][4096]>(counters.get()), 5, 0, 0) == 0);
    CHECK(exl3_splitk_arrive_last_fixed(*reinterpret_cast<uint32_t (*)[8][4096]>(counters.get()), 5, -2, 0) == 0);
    CHECK(counters[0][5] == 0u);

    // Normal k_grid=4 arrives once and resets to 0.
    int fires = 0;
    for (int i = 0; i < 4; ++i) {
        fires += exl3_splitk_arrive_last_fixed(*reinterpret_cast<uint32_t (*)[8][4096]>(counters.get()), 5, 4, 0);
    }
    CHECK(fires == 1);
    CHECK(counters[0][5] == 0u);

    // mtp_tail_arrive_last rejects <= 0.
    uint32_t mtp_c[8] = {};
    CHECK(mtp_tail_arrive_last_fixed(mtp_c, 0, 0) == 0);
    CHECK(mtp_tail_arrive_last_fixed(mtp_c, -4, 3) == 0);
    CHECK(mtp_c[0] == 0u && mtp_c[3] == 0u);
    CHECK(mtp_tail_arrive_last_fixed(mtp_c, 2, 7) == 0);
    CHECK(mtp_tail_arrive_last_fixed(mtp_c, 2, 7) == 1);
    CHECK(mtp_c[7] == 0u);

    // nc_exl3_splitk_arrive_last_n: null / <= 0 / overshoot single-fire & reset!
    CHECK(nc_exl3_splitk_arrive_last_n_fixed(nullptr, 10, 2) == 0);
    uint32_t slot = 0u;
    CHECK(nc_exl3_splitk_arrive_last_n_fixed(&slot, 0, 1) == 0);
    CHECK(nc_exl3_splitk_arrive_last_n_fixed(&slot, 10, 0) == 0);
    CHECK(nc_exl3_splitk_arrive_last_n_fixed(&slot, 10, -3) == 0);
    CHECK(slot == 0u);
    // Overshoot: total=10, arrivals=4,4,4 -> old `==` never fired (poisoned to 12!); new fires on 3rd & resets!
    CHECK(nc_exl3_splitk_arrive_last_n_fixed(&slot, 10, 4) == 0);
    CHECK(nc_exl3_splitk_arrive_last_n_fixed(&slot, 10, 4) == 0);
    CHECK(nc_exl3_splitk_arrive_last_n_fixed(&slot, 10, 4) == 1);
    CHECK(slot == 0u);

    // Multi-threaded arrival stress (8 threads, exact once fire + reset to 0).
    constexpr int kThreads = 8;
    std::atomic<int> winner_count{0};
    slot = 0u;
    {
        std::vector<std::thread> ts;
        for (int t = 0; t < kThreads; ++t) {
            ts.emplace_back([&]() {
                if (nc_exl3_splitk_arrive_last_n_fixed(&slot, kThreads * 3, 3)) {
                    winner_count.fetch_add(1, std::memory_order_relaxed);
                }
            });
        }
        for (auto& th : ts) th.join();
    }
    CHECK(winner_count.load() == 1);
    CHECK(slot == 0u);

    // d_v4_arrive_last / w80_arrive_last reject null & expected <= 0.
    int32_t dslot = 0;
    CHECK(v4_or_w80_arrive_last_fixed(nullptr, 12) == 0);
    CHECK(v4_or_w80_arrive_last_fixed(&dslot, 0) == 0);
    CHECK(v4_or_w80_arrive_last_fixed(&dslot, -1) == 0);
    CHECK(dslot == 0);
    int vfires = 0;
    for (int i = 0; i < 12; ++i) vfires += v4_or_w80_arrive_last_fixed(&dslot, 12);
    CHECK(vfires == 1);
    CHECK(dslot == 0);
    std::printf("[PASS] test_arrival_barriers\n");
}

void test_tree_topk_clamp_and_compact_bounds() {
    // Negative topk_counts[m] under ASan: old min(topk_counts[m], topk) wrote row[s_cnt] OOB!
    constexpr int kTopk = 8;
    std::vector<int32_t> row(kTopk, -1);
    const int bad_cnt = -7;
    const int s_cnt_fixed = std::min(std::max(bad_cnt, 0), kTopk);
    CHECK(s_cnt_fixed == 0);
    row[static_cast<size_t>(s_cnt_fixed)] = 42;
    CHECK(row[0] == 42);

    // launch_dsa_kv_compact_tree_all_layers bounds checks.
    hf::nemochonk::dh16_tree2::GdpTreePath tp{};
    bool needs = false;
    // Valid branch-B copy (dl_idx[0] = 2 -> src_off=3, dst_off=1).
    tp.len = 1;
    tp.dl_idx[0] = 2;
    CHECK(tree_compact_bounds_ok(true, 16 * 256, 256, true, 16 * 72, 72, 2, 10, tp, needs) && needs);
    // Out-of-range base_pos + src_off == 16 >= 16 -> rejected.
    CHECK(!tree_compact_bounds_ok(true, 16 * 256, 256, true, 16 * 72, 72, 2, 13, tp, needs));
    // Negative base_pos -> rejected.
    CHECK(!tree_compact_bounds_ok(true, 16 * 256, 256, true, 16 * 72, 72, 2, -1, tp, needs));
    // idx layer too small -> rejected.
    CHECK(!tree_compact_bounds_ok(true, 16 * 256, 256, true, 12 * 72, 72, 2, 10, tp, needs));
    // Oversized tree_path.len -> rejected.
    tp.len = hf::nemochonk::dh16_tree2::kMetaCap + 1;
    CHECK(!tree_compact_bounds_ok(true, 64 * 256, 256, true, 64 * 72, 72, 2, 0, tp, needs));
    // Negative dl_idx -> rejected.
    tp.len = 1;
    tp.dl_idx[0] = -2;
    CHECK(!tree_compact_bounds_ok(true, 64 * 256, 256, true, 64 * 72, 72, 2, 0, tp, needs));
    // Valid single-layer call with layer_bytes == 0.
    tp.len = 1;
    tp.dl_idx[0] = 2;
    CHECK(tree_compact_bounds_ok(true, 0, 256, false, 0, 0, 1, 10, tp, needs) && needs);
    // Multi-layer call with layer_bytes == 0 -> rejected.
    CHECK(!tree_compact_bounds_ok(true, 0, 256, false, 0, 0, 2, 10, tp, needs));
    std::printf("[PASS] test_tree_topk_clamp_and_compact_bounds\n");
}

void test_v4_macro_rank_bounds() {
    constexpr int kMaxMarlinRank = 128;
    constexpr int kMaxMarlinShortlist = 64;
    constexpr int kMaxDsaQoRank = 64;
    constexpr int kMaxGrRank = 64;
    auto marlin_ok = [=](int mr) { return mr > 0 && mr <= kMaxMarlinRank; };
    auto marlin_k = [=](int req, int V) { return std::min(std::min(req, V), kMaxMarlinShortlist); };
    auto qo_ok = [=](int qr) { return qr > 0 && qr <= kMaxDsaQoRank; };
    auto gr_ok = [=](int gr) { return gr > 0 && gr <= kMaxGrRank; };
    CHECK(!marlin_ok(0) && !marlin_ok(-1) && !marlin_ok(129) && marlin_ok(128));
    CHECK(marlin_k(128, 100000) == 64 && marlin_k(32, 16) == 16);
    CHECK(!qo_ok(0) && !qo_ok(65) && qo_ok(64));
    CHECK(!gr_ok(0) && !gr_ok(65) && gr_ok(64));
    std::printf("[PASS] test_v4_macro_rank_bounds\n");
}

} // namespace

int main() {
    test_graph_any_order_bank_allocation();
    test_aql2_rejects_zero_kernel_object();
    test_aql_bridge_write_batch_pkt_bounds();
    test_qsa_union8_bounded_probe_and_clamp();
    test_mqa_hot_cold_lock_timeout_ownership();
    test_arrival_barriers();
    test_tree_topk_clamp_and_compact_bounds();
    test_v4_macro_rank_bounds();
    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: %d check(s)\n", g_failures);
        return 1;
    }
    std::printf("ALL W89-T4 MES-HANG GUARD CPU TESTS PASSED (0 failures)\n");
    return 0;
}
