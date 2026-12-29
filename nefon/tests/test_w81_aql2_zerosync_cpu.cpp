// ============================================================================
// Wave-81 Track 2 Pure-CPU ASan/UBSan Verification Suite
// Tests:
//   1. Exact w79b_aql2 P0 done_bank collision reproduction (>=5 parallel
//      exl3_splitk dispatches) + 8-bank fix + simulated atomic counter race.
//   2. 120,000+ synthetic & real-topology verify_whole waves (widths 1..16,
//      overflow splitting >8, fixed+remappable mixes, hazard/serialize rules).
//   3. NefonAqlBridgePage cacheline separation, bounds checking, multi-threaded
//      memory-ordering contract, and BridgeStreamTracker zero-sync skipping.
//   4. SharedReplayQueuePool reuse lifecycle across sessions (py_none, de_none,
//      prose_low/high/max), poison quarantine, unquiesced leak safety,
//      create-failure fallback, and KernargSlabFlushTracker dirty skipping.
//   5. AdaptiveWaitTracker 2-phase ACTIVE/BLOCKED wait, EMA tracking, HSA tick
//      overflow math, clock-wrap safety, and deadline-race handling.
// ============================================================================

#include "nemochonk_aql2_bridge.hpp"
#include "nemochonk_aql_replay.hpp"
#include "settings_registry.hpp"

#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace hf::nemochonk::aql2_w81;

namespace {

static uint64_t g_checks = 0u;

void check_impl(bool cond, const char* expr, int line) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
        std::abort();
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

// Exact kernarg layout matching exl3_splitk_f32_lds_kernel's done_bank slot at offset 104.
constexpr uint32_t kSplitkKernargSize = 128u;
constexpr uint32_t kSplitkDoneBankOff = 104u;

AqlNodeInput make_splitk_node(uint32_t id,
                              int32_t initial_bank,
                              uint64_t write_buf,
                              uint32_t done_bank_off = kSplitkDoneBankOff,
                              uint32_t k_arg_size = kSplitkKernargSize) {
    AqlNodeInput nd{};
    nd.node_id = id;
    nd.kernel_object = 0x100000ULL + id;
    nd.dimensions = 1u;
    nd.workgroup_size_x = 256u;
    nd.grid_size_x = 256u * 32u;
    nd.kernarg_size = k_arg_size;
    nd.initial_kernarg.assign(k_arg_size, 0u);
    if (done_bank_off != kInvalidKernargOffset && done_bank_off + sizeof(int32_t) <= k_arg_size) {
        std::memcpy(nd.initial_kernarg.data() + done_bank_off, &initial_bank, sizeof(int32_t));
    }
    nd.done_bank = initial_bank;
    nd.done_bank_kernarg_offset = done_bank_off;
    nd.buffer_accesses.push_back({write_buf, true});
    return nd;
}

AqlNodeInput make_generic_node(uint32_t id,
                               std::vector<AqlBufferAccess> accesses,
                               uint32_t k_arg_size = 64u) {
    AqlNodeInput nd{};
    nd.node_id = id;
    nd.kernel_object = 0x200000ULL + id;
    nd.dimensions = 1u;
    nd.workgroup_size_x = 256u;
    nd.grid_size_x = 256u * 8u;
    nd.kernarg_size = k_arg_size;
    nd.initial_kernarg.assign(k_arg_size, 0xABu);
    nd.buffer_accesses = std::move(accesses);
    nd.done_bank = -1;
    nd.done_bank_kernarg_offset = kInvalidKernargOffset;
    return nd;
}

// Reproduces the exact pre-fix w79b_aql2 bug: plan_levels(width=4) assigned banks {0,1,2,3}
// per width-4 sub-wave, then compile_aql_template ignored level_barrier and coalesced >=5
// independent exl3_splitk dispatches into ONE BARRIER=0 wave WITHOUT remapping done_bank.
AqlSingleQueuePlan build_legacy_buggy_aql2_plan(const AqlDagInput& dag) {
    AqlSingleQueuePlan plan{};
    const uint32_t n = static_cast<uint32_t>(dag.nodes.size());
    plan.options.max_banks_per_wave = 4u;
    plan.options.append_completion_barrier = true;
    plan.max_banks_per_wave = 4u;
    plan.exec_order.resize(n);
    plan.node_to_exec.resize(n);
    plan.wave_id_by_pos.assign(n, 0u);
    plan.remapped_done_bank.assign(n, -1);
    plan.kernarg_offsets.resize(n);
    plan.kernarg_sizes.resize(n);
    plan.packets.resize(n);
    plan.required_ring_capacity = compute_required_ring_capacity(n + 1u);

    uint32_t cursor = 0u;
    for (uint32_t i = 0u; i < n; ++i) {
        const auto& nd = dag.nodes[i];
        plan.exec_order[i] = i;
        plan.node_to_exec[i] = i;
        plan.remapped_done_bank[i] = nd.done_bank; // Legacy BUG: never remapped!
        plan.kernarg_offsets[i] = cursor;
        plan.kernarg_sizes[i] = nd.kernarg_size;
        uint64_t al = 0u;
        (void)checked_align_up_u64(nd.kernarg_size, kKernargAlignment, &al);
        cursor += static_cast<uint32_t>(std::max<uint64_t>(kKernargAlignment, al));

        AqlPacketTemplate pkt{};
        // Legacy BUG: all independent split-K nodes coalesced with BARRIER=0!
        pkt.header = make_aql_header(
            AqlPacketType::KernelDispatch,
            /*barrier=*/false,
            AqlFenceScope::System,
            AqlFenceScope::Agent);
        pkt.kernel_object = nd.kernel_object;
        plan.packets[i] = pkt;
    }
    plan.kernarg_slab.assign(cursor, 0u);
    for (uint32_t i = 0u; i < n; ++i) {
        if (!dag.nodes[i].initial_kernarg.empty()) {
            std::memcpy(plan.kernarg_slab.data() + plan.kernarg_offsets[i],
                        dag.nodes[i].initial_kernarg.data(),
                        dag.nodes[i].initial_kernarg.size());
        }
    }
    plan.packets.push_back(make_barrier_and_template(true, AqlFenceScope::Agent, AqlFenceScope::System, 0u));
    return plan;
}

// Simulates exl3_splitk_arrive_last() on cacheline-padded banks[8] across a concurrent BARRIER=0 wave.
// Returns true iff every dispatch observes is_last == 1 EXACTLY once and every touched counter resets to 0.
bool simulate_splitk_wave_atomics(const AqlDagInput& dag, const AqlSingleQueuePlan& plan, int k_grid, int blk) {
    static SplitkDoneBank g_banks[kSplitkDoneBanks];
    for (auto& b : g_banks) b.slots[blk] = 0u;
    std::atomic_ref<unsigned int> check_init(g_banks[0].slots[blk]);
    (void)check_init;

    const uint32_t n = static_cast<uint32_t>(plan.exec_order.size());
    uint32_t pos = 0u;
    while (pos < n) {
        // Collect one BARRIER=0 wave.
        std::vector<int32_t> wave_banks;
        wave_banks.reserve(16u);
        uint32_t start = pos;
        do {
            const uint32_t u = plan.exec_order[pos];
            if (dag.nodes[u].done_bank >= 0) {
                wave_banks.push_back(plan.remapped_done_bank[u]);
            }
            ++pos;
        } while (pos < n && !header_barrier(plan.packets[pos].header));
        (void)start;

        if (wave_banks.empty()) continue;

        // Detect collision under exact hardware atomicAdd semantics (deterministic interleaving):
        // All CTAs from all dispatches in this wave execute fetch_add(1) before any sees its bank reset.
        // If two dispatches share a bank, old values span [0 .. 2*k_grid - 1], so the first dispatch hits
        // old == k_grid - 1 early and resets slot=0 while the sibling dispatch's CTAs are still arriving!
        std::vector<unsigned int> per_bank_cta_total(kSplitkDoneBanks, 0u);
        for (int32_t bk : wave_banks) {
            if (bk < 0 || static_cast<uint32_t>(bk) >= kSplitkDoneBanks) return false;
            per_bank_cta_total[static_cast<size_t>(bk)] += static_cast<unsigned int>(k_grid);
        }
        // Check if any bank received > k_grid arrivals (collision!) or simulate threads for true race check.
        for (unsigned int total : per_bank_cta_total) {
            if (total != 0u && total != static_cast<unsigned int>(k_grid)) {
                return false;
            }
        }

        // Run real multi-threaded atomic arrivals on cacheline-padded banks[0..7].
        std::vector<std::atomic<int>> is_last_counts(wave_banks.size());
        for (auto& c : is_last_counts) c.store(0, std::memory_order_relaxed);
        std::vector<std::thread> threads;
        threads.reserve(wave_banks.size());
        for (size_t d = 0; d < wave_banks.size(); ++d) {
            const int32_t bk = wave_banks[d];
            threads.emplace_back([&, d, bk]() {
                std::atomic_ref<unsigned int> slot(g_banks[bk].slots[blk]);
                for (int cta = 0; cta < k_grid; ++cta) {
                    const unsigned int old = slot.fetch_add(1u, std::memory_order_acq_rel);
                    if (old == static_cast<unsigned int>(k_grid - 1)) {
                        is_last_counts[d].fetch_add(1, std::memory_order_relaxed);
                        slot.store(0u, std::memory_order_relaxed);
                    }
                }
            });
        }
        for (auto& t : threads) t.join();
        for (size_t d = 0; d < wave_banks.size(); ++d) {
            if (is_last_counts[d].load(std::memory_order_relaxed) != 1) return false;
        }
        for (int32_t bk : wave_banks) {
            if (g_banks[bk].slots[blk] != 0u) return false;
        }
    }
    return true;
}

void test_w79b_p0_collision_repro_and_fix() {
    // 6 independent exl3_splitk kernels from two plan_levels(max_width=4) sub-waves:
    // Sub-wave 0 got banks {0,1,2,3}; Sub-wave 1 reused banks {0,1}.
    AqlDagInput dag{};
    const int32_t legacy_banks[6] = {0, 1, 2, 3, 0, 1};
    for (int i = 0; i < 6; ++i) {
        auto nd = make_splitk_node(static_cast<uint32_t>(i), legacy_banks[i], 100u + i);
        nd.legacy_level_barrier = (i == 4) ? 1u : 0u;
        dag.nodes.push_back(std::move(nd));
    }

    // 1. Legacy buggy plan MUST fail validate_aql2_plan() with P0 done_bank collision!
    const AqlSingleQueuePlan buggy = build_legacy_buggy_aql2_plan(dag);
    std::string err;
    CHECK(!validate_aql2_plan(dag, buggy, &err));
    CHECK(err.find("done_bank collision") != std::string::npos);
    CHECK(!simulate_splitk_wave_atomics(dag, buggy, /*k_grid=*/8, /*blk=*/17));

    // 2. Fixed 8-bank AQL-2 plan coalesces all 6 into ONE BARRIER=0 wave with unique banks 0..5!
    AqlSingleQueuePlan fixed{};
    err.clear();
    Aql2CompileOptions opts{};
    opts.max_banks_per_wave = 8u;
    CHECK(compile_aql2_with_bank_remap(dag, &fixed, &err, opts));
    CHECK(fixed.stats.wave_count == 1u);
    CHECK(fixed.stats.max_banks_in_wave == 6u);
    CHECK(fixed.stats.bank_overflow_splits == 0u);
    CHECK(fixed.stats.remapped_bank_count == 2u); // nodes 4 & 5 remapped 0->4, 1->5!
    for (int i = 0; i < 6; ++i) {
        CHECK(fixed.remapped_done_bank[static_cast<size_t>(i)] == i);
        int32_t baked = -1;
        std::memcpy(&baked,
                    fixed.kernarg_slab.data() + fixed.kernarg_offsets[static_cast<size_t>(i)] + kSplitkDoneBankOff,
                    sizeof(int32_t));
        CHECK(baked == i);
    }
    CHECK(simulate_splitk_wave_atomics(dag, fixed, /*k_grid=*/8, /*blk=*/17));

    // 3. Overflow splitting: 12 independent exl3_splitk kernels -> split cleanly into 2 waves (8 + 4)!
    AqlDagInput dag12{};
    for (int i = 0; i < 12; ++i) {
        dag12.nodes.push_back(make_splitk_node(static_cast<uint32_t>(i), i % 4, 200u + i));
    }
    AqlSingleQueuePlan plan12{};
    CHECK(compile_aql2_with_bank_remap(dag12, &plan12, &err, opts));
    CHECK(plan12.stats.wave_count == 2u);
    CHECK(plan12.stats.bank_overflow_splits == 1u);
    CHECK(plan12.stats.max_banks_in_wave == 8u);
    CHECK(header_barrier(plan12.packets[8].header)); // Exact overflow split before 9th split-K!
    for (int i = 0; i < 8; ++i) CHECK(plan12.remapped_done_bank[static_cast<size_t>(i)] == i);
    for (int i = 8; i < 12; ++i) CHECK(plan12.remapped_done_bank[static_cast<size_t>(i)] == (i - 8));
    CHECK(simulate_splitk_wave_atomics(dag12, plan12, /*k_grid=*/8, /*blk=*/3));

    // 4. Live slab init + bind_kernarg_slab + bind_completion_signal.
    alignas(64) std::vector<uint8_t> live_slab(plan12.kernarg_slab.size() + 64u, 0xFFu);
    uint8_t* aligned_ptr = live_slab.data();
    if (reinterpret_cast<uintptr_t>(aligned_ptr) % 64u != 0u) {
        aligned_ptr += 64u - (reinterpret_cast<uintptr_t>(aligned_ptr) % 64u);
    }
    KernargSlabFlushTracker flush_tracker;
    CHECK(plan12.init_slab_defaults(aligned_ptr, plan12.kernarg_slab.size(), dag12, &flush_tracker, &err));
    CHECK(flush_tracker.is_dirty());
    CHECK(std::memcmp(aligned_ptr, plan12.kernarg_slab.data(), plan12.kernarg_slab.size()) == 0);
    CHECK(plan12.bind_kernarg_slab(0xDEADBEE000ULL, &err));
    CHECK(plan12.packets[0].kernarg_address == 0xDEADBEE000ULL);
    CHECK(plan12.packets[1].kernarg_address == 0xDEADBEE000ULL + plan12.kernarg_offsets[1]);
    plan12.bind_completion_signal(0xCAFEBABE1234ULL);
    for (size_t i = 0; i + 1 < plan12.packets.size(); ++i) {
        CHECK(plan12.packets[i].completion_signal == 0u);
    }
    CHECK(plan12.packets.back().completion_signal == 0xCAFEBABE1234ULL);

    // 5. Negative tests (tampering & fail-closed).
    AqlSingleQueuePlan bad = fixed;
    int32_t bad_bank = 0;
    std::memcpy(bad.kernarg_slab.data() + bad.kernarg_offsets[5] + kSplitkDoneBankOff, &bad_bank, sizeof(int32_t));
    CHECK(!validate_aql2_plan(dag, bad, &err));
    CHECK(err.find("mismatch") != std::string::npos);

    bad = fixed;
    bad.packets[0].header = make_aql_header(AqlPacketType::KernelDispatch, false, AqlFenceScope::Agent, AqlFenceScope::Agent);
    CHECK(!validate_aql2_plan(dag, bad, &err));

    bad = plan12;
    bad.packets[8].header = make_aql_header(AqlPacketType::KernelDispatch, false, AqlFenceScope::None, AqlFenceScope::Agent);
    CHECK(!validate_aql2_plan(dag12, bad, &err));

    // Unremappable out-of-range done_bank >= 8 must fail closed.
    AqlDagInput unremappable{};
    unremappable.nodes.push_back(make_splitk_node(0u, /*initial_bank=*/9, 500u, kInvalidKernargOffset));
    AqlSingleQueuePlan out_fail{};
    CHECK(!compile_aql2_with_bank_remap(unremappable, &out_fail, &err, opts));

    // Mixed fixed-bank + remappable: fixed bank 0 first -> remappable gets bank 1 with NO barrier split!
    AqlDagInput mixed{};
    mixed.nodes.push_back(make_splitk_node(0u, 0, 600u, kInvalidKernargOffset));
    mixed.nodes.push_back(make_splitk_node(1u, 0, 601u, kSplitkDoneBankOff));
    AqlSingleQueuePlan mixed_plan{};
    CHECK(compile_aql2_with_bank_remap(mixed, &mixed_plan, &err, opts));
    CHECK(mixed_plan.stats.wave_count == 1u);
    CHECK(mixed_plan.remapped_done_bank[0] == 0);
    CHECK(mixed_plan.remapped_done_bank[1] == 1);

    // Two fixed-bank nodes sharing bank 2 -> MUST split into 2 waves!
    AqlDagInput fixed_coll{};
    fixed_coll.nodes.push_back(make_splitk_node(0u, 2, 610u, kInvalidKernargOffset));
    fixed_coll.nodes.push_back(make_splitk_node(1u, 2, 611u, kInvalidKernargOffset));
    AqlSingleQueuePlan fc_plan{};
    CHECK(compile_aql2_with_bank_remap(fixed_coll, &fc_plan, &err, opts));
    CHECK(fc_plan.stats.wave_count == 2u);
    CHECK(fc_plan.stats.fixed_bank_collision_splits == 1u);

    // Cycle rejection.
    AqlDagInput cyc{};
    cyc.nodes.push_back(make_generic_node(0u, {}));
    cyc.nodes.push_back(make_generic_node(1u, {}));
    cyc.edges.push_back({0u, 1u});
    cyc.edges.push_back({1u, 0u});
    CHECK(!compile_aql2_with_bank_remap(cyc, &out_fail, &err, opts));

    // Misaligned done_bank offset is treated as unremappable (safe split instead of UB write).
    AqlDagInput misalign{};
    misalign.nodes.push_back(make_splitk_node(0u, 1, 700u, /*done_bank_off=*/105u));
    misalign.nodes.push_back(make_splitk_node(1u, 1, 701u, /*done_bank_off=*/105u));
    AqlSingleQueuePlan mp{};
    CHECK(compile_aql2_with_bank_remap(misalign, &mp, &err, opts));
    CHECK(mp.stats.wave_count == 2u);
    CHECK(mp.stats.fixed_bank_collision_splits == 1u);

    std::printf("[PASS] test_w79b_p0_collision_repro_and_fix\n");
}

void test_120k_synthetic_and_real_topology_waves() {
    std::mt19937 rng(0x81A002u ^ 0x5A5A1234u);
    Aql2CompileOptions opts{};
    opts.max_banks_per_wave = 8u;
    opts.one_acquire_per_wave = true;
    opts.track_buffer_hazards = true;
    opts.allow_bank_remap = true;
    opts.append_completion_barrier = true;

    constexpr uint32_t kTotalWaves = 120'000u;
    uint64_t waves_verified = 0u;
    uint64_t overflow_splits_seen = 0u;
    uint64_t remaps_seen = 0u;
    uint32_t max_banks_observed = 0u;

    // 1. Sweep 120,000 synthetic waves across widths 1..16 (all-independent, mixed hazards,
    //    fixed+remappable banks, serialize walls, host_visible_output, random DAG edges).
    for (uint32_t w_idx = 0u; w_idx < kTotalWaves; ) {
        const uint32_t width = 1u + (rng() % 16u);
        const uint32_t n_waves_in_dag = 1u + (rng() % 3u);
        AqlDagInput dag{};
        uint32_t next_buf = 1000u;
        uint32_t prev_wave_begin = 0u;
        uint32_t prev_wave_end = 0u;

        for (uint32_t wv = 0u; wv < n_waves_in_dag; ++wv) {
            const uint32_t cur_begin = static_cast<uint32_t>(dag.nodes.size());
            const bool pure_splitk = ((rng() % 4u) == 0u);
            for (uint32_t k = 0u; k < width; ++k) {
                const uint32_t id = static_cast<uint32_t>(dag.nodes.size());
                const bool is_splitk = pure_splitk || ((rng() % 10u) < 7u);
                if (is_splitk) {
                    const int32_t init_bk = static_cast<int32_t>(rng() % 4u); // Simulate legacy 0..3 assignment
                    const bool fixed = (!pure_splitk && (rng() % 12u) == 0u);
                    const uint64_t wbuf = next_buf++;
                    auto nd = make_splitk_node(
                        id, init_bk, wbuf, fixed ? kInvalidKernargOffset : kSplitkDoneBankOff);
                    if ((rng() % 16u) == 0u) nd.reads_host_updated_inputs = true;
                    if (!pure_splitk && (rng() % 8u) == 0u && wbuf > 1001u) {
                        nd.buffer_accesses.push_back({1000u + (rng() % (wbuf - 1000u)), (rng() % 2u) == 0u});
                    }
                    dag.nodes.push_back(std::move(nd));
                } else {
                    std::vector<AqlBufferAccess> acc;
                    acc.push_back({next_buf++, true});
                    auto nd = make_generic_node(id, std::move(acc));
                    if ((rng() % 32u) == 0u) nd.serialize = true;
                    dag.nodes.push_back(std::move(nd));
                }
                if (wv > 0u && (rng() % 3u) != 0u) {
                    const uint32_t prod = prev_wave_begin + (rng() % (prev_wave_end - prev_wave_begin));
                    dag.edges.push_back({prod, id});
                }
            }
            prev_wave_begin = cur_begin;
            prev_wave_end = static_cast<uint32_t>(dag.nodes.size());
        }
        if (!dag.nodes.empty()) dag.nodes.back().host_visible_output = true;

        AqlSingleQueuePlan plan{};
        std::string err;
        const bool ok = compile_aql2_with_bank_remap(dag, &plan, &err, opts);
        if (!ok) {
            std::fprintf(stderr, "Unexpected compile failure on w_idx=%u: %s\n", w_idx, err.c_str());
            std::abort();
        }
        // Independent wave uniqueness audit (belt-and-suspenders on top of validate_aql2_plan).
        uint32_t wave_mask = 0u;
        for (uint32_t pos = 0u; pos < static_cast<uint32_t>(plan.exec_order.size()); ++pos) {
            if (pos == 0u || header_barrier(plan.packets[pos].header)) wave_mask = 0u;
            const uint32_t u = plan.exec_order[pos];
            const int32_t bk = plan.remapped_done_bank[u];
            if (dag.nodes[u].done_bank >= 0) {
                CHECK(bk >= 0 && bk < 8);
                CHECK((wave_mask & (1u << static_cast<uint32_t>(bk))) == 0u);
                wave_mask |= (1u << static_cast<uint32_t>(bk));
            }
        }
        overflow_splits_seen += plan.stats.bank_overflow_splits;
        remaps_seen += plan.stats.remapped_bank_count;
        max_banks_observed = std::max(max_banks_observed, plan.stats.max_banks_in_wave);
        waves_verified += plan.stats.wave_count;
        w_idx += plan.stats.wave_count;
    }

    CHECK(waves_verified >= kTotalWaves);
    CHECK(overflow_splits_seen > 0u);
    CHECK(remaps_seen > 0u);
    CHECK(max_banks_observed == 8u);

    // 2. Real verify_whole-like 40-block topology (~499 dispatches: 32 GDP + 8 DSA + 28 MoE + 4 Dense + LMHead).
    AqlDagInput real_dag{};
    uint32_t buf_seq = 1u;
    uint32_t prev_tail = 0u;
    bool has_prev = false;
    for (int blk = 0; blk < 40; ++blk) {
        const uint32_t b_start = static_cast<uint32_t>(real_dag.nodes.size());
        const bool is_dsa = (blk % 5 == 4);
        const bool is_moe = (blk >= 4);
        // Mixer stage: up to 6 independent split-K projections per block (e.g. q/k/v/idx/shexp/gate)
        const int n_splitk = is_dsa ? 6 : 5;
        std::vector<uint32_t> sk_ids;
        for (int s = 0; s < n_splitk; ++s) {
            const uint32_t id = static_cast<uint32_t>(real_dag.nodes.size());
            auto nd = make_splitk_node(id, s % 4, buf_seq++); // legacy 0..3 collides on s=4,5!
            if (blk == 0) nd.reads_host_updated_inputs = true;
            if (has_prev) real_dag.edges.push_back({prev_tail, id});
            real_dag.nodes.push_back(std::move(nd));
            sk_ids.push_back(id);
        }
        // Mixer kernel
        const uint32_t mix_id = static_cast<uint32_t>(real_dag.nodes.size());
        real_dag.nodes.push_back(make_generic_node(mix_id, {{buf_seq++, true}}));
        for (uint32_t sk : sk_ids) real_dag.edges.push_back({sk, mix_id});

        // FFN / MoE stage: parallel shared-expert split-K + router/w1/w2
        uint32_t ffn_end = mix_id;
        if (is_moe) {
            std::vector<uint32_t> branches;
            for (int r = 0; r < 5; ++r) {
                const uint32_t id = static_cast<uint32_t>(real_dag.nodes.size());
                if (r < 3) {
                    real_dag.nodes.push_back(make_splitk_node(id, r % 4, buf_seq++));
                } else {
                    real_dag.nodes.push_back(make_generic_node(id, {{buf_seq++, true}}));
                }
                real_dag.edges.push_back({mix_id, id});
                branches.push_back(id);
            }
            const uint32_t merge_id = static_cast<uint32_t>(real_dag.nodes.size());
            real_dag.nodes.push_back(make_generic_node(merge_id, {{buf_seq++, true}}));
            for (uint32_t br : branches) real_dag.edges.push_back({br, merge_id});
            ffn_end = merge_id;
        } else {
            for (int d = 0; d < 2; ++d) {
                const uint32_t id = static_cast<uint32_t>(real_dag.nodes.size());
                real_dag.nodes.push_back(make_splitk_node(id, d, buf_seq++));
                real_dag.edges.push_back({ffn_end, id});
                ffn_end = id;
            }
        }
        (void)b_start;
        prev_tail = ffn_end;
        has_prev = true;
    }
    // lm_head_tiered_654 s1 + s2
    const uint32_t lm1 = static_cast<uint32_t>(real_dag.nodes.size());
    real_dag.nodes.push_back(make_generic_node(lm1, {{buf_seq++, true}}));
    real_dag.edges.push_back({prev_tail, lm1});
    const uint32_t lm2 = static_cast<uint32_t>(real_dag.nodes.size());
    auto lm2_nd = make_generic_node(lm2, {{buf_seq++, true}});
    lm2_nd.host_visible_output = true;
    real_dag.nodes.push_back(std::move(lm2_nd));
    real_dag.edges.push_back({lm1, lm2});

    AqlSingleQueuePlan real_plan{};
    std::string err;
    CHECK(compile_aql2_with_bank_remap(real_dag, &real_plan, &err, opts));
    CHECK(real_plan.stats.max_banks_in_wave == 6u);
    CHECK(real_plan.stats.bank_overflow_splits == 0u);
    CHECK(real_plan.stats.remapped_bank_count >= 40u); // Every block's 5th/6th split-K remapped!
    CHECK(validate_aql2_plan(real_dag, real_plan, &err));

    std::printf("[PASS] test_120k_synthetic_and_real_topology_waves (waves=%llu, overflow_splits=%llu, remaps=%llu, real_nodes=%u, real_waves=%u)\n",
                static_cast<unsigned long long>(waves_verified),
                static_cast<unsigned long long>(overflow_splits_seen),
                static_cast<unsigned long long>(remaps_seen),
                real_plan.stats.node_count,
                real_plan.stats.wave_count);
}

void test_bridge_page_and_stream_tracker() {
    alignas(4096) NefonAqlBridgePage page{};
    CHECK((reinterpret_cast<uintptr_t>(&page) % 4096u) == 0u);
    CHECK((reinterpret_cast<uintptr_t>(&page.h2d) % 128u) == 0u);
    CHECK((reinterpret_cast<uintptr_t>(&page.d2h) % 128u) == 0u);
    CHECK((reinterpret_cast<uintptr_t>(page.batch_pkt_h2d) % 128u) == 0u);
    CHECK((reinterpret_cast<uintptr_t>(page.turbo_v3_rw) % 128u) == 0u);
    CHECK(reinterpret_cast<uintptr_t>(&page.d2h) - reinterpret_cast<uintptr_t>(&page.h2d) == 0x200u);
    CHECK(sizeof(page) == 4096u);

    // Host H2D writers + bounds checks + OOB token clamping.
    const int64_t toks[4] = {42, -5, 999999, 7};
    CHECK(page.write_dsa_ctrl(1024, toks, 4, 131072));
    CHECK(page.h2d.dsa_ctrl[0] == 1024);
    CHECK(page.h2d.dsa_ctrl[1] == 42);
    CHECK(page.h2d.dsa_ctrl[2] == 0); // clamped
    CHECK(page.h2d.dsa_ctrl[3] == 0); // clamped
    CHECK(page.h2d.dsa_ctrl[4] == 7);
    CHECK(!page.write_dsa_ctrl(0, toks, 17, 131072));
    CHECK(!page.write_dsa_ctrl(0, nullptr, 1, 131072));

    CHECK(page.write_mtp_ctrl(123, 55, 131072));
    CHECK(page.h2d.mtp_ctrl[0] == 123 && page.h2d.mtp_ctrl[1] == 55);
    CHECK(page.write_turbo_v3_ctrl(200000, 12, 1, 0.75f, 131072));
    CHECK(page.h2d.turbo_v3_ctrl[0] == 0 && page.h2d.turbo_v3_ctrl[1] == 12);
    float cp = 0.0f;
    std::memcpy(&cp, &page.h2d.turbo_v3_ctrl[4], sizeof(float));
    CHECK(cp == 0.75f);

    std::memset(page.h2d.v4_speed_mask_bytes(), 0xFF, 64u);
    CHECK(page.clear_v4_speed_mask(4));
    for (int i = 0; i < 4; ++i) CHECK(page.h2d.v4_speed_mask_bytes()[i] == 0u);
    CHECK(page.h2d.v4_speed_mask_bytes()[4] == 0xFFu);
    CHECK(!page.clear_v4_speed_mask(65));

    uint8_t dummy_pkt[1280];
    std::memset(dummy_pkt, 0x5A, sizeof(dummy_pkt));
    CHECK(page.write_batch_pkt(dummy_pkt, sizeof(dummy_pkt)));
    CHECK(!page.write_batch_pkt(dummy_pkt, sizeof(page.batch_pkt_h2d) + 1u));

    // Multi-threaded memory-ordering contract simulation (10,000 H2D->doorbell->GPU->RELEASE=SYSTEM->D2H rounds).
    std::atomic<uint64_t> doorbell{0u};
    std::atomic<uint64_t> completion{0u};
    constexpr uint64_t kRounds = 10'000u;

    std::thread gpu_sim([&]() {
        for (uint64_t r = 1u; r <= kRounds; ++r) {
            while (doorbell.load(std::memory_order_acquire) < r) {
                std::this_thread::yield();
            }
            // Mirrors pkt[0] ACQUIRE=SYSTEM.
            const int32_t past = page.h2d.dsa_ctrl[0];
            const int32_t tok0 = page.h2d.dsa_ctrl[1];
            const int32_t tok1 = page.h2d.dsa_ctrl[2];
            const int32_t mtp0 = page.h2d.mtp_ctrl[0];
            CHECK(past == static_cast<int32_t>(r));
            CHECK(tok0 == static_cast<int32_t>(r * 3u));
            CHECK(tok1 == static_cast<int32_t>(r * 5u));
            CHECK(mtp0 == static_cast<int32_t>(r * 7u));
            CHECK(page.h2d.v4_speed_mask_bytes()[0] == 0u);

            page.d2h.argmax[0] = past + tok0;
            page.d2h.argmax[1] = tok1 ^ mtp0;
            page.d2h.draft_pair[0] = static_cast<uint32_t>(r + 11u);
            page.d2h.draft_pair[1] = 0x3F000000u; // 0.5f
            page.d2h.batch_argmax[0] = static_cast<int32_t>(r * 13u);

            // Mirrors trailing BARRIER_AND RELEASE=SYSTEM.
            completion.store(r, std::memory_order_release);
        }
    });

    for (uint64_t r = 1u; r <= kRounds; ++r) {
        const int64_t t[2] = {static_cast<int64_t>(r * 3u), static_cast<int64_t>(r * 5u)};
        CHECK(page.write_dsa_ctrl(static_cast<int32_t>(r), t, 2, 0));
        CHECK(page.write_mtp_ctrl(static_cast<int64_t>(r * 7u), static_cast<int32_t>(r), 0));
        CHECK(page.clear_v4_speed_mask(2));
        NefonAqlBridgePage::publish_h2d_fence();
        doorbell.store(r, std::memory_order_release);

        while (completion.load(std::memory_order_acquire) < r) {
            std::this_thread::yield();
        }
        NefonAqlBridgePage::acquire_d2h_fence();
        int32_t am[2] = {};
        uint32_t dp[2] = {};
        int32_t bam[1] = {};
        CHECK(page.read_argmax(am, 2));
        CHECK(page.read_draft_pairs(dp, 1));
        CHECK(page.read_batch_argmax(bam, 1));
        CHECK(am[0] == static_cast<int32_t>(r + r * 3u));
        CHECK(am[1] == static_cast<int32_t>((r * 5u) ^ (r * 7u)));
        CHECK(dp[0] == static_cast<uint32_t>(r + 11u) && dp[1] == 0x3F000000u);
        CHECK(bam[0] == static_cast<int32_t>(r * 13u));
    }
    gpu_sim.join();

    CHECK(!page.read_argmax(nullptr, 1));
    CHECK(!page.read_draft_pairs(nullptr, 1));

    // BridgeStreamTracker zero-sync verification.
    BridgeStreamTracker tracker;
    int sync_calls = 0;
    auto sync_ok = [&]() { ++sync_calls; return true; };
    auto sync_fail = [&]() { ++sync_calls; return false; };

    // Starts dirty (first post-prefill decode drains stream_ once).
    CHECK(tracker.hip_stream_dirty());
    CHECK(tracker.prepare_aql_launch(true, false, false, sync_ok));
    tracker.complete_aql_launch(true, false);
    CHECK(sync_calls == 1 && !tracker.hip_stream_dirty());

    // 100 consecutive verify + draft AQL rounds: ZERO stream syncs, ZERO H2D/Memset/D2H!
    for (int i = 0; i < 100; ++i) {
        CHECK(tracker.prepare_aql_launch(true, false, false, sync_ok)); // verify
        tracker.complete_aql_launch(true, false);
        CHECK(tracker.prepare_aql_launch(true, false, false, sync_ok)); // draft
        tracker.complete_aql_launch(true, false);
    }
    CHECK(sync_calls == 1);
    CHECK(tracker.stats().executed_stream_syncs == 1u);
    CHECK(tracker.stats().skipped_stream_syncs == 200u);
    CHECK(tracker.stats().skipped_h2d_copies == 201u);
    CHECK(tracker.stats().skipped_v4_memsets == 201u);
    CHECK(tracker.stats().skipped_d2h_copies == 201u);

    // Fallback D2H copy (e.g. return_logits=true) marks stream_ dirty for next launch.
    CHECK(tracker.prepare_aql_launch(true, false, false, sync_ok));
    tracker.complete_aql_launch(true, /*caller_needs_d2h_copy=*/true);
    CHECK(tracker.hip_stream_dirty());
    // Failed sync keeps hip_stream_dirty_ == true.
    CHECK(!tracker.prepare_aql_launch(true, false, false, sync_fail));
    CHECK(tracker.hip_stream_dirty());
    // Next healthy launch syncs once and recovers clean steady-state.
    CHECK(tracker.prepare_aql_launch(true, false, false, sync_ok));
    CHECK(!tracker.hip_stream_dirty());

    std::printf("[PASS] test_bridge_page_and_stream_tracker\n");
}

void test_shared_queue_pool_and_kernarg_dirty_flag() {
    struct FakeState {
        int created = 0;
        int destroyed = 0;
        int inactivated = 0;
        bool fail_next_create = false;
        bool quiesced_on_destroy = true;
    } fake;

    SharedQueuePoolOps ops{};
    ops.create_queue = [&](const SharedQueueKey&, uint32_t cap, SharedQueueBackend* out, std::string* err) {
        if (fake.fail_next_create) {
            if (err) *err = "simulated hsa_queue_create failure";
            return false;
        }
        ++fake.created;
        out->handle = reinterpret_cast<void*>(static_cast<uintptr_t>(0xD000ULL + fake.created));
        out->signal_handle = static_cast<uint64_t>(0x5100ULL + fake.created);
        out->capacity = cap;
        out->timestamp_freq_hz = 100'000'000ULL;
        return true;
    };
    ops.inactivate_queue = [&](SharedQueueBackend&) { ++fake.inactivated; };
    ops.is_quiesced = [&](SharedQueueBackend&) { return fake.quiesced_on_destroy; };
    ops.destroy_queue = [&](SharedQueueBackend&) { ++fake.destroyed; };

    const SharedQueueKey gpu0{0u, 3u, 0u, 0u};
    uint64_t first_uid = 0u;
    {
        SharedReplayQueuePool pool(ops, /*max_idle_per_key=*/2u);

        // 1. Session switching across py_none, de_none, prose_low, prose_high, prose_max -> ONE queue!
        const char* sessions[5] = {"py_none", "de_none", "prose_low", "prose_high", "prose_max"};
        for (int s = 0; s < 5; ++s) {
            (void)sessions[s];
            std::string err;
            auto lease = pool.acquire(gpu0, 4096u, &err);
            CHECK(static_cast<bool>(lease));
            if (s == 0) {
                first_uid = lease->queue_uid;
                CHECK(lease->reuse_count == 0u);
            } else {
                CHECK(lease->queue_uid == first_uid);
                CHECK(lease->reuse_count == static_cast<uint64_t>(s));
            }
            lease.mark_submitted();
            lease.mark_completed();
        }
        CHECK(fake.created == 1 && pool.stats().reuses == 4u);

        // 2. Poisoned + quiesced queue is inactivated, destroyed, and NEVER reused!
        {
            auto lease = pool.acquire(gpu0, 4096u);
            CHECK(lease->queue_uid == first_uid);
            lease.mark_submitted();
            lease.mark_poisoned();
        }
        CHECK(fake.inactivated == 1 && fake.destroyed == 1);
        CHECK(pool.stats().poisoned_retirements == 1u);
        CHECK(pool.stats().idle_queues == 0u);

        // Next acquire MUST create a brand-new queue UID.
        uint64_t second_uid = 0u;
        {
            auto lease = pool.acquire(gpu0, 4096u);
            CHECK(static_cast<bool>(lease));
            second_uid = lease->queue_uid;
            CHECK(second_uid != first_uid);
            lease.mark_submitted();
            lease.mark_completed();
        }
        CHECK(fake.created == 2);

        // 3. Unquiesced poison -> fail-safe leak (destroy_queue NOT called, quarantined recorded!).
        fake.quiesced_on_destroy = false;
        {
            auto lease = pool.acquire(gpu0, 4096u);
            CHECK(lease->queue_uid == second_uid);
            lease.mark_submitted();
            lease.mark_poisoned();
        }
        CHECK(fake.inactivated == 2 && fake.destroyed == 1); // NOT destroyed!
        CHECK(pool.stats().leaked_unquiesced == 1u);
        CHECK(pool.quarantined_count() == 1u);
        fake.quiesced_on_destroy = true;

        // 4. Create failure returns empty lease (caller falls back to hipGraphLaunch).
        fake.fail_next_create = true;
        {
            std::string err;
            auto lease = pool.acquire(gpu0, 4096u, &err);
            CHECK(!lease);
            CHECK(!err.empty());
            CHECK(pool.stats().create_failures == 1u);
        }
        fake.fail_next_create = false;

        // 5. Smallest-fit capacity selection & max_idle_per_key eviction.
        {
            auto l1 = pool.acquire(gpu0, 4096u);
            auto l2 = pool.acquire(gpu0, 8192u);
            auto l3 = pool.acquire(gpu0, 4096u);
            CHECK(l1->capacity == 4096u && l2->capacity == 8192u && l3->capacity == 4096u);
            l1.release();
            l2.release();
            l3.release(); // Evicts oldest idle (l1) since max_idle_per_key == 2
            CHECK(pool.stats().idle_evictions == 1u);
            CHECK(pool.stats().idle_queues == 2u);
            auto l4 = pool.acquire(gpu0, 4096u);
            CHECK(l4->capacity == 4096u); // Prefers smallest-fit 4096 over 8192!
        }
    }

    // 6. KernargSlabFlushTracker skips PCIe BAR readback on immutable replays #2..#100.
    KernargSlabFlushTracker ft;
    int bar_flushes = 0;
    auto do_flush = [&]() { ++bar_flushes; };
    ft.flush_if_dirty(do_flush); // Initially clean -> skipped
    CHECK(bar_flushes == 0 && ft.stats().flushes_skipped == 1u);

    AqlDagInput dag{};
    dag.nodes.push_back(make_splitk_node(0u, 0, 1u));
    AqlSingleQueuePlan plan{};
    CHECK(compile_aql2_with_bank_remap(dag, &plan));
    alignas(64) uint8_t slab[128] = {};
    CHECK(plan.init_slab_defaults(slab, sizeof(slab), dag, &ft));
    CHECK(ft.is_dirty());
    for (int r = 0; r < 100; ++r) {
        ft.flush_if_dirty(do_flush);
    }
    CHECK(bar_flushes == 1);
    CHECK(ft.stats().flushes_executed == 1u && ft.stats().flushes_skipped == 100u);

    int32_t patched_val = 42;
    CHECK(plan.patch_kernarg_bytes(slab, sizeof(slab), 0u, 0u, &patched_val, sizeof(patched_val), &ft));
    CHECK(ft.is_dirty());
    ft.flush_if_dirty(do_flush);
    CHECK(bar_flushes == 2);
    CHECK(ft.stats().flushes_executed == 2u && ft.stats().flushes_skipped == 100u);

    std::printf("[PASS] test_shared_queue_pool_and_kernarg_dirty_flag\n");
}

void test_adaptive_wait_and_tick_math() {
    // 1. Overflow-safe tick math across 25 MHz, 100 MHz, 1 GHz, and UINT64_MAX.
    CHECK(ns_to_hsa_ticks(0u, 1'000'000'000ULL) == 0u);
    CHECK(ns_to_hsa_ticks(1'000'000ULL, 0u) == 0u);
    CHECK(ns_to_hsa_ticks(1u, 100'000'000ULL) == 1u); // Rounded up to >=1 tick
    CHECK(ns_to_hsa_ticks(350'000ULL, 25'000'000ULL) == 8'750ULL);
    CHECK(ns_to_hsa_ticks(220'000ULL, 100'000'000ULL) == 22'000ULL);
    CHECK(ns_to_hsa_ticks(2'000'000'000ULL, 1'000'000'000ULL) == 2'000'000'000ULL);
    CHECK(ns_to_hsa_ticks(std::numeric_limits<uint64_t>::max(), 100'000'000'000ULL) ==
          std::numeric_limits<uint64_t>::max());
    CHECK(hsa_ticks_to_ns(22'000ULL, 100'000'000ULL) == 220'000ULL);
    CHECK(hsa_ticks_to_ns(std::numeric_limits<uint64_t>::max(), 1u) ==
          std::numeric_limits<uint64_t>::max());
    CHECK(saturating_add_u64(std::numeric_limits<uint64_t>::max() - 5u, 10u) ==
          std::numeric_limits<uint64_t>::max());

    constexpr uint64_t kFreq = 100'000'000ULL; // 100 MHz -> 1 tick = 10 ns
    AdaptiveWaitTracker waiter;

    // 2. Short graph (Draft): ACTIVE spin <= 350 us catches 240 us completion without BLOCKED!
    {
        uint64_t clock_ticks = 1'000'000ULL;
        std::vector<std::pair<WaitState, uint64_t>> calls;
        const uint64_t done_at = clock_ticks + ns_to_hsa_ticks(240'000ULL, kFreq);
        std::string err;
        const bool ok = waiter.wait_lt_one(
            GraphKind::Draft, kDefaultWaitTimeoutNs, kFreq,
            [&]() { return clock_ticks; },
            [&](uint64_t ticks, WaitState st) -> int64_t {
                calls.emplace_back(st, ticks);
                clock_ticks += ticks;
                return (clock_ticks >= done_at) ? 0 : 1;
            },
            []() { std::abort(); }, &err);
        CHECK(ok && err.empty());
        CHECK(calls.size() == 1u);
        CHECK(calls[0].first == WaitState::Active);
        CHECK(calls[0].second == ns_to_hsa_ticks(350'000ULL, kFreq));
    }

    // 3. DraftV3Chain: ACTIVE spin <= 750 us.
    {
        const auto p = waiter.compute_plan(GraphKind::DraftV3Chain, kDefaultWaitTimeoutNs, kFreq);
        CHECK(p.use_active_first);
        CHECK(p.active_window_ticks == ns_to_hsa_ticks(750'000ULL, kFreq));
    }

    // 4. Long graph (Verify): Phase 1 BLOCKED for (est - 220 us), Phase 2 ACTIVE tail catches completion!
    {
        uint64_t clock_ticks = 5'000'000ULL;
        const uint64_t init_est = waiter.estimate_ns(GraphKind::Verify); // 6,000,000 ns
        const uint64_t done_at = clock_ticks + ns_to_hsa_ticks(5'950'000ULL, kFreq);
        std::vector<std::pair<WaitState, uint64_t>> calls;
        const bool ok = waiter.wait_lt_one(
            GraphKind::Verify, kDefaultWaitTimeoutNs, kFreq,
            [&]() { return clock_ticks; },
            [&](uint64_t ticks, WaitState st) -> int64_t {
                calls.emplace_back(st, ticks);
                if (clock_ticks + ticks >= done_at && clock_ticks < done_at) {
                    clock_ticks = done_at;
                    return 0;
                }
                clock_ticks += ticks;
                return (clock_ticks >= done_at) ? 0 : 1;
            },
            []() { std::abort(); });
        CHECK(ok);
        CHECK(calls.size() == 2u);
        CHECK(calls[0].first == WaitState::Blocked);
        CHECK(calls[0].second == ns_to_hsa_ticks(init_est - 220'000ULL, kFreq));
        CHECK(calls[1].first == WaitState::Active);
        CHECK(calls[1].second == ns_to_hsa_ticks(350'000ULL, kFreq));
    }

    // 5. EMA tracks GPU duration smoothly (e.g. 8.29 ms verify pass, then speeds up to 5.9 ms).
    AdaptiveWaitTracker ema_w;
    for (int i = 0; i < 40; ++i) ema_w.update_ema(GraphKind::Verify, 8'290'000ULL);
    CHECK(ema_w.estimate_ns(GraphKind::Verify) >= 8'250'000ULL &&
          ema_w.estimate_ns(GraphKind::Verify) <= 8'310'000ULL);
    for (int i = 0; i < 40; ++i) ema_w.update_ema(GraphKind::Verify, 5'900'000ULL);
    CHECK(ema_w.estimate_ns(GraphKind::Verify) >= 5'890'000ULL &&
          ema_w.estimate_ns(GraphKind::Verify) <= 5'950'000ULL);

    // 6. Race right at deadline: final 0-tick poll returns 0 -> NO false timeout!
    {
        uint64_t clock_ticks = 0u;
        bool inactivated = false;
        const uint64_t budget_ns = 1'000'000ULL;
        const uint64_t budget_ticks = ns_to_hsa_ticks(budget_ns, kFreq);
        const bool ok = waiter.wait_lt_one(
            GraphKind::Draft, budget_ns, kFreq,
            [&]() { return clock_ticks; },
            [&](uint64_t ticks, WaitState) -> int64_t {
                if (ticks == 0u) return 0; // Completed right as deadline hit!
                clock_ticks += ticks;
                return (clock_ticks > budget_ticks) ? 1 : 1;
            },
            [&]() { inactivated = true; });
        CHECK(ok && !inactivated);
    }

    // 7. Hung GPU timeout: invokes on_timeout_inactivate() and returns false!
    {
        uint64_t clock_ticks = 100ULL;
        bool inactivated = false;
        std::string err;
        const bool ok = waiter.wait_lt_one(
            GraphKind::Verify, 1'000'000ULL, kFreq,
            [&]() { return clock_ticks; },
            [&](uint64_t ticks, WaitState) -> int64_t {
                clock_ticks += ticks;
                return 1; // Stuck forever
            },
            [&]() { inactivated = true; }, &err);
        CHECK(!ok && inactivated && err.find("timeout") != std::string::npos);
        CHECK(waiter.stats().timeouts == 1u);
    }

    // 8. Clock near UINT64_MAX (wrap/large tick value): no underflow or overflow.
    {
        uint64_t clock_ticks = std::numeric_limits<uint64_t>::max() - 500ULL;
        const bool ok = waiter.wait_lt_one(
            GraphKind::Draft, 1'000'000ULL, kFreq,
            [&]() { return clock_ticks; },
            [&](uint64_t, WaitState) -> int64_t {
                return 0; // Immediate completion
            },
            []() { std::abort(); });
        CHECK(ok);
    }

    std::printf("[PASS] test_adaptive_wait_and_tick_math\n");
}

void test_production_aql_replay_8bank_and_settings() {
    namespace ar = hf::nemochonk::aql_replay;

    // 1. Settings registry: defaults preserved ("0") and all 4 new Wave-81 flags registered.
    {
        auto find_spec = [](const char* name) -> const hf::settings::Spec* {
            for (const auto& sp : hf::settings::registry()) {
                if (sp.name && std::strcmp(sp.name, name) == 0) return &sp;
            }
            return nullptr;
        };
        const auto* s_rep = find_spec("NEFON_AQL_REPLAY");
        CHECK(s_rep != nullptr && s_rep->default_value != nullptr && std::strcmp(s_rep->default_value, "0") == 0);
        const char* const new_flags[] = {
            "NEFON_AQL_ZEROSYNC_BRIDGE",
            "NEFON_AQL_SHARED_QUEUE_POOL",
            "NEFON_AQL_ADAPTIVE_WAIT",
            "NEFON_AQL_BATCH_DECODE",
        };
        for (const char* name : new_flags) {
            const auto* s = find_spec(name);
            CHECK(s != nullptr && s->default_value != nullptr && std::strcmp(s->default_value, "0") == 0);
        }
    }

    // 2. Production compile_aql_template: 10 parallel exl3_splitk nodes (all initially done_bank=0)
    //    must split cleanly at 8 banks/wave and remap kernarg bytes in init_slab_defaults().
    {
        ar::DependencyDag dag;
        dag.nodes.resize(10);
        for (uint32_t i = 0; i < 10; ++i) {
            auto& nd = dag.nodes[i];
            nd.node_id = i;
            nd.kernel_object = 0x1000ULL + i;
            nd.dimensions = 1u;
            nd.grid_size_x = 64u * 256u;
            nd.workgroup_size_x = 256u;
            nd.kernarg_size = 64u;
            nd.initial_kernarg.assign(64u, 0u);
            nd.done_bank = 0;
            nd.done_bank_kernarg_offset = 40u;
        }
        ar::AqlCompileOptions opts;
        opts.max_banks_per_wave = 8u;
        opts.allow_bank_remap = true;
        opts.fail_closed_on_unremappable_bank = true;
        opts.append_completion_barrier = true;
        ar::AqlReplayPlan plan;
        std::string err;
        CHECK(ar::compile_aql_template(dag, ar::AqlReplayMode::Tier2Coalesced, &plan, &err, opts));
        CHECK(ar::validate_aql_plan(dag, plan, &err));
        CHECK(plan.stats.max_banks_in_wave == 8u);
        CHECK(plan.stats.bank_overflow_splits == 1u);
        CHECK(plan.stats.remapped_bank_count == 8u);
        CHECK(plan.remapped_done_bank.size() == 10u);

        std::vector<uint8_t> slab(plan.slab.total_bytes + 64u, 0u);
        uintptr_t base = (reinterpret_cast<uintptr_t>(slab.data()) + 63u) & ~uintptr_t(63u);
        void* aligned_slab = reinterpret_cast<void*>(base);
        CHECK(plan.init_slab_defaults(aligned_slab, plan.slab.total_bytes, dag, &err));

        // Verify unique banks within every barrier-delimited wave and exact patched int32 in the live kernarg slab.
        uint32_t cur_wave_mask = 0u;
        uint32_t wave_idx = 0u;
        for (size_t pos = 0; pos < plan.exec_order.size(); ++pos) {
            if (pos > 0 && ar::header_barrier(plan.packets[pos].header)) {
                if (wave_idx == 0u) CHECK(cur_wave_mask == 0xFFu);
                cur_wave_mask = 0u;
                ++wave_idx;
            }
            const uint32_t u = plan.exec_order[pos];
            const int32_t b = plan.remapped_done_bank[u];
            CHECK(b >= 0 && b < 8);
            int32_t patched = -1;
            std::memcpy(&patched,
                        static_cast<const uint8_t*>(aligned_slab) + plan.slab.entries[pos].offset + 40u,
                        sizeof(int32_t));
            CHECK(patched == b);
            CHECK((cur_wave_mask & (1u << b)) == 0u);
            cur_wave_mask |= (1u << b);
        }
        CHECK(wave_idx == 1u);
        CHECK(cur_wave_mask == 0x03u);
    }

    // 3. Fixed-bank collision: 2 non-remappable nodes sharing bank 3 must split across a barrier.
    {
        ar::DependencyDag dag;
        dag.nodes.resize(2);
        for (uint32_t i = 0; i < 2; ++i) {
            auto& nd = dag.nodes[i];
            nd.node_id = i;
            nd.kernel_object = 0x2000ULL + i;
            nd.dimensions = 1u;
            nd.grid_size_x = 32u * 256u;
            nd.workgroup_size_x = 256u;
            nd.kernarg_size = 64u;
            nd.initial_kernarg.assign(64u, 0u);
            nd.done_bank = 3;
            nd.done_bank_kernarg_offset = std::numeric_limits<uint32_t>::max();
        }
        ar::AqlCompileOptions opts;
        ar::AqlReplayPlan plan;
        std::string err;
        CHECK(ar::compile_aql_template(dag, ar::AqlReplayMode::Tier2Coalesced, &plan, &err, opts));
        CHECK(ar::validate_aql_plan(dag, plan, &err));
        CHECK(plan.stats.fixed_bank_collision_splits == 1u);
        CHECK(plan.stats.barrier_bit_count >= 1u);
    }

    // 4. Fail-closed on out-of-range unremappable done_bank (>= 8).
    {
        ar::DependencyDag dag;
        dag.nodes.resize(1);
        auto& nd = dag.nodes[0];
        nd.node_id = 0;
        nd.kernel_object = 0x3000ULL;
        nd.dimensions = 1u;
        nd.grid_size_x = 16u * 256u;
        nd.workgroup_size_x = 256u;
        nd.kernarg_size = 64u;
        nd.initial_kernarg.assign(64u, 0u);
        nd.done_bank = 9;
        nd.done_bank_kernarg_offset = std::numeric_limits<uint32_t>::max();
        ar::AqlCompileOptions opts;
        ar::AqlReplayPlan plan;
        std::string err;
        CHECK(!ar::compile_aql_template(dag, ar::AqlReplayMode::Tier2Coalesced, &plan, &err, opts));
    }

    std::printf("[PASS] test_production_aql_replay_8bank_and_settings\n");
}

} // namespace

int main() {
    test_w79b_p0_collision_repro_and_fix();
    test_120k_synthetic_and_real_topology_waves();
    test_bridge_page_and_stream_tracker();
    test_shared_queue_pool_and_kernarg_dirty_flag();
    test_adaptive_wait_and_tick_math();
    test_production_aql_replay_8bank_and_settings();
    std::printf("[ALL PASS] w81_aql2_zerosync_cpu: %llu checks passed, 0 failures\n",
                static_cast<unsigned long long>(g_checks));
    return 0;
}
