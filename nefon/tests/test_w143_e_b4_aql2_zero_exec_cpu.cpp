#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "nemochonk_aql_replay.hpp"
#include "nemochonk_w143_e_b4_aql2_zero_exec.hpp"
#include "settings_registry.hpp"

namespace {

int g_failures = 0;
int g_checks = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_failures;
    }
}

using namespace hf::nemochonk::aql_replay;
namespace w143e = hf::nemochonk::w143e;

DependencyDag make_b4_m12_synthetic_dag(uint32_t n_kernels, uint32_t wave_width) {
    DependencyDag dag{};
    dag.nodes.resize(n_kernels);
    for (uint32_t i = 0; i < n_kernels; ++i) {
        auto& nd = dag.nodes[i];
        nd.node_id = i;
        nd.kernel_object = 0x100000ULL + static_cast<uint64_t>(i) * 64ULL;
        nd.dimensions = 3u;
        nd.workgroup_size_x = 128u;
        nd.grid_size_x = 16u * 128u; // HSA AQL grid_size is total work-items (blocks * workgroup_size)
        nd.kernarg_size = 192u;
        nd.initial_kernarg.assign(192u, static_cast<uint8_t>(i & 0xFFu));
        // Disjoint buffer accesses within each wave, RAW chain across consecutive waves.
        const uint32_t wave = i / wave_width;
        const uint32_t lane = i % wave_width;
        nd.buffer_accesses.push_back({0x1000ULL + static_cast<uint64_t>(wave) * 16ULL + lane, true});
        if (wave > 0u) {
            const uint32_t prev_wave = wave - 1u;
            const uint32_t prev_node = prev_wave * wave_width + (lane % wave_width);
            dag.edges.push_back({prev_node, i});
            nd.buffer_accesses.push_back({0x1000ULL + static_cast<uint64_t>(prev_wave) * 16ULL + lane, false});
        }
        if (i + 1u == n_kernels) {
            nd.host_visible_output = true;
        }
    }
    return dag;
}

void test_packet_budget_validator() {
    // Legacy 4096 ring holds up to 2048 packets at <= ring/2.
    {
        w143e::PacketBudgetInput in{978u, 478u, 4096u, 2u};
        const auto rep = w143e::validate_b4_packet_budget(in);
        check(rep.ok, "B=4 low end (978+478+2=1458) fits in 4096/2=2048");
        check(rep.total_packets == 1458u, "total_packets == 1458");
        check(rep.half_ring_limit == 2048u, "half_ring_limit == 2048");
        check(rep.headroom_packets == 590u, "headroom == 590");
    }
    // B=4 M=12 upper end (1200+600+2=1802) on default 8192 ring.
    {
        w143e::PacketBudgetInput in{1200u, 600u, 8192u, 2u};
        const auto rep = w143e::validate_b4_packet_budget(in);
        check(rep.ok, "B=4 high end (1200+600+2=1802) fits in 8192/2=4096");
        check(rep.total_packets == 1802u, "total_packets == 1802");
        check(rep.half_ring_limit == 4096u, "half_ring_limit == 4096");
        check(rep.headroom_packets == 2294u, "headroom == 2294");
    }
    // Oversized B=4 graph (2047+2+0=2049 > 4096/2) must FAIL on 4096 and PASS on 8192.
    {
        const auto r4 = w143e::validate_b4_packet_budget({1500u, 547u, 4096u, 2u});
        check(!r4.ok, "2049 packets rejected on 4096 ring (> ring/2)");
        check(r4.recommended_ring_size == 8192u, "recommends 8192 ring for 2049 packets");
        const auto r8 = w143e::validate_b4_packet_budget({1500u, 547u, 8192u, 2u});
        check(r8.ok, "2049 packets accepted on 8192 ring");
    }
    // Boundary: exact ring/2 passes, ring/2 + 1 fails.
    {
        check(w143e::validate_b4_packet_budget({1498u, 548u, 4096u, 2u}).ok, "2048 == 4096/2 passes");
        check(!w143e::validate_b4_packet_budget({1499u, 548u, 4096u, 2u}).ok, "2049 > 4096/2 fails");
        check(w143e::validate_b4_packet_budget({3000u, 1094u, 8192u, 2u}).ok, "4096 == 8192/2 passes");
        check(!w143e::validate_b4_packet_budget({3001u, 1094u, 8192u, 2u}).ok, "4097 > 8192/2 fails");
        check(w143e::validate_b4_packet_budget({10000u, 6382u, 32768u, 2u}).ok, "16384 == 32768/2 passes");
        check(!w143e::validate_b4_packet_budget({10001u, 6382u, 32768u, 2u}).ok, "16385 > 32768/2 fails");
    }
    // Reject invalid ring sizes, zero kernels, insufficient completion packets, overflow.
    {
        check(!w143e::validate_b4_packet_budget({10u, 0u, 2048u, 2u}).ok, "ring 2048 rejected (<4096)");
        check(!w143e::validate_b4_packet_budget({10u, 0u, 6000u, 2u}).ok, "non-pow2 ring 6000 rejected");
        check(!w143e::validate_b4_packet_budget({10u, 0u, 65536u, 2u}).ok, "ring 65536 rejected (>32768)");
        check(!w143e::validate_b4_packet_budget({0u, 0u, 8192u, 2u}).ok, "0 kernels rejected");
        check(!w143e::validate_b4_packet_budget({10u, 0u, 8192u, 1u}).ok, "completion_control_packets<2 rejected");
        check(w143e::recommend_b4_ring_size(UINT32_MAX, 10u, 2u) == 0u, "overflow recommend returns 0");
    }
}

void test_configurable_ring_capacity_and_emit() {
    // Legacy parity
    check(compute_required_ring_capacity(0u) == 0u, "legacy cap(0)==0");
    check(compute_required_ring_capacity(919u) == 4096u, "legacy cap(919)==4096");
    check(compute_required_ring_capacity(2049u) == 8192u, "legacy cap(2049)==8192");
    check(compute_required_ring_capacity_with_min(919u, 4096u) == 4096u, "with_min(919,4096)==4096");
    check(compute_required_ring_capacity_with_min(919u, 8192u) == 8192u, "with_min(919,8192)==8192");
    check(compute_required_ring_capacity_with_min(919u, 16384u) == 16384u, "with_min(919,16384)==16384");
    check(compute_required_ring_capacity_with_min(919u, 32768u) == 32768u, "with_min(919,32768)==32768");
    check(compute_required_ring_capacity_with_min(919u, 5000u) == 8192u, "non-pow2 min rounds up to 8192");
    check(compute_required_ring_capacity_with_min(0u, 8192u) == 0u, "with_min(0,8192)==0");
    check(compute_required_ring_capacity_with_min(100u, (1u << 31)) == 0u, "overflow min_ring rejected");

    // Compile + validate + emit B=4 M=12 DAG (1200 kernels, wave width 2 -> 600 waves) on ring 8192/16384/32768.
    const DependencyDag dag = make_b4_m12_synthetic_dag(1200u, 2u);
    for (uint32_t ring_sz : {8192u, 16384u, 32768u}) {
        AqlCompileOptions opts{};
        opts.level_schedule = false;
        opts.one_acquire_per_wave = true;
        opts.append_completion_barrier = true;
        opts.max_banks_per_wave = 8u;
        opts.allow_bank_remap = true;
        opts.dedup_post_barrier_system_acquire = true;
        opts.elide_gfx11_intra_agent_release = true;
        opts.min_ring_capacity = ring_sz;

        AqlReplayPlan plan{};
        std::string err;
        const bool ok = compile_aql_template(dag, AqlReplayMode::Tier2Coalesced, &plan, &err, opts);
        check(ok, "compile_aql_template B=4 M=12 1200-node DAG succeeds");
        if (!ok) {
            std::fprintf(stderr, "  err: %s\n", err.c_str());
            continue;
        }
        check(plan.required_ring_capacity == ring_sz, "plan.required_ring_capacity honors configured ring size");
        check(validate_aql_plan(dag, plan, &err), "validate_aql_plan passes for configured ring size");
        check(w143e::validate_b4_packet_budget({1200u, plan.stats.barrier_bit_count, ring_sz, 2u}).ok,
              "compiled B=4 M=12 plan satisfies packet budget <= ring/2");

        // Tamper test: shrinking required_ring_capacity below min_ring_capacity must fail validation.
        if (ring_sz > 4096u) {
            AqlReplayPlan bad = plan;
            bad.required_ring_capacity = 4096u;
            check(!validate_aql_plan(dag, bad, &err), "validate_aql_plan rejects ring < options.min_ring_capacity");
        }

        // Emit with wrap-around test (start near end of ring!).
        if (ring_sz == 8192u) {
            std::vector<uint8_t> slab_raw(static_cast<size_t>(plan.slab.total_bytes) + 64u, 0u);
            uintptr_t saddr = reinterpret_cast<uintptr_t>(slab_raw.data());
            uint8_t* slab_base = reinterpret_cast<uint8_t*>((saddr + 63u) & ~static_cast<uintptr_t>(63u));
            check(plan.init_slab_defaults(slab_base, plan.slab.total_bytes, dag, &err), "init_slab_defaults succeeds");
            check(plan.bind_kernarg_slab(reinterpret_cast<uint64_t>(slab_base), &err), "bind_kernarg_slab succeeds");
            plan.bind_completion_signal(0xBEEFULL);

            std::vector<uint8_t> ring_mem(static_cast<size_t>(ring_sz) * 64u + 64u, 0u);
            uintptr_t addr = reinterpret_cast<uintptr_t>(ring_mem.data());
            uint8_t* ring_base = reinterpret_cast<uint8_t*>((addr + 63u) & ~static_cast<uintptr_t>(63u));
            uint64_t read_idx = ring_sz - 300u;
            uint64_t write_idx = ring_sz - 300u;
            uint64_t cached_r = read_idx;
            uint64_t db_val = 0u;
            uint32_t db_rings = 0u;
            RingView rv{ring_base,
                        ring_sz,
                        [&] { return read_idx; },
                        [&] { return write_idx; },
                        [&](uint64_t v) { write_idx = v; },
                        [&](uint64_t v) { db_val = v; ++db_rings; },
                        &cached_r};
            const EmitResult er = AqlRingEmitter::emit_batch(rv, plan);
            check(er.ok, "ring-8192 wrap-around emit_batch succeeds");
            check(er.doorbell_rings == 1u, "single doorbell ring on 1201-packet B=4 batch");
            check(er.packets_emitted == 1201u, "1200 kernels + 1 completion barrier emitted");
            check(write_idx == (ring_sz - 300u) + 1201u, "write index advanced across wrap boundary");
            check(db_val == write_idx - 1u, "doorbell signaled final packet id");
        }
    }

    // Dual-queue min_ring_capacity=8192 check.
    {
        DependencyDag dq_dag = make_b4_m12_synthetic_dag(64u, 2u);
        dq_dag.nodes[1].queue_hint = 1u;
        AqlDualQueueCompileOptions dq_opts{};
        dq_opts.min_ring_capacity = 8192u;
        AqlDualQueuePlan dq_plan{};
        std::string err;
        const bool ok = compile_dual_queue_aql_template(dq_dag, &dq_plan, &err, dq_opts);
        check(ok, "dual-queue compile succeeds with min_ring_capacity=8192");
        if (ok) {
            check(dq_plan.required_ring_capacity_q0 == 8192u, "dual-queue Q0 ring == 8192");
            check(dq_plan.required_ring_capacity_q1 == 8192u, "dual-queue Q1 ring == 8192");
            check(validate_dual_queue_plan(dq_dag, dq_plan, &err), "dual-queue validate passes with 8192");
        }
    }
}

void test_zero_exec_policy_and_lifecycle() {
    // Default is OFF (legacy-identical).
    {
        const auto p = w143e::B4Aql2ReplayPolicy::legacy_default();
        check(!p.zero_exec_enabled, "default policy is OFF");
        check(p.ring_size == 8192u, "default ring_size is 8192");
        const auto d = w143e::evaluate_b4_build_decision(p, true);
        check(!d.allow_aql_build && d.instantiate_hip_graph && !d.destroy_captured_graph_immediately,
              "default policy preserves legacy hipGraphExec instantiate path");
    }
    // Mandatory Wave-85 fast preset enforcement on B=4.
    {
        auto p = w143e::B4Aql2ReplayPolicy::make_zero_exec(8192u);
        check(w143e::validate_b4_aql2_policy(p).ok, "valid ZeroExec policy passes");
        p.vram_kernargs = false;
        check(!w143e::validate_b4_aql2_policy(p).ok, "forbids PCIe kernargs (vram_kernargs=false)");
        check(w143e::evaluate_b4_build_decision(p, true).instantiate_hip_graph,
              "invalid policy fails closed to legacy instantiate");

        p = w143e::B4Aql2ReplayPolicy::make_zero_exec(8192u);
        p.fence_opt = 1u;
        check(!w143e::validate_b4_aql2_policy(p).ok, "forbids fence_opt < 2 on B=4");

        p = w143e::B4Aql2ReplayPolicy::make_zero_exec(8192u);
        p.shared_queue_pool = false;
        check(!w143e::validate_b4_aql2_policy(p).ok, "forbids shared_queue_pool=false on B=4");

        p = w143e::B4Aql2ReplayPolicy::make_zero_exec(6000u);
        check(!w143e::validate_b4_aql2_policy(p).ok, "forbids non-pow2 ring size");
    }
    // DualRetainedAB mode: keeps hipGraphExec_t alive as safe fallback on NotSubmitted.
    {
        const auto ab = w143e::B4Aql2ReplayPolicy::make_ab_dual_retained(8192u);
        const auto dec = w143e::evaluate_b4_build_decision(ab, true);
        check(dec.allow_aql_build && dec.instantiate_hip_graph && !dec.destroy_captured_graph_immediately,
              "AB dual-retained keeps exec alive");
        w143e::B4Aql2CacheSlot slot{};
        slot.commit_capture(0x42ULL, ab, true, 1050u, 510u);
        check(slot.is_live() && slot.matches_key(0x42ULL) && slot.aql_ready && slot.has_hip_graph_exec,
              "AB slot has both aql_ready and exec");
        check(!slot.is_zero_exec(), "AB slot reports is_zero_exec()==false");
        check(slot.decide_pre_launch(ab) == w143e::B4SlotDispatchAction::LaunchAql2,
              "AB slot launches via AQL-2");
        check(slot.handle_aql_outcome(ab, w143e::ReplayOutcomeMirror::Completed) ==
                  w143e::B4SlotDispatchAction::LaunchAql2,
              "AB Completed increments replay counter");
        check(slot.aql_replays == 1u, "aql_replays==1");
        check(slot.handle_aql_outcome(ab, w143e::ReplayOutcomeMirror::NotSubmitted) ==
                  w143e::B4SlotDispatchAction::FallbackHipGraphExec,
              "AB NotSubmitted safely falls back to hipGraphExec");
        check(slot.fallback_exec_count == 1u && !slot.poisoned, "AB fallback exec count == 1, not poisoned");
        check(slot.handle_aql_outcome(ab, w143e::ReplayOutcomeMirror::SubmittedUnknown) ==
                  w143e::B4SlotDispatchAction::QuarantineAbort,
              "AB SubmittedUnknown quarantines (NO fallback)");
        check(slot.poisoned && !slot.is_live() && !slot.matches_key(0x42ULL),
              "poisoned slot is never reused");
    }
    // ZeroExec mode: NEVER instantiates hipGraphExec_t; solves exec==nullptr miss-sentinel!
    {
        const auto zx = w143e::B4Aql2ReplayPolicy::make_zero_exec(8192u);
        const auto dec = w143e::evaluate_b4_build_decision(zx, true);
        check(dec.allow_aql_build && !dec.instantiate_hip_graph &&
                  dec.destroy_captured_graph_immediately && dec.eager_fallback_on_not_submitted,
              "ZeroExec skips cudaGraphInstantiate and destroys cudaGraph_t");
        w143e::B4Aql2CacheSlot slot{};
        slot.commit_capture(0x99ULL, zx, true, 1200u, 600u);
        check(slot.is_live() && slot.matches_key(0x99ULL), "ZeroExec slot is live despite exec==nullptr!");
        check(slot.aql_ready && !slot.has_hip_graph_exec && slot.is_zero_exec(), "ZeroExec has 0 B exec");
        check(slot.decide_pre_launch(zx) == w143e::B4SlotDispatchAction::LaunchAql2,
              "ZeroExec dispatches AQL-2");
        check(slot.handle_aql_outcome(zx, w143e::ReplayOutcomeMirror::NotSubmitted) ==
                  w143e::B4SlotDispatchAction::FallbackEager,
              "ZeroExec NotSubmitted falls back to eager");
        check(slot.fallback_eager_count == 1u && !slot.poisoned, "eager fallback count == 1");
        check(slot.handle_aql_outcome(zx, w143e::ReplayOutcomeMirror::SubmittedUnknown) ==
                  w143e::B4SlotDispatchAction::QuarantineAbort,
              "ZeroExec SubmittedUnknown quarantines (NO fallback)");
        check(slot.poisoned && !slot.is_live(), "ZeroExec poisoned slot quarantined");
    }
    // AQL build failure under ZeroExec falls back to instantiating hipGraphExec_t.
    {
        const auto zx = w143e::B4Aql2ReplayPolicy::make_zero_exec(8192u);
        const auto dec = w143e::evaluate_b4_build_decision(zx, false);
        check(dec.instantiate_hip_graph && !dec.destroy_captured_graph_immediately,
              "AQL build failure keeps hipGraphExec_t alive");
        w143e::B4Aql2CacheSlot slot{};
        slot.commit_capture(0x77ULL, zx, false, 1200u, 600u);
        check(!slot.aql_ready && slot.has_hip_graph_exec && slot.is_live(), "slot falls back to exec");
        check(slot.decide_pre_launch(zx) == w143e::B4SlotDispatchAction::FallbackHipGraphExec,
              "dispatches via hipGraphExec when AQL failed");
    }
}

void test_vram_ledger() {
    // 16..64 rings with 978..1200 kernels @ 192B aligned kernarg fits inside 15 MiB VRAM.
    {
        const auto r16 = w143e::compute_b4_vram_ledger({1000u, 192u, 16u, 8192u, true, true, true, 4u});
        check(r16.ok && r16.within_15mib_budget, "16 rings @ 1000x192B <= 15 MiB VRAM");
        check(r16.vram_ring_bytes_total == 0u, "HOST ring only -> 0 B VRAM rings");
        check(r16.host_ring_bytes_total == 4ULL * 8192ULL * 64ULL, "pooled 4 host rings == 2 MiB");

        const auto r64 = w143e::compute_b4_vram_ledger({1200u, 192u, 64u, 8192u, true, true, true, 4u});
        check(r64.ok && r64.within_15mib_budget, "64 rings @ 1200x192B == 14.06 MiB <= 15 MiB VRAM");
        check(r64.total_vram_bytes == 64ULL * 1200ULL * 192ULL, "exact VRAM byte count matches");
        check(r64.net_vram_saved_bytes_low > 125LL * 1024LL * 1024LL, "net VRAM freed > 125 MiB (low)");
        check(r64.net_vram_saved_bytes_high > 440LL * 1024LL * 1024LL, "net VRAM freed > 440 MiB (high)");

        check(w143e::plan_vram_bytes(1200u, 192u, 64u, 8192u) == r64.total_vram_bytes,
              "plan_vram_bytes matches ledger");

        // Honest check with real measured nemochonk+exl3 mean (320 B aligned64/kernel):
        const auto r16_real = w143e::compute_b4_vram_ledger({1200u, 320u, 16u, 8192u, true, true, true, 4u});
        check(r16_real.ok && r16_real.within_15mib_budget, "16 rings @ 1200x320B == 5.86 MiB <= 15 MiB");
        const auto r32_real = w143e::compute_b4_vram_ledger({1200u, 320u, 32u, 8192u, true, true, true, 4u});
        check(r32_real.ok && r32_real.within_15mib_budget, "32 rings @ 1200x320B == 11.72 MiB <= 15 MiB");
        const auto r64_real = w143e::compute_b4_vram_ledger({1200u, 320u, 64u, 8192u, true, true, true, 4u});
        check(r64_real.ok && !r64_real.within_15mib_budget, "64 rings @ 1200x320B honestly flags 23.44 MiB > 15 MiB");
        check(r64_real.net_vram_saved_bytes_low > 116LL * 1024LL * 1024LL, "64 rings @ 320B still frees >116 MiB vs 140 MiB");

        // Honest over-budget check: 64 rings @ 1200x256B = 18.75 MiB > 15 MiB.
        const auto r_over = w143e::compute_b4_vram_ledger({1200u, 256u, 64u, 8192u, true, true, true, 4u});
        check(r_over.ok && !r_over.within_15mib_budget, "64 rings @ 1200x256B honestly flags > 15 MiB");
    }
    // Check unpooled host rings count honestly.
    {
        const auto r_unpooled = w143e::compute_b4_vram_ledger({1000u, 192u, 16u, 8192u, true, true, false, 4u});
        check(r_unpooled.effective_host_queues == 16u, "unpooled tracks all 16 host rings");
        check(r_unpooled.host_ring_bytes_total == 16ULL * 8192ULL * 64ULL, "unpooled host ring == 8 MiB");
    }
}

void test_settings_registry_entries() {
    const auto& specs = hf::settings::registry();
    bool found_zero_exec = false;
    bool found_ring_size = false;
    for (const auto& s : specs) {
        if (std::strcmp(s.name, "NEFON_B4_AQL2_ZERO_EXEC") == 0) {
            found_zero_exec = true;
            check(s.type == hf::settings::Type::Bool, "NEFON_B4_AQL2_ZERO_EXEC is Bool");
            check(std::strcmp(s.default_value, "0") == 0, "NEFON_B4_AQL2_ZERO_EXEC default is \"0\"");
        }
        if (std::strcmp(s.name, "NEFON_B4_AQL2_RING_SIZE") == 0) {
            found_ring_size = true;
            check(s.type == hf::settings::Type::Int, "NEFON_B4_AQL2_RING_SIZE is Int");
            check(std::strcmp(s.default_value, "8192") == 0, "NEFON_B4_AQL2_RING_SIZE default is \"8192\"");
            check(s.has_range && s.min_value == 4096.0 && s.max_value == 32768.0,
                  "NEFON_B4_AQL2_RING_SIZE range is 4096..32768");
        }
    }
    check(found_zero_exec, "NEFON_B4_AQL2_ZERO_EXEC registered in settings_registry.hpp");
    check(found_ring_size, "NEFON_B4_AQL2_RING_SIZE registered in settings_registry.hpp");
}

} // namespace

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    test_packet_budget_validator();
    test_configurable_ring_capacity_and_emit();
    test_zero_exec_policy_and_lifecycle();
    test_vram_ledger();
    test_settings_registry_entries();

    if (g_failures == 0) {
        std::printf("[PASS] test_w143_e_b4_aql2_zero_exec_cpu (%d checks, 0 failures)\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "[FAIL] test_w143_e_b4_aql2_zero_exec_cpu (%d failures / %d checks)\n", g_failures, g_checks);
    return 1;
}
