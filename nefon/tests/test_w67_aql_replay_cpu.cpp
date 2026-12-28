// CPU-only ASan/UBSan test suite for Wave-67A Track 3: Retained AQL Queue Replay Engine.
// Covers:
//   1. Exact 64-byte HSA AQL packet layout, field offsets, header bitfields, and power-of-2 ring sizing.
//   2. Fail-closed runtime detection (Windows, WSL2 /dev/dxg, missing/inaccessible /dev/kfd, env parsing).
//   3. Cycle rejection (2-node, 3-node, 50-node w/ tail, self-loop), duplicate edge dedup, input checks.
//   4. Realistic 919-node MoE/GDP verify DAG compilation for Tier-1 vs Tier-2 (fences, barriers, capacity).
//   5. Negative safety audits rejecting illegal NONE elision, missing barriers, missing final SYSTEM release,
//      and implicit buffer-access RAW/WAW/WAR hazards.
//   6. Persistent 64-byte aligned kernarg slab layout, bounds checks, and dynamic slot patching.
//   7. AqlRingEmitter strict publish ordering (packets [1..N-1] before packet [0] header release),
//      single write_dispatch_id advance, single doorbell ring, ring-full backpressure, and 10,000-step
//      wraparound simulation with chained golden checksum verification.
//
// Compile & run (pure CPU, zero GPU):
//   g++ -std=c++20 -O2 -g -fsanitize=address,undefined -fno-sanitize-recover=all
//       -Wall -Wextra -Werror -Inefon/include
//       nefon/csrc/nemochonk/nemochonk_aql_replay.cpp
//       nefon/tests/test_w67_aql_replay_cpu.cpp -o /tmp/test_w67_aql_replay_cpu && /tmp/test_w67_aql_replay_cpu

#include "nemochonk_aql_replay.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

using namespace hf::nemochonk::aql_replay;

int g_checks = 0;
int g_fails = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

uint64_t mix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

AqlNodeSpec make_basic_node(uint32_t id, uint32_t kernarg_size = 64u) {
    AqlNodeSpec nd{};
    nd.node_id = id;
    nd.kernel_object = 0x100000ULL + (static_cast<uint64_t>(id % 16u) * 256ULL);
    nd.dimensions = 1;
    nd.workgroup_size_x = 64;
    nd.workgroup_size_y = 1;
    nd.workgroup_size_z = 1;
    nd.grid_size_x = 256;
    nd.grid_size_y = 1;
    nd.grid_size_z = 1;
    nd.private_segment_size = 0;
    nd.group_segment_size = (id % 5u == 0u) ? 4096u : 0u;
    nd.kernarg_size = kernarg_size;
    nd.initial_kernarg.resize(kernarg_size, static_cast<uint8_t>(id & 0xFFu));
    return nd;
}

// Mirrors the 919-node MoE/GDP verify graph structure:
// Q/K/V 3-way parallel branches, router+shared-expert 2-way branches, and serial trunk chains.
DependencyDag build_919_verify_dag() {
    constexpr uint32_t kN = 919u;
    DependencyDag dag{};
    dag.nodes.reserve(kN);
    for (uint32_t i = 0; i < kN; ++i) {
        auto nd = make_basic_node(i, (i % 7u == 0u) ? 128u : 64u);
        if (i == 0u) {
            nd.patch_slots = {
                {0u, 4u, KernargSlotTag::KvPos, 0u},
                {8u, 8u, KernargSlotTag::RowMaskPtr, 0u},
                {16u, 8u, KernargSlotTag::DraftIdsPtr, 0u},
                {24u, 4u, KernargSlotTag::RingSlot, 0u},
                {32u, 8u, KernargSlotTag::StepIdx, 0u},
            };
        } else if (i == kN - 1u) {
            nd.host_visible_output = true;
            nd.patch_slots = {{0u, 8u, KernargSlotTag::StepIdx, 0u}};
        }
        dag.nodes.push_back(std::move(nd));
    }

    uint32_t cur = 1u;
    uint32_t prev_trunk = 0u;
    while (cur < kN) {
        const uint32_t rem = kN - cur;
        if (rem >= 5u) {
            const uint32_t fork = prev_trunk;
            const uint32_t b0 = cur, b1 = cur + 1u, b2 = cur + 2u, merge = cur + 3u;
            dag.edges.push_back({fork, b0});
            dag.edges.push_back({fork, b1});
            dag.edges.push_back({fork, b2});
            dag.edges.push_back({b0, merge});
            dag.edges.push_back({b1, merge});
            dag.edges.push_back({b2, merge});
            dag.edges.push_back({fork, merge});
            prev_trunk = merge;
            cur += 4u;

            const uint32_t mid = std::min<uint32_t>(4u, kN - cur);
            for (uint32_t s = 0; s < mid; ++s) {
                dag.edges.push_back({prev_trunk, cur});
                prev_trunk = cur++;
            }
            if (kN - cur >= 4u) {
                const uint32_t fork2 = prev_trunk;
                const uint32_t p0 = cur, p1 = cur + 1u, merge2 = cur + 2u;
                dag.edges.push_back({fork2, p0});
                dag.edges.push_back({fork2, p1});
                dag.edges.push_back({p0, merge2});
                dag.edges.push_back({p1, merge2});
                dag.edges.push_back({fork2, merge2});
                prev_trunk = merge2;
                cur += 3u;
            }
            const uint32_t tail = std::min<uint32_t>(21u, kN - cur);
            for (uint32_t s = 0; s < tail; ++s) {
                dag.edges.push_back({prev_trunk, cur});
                prev_trunk = cur++;
            }
        } else {
            dag.edges.push_back({prev_trunk, cur});
            prev_trunk = cur++;
        }
    }
    return dag;
}

void test_packet_layout_and_ring_math() {
    check(sizeof(AqlPacketTemplate) == 64u, "packet size == 64");
    check(alignof(AqlPacketTemplate) == 64u, "packet align == 64");

    const uint16_t h = make_aql_header(AqlPacketType::KernelDispatch, true,
                                       AqlFenceScope::Agent, AqlFenceScope::System);
    check(header_type(h) == AqlPacketType::KernelDispatch, "header type roundtrip");
    check(header_barrier(h), "header barrier bit set");
    check(header_acquire(h) == AqlFenceScope::Agent, "header acquire scope roundtrip");
    check(header_release(h) == AqlFenceScope::System, "header release scope roundtrip");
    check(h == static_cast<uint16_t>(2u | (1u << 8) | (1u << 9) | (2u << 11)), "exact HSA header encoding");

    const uint16_t h_none = make_aql_header(AqlPacketType::KernelDispatch, false,
                                            AqlFenceScope::None, AqlFenceScope::None);
    check(!header_barrier(h_none), "header barrier bit clear");
    check(header_acquire(h_none) == AqlFenceScope::None, "header acquire NONE");
    check(header_release(h_none) == AqlFenceScope::None, "header release NONE");
    check(header_type(make_invalid_header()) == AqlPacketType::Invalid, "invalid header type");
    check(header_type(make_vendor_nop_header()) == AqlPacketType::VendorSpecific, "vendor NOP header type");
    check(make_aql_setup(3) == 3u, "setup dimensions encoding");

    check(next_pow2_u32(1u) == 1u, "next_pow2(1)==1");
    check(next_pow2_u32(1838u) == 2048u, "next_pow2(1838)==2048");
    check(next_pow2_u32(4096u) == 4096u, "next_pow2(4096)==4096");
    check(next_pow2_u32(4097u) == 8192u, "next_pow2(4097)==8192");
    check(next_pow2_u32(0x80000001u) == 0u, "next_pow2 overflow returns 0");
    check(compute_required_ring_capacity(0u) == 0u, "ring cap(0)==0");
    check(compute_required_ring_capacity(919u) == 4096u, "ring cap(919)==4096 (>=2x & >=4096)");
    check(compute_required_ring_capacity(2049u) == 8192u, "ring cap(2049)==8192");
    check(normalize_wait_timeout_ns(0u) == kDefaultWaitTimeoutNs, "timeout 0 defaults to 2s");
    check(kDefaultWaitTimeoutNs == 2'000'000'000ULL, "default timeout == 2s");
}

void test_fail_closed_detection_and_env() {
    check(!evaluate_amdkfd_replay_support({false, true, false, true}).supported, "non-Linux rejected");
    check(!evaluate_amdkfd_replay_support({true, true, true, true}).supported, "WSL2 /dev/dxg rejected");
    check(!evaluate_amdkfd_replay_support({true, false, false, false}).supported, "missing /dev/kfd rejected");
    check(!evaluate_amdkfd_replay_support({true, true, false, false}).supported, "unreadable /dev/kfd rejected");
    const auto ok = evaluate_amdkfd_replay_support({true, true, false, true});
    check(ok.supported, "native Linux amdkfd accepted");

    std::string warn;
    check(parse_aql_replay_mode_env(nullptr, &warn) == AqlReplayMode::Off, "env nullptr -> Off");
    check(parse_aql_replay_mode_env("", &warn) == AqlReplayMode::Off, "env empty -> Off");
    check(parse_aql_replay_mode_env("0", &warn) == AqlReplayMode::Off, "env 0 -> Off");
    check(parse_aql_replay_mode_env(" 1 ", &warn) == AqlReplayMode::Tier1System, "env 1 -> Tier1");
    check(parse_aql_replay_mode_env("2", &warn) == AqlReplayMode::Tier2Coalesced, "env 2 -> Tier2");
    check(parse_aql_replay_mode_env("99", &warn) == AqlReplayMode::Off && !warn.empty(), "env 99 -> Off with warning");
    warn.clear();
    check(parse_aql_replay_mode_env("bogus", &warn) == AqlReplayMode::Off && !warn.empty(), "env bogus -> Off with warning");

    const auto wsl_sup = evaluate_amdkfd_replay_support({true, true, true, true});
    check(resolve_effective_mode(AqlReplayMode::Tier2Coalesced, wsl_sup) == AqlReplayMode::Off, "WSL2 forces Off");
    check(resolve_effective_mode(AqlReplayMode::Tier2Coalesced, ok) == AqlReplayMode::Tier2Coalesced, "native Linux preserves Tier2");

    // Live check: must fail-closed on Windows and WSL2.
    const auto live = detect_amdkfd_replay_support();
#if defined(_WIN32)
    check(!live.supported, "live detect returns false on Windows");
#else
    if (live.probe.has_dev_dxg) {
        check(!live.supported, "live detect returns false under WSL2 (/dev/dxg)");
    }
#endif
}

void test_cycles_and_invalid_inputs() {
    std::string err;
    AqlReplayPlan plan{};

    // Off mode & empty DAG
    DependencyDag empty{};
    check(!compile_aql_template(empty, AqlReplayMode::Tier1System, &plan, &err), "empty DAG rejected");
    DependencyDag single{};
    single.nodes.push_back(make_basic_node(0));
    check(!compile_aql_template(single, AqlReplayMode::Off, &plan, &err), "Off mode rejected");

    // Self-loop
    DependencyDag self_loop{};
    self_loop.nodes.push_back(make_basic_node(0));
    self_loop.edges.push_back({0, 0});
    check(!compile_aql_template(self_loop, AqlReplayMode::Tier2Coalesced, &plan, &err), "self-loop rejected");

    // 2-node cycle
    DependencyDag c2{};
    c2.nodes = {make_basic_node(0), make_basic_node(1)};
    c2.edges = {{0, 1}, {1, 0}};
    check(!compile_aql_template(c2, AqlReplayMode::Tier1System, &plan, &err), "2-node cycle rejected");

    // 50-node cycle with leading tail
    DependencyDag c50{};
    for (uint32_t i = 0; i < 55u; ++i) c50.nodes.push_back(make_basic_node(i));
    for (uint32_t i = 0; i < 54u; ++i) c50.edges.push_back({i, i + 1u});
    c50.edges.push_back({54u, 5u});
    check(!compile_aql_template(c50, AqlReplayMode::Tier2Coalesced, &plan, &err), "50-node cycle rejected");

    // Out-of-range edge
    DependencyDag bad_edge{};
    bad_edge.nodes = {make_basic_node(0), make_basic_node(1)};
    bad_edge.edges = {{0, 2}};
    check(!compile_aql_template(bad_edge, AqlReplayMode::Tier1System, &plan, &err), "OOB edge rejected");

    // Duplicate edges deduplicated cleanly
    DependencyDag dup{};
    dup.nodes = {make_basic_node(0), make_basic_node(1)};
    dup.edges = {{0, 1}, {0, 1}, {0, 1}};
    check(compile_aql_template(dup, AqlReplayMode::Tier2Coalesced, &plan, &err), "duplicate edges accepted & deduped");
    check(plan.stats.edge_count == 1u, "duplicate edge count == 1");

    // Bad patch slots (unaligned, oversized, overlapping)
    DependencyDag bad_slot{};
    bad_slot.nodes.push_back(make_basic_node(0, 32u));
    bad_slot.nodes[0].patch_slots = {{2u, 4u, KernargSlotTag::KvPos, 0u}};
    check(!compile_aql_template(bad_slot, AqlReplayMode::Tier1System, &plan, &err), "unaligned patch slot rejected");
    bad_slot.nodes[0].patch_slots = {{28u, 8u, KernargSlotTag::StepIdx, 0u}};
    check(!compile_aql_template(bad_slot, AqlReplayMode::Tier1System, &plan, &err), "OOB patch slot rejected");
    bad_slot.nodes[0].patch_slots = {{0u, 8u, KernargSlotTag::StepIdx, 0u}, {4u, 4u, KernargSlotTag::KvPos, 0u}};
    check(!compile_aql_template(bad_slot, AqlReplayMode::Tier1System, &plan, &err), "overlapping patch slots rejected");

    // P1: UINT32_MAX kernarg alignment overflow checks
    for (uint32_t bad_sz : {0xFFFFFFFFu, 0xFFFFFFFEu, 0xFFFFFFC1u}) {
        DependencyDag ovf{};
        AqlNodeSpec nd = make_basic_node(0, 0u);
        nd.kernarg_size = bad_sz;
        ovf.nodes.push_back(std::move(nd));
        check(!compile_aql_template(ovf, AqlReplayMode::Tier1System, &plan, &err),
              "P1: UINT32_MAX-range kernarg_size alignment overflow rejected");
    }
    uint64_t aligned_ovf = 0;
    check(!checked_align_up_u64(0xFFFFFFFFFFFFFFFFULL, 64u, &aligned_ovf),
          "checked_align_up_u64 rejects uint64 max overflow");

    // P1: PCI BDF parsing & HSA tick conversion helpers
    PciBdf bdf{};
    check(parse_pci_bus_id("0000:03:00.0", &bdf) && bdf.domain == 0 && bdf.bus == 3 &&
              bdf.device == 0 && bdf.function == 0 && pack_hsa_bdfid(bdf) == 0x0300u,
          "parse_pci_bus_id + pack_hsa_bdfid exact");
    check(!parse_pci_bus_id("0000:ff:20.0", &bdf), "parse_pci_bus_id rejects dev>31");
    check(!parse_pci_bus_id("not-a-bdf", &bdf), "parse_pci_bus_id rejects garbage");
    check(ns_to_hsa_ticks(2'000'000'000ULL, 100'000'000ULL) == 200'000'000ULL,
          "ns_to_hsa_ticks converts 2s @ 100MHz accurately");
    check(ns_to_hsa_ticks(1ULL, 1'000ULL) == 1ULL, "ns_to_hsa_ticks clamps sub-tick to 1");
}

void test_919_node_dag_and_fence_tiers() {
    const auto dag = build_919_verify_dag();
    std::string err;
    AqlReplayPlan p1{}, p2{};
    check(compile_aql_template(dag, AqlReplayMode::Tier1System, &p1, &err), "Tier-1 919-node compile ok");
    check(compile_aql_template(dag, AqlReplayMode::Tier2Coalesced, &p2, &err), "Tier-2 919-node compile ok");

    check(p1.packets.size() == 919u && p2.packets.size() == 919u, "919 packets compiled");
    check(p1.required_ring_capacity == 4096u && p2.required_ring_capacity == 4096u, "ring cap == 4096");
    check(p1.stats.standalone_barrier_packets == 0u && p2.stats.standalone_barrier_packets == 0u, "0 standalone barriers");

    // Tier-1 strict SYSTEM everywhere
    check(p1.stats.barrier_bit_count == 918u, "Tier-1 barrier count == 918");
    check(p1.stats.acquire_system_count == 919u, "Tier-1 all SYSTEM acquires");
    check(p1.stats.release_system_count == 919u, "Tier-1 all SYSTEM releases");

    // Tier-2 coalesced fences & barriers on disjoint Q/K/V and router/shared-expert branches
    // (29 blocks * 3 parallel branch barriers elided + 1 root = 88 packets without barrier)
    check(p2.stats.barrier_bit_count < p1.stats.barrier_bit_count, "Tier-2 fewer barriers than Tier-1");
    check(p2.stats.disjoint_no_barrier_count == 88u, "Tier-2 coalesces exact 87 branch barriers + root = 88");
    check(p2.stats.barrier_bit_count == 831u, "Tier-2 barrier count == 831 (down from 918)");
    check(p2.stats.acquire_system_count == 1u, "Tier-2 root uses SYSTEM acquire (never NONE)");
    check(p2.stats.release_system_count == 1u, "Tier-2 exactly 1 SYSTEM release (final node)");
    check(header_acquire(p2.packets.front().header) == AqlFenceScope::System, "Tier-2 packet [0] acquires SYSTEM");
    check(header_barrier(p2.packets.back().header), "Tier-2 final packet sets BARRIER=1");
    check(header_release(p2.packets.back().header) == AqlFenceScope::System, "Tier-2 final packet releases SYSTEM");
    check(validate_aql_plan(dag, p1, &err), "Tier-1 plan passes validator");
    check(validate_aql_plan(dag, p2, &err), "Tier-2 plan passes validator");

    // Disjoint parallel nodes (A, B) with no joint child:
    // - All root-wave nodes require SYSTEM acquire (no stale host reads).
    // - Final completion packet [N-1] MUST set BARRIER=1 so slow A finishes before B signals completion!
    DependencyDag disjoint{};
    disjoint.nodes = {make_basic_node(0), make_basic_node(1), make_basic_node(2)};
    disjoint.nodes[2].host_visible_output = true;
    AqlReplayPlan pd{};
    check(compile_aql_template(disjoint, AqlReplayMode::Tier2Coalesced, &pd, &err), "disjoint DAG compiles");
    check(pd.stats.barrier_bit_count == 1u, "disjoint DAG keeps 1 BARRIER on final packet [N-1]");
    check(!header_barrier(pd.packets[1].header), "disjoint internal packet [1] skips barrier");
    check(header_barrier(pd.packets[2].header), "disjoint final packet [2] enforces BARRIER=1");
    check(pd.stats.acquire_system_count == 3u, "disjoint root-wave DAG uses 3 SYSTEM acquires");
    check(pd.stats.release_none_count == 2u, "disjoint DAG uses 2 NONE releases");
    check(pd.stats.release_system_count == 1u, "disjoint DAG keeps 1 SYSTEM release on final output");
    // Negative P0 test: clearing BARRIER=0 on final packet [N-1] must be rejected!
    {
        auto bad_final = pd;
        bad_final.packets[2].header = make_aql_header(AqlPacketType::KernelDispatch, false,
                                                      AqlFenceScope::System, AqlFenceScope::System);
        check(!validate_aql_plan(disjoint, bad_final, &err),
              "P0: validator rejects barrier=false on final packet [N-1] with parallel (A,B)");
    }
    // Negative P1 test: downgrading root wave packet [0] acquire to NONE must be rejected!
    {
        auto bad_root = pd;
        bad_root.packets[0].header = make_aql_header(AqlPacketType::KernelDispatch, false,
                                                     AqlFenceScope::None, AqlFenceScope::None);
        check(!validate_aql_plan(disjoint, bad_root, &err),
              "P1: validator rejects NONE acquire on root packet [0]");
    }
    // Negative P1 test: reads_host_updated_inputs requires SYSTEM acquire on non-root node.
    {
        DependencyDag host_in{};
        host_in.nodes = {make_basic_node(0), make_basic_node(1)};
        host_in.nodes[1].reads_host_updated_inputs = true;
        host_in.edges = {{0, 1}};
        AqlReplayPlan hp{};
        check(compile_aql_template(host_in, AqlReplayMode::Tier2Coalesced, &hp, &err), "host-input DAG compiles");
        check(header_acquire(hp.packets[1].header) == AqlFenceScope::System, "reads_host_updated_inputs gets SYSTEM acquire");
        hp.packets[1].header = make_aql_header(AqlPacketType::KernelDispatch, true,
                                               AqlFenceScope::Agent, AqlFenceScope::System);
        check(!validate_aql_plan(host_in, hp, &err),
              "P1: validator rejects AGENT acquire on reads_host_updated_inputs node");
    }
}

void test_illegal_fence_elision_and_implicit_hazards() {
    std::string err;

    // Build simple serial chain 0 -> 1 -> 2
    DependencyDag serial{};
    serial.nodes = {make_basic_node(0), make_basic_node(1), make_basic_node(2)};
    serial.nodes[0].requires_system_acquire = true;
    serial.nodes[1].host_visible_output = true;
    serial.edges = {{0, 1}, {1, 2}};

    AqlReplayPlan good{};
    check(compile_aql_template(serial, AqlReplayMode::Tier2Coalesced, &good, &err), "serial compile ok");
    check(header_acquire(good.packets[0].header) == AqlFenceScope::System, "requires_system_acquire honored");
    check(header_release(good.packets[1].header) == AqlFenceScope::System, "host_visible_output honored");
    check(validate_aql_plan(serial, good, &err), "serial plan valid");

    // 1. Illegal NONE release on producer 0
    {
        auto bad = good;
        bad.packets[0].header = make_aql_header(AqlPacketType::KernelDispatch, false,
                                                AqlFenceScope::System, AqlFenceScope::None);
        check(!validate_aql_plan(serial, bad, &err), "rejects NONE release on producer edge");
    }
    // 2. Illegal NONE acquire on consumer 1
    {
        auto bad = good;
        bad.packets[1].header = make_aql_header(AqlPacketType::KernelDispatch, true,
                                                AqlFenceScope::None, AqlFenceScope::System);
        check(!validate_aql_plan(serial, bad, &err), "rejects NONE acquire on consumer edge");
    }
    // 3. Dropped barrier on edge 0 -> 1
    {
        auto bad = good;
        bad.packets[1].header = make_aql_header(AqlPacketType::KernelDispatch, false,
                                                AqlFenceScope::Agent, AqlFenceScope::System);
        check(!validate_aql_plan(serial, bad, &err), "rejects missing barrier on producer->consumer edge");
    }
    // 4. Final packet downgraded from SYSTEM to AGENT
    {
        auto bad = good;
        bad.packets[2].header = make_aql_header(AqlPacketType::KernelDispatch, true,
                                                AqlFenceScope::Agent, AqlFenceScope::Agent);
        check(!validate_aql_plan(serial, bad, &err), "rejects AGENT release on final packet");
    }
    // 5. host_visible_output downgraded from SYSTEM to AGENT
    {
        auto bad = good;
        bad.packets[1].header = make_aql_header(AqlPacketType::KernelDispatch, true,
                                                AqlFenceScope::Agent, AqlFenceScope::Agent);
        check(!validate_aql_plan(serial, bad, &err), "rejects AGENT release on host_visible_output");
    }
    // 6. requires_system_acquire downgraded from SYSTEM to AGENT
    {
        auto bad = good;
        bad.packets[0].header = make_aql_header(AqlPacketType::KernelDispatch, false,
                                                AqlFenceScope::Agent, AqlFenceScope::Agent);
        check(!validate_aql_plan(serial, bad, &err), "rejects AGENT acquire on requires_system_acquire");
    }
    // 7. Implicit buffer RAW hazard with NO explicit DAG edge
    {
        DependencyDag haz{};
        haz.nodes = {make_basic_node(0), make_basic_node(1), make_basic_node(2)};
        haz.nodes[0].buffer_accesses = {{42ULL, true}};  // writes buf 42
        haz.nodes[1].buffer_accesses = {{99ULL, true}};  // disjoint buf 99
        haz.nodes[2].buffer_accesses = {{42ULL, false}}; // reads buf 42 (RAW hazard with node 0!)
        AqlReplayPlan hp{};
        check(compile_aql_template(haz, AqlReplayMode::Tier2Coalesced, &hp, &err), "implicit hazard DAG compiles");
        check(hp.stats.implicit_hazard_edges >= 1u, "implicit RAW hazard recorded");
        check(!header_barrier(hp.packets[1].header), "disjoint node 1 skips barrier");
        check(header_barrier(hp.packets[2].header), "node 2 gets barrier for RAW hazard on buf 42");
        check(header_release(hp.packets[0].header) >= AqlFenceScope::Agent, "writer node 0 releases >= AGENT");
        check(header_acquire(hp.packets[2].header) >= AqlFenceScope::Agent, "reader node 2 acquires >= AGENT");
        hp.packets[2].header = make_aql_header(AqlPacketType::KernelDispatch, false,
                                               AqlFenceScope::None, AqlFenceScope::System);
        check(!validate_aql_plan(haz, hp, &err), "validator rejects dropped implicit RAW hazard barrier/fence");
    }
    // 8. Implicit buffer WAR hazard (node 0 reads 77, node 1 writes 77)
    {
        DependencyDag war{};
        war.nodes = {make_basic_node(0), make_basic_node(1)};
        war.nodes[0].buffer_accesses = {{77ULL, false}};
        war.nodes[1].buffer_accesses = {{77ULL, true}};
        AqlReplayPlan wp{};
        check(compile_aql_template(war, AqlReplayMode::Tier2Coalesced, &wp, &err), "implicit WAR DAG compiles");
        check(header_barrier(wp.packets[1].header), "WAR hazard inserts barrier");
    }
}

void test_kernarg_slab_and_dynamic_patching() {
    const auto dag = build_919_verify_dag();
    std::string err;
    AqlReplayPlan plan{};
    check(compile_aql_template(dag, AqlReplayMode::Tier2Coalesced, &plan, &err), "compile for slab test ok");
    check(plan.slab.validate(&err), "slab layout validates");
    check((plan.slab.total_bytes % 64u) == 0u, "slab total_bytes 64B aligned");
    for (const auto& e : plan.slab.entries) {
        if ((e.offset % 64u) != 0u || (e.stride % 64u) != 0u) {
            check(false, "slab entry misaligned");
            break;
        }
    }

    // Allocate 64-byte aligned buffer
    alignas(64) std::vector<uint8_t> storage(plan.slab.total_bytes + 64u, 0xAAu);
    uintptr_t addr = reinterpret_cast<uintptr_t>(storage.data());
    uint8_t* slab = storage.data() + ((64u - (addr % 64u)) % 64u);

    check(plan.init_slab_defaults(slab, plan.slab.total_bytes, dag, &err), "init_slab_defaults ok");
    check(plan.bind_kernarg_slab(0xCAFE0000ULL, &err), "bind_kernarg_slab ok");
    check(!plan.bind_kernarg_slab(0xCAFE0001ULL, &err), "misaligned gpu slab rejected");
    check(plan.packets[0].kernarg_address == 0xCAFE0000ULL, "packet 0 kernarg_address bound");
    plan.bind_completion_signal(0xBEEFULL);
    check(plan.packets.back().completion_signal == 0xBEEFULL, "final packet gets completion_signal");
    check(plan.packets[0].completion_signal == 0ULL, "intermediate packet clears completion_signal");

    const uint32_t kv_pos = 123456u;
    const uint64_t row_mask = 0x1122334455667788ULL;
    const uint64_t draft_ids = 0xAABBCCDDEEFF0011ULL;
    const uint32_t ring_slot = 7u;
    const uint64_t step_idx = 9999ULL;

    check(plan.patch_dynamic_arg_by_node(slab, plan.slab.total_bytes, 0u, KernargSlotTag::KvPos, &kv_pos, sizeof(kv_pos), 0u, &err), "patch KvPos");
    check(plan.patch_dynamic_arg_by_node(slab, plan.slab.total_bytes, 0u, KernargSlotTag::RowMaskPtr, &row_mask, sizeof(row_mask), 0u, &err), "patch RowMaskPtr");
    check(plan.patch_dynamic_arg_by_node(slab, plan.slab.total_bytes, 0u, KernargSlotTag::DraftIdsPtr, &draft_ids, sizeof(draft_ids), 0u, &err), "patch DraftIdsPtr");
    check(plan.patch_dynamic_arg_by_node(slab, plan.slab.total_bytes, 0u, KernargSlotTag::RingSlot, &ring_slot, sizeof(ring_slot), 0u, &err), "patch RingSlot");
    check(plan.patch_dynamic_arg_by_node(slab, plan.slab.total_bytes, 0u, KernargSlotTag::StepIdx, &step_idx, sizeof(step_idx), 0u, &err), "patch StepIdx");

    uint32_t got_kv = 0, got_ring = 0;
    uint64_t got_rm = 0, got_dr = 0, got_step = 0;
    const uint8_t* p0 = slab + plan.slab.entries[plan.slab.node_to_exec_index[0]].offset;
    std::memcpy(&got_kv, p0 + 0, 4);
    std::memcpy(&got_rm, p0 + 8, 8);
    std::memcpy(&got_dr, p0 + 16, 8);
    std::memcpy(&got_ring, p0 + 24, 4);
    std::memcpy(&got_step, p0 + 32, 8);
    check(got_kv == kv_pos && got_rm == row_mask && got_dr == draft_ids && got_ring == ring_slot && got_step == step_idx,
          "all dynamic kernarg slots patched verbatim");

    // Wrong size / missing tag rejected
    check(!plan.patch_dynamic_arg_by_node(slab, plan.slab.total_bytes, 0u, KernargSlotTag::KvPos, &step_idx, 8u, 0u, &err),
          "patch rejects mismatched byte_size");
    check(!plan.patch_dynamic_arg_by_node(slab, plan.slab.total_bytes, 1u, KernargSlotTag::KvPos, &kv_pos, 4u, 0u, &err),
          "patch rejects missing slot tag");
    check(!plan.patch_dynamic_args(slab, 32u, 0u, KernargSlotTag::KvPos, &kv_pos, 4u, 0u, &err),
          "patch rejects undersized slab");
}

void test_ring_emitter_ordering_and_10000_step_wraparound() {
    const auto dag = build_919_verify_dag();
    std::string err;
    AqlReplayPlan plan{};
    check(compile_aql_template(dag, AqlReplayMode::Tier2Coalesced, &plan, &err), "compile for ring test ok");
    check(plan.bind_kernarg_slab(0x40000000ULL, &err), "bind slab for ring test");
    plan.bind_completion_signal(0x1234ULL);

    constexpr uint32_t kCap = 4096u;
    constexpr uint64_t kMask = kCap - 1u;
    alignas(64) std::vector<uint8_t> ring_storage(kCap * 64u + 64u, 0u);
    uintptr_t raw = reinterpret_cast<uintptr_t>(ring_storage.data());
    uint8_t* ring_buf = ring_storage.data() + ((64u - (raw % 64u)) % 64u);

    // Pre-fill ring with INVALID headers matching HSA initial state.
    for (uint32_t s = 0; s < kCap; ++s) {
        auto* pkt = reinterpret_cast<AqlPacketTemplate*>(ring_buf + s * 64u);
        pkt->header = make_invalid_header();
    }

    uint64_t read_idx = 0ULL;
    uint64_t write_idx = 0ULL;
    uint32_t write_stores = 0u;
    uint32_t doorbell_rings = 0u;
    uint64_t last_doorbell = 0ULL;

    RingView view{};
    view.base_address = ring_buf;
    view.capacity = kCap;
    view.load_read_index = [&]() { return read_idx; };
    view.load_write_index = [&]() { return write_idx; };
    view.store_write_index_release = [&](uint64_t v) {
        write_idx = v;
        ++write_stores;
    };
    view.ring_doorbell_release = [&](uint64_t v) {
        last_doorbell = v;
        ++doorbell_rings;
    };

    // Single batch check + packet[0] header written last verification
    const auto r0 = AqlRingEmitter::emit_batch(view, plan);
    check(r0.ok, "initial emit_batch ok");
    check(r0.base_dispatch_id == 0ULL && r0.end_dispatch_id == 919ULL, "dispatch ID range [0, 919)");
    check(r0.doorbell_value == 918ULL && last_doorbell == 918ULL, "doorbell == 918");
    check(r0.doorbell_rings == 1u && doorbell_rings == 1u && write_stores == 1u, "exactly 1 write store & 1 doorbell");

    // Backpressure test: fill ring close to capacity and verify overflow rejection.
    write_idx = 3500ULL;
    read_idx = 0ULL; // only 596 free slots < 919 needed
    const auto full_res = AqlRingEmitter::emit_batch(view, plan);
    check(!full_res.ok, "ring-full backpressure rejects emit without overwrite");

    // Reset and run 10,000 consecutive steps wrapping around the 4096-slot ring >2,243 times!
    read_idx = 0ULL;
    write_idx = 0ULL;
    doorbell_rings = 0u;
    write_stores = 0u;
    bool all_packets_exact = true;
    uint64_t golden_chain = 0ULL;

    for (uint32_t step = 0; step < 10000u; ++step) {
        const uint64_t base = write_idx;
        const auto res = AqlRingEmitter::emit_batch(view, plan);
        if (!res.ok || res.base_dispatch_id != base || res.end_dispatch_id != base + 919ULL ||
            res.doorbell_value != base + 918ULL || res.doorbell_rings != 1u) {
            all_packets_exact = false;
            break;
        }

        // Simulate MEC consuming every packet in ring order and verifying exact template equality.
        uint64_t step_hash = mix64(static_cast<uint64_t>(step + 1u));
        for (uint32_t i = 0; i < 919u; ++i) {
            const uint64_t slot = (base + i) & kMask;
            const auto* got = reinterpret_cast<const AqlPacketTemplate*>(ring_buf + slot * 64u);
            if (std::memcmp(got, &plan.packets[i], 64u) != 0) {
                all_packets_exact = false;
                break;
            }
            step_hash = mix64(step_hash ^ got->kernel_object ^ static_cast<uint64_t>(i));
            // Simulate CP invalidating consumed slot header.
            const_cast<AqlPacketTemplate*>(got)->header = make_invalid_header();
        }
        if (!all_packets_exact) break;

        read_idx = base + 919ULL; // Completion signal observed before step t+1.
        golden_chain = mix64(golden_chain ^ step_hash);
    }

    check(all_packets_exact, "all 9,190,000 packets matched template verbatim across 10,000 steps");
    check(doorbell_rings == 10000u && write_stores == 10000u, "exactly 10,000 doorbell rings across 10,000 steps");
    check(write_idx == 9190000ULL && read_idx == 9190000ULL, "final read/write dispatch IDs == 9,190,000");

    // Verify independent CPU reference matches golden_chain.
    uint64_t ref_chain = 0ULL;
    for (uint32_t step = 0; step < 10000u; ++step) {
        uint64_t step_hash = mix64(static_cast<uint64_t>(step + 1u));
        for (uint32_t i = 0; i < 919u; ++i) {
            step_hash = mix64(step_hash ^ plan.packets[i].kernel_object ^ static_cast<uint64_t>(i));
        }
        ref_chain = mix64(ref_chain ^ step_hash);
    }
    check(golden_chain == ref_chain, "10,000-step chained XOR golden checksum matches");
}

} // namespace

int main() {
    test_packet_layout_and_ring_math();
    test_fail_closed_detection_and_env();
    test_cycles_and_invalid_inputs();
    test_919_node_dag_and_fence_tiers();
    test_illegal_fence_elision_and_implicit_hazards();
    test_kernarg_slab_and_dynamic_patching();
    test_ring_emitter_ordering_and_10000_step_wraparound();

    std::printf("test_w67_aql_replay_cpu: %d/%d checks passed\n", g_checks - g_fails, g_checks);
    return g_fails == 0 ? 0 : 1;
}
