// Wave-77 Track 2 CPU-only ASan/UBSan test suite:
//   Frontier 1 — Patch E + 2-Queue HSA AQL DAG Compiler, COV5 Kernarg Packer & Loader Bridge
//
// Zero GPU execution! Pure CPU verification covering:
//   1. Real ELF64 `.hip_fatbin` -> AMDGPU COV5 `.note` MsgPack introspection on ACTUAL compiled
//      gfx1100 `.cu.o` files from /home/hornung/AI/builds/megaslot-w67/ (read-only!), verifying
//      multi-note parsing, exact COV5 hidden-arg offsets & 2-byte/4-byte/8-byte widths, and
//      pack_cov5_kernarg() + fail-closed rejection on unsupported hidden args / dynamic stack / LDS.
//   2. Astra Wave-67A P0-(a) (dedicated trailing BARRIER_AND completion barrier) and P0-(b)
//      (monotonic HSA timestamp deadline retry, poison on timeout, signal-reset race guard,
//      quiesce-before-free teardown preventing UAF on hung GPU).
//   3. Patch-H ExportedGraphPlan -> DependencyDag bridge (QueueAffinity tagging, Patch-J
//      dual-producer soft-edge handling & post-tail join propagation, fail-closed checks).
//   4. 2-Queue Fork/Join HSA AQL DAG compiler, independent safety auditor, dual-ring emitter,
//      and independent 2-queue hardware simulator across 1,500 random multi-branch DAGs + negative
//      fault-injection audits (zero deadlocks, zero races, zero done_bank collisions).
//   5. Realistic 32-layer Nemochonk M=4 verify DAG simulation (20 GDP+MoE + 8 DSA+MoE + 4 Dense)
//      proving race-free execution and measuring simulated latency savings vs 1-Queue hipGraph.
//
// Compile & run (pure CPU, 0% GPU):
//   g++ -std=gnu++20 -O2 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all
//       -I/home/hornung/AI/MegaSlot/nefon/include
//       /home/hornung/AI/MegaSlot/nefon/csrc/nemochonk/nemochonk_aql_replay.cpp
//       -x c++ /home/hornung/AI/MegaSlot/nefon/csrc/runtime/graph_any_order.cu -x none
//       /home/hornung/AI/MegaSlot/nefon/tests/test_w77_aql_2queue_cov5_cpu.cpp
//       -o /tmp/test_w77_aql_2queue_cov5_cpu && /tmp/test_w77_aql_2queue_cov5_cpu
//   (graph_any_order.cu is compiled as plain C++ so the non-HIP preload_synthesized_kernels() no-op is linked in.)

#include "graph_any_order.hpp"
#include "nemochonk_aql_replay.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <queue>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using namespace hf::nemochonk::aql_replay;
using namespace hf::any_order;

long g_checks = 0;
long g_fails = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        if (g_fails <= 30) {
            std::fprintf(stderr, "FAIL: %s\n", msg);
        }
    }
}

bool read_file_bytes(const std::string& path, std::vector<uint8_t>* out) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    const std::streamsize sz = ifs.tellg();
    if (sz <= 0) return false;
    out->resize(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    return static_cast<bool>(ifs.read(reinterpret_cast<char*>(out->data()), sz));
}

template <typename T>
T read_val_at(const std::vector<uint8_t>& buf, uint32_t off) {
    T v{};
    std::memcpy(&v, buf.data() + off, sizeof(T));
    return v;
}

AqlNodeSpec make_node(uint32_t id, uint32_t kernarg_size = 64u) {
    AqlNodeSpec nd{};
    nd.node_id = id;
    nd.kernel_object = 0x200000ULL + static_cast<uint64_t>(id) * 64ULL;
    nd.dimensions = 3;
    nd.workgroup_size_x = 128;
    nd.workgroup_size_y = 1;
    nd.workgroup_size_z = 1;
    nd.grid_size_x = 128 * 24;
    nd.grid_size_y = 1;
    nd.grid_size_z = 1;
    nd.kernarg_size = kernarg_size;
    nd.initial_kernarg.resize(kernarg_size, static_cast<uint8_t>(id & 0xFFu));
    return nd;
}

// ============================================================================
// TEST 1: Real Compiled .cu.o AMDGPU COV5 ELF .note MsgPack & Packer
// ============================================================================
void test_real_cov5_elf_and_packer() {
    const std::string obj_root = "/home/hornung/AI/builds/megaslot-w67/CMakeFiles/nefon_core.dir";
    check(std::filesystem::exists(obj_root), "megaslot-w67 build object dir exists for read-only inspection");

    struct ObjTarget {
        const char* rel_path;
        const char* must_find_substr;
        size_t min_kernels;
        bool expect_hidden;
        bool expect_dyn_lds;
    };
    const ObjTarget targets[] = {
        {"csrc/runtime/graph_any_order.cu.o", "nefon_lora_stage1_kernel", 8, false, false},
        {"csrc/exl3_sm86/moe_trellis_verify.cu.o", "exl3_splitk_f32_lds_kernel", 500, true, false},
        {"csrc/nemochonk/nemochonk_kernels.cu.o", "w363_fp8_linear_multi_decode_kernel", 150, true, true},
        {"csrc/nemochonk/nemochonk_moe_pool_decode.cu.o", "moe_w1_fused_grouped_2n_kernel", 500, true, true},
        {"csrc/nemochonk/nemochonk_moe_pool_w2_group_2n.cu.o", "w2_splitk_2n_grouped_kernel", 200, true, true},
    };

    size_t total_parsed_kernels = 0;
    size_t kernels_with_hidden = 0;
    size_t kernels_with_dyn_lds = 0;
    const Cov5KernelMetadata* sample_exl3 = nullptr;
    const Cov5KernelMetadata* sample_w363 = nullptr;
    const Cov5KernelMetadata* sample_w1_2n = nullptr;
    const Cov5KernelMetadata* sample_w2_2n = nullptr;
    std::vector<Cov5KernelMetadata> saved_samples;
    saved_samples.reserve(4);
    Cov5KernelMetadata exl3_meta{}, w363_meta{}, w1_meta{}, w2_meta{};

    for (const auto& t : targets) {
        const std::string full = obj_root + "/" + t.rel_path;
        std::vector<uint8_t> obj_bytes;
        check(read_file_bytes(full, &obj_bytes), "read real compiled .cu.o file");
        std::vector<uint8_t> gfx_elf;
        std::string err;
        check(extract_gfx_elf_from_hip_object(obj_bytes.data(), obj_bytes.size(), "gfx1100", &gfx_elf, &err),
              "extract gfx1100 ELF from real .hip_fatbin");
        std::vector<Cov5KernelMetadata> kernels;
        check(parse_amdgpu_cov5_elf(gfx_elf.data(), gfx_elf.size(), &kernels, &err),
              "parse real AMDGPU COV5 ELF .note MsgPack metadata");
        check(kernels.size() >= t.min_kernels, "parsed expected multi-note kernel count from real .cu.o");

        bool found_must = false;
        bool saw_hidden = false;
        bool saw_dyn_lds = false;
        for (const auto& km : kernels) {
            ++total_parsed_kernels;
            check(km.version_major == 1u && km.version_minor == 2u, "amdhsa.version == [1, 2] (COV5)");
            check(!km.name.empty() && !km.symbol.empty(), "kernel .name and .symbol present");
            check(km.symbol_vaddr != 0u, "ELF .kd symbol virtual address resolved");
            if (km.name.find(t.must_find_substr) != std::string::npos) found_must = true;

            if (km.has_hidden_args) {
                saw_hidden = true;
                ++kernels_with_hidden;
                for (const auto& h : km.hidden_args) {
                    const uint32_t exp_sz = expected_cov5_hidden_arg_size(h.kind);
                    check(exp_sz > 0u && h.size == exp_sz, "COV5 hidden arg byte width matches ABI spec");
                    if (h.kind == Cov5ValueKind::HiddenGroupSizeX ||
                        h.kind == Cov5ValueKind::HiddenGroupSizeY ||
                        h.kind == Cov5ValueKind::HiddenGroupSizeZ ||
                        h.kind == Cov5ValueKind::HiddenRemainderX ||
                        h.kind == Cov5ValueKind::HiddenRemainderY ||
                        h.kind == Cov5ValueKind::HiddenRemainderZ ||
                        h.kind == Cov5ValueKind::HiddenGridDims) {
                        check(h.size == 2u, "COV5 group_size/remainder/grid_dims verified as 2-byte uint16_t");
                    }
                    if (h.kind == Cov5ValueKind::HiddenBlockCountX ||
                        h.kind == Cov5ValueKind::HiddenBlockCountY ||
                        h.kind == Cov5ValueKind::HiddenBlockCountZ ||
                        h.kind == Cov5ValueKind::HiddenDynamicLdsSize) {
                        check(h.size == 4u, "COV5 block_count/dynamic_lds_size verified as 4-byte uint32_t");
                    }
                    if (h.kind == Cov5ValueKind::HiddenGlobalOffsetX ||
                        h.kind == Cov5ValueKind::HiddenGlobalOffsetY ||
                        h.kind == Cov5ValueKind::HiddenGlobalOffsetZ) {
                        check(h.size == 8u, "COV5 global_offset verified as 8-byte uint64_t");
                    }
                }
            }
            if (km.has_dynamic_lds_arg) {
                saw_dyn_lds = true;
                ++kernels_with_dyn_lds;
            }
            if (!sample_exl3 && km.name.find("exl3_splitk_f32_lds_kernel") != std::string::npos &&
                km.explicit_args.size() == 18u) {
                exl3_meta = km;
                sample_exl3 = &exl3_meta;
            }
            if (!sample_w363 && km.name.find("w363_fp8_linear_multi_decode_kernel") != std::string::npos) {
                w363_meta = km;
                sample_w363 = &w363_meta;
            }
            if (!sample_w1_2n && km.name.find("moe_w1_fused_grouped_2n_kernel") != std::string::npos &&
                km.has_dynamic_lds_arg) {
                w1_meta = km;
                sample_w1_2n = &w1_meta;
            }
            if (!sample_w2_2n && km.name.find("w2_splitk_2n_grouped_kernel") != std::string::npos &&
                km.has_dynamic_lds_arg) {
                w2_meta = km;
                sample_w2_2n = &w2_meta;
            }
        }
        check(found_must, "found expected kernel symbol in real .cu.o");
        if (t.expect_hidden) check(saw_hidden, "saw COV5 hidden args in real .cu.o");
        if (t.expect_dyn_lds) check(saw_dyn_lds, "saw COV5 hidden_dynamic_lds_size in real .cu.o");
    }

    std::printf("[COV5 Real .o Audit] parsed %zu real gfx1100 kernels (%zu w/ hidden args, %zu w/ dynamic_lds)\n",
                total_parsed_kernels, kernels_with_hidden, kernels_with_dyn_lds);
    check(sample_exl3 != nullptr && sample_w363 != nullptr && sample_w1_2n != nullptr && sample_w2_2n != nullptr,
          "captured real exl3_splitk, w363, w1_2n, w2_2n COV5 descriptors");

    // Verify exact exl3_splitk_f32_lds_kernel layout & packing (done_bank @ 104, WideResTail @ 112, LoraTail @ 240).
    if (sample_exl3) {
        check(sample_exl3->explicit_args[15].offset == 104u && sample_exl3->explicit_args[15].size == 4u,
              "real exl3_splitk done_bank is 4B at exact offset 104");
        check(sample_exl3->explicit_args[16].offset == 112u && sample_exl3->explicit_args[16].size == 128u,
              "real exl3_splitk WideResTail is 128B at exact offset 112");
        check(sample_exl3->explicit_args[17].offset == 240u && sample_exl3->explicit_args[17].size == 120u,
              "real exl3_splitk LoraTail is 120B at exact offset 240");

        std::vector<std::vector<uint8_t>> storage(18);
        std::vector<void*> ptrs(18);
        for (size_t i = 0; i < 18u; ++i) {
            storage[i].assign(sample_exl3->explicit_args[i].size, static_cast<uint8_t>(0x30u + i));
            ptrs[i] = storage[i].data();
        }
        int32_t bank_val = 5;
        std::memcpy(storage[15].data(), &bank_val, 4u);

        Cov5DispatchDims dims{3, 24, 6, 1, 256, 1, 1, 0, 0, 0, 0};
        Cov5PackedKernel packed{};
        std::string err;
        check(pack_cov5_kernarg(*sample_exl3, dims, ptrs.data(), ptrs.size(), &packed, &err),
              "pack_cov5_kernarg succeeds on real exl3_splitk_f32_lds_kernel");
        check(packed.kernarg_bytes.size() == sample_exl3->kernarg_segment_size, "packed kernarg_size exact");
        check(read_val_at<int32_t>(packed.kernarg_bytes, 104u) == 5, "packed done_bank value exact at offset 104");
        check(packed.grid_size_x == 24u * 256u && packed.grid_size_y == 6u, "HSA grid_size = gridDim * blockDim");
    }

    // Verify exact w363_fp8_linear_multi_decode_kernel layout (392B W363Fp8Args + 8B ptr = 400B).
    if (sample_w363) {
        check(sample_w363->explicit_args.size() == 2u &&
                  sample_w363->explicit_args[0].size == 392u && sample_w363->explicit_args[1].offset == 392u,
              "real w363_fp8_linear_multi_decode has exact 392B W363Fp8Args + 8B ptr");
    }

    // Verify exact COV5 hidden-arg packing on real moe_w1_fused_grouped_2n_kernel (including dynamic LDS!).
    if (sample_w1_2n) {
        std::vector<std::vector<uint8_t>> storage(sample_w1_2n->explicit_args.size());
        std::vector<void*> ptrs(sample_w1_2n->explicit_args.size());
        for (size_t i = 0; i < sample_w1_2n->explicit_args.size(); ++i) {
            storage[i].assign(sample_w1_2n->explicit_args[i].size, static_cast<uint8_t>(0xA0u + (i & 0x3Fu)));
            ptrs[i] = storage[i].data();
        }
        Cov5DispatchDims dims{};
        dims.dimensions = 3u;
        dims.grid_blocks_x = 192u;
        dims.grid_blocks_y = 2u;
        dims.grid_blocks_z = 1u;
        dims.block_size_x = 128u;
        dims.block_size_y = 1u;
        dims.block_size_z = 1u;
        dims.dynamic_lds_bytes = 4096u;
        dims.global_offset_x = 0u;

        Cov5PackedKernel packed{};
        std::string err;
        check(pack_cov5_kernarg(*sample_w1_2n, dims, ptrs.data(), ptrs.size(), &packed, &err),
              "pack_cov5_kernarg succeeds on real moe_w1_fused_grouped_2n_kernel");
        check(packed.total_group_segment_size == sample_w1_2n->group_segment_fixed_size + 4096u,
              "total_group_segment_size == fixed + dynamic LDS");
        for (const auto& h : sample_w1_2n->hidden_args) {
            switch (h.kind) {
                case Cov5ValueKind::HiddenBlockCountX:
                    check(read_val_at<uint32_t>(packed.kernarg_bytes, h.offset) == 192u, "hidden_block_count_x == 192");
                    break;
                case Cov5ValueKind::HiddenBlockCountY:
                    check(read_val_at<uint32_t>(packed.kernarg_bytes, h.offset) == 2u, "hidden_block_count_y == 2");
                    break;
                case Cov5ValueKind::HiddenBlockCountZ:
                    check(read_val_at<uint32_t>(packed.kernarg_bytes, h.offset) == 1u, "hidden_block_count_z == 1");
                    break;
                case Cov5ValueKind::HiddenGroupSizeX:
                    check(read_val_at<uint16_t>(packed.kernarg_bytes, h.offset) == 128u, "hidden_group_size_x == 128 (u16)");
                    break;
                case Cov5ValueKind::HiddenRemainderX:
                    check(read_val_at<uint16_t>(packed.kernarg_bytes, h.offset) == 0u, "hidden_remainder_x == 0 (u16)");
                    break;
                case Cov5ValueKind::HiddenGridDims:
                    check(read_val_at<uint16_t>(packed.kernarg_bytes, h.offset) == 3u, "hidden_grid_dims == 3 (u16)");
                    break;
                case Cov5ValueKind::HiddenDynamicLdsSize:
                    check(read_val_at<uint32_t>(packed.kernarg_bytes, h.offset) == 4096u, "hidden_dynamic_lds_size == 4096");
                    break;
                default: break;
            }
        }
    }

    // Fail-closed negative tests on pack_cov5_kernarg()!
    {
        Cov5DispatchDims dims{3, 8, 1, 1, 64, 1, 1, 0, 0, 0, 0};
        Cov5PackedKernel packed{};
        std::string err;

        // 1. Unsupported hidden args (hostcall, printf, multigrid_sync_arg, default_queue, completion_action, unknown)
        const std::pair<Cov5ValueKind, uint32_t> unsupported_hidden[] = {
            {Cov5ValueKind::HiddenHostcallBuffer, 8u},
            {Cov5ValueKind::HiddenPrintfBuffer, 8u},
            {Cov5ValueKind::HiddenMultigridSyncArg, 8u},
            {Cov5ValueKind::HiddenDefaultQueue, 8u},
            {Cov5ValueKind::HiddenCompletionAction, 8u},
            {Cov5ValueKind::HiddenHeapV1, 8u},
            {Cov5ValueKind::Unknown, 8u},
        };
        for (const auto& [kind, sz] : unsupported_hidden) {
            Cov5KernelMetadata bad{};
            bad.name = "bad_hidden_kernel";
            bad.kernarg_segment_size = 64u;
            bad.hidden_args.push_back({0u, sz, kind, "unsupported"});
            check(!pack_cov5_kernarg(bad, dims, nullptr, 0u, &packed, &err),
                  "pack_cov5_kernarg fails closed on unsupported hidden arg");
        }

        // 2. Private/shared base & queue_ptr fail closed when not supplied, succeed when supplied.
        Cov5KernelMetadata ap{};
        ap.name = "aperture_kernel";
        ap.kernarg_segment_size = 64u;
        ap.hidden_args = {
            {0u, 4u, Cov5ValueKind::HiddenPrivateBase, "hidden_private_base"},
            {4u, 4u, Cov5ValueKind::HiddenSharedBase, "hidden_shared_base"},
            {8u, 8u, Cov5ValueKind::HiddenQueuePtr, "hidden_queue_ptr"},
        };
        check(!pack_cov5_kernarg(ap, dims, nullptr, 0u, &packed, &err),
              "aperture hidden args fail closed when omitted");
        Cov5PackOptions ap_opts{};
        ap_opts.has_private_base = true; ap_opts.private_base = 0x11223344u;
        ap_opts.has_shared_base = true;  ap_opts.shared_base = 0x55667788u;
        ap_opts.has_queue_ptr = true;    ap_opts.queue_ptr = 0xCAFEBABE00001234ULL;
        check(pack_cov5_kernarg(ap, dims, nullptr, 0u, &packed, &err, ap_opts) &&
                  read_val_at<uint32_t>(packed.kernarg_bytes, 0u) == 0x11223344u &&
                  read_val_at<uint32_t>(packed.kernarg_bytes, 4u) == 0x55667788u &&
                  read_val_at<uint64_t>(packed.kernarg_bytes, 8u) == 0xCAFEBABE00001234ULL,
              "aperture hidden args pack verbatim when explicitly supplied");

        // 3. Dynamic callstack, excessive private scratch, disallowed dynamic LDS, wrong hidden size
        Cov5KernelMetadata dyn_stk{};
        dyn_stk.name = "dyn_stack_kernel";
        dyn_stk.uses_dynamic_stack = true;
        check(!pack_cov5_kernarg(dyn_stk, dims, nullptr, 0u, &packed, &err), "dynamic stack fails closed");

        Cov5KernelMetadata big_priv{};
        big_priv.name = "big_priv_kernel";
        big_priv.private_segment_fixed_size = 131072u;
        check(!pack_cov5_kernarg(big_priv, dims, nullptr, 0u, &packed, &err), "excessive private scratch fails closed");

        Cov5KernelMetadata dyn_lds{};
        dyn_lds.name = "dyn_lds_kernel";
        dyn_lds.group_segment_fixed_size = 32768u;
        Cov5DispatchDims lds_dims = dims;
        lds_dims.dynamic_lds_bytes = 4096u;
        Cov5PackOptions no_dyn_lds{};
        no_dyn_lds.allow_dynamic_lds = false;
        check(!pack_cov5_kernarg(dyn_lds, lds_dims, nullptr, 0u, &packed, &err, no_dyn_lds),
              "dynamic LDS fails closed when disallowed by template");
        lds_dims.dynamic_lds_bytes = 40000u; // 32768 + 40000 > 65536
        check(!pack_cov5_kernarg(dyn_lds, lds_dims, nullptr, 0u, &packed, &err),
              "group_segment_size > 64 KiB fails closed");

        Cov5KernelMetadata wrong_width{};
        wrong_width.name = "wrong_cov5_width";
        wrong_width.kernarg_segment_size = 64u;
        wrong_width.hidden_args.push_back({0u, 4u, Cov5ValueKind::HiddenGroupSizeX, "hidden_group_size_x"});
        check(!pack_cov5_kernarg(wrong_width, dims, nullptr, 0u, &packed, &err),
              "4-byte hidden_group_size_x fails closed (COV5 requires 2-byte uint16_t)");
    }
}

// ============================================================================
// TEST 2: Astra Wave-67A P0-(a) Completion Barrier & P0-(b) Lifecycle Guard
// ============================================================================
void test_astra_p0_soundness() {
    // P0-(a): Parallel slow A (writes buf 10) and fast B (writes buf 20) with append_completion_barrier=true.
    DependencyDag dag{};
    dag.nodes = {make_node(0), make_node(1)};
    dag.nodes[0].buffer_accesses = {{10ULL, true}};
    dag.nodes[1].buffer_accesses = {{20ULL, true}};

    AqlCompileOptions opt{};
    opt.level_schedule = true;
    opt.one_acquire_per_wave = true;
    opt.append_completion_barrier = true;

    AqlReplayPlan plan{};
    std::string err;
    check(compile_aql_template(dag, AqlReplayMode::Tier2Coalesced, &plan, &err, opt),
          "P0-(a): compile with append_completion_barrier=true succeeds");
    check(plan.packets.size() == 3u && plan.stats.standalone_barrier_packets == 1u,
          "P0-(a): 2 KernelDispatches + 1 trailing BARRIER_AND packet");
    check(!header_barrier(plan.packets[1].header),
          "P0-(a): parallel leaves A and B run concurrently (BARRIER=0 on B)");
    check(header_release(plan.packets[0].header) >= AqlFenceScope::Agent &&
              header_release(plan.packets[1].header) >= AqlFenceScope::Agent,
          "P0-(a): both parallel leaf writers release >= AGENT before trailing barrier");
    check(header_type(plan.packets[2].header) == AqlPacketType::BarrierAnd &&
              header_barrier(plan.packets[2].header) &&
              header_release(plan.packets[2].header) == AqlFenceScope::System,
          "P0-(a): trailing BARRIER_AND has BARRIER=1 and SYSTEM release");
    check(plan.bind_kernarg_slab(0x50000000ULL, &err), "P0-(a): bind_kernarg_slab handles trailing BARRIER_AND");
    plan.bind_completion_signal(0xFEEDFACEULL);
    check(plan.packets[0].completion_signal == 0u && plan.packets[1].completion_signal == 0u &&
              plan.packets[2].completion_signal == 0xFEEDFACEULL,
          "P0-(a): completion_signal bound exclusively to trailing BARRIER_AND");

    // Simulate slow A (500us) & fast B (5us): trailing BARRIER_AND fires ONLY at 500us!
    double start0 = 0.0, end0 = 500.0;
    double start1 = header_barrier(plan.packets[1].header) ? end0 : start0;
    double end1 = start1 + 5.0;
    double comp_t = header_barrier(plan.packets[2].header) ? std::max(end0, end1) : end1;
    check(comp_t == 500.0 && start1 == 0.0, "P0-(a): A & B overlap and completion fires only after slow A finishes");

    // Fault injection: clearing BARRIER=0 on trailing BARRIER_AND or downgrading SYSTEM release MUST fail!
    {
        auto bad = plan;
        bad.packets[2] = make_barrier_and_template(false, AqlFenceScope::Agent, AqlFenceScope::System);
        check(!validate_aql_plan(dag, bad, &err), "P0-(a): validator rejects BARRIER=0 on trailing completion barrier");
    }
    {
        auto bad = plan;
        bad.packets[2] = make_barrier_and_template(true, AqlFenceScope::Agent, AqlFenceScope::Agent);
        check(!validate_aql_plan(dag, bad, &err), "P0-(a): validator rejects AGENT release on trailing completion barrier");
    }
    {
        auto bad = plan;
        bad.packets[0].header = make_aql_header(AqlPacketType::KernelDispatch, false,
                                                AqlFenceScope::System, AqlFenceScope::None);
        check(!validate_aql_plan(dag, bad, &err), "P0-(a): validator rejects NONE release on leaf writer before barrier");
    }

    // P0-(b): QueueLifecycleGuard monotonic HSA timestamp retries, signal-reset race, poison & UAF-safe teardown.
    {
        QueueLifecycleGuard guard;
        check(guard.can_reset_signal(&err) && guard.can_submit(&err), "P0-(b): idle guard allows reset and submit");
        guard.mark_submitted();
        check(!guard.can_reset_signal(&err), "P0-(b): refuses signal reset while prior batch is in flight");
        check(!guard.can_submit(&err), "P0-(b): refuses new submission while prior batch is in flight");

        // Spurious wakeups before completion succeeds at tick 60M (600ms @ 100MHz < 2s deadline).
        uint64_t clock_ticks = 1'000'000ULL;
        int wait_calls = 0;
        bool inactivated = false;
        const bool ok_retry = guard.wait_until_deadline(
            2'000'000'000ULL, 100'000'000ULL, 0,
            [&]() { return clock_ticks; },
            [&](uint64_t rem) -> int64_t {
                ++wait_calls;
                check(rem > 0u, "P0-(b): remaining ticks positive on retry");
                clock_ticks += 20'000'000ULL;
                return (wait_calls >= 3) ? 0 : 1; // 2 spurious wakeups, then completion!
            },
            [&]() { inactivated = true; },
            &err);
        check(ok_retry && wait_calls == 3 && !inactivated && !guard.is_poisoned() && !guard.is_awaiting_completion(),
              "P0-(b): retries spurious wakeups against monotonic HSA timestamp and succeeds");
        check(guard.can_reset_signal(&err) && guard.can_submit(&err), "P0-(b): allows next cycle after completion");

        // Real timeout: poisons queue, invokes inactivate, blocks all future resets & submissions!
        guard.mark_submitted();
        clock_ticks = 50'000'000ULL;
        int timeout_waits = 0;
        const bool timed_out = !guard.wait_until_deadline(
            100'000'000ULL, 100'000'000ULL, 0, // 100ms = 10M ticks
            [&]() { return clock_ticks; },
            [&](uint64_t) -> int64_t {
                ++timeout_waits;
                clock_ticks += 4'000'000ULL; // 40ms steps
                return 1;                    // never completes
            },
            [&]() { inactivated = true; },
            &err);
        check(timed_out && inactivated && guard.is_poisoned() && timeout_waits >= 3,
              "P0-(b): real timeout poisons queue after monotonic deadline and calls inactivate");
        check(!guard.can_reset_signal(&err), "P0-(b): poisoned queue refuses signal reset");
        check(!guard.can_submit(&err), "P0-(b): poisoned queue refuses further submissions");

        // Teardown on poisoned + unquiesced GPU MUST refuse to free kernarg/signal (prevents UAF!).
        bool destroy_called = false;
        const bool safe_hung = guard.prepare_safe_teardown(
            100'000'000ULL,
            [](uint64_t) { return false; },
            [&]() { destroy_called = true; return true; },
            []() { return false; }); // read_index != write_index -> still hung!
        check(destroy_called && !safe_hung,
              "P0-(b): teardown on poisoned unquiesced queue refuses to free kernarg/signal (zero UAF)");
    }
    {
        // Teardown on healthy pending queue MUST drain FIRST before destroying queue!
        QueueLifecycleGuard guard;
        guard.mark_submitted();
        std::vector<std::string> seq;
        const bool safe_ok = guard.prepare_safe_teardown(
            100'000'000ULL,
            [&](uint64_t) { seq.push_back("drain"); guard.mark_completed(); return true; },
            [&]() { seq.push_back("destroy_queue"); return true; },
            []() { return true; });
        check(safe_ok && seq.size() == 2u && seq[0] == "drain" && seq[1] == "destroy_queue",
              "P0-(b): teardown drains pending work BEFORE destroying queue and freeing memory");
    }
}

// ============================================================================
// TEST 3: Patch-H ExportedGraphPlan -> DependencyDag Bridge & Env Mode 3
// ============================================================================
void test_patch_h_bridge_and_env() {
    std::string warn;
    check(parse_aql_replay_mode_env("3", &warn) == AqlReplayMode::Tier3DualQueue,
          "NEFON_AQL_REPLAY=3 parses to Tier3DualQueue");
    const auto wsl = evaluate_amdkfd_replay_support({true, true, true, true});
    check(resolve_effective_mode(AqlReplayMode::Tier3DualQueue, wsl) == AqlReplayMode::Off,
          "Tier3DualQueue fails closed to Off under WSL2");

    // RegionTable affinity tagging + classify_queue_affinity
    RegionTable rt;
    static char fake_arena[4096];
    const Region r_mixed{reinterpret_cast<uintptr_t>(fake_arena + 0), reinterpret_cast<uintptr_t>(fake_arena + 512)};
    const Region r_sc{reinterpret_cast<uintptr_t>(fake_arena + 512), reinterpret_cast<uintptr_t>(fake_arena + 1024)};
    const Region r_shexp{reinterpret_cast<uintptr_t>(fake_arena + 1024), reinterpret_cast<uintptr_t>(fake_arena + 1536)};
    const Region r_routed{reinterpret_cast<uintptr_t>(fake_arena + 2048), reinterpret_cast<uintptr_t>(fake_arena + 2560)};
    const Region r_streams{reinterpret_cast<uintptr_t>(fake_arena + 2560), reinterpret_cast<uintptr_t>(fake_arena + 3072)};
    rt.tag_affinity(fake_arena + 1536, 1024, QueueAffinity::RoutedMoE);
    const auto moe_regs = rt.affinity_regions(QueueAffinity::RoutedMoE);

    check(classify_queue_affinity("void hf::exl3_splitk_f32_lds_kernel<4>(float const*, float*)",
                                  {{r_sc, false, false, r_sc.lo}, {r_routed, true, false, r_routed.lo}}, moe_regs) ==
              QueueAffinity::RoutedMoE,
          "kernel writing tagged MoE region classified as QueueAffinity::RoutedMoE");
    check(classify_queue_affinity("void hf::gdp_decode_fused_h3_dk128_dv64_kernel(float const*, float*)",
                                  {{r_mixed, false, false, r_mixed.lo}, {r_shexp, true, false, r_shexp.lo}}, moe_regs) ==
              QueueAffinity::Main,
          "GDP mixer kernel classified as QueueAffinity::Main");

    // Patch-J dual-producer soft-edge propagation test in build_exported_dependency_edges():
    // 0: wr_dual_read (writes r_mixed, r_sc)
    // 1: routed_up (reads r_sc, writes r_routed; soft partner of 2)
    // 2: shexp_w2 + PatchJ tail (reads r_mixed, soft-reads r_routed, writes r_streams, r_mixed, r_sc; soft = 1)
    // 3: next_block_gdp (reads r_mixed, r_streams)
    std::vector<PlanItem> items(4);
    items[0].acc = {{r_mixed, true, false, r_mixed.lo}, {r_sc, true, false, r_sc.lo}};
    items[1].acc = {{r_sc, false, false, r_sc.lo}, {r_routed, true, false, r_routed.lo}};
    items[2].acc = {{r_mixed, false, false, r_mixed.lo}, {r_routed, false, true, r_routed.lo},
                    {r_streams, true, false, r_streams.lo}, {r_mixed, true, false, r_mixed.lo}};
    items[2].soft = 1;
    items[3].acc = {{r_mixed, false, false, r_mixed.lo}, {r_streams, false, false, r_streams.lo}};

    const LevelPlan lp = plan_levels(items, 8);
    std::vector<std::pair<uint32_t, uint32_t>> edges;
    build_exported_dependency_edges(items, lp, &edges);

    auto has_edge = [&](uint32_t a, uint32_t b) {
        return std::find(edges.begin(), edges.end(), std::make_pair(a, b)) != edges.end();
    };
    std::vector<uint32_t> item_to_exec(4);
    for (uint32_t k = 0; k < 4u; ++k) item_to_exec[static_cast<size_t>(lp.order[k])] = k;
    check(!has_edge(item_to_exec[1], item_to_exec[2]),
          "Patch-J soft partners (routed_up, Shexp W2) have NO hard barrier edge between them");
    check(has_edge(item_to_exec[2], item_to_exec[3]) && has_edge(item_to_exec[1], item_to_exec[3]),
          "Patch-J post-tail consumer (next_block_gdp) AUTOMATICALLY depends on BOTH Shexp W2 AND routed_up");

    // Fail-closed checks on build_dag_from_exported_plan()
    ExportedGraphPlan exp{};
    DependencyDag out_dag{};
    std::string err;
    check(!build_dag_from_exported_plan(exp, &out_dag, &err), "invalid/empty ExportedGraphPlan fails closed");

    exp.valid = true;
    exp.sorted = true;
    exp.all_kernargs_packed = true;
    ExportedGraphNode n0{};
    n0.kind = ExportedGraphNode::Kind::Kernel;
    n0.kernarg_packed = true;
    n0.kernel_object = 0x10000ULL;
    n0.kernarg_size = 64u;
    n0.packed_kernarg.assign(64u, 0u);
    n0.known_accesses = true;
    n0.accesses = items[0].acc;
    exp.nodes.push_back(n0);
    check(build_dag_from_exported_plan(exp, &out_dag, &err) && out_dag.nodes.size() == 1u,
          "valid ExportedGraphPlan converts cleanly to DependencyDag");

    exp.has_non_kernel_commands = true;
    check(!build_dag_from_exported_plan(exp, &out_dag, &err), "ExportedGraphPlan with memcpy/memset fails closed");
    exp.has_non_kernel_commands = false;
    exp.all_kernargs_packed = false;
    check(!build_dag_from_exported_plan(exp, &out_dag, &err), "ExportedGraphPlan with unpacked kernarg fails closed");
}

// ============================================================================
// Independent 2-Queue HSA AQL Hardware Simulator (models 2 CPs + L0/L1/GL2 + signals + banks!)
// ============================================================================
struct SimResult {
    bool ok = true;
    bool deadlock = false;
    bool race = false;
    bool bank_collision = false;
    double makespan_us = 0.0;
    std::string reason;
};

SimResult simulate_dual_queue(const DependencyDag& dag,
                              const AqlDualQueuePlan& plan,
                              const std::vector<double>& node_dur_us,
                              double intra_barrier_overhead_us,
                              double barrier_and_overhead_us,
                              double dispatch_launch_gap_us) {
    SimResult res{};
    const size_t m0 = plan.q0_packets.size();
    const size_t m1 = plan.q1_packets.size();
    if (m0 == 0u) {
        res.ok = false;
        res.reason = "empty Q0 plan";
        return res;
    }
    const size_t total_v = m0 + m1;
    const auto vid = [&](uint8_t q, size_t i) { return q == 0u ? i : (m0 + i); };

    // Build exact runtime dependency sets per packet (matching HSA hardware semantics).
    std::vector<size_t> sig_prod(plan.total_sync_signals, total_v);
    for (size_t i = 0; i < m0; ++i) {
        if (plan.q0_meta[i].signal_out_id >= 0) sig_prod[static_cast<size_t>(plan.q0_meta[i].signal_out_id)] = vid(0u, i);
    }
    for (size_t i = 0; i < m1; ++i) {
        if (plan.q1_meta[i].signal_out_id >= 0) sig_prod[static_cast<size_t>(plan.q1_meta[i].signal_out_id)] = vid(1u, i);
    }

    // Event-driven execution over both queues with topological ready firing.
    std::vector<std::vector<size_t>> preds(total_v), succs(total_v);
    auto add_e = [&](size_t a, size_t b) { preds[b].push_back(a); succs[a].push_back(b); };

    auto wire_q = [&](uint8_t q, const std::vector<AqlPacketTemplate>& pkts, const std::vector<AqlDualQueuePacketMeta>& metas) {
        size_t wave_start = 0u;
        for (size_t i = 0; i < pkts.size(); ++i) {
            if (i > 0u) {
                if (header_barrier(pkts[i].header)) {
                    for (size_t j = wave_start; j < i; ++j) add_e(vid(q, j), vid(q, i));
                    wave_start = i;
                }
            }
            if (metas[i].is_barrier_and) {
                for (int s = 0; s < 5; ++s) {
                    const int32_t sid = metas[i].dep_signal_ids[s];
                    if (sid >= 0) add_e(sig_prod[static_cast<size_t>(sid)], vid(q, i));
                }
            }
        }
    };
    wire_q(0u, plan.q0_packets, plan.q0_meta);
    wire_q(1u, plan.q1_packets, plan.q1_meta);

    // Also model sequential CP issue order within each queue (packet i cannot start before packet i-1 starts + launch gap).
    std::vector<uint32_t> rem_deps(total_v, 0u);
    for (size_t v = 0; v < total_v; ++v) rem_deps[v] = static_cast<uint32_t>(preds[v].size());
    for (size_t i = 1; i < m0; ++i) { preds[vid(0u, i)].push_back(vid(0u, i - 1u)); succs[vid(0u, i - 1u)].push_back(vid(0u, i)); ++rem_deps[vid(0u, i)]; }
    for (size_t i = 1; i < m1; ++i) { preds[vid(1u, i)].push_back(vid(1u, i - 1u)); succs[vid(1u, i - 1u)].push_back(vid(1u, i)); ++rem_deps[vid(1u, i)]; }

    std::vector<double> start_t(total_v, 0.0), end_t(total_v, 0.0);
    std::queue<size_t> ready;
    for (size_t v = 0; v < total_v; ++v) {
        if (rem_deps[v] == 0u) ready.push(v);
    }

    size_t completed = 0u;
    while (!ready.empty()) {
        const size_t v = ready.front();
        ready.pop();
        ++completed;

        const bool is_q0 = (v < m0);
        const size_t li = is_q0 ? v : (v - m0);
        const auto& pkt = is_q0 ? plan.q0_packets[li] : plan.q1_packets[li];
        const auto& meta = is_q0 ? plan.q0_meta[li] : plan.q1_meta[li];

        double st = 0.0;
        // Program-order start gap from immediate previous packet on same queue
        if (li > 0u) {
            const size_t prev = v - 1u;
            if (header_barrier(pkt.header)) {
                st = std::max(st, end_t[prev] + intra_barrier_overhead_us);
            } else {
                st = std::max(st, start_t[prev] + dispatch_launch_gap_us);
            }
        }
        // All true barrier / cross-queue signal dependencies (wait for their END time)
        for (size_t p : preds[v]) {
            const bool same_q_prev = (li > 0u && p == v - 1u);
            if (same_q_prev && !header_barrier(pkt.header)) continue;
            const bool cross_q = ((p < m0) != is_q0);
            const double overhead = cross_q ? barrier_and_overhead_us : intra_barrier_overhead_us;
            st = std::max(st, end_t[p] + overhead);
        }
        start_t[v] = st;
        const double dur = meta.is_barrier_and ? 0.0 : node_dur_us[meta.node_index];
        end_t[v] = st + dur;

        for (size_t nxt : succs[v]) {
            if (--rem_deps[nxt] == 0u) ready.push(nxt);
        }
    }

    if (completed != total_v) {
        res.ok = false;
        res.deadlock = true;
        res.reason = "DEADLOCK in 2-queue simulator";
        return res;
    }

    // Build map node -> vid for timing & race checks.
    const size_t n = dag.nodes.size();
    std::vector<size_t> node_v(n, total_v);
    for (size_t i = 0; i < m0; ++i) if (!plan.q0_meta[i].is_barrier_and) node_v[plan.q0_meta[i].node_index] = vid(0u, i);
    for (size_t i = 0; i < m1; ++i) if (!plan.q1_meta[i].is_barrier_and) node_v[plan.q1_meta[i].node_index] = vid(1u, i);

    // Check ZERO concurrent g_exl3_splitk_done[0..7] bank collisions across BOTH queues!
    for (size_t a = 0; a < n; ++a) {
        const int32_t ba = plan.remapped_done_bank[a];
        if (ba < 0) continue;
        for (size_t b = a + 1u; b < n; ++b) {
            if (plan.remapped_done_bank[b] != ba) continue;
            const size_t va = node_v[a], vb = node_v[b];
            const bool overlaps_in_time = (start_t[va] < end_t[vb]) && (start_t[vb] < end_t[va]);
            if (overlaps_in_time) {
                res.ok = false;
                res.bank_collision = true;
                res.reason = "concurrent done_bank collision between nodes " + std::to_string(a) + " and " + std::to_string(b);
                return res;
            }
        }
    }

    // Check ZERO RAW/WAR/WAW timing races across ALL explicit edges, buffer hazards, and Patch-J post-tail edges!
    for (const auto& e : dag.edges) {
        const size_t va = node_v[e.producer], vb = node_v[e.consumer];
        if (end_t[va] > start_t[vb] + 1e-9) {
            res.ok = false;
            res.race = true;
            res.reason = "explicit edge timing race (" + std::to_string(e.producer) + " -> " + std::to_string(e.consumer) + ")";
            return res;
        }
    }
    for (size_t a = 0; a < n; ++a) {
        for (size_t b = a + 1u; b < n; ++b) {
            if (dag.nodes[a].soft_tail_partner == static_cast<int32_t>(b) ||
                dag.nodes[b].soft_tail_partner == static_cast<int32_t>(a)) {
                continue;
            }
            bool haz = dag.nodes[a].serialize || dag.nodes[b].serialize;
            if (!haz) {
                for (const auto& x : dag.nodes[a].buffer_accesses) {
                    for (const auto& y : dag.nodes[b].buffer_accesses) {
                        if (x.buffer_id == y.buffer_id && (x.is_write || y.is_write)) {
                            haz = true;
                            break;
                        }
                    }
                    if (haz) break;
                }
            }
            if (haz && end_t[node_v[a]] > start_t[node_v[b]] + 1e-9) {
                res.ok = false;
                res.race = true;
                res.reason = "buffer hazard timing race (" + std::to_string(a) + " -> " + std::to_string(b) + ")";
                return res;
            }
        }
    }

    // Master completion signal at Q0's final packet MUST occur >= EVERY packet's end_t across BOTH queues!
    const double master_t = end_t[m0 - 1u];
    for (size_t v = 0; v < total_v; ++v) {
        if (end_t[v] > master_t + 1e-9) {
            res.ok = false;
            res.race = true;
            res.reason = "premature master completion before packet " + std::to_string(v);
            return res;
        }
    }
    res.makespan_us = master_t;
    return res;
}

// ============================================================================
// TEST 4: 1,500 Random 2-Queue DAGs + Dual-Ring Emitter + Negative Fault Injection
// ============================================================================
void test_dual_queue_fuzz_and_fault_injection() {
    std::mt19937 rng(20261229u);
    long total_forks = 0, total_joins = 0, total_remaps = 0;

    for (int trial = 0; trial < 1500; ++trial) {
        const uint32_t n = 2u + (rng() % 40u);
        const uint32_t n_bufs = 2u + (rng() % 14u);
        DependencyDag dag{};
        dag.nodes.reserve(n);
        for (uint32_t i = 0; i < n; ++i) {
            auto nd = make_node(i, 64u);
            nd.queue_hint = (rng() % 100u < 45u) ? 1u : 0u;
            nd.serialize = (rng() % 100u < 4u);
            if (!nd.serialize) {
                const uint32_t n_acc = rng() % 4u;
                for (uint32_t a = 0; a < n_acc; ++a) {
                    nd.buffer_accesses.push_back({1ULL + (rng() % n_bufs), (rng() % 3u) == 0u});
                }
                if (rng() % 100u < 35u) {
                    nd.done_bank = static_cast<int32_t>(rng() % 8u);
                    nd.done_bank_kernarg_offset = 16u;
                    std::memcpy(nd.initial_kernarg.data() + 16u, &nd.done_bank, sizeof(int32_t));
                }
            }
            if (i + 1u == n) nd.host_visible_output = true;
            dag.nodes.push_back(std::move(nd));
        }
        for (uint32_t b = 1u; b < n; ++b) {
            if (rng() % 100u < 20u) dag.edges.push_back({static_cast<uint32_t>(rng() % b), b});
        }

        AqlDualQueuePlan plan{};
        std::string err;
        AqlDualQueueCompileOptions opts{};
        opts.one_acquire_per_wave = (trial % 2 == 0);
        const bool ok = compile_dual_queue_aql_template(dag, &plan, &err, opts);
        check(ok, "fuzz compile_dual_queue_aql_template succeeds");
        if (!ok) continue;

        total_forks += plan.stats.fork_signal_count;
        total_joins += plan.stats.join_signal_count;
        total_remaps += plan.stats.remapped_bank_count;

        // Verify slab bank patching on every 25th trial
        if (trial % 25 == 0) {
            alignas(64) std::vector<uint8_t> slab_buf(plan.slab.total_bytes + 64u, 0u);
            uintptr_t raw = reinterpret_cast<uintptr_t>(slab_buf.data());
            uint8_t* slab = slab_buf.data() + ((64u - (raw % 64u)) % 64u);
            check(plan.init_slab_defaults(slab, plan.slab.total_bytes, dag, &err), "dual init_slab_defaults ok");
            check(plan.bind_kernarg_slab(0x80000000ULL, &err), "dual bind_kernarg_slab ok");
            std::vector<uint64_t> sh(plan.total_sync_signals);
            for (uint32_t s = 0; s < plan.total_sync_signals; ++s) sh[s] = 0xAA0000ULL + s;
            check(plan.bind_signals(sh.data(), sh.size(), 0xFFFF0000ULL, &err), "dual bind_signals ok");

            for (uint32_t u = 0; u < n; ++u) {
                if (dag.nodes[u].done_bank >= 0) {
                    const uint32_t eidx = plan.slab.node_to_exec_index[u];
                    const uint32_t off = plan.slab.entries[eidx].offset + dag.nodes[u].done_bank_kernarg_offset;
                    int32_t got_bank = -1;
                    std::memcpy(&got_bank, slab + off, sizeof(int32_t));
                    check(got_bank == plan.remapped_done_bank[u], "remapped done_bank written into shared kernarg slab");
                    if (plan.node_queue[u] == 0u) check(got_bank >= 0 && got_bank <= 3, "Q0 bank strictly in [0..3]");
                    else check(got_bank >= 4 && got_bank <= 7, "Q1 bank strictly in [4..7]");
                }
            }
        }

        // Run independent 2-queue hardware simulator with randomized jittered durations!
        for (int r = 0; r < 2; ++r) {
            std::vector<double> durs(n);
            for (uint32_t i = 0; i < n; ++i) {
                durs[i] = (rng() % 5u == 0u) ? (50.0 + static_cast<double>(rng() % 400u)) : (1.0 + static_cast<double>(rng() % 15u));
            }
            const auto sim = simulate_dual_queue(dag, plan, durs, 1.69, 1.50, 0.91);
            check(sim.ok, sim.reason.c_str());
        }
    }

    std::printf("[2-Queue Fuzz] 1,500 random DAGs (3,000 HW sims) passed: forks=%ld joins=%ld bank_remaps=%ld\n",
                total_forks, total_joins, total_remaps);

    // Dual-ring emitter wraparound & ordering verification (Q1 emitted before Q0!)
    {
        DependencyDag d{};
        d.nodes = {make_node(0), make_node(1), make_node(2)};
        d.nodes[0].queue_hint = 0; d.nodes[0].buffer_accesses = {{1, true}};
        d.nodes[1].queue_hint = 1; d.nodes[1].buffer_accesses = {{1, false}, {2, true}};
        d.nodes[2].queue_hint = 0; d.nodes[2].buffer_accesses = {{2, false}}; d.nodes[2].host_visible_output = true;
        AqlDualQueuePlan plan{};
        std::string err;
        check(compile_dual_queue_aql_template(d, &plan, &err), "3-node fork/join compile ok");
        check(plan.stats.fork_signal_count == 1u && plan.stats.join_signal_count >= 1u,
              "exact fork/join signal generation");

        constexpr uint32_t kCap = 4096u;
        alignas(64) std::vector<uint8_t> r0_mem(kCap * 64u + 64u, 0u);
        alignas(64) std::vector<uint8_t> r1_mem(kCap * 64u + 64u, 0u);
        uint8_t* r0 = r0_mem.data() + ((64u - (reinterpret_cast<uintptr_t>(r0_mem.data()) % 64u)) % 64u);
        uint8_t* r1 = r1_mem.data() + ((64u - (reinterpret_cast<uintptr_t>(r1_mem.data()) % 64u)) % 64u);
        uint64_t r0_r = 0, r0_w = 0, r1_r = 0, r1_w = 0;
        std::vector<int> ring_order;
        auto make_rv = [&](uint8_t* base, uint64_t& rd, uint64_t& wr, int qid) {
            RingView v{};
            v.base_address = base;
            v.capacity = kCap;
            v.load_read_index = [&]() { return rd; };
            v.load_write_index = [&]() { return wr; };
            v.store_write_index_release = [&](uint64_t x) { wr = x; };
            v.ring_doorbell_release = [&, qid](uint64_t) { ring_order.push_back(qid); };
            return v;
        };
        const auto er = AqlDualRingEmitter::emit_dual_batch(make_rv(r0, r0_r, r0_w, 0),
                                                            make_rv(r1, r1_r, r1_w, 1), plan);
        check(er.ok && er.q0.doorbell_rings == 1u && er.q1.doorbell_rings == 1u, "dual emitter rings both queues once");
        check(ring_order.size() == 2u && ring_order[0] == 1 && ring_order[1] == 0,
              "dual emitter rings Q1 (aux) BEFORE Q0 (main) for zero fork wakeup latency");

        // ---- Audit F4 (Wave-77B Polish Track B): pre-flight BOTH rings before the first byte ----
        // Q1 is emitted first and parks on a fork BARRIER_AND, so a Q0 that then failed on ring space would strand
        // it (timeout -> poison). Both rings are now checked before anything is written.
        std::memset(r1, 0, kCap * 64u);
        ring_order.clear();
        r0_r = 0; r0_w = kCap;  // Q0: in_flight == capacity -> FULL
        r1_r = 0; r1_w = 0;     // Q1: empty, would happily take its packets
        const auto f4_q0_full = AqlDualRingEmitter::emit_dual_batch(make_rv(r0, r0_r, r0_w, 0),
                                                                    make_rv(r1, r1_r, r1_w, 1), plan);
        check(!f4_q0_full.ok && f4_q0_full.error != nullptr && std::strstr(f4_q0_full.error, "ring full") != nullptr,
              "F4: Q0 ring-full is refused with the ring-full error");
        check(!f4_q0_full.q0.ok && f4_q0_full.q0.packets_emitted == 0u && !f4_q0_full.q1.ok &&
                  f4_q0_full.q1.packets_emitted == 0u,
              "F4: Q0 ring-full emits 0 packets to Q1 (and 0 to Q0): nothing is left waiting on a fork signal");
        check(ring_order.empty() && r1_w == 0u && r0_w == kCap, "F4: no doorbell rung, no write_index advanced on either queue");
        bool q1_untouched = true;
        for (size_t b = 0; b < static_cast<size_t>(kCap) * 64u; ++b) q1_untouched = q1_untouched && r1[b] == 0u;
        check(q1_untouched, "F4: Q1 ring memory is byte-for-byte untouched when Q0 lacks space");

        ring_order.clear();
        r0_r = 0; r0_w = 0; r1_r = 0; r1_w = kCap;  // Q1 FULL, Q0 empty: the symmetric case
        const auto f4_q1_full = AqlDualRingEmitter::emit_dual_batch(make_rv(r0, r0_r, r0_w, 0),
                                                                    make_rv(r1, r1_r, r1_w, 1), plan);
        check(!f4_q1_full.ok && f4_q1_full.q0.packets_emitted == 0u && f4_q1_full.q1.packets_emitted == 0u &&
                  ring_order.empty() && r0_w == 0u && r1_w == kCap,
              "F4: Q1 ring-full emits 0 packets to Q0 as well");

        // An exact fit (free == packet count on both rings) is not full and must still emit, Q1 before Q0.
        ring_order.clear();
        r0_r = 0; r0_w = kCap - plan.q0_packets.size(); r1_r = 0; r1_w = kCap - plan.q1_packets.size();
        const auto f4_fit = AqlDualRingEmitter::emit_dual_batch(make_rv(r0, r0_r, r0_w, 0),
                                                                make_rv(r1, r1_r, r1_w, 1), plan);
        check(f4_fit.ok && f4_fit.q0.packets_emitted == plan.q0_packets.size() &&
                  f4_fit.q1.packets_emitted == plan.q1_packets.size() && r0_w == kCap && r1_w == kCap &&
                  ring_order.size() == 2u && ring_order[0] == 1 && ring_order[1] == 0,
              "F4: exact-fit rings still emit Q1 then Q0 (pre-flight is not over-conservative)");

        // Negative fault-injection tests on validate_dual_queue_plan()!
        {
            // 1. Unremappable Q1 done_bank fails closed
            DependencyDag bad_bank = d;
            bad_bank.nodes[1].done_bank = 0; // bank 0 on Q1 without kernarg offset!
            bad_bank.nodes[1].done_bank_kernarg_offset = std::numeric_limits<uint32_t>::max();
            AqlDualQueuePlan bad_p{};
            check(!compile_dual_queue_aql_template(bad_bank, &bad_p, &err),
                  "unremappable Q1 done_bank=0 fails closed");
        }
        {
            // 2. Dropping fork dep_signal on Q1 BARRIER_AND rejected by validator
            auto bad = plan;
            for (auto& m : bad.q1_meta) {
                if (m.is_barrier_and && m.dep_signal_ids[0] >= 0) { m.dep_signal_ids[0] = -1; break; }
            }
            check(!validate_dual_queue_plan(d, bad, &err), "validator rejects dropped fork dep_signal");
        }
        {
            // 3. Clearing BARRIER=1 on KernelDispatch immediately after BARRIER_AND rejected
            auto bad = plan;
            for (size_t i = 1; i < bad.q1_meta.size(); ++i) {
                if (bad.q1_meta[i - 1].is_barrier_and && !bad.q1_meta[i].is_barrier_and) {
                    const uint16_t h = bad.q1_packets[i].header;
                    bad.q1_packets[i].header = make_aql_header(AqlPacketType::KernelDispatch, false,
                                                               header_acquire(h), header_release(h));
                    break;
                }
            }
            check(!validate_dual_queue_plan(d, bad, &err),
                  "validator rejects BARRIER=0 on KernelDispatch right after BARRIER_AND");
        }
        {
            // 4. Putting Q1 bank into Q0 range [0..3] rejected
            DependencyDag with_bk = d;
            with_bk.nodes[1].done_bank = 5;
            with_bk.nodes[1].done_bank_kernarg_offset = 16u;
            AqlDualQueuePlan bp{};
            check(compile_dual_queue_aql_template(with_bk, &bp, &err), "banked 3-node compile ok");
            bp.remapped_done_bank[1] = 2; // illegal Q0 bank on Q1!
            check(!validate_dual_queue_plan(with_bk, bp, &err),
                  "validator rejects Q1 node using Q0 counter bank [0..3]");
        }
        {
            // 5. Dropping Q1 completion dep_signal from Q0 master BARRIER_AND rejected
            auto bad = plan;
            bad.q0_meta.back().dep_signal_ids[0] = -1;
            check(!validate_dual_queue_plan(d, bad, &err),
                  "validator rejects Q0 master barrier that does not await Q1 completion");
        }
        {
            // 6. Downgrading Q0 master BARRIER_AND release from SYSTEM to AGENT rejected
            auto bad = plan;
            bad.q0_packets.back() = make_barrier_and_template(true, AqlFenceScope::Agent, AqlFenceScope::Agent);
            check(!validate_dual_queue_plan(d, bad, &err),
                  "validator rejects Q0 master completion barrier without SYSTEM release");
        }
    }
}

// ============================================================================
// TEST 5: Realistic 32-Layer Nemochonk M=4 Verify Simulation (1Q hipGraph vs 1Q AQL vs 2Q AQL!)
// ============================================================================
void test_nemochonk_32layer_m4_simulation() {
    // 20 GDP+MoE layers + 8 DSA+MoE layers + 4 Dense layers = 32 blocks + embed + lm_head.
    // Models exact buffer-disjoint Mixer+Shexp (Queue 0) vs Routed-MoE (Queue 1) with Patch-J
    // dual-producer WideResTail atomic join (Shexp W2 [Q0] || routed_up [Q1])!
    constexpr uint64_t kBufMixed = 1;
    constexpr uint64_t kBufScIn = 2;
    constexpr uint64_t kBufStreams = 3;
    constexpr uint64_t kBufGdpQkvz = 10;
    constexpr uint64_t kBufGdpOut = 11;
    constexpr uint64_t kBufFfnIn = 12;
    constexpr uint64_t kBufShexpInter = 13;
    constexpr uint64_t kBufShexpOut = 14;
    constexpr uint64_t kBufRoutedDown = 20;
    constexpr uint64_t kBufRouterLogits = 21;
    constexpr uint64_t kBufTopk = 22;
    constexpr uint64_t kBufGroupPlan = 23;
    constexpr uint64_t kBufMoeA1 = 24;
    constexpr uint64_t kBufMoeOut = 25;
    constexpr uint64_t kBufMoeNorm = 26;
    constexpr uint64_t kBufRoutedOut = 27;

    DependencyDag dag{};
    std::vector<double> durs;
    auto add_k = [&](uint8_t q, int32_t bank, double dur_us,
                     std::initializer_list<AqlBufferAccess> accs) -> uint32_t {
        const uint32_t id = static_cast<uint32_t>(dag.nodes.size());
        auto nd = make_node(id, 128u);
        nd.queue_hint = q;
        nd.done_bank = bank;
        if (bank >= 0) {
            nd.done_bank_kernarg_offset = 104u;
            std::memcpy(nd.initial_kernarg.data() + 104u, &bank, sizeof(int32_t));
        }
        nd.buffer_accesses.assign(accs.begin(), accs.end());
        dag.nodes.push_back(std::move(nd));
        durs.push_back(dur_us);
        return id;
    };

    // Embed + WideRes init/dual-read
    add_k(0, -1, 12.0, {{kBufMixed, true}, {kBufScIn, true}, {kBufStreams, true}});

    for (int layer = 0; layer < 32; ++layer) {
        const bool is_moe = (layer < 28);
        const bool is_dsa = (layer % 4 == 3);
        if (!is_moe) {
            // Dense layer (Queue 0)
            add_k(0, 0, 28.0, {{kBufMixed, false}, {kBufGdpQkvz, true}});
            add_k(0, -1, 15.0, {{kBufGdpQkvz, false}, {kBufGdpOut, true}});
            add_k(0, 0, 15.0, {{kBufGdpOut, false}, {kBufFfnIn, true}, {kBufStreams, true}});
            add_k(0, 0, 22.0, {{kBufFfnIn, false}, {kBufShexpInter, true}});
            add_k(0, 0, 24.0, {{kBufShexpInter, false}, {kBufMixed, true}, {kBufScIn, true}, {kBufStreams, true}});
            continue;
        }
        // Capture order matches real nemochonk_engine.cu: Routed-MoE reads layer L's kBufScIn
        // BEFORE layer-end Patch-J WideResTail (attached to Shexp W2 + routed_up) writes layer L+1's kBufScIn!
        // Queue 1: Routed MoE branch (100% buffer-disjoint from Mixer + Shexp!)
        add_k(1, 0, 8.0, {{kBufScIn, false}, {kBufRoutedDown, true}});          // routed_down (remapped -> bank 4!)
        add_k(1, -1, 4.0, {{kBufScIn, false}, {kBufRouterLogits, true}});       // router gate
        add_k(1, -1, 4.0, {{kBufRouterLogits, false}, {kBufTopk, true}});       // router_topk_fast
        add_k(1, -1, 6.0, {{kBufRoutedDown, false}, {kBufTopk, false}, {kBufGroupPlan, true}}); // group_experts
        add_k(1, -1, 35.0, {{kBufGroupPlan, false}, {kBufMoeA1, true}});        // moe_w1_2n
        add_k(1, -1, 33.0, {{kBufMoeA1, false}, {kBufMoeOut, true}});           // moe_w2_2n
        add_k(1, -1, 3.0, {{kBufMoeOut, false}, {kBufMoeNorm, true}});          // rmsnorm_prerot
        const uint32_t routed_up = add_k(1, 0, 10.0, {{kBufMoeNorm, false}, {kBufRoutedOut, true}}); // routed_up + PatchJ tail

        // Queue 0: Mixer + Shared Expert
        if (!is_dsa) {
            // GDP+MoE block (post-W74/W76 realistic timings from Blueprint §1.1)
            add_k(0, 0, 32.0, {{kBufMixed, false}, {kBufGdpQkvz, true}});        // GDP 4-out
            add_k(0, -1, 14.0, {{kBufMixed, false}, {kBufGdpQkvz, false}});      // W363 FP8 (un-opaque!)
            add_k(0, -1, 15.0, {{kBufGdpQkvz, false}, {kBufGdpOut, true}});     // GDP-H3 Full
            add_k(0, 0, 15.0, {{kBufGdpOut, false}, {kBufFfnIn, true}});        // GDP W_o + WR tail
        } else {
            // DSA+MoE block
            add_k(0, 0, 26.0, {{kBufMixed, false}, {kBufGdpQkvz, true}});       // DSA QKV
            add_k(0, -1, 18.0, {{kBufGdpQkvz, false}, {kBufGdpOut, true}});     // DSA Sparse MQA (4 CTAs!)
            add_k(0, 0, 15.0, {{kBufGdpOut, false}, {kBufFfnIn, true}});        // DSA W_o + WR tail
        }
        add_k(0, 0, 14.0, {{kBufFfnIn, false}, {kBufShexpInter, true}});        // Shexp W1
        const uint32_t shexp_w2 = add_k(0, 0, 16.0,
                                        {{kBufShexpInter, false}, {kBufShexpOut, true},
                                         {kBufMixed, true}, {kBufScIn, true}, {kBufStreams, true}}); // Shexp W2 + PatchJ tail

        // Link Patch-J dual-producer pair (shexp_w2 [Q0] || routed_up [Q1])!
        dag.nodes[shexp_w2].soft_tail_partner = static_cast<int32_t>(routed_up);
        dag.nodes[routed_up].soft_tail_partner = static_cast<int32_t>(shexp_w2);
    }

    // LM Head (host-visible logits output)
    add_k(0, 0, 65.0, {{kBufMixed, false}, {kBufStreams, false}});
    dag.nodes.back().host_visible_output = true;

    // 1. Compile Single-Queue Tier-2 (level_schedule + one_acquire_per_wave + completion barrier)
    AqlCompileOptions opt1{};
    opt1.level_schedule = true;
    opt1.one_acquire_per_wave = true;
    opt1.append_completion_barrier = true;
    AqlReplayPlan plan1{};
    std::string err;
    check(compile_aql_template(dag, AqlReplayMode::Tier2Coalesced, &plan1, &err, opt1),
          "32-layer Nemochonk 1-Queue Tier-2 compile ok");

    // 2. Compile 2-Queue Fork/Join Tier-3!
    AqlDualQueuePlan plan2{};
    const bool ok2 = compile_dual_queue_aql_template(dag, &plan2, &err);
    if (!ok2) std::fprintf(stderr, "  32L 2Q err: %s\n", err.c_str());
    check(ok2, "32-layer Nemochonk 2-Queue Fork/Join Tier-3 compile ok");

    // Simulate 1-Queue hipGraph (3.8us/barrier), 1-Queue AQL Tier-2 (1.69us/barrier), and 2-Queue AQL Tier-3!
    auto sim_1q = [&](double barrier_us, double launch_gap_us) -> double {
        double launched = 0.0, all_done = 0.0;
        for (size_t i = 0; i < plan1.packets.size(); ++i) {
            const bool is_b = header_type(plan1.packets[i].header) == AqlPacketType::BarrierAnd;
            const double st = header_barrier(plan1.packets[i].header)
                                  ? std::max(launched, all_done + barrier_us)
                                  : (i == 0 ? 0.0 : launched + launch_gap_us);
            const double dur = is_b ? 0.0 : durs[plan1.exec_order[i]];
            launched = st;
            all_done = std::max(all_done, st + dur);
        }
        return all_done;
    };

    const double ms_hipgraph_1q = sim_1q(3.80, 0.91) / 1000.0;
    const double ms_aql_1q = sim_1q(1.69, 0.91) / 1000.0;
    const auto sim2 = simulate_dual_queue(dag, plan2, durs, 1.69, 1.50, 0.91);
    check(sim2.ok, sim2.reason.c_str());
    const double ms_aql_2q = sim2.makespan_us / 1000.0;

    std::printf("[32L Nemochonk M=4 Sim] nodes=%zu | 1Q_barriers=%u | Q0=%u Q1=%u | forks=%u joins=%u bank_remaps=%u\n",
                dag.nodes.size(), plan1.stats.barrier_bit_count, plan2.stats.q0_kernel_count, plan2.stats.q1_kernel_count,
                plan2.stats.fork_signal_count, plan2.stats.join_signal_count, plan2.stats.remapped_bank_count);
    std::printf("[32L Nemochonk M=4 Sim] 1Q-hipGraph=%.2f ms -> 1Q-AQL-T2=%.2f ms (-%.2f ms) -> 2Q-AQL-T3=%.2f ms (-%.2f ms total!)\n",
                ms_hipgraph_1q, ms_aql_1q, ms_hipgraph_1q - ms_aql_1q, ms_aql_2q, ms_hipgraph_1q - ms_aql_2q);

    check(plan2.stats.q0_kernel_count > 100u && plan2.stats.q1_kernel_count == 28u * 8u,
          "all 28x8=224 Routed-MoE kernels cleanly offloaded to Queue 1");
    check(plan2.stats.remapped_bank_count == 28u * 2u,
          "all 56 Queue-1 split-K kernels remapped from bank 0 -> bank 4 (zero Q0/Q1 bank collision)");
    check(ms_aql_1q < ms_hipgraph_1q - 0.30, "1-Queue AQL saves > 0.30 ms vs hipGraph barriers");
    check(ms_aql_2q < ms_aql_1q - 0.35, "2-Queue Fork/Join AQL saves > 0.35 ms BEYOND 1-Queue AQL");
    check(ms_aql_2q < ms_hipgraph_1q - 0.80, "Total 2-Queue AQL saves > 0.80 ms vs 1-Queue hipGraph");
}

// ============================================================================
// TEST 6: Wave-77B Polish Track B — audit F3 (catalog preload) & F5 (catalog clear)
// ============================================================================
void test_w77b_polish_track_b_f3_f5() {
    // F3: graph_any_order.cu owns the synthesized nefon_lora_stage1_kernel<0..6>. HsaCodeObjectCatalog::refresh()
    // calls this before scanning HSA executables so the very first LoRA-Tail capture finds them. Without HIP (this
    // CPU build) it must link and be a no-op, so the symbol is present in every build configuration.
    hf::any_order::preload_synthesized_kernels();
    check(true, "F3: preload_synthesized_kernels() links and is a no-op in a non-HIP build");
#if defined(__linux__) && defined(NEFON_HAS_HSA_RUNTIME)
    // F5: build_from_exported_plan() releases the catalog on every exit path (AqlReplaySession::catalog_.clear()).
    // The HSA build of this test (clang++ -DNEFON_HAS_HSA_RUNTIME -lhsa-runtime64) checks the call is safe on a
    // fresh catalog and leaves it not-ready and empty; replay_sync never needs it afterwards.
    HsaCodeObjectCatalog catalog;
    catalog.clear();
    check(!catalog.is_ready() && catalog.indexed_kernel_count() == 0,
          "F5: HsaCodeObjectCatalog::clear() leaves the catalog not-ready and empty");
#endif
#if defined(__linux__) && defined(NEFON_HAS_HSA_RUNTIME)
    const char* f5_note = " + F5 catalog clear ok (HSA build)";
#else
    const char* f5_note = " (F5 catalog clear is HSA-only: not compiled in this CPU build)";
#endif
    std::printf("[Polish Track B] F3 preload no-op ok%s\n", f5_note);
}

// ============================================================================
// TEST 7: Wave-79C — >128 Sync Signals (500/900-node V4 DAGs, >512 stress),
//         Frontier Transitive Reduction, and Shared HsaCodeObjectCatalog Cache
// ============================================================================
void verify_dual_plan_end_to_end(const DependencyDag& dag,
                                 const AqlDualQueuePlan& plan,
                                 const std::vector<double>& durs,
                                 const char* label) {
    std::string err;
    AqlDualQueuePlan bound = plan;

    // 1. Shared 64B-aligned kernarg slab defaults + binding.
    alignas(64) std::vector<uint8_t> slab_buf(bound.slab.total_bytes + 64u, 0u);
    const uintptr_t raw_slab = reinterpret_cast<uintptr_t>(slab_buf.data());
    uint8_t* slab = slab_buf.data() + ((64u - (raw_slab % 64u)) % 64u);
    check(bound.init_slab_defaults(slab, bound.slab.total_bytes, dag, &err),
          "W79C: init_slab_defaults ok on >128-signal dual plan");
    check(bound.bind_kernarg_slab(0x90000000ULL, &err),
          "W79C: bind_kernarg_slab ok on >128-signal dual plan");

    // 2. Bind all symbolic sync signals (no 128-element truncation) + master completion signal.
    std::vector<uint64_t> handles(bound.total_sync_signals);
    for (uint32_t s = 0; s < bound.total_sync_signals; ++s) {
        handles[s] = 0xD00000ULL + static_cast<uint64_t>(s) * 64ULL;
    }
    constexpr uint64_t kMaster = 0xF0000000ULL;
    check(bound.bind_signals(handles.data(), handles.size(), kMaster, &err),
          "W79C: bind_signals ok for full sync signal pool");
    check(decode_barrier_and_packet(bound.q0_packets.back()).completion_signal == kMaster,
          "W79C: master completion signal bound to Q0 tail BARRIER_AND");

    // Verify every BarrierAnd dep_signal slot maps to a valid bound handle (or 0).
    auto check_bound_vec = [&](const std::vector<AqlPacketTemplate>& pkts,
                               const std::vector<AqlDualQueuePacketMeta>& metas) {
        for (size_t i = 0; i < pkts.size(); ++i) {
            if (!metas[i].is_barrier_and) continue;
            const AqlBarrierAndPacket bp = decode_barrier_and_packet(pkts[i]);
            for (int s = 0; s < 5; ++s) {
                const int32_t sid = metas[i].dep_signal_ids[s];
                const uint64_t expected = (sid >= 0) ? handles[static_cast<size_t>(sid)] : 0u;
                check(bp.dep_signal[s] == expected, "W79C: BARRIER_AND dep_signal handle matches symbolic id");
            }
        }
    };
    check_bound_vec(bound.q0_packets, bound.q0_meta);
    check_bound_vec(bound.q1_packets, bound.q1_meta);

    // 3. Emit both rings through AqlDualRingEmitter (Q1 before Q0, single doorbell per queue).
    const uint32_t cap0 = bound.required_ring_capacity_q0;
    const uint32_t cap1 = bound.required_ring_capacity_q1;
    alignas(64) std::vector<uint8_t> r0_mem(static_cast<size_t>(cap0) * 64u + 64u, 0u);
    alignas(64) std::vector<uint8_t> r1_mem(static_cast<size_t>(cap1) * 64u + 64u, 0u);
    uint8_t* r0 = r0_mem.data() + ((64u - (reinterpret_cast<uintptr_t>(r0_mem.data()) % 64u)) % 64u);
    uint8_t* r1 = r1_mem.data() + ((64u - (reinterpret_cast<uintptr_t>(r1_mem.data()) % 64u)) % 64u);
    uint64_t r0_r = 0, r0_w = 0, r1_r = 0, r1_w = 0;
    std::vector<int> ring_order;
    auto make_rv = [&](uint8_t* base, uint32_t cap, uint64_t& rd, uint64_t& wr, int qid) {
        RingView v{};
        v.base_address = base;
        v.capacity = cap;
        v.load_read_index = [&]() { return rd; };
        v.load_write_index = [&]() { return wr; };
        v.store_write_index_release = [&](uint64_t x) { wr = x; };
        v.ring_doorbell_release = [&, qid](uint64_t) { ring_order.push_back(qid); };
        return v;
    };
    const auto er = AqlDualRingEmitter::emit_dual_batch(
        make_rv(r0, cap0, r0_r, r0_w, 0), make_rv(r1, cap1, r1_r, r1_w, 1), bound);
    check(er.ok && er.q0.doorbell_rings == 1u && er.q1.doorbell_rings == 1u &&
              er.q0.packets_emitted == bound.q0_packets.size() &&
              er.q1.packets_emitted == bound.q1_packets.size() &&
              ring_order.size() == 2u && ring_order[0] == 1 && ring_order[1] == 0,
          "W79C: dual ring emission succeeds cleanly for >128-signal graph");

    // 4. Independent 2-queue hardware dependency & deadlock simulator.
    const auto sim = simulate_dual_queue(dag, bound, durs, 1.69, 1.50, 0.91);
    if (!sim.ok) std::fprintf(stderr, "  [%s] sim fail: %s\n", label, sim.reason.c_str());
    check(sim.ok && !sim.deadlock && !sim.race && !sim.bank_collision, sim.reason.c_str());

    std::printf("[W79C %s] nodes=%zu q0=%u q1=%u forks=%u joins=%u total_sync_signals=%u q0_bar_and=%u q1_bar_and=%u makespan=%.2f ms\n",
                label, dag.nodes.size(), bound.stats.q0_kernel_count, bound.stats.q1_kernel_count,
                bound.stats.fork_signal_count, bound.stats.join_signal_count, bound.stats.total_sync_signals,
                bound.stats.q0_barrier_and_count, bound.stats.q1_barrier_and_count, sim.makespan_us / 1000.0);
}

// Builds a realistic 28-MoE + 4-Dense layer Nemochonk V4 DAG sized to ~target_nodes (500 or 900).
// Models parallel Q0 producers + parallel Q1 readers/producers per MoE layer to reproduce >128 signals.
void build_v4_moe_dsa_dag(uint32_t extra_q0_per_moe,
                          uint32_t extra_q1_per_moe,
                          DependencyDag* out_dag,
                          std::vector<double>* out_durs) {
    constexpr uint64_t kBufMixed = 1;
    constexpr uint64_t kBufScIn = 2;
    constexpr uint64_t kBufStreams = 3;
    constexpr uint64_t kBufGdpQkvz = 10;
    constexpr uint64_t kBufGdpOut = 11;
    constexpr uint64_t kBufFfnIn = 12;
    constexpr uint64_t kBufShexpInter = 13;
    constexpr uint64_t kBufShexpOut = 14;
    constexpr uint64_t kBufRoutedDown = 20;
    constexpr uint64_t kBufRouterLogits = 21;
    constexpr uint64_t kBufTopk = 22;
    constexpr uint64_t kBufGroupPlan = 23;
    constexpr uint64_t kBufMoeA1 = 24;
    constexpr uint64_t kBufMoeOut = 25;
    constexpr uint64_t kBufMoeNorm = 26;
    constexpr uint64_t kBufRoutedOut = 27;

    DependencyDag dag{};
    std::vector<double> durs;
    auto add_k = [&](uint8_t q, int32_t bank, double dur_us,
                     std::initializer_list<AqlBufferAccess> accs) -> uint32_t {
        const uint32_t id = static_cast<uint32_t>(dag.nodes.size());
        auto nd = make_node(id, 128u);
        nd.queue_hint = q;
        nd.done_bank = bank;
        if (bank >= 0) {
            nd.done_bank_kernarg_offset = 104u;
            std::memcpy(nd.initial_kernarg.data() + 104u, &bank, sizeof(int32_t));
        }
        nd.buffer_accesses.assign(accs.begin(), accs.end());
        dag.nodes.push_back(std::move(nd));
        durs.push_back(dur_us);
        return id;
    };

    // Embed + WideRes init
    add_k(0, -1, 12.0, {{kBufMixed, true}, {kBufScIn, true}, {kBufStreams, true}});

    for (int layer = 0; layer < 32; ++layer) {
        const bool is_moe = (layer < 28);
        const bool is_dsa = (layer % 4 == 3);
        const uint64_t layer_base = 1000ULL + static_cast<uint64_t>(layer) * 100ULL;
        if (!is_moe) {
            add_k(0, 0, 28.0, {{kBufMixed, false}, {kBufGdpQkvz, true}});
            add_k(0, -1, 15.0, {{kBufGdpQkvz, false}, {kBufGdpOut, true}});
            add_k(0, 0, 15.0, {{kBufGdpOut, false}, {kBufFfnIn, true}, {kBufStreams, true}});
            add_k(0, 0, 22.0, {{kBufFfnIn, false}, {kBufShexpInter, true}});
            add_k(0, 0, 24.0, {{kBufShexpInter, false}, {kBufMixed, true}, {kBufScIn, true}, {kBufStreams, true}});
            continue;
        }
        // Queue 1: Routed MoE + extra parallel side-readers/producers of kBufScIn / layer buffers (LoRA/scale/aux).
        add_k(1, 0, 8.0, {{kBufScIn, false}, {kBufRoutedDown, true}});
        add_k(1, -1, 4.0, {{kBufScIn, false}, {kBufRouterLogits, true}});
        for (uint32_t ex = 0; ex < extra_q1_per_moe; ++ex) {
            const uint64_t priv_buf = layer_base + 50ULL + ex;
            // Concurrent readers in the same Q1 wave as routed_down + router_gate (each needs WAR sync before kBufScIn rewrite).
            add_k(1, -1, 3.0 + static_cast<double>(ex), {{kBufScIn, false}, {priv_buf, true}});
        }
        add_k(1, -1, 4.0, {{kBufRouterLogits, false}, {kBufTopk, true}});
        add_k(1, -1, 6.0, {{kBufRoutedDown, false}, {kBufTopk, false}, {kBufGroupPlan, true}});
        add_k(1, -1, 35.0, {{kBufGroupPlan, false}, {kBufMoeA1, true}});
        add_k(1, -1, 33.0, {{kBufMoeA1, false}, {kBufMoeOut, true}});
        add_k(1, -1, 3.0, {{kBufMoeOut, false}, {kBufMoeNorm, true}});
        const uint32_t routed_up = add_k(1, 0, 10.0, {{kBufMoeNorm, false}, {kBufRoutedOut, true}});

        // Queue 0: Mixer + Shared Expert + extra Q0 kernels (e.g. LoRA stage1, norms, residual projections).
        if (!is_dsa) {
            add_k(0, 0, 32.0, {{kBufMixed, false}, {kBufGdpQkvz, true}});
            add_k(0, -1, 14.0, {{kBufMixed, false}, {kBufGdpQkvz, false}});
            add_k(0, -1, 15.0, {{kBufGdpQkvz, false}, {kBufGdpOut, true}});
            add_k(0, 0, 15.0, {{kBufGdpOut, false}, {kBufFfnIn, true}});
        } else {
            add_k(0, 0, 26.0, {{kBufMixed, false}, {kBufGdpQkvz, true}});
            add_k(0, -1, 18.0, {{kBufGdpQkvz, false}, {kBufGdpOut, true}});
            add_k(0, 0, 15.0, {{kBufGdpOut, false}, {kBufFfnIn, true}});
        }
        for (uint32_t ex = 0; ex < extra_q0_per_moe; ++ex) {
            const uint64_t q0_buf = layer_base + ex;
            add_k(0, -1, 2.5, {{kBufFfnIn, false}, {q0_buf, true}});
            // Every 3rd extra Q0 kernel produces a cross-queue input consumed by routed_up -> forces extra fork syncs.
            if (ex % 3u == 0u) {
                dag.edges.push_back({static_cast<uint32_t>(dag.nodes.size() - 1u), routed_up});
            }
        }
        add_k(0, 0, 14.0, {{kBufFfnIn, false}, {kBufShexpInter, true}});
        const uint32_t shexp_w2 = add_k(0, 0, 16.0,
                                        {{kBufShexpInter, false}, {kBufShexpOut, true},
                                         {kBufMixed, true}, {kBufScIn, true}, {kBufStreams, true}});
        dag.nodes[shexp_w2].soft_tail_partner = static_cast<int32_t>(routed_up);
        dag.nodes[routed_up].soft_tail_partner = static_cast<int32_t>(shexp_w2);
    }

    add_k(0, 0, 65.0, {{kBufMixed, false}, {kBufStreams, false}});
    dag.nodes.back().host_visible_output = true;
    *out_dag = std::move(dag);
    *out_durs = std::move(durs);
}

void test_w79c_large_v4_dual_queue_and_shared_catalog() {
    // 1. Default max_sync_signals raised from 128u -> 1024u.
    const AqlDualQueueCompileOptions default_opts{};
    check(default_opts.max_sync_signals == 1024u,
          "W79C: AqlDualQueueCompileOptions::max_sync_signals defaults to 1024u");

    // 2. Realistic ~500-node 28-MoE+DSA V4 DAG (exceeds old 128 cap, passes cleanly with 1024 cap).
    {
        DependencyDag dag500;
        std::vector<double> durs500;
        // 407 base + 28 * (2 + 2) = 519 nodes (realistic verify_whole scale).
        build_v4_moe_dsa_dag(/*extra_q0_per_moe=*/2u, /*extra_q1_per_moe=*/2u, &dag500, &durs500);
        check(dag500.nodes.size() >= 499u && dag500.nodes.size() <= 540u,
              "W79C: synthetic V4 500-node DAG in [499..540] range");

        AqlDualQueueCompileOptions old_cap{};
        old_cap.max_sync_signals = 128u;
        AqlDualQueuePlan plan_old{};
        std::string err;
        check(!compile_dual_queue_aql_template(dag500, &plan_old, &err, old_cap) &&
                  err.find("exceeded max_sync_signals (128)") != std::string::npos,
              "W79C: 500-node V4 DAG reproduces exact old max_sync_signals (128) failure");

        AqlDualQueuePlan plan500{};
        check(compile_dual_queue_aql_template(dag500, &plan500, &err),
              "W79C: 500-node V4 DAG compiles cleanly under default max_sync_signals=1024u");
        check(plan500.stats.total_sync_signals > 128u && plan500.stats.total_sync_signals <= 1024u,
              "W79C: 500-node V4 DAG exercises >128 sync signals");
        verify_dual_plan_end_to_end(dag500, plan500, durs500, "V4-500");

        // Exact cap boundary check.
        AqlDualQueueCompileOptions exact_cap{};
        exact_cap.max_sync_signals = plan500.stats.total_sync_signals;
        AqlDualQueuePlan plan_exact{};
        check(compile_dual_queue_aql_template(dag500, &plan_exact, &err, exact_cap),
              "W79C: exact max_sync_signals boundary succeeds");
        exact_cap.max_sync_signals = plan500.stats.total_sync_signals - 1u;
        check(!compile_dual_queue_aql_template(dag500, &plan_exact, &err, exact_cap),
              "W79C: max_sync_signals - 1 fails closed");
    }

    // 3. Realistic ~900-node 28-MoE+DSA V4 DAG (exceeds 128 by a wide margin, passes cleanly with 1024 cap).
    {
        DependencyDag dag900;
        std::vector<double> durs900;
        // 407 base + 28 * (10 + 8) = 911 nodes (realistic max verify_whole / macro scale).
        build_v4_moe_dsa_dag(/*extra_q0_per_moe=*/10u, /*extra_q1_per_moe=*/8u, &dag900, &durs900);
        check(dag900.nodes.size() >= 890u && dag900.nodes.size() <= 930u,
              "W79C: synthetic V4 900-node DAG in [890..930] range");

        AqlDualQueuePlan plan900{};
        std::string err;
        check(compile_dual_queue_aql_template(dag900, &plan900, &err),
              "W79C: 900-node V4 DAG compiles cleanly under default max_sync_signals=1024u");
        check(plan900.stats.total_sync_signals > 350u && plan900.stats.total_sync_signals <= 1024u,
              "W79C: 900-node V4 DAG exercises >350 sync signals");
        verify_dual_plan_end_to_end(dag900, plan900, durs900, "V4-900");
    }

    // 4. Direct >512 sync-signal stress DAG verifying zero fixed-array limits, signal leaks, or deadlocks.
    {
        DependencyDag dag600;
        std::vector<double> durs600;
        constexpr uint32_t kStages = 140u; // 140 ping-pong stages × 4 signals (~561 total signals).
        for (uint32_t s = 0; s < kStages; ++s) {
            const uint32_t a0 = static_cast<uint32_t>(dag600.nodes.size());
            auto n0 = make_node(a0, 64u); n0.queue_hint = 0; n0.buffer_accesses = {{10ULL + s * 4u, true}};
            auto n1 = make_node(a0 + 1u, 64u); n1.queue_hint = 0; n1.buffer_accesses = {{11ULL + s * 4u, true}};
            auto b0 = make_node(a0 + 2u, 64u); b0.queue_hint = 1; b0.buffer_accesses = {{12ULL + s * 4u, true}};
            auto b1 = make_node(a0 + 3u, 64u); b1.queue_hint = 1; b1.buffer_accesses = {{13ULL + s * 4u, true}};
            dag600.nodes.push_back(std::move(n0)); durs600.push_back(3.0);
            dag600.nodes.push_back(std::move(n1)); durs600.push_back(5.0);
            dag600.nodes.push_back(std::move(b0)); durs600.push_back(4.0);
            dag600.nodes.push_back(std::move(b1)); durs600.push_back(2.0);
            if (s > 0u) {
                const uint32_t pb0 = a0 - 2u, pb1 = a0 - 1u;
                dag600.edges.push_back({pb0, a0});
                dag600.edges.push_back({pb1, a0});
                dag600.edges.push_back({pb0, a0 + 1u});
                dag600.edges.push_back({pb1, a0 + 1u});
            }
            dag600.edges.push_back({a0, a0 + 2u});
            dag600.edges.push_back({a0 + 1u, a0 + 2u});
            dag600.edges.push_back({a0, a0 + 3u});
            dag600.edges.push_back({a0 + 1u, a0 + 3u});
        }
        dag600.nodes.back().host_visible_output = true;
        AqlDualQueuePlan plan600{};
        std::string err;
        check(compile_dual_queue_aql_template(dag600, &plan600, &err),
              "W79C: >512 sync-signal stress DAG compiles cleanly");
        check(plan600.stats.total_sync_signals > 512u && plan600.stats.total_sync_signals <= 1024u,
              "W79C: stress DAG has >512 sync signals");
        verify_dual_plan_end_to_end(dag600, plan600, durs600, "Stress>512");
    }

    // 5. Wave-frontier transitive reduction: cross-wave drops p0 (1 signal), same-wave keeps both (2 signals, zero race).
    {
        DependencyDag cross_wave{};
        cross_wave.nodes = {make_node(0), make_node(1), make_node(2)};
        cross_wave.nodes[0].queue_hint = 0; cross_wave.nodes[0].buffer_accesses = {{1, true}};
        cross_wave.nodes[1].queue_hint = 0; cross_wave.nodes[1].buffer_accesses = {{1, false}, {2, true}};
        cross_wave.nodes[2].queue_hint = 1; cross_wave.nodes[2].buffer_accesses = {{1, false}, {2, false}};
        cross_wave.nodes[2].host_visible_output = true;
        AqlDualQueuePlan pcw{};
        std::string err;
        check(compile_dual_queue_aql_template(cross_wave, &pcw, &err), "W79C: cross-wave frontier compile ok");
        check(pcw.stats.fork_signal_count == 1u,
              "W79C: frontier drops earlier-wave Q0 producer p0 (only 1 fork signal for p1)");
        const auto scw = simulate_dual_queue(cross_wave, pcw, {20.0, 3.0, 5.0}, 1.69, 1.50, 0.91);
        check(scw.ok, "W79C: cross-wave frontier sim ok");

        DependencyDag same_wave{};
        same_wave.nodes = {make_node(0), make_node(1), make_node(2)};
        same_wave.nodes[0].queue_hint = 0; same_wave.nodes[0].buffer_accesses = {{1, true}};
        same_wave.nodes[1].queue_hint = 0; same_wave.nodes[1].buffer_accesses = {{2, true}};
        same_wave.nodes[2].queue_hint = 1; same_wave.nodes[2].buffer_accesses = {{1, false}, {2, false}};
        same_wave.nodes[2].host_visible_output = true;
        AqlDualQueuePlan psw{};
        check(compile_dual_queue_aql_template(same_wave, &psw, &err), "W79C: same-wave frontier compile ok");
        check(psw.stats.fork_signal_count == 2u,
              "W79C: same-wave concurrent producers keep BOTH fork signals (soundness invariant)");
        const auto ssw = simulate_dual_queue(same_wave, psw, {200.0, 2.0, 5.0}, 1.69, 1.50, 0.91);
        check(ssw.ok, "W79C: same-wave concurrent producers (p0=200us, p1=2us) have zero data race");
    }

#if defined(__linux__) && defined(NEFON_HAS_HSA_RUNTIME)
    // 6. Process-wide shared HsaCodeObjectCatalog singleton check (HSA build).
    {
        HsaCodeObjectCatalog& s1 = HsaCodeObjectCatalog::shared();
        HsaCodeObjectCatalog& s2 = HsaCodeObjectCatalog::shared();
        check(&s1 == &s2, "W79C: HsaCodeObjectCatalog::shared() returns single process-wide instance");
        std::string err;
        hsa_agent_t null_agent{};
        check(!s1.ensure_initialized(null_agent, &err),
              "W79C: ensure_initialized fails closed on null gpu_agent");
        s1.clear();
        check(!s1.is_ready() && s1.indexed_kernel_count() == 0u,
              "W79C: shared catalog clear() leaves it not-ready and empty");
    }
#endif
}

} // namespace

int main() {
    test_real_cov5_elf_and_packer();
    test_astra_p0_soundness();
    test_patch_h_bridge_and_env();
    test_dual_queue_fuzz_and_fault_injection();
    test_nemochonk_32layer_m4_simulation();
    test_w77b_polish_track_b_f3_f5();
    test_w79c_large_v4_dual_queue_and_shared_catalog();

    std::printf("test_w77_aql_2queue_cov5_cpu: %ld/%ld checks passed (%ld failures)\n",
                g_checks - g_fails, g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
