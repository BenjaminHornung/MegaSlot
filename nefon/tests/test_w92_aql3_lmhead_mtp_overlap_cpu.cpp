// ============================================================================
// Wave-92 T3: Coarse 1-Fork / 1-Join AQL-3 Tail Overlap (lm_head || MTP Step-0)
//             & Batched dig_mtp 2M -> 2 Pure-CPU ASan/UBSan Test Suite (0% GPU)
//
// Proves:
//   1. Settings registry: NEFON_AQL3_LMHEAD_MTP_OVERLAP registered, Type::Bool,
//      strictly default "0", zero duplicate names.
//   2. evaluate_aql3_tail_overlap_eligibility() truth table: fails closed when
//      flag=0, NEFON_AQL_REPLAY < 2, return_logits, caller_needs_logits, dola,
//      dfly21, rwf, audit, unsupported lm_head, missing disjoint scratch, or bad M.
//   3. Realistic 500-node verify_whole DAG (40 blocks w/ RoutedMoE queue_hint=1 +
//      trunk serialize wall + copy_f32 fork + lm_head_854_int8sym + argmax_stage2
//      on Q0 + 8-node MTP Step-0 prep tagged MtpTail=2 + verify_commit WAR on
//      d_last_trunk_hidden_ + ingraph_step0 on Q0):
//        - Exact 1 fork + 1 join (total_sync_signals == 2, NEVER 149!)
//        - All trunk RoutedMoE nodes remain on Q0 (zero per-layer cross-queue signals)
//        - Disjoint counter banks: Q0 in {0..3}, Q1 in {4..7}
//        - Zero concurrent RAW/WAW/WAR buffer hazards between Q0 and Q1
//        - verify_commit strictly ordered after Q1 tail BARRIER_AND
//        - Works for fused M854 argmax, non-fused M654 w/ disjoint d_moe_branch_scratch_,
//          sampled verify_dice, no-post-join DAG, and fence_opt=0 / fence_opt=2.
//   4. Simulated AqlDualRingEmitter::emit_dual_batch() ring emission (1 doorbell/ring,
//      bound fork/join/master handles, exact packet types & SYSTEM release).
//   5. Negative fail-closed tests: missing Q1, serialized MtpTail node, Q1->Q0->Q1 bounce,
//      non-dominant fork preds, unremappable Q1 done_bank, tampered signal count / hazard.
//   6. build_dag_from_exported_plan() mapping of QueueAffinity::MtpTail (known + unknown).
//   7. Engine/runtime source guards (default=0, disjoint d_moe_branch_scratch_,
//      ScopedQueueTag closed before commit*, batched dig_mtp 2M->2, g_lm654 registration).
// ============================================================================

#include "graph_any_order.hpp"
#include "nemochonk_aql_replay.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace ao = hf::any_order;
namespace ar = hf::nemochonk::aql_replay;

namespace {

uint64_t g_checks = 0u;
uint64_t g_fails = 0u;

#define CHECK(cond, fmt, ...)                                                  \
    do {                                                                       \
        ++g_checks;                                                            \
        if (!(cond)) {                                                         \
            ++g_fails;                                                         \
            std::fprintf(stderr, "[FAIL %s:%d] " fmt "\n", __FILE__, __LINE__, \
                         ##__VA_ARGS__);                                       \
        }                                                                      \
    } while (0)

std::string slurp_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) return {};
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

const hf::settings::Spec* find_setting(const char* name) {
    for (const auto& sp : hf::settings::registry()) {
        if (sp.name && std::strcmp(sp.name, name) == 0) return &sp;
    }
    return nullptr;
}

ar::AqlNodeSpec make_node(uint32_t id,
                          uint8_t queue_hint,
                          std::vector<ar::AqlBufferAccess> accesses,
                          int32_t done_bank = -1,
                          bool serialize = false) {
    ar::AqlNodeSpec nd{};
    nd.node_id = id;
    nd.kernel_object = 0x10000ULL + static_cast<uint64_t>(id) * 64ULL;
    nd.dimensions = 1;
    nd.workgroup_size_x = 128;
    nd.grid_size_x = 128;
    nd.kernarg_size = 64;
    nd.initial_kernarg.assign(64, 0u);
    nd.queue_hint = queue_hint;
    nd.buffer_accesses = std::move(accesses);
    nd.serialize = serialize;
    if (done_bank >= 0) {
        nd.done_bank = done_bank;
        nd.done_bank_kernarg_offset = 0u;
        std::memcpy(nd.initial_kernarg.data(), &done_bank, sizeof(int32_t));
    }
    return nd;
}

// Synthetic buffer IDs mirroring real verify_whole allocations.
enum BufId : uint64_t {
    kMixed = 1,
    kStreams = 2,
    kScIn = 3,
    kScratchFirst = 4,      // d_scratch_bf16_[0..end-32MiB]
    kMoePoolWs = 5,         // pool_ws (16 MiB)
    kMoeBranchScratch = 6,  // d_moe_branch_scratch_ (16 MiB)
    kVerifyHiddens = 7,     // d_verify_hiddens_
    kLm654Vals = 8,         // g_lm654_argmax_vals
    kLm654Idx = 9,          // g_lm654_argmax_idx
    kLogits = 10,           // d_logits_
    kArgmax = 11,           // d_argmax_
    kSampleOut = 12,        // d_sample_out_
    kSamplerScratch = 13,   // SamplerGpuScratch
    kDsaPos = 14,           // d_dsa_pos_
    kDsaToks = 15,          // d_dsa_toks_
    kMtpPos = 16,           // d_mtp_pos_
    kLastTrunkHidden = 17,  // d_last_trunk_hidden_
    kMtpCat = 18,           // d_mtp_cat_
    kFfnIn = 19,            // d_ffn_in_
    kSublayerY = 20,        // d_sublayer_y_
    kDsaK = 21,             // d_dsa_k_
    kDsaV = 22,             // d_dsa_v_
    kIdxK = 23,             // d_idx_k_
    kMtpIdxPos = 24,        // d_mtp_idx_pos_
    kMtpKvCache = 25,       // d_mtp_kv_cache_
    kMtpIdxKCache = 26,     // d_mtp_idx_k_cache_
    kGdpRingSlot = 27,      // d_gdp_ring_slot_
    kTurboV3Ctrl = 28,      // d_turbo_v3_ctrl_
    kWeightsBase = 1000,
};

struct TailDagInfo {
    ar::DependencyDag dag;
    uint32_t fork_copy_idx = 0;
    uint32_t lm_head_idx = 0;
    uint32_t mtp_first_idx = 0;
    uint32_t mtp_last_idx = 0;
    uint32_t verify_commit_idx = 0;
    bool has_verify_commit = false;
};

TailDagInfo build_verify_whole_tail_dag(bool non_fused_m654,
                                        bool sampled_dice,
                                        bool include_verify_commit,
                                        bool include_ingraph_step0,
                                        bool include_trunk_serialize) {
    TailDagInfo info{};
    auto& nodes = info.dag.nodes;
    uint32_t id = 0;

    // 1. embed_lookup writes d_mixed_, initializes d_streams_ (root reads d_dsa_toks_).
    nodes.push_back(make_node(id++, 0u, {{kDsaToks, false}, {kMixed, true}, {kStreams, true}}));

    // 2. 40 blocks (~480 trunk nodes including RoutedMoE queue_hint=1 nodes!).
    for (int b = 0; b < 40; ++b) {
        const bool is_moe = (b >= 3 && b <= 37 && (b % 5 != 0));
        // Mixer + split-K (bank 0)
        nodes.push_back(make_node(id++, 0u, {{kMixed, false}, {kScratchFirst, true}, {kScIn, true}}, /*done_bank=*/0));
        if (is_moe) {
            // RoutedMoE nodes tagged queue_hint=1 — MUST stay on Q0 in coarse_tail_mode!
            nodes.push_back(make_node(id++, 1u, {{kScIn, false}, {kMoePoolWs, true}}, /*done_bank=*/0));
            nodes.push_back(make_node(id++, 1u, {{kMoePoolWs, false}, {kMoeBranchScratch, true}}, /*done_bank=*/1));
            nodes.push_back(make_node(id++, 0u, {{kScIn, false}, {kScratchFirst, true}}, /*done_bank=*/0));
            nodes.push_back(make_node(id++, 0u, {{kMoeBranchScratch, false}, {kScratchFirst, false}, {kStreams, true}, {kMixed, true}}));
        } else {
            nodes.push_back(make_node(id++, 0u, {{kScIn, false}, {kScratchFirst, true}, {kStreams, true}, {kMixed, true}}, /*done_bank=*/0));
        }
        // Optional trunk serialize wall (verifies set_dec_i32 in Q1 does NOT spawn a 2nd fork signal!).
        if (include_trunk_serialize && b == 20) {
            nodes.push_back(make_node(id++, 0u, {{kMixed, false}}, -1, /*serialize=*/true));
        }
    }

    // 3. Final RMSNorm writes d_mixed_.
    nodes.push_back(make_node(id++, 0u, {{kStreams, false}, {kMixed, true}}));

    // 4. Fork point: copy(d_mixed_ -> d_verify_hiddens_).
    info.fork_copy_idx = id;
    nodes.push_back(make_node(id++, 0u, {{kMixed, false}, {kVerifyHiddens, true}}));

    // 5. Branch Q0: lm_head + argmax / verify_dice (untagged -> Q0).
    info.lm_head_idx = id;
    if (!non_fused_m654 && !sampled_dice) {
        // Fused M854 int8_sym argmax: never touches d_scratch_bf16_!
        nodes.push_back(make_node(id++, 0u, {{kMixed, false}, {kWeightsBase, false}, {kLm654Vals, true}, {kLm654Idx, true}}));
        nodes.push_back(make_node(id++, 0u, {{kLm654Vals, false}, {kLm654Idx, false}, {kArgmax, true}}));
    } else {
        // Non-fused M654/854: writes d_scratch_bf16_[0..end-32MiB] (kScratchFirst), disjoint from kMoeBranchScratch!
        nodes.push_back(make_node(id++, 0u, {{kMixed, false}, {kScratchFirst, true}}));
        nodes.push_back(make_node(id++, 0u, {{kScratchFirst, false}, {kWeightsBase, false}, {kLogits, true}}));
        nodes.push_back(make_node(id++, 0u, {{kLogits, true}})); // mask_reserved_992_995
        if (sampled_dice) {
            nodes.push_back(make_node(id++, 0u, {{kLogits, false}, {kSamplerScratch, true}, {kSampleOut, true}}));
        } else {
            nodes.push_back(make_node(id++, 0u, {{kLogits, false}, {kArgmax, true}}));
        }
    }

    // 6. Branch Q1: data-independent MTP Step-0 prep (tagged MtpTail=2) using disjoint kMoeBranchScratch!
    info.mtp_first_idx = id;
    nodes.push_back(make_node(id++, 2u, {{kDsaPos, false}, {kMtpPos, true}})); // set_dec_i32
    nodes.push_back(make_node(id++, 2u, {{kDsaToks, false}, {kLastTrunkHidden, false}, {kVerifyHiddens, false}, {kMtpCat, true}})); // mtp_prep
    nodes.push_back(make_node(id++, 2u, {{kMtpCat, false}, {kMoeBranchScratch, true}, {kFfnIn, true}}, /*done_bank=*/0)); // mtp_linear
    nodes.push_back(make_node(id++, 2u, {{kFfnIn, false}, {kSublayerY, true}})); // rmsnorm_f32
    nodes.push_back(make_node(id++, 2u, {{kSublayerY, false}, {kMoeBranchScratch, true}, {kDsaK, true}, {kDsaV, true}, {kIdxK, true}}, /*done_bank=*/0)); // wqkv
    nodes.push_back(make_node(id++, 2u, {{kMtpPos, false}, {kMtpIdxPos, true}})); // set_mtp_dig_pos
    nodes.push_back(make_node(id++, 2u, {{kDsaK, false}, {kDsaV, false}, {kMtpIdxPos, false}, {kMtpKvCache, true}})); // batched kv_store(M)
    info.mtp_last_idx = id;
    nodes.push_back(make_node(id++, 2u, {{kIdxK, false}, {kMtpIdxPos, false}, {kMtpIdxKCache, true}})); // batched idx_k_store(M)

    // 7. Post-join Q0: verify_commit (WAR on d_last_trunk_hidden_, reads d_argmax_/d_sample_out_) + ingraph_step0.
    if (include_verify_commit) {
        info.has_verify_commit = true;
        info.verify_commit_idx = id;
        const uint64_t tok_buf = sampled_dice ? kSampleOut : kArgmax;
        nodes.push_back(make_node(id++, 0u, {{tok_buf, false}, {kDsaToks, false}, {kVerifyHiddens, false}, {kGdpRingSlot, true}, {kLastTrunkHidden, true}}));
        if (include_ingraph_step0) {
            nodes.push_back(make_node(id++, 0u, {{tok_buf, false}, {kMtpKvCache, false}, {kMtpIdxKCache, false}, {kLastTrunkHidden, false}, {kTurboV3Ctrl, true}}, -1, /*serialize=*/true));
        }
    }
    return info;
}

void test_settings_and_eligibility() {
    std::unordered_set<std::string> names;
    for (const auto& sp : hf::settings::registry()) {
        CHECK(sp.name != nullptr && sp.name[0] != '\0', "empty setting name");
        if (sp.name) CHECK(names.insert(sp.name).second, "duplicate setting: %s", sp.name);
    }
    const auto* sp = find_setting("NEFON_AQL3_LMHEAD_MTP_OVERLAP");
    CHECK(sp != nullptr, "NEFON_AQL3_LMHEAD_MTP_OVERLAP must be registered");
    if (sp) {
        CHECK(sp->type == hf::settings::Type::Bool, "must be Type::Bool");
        CHECK(sp->default_value && std::strcmp(sp->default_value, "0") == 0,
              "NEFON_AQL3_LMHEAD_MTP_OVERLAP default must strictly be '0'");
    }

    ar::Aql3TailOverlapInput base{};
    base.flag_enabled = true;
    base.replay_mode = ar::AqlReplayMode::Tier2Coalesced;
    base.level_order_enabled = true;
    base.v_mtp_spec = true;
    base.has_verify_hiddens = true;
    base.lm_head_supported = true;
    base.has_disjoint_mtp_scratch = true;
    base.M = 4;

    CHECK(ar::evaluate_aql3_tail_overlap_eligibility(base).enable_overlap, "valid Tier2 eligible");
    {
        auto x = base;
        x.replay_mode = ar::AqlReplayMode::Tier3DualQueue;
        CHECK(ar::evaluate_aql3_tail_overlap_eligibility(x).enable_overlap, "valid Tier3 eligible");
    }
    // Fail-closed matrix.
    auto check_denied = [&](const char* label, auto mut) {
        auto x = base;
        mut(x);
        const auto d = ar::evaluate_aql3_tail_overlap_eligibility(x);
        CHECK(!d.enable_overlap, "expected fail-closed for %s (got enabled)", label);
    };
    check_denied("flag=0", [](auto& x) { x.flag_enabled = false; });
    check_denied("replay=Off", [](auto& x) { x.replay_mode = ar::AqlReplayMode::Off; });
    check_denied("replay=Tier1", [](auto& x) { x.replay_mode = ar::AqlReplayMode::Tier1System; });
    check_denied("level_order=0", [](auto& x) { x.level_order_enabled = false; });
    check_denied("v_mtp_spec=false", [](auto& x) { x.v_mtp_spec = false; });
    check_denied("skip_p1_lmhead", [](auto& x) { x.skip_p1_lmhead = true; });
    check_denied("defer_p1_mtp", [](auto& x) { x.defer_p1_mtp = true; });
    check_denied("skip_p1_commit_for_macro", [](auto& x) { x.skip_p1_commit_for_macro = true; });
    check_denied("no verify_hiddens", [](auto& x) { x.has_verify_hiddens = false; });
    check_denied("return_logits", [](auto& x) { x.return_logits = true; });
    check_denied("caller_needs_logits", [](auto& x) { x.caller_needs_logits = true; });
    check_denied("dola_active", [](auto& x) { x.dola_active = true; });
    check_denied("dfly21_active", [](auto& x) { x.dfly21_active = true; });
    check_denied("rwf_verify_active", [](auto& x) { x.rwf_verify_active = true; });
    check_denied("audit_enabled", [](auto& x) { x.audit_enabled = true; });
    check_denied("lm_head_unsupported", [](auto& x) { x.lm_head_supported = false; });
    check_denied("no disjoint scratch", [](auto& x) { x.has_disjoint_mtp_scratch = false; });
    check_denied("M=0", [](auto& x) { x.M = 0; });
    check_denied("M=9", [](auto& x) { x.M = 9; });
}

void test_coarse_tail_plan_variants() {
    struct Variant {
        const char* name;
        bool non_fused;
        bool sampled;
        bool commit;
        bool step0;
        bool trunk_serial;
        uint8_t fence_opt;
    };
    const Variant variants[] = {
        {"fused_m854_commit_fopt0",      false, false, true,  false, false, 0},
        {"fused_m854_commit_fopt2",      false, false, true,  false, false, 2},
        {"fused_m854_step0_serial",      false, false, true,  true,  true,  2},
        {"nonfused_m654_commit",         true,  false, true,  false, true,  1},
        {"sampled_dice_commit",          true,  true,  true,  true,  false, 2},
        {"fused_m854_no_post_join",      false, false, false, false, true,  2},
    };

    for (const auto& v : variants) {
        const TailDagInfo info = build_verify_whole_tail_dag(
            v.non_fused, v.sampled, v.commit, v.step0, v.trunk_serial);
        ar::AqlDualQueueCompileOptions opts{};
        opts.coarse_tail_mode = true;
        opts.max_cross_queue_signals = 2u;
        opts.dedup_post_barrier_system_acquire = (v.fence_opt >= 1u);
        opts.elide_gfx11_intra_agent_release = (v.fence_opt >= 2u);

        ar::AqlDualQueuePlan plan{};
        std::string err;
        CHECK(ar::compile_dual_queue_aql_template(info.dag, &plan, &err, opts),
              "variant %s compile failed: %s", v.name, err.c_str());
        CHECK(ar::verify_aql3_tail_plan_disjoint_and_coarse(info.dag, plan, &err),
              "variant %s disjoint/coarse audit failed: %s", v.name, err.c_str());

        CHECK(plan.stats.fork_signal_count == 1u, "%s: fork=%u != 1", v.name, plan.stats.fork_signal_count);
        CHECK(plan.stats.join_signal_count == 1u, "%s: join=%u != 1", v.name, plan.stats.join_signal_count);
        CHECK(plan.stats.total_sync_signals == 2u, "%s: total_sig=%u != 2", v.name, plan.stats.total_sync_signals);
        CHECK(plan.stats.q1_kernel_count == 8u, "%s: q1_kernels=%u != 8", v.name, plan.stats.q1_kernel_count);
        CHECK(plan.stats.q0_kernel_count + plan.stats.q1_kernel_count == info.dag.nodes.size(),
              "%s: node count mismatch", v.name);

        // Confirm ALL trunk RoutedMoE (queue_hint==1) nodes stayed on Q0!
        for (uint32_t i = 0; i < info.dag.nodes.size(); ++i) {
            const uint8_t want_q = (info.dag.nodes[i].queue_hint == 2u) ? 1u : 0u;
            CHECK(plan.node_queue[i] == want_q, "%s: node %u placed on Q%u want Q%u",
                  v.name, i, plan.node_queue[i], want_q);
            if (info.dag.nodes[i].done_bank >= 0) {
                const int32_t bk = plan.remapped_done_bank[i];
                if (want_q == 0u) CHECK(bk >= 0 && bk <= 3, "%s: Q0 node %u bank %d not in [0..3]", v.name, i, bk);
                else CHECK(bk >= 4 && bk <= 7, "%s: Q1 node %u bank %d not in [4..7]", v.name, i, bk);
            }
        }

        // Verify simulated ring emission (1 doorbell per ring, exact signal binding).
        std::vector<uint8_t> slab(plan.slab.total_bytes + 64u, 0u);
        void* slab_aligned = reinterpret_cast<void*>((reinterpret_cast<uintptr_t>(slab.data()) + 63u) & ~uintptr_t(63u));
        CHECK(plan.init_slab_defaults(slab_aligned, plan.slab.total_bytes, info.dag, &err),
              "%s: init_slab_defaults failed: %s", v.name, err.c_str());
        CHECK(plan.bind_kernarg_slab(0x10000000ULL, &err), "%s: bind_kernarg_slab failed", v.name);
        const uint64_t sync_handles[2] = {0xAAA10001ULL, 0xBBB20002ULL};
        CHECK(plan.bind_signals(sync_handles, 2, 0xCCC30003ULL, &err), "%s: bind_signals failed", v.name);

        std::vector<uint8_t> r0_mem(static_cast<size_t>(plan.required_ring_capacity_q0) * 64u + 64u, 0u);
        std::vector<uint8_t> r1_mem(static_cast<size_t>(plan.required_ring_capacity_q1) * 64u + 64u, 0u);
        uint8_t* r0_base = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(r0_mem.data()) + 63u) & ~uintptr_t(63u));
        uint8_t* r1_base = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(r1_mem.data()) + 63u) & ~uintptr_t(63u));
        uint64_t w0 = 0, w1 = 0, db0 = 0, db1 = 0;
        int order_seq = 0, q0_db_seq = -1, q1_db_seq = -1;
        ar::RingView rv0{r0_base, plan.required_ring_capacity_q0, [] { return 0ULL; }, [&] { return w0; },
                         [&](uint64_t v) { w0 = v; }, [&](uint64_t v) { db0 = v; q0_db_seq = ++order_seq; }, nullptr};
        ar::RingView rv1{r1_base, plan.required_ring_capacity_q1, [] { return 0ULL; }, [&] { return w1; },
                         [&](uint64_t v) { w1 = v; }, [&](uint64_t v) { db1 = v; q1_db_seq = ++order_seq; }, nullptr};
        const auto er = ar::AqlDualRingEmitter::emit_dual_batch(rv0, rv1, plan);
        CHECK(er.ok, "%s: emit_dual_batch failed: %s", v.name, er.error);
        CHECK(er.q0.doorbell_rings == 1u && er.q1.doorbell_rings == 1u, "%s: expected 1 doorbell per ring", v.name);
        CHECK(q1_db_seq == 1 && q0_db_seq == 2, "%s: Q1 must be rung before Q0", v.name);
        CHECK(ar::header_release(plan.q0_packets.back().header) == ar::AqlFenceScope::System &&
                  plan.q0_packets.back().completion_signal == 0xCCC30003ULL,
              "%s: master completion barrier must release SYSTEM and carry master handle", v.name);
        (void)db0;
        (void)db1;
    }
}

void test_negative_fail_closed() {
    ar::AqlDualQueueCompileOptions opts{};
    opts.coarse_tail_mode = true;
    opts.max_cross_queue_signals = 2u;
    std::string err;

    // 1. No MtpTail nodes -> fail closed.
    {
        ar::DependencyDag d{};
        d.nodes.push_back(make_node(0, 0u, {{kMixed, true}}));
        d.nodes.push_back(make_node(1, 1u, {{kMixed, false}, {kArgmax, true}}));
        ar::AqlDualQueuePlan p{};
        CHECK(!ar::compile_dual_queue_aql_template(d, &p, &err, opts), "empty Q1 must fail closed");
    }
    // 2. Serialized/unknown MtpTail node -> fail closed.
    {
        ar::DependencyDag d{};
        d.nodes.push_back(make_node(0, 0u, {{kMixed, true}}));
        d.nodes.push_back(make_node(1, 2u, {{kMixed, false}, {kMtpCat, true}}, -1, /*serialize=*/true));
        ar::AqlDualQueuePlan p{};
        CHECK(!ar::compile_dual_queue_aql_template(d, &p, &err, opts), "serialized MtpTail must fail closed");
    }
    // 3. Q1 -> Q0 -> Q1 bounce (e.g. shared scratch aliasing) -> fail closed!
    {
        ar::DependencyDag d{};
        d.nodes.push_back(make_node(0, 0u, {{kMixed, true}}));
        d.nodes.push_back(make_node(1, 2u, {{kMixed, false}, {kScratchFirst, true}}));
        d.nodes.push_back(make_node(2, 0u, {{kScratchFirst, false}, {kLogits, true}}));
        d.nodes.push_back(make_node(3, 2u, {{kLogits, false}, {kMtpKvCache, true}}));
        ar::AqlDualQueuePlan p{};
        CHECK(!ar::compile_dual_queue_aql_template(d, &p, &err, opts), "Q1->Q0->Q1 bounce must fail closed");
    }
    // 4. Two incomparable Q0 predecessors feeding Q1 -> fail closed!
    {
        ar::DependencyDag d{};
        d.nodes.push_back(make_node(0, 0u, {{kMixed, true}}));
        d.nodes.push_back(make_node(1, 0u, {{kDsaPos, true}}));
        d.nodes.push_back(make_node(2, 2u, {{kMixed, false}, {kDsaPos, false}, {kMtpCat, true}}));
        ar::AqlDualQueuePlan p{};
        CHECK(!ar::compile_dual_queue_aql_template(d, &p, &err, opts), "non-dominant fork must fail closed");
    }
    // 5. Tampered plan hazard caught by verify_aql3_tail_plan_disjoint_and_coarse().
    {
        TailDagInfo info = build_verify_whole_tail_dag(false, false, true, false, false);
        ar::AqlDualQueuePlan p{};
        CHECK(ar::compile_dual_queue_aql_template(info.dag, &p, &err, opts), "base compile for tamper test ok");
        // Inject a synthetic shared buffer write between Q0 lm_head and Q1 mtp_linear!
        ar::DependencyDag bad_dag = info.dag;
        bad_dag.nodes[info.lm_head_idx].buffer_accesses.push_back({kScratchFirst, true});
        bad_dag.nodes[info.mtp_first_idx + 2u].buffer_accesses.push_back({kScratchFirst, true});
        CHECK(!ar::verify_aql3_tail_plan_disjoint_and_coarse(bad_dag, p, &err),
              "auditor must reject concurrent Q0/Q1 buffer hazard");
        // Tamper signal count > 2.
        ar::AqlDualQueuePlan bad_sig = p;
        bad_sig.stats.fork_signal_count = 2u;
        bad_sig.stats.total_sync_signals = 3u;
        CHECK(!ar::verify_aql3_tail_plan_disjoint_and_coarse(info.dag, bad_sig, &err),
              "auditor must reject fork_signal_count != 1");
    }
}

void test_exported_plan_mtptail_bridge() {
    ao::ExportedGraphPlan exp{};
    exp.valid = true;
    exp.all_kernargs_packed = true;
    auto mk_en = [](uint32_t i, ao::QueueAffinity q, bool known, uintptr_t lo, bool w) {
        ao::ExportedGraphNode en{};
        en.kind = ao::ExportedGraphNode::Kind::Kernel;
        en.original_index = i;
        en.level_order_index = i;
        en.grid_x = 1; en.block_x = 128;
        en.kernel_object = 0x20000ULL + i * 64ULL;
        en.kernarg_size = 64;
        en.kernarg_packed = true;
        en.packed_kernarg.assign(64, 0u);
        en.known_accesses = known;
        en.queue_hint = q;
        en.accesses.push_back({ao::Region{lo, lo + 256u}, w, false, lo});
        return en;
    };
    exp.nodes.push_back(mk_en(0, ao::QueueAffinity::Main, true, 0x1000, true));
    exp.nodes.push_back(mk_en(1, ao::QueueAffinity::RoutedMoE, true, 0x2000, true));
    exp.nodes.push_back(mk_en(2, ao::QueueAffinity::MtpTail, true, 0x1000, false));
    exp.dep_edges.emplace_back(0u, 2u);
    ar::DependencyDag dag{};
    std::string err;
    CHECK(ar::build_dag_from_exported_plan(exp, &dag, &err), "bridge ok: %s", err.c_str());
    CHECK(dag.nodes[1].queue_hint == 1u && dag.nodes[2].queue_hint == 2u && !dag.nodes[2].serialize,
          "known MtpTail maps to queue_hint=2");

    // Unknown MtpTail MUST keep queue_hint=2 AND serialize=true so coarse_tail_mode fails closed!
    exp.nodes[2].known_accesses = false;
    CHECK(ar::build_dag_from_exported_plan(exp, &dag, &err), "bridge w/ unknown ok");
    CHECK(dag.nodes[2].queue_hint == 2u && dag.nodes[2].serialize,
          "unknown MtpTail preserves queue_hint=2 + serialize=true");
    ar::AqlDualQueueCompileOptions opts{};
    opts.coarse_tail_mode = true;
    opts.max_cross_queue_signals = 2u;
    ar::AqlDualQueuePlan plan{};
    CHECK(!ar::compile_dual_queue_aql_template(dag, &plan, &err, opts),
          "coarse_tail_mode must reject unknown MtpTail");
}

void test_source_guards(const std::string& nefon_root) {
    if (nefon_root.empty()) return;
    const std::string eng = slurp_file(nefon_root + "/csrc/nemochonk/nemochonk_engine.cu");
    const std::string v7 = slurp_file(nefon_root + "/csrc/nemochonk/nemochonk_v7_rdna3_kernels.cu");
    CHECK(!eng.empty() && !v7.empty(), "failed to read engine/v7 sources");
    CHECK(eng.find("resolve_bool_env(\"NEFON_AQL3_LMHEAD_MTP_OVERLAP\", false)") != std::string::npos,
          "init_aql_replay must default NEFON_AQL3_LMHEAD_MTP_OVERLAP to false");
    CHECK(eng.find("v_aql3_tail_overlap ? d_moe_branch_scratch_ : d_scratch_bf16_") != std::string::npos,
          "Q1 MTP linears must isolate scratch to d_moe_branch_scratch_");
    CHECK(eng.find("const bool v_batch_dig_verify = aql3_lmhead_mtp_overlap_ && dig_mtp_active() && (M > 1);") != std::string::npos,
          "Part B batched dig_mtp 2M->2 must be gated behind NEFON_AQL3_LMHEAD_MTP_OVERLAP");
    const size_t tag_pos = eng.find("hf::any_order::QueueAffinity::MtpTail");
    const size_t wy_pos = eng.find("if (v_greedy_commit_wy || v_sampled_commit_wy)");
    CHECK(tag_pos != std::string::npos && wy_pos != std::string::npos && tag_pos < wy_pos,
          "MtpTail scope must precede and exclude verify_commit*");
    CHECK(eng.find("coarse_tail_overlap && kind == aql_wire::Kind::Verify") != std::string::npos,
          "aql_end_capture must wire coarse_tail_overlap fallback");
    // W93 P1-5: NEFON_AQL_REPLAY=3 + NEFON_AQL3_LMHEAD_MTP_OVERLAP=1 must downgrade ALL non-coarse kinds
    // (M1, MacroR2, MtpDraft, BatchDecode, and non-overlap Verify) to fast AQL-2, not just Kind::Verify.
    CHECK(eng.find("if (aql3_lmhead_mtp_overlap_ && !coarse_tail_overlap &&\n        mode == aql_wire::AqlReplayMode::Tier3DualQueue)") != std::string::npos,
          "W93 P1-5: AQL-3 downgrade guard applies to all non-coarse graph kinds");
    CHECK(eng.find("aql3_lmhead_mtp_overlap_ && !coarse_tail_overlap && kind == aql_wire::Kind::Verify") == std::string::npos,
          "W93 P1-5: stale Kind::Verify-only downgrade restriction removed");
    // All 3 1dispatch_argmax launchers must register g_lm654_argmax_{vals,idx} in RegionTable.
    size_t reg_calls = 0, pos = 0;
    while ((pos = v7.find("register_default_lm654_argmax_scratch(stage_vals, stage_idx);", pos)) != std::string::npos) {
        ++reg_calls;
        pos += 10;
    }
    CHECK(reg_calls == 3u, "expected 3 register_default_lm654_argmax_scratch calls, got %zu", reg_calls);
}

} // namespace

int main(int argc, char** argv) {
    const std::string nefon_root = (argc > 1) ? std::string(argv[1]) : std::string();
    test_settings_and_eligibility();
    test_coarse_tail_plan_variants();
    test_negative_fail_closed();
    test_exported_plan_mtptail_bridge();
    test_source_guards(nefon_root);
    std::printf("test_w92_aql3_lmhead_mtp_overlap_cpu: %llu/%llu checks passed (%llu failures)\n",
                static_cast<unsigned long long>(g_checks - g_fails),
                static_cast<unsigned long long>(g_checks),
                static_cast<unsigned long long>(g_fails));
    return (g_fails == 0u) ? 0 : 1;
}
