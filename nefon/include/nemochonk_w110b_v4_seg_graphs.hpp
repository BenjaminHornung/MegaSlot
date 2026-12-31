#pragma once

// ============================================================================
// Wave-110 Track B: V4 Segmented XTX HIP Graphs Planner, Eligibility, & Keys
//
// Pure C++20 header (zero HIP/CUDA dependencies) shared by nemochonk_engine.cu
// and CPU ASan+UBSan unit tests.
//
// Design goals:
//   1. Unlock deterministic, fail-closed per-segment HIP graph capture/replay
//      for V4 decode (M=1) and verify (M=2..8) across the 8 DSA layers when
//      pro7_remote(past_len + M) is active (> HOT=131K) or on 8M pageable.
//   2. Cover ALL pure-GPU intervals between Pro VII host RPCs:
//        - 9 non-pair GDP segments (24 blocks)
//        - 8 single non-pair-grouped GDP blocks when V4 is skipped (effort=none)
//        - 8 V4 pair stages (Stage 0 w/ ps==0 gate, Stage 1, fused c2_r3 + GDP m=3
//          Stage 13, Stage 2)
//        - 8 DSA blocks' Pre-Pro7 (Shortcut-MoE pre-dispatch + QKV/Idx proj +
//          _dpos KV/Idx stores) AND Post-Pro7 (W_O + SharedExp + 512E MoE /
//          LC-dMoE + WideRes write)
//        - Post-trunk tail (verify_hiddens/last_trunk_hidden + LeapStep +
//          LM-head + mask + argmax)
//   3. Strictly fail-closed fallback to eager whenever any dynamic/unsupported
//      feature (macro halt escape mid-segment, tree verify, audit dumper,
//      unsupported M, cycle/tombstone masks, etc.) is active.
// ============================================================================

#include <algorithm>
#include <array>
#include <cstdint>
#include <string_view>
#include <vector>

namespace hf {
namespace nemochonk {
namespace w110b_v4_seg {

inline constexpr int kCoreV7NumBlocks = 40;
inline constexpr int kCoreV7NumPairs  = 8;
inline constexpr int kMaxSegGraphM    = 8;

inline constexpr std::array<int, kCoreV7NumPairs> kPairGdpBlocks = {
    2, 6, 11, 16, 21, 26, 31, 35
};
inline constexpr std::array<int, kCoreV7NumPairs> kPairDsaBlocks = {
    3, 7, 12, 17, 22, 27, 32, 36
};

inline constexpr int pair_slot_for_gdp_block(int b) noexcept {
    for (int i = 0; i < kCoreV7NumPairs; ++i) {
        if (kPairGdpBlocks[static_cast<size_t>(i)] == b) return i;
    }
    return -1;
}

inline constexpr int pair_slot_for_dsa_block(int b) noexcept {
    for (int i = 0; i < kCoreV7NumPairs; ++i) {
        if (kPairDsaBlocks[static_cast<size_t>(i)] == b) return i;
    }
    return -1;
}

// ---------------------------------------------------------------------------
// 1. Top-Level Segmented Graph Eligibility (M=1 decode & M=2..8 verify)
// ---------------------------------------------------------------------------
struct V4SegGraphEligibilityInput {
    bool seg8m_graphs_enabled         = false;
    bool v4_seg_graphs_enabled        = false; // NEFON_V4_SEGMENT_GRAPHS (default 1 when NEFON_8M_SEGMENT_GRAPHS=1)
    bool pageable_8m_runtime_active   = false;
    bool pro7_remote                  = false;
    bool v4_loop_enabled              = false;
    bool v4_prefill_k1_bypass         = false;
    bool save_spec_hist               = false;
    bool gdp_wy_shadow_single_active  = false; // gdp_wy_shadow_active_ && !gdp_wy_shadow_batch_only_
    bool decode_bucket_prof_enabled   = false;
    bool moe_trunk_gpu_direct         = true;
    bool audit_dumper_enabled         = false;
    bool cder_dynamic_active          = false;
    bool do_dbg                       = false;
    bool kv_prefetch_active           = false;
    bool prof_this_chunk              = false;
    bool mflashkv_enabled             = false;
    bool mflashkv_async_lookahead     = false;
    bool eg_looper_enabled            = false;
    bool gdp_spectral_anchor_armed    = false;
    bool dsa_cycle_span_mask_armed    = false;
    bool dsa_tool_tombstone_armed     = false;
    bool has_cancel_check             = false;
    bool active_tree_verify           = false;
    bool has_mm_overrides             = false;
    bool in_v4_macro_r2               = false; // dynamic macro escape mid-segment -> fail closed
    int  M                            = 0;
    int  verify_buf_rows              = 8;
    int  v4_scratch_rows              = 8;
};

struct V4SegGraphEligibilityResult {
    bool        eligible = false;
    const char* reason   = "ok";
};

inline constexpr V4SegGraphEligibilityResult evaluate_v4_seg_graphs_eligible(
    const V4SegGraphEligibilityInput& in) noexcept
{
    if (!in.seg8m_graphs_enabled) return {false, "seg8m_disabled"};
    if (in.v4_loop_enabled && !in.v4_seg_graphs_enabled) return {false, "v4_seg_disabled"};
    if (!in.pageable_8m_runtime_active && !(in.v4_seg_graphs_enabled && in.pro7_remote)) {
        return {false, "neither_pageable8m_nor_pro7"};
    }
    if (in.v4_prefill_k1_bypass) return {false, "v4_prefill_k1_bypass"};
    const int max_m = std::min(in.verify_buf_rows, kMaxSegGraphM);
    if (in.M < 1 || in.M > max_m) return {false, "m_out_of_range"};
    if (in.v4_loop_enabled && in.M > in.v4_scratch_rows) return {false, "m_exceeds_v4_scratch"};
    if (in.save_spec_hist && in.v4_loop_enabled && in.gdp_wy_shadow_single_active) {
        return {false, "v4_wy_shadow_conflict"};
    }
    if (in.decode_bucket_prof_enabled) return {false, "decode_bucket_prof"};
    if (!in.moe_trunk_gpu_direct) return {false, "moe_not_gpu_direct"};
    if (in.audit_dumper_enabled) return {false, "audit_dumper"};
    if (in.cder_dynamic_active) return {false, "cder_dynamic"};
    if (in.do_dbg) return {false, "debug_blocks"};
    if (in.kv_prefetch_active) return {false, "kv_prefetch"};
    if (in.prof_this_chunk) return {false, "prof_chunk"};
    if (in.mflashkv_enabled && !in.mflashkv_async_lookahead) return {false, "mflashkv_sync"};
    if (in.eg_looper_enabled) return {false, "eg_looper"};
    // Wave-111C: when v4_seg_graphs_enabled==true, gdp_spectral_anchor uses fixed boot-allocated
    // device pointers (keyed in Seg8mGraphKey/Seg8mV4PairGraphKey) and cancel_check is polled at
    // every segment/pair boundary in forward_chunk, so neither needs to force eager collapse!
    if (in.gdp_spectral_anchor_armed && !in.v4_seg_graphs_enabled) return {false, "spectral_anchor"};
    if (in.dsa_cycle_span_mask_armed) return {false, "cycle_span_mask"};
    if (in.dsa_tool_tombstone_armed) return {false, "tool_tombstone"};
    if (in.has_cancel_check && !in.v4_seg_graphs_enabled) return {false, "cancel_check"};
    if (in.active_tree_verify) return {false, "tree_verify"};
    if (in.has_mm_overrides) return {false, "mm_overrides"};
    if (in.in_v4_macro_r2) return {false, "macro_r2_dynamic"};
    return {true, "ok"};
}

// ---------------------------------------------------------------------------
// 1b. Dual-GPU XTX Mid-MoE || Pro VII Op 2 / Op 9 Async Overlap Eligibility
// ---------------------------------------------------------------------------
// On all 8 DSA blocks (3,7,12,17,22,27,32,36), Shortcut-MoE reads d_sc_in_
// (already computed before DSA) and writes d_routed_out_ / d_v4_routed_out_
// with ZERO data dependency on Pro VII's d_dsa_attn_out_. Enqueuing Mid-MoE
// right after cudaEventRecord(ev_pro7_q_ready_) and syncing only the event
// hides ~350-450 us (m=1 512E MoE) and ~150-180 us (m=2,3 LC-dMoE) behind
// Pro VII's 592 us Op 2 / 199 us Op 9 RPCs (~6.0-7.0 ms/round saved).
struct V4SegMoeOverlapEligibilityInput {
    bool overlap_enabled         = false;
    bool is_moe                  = false;
    bool v4_skip_ffn             = false;
    bool need_routed_finish      = false; // m=1 full 512E MoE + routed_up
    bool v4_speed_lc_m2          = false; // m=2,3 LC-dMoE + routed_up
    int  pro7_hot_end            = 0;     // must be 0 so no local XTX prefix merge aliases d_scratch_bf16_
    bool has_ev_q_ready          = false;
    bool stream_capturing        = false;
    bool moe_trunk_gpu_direct    = true;
    bool has_d_moe_branch_scratch = false;
};

inline constexpr V4SegGraphEligibilityResult evaluate_v4_seg_moe_overlap_eligible(
    const V4SegMoeOverlapEligibilityInput& in) noexcept
{
    if (!in.overlap_enabled) return {false, "overlap_disabled"};
    if (!in.is_moe) return {false, "not_moe"};
    if (in.v4_skip_ffn) return {false, "skip_ffn"};
    if (!in.need_routed_finish && !in.v4_speed_lc_m2) return {false, "no_routed_work"};
    if (in.pro7_hot_end != 0) return {false, "hot_prefix_merge_active"};
    if (!in.has_ev_q_ready) return {false, "no_event"};
    if (in.stream_capturing) return {false, "stream_capturing"};
    if (!in.moe_trunk_gpu_direct) return {false, "moe_not_gpu_direct"};
    return {true, "ok"};
}

// ---------------------------------------------------------------------------
// 1c. Live /health & /api/stats Telemetry Snapshot (Zero-Blind-Flight Proof)
// ---------------------------------------------------------------------------
struct V4SegTelemetrySnapshot {
    bool        seg8m_enabled             = false;
    bool        v4_seg_enabled            = false;
    bool        moe_overlap_enabled       = false;
    bool        tail_ingraph_enabled      = false;
    bool        in_graph_staging_enabled  = false;
    uint64_t    hits                      = 0;
    uint64_t    misses                    = 0;
    const char* last_reject_reason        = "none";
    uint64_t    dsa_hits                  = 0;
    uint64_t    dsa_misses                = 0;
    const char* dsa_last_reject_reason    = "none";
    uint64_t    moe_overlap_launches      = 0;
    uint64_t    tail_ingraph_commits      = 0;
    uint64_t    tail_ingraph_step0        = 0;
    uint64_t    captures_total            = 0;
    uint64_t    launches_total            = 0;
    int         seg8m_captured            = 0;
    uint64_t    seg8m_launches            = 0;
    int         single_gdp_captured       = 0;
    uint64_t    single_gdp_launches       = 0;
    int         v4_pair_captured          = 0;
    uint64_t    v4_pair_launches          = 0;
    int         dsa_pre_captured          = 0;
    uint64_t    dsa_pre_launches          = 0;
    int         dsa_mid_moe_captured      = 0;
    uint64_t    dsa_mid_moe_launches      = 0;
    int         dsa_post_captured         = 0;
    uint64_t    dsa_post_launches         = 0;
    int         tail_captured             = 0;
    uint64_t    tail_launches             = 0;
};

// ---------------------------------------------------------------------------
// 2. Per-DSA-Block Pre-Pro7 / Post-Pro7 Segmented Graph Eligibility
// ---------------------------------------------------------------------------
struct V4SegDsaGraphEligibilityInput {
    bool seg_graphs_eligible      = false;
    bool v4_seg_graphs_enabled    = false;
    bool pro7_remote              = false;
    bool kv_native                = false;
    bool idx_native               = false;
    bool dsa_use_dpos             = false;
    bool has_d_dsa_pos            = false;
    bool has_indexer              = false;
    bool use_sparse               = false;
    bool is_k4v2                  = false;
    bool idx_int4                 = false;
    bool has_h_kv_pageable        = false;
    bool has_h_idx_pageable       = false;
    bool hsr_vram_only_dsa_mode   = false;
    bool batch_slab_mode          = false;
    bool has_batch_pkt            = false;
    bool has_per_head_alpha       = false;
    bool kv_logm_active           = false;
    bool audit_dumper_enabled     = false;
    bool active_tree_verify       = false;
    bool dsa_cycle_span_mask      = false;
    bool dsa_tool_tombstone       = false;
    bool kv_prefetch_active       = false;
    bool prof_chunk_active        = false;
    bool stream_capturing         = false;
    bool moe_trunk_gpu_direct     = true;
    bool in_v4_macro_r2           = false;
    bool has_dsa_qo_p2            = false;
    bool has_good_readers         = false;
    bool rqbalsa18_morphed        = false;
    bool page_balsa64_active      = false;
    bool pending_wr_armed         = false;
    int  M                        = 0;
    int  max_decode_m             = 8;
    int  total_pos                = 0;
    int  dsa_topk                 = 2048;
    int  qo                       = -1;
    int  idx_o                    = -1;
    int  num_indexer_layers       = 8;
    uint64_t kv_row_offset        = 0;
};

inline constexpr V4SegGraphEligibilityResult evaluate_v4_seg_dsa_graph_eligible(
    const V4SegDsaGraphEligibilityInput& in) noexcept
{
    if (!in.seg_graphs_eligible || !in.v4_seg_graphs_enabled) return {false, "seg_disabled"};
    if (!in.pro7_remote) return {false, "not_pro7_remote"};
    if (!in.kv_native || !in.idx_native) return {false, "not_native_8m"};
    if (!in.dsa_use_dpos || !in.has_d_dsa_pos) return {false, "no_dpos"};
    if (!in.has_indexer || !in.use_sparse) return {false, "not_sparse_indexer"};
    if (!in.is_k4v2 || !in.idx_int4) return {false, "unsupported_kv_format"};
    if (!in.has_h_kv_pageable || !in.has_h_idx_pageable) return {false, "null_host_pools"};
    if (in.hsr_vram_only_dsa_mode) return {false, "hsr_vram_only"};
    if (in.batch_slab_mode || in.has_batch_pkt) return {false, "batch_mode"};
    if (in.has_per_head_alpha || in.kv_logm_active) return {false, "alpha_or_logm"};
    if (in.audit_dumper_enabled || in.active_tree_verify) return {false, "audit_or_tree"};
    if (in.dsa_cycle_span_mask || in.dsa_tool_tombstone) return {false, "mask_or_tombstone"};
    if (in.kv_prefetch_active || in.prof_chunk_active) return {false, "prefetch_or_prof"};
    if (in.stream_capturing) return {false, "already_capturing"};
    if (!in.moe_trunk_gpu_direct) return {false, "moe_not_gpu_direct"};
    if (in.in_v4_macro_r2 || in.has_dsa_qo_p2 || in.has_good_readers) return {false, "macro_r2_p0b"};
    if (in.rqbalsa18_morphed || in.page_balsa64_active) return {false, "side_index_active"};
    if (in.pending_wr_armed) return {false, "pending_wr_fold_armed"};
    if (in.M < 1 || in.M > in.max_decode_m || in.M > kMaxSegGraphM) return {false, "m_out_of_range"};
    if (in.total_pos <= in.dsa_topk) return {false, "dense_ctx"};
    if (in.qo < 0 || in.idx_o != in.qo || in.idx_o >= in.num_indexer_layers) return {false, "layer_mismatch"};
    if (in.kv_row_offset != 0ull) return {false, "nonzero_row_offset"};
    return {true, "ok"};
}

// ---------------------------------------------------------------------------
// 3. Fused Combine(m=2) + Reentry(m=3) inside V4 Pair Stage 13
// ---------------------------------------------------------------------------
struct V4SegC2R3FuseInput {
    bool cert_skip_pair_ok      = false;
    bool v4_bank_bf16           = false;
    bool pass_bank_bf16_mode    = false;
    bool wide_res_fp24          = false;
    bool is_last_pass           = false;
    int  micro_pass             = 0;
    int  eff_k_micro            = 2;
    bool restore_rows           = false;
    bool fused_bf16_mask_wr     = false;
    bool halt_gate_ok           = false;
    bool p_disjoint_planes      = false;
    bool mixed_disjoint_all     = false;
    bool v4_fuse_reentry        = false;
    bool has_m3_bank            = false;
    bool pair_graph_on          = false;
    bool v4_seg_graphs_enabled  = false;
};

inline constexpr bool v4_seg_can_fuse_c2_r3(const V4SegC2R3FuseInput& in) noexcept {
    // Allow c2_r3 fusion either when pair_graph_on==false (legacy whole-pass/eager) OR
    // when pair_graph_on==true && v4_seg_graphs_enabled==true (W110-B fused Stage 13).
    if (in.pair_graph_on && !in.v4_seg_graphs_enabled) return false;
    return !in.cert_skip_pair_ok &&
           in.v4_bank_bf16 && in.pass_bank_bf16_mode && in.wide_res_fp24 &&
           !in.is_last_pass && (in.micro_pass == 2) && (in.eff_k_micro >= 3) &&
           (!in.restore_rows || in.fused_bf16_mask_wr) && !in.halt_gate_ok &&
           in.p_disjoint_planes && in.mixed_disjoint_all && in.v4_fuse_reentry &&
           in.has_m3_bank;
}

// ---------------------------------------------------------------------------
// 4. Structural Graph Cache Keys & Invalidation Snapshot
// ---------------------------------------------------------------------------
struct V4SegInvalidationSnapshot {
    int         lora_variant          = -1;
    bool        has_think_ptr         = false;
    uint64_t    v4_class_hi           = 0;
    uint64_t    v4_class_lo           = 0;
    uint64_t    decensor_hi           = 0;
    uint64_t    decensor_lo           = 0;
    bool        decensor_in_think     = false;
    bool        hot_vram_tier_active  = false;
    const void* kv_native_ptr         = nullptr;
    const void* idx_native_ptr        = nullptr;

    bool operator==(const V4SegInvalidationSnapshot&) const = default;
};

inline bool v4_seg_graphs_need_invalidation(
    const V4SegInvalidationSnapshot& prev,
    const V4SegInvalidationSnapshot& cur) noexcept
{
    if (prev.lora_variant == -1) return false; // uninitialized sentinel
    return !(prev == cur);
}

struct V4SegDsaPreGraphKey {
    int         block_idx             = -1;
    int         M                     = 0;
    bool        save_spec_hist        = false;
    bool        dsa_read_only         = false;
    bool        in_v4_micro_m2        = false;
    bool        ro_skip_kv            = false;
    bool        need_idx_query        = false;
    int         v4_ffn_override       = 0;
    int         v4_speed_pair_slot    = -1;
    int         v4_speed_role         = 0;
    int         v4_capture_routes_slot = -1;
    int         v4_reuse_routes_slot  = -1;
    bool        v4_zero_copy_z1r1     = false;
    bool        v4_w80_fused          = false;
    bool        v4_w84_fused_m4       = false;
    int         v4_pair_mall_cache    = 0;
    int         lora_variant          = 0;
    bool        has_think_ptr         = false;
    bool        wide_res_fp24         = false;
    bool        has_decensor          = false;
    bool        decensor_in_think     = false;
    uint64_t    decensor_hi           = 0;
    uint64_t    decensor_lo           = 0;
    uint64_t    v4_class_hi           = 0;
    uint64_t    v4_class_lo           = 0;
    bool        kv_eden_unbiased      = false;
    bool        idx_int4              = false;
    bool        decode_f23_fusion     = false;
    bool        decode_fp8_multi      = false;
    const void* kv_cache_ptr          = nullptr;
    const void* idx_k_cache_ptr       = nullptr;
    const void* d_dsa_pos_ptr         = nullptr;
    const void* streams_ptr           = nullptr;
    const void* streams_hi_ptr        = nullptr;
    const void* streams_lo_ptr        = nullptr;
    // Wave-111C: in-graph pinned D2H staging of Q / IdxQ / W
    bool        in_graph_d2h          = false;
    const void* pro7_q_dst            = nullptr;
    const void* pro7_qi_dst           = nullptr;
    const void* pro7_w_dst            = nullptr;

    bool operator==(const V4SegDsaPreGraphKey&) const = default;
};

struct V4SegDsaMidMoeGraphKey {
    int         block_idx             = -1;
    int         M                     = 0;
    bool        save_spec_hist        = false;
    bool        in_v4_micro_m2        = false;
    int         v4_ffn_override       = 0;
    int         v4_speed_pair_slot    = -1;
    int         v4_speed_role         = 0;
    bool        v4_zero_copy_z1r1     = false;
    bool        v4_lc_use_silu        = false;
    bool        v4_w80_fused          = false;
    bool        v4_w84_fused_m4       = false;
    bool        v4_bridges_multicta   = false;
    int         v4_pair_mall_cache    = 0;
    bool        moe_w2_epilogue       = false;
    int         lora_variant          = 0;
    bool        has_think_ptr         = false;
    uint64_t    v4_class_hi           = 0;
    uint64_t    v4_class_lo           = 0;

    bool operator==(const V4SegDsaMidMoeGraphKey&) const = default;
};

struct V4SegDsaPostGraphKey {
    int         block_idx             = -1;
    int         M                     = 0;
    bool        save_spec_hist        = false;
    bool        in_v4_micro_m2        = false;
    int         v4_ffn_override       = 0;
    int         v4_speed_pair_slot    = -1;
    int         v4_speed_role         = 0;
    bool        v4_zero_copy_z1r1     = false;
    bool        v4_lc_use_silu        = false;
    bool        v4_w80_fused          = false;
    bool        v4_w84_fused_m4       = false;
    bool        v4_bridges_multicta   = false;
    int         v4_pair_mall_cache    = 0;
    bool        moe_w2_epilogue       = false;
    int         lora_variant          = 0;
    bool        has_think_ptr         = false;
    bool        wide_res_fp24         = false;
    bool        has_decensor          = false;
    bool        decensor_in_think     = false;
    uint64_t    decensor_hi           = 0;
    uint64_t    decensor_lo           = 0;
    uint64_t    v4_class_hi           = 0;
    uint64_t    v4_class_lo           = 0;
    const void* next_r1               = nullptr;
    const void* next_r2               = nullptr;
    const void* next_out1             = nullptr;
    const void* next_out2             = nullptr;
    const void* streams_ptr           = nullptr;
    const void* streams_hi_ptr        = nullptr;
    const void* streams_lo_ptr        = nullptr;
    // Wave-111C: Post-Pro7-Light (Mid-MoE overlapped) + in-graph pinned H2D of O
    bool        moe_overlapped        = false;
    bool        in_graph_h2d          = false;
    const void* pro7_o_src            = nullptr;

    bool operator==(const V4SegDsaPostGraphKey&) const = default;
};

struct V4SegTailGraphKey {
    int         M                     = 0;
    int         n_out                 = 1;
    bool        save_spec_hist        = false;
    bool        want_d_logits         = false;
    bool        has_argmax_out        = false;
    bool        fused_argmax          = false;
    bool        leapstep_active       = false;
    bool        v4_active_here        = false;
    bool        v4_macro_active       = false;
    bool        mtp_loaded            = false;
    bool        mtp_wideres_tap       = false;
    bool        mask_reserved_992_995 = false;
    int32_t     banned_tok            = -1;
    int32_t     banned_tok2           = -1;
    bool        lm_head_654_active    = false;
    bool        has_vocab_ema         = false;
    uint64_t    v4_class_hi           = 0;
    uint64_t    v4_class_lo           = 0;
    // Wave-111C: full in-graph sampled/greedy commit + MTP KV + DeltaLog + Step-0 MTP draft
    int         mtp_mode              = 0; // 0=plain, 1=mtp_kv, 2=greedy_commit, 5=sampled_commit_ring
    bool        deltalog_active       = false;
    bool        ingraph_nowait        = false;
    bool        dice_quota            = false;
    float       sample_temp           = 0.0f;
    int         sample_top_k          = 0;
    float       sample_top_p          = 0.0f;
    float       sample_min_p          = 0.0f;
    bool        ingraph_step0         = false;
    bool        step0_use_sl          = false;
    bool        step0_dice_16k        = false;
    bool        step0_dice_dh16_fix   = false;
    bool        step0_dice_next_seed  = false;
    bool        step0_mask_reserved   = false;
    bool        step0_nowait_dh16     = false;
    int32_t     step0_banned_tok      = -1;
    int32_t     step0_banned_tok2     = -1;
    int         step0_regime          = -1;
    int         lora_variant          = 0;
    bool        has_think_ptr         = false;

    bool operator==(const V4SegTailGraphKey&) const = default;
};

// ---------------------------------------------------------------------------
// 5. Pure-C++ 40-Block Schedule Planner & Coverage Verifier (for CPU tests)
// ---------------------------------------------------------------------------
enum class V4SegOpKind : uint8_t {
    GdpSegmentGraph = 0, // contiguous non-pair GDP blocks
    SingleGdpGraph  = 1, // single pair-start GDP block when V4 skipped (effort=none)
    V4PairGraph     = 2, // V4 pair (b, b+1) with micro_passes in [1..3]
    DsaBlockPro7    = 3, // standalone DSA block when V4 skipped (Pre-Pro7 + RPC + Post-Pro7)
    EagerBlock      = 4, // fallback eager execution
};

struct V4SegPlanStep {
    V4SegOpKind kind       = V4SegOpKind::EagerBlock;
    int         start_blk  = 0;
    int         end_blk    = 0; // exclusive
    int         micro_passes = 1;
    bool        graphed    = false;
};

struct V4SegPlanSummary {
    std::vector<V4SegPlanStep> steps;
    int gdp_blocks_graphed   = 0;
    int dsa_passes_graphed   = 0;
    int eager_blocks         = 0;
    int total_blocks_covered = 0;
};

inline V4SegPlanSummary build_v4_seg_block_plan(
    const V4SegGraphEligibilityInput& elig_in,
    bool v4_active_here,
    int  eff_k_micro,
    bool dsa_pro7_graphed)
{
    V4SegPlanSummary out{};
    const bool elig = evaluate_v4_seg_graphs_eligible(elig_in).eligible;
    const int k_micro = v4_active_here ? std::clamp(eff_k_micro, 1, 3) : 1;

    // Build boot-time seg8m_ranges_ (mirroring init_seg8m_graphs_if_enabled).
    struct Range { int s, e; };
    std::vector<Range> seg_ranges;
    auto is_boot_pair_start = [&](int idx) noexcept -> bool {
        return elig_in.v4_loop_enabled && (idx + 1 < kCoreV7NumBlocks) &&
               (pair_slot_for_gdp_block(idx) >= 0);
    };
    auto is_gdp_blk = [&](int idx) noexcept -> bool {
        return pair_slot_for_dsa_block(idx) < 0;
    };
    int bi = 0;
    while (bi < kCoreV7NumBlocks) {
        if (!is_gdp_blk(bi) || is_boot_pair_start(bi)) { ++bi; continue; }
        const int st = bi;
        while (bi < kCoreV7NumBlocks && is_gdp_blk(bi) && !is_boot_pair_start(bi)) ++bi;
        seg_ranges.push_back(Range{st, bi});
    }

    for (int b = 0; b < kCoreV7NumBlocks; ) {
        if (elig && is_gdp_blk(b)) {
            int found = -1;
            for (int si = 0; si < static_cast<int>(seg_ranges.size()); ++si) {
                if (seg_ranges[static_cast<size_t>(si)].s == b) { found = si; break; }
            }
            if (found >= 0) {
                const Range r = seg_ranges[static_cast<size_t>(found)];
                out.steps.push_back(V4SegPlanStep{V4SegOpKind::GdpSegmentGraph, r.s, r.e, 1, true});
                out.gdp_blocks_graphed += (r.e - r.s);
                out.total_blocks_covered += (r.e - r.s);
                b = r.e;
                continue;
            }
        }
        const bool do_v4_pair =
            v4_active_here && (b + 1 < kCoreV7NumBlocks) &&
            (pair_slot_for_gdp_block(b) >= 0) && (elig_in.M <= elig_in.v4_scratch_rows);
        if (do_v4_pair) {
            out.steps.push_back(V4SegPlanStep{V4SegOpKind::V4PairGraph, b, b + 2, k_micro, elig});
            if (elig) {
                out.gdp_blocks_graphed += k_micro; // GDP_b runs k_micro times graphed
                if (dsa_pro7_graphed) out.dsa_passes_graphed += k_micro;
            } else {
                out.eager_blocks += 2;
            }
            out.total_blocks_covered += 2;
            b += 2;
            continue;
        }
        if (elig && elig_in.v4_seg_graphs_enabled && is_gdp_blk(b)) {
            out.steps.push_back(V4SegPlanStep{V4SegOpKind::SingleGdpGraph, b, b + 1, 1, true});
            out.gdp_blocks_graphed += 1;
            out.total_blocks_covered += 1;
            ++b;
            continue;
        }
        if (elig && dsa_pro7_graphed && !is_gdp_blk(b)) {
            out.steps.push_back(V4SegPlanStep{V4SegOpKind::DsaBlockPro7, b, b + 1, 1, true});
            out.dsa_passes_graphed += 1;
            out.total_blocks_covered += 1;
            ++b;
            continue;
        }
        out.steps.push_back(V4SegPlanStep{V4SegOpKind::EagerBlock, b, b + 1, 1, false});
        out.eager_blocks += 1;
        out.total_blocks_covered += 1;
        ++b;
    }
    return out;
}

// ---------------------------------------------------------------------------
// 6. W109-D / W110-B step0-empty-eos effort=none [THINK] / [/THINK] Suppression
// ---------------------------------------------------------------------------
inline bool step0_empty_eos_suppresses_think(std::string_view effective_reasoning_effort) noexcept {
    if (effective_reasoning_effort.size() != 4) return false;
    auto low = [](char c) noexcept -> char {
        return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
    };
    return low(effective_reasoning_effort[0]) == 'n' &&
           low(effective_reasoning_effort[1]) == 'o' &&
           low(effective_reasoning_effort[2]) == 'n' &&
           low(effective_reasoning_effort[3]) == 'e';
}

inline void append_step0_empty_eos_biases(
    int32_t eos_tok_id,
    std::string_view effective_reasoning_effort,
    int64_t think_open_id,
    int64_t think_close_id,
    int vocab_size,
    std::vector<int32_t>& bias_ids,
    std::vector<float>& bias_vals)
{
    auto push_ban = [&](int64_t tid) {
        if (tid < 0 || tid >= static_cast<int64_t>(vocab_size)) return;
        const int32_t t32 = static_cast<int32_t>(tid);
        for (size_t i = 0; i < bias_ids.size(); ++i) {
            if (bias_ids[i] == t32) {
                bias_vals[i] = -1.0e9f;
                return;
            }
        }
        bias_ids.push_back(t32);
        bias_vals.push_back(-1.0e9f);
    };
    push_ban(eos_tok_id);
    if (step0_empty_eos_suppresses_think(effective_reasoning_effort)) {
        push_ban(think_open_id);
        push_ban(think_close_id);
    }
}

} // namespace w110b_v4_seg
} // namespace nemochonk
} // namespace hf
