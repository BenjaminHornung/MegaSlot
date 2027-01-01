#include "nemochonk_w126_a_router_m16_mtp.hpp"
#include "nemochonk_w125_b_specdepth_kvstash.hpp"
#include "exl3_dot2_m16_bounds.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace w126a = hf::nemochonk::w126a;
namespace w125b = hf::nemochonk::w125b;

static std::string read_file_text(const std::string& path) {
    std::ifstream ifs(path);
    assert(ifs.good() && "failed to open source file for audit");
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

// ============================================================================
// 1. Item 1: N48 Stage-1 Bug A (TVD=0 root_row_mask)
// ============================================================================
static void test_item1_root_row_mask() {
    // (a) Default solo / B=1 mask == 1u matches legacy (m > 0) for every row m >= 0.
    for (int m = 0; m < 40; ++m) {
        const bool legacy_draft = (m > 0);
        assert(w126a::router_row_is_draft(m, w126a::kDefaultSoloRootRowMask, 0.70f) == legacy_draft);
        // Flag-OFF / tau_draft >= 0.9999f: ALWAYS false regardless of mask (100% bit-identical).
        assert(!w126a::router_row_is_draft(m, w126a::kDefaultSoloRootRowMask, 1.0f));
        assert(!w126a::router_row_is_draft(m, 0u, 1.0f));
        assert(!w126a::router_row_is_draft(m, 0x1111u, 0.99995f));
    }
    assert(!w126a::router_row_is_draft(-1, 0u, 0.50f));

    // (b) B=4 uniform K=2 (M=12): root rows at {0, 3, 6, 9} -> 0x249.
    {
        const int32_t row_off[4] = {0, 3, 6, 9};
        const int32_t row_k[12]  = {0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2};
        const uint32_t m_off = w126a::compute_batch_root_row_mask(row_off, 4, 12);
        const uint32_t m_rk  = w126a::compute_root_row_mask_from_row_k(row_k, 12);
        assert(m_off == 0x249u);
        assert(m_rk == m_off);
        for (int m = 0; m < 12; ++m) {
            const bool expected_draft = (row_k[m] > 0);
            assert(w126a::router_row_is_draft(m, m_rk, 0.70f) == expected_draft);
        }
        assert(w126a::router_has_any_draft_row(12, m_rk));
    }

    // (c) B=4 uniform K=3 (M=16): root rows at {0, 4, 8, 12} -> 0x1111.
    {
        const int32_t row_off[4] = {0, 4, 8, 12};
        const int32_t row_k[16]  = {0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3};
        const uint32_t m_off = w126a::compute_batch_root_row_mask(row_off, 4, 16);
        const uint32_t m_rk  = w126a::compute_root_row_mask_from_row_k(row_k, 16);
        assert(m_off == 0x1111u);
        assert(m_rk == m_off);
        for (int m = 0; m < 16; ++m) {
            assert(w126a::router_row_is_draft(m, m_rk, 0.70f) == ((m % 4) != 0));
        }
        assert(w126a::router_has_any_draft_row(16, m_rk));
    }

    // (d) B=4 ragged K=(3, 1, 2, 0) -> row_off={0, 4, 6, 9}, M=10 -> mask = 0x251.
    {
        const int32_t row_off[4] = {0, 4, 6, 9};
        const int32_t row_k[10]  = {0, 1, 2, 3, 0, 1, 0, 1, 2, 0};
        const uint32_t m_off = w126a::compute_batch_root_row_mask(row_off, 4, 10);
        const uint32_t m_rk  = w126a::compute_root_row_mask_from_row_k(row_k, 10);
        assert(m_off == ((1u << 0) | (1u << 4) | (1u << 6) | (1u << 9)));
        assert(m_rk == m_off);
        for (int m = 0; m < 10; ++m) {
            assert(w126a::router_row_is_draft(m, m_rk, 0.70f) == (row_k[m] > 0));
        }
    }

    // (e) Compacted W125-B1 packet (b4_pair_compact_.active):
    //     Original B=4 K=(3, 3, 2, 1) -> row_off={0, 4, 8, 11}, M_full=13.
    //     Slots 0 and 2 are EASY; slots 1 (4 rows) and 3 (2 rows) are HARD -> M_hard=6.
    //     Compacted row_k_idx = {0, 1, 2, 3, 0, 1} -> root rows at {0, 4} -> 0x11!
    {
        const int32_t orig_off[4]  = {0, 4, 8, 11};
        const int32_t hard_rows[4] = {0, 4, 0, 2};
        const int32_t comp_rk[6]   = {0, 1, 2, 3, 0, 1};
        const uint32_t m_comp = w126a::compute_compacted_root_row_mask(orig_off, hard_rows, 4, 13);
        const uint32_t m_rk   = w126a::compute_root_row_mask_from_row_k(comp_rk, 6);
        assert(m_comp == ((1u << 0) | (1u << 4)));
        assert(m_rk == m_comp);
        assert(!w126a::router_row_is_draft(0, m_comp, 0.70f));
        assert(w126a::router_row_is_draft(1, m_comp, 0.70f));
        assert(w126a::router_row_is_draft(2, m_comp, 0.70f));
        assert(w126a::router_row_is_draft(3, m_comp, 0.70f));
        assert(!w126a::router_row_is_draft(4, m_comp, 0.70f));
        assert(w126a::router_row_is_draft(5, m_comp, 0.70f));
    }

    // (f) Plain batch decode (B=4, dk=0): ALL 4 rows are root rows -> 0xF, zero draft rows!
    {
        const uint32_t m_dec = w126a::compute_batch_decode_root_row_mask(4);
        assert(m_dec == 0xFu);
        assert(!w126a::router_has_any_draft_row(4, m_dec));
        for (int m = 0; m < 4; ++m) {
            assert(!w126a::router_row_is_draft(m, m_dec, 0.70f));
        }
    }

    // (g) MTP-1L draft_mtp_batch (root_row_mask == 0u): all n_act rows are draft rows when tau_draft < 0.9999f.
    assert(w126a::router_has_any_draft_row(4, 0u));
    assert(w126a::router_has_any_draft_row(1, 0u));
    assert(!w126a::router_has_any_draft_row(1, 1u));
    for (int m = 0; m < 4; ++m) {
        assert(w126a::router_row_is_draft(m, 0u, 0.70f));
        assert(!w126a::router_row_is_draft(m, 0u, 1.0f));
    }

    // (h) Graph-key isolation helper: 0u when tau_draft >= 0.9999f (zero extra captures), exact mask otherwise.
    assert(w126a::router_root_mask_graph_key(0x1111u, 1.0f) == 0u);
    assert(w126a::router_root_mask_graph_key(0x1111u, 0.70f) == 0x1111u);
}

// ============================================================================
// 2. Item 2: N48 Stage-1 Limit B (s_ids[256] 1-CTA fused router for M=16)
// ============================================================================
static void test_item2_fused_router_256() {
    // LDS budget fits comfortably inside 64 KiB/WGP.
    assert(w126a::kFusedRouterMaxPairs == 256);
    assert(w126a::kFusedRouterLdsBytes == 11268u);
    assert(w126a::kFusedRouterWssLdsBytes == 13572u);
    assert(w126a::kFusedRouterLdsBytes <= 16384u);
    assert(w126a::kFusedRouterWssLdsBytes <= 16384u);

    // Pair capacity gating.
    assert(w126a::fused_router_max_plan_pairs(false) == 128);
    assert(w126a::fused_router_max_plan_pairs(true) == 256);
    assert(w126a::fused_router_pairs_supported(16, 10, true));   // M=16, K=10 -> 160 <= 256
    assert(w126a::fused_router_pairs_supported(16, 16, true));   // M=16, K=16 -> 256 <= 256
    assert(!w126a::fused_router_pairs_supported(17, 16, true));  // 272 > 256 -> fail-closed
    assert(!w126a::fused_router_pairs_supported(16, 10, false)); // non-w100 capped at M<=8, pairs<=128
    assert(w126a::fused_router_pairs_supported(8, 10, false));

    // Simulate Stage 2 LDS-backed grouping on M=16 * K=10 = 160 pairs with >128 unique experts
    // AND repeated experts hitting max_group_m=8 overflow split into a second unique entry.
    constexpr int M = 16;
    constexpr int K = 10;
    constexpr int total_pairs = M * K; // 160
    constexpr int max_group_m = 8;
    constexpr int num_experts = 512;

    std::vector<int32_t> s_ids(total_pairs, -1);
    // 10 occurrences of expert 7 (must split into group of 8 + group of 2),
    // 3 pruned entries (-1), and 147 distinct unique experts (total unique = 149 > 128!).
    for (int i = 0; i < 10; ++i) s_ids[i] = 7;
    s_ids[10] = -1;
    s_ids[11] = -1;
    s_ids[12] = -1;
    for (int i = 13; i < total_pairs; ++i) {
        s_ids[i] = 100 + i; // 113..259 (all distinct, < 512)
    }

    // Run exact mirror of w81_router_topk_and_moe_plan_kernel safe_pairs > 128 Stage 2.
    std::vector<int32_t> u_e(256, -1), u_cnt(256, 0);
    std::vector<std::vector<int32_t>> u_pairs(256, std::vector<int32_t>(max_group_m, -1));
    int num_u = 0;
    for (int p = 0; p < total_pairs; ++p) {
        const int e = s_ids[p];
        if (e < 0 || e >= num_experts) continue;
        int found_u = -1;
        for (int u = 0; u < num_u; ++u) {
            if (u_e[u] == e && u_cnt[u] < max_group_m) {
                found_u = u;
                u_pairs[u][u_cnt[u]] = p;
                ++u_cnt[u];
                break;
            }
        }
        if (found_u < 0 && num_u < w126a::kFusedRouterMaxPairs) {
            u_e[num_u] = e;
            u_cnt[num_u] = 1;
            u_pairs[num_u][0] = p;
            ++num_u;
        }
    }
    assert(num_u == 149); // 2 groups for expert 7 + 147 singletons > 128!
    assert(u_e[0] == 7 && u_cnt[0] == 8);
    assert(u_e[1] == 7 && u_cnt[1] == 2);
    for (int k = 0; k < 8; ++k) assert(u_pairs[0][k] == k);
    assert(u_pairs[1][0] == 8 && u_pairs[1][1] == 9);
    int n1 = 0, nm = 0;
    for (int u = 0; u < num_u; ++u) {
        if (u_cnt[u] == 1) ++n1;
        if (u_cnt[u] >= 2) ++nm;
    }
    assert(n1 == 147);
    assert(nm == 2);
}

// ============================================================================
// 3. Item 3: NEFON_B4_MTP_ADAPTIVE_K3 & M=16 Invariants
// ============================================================================
static void test_item3_adaptive_k3_and_m16() {
    // (a) tau parser.
    assert(std::fabs(w126a::parse_k3_prob_tau(nullptr) - 0.60f) < 1e-6f);
    assert(std::fabs(w126a::parse_k3_prob_tau("") - 0.60f) < 1e-6f);
    assert(std::fabs(w126a::parse_k3_prob_tau("not_a_float") - 0.60f) < 1e-6f);
    assert(std::fabs(w126a::parse_k3_prob_tau("nan") - 0.60f) < 1e-6f);
    assert(std::fabs(w126a::parse_k3_prob_tau("0.72") - 0.72f) < 1e-6f);
    assert(std::fabs(w126a::parse_k3_prob_tau("-0.5") - 0.0f) < 1e-6f);
    assert(std::fabs(w126a::parse_k3_prob_tau("1.5") - 1.0f) < 1e-6f);

    // (b) Effective requested K promotion (flag OFF bit-identical).
    for (int k = 0; k <= 3; ++k) {
        assert(w126a::resolve_effective_batch_mtp_req_k(k, 4, false) == k);
    }
    assert(w126a::resolve_effective_batch_mtp_req_k(0, 4, true) == 0);
    assert(w126a::resolve_effective_batch_mtp_req_k(1, 4, true) == 1);
    assert(w126a::resolve_effective_batch_mtp_req_k(2, 4, true) == 3);
    assert(w126a::resolve_effective_batch_mtp_req_k(3, 4, true) == 3);
    assert(w126a::resolve_effective_batch_mtp_req_k(2, 6, true) == 2); // B>4 would exceed M=16

    // (c) Auto-raise verify_buf_rows_ >= 16.
    // Flag OFF + K=2 -> unchanged (7).
    assert(w126a::resolve_verify_buf_rows_for_bmtp(7, true, 4, 2, false, 17) == 7);
    // K=3 -> raised to 16.
    assert(w126a::resolve_verify_buf_rows_for_bmtp(7, true, 4, 3, false, 17) == 16);
    // Adaptive K=3 ON -> raised to 16.
    assert(w126a::resolve_verify_buf_rows_for_bmtp(7, true, 4, 2, true, 17) == 16);
    // Solo (B=1) or spec_verify OFF -> unchanged.
    assert(w126a::resolve_verify_buf_rows_for_bmtp(7, true, 1, 3, true, 17) == 7);
    assert(w126a::resolve_verify_buf_rows_for_bmtp(7, false, 4, 3, true, 17) == 7);
    // Never shrinks an already-larger verify_buf_rows_.
    assert(w126a::resolve_verify_buf_rows_for_bmtp(17, true, 4, 3, true, 17) == 17);

    // (d) Verify graph cache capacity: 1 / 128 / 256.
    assert(w126a::resolve_batch_verify_graph_cache_cap(false, false) == 1);
    assert(w126a::resolve_batch_verify_graph_cache_cap(false, true) == 1);
    assert(w126a::resolve_batch_verify_graph_cache_cap(true, false) == 128);
    assert(w126a::resolve_batch_verify_graph_cache_cap(true, true) == 256);

    // (e) Per-slot adaptive K=3 gating.
    {
        // Flag OFF -> passthrough, no promoted/held counts.
        const auto d_off = w126a::resolve_adaptive_k3_slot_k(3, false, true, 0.20f, 0.60f);
        assert(d_off.want_k == 3 && !d_off.promoted && !d_off.held_k2);

        // Flag ON, prob >= tau -> promoted to 3.
        const auto d_hi = w126a::resolve_adaptive_k3_slot_k(3, true, true, 0.60f, 0.60f);
        assert(d_hi.want_k == 3 && d_hi.promoted && !d_hi.held_k2);

        // Flag ON, prob < tau -> held at 2.
        const auto d_lo = w126a::resolve_adaptive_k3_slot_k(3, true, true, 0.599f, 0.60f);
        assert(d_lo.want_k == 2 && !d_lo.promoted && d_lo.held_k2);

        // Flag ON, prev_prob_valid == false (first step) -> fail-closed hold at 2.
        const auto d_inv = w126a::resolve_adaptive_k3_slot_k(3, true, false, 1.0f, 0.60f);
        assert(d_inv.want_k == 2 && !d_inv.promoted && d_inv.held_k2);

        // Flag ON, NaN prob -> fail-closed hold at 2.
        const auto d_nan = w126a::resolve_adaptive_k3_slot_k(
            3, true, true, std::numeric_limits<float>::quiet_NaN(), 0.60f);
        assert(d_nan.want_k == 2 && !d_nan.promoted && d_nan.held_k2);

        // Flag ON, base_want_k == 2 -> unchanged, neither promoted nor held.
        const auto d_k2 = w126a::resolve_adaptive_k3_slot_k(2, true, true, 0.95f, 0.60f);
        assert(d_k2.want_k == 2 && !d_k2.promoted && !d_k2.held_k2);
    }

    // (f) Full M=16 buffer/kernel invariant validation (including W125-B ctrl + 8 MiB KV stash).
    {
        w125b::B4CompactCtrlLayout ctrl{};
        // 32 MiB d_idx_scores_ tail easily holds speed_cap=16 + 16x2048x256 (8 MiB) KV stash!
        assert(w125b::plan_b4_compact_ctrl_layout(32u << 20, 16, 2048, 3072, w125b::kMaxRows, true, ctrl));
        assert(ctrl.valid);
        assert(w125b::b4_kv_stash_bytes(16, 2048) == (8u << 20));

        w126a::M16InvariantInput ok_in{};
        ok_in.batch_mtp_max_spec_m = 16;
        ok_in.batch_mtp_max_k = 3;
        ok_in.verify_buf_rows = 16;
        ok_in.max_chunk = 512;
        ok_in.has_batch_verify_logits = true;
        ok_in.has_batch_verify_hiddens = true;
        ok_in.num_gdp_layers = 32;
        ok_in.gdp_delta_max_drafts = 12;
        ok_in.v4_speed_enabled = true;
        ok_in.v4_speed_row_cap = 16;
        ok_in.v4_loop_enabled = true;
        ok_in.v4_scratch_rows = 256;
        ok_in.b4_ctrl_required = true;
        ok_in.b4_ctrl_layout_valid = ctrl.valid;
        ok_in.b4_ctrl_max_rows = w125b::kMaxRows;
        ok_in.b4_kv_stash_required = true;
        ok_in.b4_kv_stash_rows_cap = 16;
        ok_in.wide_splitk_dynamic_bytes = hf::exl3_dot2_m16::kWideSplitKDynamicBytes;

        assert(w126a::validate_m16_invariants(ok_in).ok);

        // Verify fail-closed on every single broken invariant.
        auto bad = ok_in; bad.batch_mtp_max_spec_m = 17;
        assert(!w126a::validate_m16_invariants(bad).ok);

        bad = ok_in; bad.max_chunk = 12;
        assert(!w126a::validate_m16_invariants(bad).ok);

        bad = ok_in; bad.verify_buf_rows = 7; bad.has_batch_verify_logits = false;
        assert(!w126a::validate_m16_invariants(bad).ok);

        bad = ok_in; bad.gdp_delta_max_drafts = 8;
        assert(!w126a::validate_m16_invariants(bad).ok);

        bad = ok_in; bad.v4_speed_row_cap = 12;
        assert(!w126a::validate_m16_invariants(bad).ok);

        bad = ok_in; bad.v4_scratch_rows = 8;
        assert(!w126a::validate_m16_invariants(bad).ok);

        bad = ok_in; bad.b4_ctrl_layout_valid = false;
        assert(!w126a::validate_m16_invariants(bad).ok);

        bad = ok_in; bad.b4_kv_stash_rows_cap = 12;
        assert(!w126a::validate_m16_invariants(bad).ok);

        bad = ok_in; bad.wide_splitk_dynamic_bytes = 16384;
        assert(!w126a::validate_m16_invariants(bad).ok);
    }
}

// ============================================================================
// 4. Item 4: NEFON_B4_MTP_SPARSE_BATCHED (Eligibility + Bit-Exact DIG Remap)
// ============================================================================
static void test_item4_mtp_sparse_batched() {
    w126a::MtpSparseBatchedInput in{};
    in.flag_enabled = false;
    in.use_sparse_mqa = true;
    in.disjoint_slot_mode = true;
    in.iso_dig_active = true;
    in.n_act = 4;
    in.mtp_slot_cap_eff = 2048;
    in.topk_cap = 2048;
    in.eff_mqa_topk = 2040;
    in.has_row_last_pos = true;
    in.has_row_lens = true;
    in.has_prefix_lens = true;
    in.has_slot_phys_base = true;

    // Flag OFF -> legacy, no fallback recorded.
    {
        const auto p = w126a::resolve_mtp_sparse_batched_plan(in);
        assert(p.mode == w126a::MtpSparseBatchedMode::LegacyPerSlot);
        assert(!p.batch_mqa && !p.batch_remap && !p.record_fallback);
    }

    // Flag ON + iso_dig + W <= topk_cap + n_act=4 -> BatchedDigRemapAndMqa with stride=2040!
    in.flag_enabled = true;
    {
        const auto p = w126a::resolve_mtp_sparse_batched_plan(in);
        assert(p.mode == w126a::MtpSparseBatchedMode::BatchedDigRemapAndMqa);
        assert(p.topk_stride == 2040 && p.batch_remap && p.batch_mqa && !p.record_fallback);
    }

    // Flag ON + iso_dig + W > topk_cap -> BatchedDigRemapOnly with stride=2048!
    {
        auto in_big = in;
        in_big.mtp_slot_cap_eff = 4096;
        const auto p = w126a::resolve_mtp_sparse_batched_plan(in_big);
        assert(p.mode == w126a::MtpSparseBatchedMode::BatchedDigRemapOnly);
        assert(p.topk_stride == 2048 && p.batch_remap && !p.batch_mqa && !p.record_fallback);
    }

    // Fail-closed fallbacks (n_act == 1, non-DIG disjoint, missing pointer).
    {
        auto f1 = in; f1.n_act = 1;
        const auto p1 = w126a::resolve_mtp_sparse_batched_plan(f1);
        assert(p1.mode == w126a::MtpSparseBatchedMode::LegacyPerSlot && p1.record_fallback);

        auto f2 = in; f2.iso_dig_active = false;
        const auto p2 = w126a::resolve_mtp_sparse_batched_plan(f2);
        assert(p2.mode == w126a::MtpSparseBatchedMode::LegacyPerSlot && p2.record_fallback);

        auto f3 = in; f3.has_row_lens = false;
        const auto p3 = w126a::resolve_mtp_sparse_batched_plan(f3);
        assert(p3.mode == w126a::MtpSparseBatchedMode::LegacyPerSlot && p3.record_fallback);
    }

    // Bit-exact equivalence between batched packed DIG remap (stride=eff_mqa_topk) and per-slot legacy remap
    // across 4 ragged slots: pre-wrap dense, exact guard boundary, wrapped ring, deeply wrapped ring!
    {
        constexpr int cap = 2048;
        constexpr int topk_cap = 2048;
        constexpr int sink = 64;
        constexpr int guard = 8;
        constexpr int eff_mqa_topk = cap - guard; // 2040
        constexpr int n_act = 4;
        const int bases[n_act] = {500, 2039, 2040, 9999};
        const int last_pos[n_act] = {500, 2039, 2047, 2047};

        std::vector<int32_t> batched_idx(size_t(n_act) * size_t(eff_mqa_topk), -99);
        std::vector<int32_t> batched_cnt(n_act, 0);
        std::vector<int32_t> legacy_idx(size_t(n_act) * size_t(topk_cap), -99);
        std::vector<int32_t> legacy_cnt(n_act, 0);

        for (int sb = 0; sb < n_act; ++sb) {
            // Batched packed row
            w126a::cpu_ref_remap_mtp_dig_topk_row(
                bases[sb], last_pos[sb],
                batched_idx.data() + size_t(sb) * size_t(eff_mqa_topk),
                batched_cnt[sb],
                cap, topk_cap, eff_mqa_topk, true, sink, guard, 0);
            // Legacy per-slot row (with topk_cap stride)
            w126a::cpu_ref_remap_mtp_dig_topk_row(
                bases[sb], last_pos[sb],
                legacy_idx.data() + size_t(sb) * size_t(topk_cap),
                legacy_cnt[sb],
                cap, topk_cap, topk_cap, true, sink, guard, 0);

            assert(batched_cnt[sb] == legacy_cnt[sb]);
            if (bases[sb] < cap - guard) {
                assert(batched_cnt[sb] == last_pos[sb] + 1);
            } else {
                assert(batched_cnt[sb] == eff_mqa_topk);
                for (int i = 0; i < eff_mqa_topk; ++i) {
                    const int32_t bv = batched_idx[size_t(sb) * size_t(eff_mqa_topk) + size_t(i)];
                    const int32_t lv = legacy_idx[size_t(sb) * size_t(topk_cap) + size_t(i)];
                    assert(bv == lv);
                    assert(bv >= 0 && bv < cap);
                }
                // Verify 8-slot cyclic guard band phys(base+1..base+8) is strictly excluded!
                const int ring = cap - sink;
                const int base_u = (bases[sb] - sink) % ring;
                std::unordered_set<int32_t> forbidden;
                for (int g = 1; g <= guard; ++g) {
                    forbidden.insert(sink + ((base_u + g) % ring));
                }
                for (int i = 0; i < eff_mqa_topk; ++i) {
                    assert(forbidden.count(batched_idx[size_t(sb) * size_t(eff_mqa_topk) + size_t(i)]) == 0u);
                }
            }
        }
    }

    // Also verify cap > topk_cap branch (BatchedDigRemapOnly).
    {
        constexpr int cap = 4096;
        constexpr int topk_cap = 2048;
        constexpr int sink = 64;
        constexpr int guard = 8;
        const int base = 5000;
        const int ring = cap - sink;
        const int base_u = (base - sink) % ring;
        std::vector<int32_t> row(topk_cap, 0);
        // Put sink slot, guarded slot, valid ring slot, and out-of-range slot.
        row[0] = 10;
        row[1] = sink + ((base_u + 1) % ring); // inside guard -> MUST become -1
        row[2] = sink + ((base_u + guard) % ring); // inside guard -> MUST become -1
        row[3] = sink + ((base_u + guard + 1) % ring); // outside guard -> kept
        row[4] = -5; // invalid -> -1
        row[5] = cap + 1; // invalid -> -1
        int32_t cnt = 6;
        w126a::cpu_ref_remap_mtp_dig_topk_row(
            base, cap - 1, row.data(), cnt, cap, topk_cap, topk_cap, true, sink, guard, 0);
        assert(row[0] == 10);
        assert(row[1] == -1);
        assert(row[2] == -1);
        assert(row[3] == sink + ((base_u + guard + 1) % ring));
        assert(row[4] == -1);
        assert(row[5] == -1);
    }
}

// ============================================================================
// 5. Settings Registry Uniqueness + Default OFF + Source Audits
// ============================================================================
static void test_settings_and_source_audits(const std::string& nefon_root) {
    // Zero duplicate setting names in settings_registry.hpp + all W126A flags default OFF.
    const auto& specs = hf::settings::registry();
    std::unordered_set<std::string> seen;
    const hf::settings::Spec* s_k3 = nullptr;
    const hf::settings::Spec* s_tau = nullptr;
    const hf::settings::Spec* s_sb = nullptr;
    for (const auto& sp : specs) {
        assert(sp.name != nullptr && sp.name[0] != '\0');
        const bool inserted = seen.emplace(sp.name).second;
        assert(inserted && "duplicate setting detected in settings_registry.hpp");
        const std::string nm(sp.name);
        if (nm == "NEFON_B4_MTP_ADAPTIVE_K3") s_k3 = &sp;
        if (nm == "NEFON_B4_MTP_K3_PROB_TAU") s_tau = &sp;
        if (nm == "NEFON_B4_MTP_SPARSE_BATCHED") s_sb = &sp;
    }
    assert(s_k3 != nullptr && std::string(s_k3->default_value) == "0");
    assert(s_tau != nullptr && std::string(s_tau->default_value) == "0.60");
    assert(s_sb != nullptr && std::string(s_sb->default_value) == "0");

    if (!nefon_root.empty()) {
        const std::string router_cu = read_file_text(nefon_root + "/csrc/nemochonk/nemochonk_w81_gdp_router.cu");
        const std::string kernels_cu = read_file_text(nefon_root + "/csrc/nemochonk/nemochonk_kernels.cu");
        const std::string http_cpp = read_file_text(nefon_root + "/csrc/nemochonk/nemochonk_http_server.cpp");

        // Zero legacy `(m > 0) && (topk_tau_draft < 0.9999f)` sites remain!
        const std::string legacy_bug = "(m > 0) && (topk_tau_draft < 0.9999f)";
        assert(router_cu.find(legacy_bug) == std::string::npos);
        assert(kernels_cu.find(legacy_bug) == std::string::npos);

        // All 5 fixed sites present (3 in w81_gdp_router.cu, 2 in kernels.cu).
        const std::string fixed_expr = "(m < 32 ? (((root_row_mask >> m) & 1u) == 0u) : true) && (topk_tau_draft < 0.9999f)";
        auto count_occ = [](const std::string& hay, const std::string& needle) -> int {
            int c = 0;
            size_t pos = 0;
            while ((pos = hay.find(needle, pos)) != std::string::npos) {
                ++c;
                pos += needle.size();
            }
            return c;
        };
        assert(count_occ(router_cu, fixed_expr) == 3);
        assert(count_occ(kernels_cu, fixed_expr) == 2);

        // Item 2: kFusedMaxPairs = 256 in both fused router kernels + 128-strided flush loop.
        assert(count_occ(router_cu, "constexpr int kFusedMaxPairs = 256;") == 2);
        assert(count_occ(router_cu, "for (int u = tid; u < num_u; u += 128)") == 2);

        // Telemetry keys in /api/stats -> batch_unlock.
        for (const char* k : {
                 "\"b4_kv_stash_all_m_enabled\"",
                 "\"b4_mtp_adaptive_k3_enabled\"",
                 "\"b4_mtp_k3_slots_promoted\"",
                 "\"b4_mtp_k3_slots_held_k2\"",
                 "\"b4_router_root_mask_active\"",
                 "\"b4_mtp_sparse_batched_enabled\"",
                 "\"b4_mtp_sparse_batched_calls\"",
                 "\"b4_mtp_sparse_batched_fallbacks\""}) {
            assert(http_cpp.find(k) != std::string::npos);
        }
    }
}

int main(int argc, char** argv) {
    const std::string nefon_root = (argc >= 2 && argv[1] != nullptr) ? std::string(argv[1]) : "";
    test_item1_root_row_mask();
    test_item2_fused_router_256();
    test_item3_adaptive_k3_and_m16();
    test_item4_mtp_sparse_batched();
    test_settings_and_source_audits(nefon_root);
    std::printf("[PASS] test_w126_a_router_m16_mtp_cpu (all 5 suites passed)\n");
    return 0;
}
