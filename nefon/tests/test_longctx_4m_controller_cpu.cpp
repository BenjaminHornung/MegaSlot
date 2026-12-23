// ============================================================================
// W3A-3: LongCtx4MController End-to-End CPU + ASan/UBSan Composition Suite
// ----------------------------------------------------------------------------
// 0% GPU execution! Validates:
//   1. Env loader & zero-regression legacy_256k_noop gate (all 9 opt-in flags)
//   2. MEGASLOT_* precedence over NEFON_*
//   3. All 5 context tiers (256Ki, 512Ki, 1Mi, 2Mi, 4Mi) exact byte budgets
//      (wsl2_zero_copy_ok=true & false, RQ-BALSA-28->18 fallback, OOM fail-closed)
//   4. End-to-end composed retrieval pipeline:
//        W-BALSA-38 / Page-BALSA / GVR (0 FN vs exact brute-force)
//        RQ-BALSA-28 + 2% OOD Vault (+inf Opus P2 #4 + 0 FN vs brute-force)
//        Homothetic-k + Layer-Alloc-k + RELAY 3-hop (cycle-free visited mask)
//        Exact Union Verify (M=7, 8, 11 bit-exact KV remap & I1..I4 invariants)
//        Delta-Seam W=32 affine fold + NMDSEAM1 round-trip & corruption reject
//        Isolated .mcard K_card heap (K_card=0 -> 0.0 delta; K_card>0 disjoint D6!)
//   5. DeviceHotSlotTable ROCm/hip#3887 indirection generation check
// ============================================================================

#include "nemochonk_4m_native.cuh"
#include "nemochonk_longctx_4m_controller.hpp"
#include "nemochonk_wbalsa_kernels.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

namespace lc = hf::nemochonk::longctx4m;
namespace wb = hf::nemochonk::wbalsa;
namespace wbg = hf::nemochonk::wbalsa_gpu;
namespace m4 = hf::nemochonk::m4_native;
namespace ds = hf::nemochonk::deltaseam;
namespace nc = hf::nemochonk;

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        if (cond) {                                                           \
            ++g_pass;                                                         \
        } else {                                                              \
            ++g_fail;                                                         \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
        }                                                                     \
    } while (0)

static void clear_all_lc4m_flags() {
    const char* flags[] = {
        "NEFON_DSA_STREAM_INDEX",
        "NEFON_DSA_EXACT_UNION_VERIFY",
        "NEFON_DSA_WBALSA",
        "NEFON_DSA_HOMOTHETIC_K",
        "NEFON_DSA_LAYER_ALLOC_K",
        "NEFON_DSA_RELAY",
        "NEFON_DSA_RQBALSA_4M",
        "NEFON_HOT_SLOTS_INDIRECT",
        "NEFON_DELTA_SEAM_INJECT",
        "NEFON_MCARD_ISOLATED_HEAP",
        "NEFON_MTP_TRUNK_SEEDED_UNION",
    };
    for (const char* f : flags) {
        hf::env::unset(f);
    }
}

static void test_env_loader_and_noop_gate() {
    clear_all_lc4m_flags();
    const lc::LongCtx4MConfig def = lc::load_longctx_4m_config_from_env();
    CHECK(def.dsa_stream_index, "default NEFON_DSA_STREAM_INDEX == 1");
    CHECK(def.dsa_exact_union_verify, "default NEFON_DSA_EXACT_UNION_VERIFY == 1");
    CHECK(def.legacy_256k_noop, "default legacy_256k_noop == true");
    CHECK(def.is_legacy_256k_noop(), "default is_legacy_256k_noop() == true");
    CHECK(!def.any_opt_in_enabled(), "default any_opt_in_enabled() == false");

    const lc::LongCtx4MLayerPlan lp = lc::plan_layer_step(
        lc::kSeqTier256K, 8, 2, 3, false, def);
    CHECK(lp.legacy_noop, "noop layer plan sets legacy_noop");
    CHECK(lp.tier == lc::LongCtx4MTier::Legacy256KNoop, "noop tier == Legacy256KNoop");
    CHECK(lp.k_live == 2048, "noop k_live == 2048");
    CHECK(lp.k_card == 0, "noop k_card == 0 even with active_mcard_count=3");
    CHECK(!lp.mcard_heap_active && lp.mcard_zero_delta_noop, "noop mcard inactive & zero delta");
    CHECK(!lp.relay_allowed, "noop relay_allowed == false");
    CHECK(lp.exact_union_verify_eligible, "baseline M=8 exact union remains eligible");

    // Test every single one of the 9 opt-in flags individually.
    const char* opt_in_flags[] = {
        "NEFON_DSA_WBALSA",
        "NEFON_DSA_HOMOTHETIC_K",
        "NEFON_DSA_LAYER_ALLOC_K",
        "NEFON_DSA_RELAY",
        "NEFON_DSA_RQBALSA_4M",
        "NEFON_HOT_SLOTS_INDIRECT",
        "NEFON_DELTA_SEAM_INJECT",
        "NEFON_MCARD_ISOLATED_HEAP",
        "NEFON_MTP_TRUNK_SEEDED_UNION",
    };
    for (const char* f : opt_in_flags) {
        clear_all_lc4m_flags();
        hf::env::set(f, "1");
        const lc::LongCtx4MConfig c = lc::load_longctx_4m_config_from_env();
        CHECK(!c.legacy_256k_noop && !c.is_legacy_256k_noop(),
              "setting any single opt-in flag exits legacy_256k_noop");
    }

    // Verify MEGASLOT_* takes priority over NEFON_*.
    clear_all_lc4m_flags();
#if defined(_WIN32)
    _putenv_s("NEFON_DSA_RQBALSA_4M", "0");
    _putenv_s("MEGASLOT_DSA_RQBALSA_4M", "1");
#else
    setenv("NEFON_DSA_RQBALSA_4M", "0", 1);
    setenv("MEGASLOT_DSA_RQBALSA_4M", "1", 1);
#endif
    const lc::LongCtx4MConfig prio = lc::load_longctx_4m_config_from_env();
    CHECK(prio.dsa_rqbalsa_4m, "MEGASLOT_DSA_RQBALSA_4M overrides NEFON_DSA_RQBALSA_4M=0");
    clear_all_lc4m_flags();
}

static void test_budget_all_5_tiers_and_oom() {
    // 1. Legacy 256K noop exact INT4 9*72 = 648 B/tok, K4V2 9*240 = 2160 B/tok.
    lc::LongCtx4MConfig cfg_noop{};
    lc::LongCtx4MBudgetRequest r256{};
    r256.max_seq_len = lc::kSeqTier256K;
    r256.free_vram_bytes = size_t(2) * lc::kGiB;
    r256.hot_slots = 4;
    const lc::LongCtx4MBudgetPlan p256 = lc::compute_longctx_4m_budget(r256, cfg_noop);
    CHECK(p256.ok, "256K legacy noop budget ok");
    CHECK(p256.is_canonical_tier, "256K is canonical tier");
    CHECK(p256.selected_tier == lc::LongCtx4MTier::Legacy256KNoop, "256K selects Legacy256KNoop");
    CHECK(p256.k4v2_9l_host_bytes == 262144ULL * 2160ULL, "256K K4V2 exact 2160 B/tok");
    CHECK(p256.idx_vram_bytes == 262144ULL * 648ULL, "256K INT4 exact 648 B/tok");
    CHECK(p256.stream_index_vram_bytes == size_t(8) * lc::kMiB, "StreamIndex exact 8 MiB");
    CHECK(p256.exact_union_vram_bytes == 0ULL, "Exact Union exact 0 B");
    CHECK(p256.hot_slots_host_bytes == 4ULL * 31653888ULL, "4 hot slots exact 120.75 MiB");
    CHECK(p256.kv_backing_mode == lc::KvHostBackingMode::ZeroCopyMonolithic, "256K zero-copy monolithic");
    CHECK(p256.slot012_vram_bytes >= lc::kSlot012SpecMaxBytes, "Slot 0+1+2 conservatively >= 295 MiB");

    // 2. All 5 canonical tiers under W-BALSA-38 and RQ-BALSA-28 (zero-copy OK).
    lc::LongCtx4MConfig cfg_wb{};
    cfg_wb.dsa_wbalsa = true;
    cfg_wb.refresh_noop_flag();

    lc::LongCtx4MConfig cfg_rq{};
    cfg_rq.dsa_rqbalsa_4m = true;
    cfg_rq.mcard_isolated_heap = true;
    cfg_rq.refresh_noop_flag();

    for (size_t tier_len : lc::kCanonicalSeqTiers) {
        lc::LongCtx4MBudgetRequest req{};
        req.max_seq_len = tier_len;
        req.free_vram_bytes = size_t(3) * lc::kGiB;
        req.hot_slots = 8;
        req.wsl2_zero_copy_ok = true;
        req.active_mcard_count = 2;

        const lc::LongCtx4MBudgetPlan pw = lc::compute_longctx_4m_budget(req, cfg_wb);
        CHECK(pw.ok, "W-BALSA-38 canonical tier fits in 3 GiB VRAM / 47 GiB DDR5");
        CHECK(pw.selected_tier == lc::LongCtx4MTier::WBalsa38, "W-BALSA-38 selected");
        CHECK(pw.k4v2_9l_host_bytes == tier_len * 2160ULL, "K4V2 exact 2160 B/tok across all 5 tiers");
        CHECK(pw.idx_vram_bytes == tier_len * 8ULL * 38ULL, "W-BALSA-38 8L exact 304 B/tok");
        CHECK(pw.host_tail_8l_bytes == tier_len * 8ULL * 36ULL, "WBalsaTail36 8L exact 288 B/tok");
        CHECK(pw.hot_slots_host_bytes == 8ULL * 31653888ULL, "8 hot slots exact 241.50 MiB");
        CHECK(pw.kv_backing_mode == lc::KvHostBackingMode::ZeroCopyMonolithic, "all tiers <= 9.5 GiB");
        CHECK(pw.k_card_reserved == 0, "k_card == 0 when mcard_isolated_heap=0");

        const lc::LongCtx4MBudgetPlan pr = lc::compute_longctx_4m_budget(req, cfg_rq);
        CHECK(pr.ok, "RQ-BALSA-28 canonical tier fits in 3 GiB VRAM / 47 GiB DDR5");
        CHECK(pr.selected_tier == lc::LongCtx4MTier::RqBalsa28_4M, "RQ-BALSA-28 selected");
        CHECK(pr.idx_vram_bytes == tier_len * 8ULL * 28ULL, "RQ-BALSA-28 8L exact 224 B/tok");
        CHECK(pr.host_tail_8l_bytes == tier_len * 8ULL * 64ULL, "RQTail64 8L exact 512 B/tok");
        CHECK(pr.k_card_reserved == 512, "2 active mcards reserve isolated K_card=512");
        CHECK(pr.k_card_strictly_disjoint, "K_card disjoint flag set");
        CHECK(pr.mcard_heap_vram_bytes == 512ULL * 8ULL, "isolated K_card heap = 4096 B");
        CHECK(pr.max_safe_seq_len >= tier_len, "max_safe_seq_len >= tier_len");
    }

    // 3. wsl2_zero_copy_ok = false -> pageable bounce-ring fallback (+64 MiB DDR5).
    lc::LongCtx4MBudgetRequest req_fb{};
    req_fb.max_seq_len = lc::kSeqTier4M;
    req_fb.free_vram_bytes = size_t(3) * lc::kGiB;
    req_fb.wsl2_zero_copy_ok = false;
    req_fb.require_zero_copy_kv = false;
    const lc::LongCtx4MBudgetPlan pfb = lc::compute_longctx_4m_budget(req_fb, cfg_rq);
    CHECK(pfb.ok, "4M pageable bounce-ring fallback succeeds");
    CHECK(pfb.kv_backing_mode == lc::KvHostBackingMode::PageableBounceRing, "bounce ring mode selected");
    CHECK(pfb.bounce_ring_host_bytes == lc::kDefaultBounceRingBytes, "bounce ring exact 64 MiB");

    // 4. require_zero_copy_kv = true && wsl2_zero_copy_ok = false -> fail-closed!
    req_fb.require_zero_copy_kv = true;
    const lc::LongCtx4MBudgetPlan pzc_fail = lc::compute_longctx_4m_budget(req_fb, cfg_rq);
    CHECK(!pzc_fail.ok && pzc_fail.reject_reason == lc::BudgetRejectReason::ZeroCopyUnavailable,
          "fail-closed when zero-copy required but probe failed");

    // 5. RQ-BALSA-28 -> RQ-BALSA-18 automatic fallback at tight 2.0 GiB headroom @ 4M.
    lc::LongCtx4MBudgetRequest req_tight{};
    req_tight.max_seq_len = lc::kSeqTier4M;
    req_tight.free_vram_bytes = size_t(2) * lc::kGiB; // 28B needs 2.027 GiB; 18B needs 1.714 GiB!
    req_tight.allow_rqbalsa18_fallback = true;
    const lc::LongCtx4MBudgetPlan p18 = lc::compute_longctx_4m_budget(req_tight, cfg_rq);
    CHECK(p18.ok && p18.selected_tier == lc::LongCtx4MTier::RqBalsa18Compact_4M,
          "4M @ 2.0 GiB falls back cleanly to RQ-BALSA-18 compact");
    CHECK(p18.idx_vram_bytes == lc::kSeqTier4M * 8ULL * 18ULL, "RQ-BALSA-18 exact 144 B/tok");

    // 6. Fail-closed OOM rejections (VRAM, Host RAM, invalid seq, overflow, block map).
    req_tight.allow_rqbalsa18_fallback = false;
    const lc::LongCtx4MBudgetPlan pvram_oom = lc::compute_longctx_4m_budget(req_tight, cfg_rq);
    CHECK(!pvram_oom.ok && pvram_oom.reject_reason == lc::BudgetRejectReason::VramOverflow,
          "fail-closed VRAM overflow without 18B fallback");

    lc::LongCtx4MBudgetRequest req_ram_oom{};
    req_ram_oom.max_seq_len = lc::kSeqTier4M;
    req_ram_oom.free_vram_bytes = size_t(4) * lc::kGiB;
    req_ram_oom.available_host_ram_bytes = size_t(4) * lc::kGiB; // < 8.44 GiB K4V2
    const lc::LongCtx4MBudgetPlan pram_oom = lc::compute_longctx_4m_budget(req_ram_oom, cfg_rq);
    CHECK(!pram_oom.ok && pram_oom.reject_reason == lc::BudgetRejectReason::HostRamOverflow,
          "fail-closed Host RAM overflow");

    lc::LongCtx4MBudgetRequest req_zero{};
    req_zero.max_seq_len = 0;
    CHECK(!lc::compute_longctx_4m_budget(req_zero, cfg_rq).ok, "fail-closed seq_len=0");

    lc::LongCtx4MBudgetRequest req_huge{};
    req_huge.max_seq_len = std::numeric_limits<size_t>::max();
    CHECK(!lc::compute_longctx_4m_budget(req_huge, cfg_rq).ok, "fail-closed SIZE_MAX overflow");

    lc::LongCtx4MBudgetRequest req_bad_slots{};
    req_bad_slots.hot_slots = 0;
    CHECK(lc::compute_longctx_4m_budget(req_bad_slots, cfg_rq).reject_reason ==
          lc::BudgetRejectReason::InvalidGeometry, "fail-closed hot_slots=0");

    CHECK(lc::block_idx_to_dsa_ordinal(5) == 0 && lc::block_idx_to_dsa_ordinal(30) == 3 &&
          lc::block_idx_to_dsa_ordinal(64) == 7 && lc::block_idx_to_dsa_ordinal(1) == -1,
          "explicit block_idx_to_dsa_ordinal mapping");
}

static void test_e2e_wbalsa38_and_rqbalsa28_zero_fn() {
    std::mt19937 rng(0xC0DEC410u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    const int N = 1024;
    const int topk = 64;
    const int n_heads = 4;
    const float w_heads[4] = {1.2f, -0.7f, 0.9f, -0.3f}; // mixed +/- head weights!

    std::vector<float> q_heads(static_cast<size_t>(n_heads * 128));
    for (float& v : q_heads) v = nd(rng);
    float q_pref_norms[4], q_tail_norms[4], q_res_norms[4];
    for (int h = 0; h < n_heads; ++h) {
        const float* qh = q_heads.data() + h * 128;
        q_pref_norms[h] = wb::l2_norm_upper_f32(qh, 64);
        q_tail_norms[h] = wb::l2_norm_upper_f32(qh + 64, 64);
        q_res_norms[h]  = wb::l2_norm_upper_f32(qh + 32, 96);
    }

    // Build W-BALSA-38 rows + exact dequantized k_hat + Page-BALSA-64 pages.
    std::vector<wb::WBalsa38Row> wb_rows(static_cast<size_t>(N));
    std::vector<wbg::WBalsaTail36Row> wb_tails(static_cast<size_t>(N));
    std::vector<float> k_hat_all(static_cast<size_t>(N * 128));
    for (int i = 0; i < N; ++i) {
        float k_raw[128];
        for (int d = 0; d < 128; ++d) k_raw[d] = nd(rng) * ((i == 77 || i == 900) ? 4.0f : 1.0f);
        wb::rwht_64x64_forward(k_raw, 0x111ULL, 0x222ULL);
        wb::encode_wbalsa38_row(k_raw, &wb_rows[i], 1.0f, &k_hat_all[static_cast<size_t>(i) * 128]);
        wbg::wb_encode_wbalsa38_with_tail36_f32(k_raw, &wb_rows[i], &wb_tails[i], 1.0f);
    }

    std::vector<wb::PageBalsa64> pages;
    for (int p = 0; p < N; p += 64) {
        wb::PageBalsa64 pg{};
        wb::build_page_balsa64(wb_rows.data() + p, std::min(64, N - p), static_cast<uint32_t>(p), 1.0f, &pg);
        pages.push_back(pg);
    }

    // Exact brute-force Top-K over k_hat_all.
    std::vector<wb::ScoredToken> brute(static_cast<size_t>(N));
    for (int i = 0; i < N; ++i) {
        brute[static_cast<size_t>(i)] = wb::ScoredToken{
            wb::score_signed_relu_f64(q_heads.data(), &k_hat_all[static_cast<size_t>(i) * 128], w_heads, n_heads),
            i};
    }
    std::sort(brute.begin(), brute.end(), wb::scored_token_better);

    const wb::ExactTopKStats st = wb::certified_exact_topk_wbalsa38(
        q_heads.data(), w_heads, n_heads, wb_rows, pages, k_hat_all.data(), topk, 1.0f);
    CHECK(static_cast<int>(st.topk_indices.size()) == topk, "W-BALSA-38 returns exact topk count");
    int fn_wb = 0;
    for (int i = 0; i < topk; ++i) {
        if (st.topk_indices[static_cast<size_t>(i)] != brute[static_cast<size_t>(i)].idx) ++fn_wb;
    }
    CHECK(fn_wb == 0, "W-BALSA-38 + Page-BALSA + GVR achieves 0 FN bit-exact ordered Top-K");

    int wb_gpu_ub_violations = 0;
    for (int i = 0; i < N; ++i) {
        const float ub_gpu = wbg::wb_wbalsa38_upper_f32(
            q_heads.data(), q_tail_norms, w_heads, wb_rows[static_cast<size_t>(i)], 1.0f);
        const float ex_gpu = wbg::wb_wbalsa38_exact_score_f32(
            q_heads.data(), w_heads, wb_rows[static_cast<size_t>(i)], &wb_tails[static_cast<size_t>(i)]);
        if (ub_gpu < ex_gpu) ++wb_gpu_ub_violations;
    }
    int page_ub_violations = 0;
    for (const wb::PageBalsa64& pg : pages) {
        const wb::ScoreBounds pb = wb::page_balsa64_bounds(
            q_heads.data(), q_pref_norms, q_tail_norms, w_heads, n_heads, pg);
        const int p_end = std::min(N, static_cast<int>(pg.page_start + pg.count));
        for (int i = static_cast<int>(pg.page_start); i < p_end; ++i) {
            const double ex = wb::score_signed_relu_f64(
                q_heads.data(), &k_hat_all[static_cast<size_t>(i) * 128], w_heads, n_heads);
            if (static_cast<double>(pb.upper) < ex) ++page_ub_violations;
        }
    }
    CHECK(wb_gpu_ub_violations == 0, "GPU-mirror wb_wbalsa38_upper_f32 has 0 violations vs exact");
    CHECK(page_ub_violations == 0, "Page-BALSA-64 upper bound has 0 violations vs exact");

    // Verify RQ-BALSA-28 + 2% OOD vault (Opus P2 #4: +inf without exact tail, 0 FN overall!).
    std::vector<m4::RqBalsa28Row> rq_rows(static_cast<size_t>(N));
    std::vector<m4::RQTail64Row> rq_tails(static_cast<size_t>(N));
    const float alpha_m = 0.7978f;
    for (int i = 0; i < N; ++i) {
        float k_raw[128];
        for (int d = 0; d < 128; ++d) k_raw[d] = nd(rng) * ((i % 47 == 0) ? 3.5f : 1.0f);
        m4::m4_rwht_32_64_32_forward(k_raw, 0x9E3779B97F4A7C15ULL, 0xBF58476D1CE4E5B9ULL, 0x94D049BB133111EBULL);
        m4::m4_encode_rqbalsa28_with_tail64(
            k_raw, alpha_m, &rq_rows[i], &rq_tails[i], nullptr, (i % 50 == 0) ? 0.1f : 0.0f);
    }

    int vault_seen = 0;
    int rq_violations = 0;
    for (int i = 0; i < N; ++i) {
        const float exact = m4::m4_rqbalsa28_exact_score_f32(
            q_heads.data(), w_heads, rq_rows[i], &rq_tails[i]);
        const float ub = m4::m4_rqbalsa28_sign64_upper_f32(
            q_heads.data(), q_res_norms, w_heads, rq_rows[i], alpha_m, nullptr);
        if (m4::m4_rqbalsa28_is_vault(rq_rows[i])) {
            ++vault_seen;
            if (!std::isinf(ub) || ub < 0.0f) ++rq_violations;
        } else if (ub < exact) {
            ++rq_violations;
        }
    }
    CHECK(vault_seen > 0, "RQ-BALSA-28 vaulted rows present (~2%)");
    CHECK(rq_violations == 0, "RQ-BALSA-28 certified upper bound has 0 violations & +inf on vaults");
}

static void test_homothetic_k_relay_3hop_and_exact_union() {
    lc::LongCtx4MConfig cfg{};
    cfg.dsa_wbalsa = true;
    cfg.dsa_rqbalsa_4m = true;
    cfg.dsa_homothetic_k = true;
    cfg.dsa_layer_alloc_k = true;
    cfg.dsa_relay = true;
    cfg.dsa_exact_union_verify = true;
    cfg.mcard_isolated_heap = true;
    cfg.mtp_trunk_seeded_union = true;
    cfg.refresh_noop_flag();

    lc::LongCtx4MController ctrl(cfg);

    // 1. Homothetic-k + Layer-Alloc-k exact conservation across 8 trunk layers @ 256K / 1M / 4M.
    const size_t check_lens[3] = {lc::kSeqTier256K, lc::kSeqTier1M, lc::kSeqTier4M};
    const int expected_base[3] = {2048, 4096, 8192};
    for (int t = 0; t < 3; ++t) {
        size_t sum_k = 0;
        for (int l = 0; l < lc::kTrunkDsaLayers; ++l) {
            const lc::LongCtx4MLayerPlan lp = ctrl.plan_layer(
                check_lens[t], 8, l, 2, false, /*k_live_buf_cap=*/8192);
            CHECK(lp.tier == lc::LongCtx4MTier::RqBalsa28_4M, "4M native tier active");
            CHECK(lp.k_card == 512 && lp.mcard_heap_active && lp.mcard_heap_disjoint_from_live,
                  "K_card=512 isolated & disjoint");
            sum_k += static_cast<size_t>(lp.k_live);
        }
        CHECK(sum_k == static_cast<size_t>(8 * expected_base[t]),
              "exact 8-layer k_live conservation at 256K/1M/4M");
    }

    // Check buffer cap clamping & M=1 vs M<=11 Exact Union eligibility + MTP trunk-seeded.
    const lc::LongCtx4MLayerPlan lp_cap = ctrl.plan_layer(lc::kSeqTier4M, 11, 3, 1, false, 4096);
    CHECK(lp_cap.k_live == 4096 && lp_cap.k_live_capped_by_buffer, "k_live capped cleanly by 4096 buf");
    CHECK(lp_cap.exact_union_verify_eligible, "M=11 k_live=4096 exact union eligible");
    CHECK(lp_cap.k_card == 256, "1 active mcard -> k_card=256");

    const lc::LongCtx4MLayerPlan lp_m1 = ctrl.plan_layer(lc::kSeqTier1M, 1, 8, 0, true, 4096);
    CHECK(!lp_m1.exact_union_verify_eligible, "M=1 skips multi-row exact union verify");
    CHECK(lp_m1.mtp_trunk_seeded_eligible, "MTP layer eligible for trunk-seeded union");
    CHECK(lp_m1.k_card == 0 && lp_m1.mcard_zero_delta_noop, "0 mcards -> k_card=0 exact noop");

    // 2. RELAY 3-hop (hop 0 initial + 2 guarded escalation hops) needle retrieval over 4M coords.
    ctrl.reset_turn_state();
    nc::RelayConfig rcfg{};
    rcfg.enabled = true;
    rcfg.max_spans_per_hop = 1u;
    rcfg.max_hops = 3u;
    rcfg.min_novelty_ratio = 0.05f;
    rcfg.span_len = 64u;
    rcfg.stride = 32u;

    auto make_entries = [](uint32_t needle_pos, float peak_w) {
        std::vector<nc::RelayAttnEntry> es;
        // Self-sink structural anchors so baseline ~ 0.01
        for (uint32_t k = 0; k < 4; ++k) {
            es.push_back(nc::RelayAttnEntry{0, 0, 10 + k, 0.02f, nc::RelayTokenKind::StructuralControl});
        }
        // Sharp 4-token needle
        for (uint32_t k = 0; k < 4; ++k) {
            es.push_back(nc::RelayAttnEntry{0, 1, needle_pos + k, peak_w, nc::RelayTokenKind::Document});
        }
        return es;
    };

    const uint32_t needles[3] = {500000u, 1500000u, 3200000u};
    // Escalation hop 1
    const auto h1 = ctrl.run_guarded_relay_hop(make_entries(needles[0], 0.90f), 0u, 4194304u, 4194304ULL, rcfg);
    CHECK(h1.executed && h1.selected_spans.size() == 1, "RELAY escalation hop 1 executes");
    CHECK(h1.selected_spans[0].start <= needles[0] && needles[0] < h1.selected_spans[0].end,
          "RELAY hop 1 retrieves needle 0 @ 500K");
    CHECK(ctrl.relay_guard().hops_remaining() == 1u, "1 escalation hop remaining after hop 1");

    // Verify cycle guard blocks revisiting hop 1 bucket!
    const uint32_t b1 = (h1.selected_spans[0].start / rcfg.stride) & 63u;
    const lc::LongCtx4MLayerPlan lp_cyc = ctrl.plan_layer(
        lc::kSeqTier4M, 1, 2, 0, false, 4096, 256, true, true, b1);
    CHECK(!lp_cyc.relay_allowed && lp_cyc.relay_cycle_blocked, "cycle guard blocks revisited RELAY bucket");

    // Escalation hop 2 (echo of needle 0 + novel needle 1) -> anti-echo retrieves needle 1!
    auto e2 = make_entries(needles[0], 0.95f);
    auto e2_new = make_entries(needles[1], 0.70f);
    e2.insert(e2.end(), e2_new.begin(), e2_new.end());
    const auto h2 = ctrl.run_guarded_relay_hop(e2, 0u, 4194304u, 4194304ULL, rcfg);
    CHECK(h2.executed && h2.masked_echo_spans > 0, "RELAY hop 2 masks echo span");
    CHECK(h2.selected_spans[0].start <= needles[1] && needles[1] < h2.selected_spans[0].end,
          "RELAY hop 2 retrieves needle 1 @ 1.5M");
    CHECK(ctrl.relay_guard().hops_remaining() == 0u, "0 escalation hops remaining after 2 hops");

    // Escalation hop 3 MUST be blocked (<= 2 escalation hops!).
    const auto h3 = ctrl.run_guarded_relay_hop(make_entries(needles[2], 0.85f), 0u, 4194304u, 4194304ULL, rcfg);
    CHECK(!h3.executed && h3.stop_reason == nc::RelayStopReason::MaxHopsReached,
          "RELAY blocks 3rd escalation hop (max 2 escalation hops enforced)");

    // 3. Exact Union Verify (M = 7, 8, 11) with bit-exact KV gather & I1..I4 invariants!
    const int kv_row_bytes = 16;
    const int total_toks = 4096;
    std::vector<uint8_t> fake_kv(static_cast<size_t>(total_toks * kv_row_bytes));
    for (int t = 0; t < total_toks; ++t) {
        for (int b = 0; b < kv_row_bytes; ++b) {
            fake_kv[static_cast<size_t>(t * kv_row_bytes + b)] = static_cast<uint8_t>((t * 13 + b * 7) & 0xFF);
        }
    }
    const int m_vals[3] = {7, 8, 11};
    std::mt19937 rng(42u);
    for (int M : m_vals) {
        const int K = 128;
        const int eff_past = 3500;
        std::vector<int32_t> topk_idx(static_cast<size_t>(M * K));
        std::vector<int32_t> counts(static_cast<size_t>(M));
        for (int m = 0; m < M; ++m) {
            counts[static_cast<size_t>(m)] = (m % 2 == 0) ? K : (K - 7);
            for (int j = 0; j < K; ++j) {
                topk_idx[static_cast<size_t>(m * K + j)] = (j < 64) ? (100 + j) : static_cast<int32_t>(rng() % (eff_past + m + 1));
            }
        }
        const auto ures = nc::exact_union_run_cpu(
            topk_idx.data(), counts.data(), eff_past, M, K, static_cast<int>(lc::kSeqTier4M),
            fake_kv.data(), kv_row_bytes);
        CHECK(ures.radix_passes == 3, "4M uses 3 radix passes");
        const char* err = nullptr;
        CHECK(nc::exact_union_verify_invariants(
                  topk_idx.data(), counts.data(), eff_past, M, K,
                  ures.unique_pos.data(), ures.union_count, ures.remapped_topk.data(), &err),
              err ? err : "Exact Union I1..I4 invariants hold");
        // Verify bit-exact gathered KV row matches original position for every valid (m, j)!
        int kv_mismatches = 0;
        for (int m = 0; m < M; ++m) {
            for (int j = 0; j < counts[static_cast<size_t>(m)]; ++j) {
                const int32_t orig = topk_idx[static_cast<size_t>(m * K + j)];
                const int32_t uid  = ures.remapped_topk[static_cast<size_t>(m * K + j)];
                if (std::memcmp(
                        ures.compact_kv.data() + static_cast<size_t>(uid) * kv_row_bytes,
                        fake_kv.data() + static_cast<size_t>(orig) * kv_row_bytes,
                        kv_row_bytes) != 0) {
                    ++kv_mismatches;
                }
            }
        }
        CHECK(kv_mismatches == 0, "Exact Union compact KV gather is bit-exact for M=7,8,11");
    }
}

static void test_deltaseam_nmdseam1_and_disjoint_mcard_d6() {
    lc::LongCtx4MConfig cfg{};
    cfg.delta_seam_inject = true;
    cfg.mcard_isolated_heap = true;
    cfg.refresh_noop_flag();
    lc::LongCtx4MController ctrl(cfg);

    // 1. Delta-Seam W=32 affine fold matches direct Householder GDP-H3 recurrence (< 1e-12).
    const int d_k = 8, d_v = 4, R = 3;
    std::mt19937 rng(99u);
    std::normal_distribution<double> nd(0.0, 0.2);
    std::vector<double> S0(static_cast<size_t>(d_v * d_k));
    for (double& x : S0) x = nd(rng);
    std::vector<double> S_direct = S0;
    std::vector<ds::GdpAffineStep> steps;
    for (int t = 0; t < 32; ++t) {
        double alpha = 0.92;
        double betas[3] = {0.1, 0.08, 0.06};
        double ks[24], vs[12];
        for (double& x : ks) x = nd(rng);
        for (double& x : vs) x = nd(rng);
        ds::apply_gdp_householder_direct_f64(S_direct, d_k, d_v, alpha, betas, ks, vs, R);
        steps.push_back(ds::build_gdp_householder_step_f64(d_k, d_v, alpha, betas, ks, vs, R));
    }
    const ds::GdpAffineStep folded = ds::fold_gdp_affine_range(steps, 0, steps.size(), d_k, d_v);
    const std::vector<double> S_fold = ds::apply_gdp_affine_state(S0, folded);
    CHECK(ds::frobenius_diff_f64(S_direct, S_fold) < 1e-12,
          "Delta-Seam W=32 affine fold matches direct GDP-H3 recurrence < 1e-12");

    // 2. NMDSEAM1 container serialize + validate + bit-flip corruption reject.
    ds::DeltaSeamBlockHeader hdr{};
    hdr.model_fingerprint = 0xCAFEBABE12345678ULL;
    hdr.anchor16_hash     = 0x0102030405060708ULL;
    hdr.block_tokens      = 64u;
    hdr.seam_w            = 32u;
    hdr.dsa_layers        = 9u;
    hdr.gdp_layers        = 32u;
    hdr.idx_format        = static_cast<uint32_t>(ds::IdxBlockFormat::WBalsa_38B_Backbone8);
    std::vector<uint8_t> kv_blob(9u * 240u * 64u, 0x3Au);
    std::vector<uint8_t> idx_blob(8u * 38u * 64u, 0x5Cu);
    std::vector<uint8_t> hyp_blob(128u, 0x7Eu);
    std::vector<uint8_t> container;
    CHECK(ds::serialize_block_container(
              hdr, kv_blob.data(), kv_blob.size(),
              idx_blob.data(), idx_blob.size(),
              hyp_blob.data(), hyp_blob.size(), container, true) == ds::BlockError::Ok,
          "NMDSEAM1 serialize succeeds");
    ds::DeltaSeamBlockHeader parsed{};
    CHECK(ctrl.validate_deltaseam_block(
              container.data(), container.size(),
              hdr.model_fingerprint, hdr.anchor16_hash, parsed, true) == ds::BlockError::Ok,
          "NMDSEAM1 validate succeeds via LongCtx4MController");
    container[ds::kDeltaSeamHeaderBytes + 7] ^= 0x01u;
    CHECK(ctrl.validate_deltaseam_block(
              container.data(), container.size(),
              hdr.model_fingerprint, hdr.anchor16_hash, parsed, true) == ds::BlockError::BadPayloadChecksum,
          "NMDSEAM1 rejects corrupted payload byte");

    // 3. .mcard fair water-fill mount plan (3 x 256 -> 256+256+256 = 768 under finalized Defect-D6).
    std::vector<ds::McardMeta> cards = {
        {"c1", "Spec A", 1, 10000, 300, 256, 1.0f},
        {"c2", "Spec B", 2, 10000, 300, 256, 1.0f},
        {"c3", "Spec C", 3, 10000, 300, 256, 1.0f},
    };
    const ds::McardMountPlan mp = ctrl.plan_mcards(cards);
    CHECK(mp.valid && mp.active_cards == 3 && mp.total_k_card == 768,
          "3 mcards capped strictly to K_card=768");
    CHECK(mp.per_card_quota[0] == 256 && mp.per_card_quota[1] == 256 && mp.per_card_quota[2] == 256,
          "3 mcards fair water-fill 256+256+256");

    // 4. Defect-D6 disjointness + K_card=0 bit-exact 0.0 delta + two-heap online softmax!
    const int n_slots = 64, d = 8;
    std::vector<double> q(d), keys(n_slots * d), vals(n_slots * d);
    for (double& x : q) x = nd(rng);
    for (double& x : keys) x = nd(rng);
    for (double& x : vals) x = nd(rng);

    std::vector<ds::LiveCandidate> live_cands;
    std::vector<ds::McardCandidate> card_cands;
    for (int i = 0; i < 32; ++i) {
        live_cands.push_back(ds::LiveCandidate{i, static_cast<float>(32 - i)});
    }
    // Intentionally inject overlapping slot IDs (0, 1, 5) into card_cands to verify Defect-D6!
    card_cands.push_back(ds::McardCandidate{0, 0, 100.0f, 5.0f, 1.0f});
    card_cands.push_back(ds::McardCandidate{1, 0, 99.0f, 5.0f, 1.0f});
    card_cands.push_back(ds::McardCandidate{5, 0, 98.0f, 5.0f, 1.0f});
    for (int i = 32; i < 56; ++i) {
        card_cands.push_back(ds::McardCandidate{i, 1, static_cast<float>(i), 0.5f, 1.0f});
    }

    // K_card = 0 -> bit-exact 0.0 delta!
    const ds::McardSelectionResult sel0 = ds::select_disjoint_heaps(live_cands, 16, card_cands, 0);
    CHECK(sel0.card_indices.empty(), "K_card=0 produces empty card selection");
    const auto live_b = ds::compute_online_softmax_branch_f64(
        q.data(), keys.data(), vals.data(), sel0.live_indices, nullptr, nullptr, 0.0, d, d, n_slots);
    const auto empty_b = ds::OnlineSoftmaxBranchF64{};
    const auto merged0 = ds::merge_two_heap_softmax_f64(live_b, empty_b);
    double max_delta0 = 0.0;
    for (int c = 0; c < d; ++c) max_delta0 = std::max(max_delta0, std::fabs(live_b.o[c] - merged0.o[c]));
    CHECK(max_delta0 == 0.0, "K_card=0 yields bit-exact 0.0 softmax delta");

    // K_card > 0 -> strictly disjoint & rejected overlap count == 3!
    const ds::McardSelectionResult sel = ds::select_disjoint_heaps(live_cands, 16, card_cands, 16);
    CHECK(sel.rejected_overlap_count == 3, "Defect-D6 rejects all 3 overlapping .mcard slot IDs");
    CHECK(lc::verify_k_live_k_card_disjoint(sel.live_indices, sel.card_indices, 16, 16),
          "I_live intersect I_card == empty set verified");

    // Verify two-heap online softmax equals monolithic softmax over I_live U I_card.
    const auto card_b = ds::compute_online_softmax_branch_f64(
        q.data(), keys.data(), vals.data(), sel.card_indices,
        sel.card_betas.data(), sel.card_etas.data(), 1.0, d, d, n_slots);
    const auto merged = ds::merge_two_heap_softmax_f64(live_b, card_b);

    std::vector<int32_t> uni = sel.live_indices;
    uni.insert(uni.end(), sel.card_indices.begin(), sel.card_indices.end());
    std::vector<float> biases(sel.live_indices.size(), 0.0f);
    biases.insert(biases.end(), sel.card_betas.begin(), sel.card_betas.end());
    std::vector<float> etas(sel.live_indices.size(), 0.0f);
    etas.insert(etas.end(), sel.card_etas.begin(), sel.card_etas.end());
    const auto mono = ds::compute_online_softmax_branch_f64(
        q.data(), keys.data(), vals.data(), uni, biases.data(), etas.data(), 1.0, d, d, n_slots);
    double max_err = 0.0;
    for (int c = 0; c < d; ++c) max_err = std::max(max_err, std::fabs(merged.o[c] - mono.o[c]));
    CHECK(max_err < 1e-12, "two-heap online softmax matches monolithic softmax < 1e-12");

    // 5. ROCm/hip#3887 DeviceHotSlotTable generation check.
    m4::DeviceHotSlotTable tbl{};
    tbl.slots[2].active_flags = m4::kM4HotSlotFlagValid;
    tbl.slots[2].seq_len = static_cast<int32_t>(lc::kSeqTier4M);
    tbl.slots[2].generation = 7ULL;
    m4::DeviceActiveSlotPointers out_ok{}, out_stale{};
    CHECK(m4::m4_resolve_hot_slot(tbl, 2, true, 7ULL, &out_ok) && out_ok.valid == 1,
          "hot-slot indirect bind succeeds with matching generation");
    CHECK(!m4::m4_resolve_hot_slot(tbl, 2, true, 6ULL, &out_stale) && out_stale.stale_error == 1,
          "hot-slot indirect bind rejects stale generation");
}

static void test_w3a3_p2_safety_fixes() {
    // 1. Signed int overflow checks (UBSan-clean for INT_MAX inputs).
    lc::LongCtx4MConfig cfg{};
    cfg.dsa_rqbalsa_4m = true;
    cfg.dsa_relay = true;
    cfg.mcard_isolated_heap = true;
    cfg.refresh_noop_flag();

    lc::LongCtx4MBudgetRequest req_ovf{};
    req_ovf.max_seq_len = lc::kSeqTier256K;
    req_ovf.free_vram_bytes = size_t(4) * lc::kGiB;
    req_ovf.max_spec_k = std::numeric_limits<int>::max();
    const lc::LongCtx4MBudgetPlan povf = lc::compute_longctx_4m_budget(req_ovf, cfg);
    CHECK(!povf.ok && povf.reject_reason == lc::BudgetRejectReason::InvalidGeometry,
          "max_spec_k=INT_MAX rejected without signed overflow");

    const lc::LongCtx4MLayerPlan lp_ovf = lc::plan_layer_step(
        lc::kSeqTier1M, 8, 2, 3, false, cfg, 4096, std::numeric_limits<int>::max());
    CHECK(lp_ovf.k_card == lc::kMaxMcardQuota && lp_ovf.mcard_heap_active &&
          lp_ovf.mcard_heap_disjoint_from_live,
          "k_card_per_card=INT_MAX clamped cleanly without signed overflow");

    // 2. Computed (non-hardcoded) disjointness flags.
    lc::LongCtx4MBudgetPlan uninit_bp{};
    CHECK(!uninit_bp.k_card_strictly_disjoint, "default budget plan does not assume disjointness");
    lc::LongCtx4MLayerPlan uninit_lp{};
    CHECK(!uninit_lp.mcard_heap_disjoint_from_live, "default layer plan does not assume disjointness");

    lc::LongCtx4MBudgetRequest req_ok{};
    req_ok.max_seq_len = lc::kSeqTier1M;
    req_ok.free_vram_bytes = size_t(4) * lc::kGiB;
    req_ok.active_mcard_count = 2;
    const lc::LongCtx4MBudgetPlan pok = lc::compute_longctx_4m_budget(req_ok, cfg);
    CHECK(pok.ok && pok.k_card_strictly_disjoint && pok.mcard_heap_vram_bytes > 0ULL,
          "verified budget plan confirms byte-range disjoint mcard heap");

    // 3. Defect-D6 byte-range overlap & null active mcard pointer checks.
    alignas(16) uint8_t arena[256] = {};
    auto* live_ptr  = reinterpret_cast<int32_t*>(arena + 0);    // [0, 64)
    auto* keys_ptr  = reinterpret_cast<uint32_t*>(arena + 64);  // [64, 128)
    auto* idx_ptr   = reinterpret_cast<int32_t*>(arena + 128);  // [128, 192)
    auto* card_ok   = reinterpret_cast<void*>(arena + 192);     // [192, 256)

    lc::LongCtx4MDispatchArgs dargs{};
    dargs.tier = lc::LongCtx4MTier::RqBalsa28_4M;
    dargs.M = 2;
    dargs.out_stride = 8;
    dargs.out_cap = 8;
    dargs.max_survivors = 16;
    dargs.live_survivor_idx = live_ptr;
    dargs.out_keys = keys_ptr;
    dargs.out_idx = idx_ptr;
    dargs.mcard_heap_active = true;
    dargs.mcard_heap_bytes = 64ULL;

    dargs.mcard_heap_ptr = nullptr;
    CHECK(lc::validate_dispatch_d6_disjoint(dargs) == lc::LongCtx4MDispatchStatus::NullPointer,
          "D6 rejects null mcard_heap_ptr when mcard_heap_active");

    // Exact overlap and partial interior overlap vs live_survivor_idx, out_keys, out_idx.
    dargs.mcard_heap_ptr = arena + 32; // overlaps live [0, 64)
    CHECK(lc::validate_dispatch_d6_disjoint(dargs) == lc::LongCtx4MDispatchStatus::AliasedMcardHeap,
          "D6 rejects partial byte-range overlap with live_survivor_idx");

    dargs.mcard_heap_ptr = arena + 96; // overlaps out_keys [64, 128)
    CHECK(lc::validate_dispatch_d6_disjoint(dargs) == lc::LongCtx4MDispatchStatus::AliasedMcardHeap,
          "D6 rejects partial byte-range overlap with out_keys");

    dargs.mcard_heap_ptr = arena + 160; // overlaps out_idx [128, 192)
    CHECK(lc::validate_dispatch_d6_disjoint(dargs) == lc::LongCtx4MDispatchStatus::AliasedMcardHeap,
          "D6 rejects partial byte-range overlap with out_idx");

    dargs.mcard_heap_ptr = reinterpret_cast<const void*>(std::numeric_limits<uintptr_t>::max() - 8ULL);
    CHECK(lc::validate_dispatch_d6_disjoint(dargs) == lc::LongCtx4MDispatchStatus::AliasedMcardHeap,
          "D6 fails closed on uintptr_t address wraparound");

    dargs.mcard_heap_ptr = card_ok; // [192, 256) strictly disjoint
    CHECK(lc::validate_dispatch_d6_disjoint(dargs) == lc::LongCtx4MDispatchStatus::Ok,
          "D6 accepts strictly disjoint mcard heap buffer");

    dargs.mcard_heap_active = false;
    dargs.mcard_heap_ptr = nullptr;
    CHECK(lc::validate_dispatch_d6_disjoint(dargs) == lc::LongCtx4MDispatchStatus::Ok,
          "D6 allows null mcard_heap_ptr when mcard_heap_active == false");

    // 4. RQ28 fail-closed null check for out_keys and out_idx.
    float dummy_f = 0.0f;
    uint32_t dummy_u = 0u;
    int32_t dummy_i = 0;
    lc::LongCtx4MDispatchArgs rq_args{};
    rq_args.q_heads = &dummy_f;
    rq_args.q_tail_or_res_norms = &dummy_f;
    rq_args.w_heads = &dummy_f;
    rq_args.m4_rq_rows_28 = &dummy_u;
    rq_args.m4_tail_rows_64 = &dummy_u;
    rq_args.m4_out_union_bitset = &dummy_u;
    rq_args.live_survivor_idx = &dummy_i;
    rq_args.m4_d_state = &dummy_u;
    rq_args.out_keys = nullptr;
    rq_args.out_idx = &dummy_i;
    CHECK(lc::validate_rq28_dispatch_ptrs(rq_args) == lc::LongCtx4MDispatchStatus::NullPointer,
          "RQ28 rejects null out_keys");
    rq_args.out_keys = &dummy_u;
    rq_args.out_idx = nullptr;
    CHECK(lc::validate_rq28_dispatch_ptrs(rq_args) == lc::LongCtx4MDispatchStatus::NullPointer,
          "RQ28 rejects null out_idx");
    rq_args.out_idx = &dummy_i;
    CHECK(lc::validate_rq28_dispatch_ptrs(rq_args) == lc::LongCtx4MDispatchStatus::Ok,
          "RQ28 accepts all non-null required pointers");

    // 5. RELAY guarded callback calls try_record_hop BEFORE invoking callback!
    lc::LongCtx4MController ctrl(cfg);
    ctrl.reset_turn_state();
    nc::RelayConfig rcfg{};
    rcfg.enabled = true;
    rcfg.max_spans_per_hop = 1u;
    rcfg.max_hops = 3u;
    rcfg.min_novelty_ratio = 0.05f;
    rcfg.span_len = 64u;
    rcfg.stride = 32u;

    int cb_calls = 0;
    const auto r_first = ctrl.run_guarded_relay_hop(
        5u, nc::RelayInterval{1000u, 1064u}, rcfg, [&]() {
            ++cb_calls;
            nc::RelayStepResult sr{};
            sr.executed = true;
            return sr;
        });
    CHECK(r_first.executed && cb_calls == 1, "first guarded relay hop executes callback once");

    // Duplicate bucket must NOT invoke callback!
    const auto r_dup_bkt = ctrl.run_guarded_relay_hop(
        5u, nc::RelayInterval{2000u, 2064u}, rcfg, [&]() {
            ++cb_calls;
            nc::RelayStepResult sr{};
            sr.executed = true;
            return sr;
        });
    CHECK(!r_dup_bkt.executed && cb_calls == 1, "duplicate RELAY bucket never executes callback");

    // Overlapping interval with fresh bucket must NOT invoke callback!
    const auto r_overlap = ctrl.run_guarded_relay_hop(
        6u, nc::RelayInterval{1032u, 1096u}, rcfg, [&]() {
            ++cb_calls;
            nc::RelayStepResult sr{};
            sr.executed = true;
            return sr;
        });
    CHECK(!r_overlap.executed && cb_calls == 1, "overlapping RELAY interval never executes callback");

    // 5-arg transactional overload rejects same-bucket-mod-64 collision without consuming hop!
    ctrl.reset_turn_state();
    auto make_needle = [](uint32_t pos, float w) {
        std::vector<nc::RelayAttnEntry> es;
        for (uint32_t k = 0; k < 4; ++k) {
            es.push_back(nc::RelayAttnEntry{0, 0, 10 + k, 0.02f, nc::RelayTokenKind::StructuralControl});
            es.push_back(nc::RelayAttnEntry{0, 1, pos + k, w, nc::RelayTokenKind::Document});
        }
        return es;
    };
    const auto h1 = ctrl.run_guarded_relay_hop(make_needle(499968u, 0.90f), 0u, 4194304u, 4194304ULL, rcfg);
    CHECK(h1.executed && ctrl.relay_guard().hops_remaining() == 1u, "transactional hop 1 recorded");
    // Place needle at offset +48 inside span (s0 + 64*stride) so (s0 + 63*stride)
    // misses it and the smaller-start tie-breaker selects (s0 + 64*stride) exact.
    const uint32_t collide_pos = h1.selected_spans[0].start + 64u * rcfg.stride + 48u;
    const auto h_col = ctrl.run_guarded_relay_hop(make_needle(collide_pos, 0.90f), 0u, 4194304u, 4194304ULL, rcfg);
    CHECK(!h_col.executed && ctrl.relay_guard().hops_remaining() == 1u,
          "5-arg transactional overload rejects duplicate mod-64 bucket without consuming hop");
}

int main() {
    test_env_loader_and_noop_gate();
    test_budget_all_5_tiers_and_oom();
    test_e2e_wbalsa38_and_rqbalsa28_zero_fn();
    test_homothetic_k_relay_3hop_and_exact_union();
    test_deltaseam_nmdseam1_and_disjoint_mcard_d6();
    test_w3a3_p2_safety_fixes();

    std::printf("[test_longctx_4m_controller_cpu] %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
