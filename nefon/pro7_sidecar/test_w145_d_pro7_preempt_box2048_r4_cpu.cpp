// ============================================================================
// WAVE-145-D CPU Unit Test (0% GPU, compact RSS <= 64 MiB)
// Verifies:
//   1. N97-H52B: 2LEVEL_BOX2048 + INT4_NRET3 budget, 0 false prunes across
//      >= 4,096 exact pages (streaming 1 MiB/block), >= 80% pruning on coherent
//      data, outward bound >= max dot(q, k_i), INT4 summary & fail-closed.
//   2. N97-Neon7 V12-B: OCuLink ZC_RING_PREEMPT @ S*=64 KiB slicer, clamping,
//      hard-reject >256 KiB unchunked under P0, atomic p0_pending yield,
//      DES proving P0 p99 < 400 us @ 6.2 & 4.2 GB/s vs >20,000 us unchunked.
//   3. N96-H43B: DEFICIT_WEIGHTED_PREEMPT R4 4-tier arbiter proving
//      STRICT_PRIORITY starves P3 (>50%) while DEFICIT_WEIGHTED keeps
//      P0 p99 < 400 us AND 0.0% P3 starvation (max wait < 15 ms).
//   4. settings_registry.hpp: all 3 new Bool flags default "0", 0 duplicates.
// ============================================================================

#define PRO7_CPU_TEST 1

#include "pro7_w145_d_preempt_box2048_r4.hpp"
#include "settings_registry.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

using namespace hf::nemochonk::w145d;

uint64_t g_checks = 0u;
uint64_t g_fails  = 0u;

void check_impl(bool cond, const char* expr, int line) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

float rand_signed(uint64_t& rng) noexcept {
    return static_cast<float>(splitmix64_uniform01(rng) * 2.0 - 1.0);
}

float dot128(const float* a, const float* b) noexcept {
    float s = 0.0f;
    for (uint32_t d = 0u; d < kIdxDim; ++d) {
        s += a[d] * b[d];
    }
    return s;
}

void test_pillar1_box2048_int4() {
    std::printf("--- Pillar 1: N97-H52B 2LEVEL_BOX2048 + INT4_NRET3 ---\n");

    // Budget checks (audited compact + runtime aligned struct)
    CHECK(kAudited4x2MBudget.total_bytes == 57115120ull);
    CHECK(std::fabs(kAudited4x2MBudget.total_mib - 54.4692) < 0.01);
    CHECK(kAudited4x2MBudget.total_mib <= 60.0);
    CHECK(kRuntimeStruct4x2MBudget.total_mib <= 60.0);
    CHECK(kAudited4x2MBudget.fits_opt_a);
    CHECK(kRuntimeStruct4x2MBudget.fits_opt_a);
    CHECK(kFlatFp16Page64_8LBytes > kOptAFreeScratchBytes);
    CHECK(kFlatFp16Page64_NRet3Bytes > kOptAFreeScratchBytes);

    // Analytical P0 latency checks
    const double p0_pruned = estimate_box2048_int4_p0_us(0.063, 500.0, 36.0);
    const double p0_worst  = estimate_box2048_int4_p0_us(1.000, 500.0, 36.0);
    std::printf("  budget: audited=%.3f MiB struct=%.3f MiB (cap 60.0 / OptA 148.725 MiB)\n",
                kAudited4x2MBudget.total_mib, kRuntimeStruct4x2MBudget.total_mib);
    std::printf("  P0 est: pruned(6.3%%)=%.2f us  worst(100%%)=%.2f us\n", p0_pruned, p0_worst);
    CHECK(p0_pruned < 60.0);
    CHECK(p0_worst < 160.0 && p0_worst < 400.0);
    CHECK(std::isnan(estimate_box2048_int4_p0_us(0.1, 0.0, 36.0)));
    CHECK(std::isnan(estimate_box2048_int4_p0_us(0.1, -500.0, 36.0)));
    CHECK(std::isnan(estimate_box2048_int4_p0_us(std::numeric_limits<double>::quiet_NaN(), 500.0, 36.0)));

    // Streaming test across 128 Box2048 super-blocks = 4,096 exact 64-tok pages (262,144 tokens)
    // using only ~1 MiB peak buffer!
    constexpr uint32_t kNumBoxes = 128u;
    constexpr uint32_t kTotalPages = kNumBoxes * kPagesPerBox2048; // 4,096 pages
    static_assert(kTotalPages >= 4096u);

    std::vector<float> block_keys(static_cast<size_t>(kBox2048Tokens) * kIdxDim);
    std::vector<Box2048Int8> boxes(kNumBoxes);
    std::vector<float> exact_max_dot(kNumBoxes, 0.0f);

    // Coherent target query q (positive on first 64 dims, negative on next 64 dims, unit-ish)
    uint64_t rng = 0x145D2048ULL;
    float q[kIdxDim]{};
    float q_norm2 = 0.0f;
    for (uint32_t d = 0u; d < kIdxDim; ++d) {
        q[d] = (d < 64u) ? 0.08838835f : -0.08838835f; // ~1/sqrt(128)
        q_norm2 += q[d] * q[d];
    }
    const float q_norm = std::sqrt(q_norm2);
    for (uint32_t d = 0u; d < kIdxDim; ++d) q[d] /= q_norm;

    constexpr uint32_t kNeedleBox = 73u;
    constexpr uint32_t kNeedlePageInBox = 19u;
    constexpr uint32_t kNeedleTokInPage = 41u;
    PageSummaryInt4 needle_page_i4{};
    float needle_score_exact = -1e30f;

    uint32_t false_prunes = 0u;
    uint32_t bound_violations = 0u;
    uint32_t pruned_count = 0u;
    uint32_t extra_query_violations = 0u;

    float q_rand[4][kIdxDim]{};
    for (uint32_t qi = 0u; qi < 4u; ++qi) {
        for (uint32_t d = 0u; d < kIdxDim; ++d) {
            q_rand[qi][d] = rand_signed(rng) * (qi == 3u ? 100.0f : 1.0f);
        }
    }

    for (uint32_t b = 0u; b < kNumBoxes; ++b) {
        // 8 coherent blocks aligned with q (including needle box), 120 blocks orthogonal/opposed.
        const bool hot_block = (b == kNeedleBox) || (b % 20u == 0u);
        float center[kIdxDim]{};
        for (uint32_t d = 0u; d < kIdxDim; ++d) {
            if (hot_block) {
                center[d] = q[d] * 2.5f + 0.01f * rand_signed(rng);
            } else {
                center[d] = -q[d] * (1.2f + 0.6f * static_cast<float>(b % 5u)) +
                            0.01f * rand_signed(rng);
            }
        }
        // Small intra-block coherent noise (sigma=0.02)
        for (uint32_t t = 0u; t < kBox2048Tokens; ++t) {
            float* row = block_keys.data() + static_cast<size_t>(t) * kIdxDim;
            for (uint32_t d = 0u; d < kIdxDim; ++d) {
                row[d] = center[d] + 0.02f * rand_signed(rng);
            }
        }

        // Plant an extreme needle inside kNeedleBox (strictly highest dot(q, k))
        if (b == kNeedleBox) {
            const uint32_t tok = kNeedlePageInBox * kPageTokens + kNeedleTokInPage;
            float* nrow = block_keys.data() + static_cast<size_t>(tok) * kIdxDim;
            for (uint32_t d = 0u; d < kIdxDim; ++d) {
                nrow[d] = q[d] * 8.0f;
            }
            needle_score_exact = dot128(q, nrow);
            needle_page_i4 = build_page_summary_int4(
                block_keys.data() + static_cast<size_t>(kNeedlePageInBox * kPageTokens) * kIdxDim,
                kPageTokens);
        }

        boxes[b] = build_box2048(block_keys.data(), kBox2048Tokens);
        CHECK(is_valid_box2048(boxes[b]));

        // Verify exact upper_bound >= max_{i in block} dot(q, k_i) for q and 4 random/scaled queries
        float bmax = -std::numeric_limits<float>::infinity();
        float bmax_q[4];
        for (uint32_t qi = 0u; qi < 4u; ++qi) {
            bmax_q[qi] = -std::numeric_limits<float>::infinity();
        }
        for (uint32_t t = 0u; t < kBox2048Tokens; ++t) {
            const float* row = block_keys.data() + static_cast<size_t>(t) * kIdxDim;
            const float d0 = dot128(q, row);
            if (d0 > bmax) bmax = d0;
            for (uint32_t qi = 0u; qi < 4u; ++qi) {
                const float dq = dot128(q_rand[qi], row);
                if (dq > bmax_q[qi]) bmax_q[qi] = dq;
            }
        }
        exact_max_dot[b] = bmax;
        const float ub = box2048_upper_bound(q, boxes[b]);
        if (!(ub >= bmax)) ++bound_violations;
        for (uint32_t qi = 0u; qi < 4u; ++qi) {
            const float ubq = box2048_upper_bound(q_rand[qi], boxes[b]);
            if (!(ubq >= bmax_q[qi])) ++extra_query_violations;
        }
    }

    const float threshold = 1.5f; // Above opposed blocks, well below hot blocks & needle
    for (uint32_t b = 0u; b < kNumBoxes; ++b) {
        const bool keep = box2048_should_keep(q, boxes[b], threshold);
        if (!keep) {
            ++pruned_count;
            if (exact_max_dot[b] >= threshold) {
                ++false_prunes;
            }
        }
    }
    const double prune_ratio = static_cast<double>(pruned_count) / static_cast<double>(kNumBoxes);
    std::printf("  exact pages=%u  blocks=%u  false_prunes=%u  bound_viol=%u  extra_viol=%u  pruned=%.2f%%\n",
                kTotalPages, kNumBoxes, false_prunes, bound_violations,
                extra_query_violations, prune_ratio * 100.0);

    CHECK(false_prunes == 0u);
    CHECK(bound_violations == 0u);
    CHECK(extra_query_violations == 0u);
    CHECK(prune_ratio >= 0.80);
    CHECK(box2048_should_keep(q, boxes[kNeedleBox], threshold));

    // Verify INT4 page summary scores needle strongly (close to exact 8.0)
    CHECK(is_valid_page_summary_int4(needle_page_i4));
    const float needle_sc_i4 = score_page_summary_int4(q, needle_page_i4);
    std::printf("  needle exact=%.3f  INT4_asym_score=%.3f\n", needle_score_exact, needle_sc_i4);
    CHECK(std::isfinite(needle_sc_i4));
    CHECK(needle_sc_i4 > needle_score_exact * 0.90f);

    // Partial tail box (valid_tokens = 37) + zero box
    std::vector<float> tail(37u * kIdxDim, 0.0f);
    for (uint32_t t = 0u; t < 37u; ++t) {
        for (uint32_t d = 0u; d < kIdxDim; ++d) {
            tail[static_cast<size_t>(t) * kIdxDim + d] = rand_signed(rng) * 3.0f;
        }
    }
    const Box2048Int8 tail_box = build_box2048(tail.data(), 37u);
    CHECK(is_valid_box2048(tail_box));
    CHECK(tail_box.valid_tokens == 37u);
    float tail_max = -std::numeric_limits<float>::infinity();
    for (uint32_t t = 0u; t < 37u; ++t) {
        tail_max = std::max(tail_max, dot128(q, tail.data() + static_cast<size_t>(t) * kIdxDim));
    }
    CHECK(box2048_upper_bound(q, tail_box) >= tail_max);

    std::vector<float> zeros(64u * kIdxDim, 0.0f);
    const Box2048Int8 zero_box = build_box2048(zeros.data(), 64u);
    CHECK(is_valid_box2048(zero_box));
    CHECK(box2048_upper_bound(q, zero_box) == 0.0f);

    // End-to-end 2-level scan smoke test
    std::vector<float> small_keys(64u * kIdxDim, 0.0f);
    for (uint32_t d = 0u; d < kIdxDim; ++d) small_keys[d] = q[d] * 5.0f;
    Box2048Int8 small_boxes[2];
    PageSummaryInt4 small_pages[2 * kPagesPerBox2048]{};
    small_boxes[0] = zero_box;
    small_boxes[1] = build_box2048(small_keys.data(), 64u);
    small_pages[kPagesPerBox2048] = build_page_summary_int4(small_keys.data(), 64u);
    const auto scan_res = scan_2level_box2048_int4(
        q, small_boxes, 2u, small_pages, 2u * kPagesPerBox2048, 1.0f, 4u);
    CHECK(scan_res.ok);
    CHECK(scan_res.n_pruned == 1u);
    CHECK(scan_res.n_kept == 1u && scan_res.kept_boxes[0] == 1u);
    CHECK(!scan_res.top_pages.empty() && scan_res.top_pages[0] == kPagesPerBox2048);

    // Fail-closed checks
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    CHECK(!is_valid_box2048(build_box2048(nullptr, 64u)));
    CHECK(!is_valid_box2048(build_box2048(zeros.data(), 0u)));
    CHECK(!is_valid_box2048(build_box2048(zeros.data(), kBox2048Tokens + 1u)));
    std::vector<float> nan_key(kIdxDim, 0.0f);
    nan_key[17] = qnan;
    CHECK(!is_valid_box2048(build_box2048(nan_key.data(), 1u)));
    Box2048Int8 inv_box = tail_box;
    inv_box.min_q[5] = 10;
    inv_box.max_q[5] = 9;
    CHECK(!is_valid_box2048(inv_box));
    CHECK(box2048_should_keep(q, inv_box, 1e9f)); // conservative keep!
    float q_nan[kIdxDim]{};
    q_nan[3] = qnan;
    CHECK(box2048_should_keep(q_nan, tail_box, 1e9f)); // conservative keep!
    CHECK(box2048_should_keep(q, tail_box, qnan));     // conservative keep!
    CHECK(!is_valid_page_summary_int4(build_page_summary_int4(nullptr, 64u)));
    CHECK(!is_valid_page_summary_int4(build_page_summary_int4(nan_key.data(), 1u)));
    CHECK(std::isnan(score_page_summary_int4(q_nan, needle_page_i4)));
}

void test_pillar2_oculink_64k_preempt() {
    std::printf("--- Pillar 2: N97-Neon7 V12-B OCuLink ZC_RING_PREEMPT @ 64 KiB ---\n");

    OculinkDmaConfig cfg{};
    CHECK(!cfg.enabled); // default OFF
    CHECK(plan_oculink_dma_transfer(cfg, 4096u, false).status == OculinkPlanStatus::Disabled);
    // Even disabled, unchunked > 256 KiB under active P0 is hard-rejected.
    CHECK(plan_oculink_dma_transfer(cfg, kOculinkMaxUnchunkedP0Bytes + 1u, true).status ==
          OculinkPlanStatus::RejectedUnchunkedUnderP0);

    cfg.enabled = true;
    // Clamp below 64 KiB and above 128 KiB
    cfg.slice_bytes = 4096u;
    auto p_lo = plan_oculink_dma_transfer(cfg, 200000u, true);
    CHECK(p_lo.status == OculinkPlanStatus::Ok && p_lo.clamped &&
          p_lo.effective_slice_b == kOculinkSliceStarBytes);
    cfg.slice_bytes = 512u * 1024u;
    auto p_hi = plan_oculink_dma_transfer(cfg, 512u * 1024u, true);
    CHECK(p_hi.status == OculinkPlanStatus::Ok && p_hi.clamped &&
          p_hi.effective_slice_b == kOculinkSliceMaxBytes);

    // Explicit unchunked bypass > 256 KiB under active P0 must hard-reject
    cfg.slice_bytes = kOculinkSliceStarBytes;
    CHECK(plan_oculink_dma_transfer(cfg, 300000u, true, true).status ==
          OculinkPlanStatus::RejectedUnchunkedUnderP0);
    // Invalid configs fail closed
    OculinkDmaConfig bad_cfg = cfg;
    bad_cfg.link_bw_gb_s = 0.0;
    CHECK(plan_oculink_dma_transfer(bad_cfg, 65536u, false).status == OculinkPlanStatus::InvalidConfig);
    bad_cfg = cfg;
    bad_cfg.link_bw_gb_s = std::numeric_limits<double>::quiet_NaN();
    CHECK(plan_oculink_dma_transfer(bad_cfg, 65536u, false).status == OculinkPlanStatus::InvalidConfig);

    // Preemptive atomic p0_pending scheduler test on 154.375 MiB Git-HEAD burst
    OculinkDmaSliceScheduler sched(cfg);
    const uint64_t git_bytes = static_cast<uint64_t>(kOculinkGitHeadBurstBytes);
    uint32_t yielded = 0u;
    uint32_t seen_slices = 0u;
    auto rep = sched.execute_preemptive(
        git_bytes,
        OculinkTransferKind::GitHead,
        [&](const OculinkDmaSlice& sl) {
            ++seen_slices;
            CHECK(sl.length_bytes <= kOculinkSliceStarBytes);
            if (seen_slices % 500u == 0u) {
                sched.set_p0_pending(true);
            }
            return true;
        },
        [&]() {
            ++yielded;
            sched.set_p0_pending(false);
        });
    CHECK(rep.status == OculinkPlanStatus::Ok);
    CHECK(rep.completed);
    CHECK(rep.bytes_sent == git_bytes);
    CHECK(rep.preemptions == 4u && yielded == 4u);
    CHECK(rep.slices_sent == 2470u); // 154.375 * 1024 / 64 = 2470 exact!

    // DES 1: Unchunked 154.375 MiB @ 6.2 GB/s -> MUST violate > 20,000 us!
    OculinkDesParams dp_unch{};
    dp_unch.link_bw_gb_s = kOculinkNominalBwGbS;
    dp_unch.slice_bytes = 0u; // unchunked
    const auto m_unch = run_oculink_preempt_des(dp_unch);
    CHECK(m_unch.ok);

    // DES 2: ZC_RING_PREEMPT @ S*=64 KiB, 6.2 GB/s nominal
    OculinkDesParams dp_nom{};
    dp_nom.link_bw_gb_s = kOculinkNominalBwGbS;
    dp_nom.slice_bytes = kOculinkSliceStarBytes;
    dp_nom.zc_ring_mode = true;
    const auto m_nom = run_oculink_preempt_des(dp_nom);
    CHECK(m_nom.ok);

    // DES 3: ZC_RING_PREEMPT @ S*=64 KiB, 4.2 GB/s degraded
    OculinkDesParams dp_deg = dp_nom;
    dp_deg.link_bw_gb_s = kOculinkDegradedBwGbS;
    const auto m_deg = run_oculink_preempt_des(dp_deg);
    CHECK(m_deg.ok);

    std::printf("  UNCHUNKED  6.2G: P0 p99=%.1f us  max=%.1f us  HOL p99=%.1f us  GP=%.2f%%\n",
                m_unch.p0_p99_us, m_unch.p0_max_us, m_unch.hol_p99_us, m_unch.link_goodput_pct);
    std::printf("  ZC_64KiB   6.2G: P0 p99=%.1f us  max=%.1f us  HOL p99=%.1f us  GP=%.2f%%\n",
                m_nom.p0_p99_us, m_nom.p0_max_us, m_nom.hol_p99_us, m_nom.link_goodput_pct);
    std::printf("  ZC_64KiB   4.2G: P0 p99=%.1f us  max=%.1f us  HOL p99=%.1f us  GP=%.2f%%\n",
                m_deg.p0_p99_us, m_deg.p0_max_us, m_deg.hol_p99_us, m_deg.link_goodput_pct);

    CHECK(m_unch.p0_p99_us > 20000.0);
    CHECK(m_nom.p0_p99_us < kOculinkP0SlaUs);
    CHECK(m_deg.p0_p99_us < kOculinkP0SlaUs);
    CHECK(m_nom.link_goodput_pct >= 95.0);
    CHECK(m_deg.link_goodput_pct >= 95.0);
}

void test_pillar3_r4_deficit_arbiter() {
    std::printf("--- Pillar 3: N96-H43B R4 4-Tier Arbiter (180 ms Burst) ---\n");

    R4ArbiterConfig cfg{};
    CHECK(!cfg.enabled); // default OFF
    CHECK(!run_r4_burst_sim(cfg).ok);

    cfg.enabled = true;

    // Negative control: UNPREEMPTED
    R4ArbiterConfig c_unp = cfg;
    c_unp.policy = R4ArbiterPolicy::Unpreempted;
    const auto r_unp = run_r4_burst_sim(c_unp, 180.0, 870.0, 250.0, 220.0);
    CHECK(r_unp.ok);

    // Negative control: STRICT_PRIORITY -> P0 ok, P3 starved > 50%
    R4ArbiterConfig c_str = cfg;
    c_str.policy = R4ArbiterPolicy::StrictPriority;
    const auto r_str = run_r4_burst_sim(c_str, 180.0, 870.0, 250.0, 220.0);
    CHECK(r_str.ok);

    // Winner: DEFICIT_WEIGHTED_PREEMPT -> P0 p99 < 400 us AND 0.0% P3 starvation (< 15 ms)
    R4ArbiterConfig c_def = cfg;
    c_def.policy = R4ArbiterPolicy::DeficitWeightedPreempt;
    const auto r_def = run_r4_burst_sim(c_def, 180.0, 870.0, 250.0, 220.0);
    CHECK(r_def.ok);

    std::printf("  UNPREEMPTED: P0 p99=%.1f us  P3 served=%u  starve=%.1f%%  maxW=%.2f ms\n",
                r_unp.tiers[0].p99_lat_us, r_unp.tiers[3].served,
                r_unp.tiers[3].starve_pct, r_unp.tiers[3].max_wait_us / 1000.0);
    std::printf("  STRICT_PRIO: P0 p99=%.1f us  P3 served=%u  starve=%.1f%%  maxW=%.2f ms\n",
                r_str.tiers[0].p99_lat_us, r_str.tiers[3].served,
                r_str.tiers[3].starve_pct, r_str.tiers[3].max_wait_us / 1000.0);
    std::printf("  DEFICIT_WTD: P0 p99=%.1f us  P3 served=%u  starve=%.1f%%  maxW=%.2f ms\n",
                r_def.tiers[0].p99_lat_us, r_def.tiers[3].served,
                r_def.tiers[3].starve_pct, r_def.tiers[3].max_wait_us / 1000.0);

    CHECK(r_unp.tiers[0].p99_lat_us > 400.0);
    CHECK(r_str.tiers[0].p99_lat_us < 400.0);
    CHECK(r_str.tiers[3].starve_pct > 50.0);
    CHECK(r_def.tiers[0].p99_lat_us < 400.0);
    CHECK(r_def.tiers[3].starve_pct == 0.0);
    CHECK(r_def.tiers[3].max_wait_us < 15000.0);

    // Fail-closed: unpaced P0 rejected when require_paced_p0=true
    const auto r_unpaced = run_r4_burst_sim(c_def, 180.0, 200.0, 250.0, 220.0);
    CHECK(!r_unpaced.ok && !r_unpaced.paced_p0_ok);

    // Fail-closed: invalid quanta / weight / NaN / zero bandwidth
    R4ArbiterConfig bad = c_def;
    bad.bg_quantum_us[2] = 0.0;
    CHECK(!run_r4_burst_sim(bad).ok);
    bad = c_def;
    bad.bg_weights[0] = std::numeric_limits<double>::quiet_NaN();
    CHECK(!run_r4_burst_sim(bad).ok);
    bad = c_def;
    bad.link_bw_gb_s = 0.0;
    CHECK(!run_r4_burst_sim(bad).ok);
    bad = c_def;
    bad.aging_threshold_us = -1.0;
    CHECK(!run_r4_burst_sim(bad).ok);
}

void test_settings_registry() {
    std::printf("--- Settings Registry Verification ---\n");
    const auto& specs = hf::settings::registry();
    std::unordered_set<std::string> seen;
    uint32_t dupes = 0u;
    bool found_box = false, found_ocl = false, found_r4 = false;

    for (const auto& s : specs) {
        const std::string name(s.name);
        if (!seen.insert(name).second) {
            ++dupes;
            std::fprintf(stderr, "[FAIL] duplicate setting: %s\n", s.name);
        }
        if (name == "NEFON_PRO7_2LEVEL_BOX2048_INT4") {
            found_box = true;
            CHECK(s.type == hf::settings::Type::Bool);
            CHECK(std::strcmp(s.default_value, "0") == 0);
        } else if (name == "NEFON_PRO7_OCULINK_64K_PREEMPT") {
            found_ocl = true;
            CHECK(s.type == hf::settings::Type::Bool);
            CHECK(std::strcmp(s.default_value, "0") == 0);
        } else if (name == "NEFON_PRO7_R4_DEFICIT_ARBITER") {
            found_r4 = true;
            CHECK(s.type == hf::settings::Type::Bool);
            CHECK(std::strcmp(s.default_value, "0") == 0);
        }
    }
    std::printf("  TOTAL_SETTINGS_KEYS=%zu  DUP_KEYS=%u\n", specs.size(), dupes);
    CHECK(dupes == 0u);
    CHECK(found_box && found_ocl && found_r4);
}

} // namespace

int main() {
    test_pillar1_box2048_int4();
    test_pillar2_oculink_64k_preempt();
    test_pillar3_r4_deficit_arbiter();
    test_settings_registry();

    std::printf("=== WAVE-145-D SUMMARY: checks=%llu fails=%llu ===\n",
                static_cast<unsigned long long>(g_checks),
                static_cast<unsigned long long>(g_fails));
    return (g_fails == 0u) ? 0 : 1;
}
