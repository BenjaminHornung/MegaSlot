// ============================================================================
// W29-8: Offline CPU unit + benchmark tests for
//        nefon/include/nemochonk_fps_lens_spec.hpp
//
// 0% GPU. Deterministic. No network, no files, no ports.
//
// Suites:
//   1. ExpertBitset512 popcount, marginal union, dead-lane filtering,
//      extract_ids round-trip, and monotone submodularity law.
//   2. VerifyCostModel OLS fitting (R^2 > 0.99 vs architecture-blind baseline)
//      and online RLS convergence + invalid-sample rejection.
//   3. FpsSlateSelector correctness: B=1 tree/chain packing, ancestor-closed
//      invariant, InfGram tie-break, exact match vs brute-force reference,
//      and CG-ASS whole-row dead-lane invariant (trap T1).
//   4. B=4, T=0.7 goodput lift (+15-30%+ vs unconditional K=1) AND zero
//      regression on greedy B=4.
//   5. LensStagePrefetchPlanner: 96 MiB MALL cap (22 pinned / 33 evictable),
//      competing-claimant arbitration (never overflows), warm-set skip,
//      router-lens top-k scorer, and recall-collapse stop rule.
//   6. Hot-path latency benchmark (< 5 us/step on 7950X3D).
// ============================================================================

#include "nemochonk_fps_lens_spec.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

namespace fl = hf::nemochonk::fps_lens;

namespace {

int g_passed = 0;
int g_failed = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__,     \
                         #cond);                                               \
            ++g_failed;                                                        \
        } else {                                                               \
            ++g_passed;                                                        \
        }                                                                      \
    } while (0)

#define CHECK_MSG(cond, fmt, ...)                                              \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL [%s:%d]: %s | " fmt "\n", __FILE__,     \
                         __LINE__, #cond, __VA_ARGS__);                        \
            ++g_failed;                                                        \
        } else {                                                               \
            ++g_passed;                                                        \
        }                                                                      \
    } while (0)

fl::ExpertBitset512 make_random_bitset(std::mt19937_64& rng, int k) {
    fl::ExpertBitset512 bs;
    std::uniform_int_distribution<int> dist(0, fl::kNumExperts512 - 1);
    int added = 0;
    while (added < k) {
        const int e = dist(rng);
        if (!bs.test(e)) {
            bs.set(e);
            ++added;
        }
    }
    return bs;
}

// Reference non-cached greedy selector (used to prove exact equivalence with
// FpsSlateSelector's incremental marginal cache).
fl::FpsSlateResult brute_force_select_slate(
    int batch_size,
    int fixed_graph_m,
    bool fixed_row_mode,
    const fl::ExpertBitset512* root_masks,
    const fl::FpsSlateCandidate* cands,
    int num_cands,
    const fl::VerifyCostModel& cm,
    const fl::FpsSlateConfig& cfg) {
    fl::FpsSlateResult res;
    const int L = cfg.num_moe_layers;
    const int B = batch_size;
    const int M_cap = fixed_row_mode ? fixed_graph_m : cfg.max_verify_m;
    res.total_rows = M_cap;
    res.root_rows = B;
    res.active_rows = B;

    std::vector<fl::ExpertBitset512> u(static_cast<size_t>(L));
    for (int s = 0; s < B; ++s) {
        res.active_mask |= static_cast<uint16_t>(1u << s);
        if (root_masks) {
            for (int l = 0; l < L; ++l) {
                u[static_cast<size_t>(l)].union_inplace(root_masks[s * L + l]);
            }
        }
    }
    int cur_unique = 0;
    for (int l = 0; l < L; ++l) {
        cur_unique += u[static_cast<size_t>(l)].popcount();
    }
    int cur_depth = 1;
    double cur_acc = static_cast<double>(B) * cfg.root_expected_acc;
    double cur_ms = cm.predict_ms(cur_depth, B, cur_unique);
    double cur_gp = cur_acc / cur_ms;

    std::vector<int> sel(static_cast<size_t>(num_cands), 0);
    int draft_budget = M_cap - B;
    int pack_cursor = B;
    for (int round = 0; round < draft_budget && round < num_cands; ++round) {
        int best = -1;
        double best_score = cur_gp + cfg.min_marginal_ratio_eps;
        double best_ratio = best_score;
        double best_dt = 0.0;
        int best_df = 0;
        int best_nd = cur_depth;
        for (int i = 0; i < num_cands; ++i) {
            if (sel[static_cast<size_t>(i)]) continue;
            const auto& c = cands[i];
            if (c.p_accept <= 0.0f || c.depth > cfg.max_depth || c.slot_idx >= B) continue;
            if (fixed_row_mode && (c.fixed_row_idx < B || c.fixed_row_idx >= M_cap || res.is_row_active(c.fixed_row_idx))) continue;
            if (cfg.enforce_ancestor_closed && c.parent_idx >= 0 && !sel[static_cast<size_t>(c.parent_idx)]) continue;

            int df = c.expert_masks ? fl::marginal_union_sum(u.data(), c.expert_masks, L) : 0;
            int nd = std::max(cur_depth, static_cast<int>(c.depth) + 1);
            double dt = std::max(1e-12, cm.marginal_ms(nd - cur_depth, 1.0, df) + std::max(0.0, static_cast<double>(c.extra_cost_ms)));
            double ratio = static_cast<double>(c.p_accept) / dt;
            double score = ratio + ((c.source == fl::DraftSource::InfGram) ? cfg.infgram_tie_bonus : 0.0);
            if (ratio > cur_gp + cfg.min_marginal_ratio_eps) {
                bool take = false;
                if (best < 0) take = true;
                else if (score > best_score + 1e-15) take = true;
                else if (std::fabs(score - best_score) <= 1e-15 &&
                         static_cast<double>(c.p_accept) > static_cast<double>(cands[best].p_accept)) take = true;
                if (take) {
                    best = i;
                    best_score = score;
                    best_ratio = ratio;
                    best_dt = dt;
                    best_df = df;
                    best_nd = nd;
                }
            }
        }
        (void)best_ratio;
        if (best < 0) break;
        sel[static_cast<size_t>(best)] = 1;
        res.candidate_accepted[best] = 1;
        int row = fixed_row_mode ? cands[best].fixed_row_idx : pack_cursor++;
        res.active_mask |= static_cast<uint16_t>(1u << row);
        ++res.active_rows;
        ++res.active_draft_rows;
        cur_depth = best_nd;
        cur_unique += best_df;
        cur_acc += static_cast<double>(cands[best].p_accept);
        cur_ms += best_dt;
        cur_gp = cur_acc / cur_ms;
        if (cands[best].expert_masks) {
            for (int l = 0; l < L; ++l) {
                u[static_cast<size_t>(l)].union_inplace(cands[best].expert_masks[l]);
            }
        }
    }
    res.total_unique_experts = cur_unique;
    res.expected_accepted_tokens = cur_acc;
    res.predicted_verify_ms = cur_ms;
    res.predicted_goodput_tok_per_ms = cur_gp;
    return res;
}

// ============================================================================
// Suite 1: ExpertBitset512 & Submodularity
// ============================================================================
void test_bitset512_and_submodularity() {
    std::printf("[Suite 1] ExpertBitset512 & submodularity\n");

    fl::ExpertBitset512 bs;
    CHECK(bs.empty());
    CHECK(bs.popcount() == 0);

    // Boundary bits + dead-lane sentinel (-1) + OOB (>= 512)
    const int32_t ids[] = {-1, -42, 0, 63, 64, 127, 128, 255, 511, 512, 999};
    bs = fl::ExpertBitset512::from_ids(ids, static_cast<int>(sizeof(ids) / sizeof(ids[0])));
    CHECK(!bs.empty());
    CHECK(bs.popcount() == 7);
    CHECK(bs.test(0) && bs.test(63) && bs.test(64) && bs.test(127) &&
          bs.test(128) && bs.test(255) && bs.test(511));
    CHECK(!bs.test(-1) && !bs.test(1) && !bs.test(510) && !bs.test(512));

    int32_t extracted[16] = {};
    const int n_ext = bs.extract_ids(extracted, 16);
    CHECK(n_ext == 7);
    const int32_t expected[] = {0, 63, 64, 127, 128, 255, 511};
    for (int i = 0; i < 7; ++i) {
        CHECK(extracted[i] == expected[i]);
    }

    bs.reset(128);
    CHECK(bs.popcount() == 6 && !bs.test(128));

    // Exactness vs bool[512] reference + monotone submodularity law
    std::mt19937_64 rng(0xC0FE2026ULL);
    std::uniform_int_distribution<int> kdist(1, 60);
    for (int t = 0; t < 1000; ++t) {
        const auto a = make_random_bitset(rng, kdist(rng));
        const auto b = make_random_bitset(rng, kdist(rng));
        int ref_u = 0, ref_o = 0, ref_m = 0;
        for (int e = 0; e < 512; ++e) {
            const bool ta = a.test(e), tb = b.test(e);
            if (ta || tb) ++ref_u;
            if (ta && tb) ++ref_o;
            if (tb && !ta) ++ref_m;
        }
        CHECK(a.union_count(b) == ref_u);
        CHECK(a.overlap_count(b) == ref_o);
        CHECK(a.marginal_union_count(b) == ref_m);
        CHECK((a | b).popcount() == ref_u);
        CHECK((a & b).popcount() == ref_o);
        CHECK(a.marginal_union_count(b) == ref_u - a.popcount());
    }

    // Submodularity: A <= B => marginal(C | B) <= marginal(C | A)
    for (int t = 0; t < 500; ++t) {
        const auto a = make_random_bitset(rng, kdist(rng));
        const auto extra = make_random_bitset(rng, kdist(rng));
        const auto b = a | extra; // A subset of B
        const auto c = make_random_bitset(rng, kdist(rng));
        CHECK(a.is_subset_of(b));
        const int marg_a = a.marginal_union_count(c);
        const int marg_b = b.marginal_union_count(c);
        CHECK(marg_b <= marg_a);
        CHECK(marg_b >= 0);
        CHECK(b.union_count(c) - b.popcount() == marg_b);
    }
}

// ============================================================================
// Suite 2: VerifyCostModel OLS & Online RLS Calibration
// ============================================================================
void test_cost_model_calibration() {
    std::printf("[Suite 2] VerifyCostModel OLS & online RLS\n");

    const fl::VerifyCostModel truth{3.20, 0.22, 0.34, 0.0085};
    std::mt19937_64 rng(0x512E0A11ULL);
    std::uniform_int_distribution<int> d_dist(1, 5);
    std::uniform_int_distribution<int> w_dist(1, 16);
    std::uniform_real_distribution<double> frac_dist(0.35, 1.0);
    std::normal_distribution<double> noise(0.0, 0.08);

    std::vector<fl::TelemetrySample> train(400);
    std::vector<fl::TelemetrySample> test(200);

    auto gen_sample = [&]() {
        fl::TelemetrySample s;
        s.depth = static_cast<double>(d_dist(rng));
        s.width = static_cast<double>(w_dist(rng));
        // Unique experts depends heavily on routing overlap (not just W!)
        s.unique_experts = s.width * 280.0 * frac_dist(rng);
        s.verify_ms = truth.predict_ms(s.depth, s.width, s.unique_experts) + noise(rng);
        return s;
    };
    for (auto& s : train) s = gen_sample();
    for (auto& s : test) s = gen_sample();

    fl::VerifyCostModel ols_model;
    const auto ols_metrics = fl::fit_ols(train.data(), train.size(), ols_model);
    fl::VerifyCostModel blind_model;
    const auto blind_metrics = fl::fit_ols_no_footprint(train.data(), train.size(), blind_model);

    CHECK(ols_metrics.well_conditioned);
    CHECK_MSG(ols_metrics.r_squared > 0.99, "OLS R^2=%.6f", ols_metrics.r_squared);
    CHECK_MSG(ols_metrics.r_squared > blind_metrics.r_squared + 0.05,
              "Footprint R^2=%.4f vs blind R^2=%.4f",
              ols_metrics.r_squared, blind_metrics.r_squared);
    CHECK(std::fabs(ols_model.C0 - truth.C0) < 0.15);
    CHECK(std::fabs(ols_model.Cd - truth.Cd) < 0.03);
    CHECK(std::fabs(ols_model.Cw - truth.Cw) < 0.03);
    CHECK(std::fabs(ols_model.Ce - truth.Ce) < 0.0005);

    std::printf("  OLS fit:   R^2=%.5f  RMSE=%.4f ms  [C0=%.3f Cd=%.3f Cw=%.3f Ce=%.5f]\n",
                ols_metrics.r_squared, ols_metrics.rmse_ms,
                ols_model.C0, ols_model.Cd, ols_model.Cw, ols_model.Ce);
    std::printf("  No-E fit:  R^2=%.5f  RMSE=%.4f ms  (delta R^2 = +%.5f)\n",
                blind_metrics.r_squared, blind_metrics.rmse_ms,
                ols_metrics.r_squared - blind_metrics.r_squared);

    // Online RLS convergence
    fl::VerifyCostModelRls rls(fl::VerifyCostModel{1.0, 0.5, 0.1, 0.001}, 0.999);
    CHECK(!rls.update(1.0, 2.0, 300.0, std::numeric_limits<double>::quiet_NaN()));
    CHECK(!rls.update(1.0, 2.0, 300.0, -1.0));
    CHECK(rls.sample_count() == 0);

    for (const auto& s : train) {
        CHECK(rls.update(s));
    }
    const fl::VerifyCostModel rls_model = rls.export_model(true);
    const auto rls_eval = fl::evaluate_cost_model(rls_model, test.data(), test.size());
    CHECK_MSG(rls_eval.r_squared > 0.99, "Held-out RLS R^2=%.6f", rls_eval.r_squared);
    CHECK(rls_model.is_physical());
    std::printf("  RLS test:  R^2=%.5f  RMSE=%.4f ms  [C0=%.3f Cd=%.3f Cw=%.3f Ce=%.5f]\n",
                rls_eval.r_squared, rls_eval.rmse_ms,
                rls_model.C0, rls_model.Cd, rls_model.Cw, rls_model.Ce);
}

// ============================================================================
// Suite 3: FpsSlateSelector Exactness, Ancestor-Closed, InfGram Tie & CG-ASS
// ============================================================================
void test_fps_slate_correctness() {
    std::printf("[Suite 3] FpsSlateSelector correctness & CG-ASS invariants\n");

    const int L = 28;
    fl::FpsSlateConfig cfg;
    cfg.num_moe_layers = L;
    cfg.max_verify_m = 16;
    fl::FpsSlateSelector selector(cfg);
    const fl::VerifyCostModel cm;

    // 3a. Expert overlap preference: two identical p_accept candidates, one overlaps root
    std::vector<fl::ExpertBitset512> root(static_cast<size_t>(L));
    std::vector<fl::ExpertBitset512> overlap_mask(static_cast<size_t>(L));
    std::vector<fl::ExpertBitset512> disjoint_mask(static_cast<size_t>(L));
    for (int l = 0; l < L; ++l) {
        for (int k = 0; k < 10; ++k) {
            root[static_cast<size_t>(l)].set(k);
            overlap_mask[static_cast<size_t>(l)].set(k);        // 0 new experts!
            disjoint_mask[static_cast<size_t>(l)].set(100 + k); // 280 new experts!
        }
    }
    fl::FpsSlateCandidate pair[2];
    pair[0].token_id = 101; pair[0].p_accept = 0.45f; pair[0].depth = 1;
    pair[0].expert_masks = disjoint_mask.data();
    pair[1].token_id = 102; pair[1].p_accept = 0.45f; pair[1].depth = 1;
    pair[1].expert_masks = overlap_mask.data();
    const auto overlap_res = selector.select_slate(1, root.data(), pair, 2, cm);
    CHECK(overlap_res.candidate_accepted[1] == 1);
    CHECK(overlap_res.candidate_accepted[0] == 0);
    CHECK(overlap_res.total_unique_experts == 280);

    // 3b. InfGram tie-break preference on equal p_accept and identical mask
    fl::FpsSlateCandidate tie[2];
    tie[0].token_id = 201; tie[0].p_accept = 0.80f; tie[0].depth = 1;
    tie[0].source = fl::DraftSource::Mtp; tie[0].expert_masks = overlap_mask.data();
    tie[1].token_id = 202; tie[1].p_accept = 0.80f; tie[1].depth = 1;
    tie[1].source = fl::DraftSource::InfGram; tie[1].expert_masks = overlap_mask.data();
    fl::FpsSlateConfig tie_cfg = cfg;
    tie_cfg.max_verify_m = 2; // room for only 1 draft
    fl::FpsSlateSelector tie_sel(tie_cfg);
    const auto tie_res = tie_sel.select_slate(1, root.data(), tie, 2, cm);
    CHECK(tie_res.candidate_accepted[1] == 1);
    CHECK(tie_res.candidate_accepted[0] == 0);

    // 3c. Ancestor-closed constraint: high-p child cannot enter if parent dropped
    fl::FpsSlateCandidate chain[2];
    chain[0].token_id = 301; chain[0].parent_idx = -1; chain[0].depth = 1;
    chain[0].p_accept = 0.05f; chain[0].expert_masks = disjoint_mask.data();
    chain[1].token_id = 302; chain[1].parent_idx = 0; chain[1].depth = 2;
    chain[1].p_accept = 0.99f; chain[1].expert_masks = overlap_mask.data();
    const auto chain_res = selector.select_slate(1, root.data(), chain, 2, cm);
    CHECK(chain_res.candidate_accepted[0] == 0);
    CHECK(chain_res.candidate_accepted[1] == 0);
    CHECK(chain_res.dropped_parent == 1);

    // 3d. Randomized differential test vs brute-force non-cached reference (200 cases)
    std::mt19937_64 rng(0xFEEDB00CULL);
    std::uniform_real_distribution<float> pdist(0.05f, 0.95f);
    for (int t = 0; t < 200; ++t) {
        const bool fixed_mode = (t % 2) == 1;
        const int B = fixed_mode ? 4 : 1;
        const int N = fixed_mode ? 4 : (4 + (t % 13));
        const int fixed_M = 8;

        std::vector<fl::ExpertBitset512> rmasks(static_cast<size_t>(B * L));
        for (auto& m : rmasks) m = make_random_bitset(rng, 10);

        std::vector<fl::ExpertBitset512> cmasks(static_cast<size_t>(N * L));
        for (auto& m : cmasks) m = make_random_bitset(rng, 10);

        std::vector<fl::FpsSlateCandidate> cands(static_cast<size_t>(N));
        for (int i = 0; i < N; ++i) {
            cands[static_cast<size_t>(i)].token_id = 1000 + i;
            cands[static_cast<size_t>(i)].p_accept = pdist(rng);
            cands[static_cast<size_t>(i)].slot_idx = fixed_mode ? static_cast<uint8_t>(i) : 0;
            cands[static_cast<size_t>(i)].fixed_row_idx = fixed_mode ? static_cast<int16_t>(B + i) : -1;
            if (!fixed_mode && i > 0 && (rng() % 2 == 0)) {
                const int p = static_cast<int>(rng() % static_cast<uint64_t>(i));
                cands[static_cast<size_t>(i)].parent_idx = static_cast<int16_t>(p);
                cands[static_cast<size_t>(i)].depth = static_cast<uint8_t>(cands[static_cast<size_t>(p)].depth + 1);
            } else {
                cands[static_cast<size_t>(i)].parent_idx = -1;
                cands[static_cast<size_t>(i)].depth = 1;
            }
            cands[static_cast<size_t>(i)].source = (rng() % 3 == 0) ? fl::DraftSource::InfGram : fl::DraftSource::Mtp;
            cands[static_cast<size_t>(i)].expert_masks = cmasks.data() + i * L;
        }

        const auto fast = fixed_mode
                              ? selector.select_fixed_row_slate(B, fixed_M, rmasks.data(), cands.data(), N, cm)
                              : selector.select_slate(B, rmasks.data(), cands.data(), N, cm);
        const auto ref = brute_force_select_slate(B, fixed_M, fixed_mode, rmasks.data(), cands.data(), N, cm, cfg);

        CHECK(fast.active_mask == ref.active_mask);
        CHECK(fast.total_unique_experts == ref.total_unique_experts);
        CHECK(fast.active_draft_rows == ref.active_draft_rows);
        CHECK(std::fabs(fast.predicted_goodput_tok_per_ms - ref.predicted_goodput_tok_per_ms) < 1e-12);
        for (int i = 0; i < N; ++i) {
            CHECK(fast.candidate_accepted[i] == ref.candidate_accepted[i]);
        }

        // Verify CG-ASS whole-row dead-lane invariant (trap T1)
        std::vector<int32_t> topk(static_cast<size_t>(fast.total_rows * fl::kDefaultTopK), 7);
        fast.apply_whole_row_dead_lanes(topk.data(), fl::kDefaultTopK);
        CHECK(fast.verify_whole_row_invariant(topk.data(), fl::kDefaultTopK));
    }
}

// ============================================================================
// Suite 4: B=4, T=0.7 Goodput Lift (+15-30%+) & Greedy B=4 Zero Regression
// ============================================================================
void test_b4_t07_and_greedy_goodput() {
    std::printf("[Suite 4] B=4 T=0.7 goodput lift & greedy B=4 parity\n");

    const int L = 28;
    const int B = 4;
    const int fixed_M = 8;
    const fl::VerifyCostModel cm{3.20, 0.20, 0.35, 0.0085};

    fl::FpsSlateConfig cfg;
    cfg.num_moe_layers = L;
    cfg.max_verify_m = 16;
    fl::FpsSlateSelector selector(cfg);

    std::mt19937_64 rng(0xB4707ULL);
    auto make_overlapping_mask = [&](const fl::ExpertBitset512& base, int shared_per_layer) {
        fl::ExpertBitset512 out;
        int32_t base_ids[16] = {};
        const int nb = base.extract_ids(base_ids, 16);
        for (int i = 0; i < std::min(shared_per_layer, nb); ++i) {
            out.set(base_ids[i]);
        }
        std::uniform_int_distribution<int> edist(0, 511);
        while (out.popcount() < 10) {
            out.set(edist(rng));
        }
        return out;
    };

    // 4a. B=4, T=0.7: realistic heterogeneous slots (1 confident/overlapping + 3 noisy/divergent)
    constexpr int kSteps = 200;
    double uncond_acc_sum = 0.0, uncond_ms_sum = 0.0;
    double slate_acc_sum = 0.0, slate_ms_sum = 0.0;
    double root_acc_sum = 0.0, root_ms_sum = 0.0;
    int total_dropped = 0;

    std::uniform_real_distribution<float> low_p(0.14f, 0.28f);
    std::uniform_real_distribution<float> high_p(0.72f, 0.88f);

    for (int step = 0; step < kSteps; ++step) {
        std::vector<fl::ExpertBitset512> rmasks(static_cast<size_t>(B * L));
        std::vector<fl::ExpertBitset512> cmasks(static_cast<size_t>(B * L));
        std::vector<fl::ExpertBitset512> root_union(static_cast<size_t>(L));
        std::vector<fl::ExpertBitset512> full_union(static_cast<size_t>(L));

        // Roots share ~2-3 common experts/layer (Core v7 popular experts across B=4)
        std::vector<fl::ExpertBitset512> hot(static_cast<size_t>(L));
        for (int l = 0; l < L; ++l) hot[static_cast<size_t>(l)] = make_random_bitset(rng, 4);

        for (int s = 0; s < B; ++s) {
            for (int l = 0; l < L; ++l) {
                auto rm = make_overlapping_mask(hot[static_cast<size_t>(l)], 3);
                rmasks[static_cast<size_t>(s * L + l)] = rm;
                root_union[static_cast<size_t>(l)].union_inplace(rm);
                full_union[static_cast<size_t>(l)].union_inplace(rm);
            }
        }

        const int confident_slot = step % B;
        fl::FpsSlateCandidate cands[B];
        double step_uncond_acc = static_cast<double>(B);
        for (int s = 0; s < B; ++s) {
            cands[s].token_id = 500 + s;
            cands[s].slot_idx = static_cast<uint8_t>(s);
            cands[s].fixed_row_idx = static_cast<int16_t>(B + s);
            cands[s].parent_idx = -1;
            cands[s].depth = 1;
            cands[s].source = (s == confident_slot) ? fl::DraftSource::InfGram : fl::DraftSource::Mtp;
            cands[s].p_accept = (s == confident_slot) ? high_p(rng) : low_p(rng);
            for (int l = 0; l < L; ++l) {
                // Confident slot overlaps strongly with root; T=0.7 divergent drafts pull disjoint experts!
                auto cmask = (s == confident_slot)
                                 ? make_overlapping_mask(rmasks[static_cast<size_t>(s * L + l)], 6)
                                 : make_random_bitset(rng, 10);
                cmasks[static_cast<size_t>(s * L + l)] = cmask;
                full_union[static_cast<size_t>(l)].union_inplace(cmask);
            }
            cands[s].expert_masks = cmasks.data() + s * L;
            step_uncond_acc += static_cast<double>(cands[s].p_accept);
        }

        int full_unique = 0;
        for (int l = 0; l < L; ++l) full_unique += full_union[static_cast<size_t>(l)].popcount();
        const double step_uncond_ms = cm.predict_ms(2.0, 8.0, static_cast<double>(full_unique));
        uncond_acc_sum += step_uncond_acc;
        uncond_ms_sum += step_uncond_ms;

        const auto res = selector.select_fixed_row_slate(B, fixed_M, rmasks.data(), cands, B, cm);
        slate_acc_sum += res.expected_accepted_tokens;
        slate_ms_sum += res.predicted_verify_ms;
        root_acc_sum += static_cast<double>(B);
        root_ms_sum += res.root_only_verify_ms;
        total_dropped += res.dead_rows;
    }

    const double uncond_tps = 1000.0 * uncond_acc_sum / uncond_ms_sum;
    const double slate_tps = 1000.0 * slate_acc_sum / slate_ms_sum;
    const double root_tps = 1000.0 * root_acc_sum / root_ms_sum;
    const double lift_pct = 100.0 * (slate_tps / uncond_tps - 1.0);
    std::printf("  B=4 T=0.7: K=0 %.1f tok/s | Uncond K=1 %.1f tok/s | FPS-Slate %.1f tok/s (+%.1f%% vs K=1, dropped %.2f/step)\n",
                root_tps, uncond_tps, slate_tps, lift_pct,
                static_cast<double>(total_dropped) / kSteps);
    CHECK_MSG(lift_pct >= 15.0, "Expected >= +15%% lift on B=4 T=0.7, got %.2f%%", lift_pct);
    CHECK_MSG(slate_tps > root_tps, "Expected FPS-Slate (%.1f) > K=0 (%.1f)", slate_tps, root_tps);

    // 4b. Greedy B=4: all 4 drafts confident & reasonably overlapping -> 0.0% regression!
    double g_uncond_acc = 0.0, g_uncond_ms = 0.0;
    double g_slate_acc = 0.0, g_slate_ms = 0.0;
    int g_dropped = 0;
    for (int step = 0; step < kSteps; ++step) {
        std::vector<fl::ExpertBitset512> rmasks(static_cast<size_t>(B * L));
        std::vector<fl::ExpertBitset512> cmasks(static_cast<size_t>(B * L));
        std::vector<fl::ExpertBitset512> full_union(static_cast<size_t>(L));
        std::vector<fl::ExpertBitset512> hot(static_cast<size_t>(L));
        for (int l = 0; l < L; ++l) hot[static_cast<size_t>(l)] = make_random_bitset(rng, 4);

        for (int s = 0; s < B; ++s) {
            for (int l = 0; l < L; ++l) {
                auto rm = make_overlapping_mask(hot[static_cast<size_t>(l)], 3);
                rmasks[static_cast<size_t>(s * L + l)] = rm;
                full_union[static_cast<size_t>(l)].union_inplace(rm);
            }
        }
        fl::FpsSlateCandidate cands[B];
        double step_acc = static_cast<double>(B);
        for (int s = 0; s < B; ++s) {
            cands[s].token_id = 700 + s;
            cands[s].slot_idx = static_cast<uint8_t>(s);
            cands[s].fixed_row_idx = static_cast<int16_t>(B + s);
            cands[s].parent_idx = -1;
            cands[s].depth = 1;
            cands[s].p_accept = high_p(rng);
            for (int l = 0; l < L; ++l) {
                auto cmask = make_overlapping_mask(rmasks[static_cast<size_t>(s * L + l)], 5);
                cmasks[static_cast<size_t>(s * L + l)] = cmask;
                full_union[static_cast<size_t>(l)].union_inplace(cmask);
            }
            cands[s].expert_masks = cmasks.data() + s * L;
            step_acc += static_cast<double>(cands[s].p_accept);
        }
        int full_unique = 0;
        for (int l = 0; l < L; ++l) full_unique += full_union[static_cast<size_t>(l)].popcount();
        g_uncond_acc += step_acc;
        g_uncond_ms += cm.predict_ms(2.0, 8.0, static_cast<double>(full_unique));

        const auto res = selector.select_fixed_row_slate(B, fixed_M, rmasks.data(), cands, B, cm);
        g_slate_acc += res.expected_accepted_tokens;
        g_slate_ms += res.predicted_verify_ms;
        g_dropped += res.dead_rows;
    }
    const double g_uncond_tps = 1000.0 * g_uncond_acc / g_uncond_ms;
    const double g_slate_tps = 1000.0 * g_slate_acc / g_slate_ms;
    std::printf("  B=4 Greedy: Uncond K=1 %.1f tok/s | FPS-Slate %.1f tok/s (dropped %d total)\n",
                g_uncond_tps, g_slate_tps, g_dropped);
    CHECK(g_dropped == 0);
    CHECK_MSG(g_slate_tps >= g_uncond_tps - 1e-6,
              "Greedy B=4 regression: slate=%.2f < uncond=%.2f",
              g_slate_tps, g_uncond_tps);
}

// ============================================================================
// Suite 5: LensStagePrefetchPlanner (96 MiB MALL Cap & Conflict Arbitration)
// ============================================================================
void test_lens_stage_mall_budget() {
    std::printf("[Suite 5] LensStagePrefetchPlanner MALL budget & recall gate\n");

    // 5a. Default: 36.12 MiB draft head pinned -> exactly 22 experts/layer
    fl::LensStageConfig pinned_cfg;
    fl::LensStagePrefetchPlanner planner(pinned_cfg);
    CHECK(planner.max_experts_per_layer() == 22u);

    std::array<float, fl::kNumExperts512> logits{};
    for (int e = 0; e < fl::kNumExperts512; ++e) {
        logits[static_cast<size_t>(e)] = static_cast<float>(e) * 0.01f;
    }
    const auto plan22 = planner.plan_layer_prefetch(4, 5, logits.data(), fl::kNumExperts512, 40);
    CHECK(plan22.count == 22u);
    CHECK(plan22.draft_head_protected);
    CHECK(!plan22.disabled_due_to_conflict);
    CHECK(plan22.expert_ids[0] == 511u);
    CHECK(plan22.expert_ids[21] == 490u);
    CHECK(plan22.total_mall_bytes <= fl::kMallBudgetBytes);
    CHECK(planner.verify_mall_budget(plan22));
    CHECK(plan22.wave_load_b128_count ==
          static_cast<uint32_t>((plan22.staged_bytes_per_buffer + 511ULL) / 512ULL));
    std::printf("  Pinned draft head: max=%u/layer, total=%.2f MiB / 96.00 MiB\n",
                plan22.max_allowed, static_cast<double>(plan22.total_mall_bytes) / static_cast<double>(fl::kMiB));

    // 5b. Evictable draft head with 9 MiB headroom -> 33 experts/layer <= 96 MiB
    fl::LensStageConfig evict_cfg;
    evict_cfg.pin_draft_head = false;
    evict_cfg.reserved_headroom_bytes = 9ULL * fl::kMiB;
    fl::LensStagePrefetchPlanner evict_planner(evict_cfg);
    CHECK(evict_planner.max_experts_per_layer() == 33u);
    const auto plan33 = evict_planner.plan_layer_prefetch(4, 5, logits.data(), fl::kNumExperts512, 40);
    CHECK(plan33.count == 33u);
    CHECK(!plan33.draft_head_protected);
    CHECK(plan33.total_mall_bytes <= fl::kMallBudgetBytes);
    CHECK(evict_planner.verify_mall_budget(plan33));
    std::printf("  Evictable mode:    max=%u/layer, total=%.2f MiB / 96.00 MiB\n",
                plan33.max_allowed, static_cast<double>(plan33.total_mall_bytes) / static_cast<double>(fl::kMiB));

    // 5c. Sweep competing MALL claimants (incl. 76.58 MiB a1_rot and 72 MiB idx keys)
    const size_t competing_cases[] = {
        0ULL,
        16ULL * fl::kMiB,
        32ULL * fl::kMiB,
        55ULL * fl::kMiB,
        72ULL * fl::kMiB,                          // A-5 DSA indexer keys
        static_cast<size_t>(76.58 * fl::kMiB),     // A-4 MoE a1_rot @ gp_cap=8448
        96ULL * fl::kMiB,
        120ULL * fl::kMiB,                         // adversarial overflow
    };
    for (size_t comp : competing_cases) {
        const auto p = planner.plan_layer_prefetch(0, 1, logits.data(), fl::kNumExperts512, 30, nullptr, comp);
        CHECK(planner.verify_mall_budget(p, comp));
        if (comp >= static_cast<size_t>(72ULL * fl::kMiB)) {
            CHECK(p.count == 0u && p.disabled_due_to_conflict);
        }
    }

    // 5d. Already-warm expert skipping
    fl::ExpertBitset512 warm;
    warm.set(511);
    warm.set(510);
    const auto pw = planner.plan_layer_prefetch(4, 5, logits.data(), fl::kNumExperts512, 5, &warm);
    CHECK(pw.count == 5u);
    CHECK(pw.expert_ids[0] == 509u);

    // 5e. Router-lens scorer recovers exact aligned top-10
    constexpr int kDim = 32;
    std::array<float, kDim> h_in{};
    h_in[3] = 2.0f;
    std::vector<float> W(static_cast<size_t>(fl::kNumExperts512 * kDim), 0.0f);
    for (int e = 0; e < 10; ++e) {
        W[static_cast<size_t>((e * 47 + 5) * kDim + 3)] = 10.0f - static_cast<float>(e) * 0.5f;
    }
    std::array<float, fl::kNumExperts512> lens_logits{};
    fl::compute_router_lens_logits(h_in.data(), nullptr, 1e-6f, W.data(),
                                   fl::kNumExperts512, kDim, lens_logits.data());
    const auto pl = planner.plan_layer_prefetch(1, 2, lens_logits.data(), fl::kNumExperts512, 10);
    CHECK(pl.count == 10u);
    CHECK(pl.expert_ids[0] == 5u);
    CHECK(pl.expert_ids[9] == 9 * 47 + 5);

    // 5f. Recall-collapse stop rule disables layer after sustained low recall
    fl::ExpertBitset512 disjoint_actual;
    for (int e = 100; e < 110; ++e) disjoint_actual.set(e);
    for (int i = 0; i < 40; ++i) {
        planner.record_actual_routing(pl, disjoint_actual);
    }
    const auto pd = planner.plan_layer_prefetch(1, 2, lens_logits.data(), fl::kNumExperts512, 10);
    CHECK(pd.disabled_due_to_recall && pd.count == 0u);
    CHECK(planner.layer_recall_stats(2).cumulative_recall() < 0.01);
}

// ============================================================================
// Suite 6: Slate Selection Latency Benchmark (< 5 us/step on 7950X3D)
// ============================================================================
void test_latency_benchmark() {
    std::printf("[Suite 6] FPS-Slate latency benchmark\n");

    const int L = 28;
    fl::FpsSlateConfig cfg;
    cfg.num_moe_layers = L;
    cfg.max_verify_m = 16;
    fl::FpsSlateSelector selector(cfg);
    const fl::VerifyCostModel cm{3.20, 0.20, 0.35, 0.0085};

    std::mt19937_64 rng(0x79503DULL);
    std::uniform_real_distribution<float> pdist(0.15f, 0.88f);

    auto run_bench = [&](const char* label, int B, int N, bool fixed_mode, int fixed_M) {
        constexpr int kProblems = 64;
        constexpr int kIters = 10000;

        struct Problem {
            std::vector<fl::ExpertBitset512> rmasks;
            std::vector<fl::ExpertBitset512> cmasks;
            std::vector<fl::FpsSlateCandidate> cands;
        };
        std::vector<Problem> probs(kProblems);
        for (int p = 0; p < kProblems; ++p) {
            probs[static_cast<size_t>(p)].rmasks.resize(static_cast<size_t>(B * L));
            probs[static_cast<size_t>(p)].cmasks.resize(static_cast<size_t>(N * L));
            probs[static_cast<size_t>(p)].cands.resize(static_cast<size_t>(N));
            for (auto& m : probs[static_cast<size_t>(p)].rmasks) m = make_random_bitset(rng, 10);
            for (auto& m : probs[static_cast<size_t>(p)].cmasks) m = make_random_bitset(rng, 10);
            for (int i = 0; i < N; ++i) {
                auto& c = probs[static_cast<size_t>(p)].cands[static_cast<size_t>(i)];
                c.token_id = i + 1;
                c.slot_idx = fixed_mode ? static_cast<uint8_t>(i % B) : 0;
                c.fixed_row_idx = fixed_mode ? static_cast<int16_t>(B + i) : -1;
                c.parent_idx = (!fixed_mode && i > 0 && (i % 3 != 0))
                                   ? static_cast<int16_t>((i - 1) / 2)
                                   : static_cast<int16_t>(-1);
                c.depth = static_cast<uint8_t>(c.parent_idx < 0 ? 1 : probs[static_cast<size_t>(p)].cands[static_cast<size_t>(c.parent_idx)].depth + 1);
                c.p_accept = pdist(rng);
                c.expert_masks = probs[static_cast<size_t>(p)].cmasks.data() + i * L;
            }
        }

        volatile uint64_t sink = 0;
        // Warmup
        for (int i = 0; i < 200; ++i) {
            const auto& pr = probs[static_cast<size_t>(i % kProblems)];
            const auto r = fixed_mode
                               ? selector.select_fixed_row_slate(B, fixed_M, pr.rmasks.data(), pr.cands.data(), N, cm)
                               : selector.select_slate(B, pr.rmasks.data(), pr.cands.data(), N, cm);
            sink += r.active_mask;
        }

        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < kIters; ++i) {
            const auto& pr = probs[static_cast<size_t>(i & (kProblems - 1))];
            const auto r = fixed_mode
                               ? selector.select_fixed_row_slate(B, fixed_M, pr.rmasks.data(), pr.cands.data(), N, cm)
                               : selector.select_slate(B, pr.rmasks.data(), pr.cands.data(), N, cm);
            sink += r.active_mask + static_cast<uint64_t>(r.active_draft_rows);
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double total_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        const double us_per_step = total_us / static_cast<double>(kIters);
        (void)sink;
        std::printf("  %-24s %.3f us/step  (%.0f steps/s)\n",
                    label, us_per_step, 1e6 / us_per_step);
        CHECK_MSG(us_per_step < 5.0, "%s exceeded 5.0 us/step: %.3f us", label, us_per_step);
    };

    run_bench("B=4 M=8 fixed (N=4):", 4, 4, true, 8);
    run_bench("B=1 tree (N=12):", 1, 12, false, 16);
    run_bench("B=1 worst-case (N=16):", 1, 16, false, 16);
}

} // namespace

int main() {
    test_bitset512_and_submodularity();
    test_cost_model_calibration();
    test_fps_slate_correctness();
    test_b4_t07_and_greedy_goodput();
    test_lens_stage_mall_budget();
    test_latency_benchmark();

    std::printf("\nSUMMARY: %d passed, %d failed\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
