// Wave-14 W14-3: CPU-only verification suite for
//   - nefon/include/nemochonk_dfly21_lite.hpp
//   - nefon/include/nemochonk_indexpool_4x.hpp
//
// Compile & run (strictly 0% GPU, ASan+UBSan):
//   HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" g++ -std=c++20 -O2
//     -Wall -Wextra -Werror -fsanitize=address,undefined -Inefon/include
//     nefon/tests/test_dfly21_indexpool_cpu.cpp -o /tmp/test_dfly21_indexpool_cpu
//   HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" /tmp/test_dfly21_indexpool_cpu

#include "nemochonk_dfly21_lite.hpp"
#include "nemochonk_indexpool_4x.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "FAIL [%d]: %s\n", g_checks, msg);
    }
}

void check_near(double a, double b, double tol, const char* msg) {
    ++g_checks;
    if (!(std::fabs(a - b) <= tol) || !std::isfinite(a) || !std::isfinite(b)) {
        ++g_failures;
        std::fprintf(stderr, "FAIL [%d]: %s (got %.9g, expected %.9g, tol %.3g)\n",
                     g_checks, msg, a, b, tol);
    }
}

void fill_uniform(std::mt19937_64& rng, std::vector<float>& buf, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    for (float& v : buf) v = dist(rng);
}

// ============================================================================
// 1. Environment Gate Tests (NEFON_DFLY21_LITE, NEFON_INDEXPOOL_4X)
// ============================================================================
void test_env_gates() {
    using hf::nemochonk::dfly21::dfly21_lite_enabled;
    using hf::nemochonk::dfly21::dfly21_lite_env_enabled;
    using hf::nemochonk::indexpool4x::indexpool_4x_enabled;
    using hf::nemochonk::indexpool4x::indexpool_4x_env_enabled;

    // Pure parser checks
    check(!dfly21_lite_env_enabled(nullptr), "dfly21 env nullptr -> off");
    check(!dfly21_lite_env_enabled(""), "dfly21 env empty -> off");
    check(!dfly21_lite_env_enabled("0"), "dfly21 env '0' -> off");
    check(!dfly21_lite_env_enabled("false"), "dfly21 env 'false' -> off");
    check(!dfly21_lite_env_enabled("off"), "dfly21 env 'off' -> off");
    check(!dfly21_lite_env_enabled("no"), "dfly21 env 'no' -> off");
    check(dfly21_lite_env_enabled("1"), "dfly21 env '1' -> on");
    check(dfly21_lite_env_enabled("on"), "dfly21 env 'on' -> on");
    check(dfly21_lite_env_enabled("TRUE"), "dfly21 env 'TRUE' -> on");
    check(dfly21_lite_env_enabled("Yes"), "dfly21 env 'Yes' -> on");

    check(!indexpool_4x_env_enabled(nullptr), "indexpool4x env nullptr -> off");
    check(!indexpool_4x_env_enabled(""), "indexpool4x env empty -> off");
    check(!indexpool_4x_env_enabled("0"), "indexpool4x env '0' -> off");
    check(!indexpool_4x_env_enabled("FALSE"), "indexpool4x env 'FALSE' -> off");
    check(indexpool_4x_env_enabled("1"), "indexpool4x env '1' -> on");
    check(indexpool_4x_env_enabled("true"), "indexpool4x env 'true' -> on");
    check(indexpool_4x_env_enabled("ON"), "indexpool4x env 'ON' -> on");
    check(indexpool_4x_env_enabled("yes"), "indexpool4x env 'yes' -> on");

    // Process env defaults OFF & respects MEGASLOT_* / NEFON_*
    hf::env::unset("NEFON_DFLY21_LITE");
    hf::env::unset("NEFON_INDEXPOOL_4X");
    check(!dfly21_lite_enabled(), "NEFON_DFLY21_LITE default OFF");
    check(!indexpool_4x_enabled(), "NEFON_INDEXPOOL_4X default OFF");

    hf::env::set("NEFON_DFLY21_LITE", "1");
    hf::env::set("NEFON_INDEXPOOL_4X", "true");
    check(dfly21_lite_enabled(), "NEFON_DFLY21_LITE=1 -> ON");
    check(indexpool_4x_enabled(), "NEFON_INDEXPOOL_4X=true -> ON");

    hf::env::unset("NEFON_DFLY21_LITE");
    hf::env::unset("NEFON_INDEXPOOL_4X");
    check(!dfly21_lite_enabled(), "NEFON_DFLY21_LITE unset -> OFF");
    check(!indexpool_4x_enabled(), "NEFON_INDEXPOOL_4X unset -> OFF");
}

// ============================================================================
// 2. DFly2.1-Lite Tests
// ============================================================================
void test_dfly21_budgets_and_validation() {
    namespace dfly = hf::nemochonk::dfly21;

    check(dfly::validate_config(dfly::kProdConfig), "prod config valid");
    check(dfly::kEstimatedInt8Bytes == 163833228ull, "exact INT8 bytes == 163,833,228");
    const double int8_mib = static_cast<double>(dfly::kEstimatedInt8Bytes) / static_cast<double>(dfly::kMiB);
    check(int8_mib > 156.24 && int8_mib < 156.25, "INT8 MiB == 156.24");
    check(dfly::kEstimatedInt8Bytes <= dfly::kMaxInt8BudgetBytes, "INT8 bytes <= 165 MiB");
    check(dfly::kOwnKvCacheBytes == 0ull, "own KV cache == 0 B");
    check(dfly::kOwnLmHeadBytes == 0ull, "own lm_head == 0 B");
    check_near(dfly::kLogitCorrectionSavingsRatio, 576.0, 1e-9, "LC savings ratio == 576.0x");
    check(dfly::kDefaultConfig.flags == 0x7Fu, "all 7 feature flags enabled");

    auto bad_lm = dfly::kProdConfig;
    bad_lm.has_own_lm_head = true;
    check(!dfly::validate_config(bad_lm), "reject has_own_lm_head=true");

    auto bad_kv = dfly::kProdConfig;
    bad_kv.own_kv_cache_bytes = 1024ull;
    check(!dfly::validate_config(bad_kv), "reject own_kv_cache_bytes > 0");

    auto bad_head = dfly::kProdConfig;
    bad_head.head_dim = 64u;
    check(!dfly::validate_config(bad_head), "reject mismatched head_dim");

    auto bad_nodes = dfly::kProdConfig;
    bad_nodes.litetree_max_nodes = 9u;
    check(!dfly::validate_config(bad_nodes), "reject litetree_max_nodes > 8");

    auto bad_cand = dfly::kProdConfig;
    bad_cand.litetree_top_candidates = 21u;
    check(!dfly::validate_config(bad_cand), "reject litetree_top_candidates > 20");
}

void test_dfly21_lc_and_confidence() {
    namespace dfly = hf::nemochonk::dfly21;
    std::mt19937_64 rng(0xDF172101ULL);

    constexpr uint32_t B = 8u;
    constexpr uint32_t D = 16u;
    constexpr uint32_t R = 4u;
    constexpr uint32_t S = 7u;

    std::vector<float> h(B * D), V(S * R * D), U(S * D * R), scratch(R), out(B * D);
    fill_uniform(rng, h, -1.0f, 1.0f);
    fill_uniform(rng, V, -0.5f, 0.5f);
    fill_uniform(rng, U, -0.2f, 0.2f);

    check(dfly::apply_slot_logit_correction_f32(
              h.data(), V.data(), U.data(), B, D, R, S, scratch.data(), out.data()),
          "Rank-r LC succeeded");

    // Slot 0 must be bit-identical (uncorrected anchor).
    for (uint32_t c = 0u; c < D; ++c) {
        check(out[c] == h[c], "LC slot 0 unchanged");
    }

    // Slots 1..7 must match independent scalar reference.
    for (uint32_t k = 0u; k < S; ++k) {
        const uint32_t s = 1u + k;
        double max_diff = 0.0;
        std::vector<double> mid(R, 0.0);
        for (uint32_t r = 0u; r < R; ++r) {
            double acc = 0.0;
            for (uint32_t c = 0u; c < D; ++c) {
                acc += static_cast<double>(V[(k * R + r) * D + c]) * static_cast<double>(h[s * D + c]);
            }
            mid[r] = acc / (1.0 + std::exp(-acc));
        }
        for (uint32_t i = 0u; i < D; ++i) {
            double delta = 0.0;
            for (uint32_t r = 0u; r < R; ++r) {
                delta += static_cast<double>(U[(k * D + i) * R + r]) * mid[r];
            }
            const double expected = static_cast<double>(h[s * D + i]) + delta;
            max_diff = std::max(max_diff, std::fabs(static_cast<double>(out[s * D + i]) - expected));
        }
        check(max_diff < 1e-5, "LC slot parity < 1e-5");
    }

    // Optimal K* tests
    const float high_p[B] = {0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f};
    const float low_p[B] = {0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f};
    const float mid_p[B] = {0.90f, 0.85f, 0.80f, 0.30f, 0.10f, 0.05f, 0.02f, 0.01f};
    check(dfly::select_optimal_k_f32(high_p, B) == 8u, "K*=8 on high confidence");
    check(dfly::select_optimal_k_f32(low_p, B) == 1u, "K*=1 on low confidence");

    double exp_arr[B]{}, eff_arr[B]{};
    const uint32_t k_mid = dfly::select_optimal_k_f32(mid_p, B, 0.7325, nullptr, exp_arr, eff_arr);
    uint32_t ref_k = 1u;
    for (uint32_t k = 2u; k <= B; ++k) {
        if (eff_arr[k - 1u] > eff_arr[ref_k - 1u]) ref_k = k;
    }
    check(k_mid == ref_k && k_mid >= 2u && k_mid <= 5u, "K* exact argmax on mid profile");

    // NaN confidence rejected
    float nan_p[B] = {0.5f, std::numeric_limits<float>::quiet_NaN(), 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f};
    check(dfly::select_optimal_k_f32(nan_p, B) == 0u, "select_optimal_k rejects NaN");
}

void test_dfly21_prediction_carry() {
    namespace dfly = hf::nemochonk::dfly21;
    std::mt19937_64 rng(0xC4492026ULL);

    constexpr uint32_t V = 64u;
    constexpr uint32_t D = 16u;
    constexpr uint32_t K = 8u;

    std::vector<float> logits(V), embeds(V * D), out(D);
    fill_uniform(rng, logits, -5.0f, 5.0f);
    fill_uniform(rng, embeds, -2.0f, 2.0f);

    float max_emb_norm = 0.0f;
    for (uint32_t v = 0u; v < V; ++v) {
        double sq = 0.0;
        for (uint32_t c = 0u; c < D; ++c) sq += static_cast<double>(embeds[v * D + c]) * embeds[v * D + c];
        max_emb_norm = std::max(max_emb_norm, static_cast<float>(std::sqrt(sq)));
    }

    check(dfly::build_prediction_carry_embedding_f32(
              logits.data(), V, embeds.data(), D, K, 1.0f, out.data()),
          "Prediction Carry top-8 succeeded");

    // Independent full-sort reference parity.
    std::vector<std::pair<float, uint32_t>> pairs(V);
    for (uint32_t v = 0u; v < V; ++v) pairs[v] = {logits[v], v};
    std::sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    double max_l = pairs[0].first;
    std::vector<double> p(K);
    double sum_e = 0.0;
    for (uint32_t i = 0u; i < K; ++i) { p[i] = std::exp(pairs[i].first - max_l); sum_e += p[i]; }
    for (uint32_t i = 0u; i < K; ++i) p[i] /= sum_e;

    double out_sq = 0.0;
    for (uint32_t c = 0u; c < D; ++c) {
        double expected = 0.0;
        for (uint32_t i = 0u; i < K; ++i) expected += p[i] * embeds[pairs[i].second * D + c];
        check_near(out[c], expected, 1e-5, "Prediction Carry parity");
        out_sq += static_cast<double>(out[c]) * out[c];
    }
    const double out_norm = std::sqrt(out_sq);
    check(std::isfinite(out_norm) && out_norm <= static_cast<double>(max_emb_norm) + 1e-5,
          "Prediction Carry convex-hull norm invariant");

    // Very sharp temperature approaches argmax token embedding.
    check(dfly::build_prediction_carry_embedding_f32(
              logits.data(), V, embeds.data(), D, K, 0.001f, out.data()),
          "Prediction Carry sharp T succeeded");
    const uint32_t top0 = pairs[0].second;
    for (uint32_t c = 0u; c < D; ++c) {
        check_near(out[c], embeds[top0 * D + c], 1e-4, "Sharp T collapses to argmax embedding");
    }

    // Invalid inputs rejected.
    check(!dfly::build_prediction_carry_embedding_f32(
              logits.data(), V, embeds.data(), D, K, 0.0f, out.data()),
          "Prediction Carry rejects T=0");
    check(!dfly::build_prediction_carry_embedding_f32(
              logits.data(), V, embeds.data(), D, 0u, 1.0f, out.data()),
          "Prediction Carry rejects topk=0");
    logits[3] = std::numeric_limits<float>::quiet_NaN();
    check(!dfly::build_prediction_carry_embedding_f32(
              logits.data(), V, embeds.data(), D, K, 1.0f, out.data()),
          "Prediction Carry rejects NaN logit");
}

void test_dfly21_litetree_and_causal_tree() {
    namespace dfly = hf::nemochonk::dfly21;
    std::mt19937_64 rng(0x117E73EEULL);

    // 1. LiteTreeScorer parity check
    constexpr uint32_t D = 16u;
    constexpr uint32_t M = 8u;
    std::vector<float> hn(D, 1.0f), en(D, 1.0f), in_w(M * (2 * D + 1)), in_b(M);
    std::vector<float> sb(8 * M), hw(M * M), hb(M), ow(M), h(D), e(D);
    fill_uniform(rng, in_w, -0.3f, 0.3f);
    fill_uniform(rng, in_b, -0.1f, 0.1f);
    fill_uniform(rng, sb, -0.1f, 0.1f);
    fill_uniform(rng, hw, -0.3f, 0.3f);
    fill_uniform(rng, hb, -0.1f, 0.1f);
    fill_uniform(rng, ow, -0.5f, 0.5f);
    fill_uniform(rng, h, -1.0f, 1.0f);
    fill_uniform(rng, e, -1.0f, 1.0f);

    dfly::LiteTreeWeightsView w{};
    w.hidden_norm_w = hn.data();
    w.embed_norm_w = en.data();
    w.in_proj_w = in_w.data();
    w.in_proj_b = in_b.data();
    w.slot_bias = sb.data();
    w.hidden_proj_w = hw.data();
    w.hidden_proj_b = hb.data();
    w.out_proj_w = ow.data();
    w.out_proj_b = 0.25f;
    w.d = D;
    w.mid_dim = M;

    std::vector<float> sh(D), se(D), sm0(M), sm1(M);
    float score = 0.0f;
    check(dfly::litetree_score_candidate_f32(
              w, 3u, -1.2f, h.data(), e.data(), sh.data(), se.data(), sm0.data(), sm1.data(), &score),
          "LiteTreeScorer succeeded");
    check(std::isfinite(score), "LiteTreeScorer output finite");

    // 2. Causal best-first verifier tree invariants across 100 random trials.
    std::uniform_int_distribution<int32_t> tok_dist(0, 15);  // intentional duplicates!
    std::uniform_real_distribution<float> sc_dist(-4.0f, 4.0f);
    const uint32_t slot_opts[3] = {1u, 4u, 8u};
    const uint32_t cand_opts[3] = {1u, 8u, 20u};
    const uint32_t node_opts[3] = {1u, 4u, 8u};

    for (int trial = 0; trial < 100; ++trial) {
        const uint32_t S = slot_opts[trial % 3];
        const uint32_t C = cand_opts[(trial / 3) % 3];
        const uint32_t MN = node_opts[(trial / 9) % 3];

        std::vector<int32_t> ids(S * C);
        std::vector<float> scores(S * C);
        for (uint32_t i = 0u; i < S * C; ++i) {
            ids[i] = tok_dist(rng);
            scores[i] = sc_dist(rng);
        }

        dfly::CausalDraftTree tree{};
        check(dfly::build_best_first_verifier_tree(ids.data(), scores.data(), S, C, MN, tree),
              "best-first tree build succeeded");
        check(tree.is_valid_causal(MN), "tree satisfies causal parent < child & <= MN & unique siblings");
        check(tree.num_nodes >= 1u && tree.num_nodes <= MN && tree.num_nodes <= 8u,
              "tree node budget <= 8");
        check(tree.parent_indices[0] == -1, "root parent == -1");
        for (uint32_t i = 1u; i < tree.num_nodes; ++i) {
            check(tree.parent_indices[i] >= 0 &&
                      static_cast<uint32_t>(tree.parent_indices[i]) < i,
                  "causal ancestor invariant parent < child");
        }
    }

    // Reject invalid budget > 8.
    std::vector<int32_t> dummy_ids(8, 1);
    std::vector<float> dummy_sc(8, 0.0f);
    dfly::CausalDraftTree bad_tree{};
    check(!dfly::build_best_first_verifier_tree(dummy_ids.data(), dummy_sc.data(), 2u, 4u, 9u, bad_tree),
          "reject max_nodes > 8");
}

void test_dfly21_block_forward_ref() {
    namespace dfly = hf::nemochonk::dfly21;
    std::mt19937_64 rng(0xB10C8026ULL);

    dfly::DFly21LiteConfig cfg = dfly::make_dryrun_tiny_config();
    cfg.hidden_size = 16u;
    cfg.intermediate_size = 32u;
    cfg.num_attention_heads = 4u;
    cfg.num_key_value_heads = 2u;
    cfg.head_dim = 4u;
    cfg.vocab_size = 32u;
    cfg.target_index_topk = 8u;
    cfg.logit_correction_rank = 4u;
    cfg.confidence_head_hidden_size = 8u;

    const uint32_t B = cfg.block_size;
    const uint32_t D = cfg.hidden_size;
    const uint32_t I = cfg.intermediate_size;
    const uint32_t KV = cfg.num_key_value_heads * cfg.head_dim;
    const uint32_t V = cfg.vocab_size;
    const uint32_t TSEQ = 12u;
    const uint32_t TKVH = 2u;

    struct LayerBuf {
        std::vector<float> an, q, k, v, o, mn, g, u, d, tk, tv;
        std::vector<int32_t> idx;
    };
    std::vector<LayerBuf> lbufs(cfg.num_hidden_layers);
    std::vector<dfly::DFly21BlockLayerWeightsView> lviews(cfg.num_hidden_layers);
    for (uint32_t li = 0u; li < cfg.num_hidden_layers; ++li) {
        auto& lb = lbufs[li];
        lb.an.assign(D, 1.0f);
        lb.mn.assign(D, 1.0f);
        lb.q.resize(D * D); fill_uniform(rng, lb.q, -0.2f, 0.2f);
        lb.k.resize(KV * D); fill_uniform(rng, lb.k, -0.2f, 0.2f);
        lb.v.resize(KV * D); fill_uniform(rng, lb.v, -0.2f, 0.2f);
        lb.o.resize(D * D); fill_uniform(rng, lb.o, -0.2f, 0.2f);
        lb.g.resize(I * D); fill_uniform(rng, lb.g, -0.2f, 0.2f);
        lb.u.resize(I * D); fill_uniform(rng, lb.u, -0.2f, 0.2f);
        lb.d.resize(D * I); fill_uniform(rng, lb.d, -0.2f, 0.2f);
        lb.tk.resize(TKVH * TSEQ * cfg.head_dim); fill_uniform(rng, lb.tk, -0.5f, 0.5f);
        lb.tv.resize(TKVH * TSEQ * cfg.head_dim); fill_uniform(rng, lb.tv, -0.5f, 0.5f);
        // Include -1 padded indices (must be cleanly masked out!).
        lb.idx = {0, 3, 7, 11, -1, -1, 5, 9};

        lviews[li].attn_norm_w = lb.an.data();
        lviews[li].q_proj_w = lb.q.data();
        lviews[li].k_proj_w = lb.k.data();
        lviews[li].v_proj_w = lb.v.data();
        lviews[li].o_proj_w = lb.o.data();
        lviews[li].mlp_norm_w = lb.mn.data();
        lviews[li].gate_proj_w = lb.g.data();
        lviews[li].up_proj_w = lb.u.data();
        lviews[li].down_proj_w = lb.d.data();
        lviews[li].target_k = lb.tk.data();
        lviews[li].target_v = lb.tv.data();
        lviews[li].sparse_indices = lb.idx.data();
        lviews[li].target_kv_heads = TKVH;
        lviews[li].target_seq_len = TSEQ;
        lviews[li].num_sparse = static_cast<uint32_t>(lb.idx.size());
    }

    std::vector<float> mask(D), pos(B * D), in_n(D, 1.0f), fn(D, 1.0f);
    std::vector<float> lcv(7 * cfg.logit_correction_rank * D);
    std::vector<float> lcu(7 * D * cfg.logit_correction_rank);
    std::vector<float> cn(D, 1.0f), ciw(cfg.confidence_head_hidden_size * D);
    std::vector<float> cib(cfg.confidence_head_hidden_size), csb(B * cfg.confidence_head_hidden_size);
    std::vector<float> cow(cfg.confidence_head_hidden_size);
    std::vector<float> lm_head(V * D), anchor(D), fused(D), carry(7 * D);
    fill_uniform(rng, mask, -0.3f, 0.3f);
    fill_uniform(rng, pos, -0.1f, 0.1f);
    fill_uniform(rng, lcv, -0.3f, 0.3f);
    fill_uniform(rng, lcu, -0.2f, 0.2f);
    fill_uniform(rng, ciw, -0.2f, 0.2f);
    fill_uniform(rng, cib, -0.1f, 0.1f);
    fill_uniform(rng, csb, -0.1f, 0.1f);
    fill_uniform(rng, cow, -0.3f, 0.3f);
    fill_uniform(rng, lm_head, -0.2f, 0.2f);
    fill_uniform(rng, anchor, -0.5f, 0.5f);
    fill_uniform(rng, fused, -0.5f, 0.5f);
    fill_uniform(rng, carry, -0.5f, 0.5f);

    dfly::DFly21DrafterWeightsView w{};
    w.mask_token_embed = mask.data();
    w.slot_pos_embed = pos.data();
    w.input_norm_w = in_n.data();
    w.layers = lviews.data();
    w.final_norm_w = fn.data();
    w.lc_v_weights = lcv.data();
    w.lc_u_weights = lcu.data();
    w.conf_norm_w = cn.data();
    w.conf_in_proj_w = ciw.data();
    w.conf_in_proj_b = cib.data();
    w.conf_slot_bias = csb.data();
    w.conf_out_proj_w = cow.data();
    w.conf_out_proj_b = 0.1f;
    w.shared_lm_head_w = lm_head.data();

    const std::size_t scratch_n = dfly::dfly21_ref_scratch_floats(cfg, cfg.target_index_topk + B);
    std::vector<float> scratch(scratch_n);
    std::vector<float> slot_h(B * D), corr_h(B * D), logits(B * V), conf(B);
    std::vector<float> slot_h_c(B * D), corr_h_c(B * D), logits_c(B * V), conf_c(B);
    uint32_t k_star = 0u, k_star_c = 0u;

    check(dfly::dfly21_block_forward_ref_f32(
              cfg, w, anchor.data(), fused.data(), nullptr, 0u,
              scratch.data(), scratch.size(),
              slot_h.data(), corr_h.data(), logits.data(), conf.data(), &k_star),
          "forward ref [MASK] mode succeeded");
    check(dfly::dfly21_block_forward_ref_f32(
              cfg, w, anchor.data(), fused.data(), carry.data(), 7u,
              scratch.data(), scratch.size(),
              slot_h_c.data(), corr_h_c.data(), logits_c.data(), conf_c.data(), &k_star_c),
          "forward ref Prediction Carry mode succeeded");

    // Slot 0 unchanged by LC; slots 1..7 changed by LC.
    for (uint32_t c = 0u; c < D; ++c) {
        check(slot_h[c] == corr_h[c], "forward ref LC leaves slot 0 untouched");
    }
    double slot1_delta = 0.0;
    for (uint32_t c = 0u; c < D; ++c) slot1_delta += std::fabs(slot_h[D + c] - corr_h[D + c]);
    check(slot1_delta > 1e-4, "forward ref LC actively corrects draft slots");

    // All logits finite & confidences in (0, 1) & K* in [1..8].
    bool all_finite = true;
    for (float v : logits) if (!std::isfinite(v)) all_finite = false;
    for (float v : logits_c) if (!std::isfinite(v)) all_finite = false;
    check(all_finite, "forward ref logits all finite");
    for (uint32_t s = 0u; s < B; ++s) {
        check(conf[s] > 0.0f && conf[s] < 1.0f && conf_c[s] > 0.0f && conf_c[s] < 1.0f,
              "confidences strictly in (0, 1)");
    }
    check(k_star >= 1u && k_star <= B && k_star_c >= 1u && k_star_c <= B, "K* in [1..8]");

    // Prediction Carry actually changes draft hidden states.
    double carry_diff = 0.0;
    for (uint32_t i = 0u; i < B * D; ++i) carry_diff += std::fabs(slot_h[i] - slot_h_c[i]);
    check(carry_diff > 1e-3, "Prediction Carry affects draft block forward");

    // Poison target KV at unreferenced index 10 to prove -1 padding masks out safely.
    for (uint32_t li = 0u; li < cfg.num_hidden_layers; ++li) {
        auto& lb = lbufs[li];
        for (uint32_t h = 0u; h < TKVH; ++h) {
            for (uint32_t c = 0u; c < cfg.head_dim; ++c) {
                lb.tk[(h * TSEQ + 10u) * cfg.head_dim + c] = 1e6f;
                lb.tv[(h * TSEQ + 10u) * cfg.head_dim + c] = -1e6f;
            }
        }
    }
    std::vector<float> slot_h2(B * D), corr_h2(B * D);
    check(dfly::dfly21_block_forward_ref_f32(
              cfg, w, anchor.data(), fused.data(), nullptr, 0u,
              scratch.data(), scratch.size(),
              slot_h2.data(), corr_h2.data(), nullptr, nullptr, nullptr),
          "forward ref with poisoned unused KV succeeded");
    for (uint32_t i = 0u; i < B * D; ++i) {
        check_near(slot_h2[i], slot_h[i], 1e-6, "sparse -1 mask ignores unreferenced KV");
    }
}

// ============================================================================
// 3. IndexPool-4x Tests (incl. 5,000 adversarial queries 0-FN certificate)
// ============================================================================
void test_indexpool_budgets_and_validation() {
    namespace ip = hf::nemochonk::indexpool4x;

    check(ip::kFullBytes1M == 1024ull * ip::kMiB, "1M full == 1024 MiB");
    check(ip::kPooledBytes1M == 256ull * ip::kMiB, "1M pooled == 256 MiB");
    check(ip::kSavedBytes1M == 768ull * ip::kMiB, "1M saved == 768 MiB");
    check(ip::kWht128I4RowBytes == 72u && ip::kWht128I4PooledBytesPerTok == 18u,
          "WHT-128 INT4 exact 72 B -> 18 B/tok");

    ip::IndexPoolConfig cfg{};
    check(ip::validate_config(cfg), "default certified MaxAbs config valid");

    cfg.pooling_mode = ip::PoolingMode::Mean;
    check(!ip::validate_config(cfg), "reject Mean when require_zero_fn=true");

    cfg.pooling_mode = ip::PoolingMode::Gated;
    check(!ip::validate_config(cfg), "reject Gated when require_zero_fn=true");

    cfg.pooling_mode = ip::PoolingMode::L2Weighted;
    check(!ip::validate_config(cfg), "reject L2Weighted when require_zero_fn=true");

    cfg.pooling_mode = ip::PoolingMode::MaxNorm;
    check(!ip::validate_config(cfg), "reject MaxNorm when require_zero_fn=true");

    cfg.pooling_mode = ip::PoolingMode::MaxElementwise;
    cfg.non_negative_queries = false;
    check(!ip::validate_config(cfg), "reject MaxElementwise for signed queries");
    cfg.non_negative_queries = true;
    check(ip::validate_config(cfg), "accept MaxElementwise for q >= 0");

    cfg.pooling_mode = ip::PoolingMode::Gated;
    cfg.require_zero_fn = false;
    check(ip::validate_config(cfg), "accept Gated only when require_zero_fn=false");

    // Tail guard & expand_groups_to_tokens clamping/uniqueness.
    check(ip::num_compressed_groups(0u) == 0u, "0 seq -> 0 groups");
    check(ip::num_compressed_groups(13u) == 4u, "13 seq -> 4 groups");
    check(ip::group_valid_count(3u, 13u) == 1u, "tail group has 1 valid token");
    const uint32_t top_g[3] = {3u, 0u, 99u};
    uint32_t out_toks[12]{};
    const std::size_t n_wr = ip::expand_groups_to_tokens(top_g, 3u, 13u, out_toks, 12u);
    check(n_wr == 5u, "expand tail+group0+oob == 5 valid tokens");
    check(out_toks[0] == 12u && out_toks[1] == 0u && out_toks[4] == 3u,
          "expand produces exact clamped indices");
}

void test_indexpool_5000_adversarial_zero_fn() {
    namespace ip = hf::nemochonk::indexpool4x;
    std::mt19937_64 rng(0x1D4004B05000ULL);

    constexpr std::size_t kSeqLen = 67u;  // intentionally NOT divisible by 4 (tail=3)!
    constexpr std::size_t kH = 4u;
    constexpr std::size_t kD = 16u;
    constexpr std::size_t kStride = kH * kD;
    constexpr std::size_t kTopK = 8u;
    constexpr std::size_t kGroups = ip::num_compressed_groups(kSeqLen, 4u);
    constexpr int kNonNegQueries = 2500;
    constexpr int kSignedQueries = 2500;

    // Build adversarial key sequence with opposing signs & extreme 1-token needles
    // (designed specifically to break mean_pool!).
    std::vector<float> keys(kSeqLen * kStride);
    std::normal_distribution<float> norm(0.0f, 1.0f);
    for (std::size_t i = 0u; i < keys.size(); ++i) keys[i] = norm(rng);
    // Inject extreme canceling needle pairs inside multiple groups.
    for (std::size_t g = 0u; g < kGroups; g += 3u) {
        const std::size_t t0 = g * 4u;
        if (t0 + 1u < kSeqLen) {
            for (std::size_t d = 0u; d < kStride; ++d) {
                const float spike = (d % 2u == 0u) ? 18.0f : -18.0f;
                keys[t0 * kStride + d] = spike;
                keys[(t0 + 1u) * kStride + d] = -spike;  // cancels in mean!
            }
        }
    }

    ip::GateParams gate{};
    std::vector<float> k_mean(kGroups * kStride);
    std::vector<float> k_max_elem(kGroups * kStride);
    std::vector<float> k_max_abs(kGroups * kStride);
    std::vector<float> k_min(kGroups * kStride);
    std::vector<float> k_max(kGroups * kStride);

    check(ip::compress_sequence_fp32(keys.data(), kSeqLen, kH, kD, ip::PoolingMode::Mean, gate, k_mean.data()) == kGroups,
          "compress Mean ok");
    check(ip::compress_sequence_fp32(keys.data(), kSeqLen, kH, kD, ip::PoolingMode::MaxElementwise, gate, k_max_elem.data()) == kGroups,
          "compress MaxElementwise ok");
    check(ip::compress_sequence_fp32(keys.data(), kSeqLen, kH, kD, ip::PoolingMode::MaxAbs, gate, k_max_abs.data()) == kGroups,
          "compress MaxAbs ok");
    check(ip::compress_sequence_minmax_fp32(keys.data(), kSeqLen, kH, kD, k_min.data(), k_max.data()) == kGroups,
          "compress MinMax ok");

    // Pre-allocate scratch buffers (ZERO heap alloc inside 5,000-query loop!).
    std::vector<float> query(kStride);
    std::vector<float> hw(kH);
    std::vector<ip::GroupScore> g_scratch(kGroups);
    std::vector<ip::ScoredToken> t_scratch(kTopK);
    std::vector<ip::ScoredToken> exact_all(kSeqLen);
    std::vector<uint32_t> out_toks(kTopK);
    std::vector<float> out_sc(kTopK);

    auto exact_worse_first = [](const ip::ScoredToken& a, const ip::ScoredToken& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.token_idx < b.token_idx;
    };

    int nonneg_ub_violations = 0;
    int nonneg_max_lt_avg = 0;
    int nonneg_fn_max_elem = 0;
    int nonneg_mean_ub_violations = 0;

    int signed_abs_ub_violations = 0;
    int signed_minmax_ub_violations = 0;
    int signed_abs_lt_avg = 0;
    int signed_minmax_gt_abs = 0;
    int signed_fn_max_abs = 0;
    int signed_fn_minmax = 0;
    int signed_mean_ub_violations = 0;
    int relu_dsa_ub_violations = 0;
    std::size_t total_groups_scanned_signed_abs = 0u;
    std::size_t total_groups_scanned_minmax = 0u;

    std::uniform_real_distribution<float> pos_dist(0.0f, 5.0f);
    std::uniform_real_distribution<float> sgn_dist(-5.0f, 5.0f);
    std::uniform_real_distribution<float> w_dist(0.0f, 2.0f);

    // Phase A: 2,500 non-negative adversarial queries (MaxElementwise 0-FN check).
    for (int qi = 0; qi < kNonNegQueries; ++qi) {
        for (std::size_t i = 0u; i < kStride; ++i) query[i] = pos_dist(rng);

        // Compute brute-force exact scores & per-group exact max.
        for (std::size_t t = 0u; t < kSeqLen; ++t) {
            exact_all[t] = {static_cast<uint32_t>(t),
                            ip::score_group_dot_fp32(query.data(), keys.data() + t * kStride, kH, kD)};
        }
        for (std::size_t g = 0u; g < kGroups; ++g) {
            float g_exact_max = -std::numeric_limits<float>::infinity();
            const std::size_t start = g * 4u;
            const std::size_t end = std::min(start + 4u, kSeqLen);
            for (std::size_t t = start; t < end; ++t) g_exact_max = std::max(g_exact_max, exact_all[t].score);

            const float ub_max_elem = ip::score_group_max_elem_ub_fp32(query.data(), k_max_elem.data() + g * kStride, kH, kD);
            const float avg_sc = ip::score_group_dot_fp32(query.data(), k_mean.data() + g * kStride, kH, kD);
            if (ub_max_elem < g_exact_max) ++nonneg_ub_violations;
            if (ub_max_elem < avg_sc - 1e-5f) ++nonneg_max_lt_avg;
            if (avg_sc < g_exact_max - 1e-5f) ++nonneg_mean_ub_violations;
        }

        std::sort(exact_all.begin(), exact_all.end(), exact_worse_first);
        const std::size_t n_got = ip::select_topk_certified_0fn_fp32(
            query.data(), keys.data(), k_max_elem.data(), nullptr,
            ip::PoolingMode::MaxElementwise, kSeqLen, kH, kD, kTopK,
            g_scratch.data(), t_scratch.data(), out_toks.data(), out_sc.data());
        if (n_got != kTopK) {
            ++nonneg_fn_max_elem;
        } else {
            for (std::size_t i = 0u; i < kTopK; ++i) {
                if (out_toks[i] != exact_all[i].token_idx) { ++nonneg_fn_max_elem; break; }
            }
        }
    }

    // Phase B: 2,500 arbitrary signed adversarial queries (MaxAbs + MinMax + ReLU-DSA 0-FN check).
    for (int qi = 0; qi < kSignedQueries; ++qi) {
        for (std::size_t i = 0u; i < kStride; ++i) query[i] = sgn_dist(rng);
        for (std::size_t h = 0u; h < kH; ++h) hw[h] = w_dist(rng);
        // Inject occasional massive query spike aligned with a canceling needle!
        if (qi % 5 == 0) {
            const std::size_t spike_t = (static_cast<std::size_t>(qi) * 12u) % (kGroups * 4u);
            if (spike_t < kSeqLen) {
                for (std::size_t i = 0u; i < kStride; ++i) query[i] = keys[spike_t * kStride + i];
            }
        }

        for (std::size_t t = 0u; t < kSeqLen; ++t) {
            exact_all[t] = {static_cast<uint32_t>(t),
                            ip::score_group_dot_fp32(query.data(), keys.data() + t * kStride, kH, kD)};
        }

        for (std::size_t g = 0u; g < kGroups; ++g) {
            float g_exact_max = -std::numeric_limits<float>::infinity();
            float g_relu_max = -std::numeric_limits<float>::infinity();
            const std::size_t start = g * 4u;
            const std::size_t end = std::min(start + 4u, kSeqLen);
            for (std::size_t t = start; t < end; ++t) {
                g_exact_max = std::max(g_exact_max, exact_all[t].score);
                g_relu_max = std::max(g_relu_max, ip::score_relu_dsa_fp32(query.data(), keys.data() + t * kStride, hw.data(), kH, kD));
            }
            const float ub_abs = ip::score_group_max_abs_ub_fp32(query.data(), k_max_abs.data() + g * kStride, kH, kD);
            const float ub_mm = ip::score_group_minmax_ub_fp32(query.data(), k_min.data() + g * kStride, k_max.data() + g * kStride, kH, kD);
            const float avg_sc = ip::score_group_dot_fp32(query.data(), k_mean.data() + g * kStride, kH, kD);
            const float ub_relu = ip::score_group_relu_dsa_max_abs_ub_fp32(query.data(), k_max_abs.data() + g * kStride, hw.data(), kH, kD);

            if (ub_abs < g_exact_max) ++signed_abs_ub_violations;
            if (ub_mm < g_exact_max) ++signed_minmax_ub_violations;
            if (ub_abs < avg_sc - 1e-5f) ++signed_abs_lt_avg;
            if (ub_mm > ub_abs + 1e-4f) ++signed_minmax_gt_abs;
            if (avg_sc < g_exact_max - 1e-5f) ++signed_mean_ub_violations;
            if (ub_relu < g_relu_max) ++relu_dsa_ub_violations;
        }

        std::sort(exact_all.begin(), exact_all.end(), exact_worse_first);

        std::size_t scanned_abs = 0u, scanned_mm = 0u;
        const std::size_t n_abs = ip::select_topk_certified_0fn_fp32(
            query.data(), keys.data(), k_max_abs.data(), nullptr,
            ip::PoolingMode::MaxAbs, kSeqLen, kH, kD, kTopK,
            g_scratch.data(), t_scratch.data(), out_toks.data(), out_sc.data(), &scanned_abs);
        total_groups_scanned_signed_abs += scanned_abs;
        if (n_abs != kTopK) {
            ++signed_fn_max_abs;
        } else {
            for (std::size_t i = 0u; i < kTopK; ++i) {
                if (out_toks[i] != exact_all[i].token_idx) { ++signed_fn_max_abs; break; }
            }
        }

        const std::size_t n_mm = ip::select_topk_certified_0fn_fp32(
            query.data(), keys.data(), k_min.data(), k_max.data(),
            ip::PoolingMode::MinMaxEnvelope, kSeqLen, kH, kD, kTopK,
            g_scratch.data(), t_scratch.data(), out_toks.data(), out_sc.data(), &scanned_mm);
        total_groups_scanned_minmax += scanned_mm;
        if (n_mm != kTopK) {
            ++signed_fn_minmax;
        } else {
            for (std::size_t i = 0u; i < kTopK; ++i) {
                if (out_toks[i] != exact_all[i].token_idx) { ++signed_fn_minmax; break; }
            }
        }
    }

    std::printf(
        "ADVERSARIAL 5000Q: nonneg_ub_viol=%d nonneg_max<avg=%d nonneg_0fn_misses=%d mean_nonneg_viol=%d | "
        "signed_abs_viol=%d signed_mm_viol=%d signed_abs<avg=%d signed_mm>abs=%d "
        "signed_abs_0fn=%d signed_mm_0fn=%d relu_viol=%d mean_signed_viol=%d | "
        "avg_groups_abs=%.2f/%zu avg_groups_mm=%.2f/%zu\n",
        nonneg_ub_violations, nonneg_max_lt_avg, nonneg_fn_max_elem, nonneg_mean_ub_violations,
        signed_abs_ub_violations, signed_minmax_ub_violations, signed_abs_lt_avg, signed_minmax_gt_abs,
        signed_fn_max_abs, signed_fn_minmax, relu_dsa_ub_violations, signed_mean_ub_violations,
        static_cast<double>(total_groups_scanned_signed_abs) / kSignedQueries, kGroups,
        static_cast<double>(total_groups_scanned_minmax) / kSignedQueries, kGroups);

    check(nonneg_ub_violations == 0, "0 UB violations across 2,500 non-negative queries (MaxElementwise)");
    check(nonneg_max_lt_avg == 0, "max_pool >= avg_pool across 2,500 non-negative queries");
    check(nonneg_fn_max_elem == 0, "0 false negatives across 2,500 non-negative queries");
    check(nonneg_mean_ub_violations > 0, "adversarial suite proves mean_pool violates UB (non-neg)");

    check(signed_abs_ub_violations == 0, "0 UB violations across 2,500 signed queries (MaxAbs)");
    check(signed_minmax_ub_violations == 0, "0 UB violations across 2,500 signed queries (MinMax)");
    check(signed_abs_lt_avg == 0, "MaxAbs UB >= avg_pool across 2,500 signed queries");
    check(signed_minmax_gt_abs == 0, "MinMax UB <= MaxAbs UB across 2,500 signed queries");
    check(signed_fn_max_abs == 0, "0 false negatives across 2,500 signed queries (MaxAbs)");
    check(signed_fn_minmax == 0, "0 false negatives across 2,500 signed queries (MinMax)");
    check(relu_dsa_ub_violations == 0, "0 ReLU-DSA UB violations across 2,500 signed queries");
    check(signed_mean_ub_violations > 0, "adversarial suite proves mean_pool violates UB (signed)");

    // Fail-closed checks: NaN/negative q for MaxElementwise -> +inf.
    query[0] = -0.1f;
    check(std::isinf(ip::score_group_max_elem_ub_fp32(query.data(), k_max_elem.data(), kH, kD)),
          "MaxElementwise UB fail-closed (+inf) on negative q");
    query[0] = std::numeric_limits<float>::quiet_NaN();
    check(std::isinf(ip::score_group_max_abs_ub_fp32(query.data(), k_max_abs.data(), kH, kD)),
          "MaxAbs UB fail-closed (+inf) on NaN q");
    check(std::isinf(ip::score_group_minmax_ub_fp32(query.data(), k_min.data(), k_max.data(), kH, kD)),
          "MinMax UB fail-closed (+inf) on NaN q");

    // Reject non-max modes inside certified selector.
    check(ip::select_topk_certified_0fn_fp32(
              query.data(), keys.data(), k_mean.data(), nullptr,
              ip::PoolingMode::Mean, kSeqLen, kH, kD, kTopK,
              g_scratch.data(), t_scratch.data(), out_toks.data()) == 0u,
          "certified selector rejects Mean pooling");
    check(ip::select_topk_certified_0fn_fp32(
              query.data(), keys.data(), k_mean.data(), nullptr,
              ip::PoolingMode::Gated, kSeqLen, kH, kD, kTopK,
              g_scratch.data(), t_scratch.data(), out_toks.data()) == 0u,
          "certified selector rejects Gated pooling");

    // Gated pooling smoke test with Modell's distilled GateParams.
    std::vector<float> k_gated(kGroups * kStride);
    check(ip::compress_sequence_fp32(keys.data(), kSeqLen, kH, kD, ip::PoolingMode::Gated, gate, k_gated.data()) == kGroups,
          "compress Gated distilled ok");
    for (float v : k_gated) check(std::isfinite(v), "Gated pooled output finite");

    // Pruning-path smoke test (isolated sparse needles so early-exit actually triggers).
    std::vector<float> p_keys(kSeqLen * kStride, 0.01f);
    for (std::size_t idx = 0u; idx < kTopK; ++idx) {
        const std::size_t tok = (idx * 7u + 3u) % kSeqLen;
        for (std::size_t d = 0u; d < kStride; ++d) p_keys[tok * kStride + d] = 10.0f;
    }
    std::vector<float> p_q(kStride, 1.0f);
    std::vector<float> p_abs(kGroups * kStride);
    ip::compress_sequence_fp32(p_keys.data(), kSeqLen, kH, kD, ip::PoolingMode::MaxAbs, gate, p_abs.data());
    std::size_t pruned_scanned = 0u;
    const std::size_t n_pruned = ip::select_topk_certified_0fn_fp32(
        p_q.data(), p_keys.data(), p_abs.data(), nullptr,
        ip::PoolingMode::MaxAbs, kSeqLen, kH, kD, kTopK,
        g_scratch.data(), t_scratch.data(), out_toks.data(), out_sc.data(), &pruned_scanned);
    check(n_pruned == kTopK && pruned_scanned < kGroups,
          "certified 0-FN selector prunes groups on sparse needles");
}

}  // namespace

int main() {
    test_env_gates();
    test_dfly21_budgets_and_validation();
    test_dfly21_lc_and_confidence();
    test_dfly21_prediction_carry();
    test_dfly21_litetree_and_causal_tree();
    test_dfly21_block_forward_ref();
    test_indexpool_budgets_and_validation();
    test_indexpool_5000_adversarial_zero_fn();

    std::printf("SUMMARY: %d checks, %d failures\n", g_checks, g_failures);
    return (g_failures == 0) ? 0 : 1;
}
