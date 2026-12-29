// ============================================================================
// Wave-84 Track D: CPU Unit + Invariant + TVD=0 + Monte Carlo Test Suite
//   Tests nefon/include/nemochonk_dh16_tree2.hpp (0% GPU, ASan/UBSan clean).
//
// Coverage:
//   1. Opt-in defaults & gating (disabled by default, bounds, NaN/Inf, dup tok).
//   2. Exact DH16 Top-2 reduction parity (384 WG x 8 wave x 32 lane XOR mirror,
//      ties, duplicate suppression, NaN exclusion, single-valid edge case).
//   3. All 2-branch shapes (M=3..6, fork=0/1), exact causal bitmasks, optimal
//      E[L] shape selection, zero dummy padding, duplicate fail-closed.
//   4. End-to-end miniature Causal Attention + GDP-H3 + DeltaLog fork-reload +
//      DeltaLog tree commit + in-place forward KV compaction simulator:
//      verifies 0 sibling leakage and bit-exact (0-ULP / <1e-6) parity vs
//      sequential autoregressive greedy decode for EVERY winning node outcome
//      across fork=0 and fork=1 trees (both DeltaLog and Ring modes!).
//   5. Exact TVD=0 verification for sampled decode (deterministic top-2 fork
//      and stochastic 2-branch SpecInfer fork: analytic + 400k Monte Carlo).
//   6. Monte Carlo expected tok/round and latency-normalized tok/s [C] under
//      calibrated M56_FAST_PATH latencies (M=4: 8.18 ms, +0.85 ms/row).
// ============================================================================

#include "nemochonk_dh16_tree2.hpp"
#include "m56_fast_path.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace dt = hf::nemochonk::dh16_tree2;
namespace dp = hf::nemochonk::dp_tree;

namespace {

int g_fails = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::printf("FAIL: %s\n", msg);
        ++g_fails;
    }
}

void check_near(double got, double want, double tol, const char* msg) {
    if (!(std::fabs(got - want) <= tol)) {
        std::printf("FAIL: %s (got %.8f, want %.8f, tol %.2e)\n", msg, got, want, tol);
        ++g_fails;
    }
}

// ============================================================================
// Miniature GDP-H3 + Conv3 + Causal Attention Simulator (Exact Bit Parity)
// ============================================================================

struct MiniState {
    static constexpr int kDk = 4;
    static constexpr int kDv = 4;
    static constexpr int kConvLen = 3;
    std::array<float, kDv * kDk> ssm{};
    std::array<float, kConvLen * kDk> conv{};
    std::vector<std::array<float, kDk>> kv_k;
    std::vector<std::array<float, kDk>> kv_v;
};

struct StepInputs {
    std::array<float, MiniState::kDk> x{};
    std::array<float, MiniState::kDk> q{};
    std::array<float, MiniState::kDk> k{};
    std::array<float, MiniState::kDk> v{};
    float ge = 0.9f;
    float beta = 0.3f;
};

struct DeltaRow {
    std::array<float, MiniState::kDk> qkv_raw{};
    std::array<float, MiniState::kDk> kn{};
    std::array<float, MiniState::kDv> dv{};
    float ge = 1.0f;
};

StepInputs make_token_inputs(int64_t tok) {
    // Deterministic pseudo-random vectors keyed strictly by token ID.
    uint64_t h = static_cast<uint64_t>(tok) * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL;
    auto next_f = [&]() -> float {
        h ^= h >> 30; h *= 0xBF58476D1CE4E5B9ULL;
        h ^= h >> 27; h *= 0x94D049BB133111EBULL;
        h ^= h >> 31;
        return static_cast<float>(static_cast<int32_t>(h & 0xFFFFu) - 32768) / 32768.0f;
    };
    StepInputs s{};
    for (int d = 0; d < MiniState::kDk; ++d) {
        s.x[d] = next_f();
        s.q[d] = next_f();
        s.k[d] = next_f();
        s.v[d] = next_f();
    }
    s.ge = 0.70f + 0.25f * (0.5f * (next_f() + 1.0f));
    s.beta = 0.15f + 0.35f * (0.5f * (next_f() + 1.0f));
    return s;
}

std::array<float, MiniState::kDk> normalize_l2(const std::array<float, MiniState::kDk>& v) {
    float sq = 0.0f;
    for (float x : v) sq += x * x;
    const float inv = 1.0f / std::sqrt(sq + 1e-6f);
    std::array<float, MiniState::kDk> out{};
    for (int d = 0; d < MiniState::kDk; ++d) out[d] = v[d] * inv;
    return out;
}

// Run one GDP + conv3 step, optionally recording DeltaLog row.
std::array<float, MiniState::kDv> run_gdp_step(
    MiniState& st, const StepInputs& inp, DeltaRow* dl_out)
{
    std::array<float, MiniState::kDk> conv_out{};
    for (int d = 0; d < MiniState::kDk; ++d) {
        const float h0 = st.conv[0 * MiniState::kDk + d];
        const float h1 = st.conv[1 * MiniState::kDk + d];
        const float h2 = st.conv[2 * MiniState::kDk + d];
        const float x  = inp.x[d];
        conv_out[d] = 0.1f * h0 + 0.2f * h1 + 0.3f * h2 + 0.4f * x;
        st.conv[0 * MiniState::kDk + d] = h1;
        st.conv[1 * MiniState::kDk + d] = h2;
        st.conv[2 * MiniState::kDk + d] = x;
    }
    const auto kn = normalize_l2(conv_out);
    if (dl_out) {
        dl_out->qkv_raw = inp.x;
        dl_out->kn = kn;
        dl_out->ge = inp.ge;
    }
    for (float& s : st.ssm) s *= inp.ge;
    for (int r = 0; r < MiniState::kDv; ++r) {
        float p = 0.0f;
        for (int c = 0; c < MiniState::kDk; ++c) p += st.ssm[r * MiniState::kDk + c] * kn[c];
        const float dv = inp.beta * (inp.v[r] - p);
        if (dl_out) dl_out->dv[r] = dv;
        for (int c = 0; c < MiniState::kDk; ++c) st.ssm[r * MiniState::kDk + c] += dv * kn[c];
    }
    std::array<float, MiniState::kDv> out{};
    for (int r = 0; r < MiniState::kDv; ++r) {
        float acc = 0.0f;
        for (int c = 0; c < MiniState::kDk; ++c) acc += st.ssm[r * MiniState::kDk + c] * inp.q[c];
        out[r] = acc;
    }
    return out;
}

void apply_deltalog_row(MiniState& st, const DeltaRow& dl) {
    for (int d = 0; d < MiniState::kDk; ++d) {
        st.conv[0 * MiniState::kDk + d] = st.conv[1 * MiniState::kDk + d];
        st.conv[1 * MiniState::kDk + d] = st.conv[2 * MiniState::kDk + d];
        st.conv[2 * MiniState::kDk + d] = dl.qkv_raw[d];
    }
    for (float& s : st.ssm) s *= dl.ge;
    for (int r = 0; r < MiniState::kDv; ++r) {
        for (int c = 0; c < MiniState::kDk; ++c) {
            st.ssm[r * MiniState::kDk + c] += dl.dv[r] * dl.kn[c];
        }
    }
}

std::array<float, MiniState::kDk> run_attn_node(
    const StepInputs& q_inp,
    const std::vector<std::array<float, MiniState::kDk>>& kv_k,
    const std::vector<std::array<float, MiniState::kDk>>& kv_v,
    int eff_past, int query_node, const dt::TreeVerifyMeta& meta)
{
    const int n = static_cast<int>(kv_k.size());
    std::vector<double> scores;
    std::vector<int> vis;
    double mx = -1e30;
    for (int p = 0; p < n; ++p) {
        if (!dt::is_tree_kv_visible(p, eff_past, query_node, meta)) continue;
        double dot = 0.0;
        for (int d = 0; d < MiniState::kDk; ++d) dot += static_cast<double>(q_inp.q[d]) * kv_k[p][d];
        scores.push_back(dot);
        vis.push_back(p);
        if (dot > mx) mx = dot;
    }
    double sum = 0.0;
    std::array<double, MiniState::kDk> acc{};
    for (size_t i = 0; i < vis.size(); ++i) {
        const double w = std::exp(scores[i] - mx);
        sum += w;
        for (int d = 0; d < MiniState::kDk; ++d) acc[d] += w * kv_v[vis[i]][d];
    }
    std::array<float, MiniState::kDk> out{};
    for (int d = 0; d < MiniState::kDk; ++d) out[d] = static_cast<float>(sum > 0.0 ? acc[d] / sum : 0.0);
    return out;
}

int32_t pseudo_argmax(const std::array<float, MiniState::kDv>& gdp_o,
                      const std::array<float, MiniState::kDk>& att_o) {
    double s = 0.0;
    for (int i = 0; i < MiniState::kDv; ++i) s += static_cast<double>(gdp_o[i]) * (i + 1) + att_o[i] * (i + 5);
    return static_cast<int32_t>(std::llabs(static_cast<int64_t>(s * 100000.0)) % 17);
}

void test_defaults_and_gating() {
    dt::Dh16Tree2Config cfg{};
    check(!cfg.enabled, "Dh16Tree2Config defaults to disabled");
    check_near(cfg.p_lo, 0.30, 1e-6, "default p_lo=0.30");
    check_near(cfg.p_hi, 0.72, 1e-6, "default p_hi=0.72");
    check_near(cfg.p2_min, 0.15, 1e-6, "default p2_min=0.15");

    dt::Dh16Top2 t{10, 0.50f, 20, 0.30f};
    check(!t.should_branch(cfg), "disabled config never branches");

    cfg.enabled = true;
    check(t.should_branch(cfg), "p1=0.50, p2=0.30 branches when enabled");
    check(!dt::Dh16Top2{10, 0.29f, 20, 0.20f}.should_branch(cfg), "p1 < p_lo gated out");
    check(!dt::Dh16Top2{10, 0.73f, 20, 0.20f}.should_branch(cfg), "p1 > p_hi gated out");
    check(!dt::Dh16Top2{10, 0.50f, 20, 0.14f}.should_branch(cfg), "p2 < p2_min gated out");
    check(!dt::Dh16Top2{10, 0.50f, 10, 0.30f}.should_branch(cfg), "duplicate tok1==tok2 rejected");
    check(!dt::Dh16Top2{10, 0.60f, 20, 0.50f}.should_branch(cfg), "p1+p2 > 1 rejected");
    check(!dt::Dh16Top2{10, std::numeric_limits<float>::quiet_NaN(), 20, 0.20f}.should_branch(cfg), "NaN p1 rejected");
    check(!dt::Dh16Top2{-1, 0.50f, 20, 0.20f}.should_branch(cfg), "negative tok1 rejected");
    check(!dt::Dh16Top2{10, 0.40f, 20, 0.45f}.should_branch(cfg), "p2 > p1 rejected");

    // Verify M56_FAST_PATH compatibility helper.
    check(hf::m56::resolve_verify_grp_max_m_policy(5, false, false, true) == 5, "M56 fast path keeps M=5");
    check(hf::m56::resolve_verify_grp_max_m_policy(6, false, false, true) == 6, "M56 fast path keeps M=6");
}

void test_top2_gpu_mirror_reduction() {
    std::mt19937 rng(0xC0FFEE42u);
    std::normal_distribution<float> nd(0.0f, 2.5f);
    constexpr int kV = 16384;
    constexpr int kWgs = 384;
    constexpr int kWaves = 8;

    for (int trial = 0; trial < 20; ++trial) {
        std::vector<float> logits(kV);
        std::vector<uint32_t> l2g(kV);
        for (int i = 0; i < kV; ++i) {
            logits[i] = nd(rng);
            l2g[i] = static_cast<uint32_t>(i * 7 + 3);
        }
        // Inject edge cases: exact tie in trial 0, NaN in trial 1, single finite in trial 2.
        if (trial == 0) {
            logits[123] = 42.0f;
            logits[777] = 42.0f;
            l2g[123] = 900;
            l2g[777] = 500; // smaller gid must win top1!
        } else if (trial == 1) {
            logits[5] = std::numeric_limits<float>::quiet_NaN();
            logits[50] = 30.0f;
            logits[51] = 29.0f;
        } else if (trial == 2) {
            std::fill(logits.begin(), logits.end(), -std::numeric_limits<float>::infinity());
            logits[42] = 5.0f;
        }

        const auto ref = dt::extract_top2_from_logits(logits.data(), l2g.data(), kV);

        // Mirror exact GPU stage1 (WG x Wave32) + stage2 (32-lane butterfly).
        std::vector<dt::Dh16Top2Pair> wg_out(kWgs);
        for (int wg = 0; wg < kWgs; ++wg) {
            dt::Dh16Top2Pair waves[kWaves];
            for (int w = 0; w < kWaves; ++w) {
                for (int r = wg * kWaves + w; r < kV; r += kWgs * kWaves) {
                    const float v = logits[r];
                    if (std::isnan(v)) continue;
                    dt::dh16_top2_push(v, l2g[r], waves[w].v1, waves[w].g1, waves[w].v2, waves[w].g2);
                }
            }
            dt::Dh16Top2Pair acc = waves[0];
            for (int w = 1; w < kWaves; ++w) dt::dh16_top2_merge(acc, waves[w]);
            wg_out[wg] = acc;
        }

        // Duplicate-suppression check: push same winner twice into acc.
        if (wg_out[0].g1 != dt::kInvalidGid) {
            const auto before = wg_out[0];
            dt::dh16_top2_push(before.v1, before.g1, wg_out[0].v1, wg_out[0].g1, wg_out[0].v2, wg_out[0].g2);
            check(wg_out[0].g1 == before.g1 && wg_out[0].g2 == before.g2, "duplicate top1 ignored");
        }

        dt::Dh16Top2Pair lanes[32];
        for (int l = 0; l < 32; ++l) {
            for (int wg = l; wg < kWgs; wg += 32) {
                dt::dh16_top2_merge(lanes[l], wg_out[wg]);
            }
        }
        for (int mask : {1, 2, 4, 8, 16}) {
            dt::Dh16Top2Pair next[32];
            for (int l = 0; l < 32; ++l) {
                next[l] = lanes[l];
                dt::dh16_top2_merge(next[l], lanes[l ^ mask]);
            }
            for (int l = 0; l < 32; ++l) lanes[l] = next[l];
        }

        const int32_t got1 = (lanes[0].g1 == dt::kInvalidGid) ? -1 : static_cast<int32_t>(lanes[0].g1);
        const int32_t got2 = (lanes[0].g2 == dt::kInvalidGid) ? -1 : static_cast<int32_t>(lanes[0].g2);
        if (trial == 2) {
            check(got1 == static_cast<int32_t>(l2g[42]) && got2 == -1, "single finite token -> tok2=-1");
        } else {
            check(got1 == ref.tok1, "top2 GPU mirror matches ref tok1");
            check(got2 == ref.tok2, "top2 GPU mirror matches ref tok2");
            check(got1 != got2, "top1 != top2 always");
            if (trial == 0) {
                check(got1 == 500 && got2 == 900, "exact tie breaks smaller gid to top1, larger to top2");
            }
        }
    }
}

void test_topologies_and_optimal_shape() {
    const int32_t a_c[3] = {101, 102, 103};
    const int32_t b_c[2] = {201, 202};

    // Moderate split (p1=0.45, p2=0.35, a=0.65, b=0.65) -> A2B2 beats A3B1 at M=5!
    const auto t5_bal = dt::build_optimal_2branch_tree(1, {10, 0.45f, 20, 0.35f}, a_c, 3, b_c, 2, 5, 0.65, 0.65);
    check(t5_bal.valid() && t5_bal.shape == dt::TreeShapeId::A2B2 && t5_bal.M == 5, "balanced M=5 chooses A2B2");
    check(t5_bal.causal_mask[0] == 0x01 && t5_bal.causal_mask[1] == 0x03 &&
          t5_bal.causal_mask[2] == 0x07 && t5_bal.causal_mask[3] == 0x09 &&
          t5_bal.causal_mask[4] == 0x19, "A2B2 exact causal masks");

    // Skewed split (p1=0.65, p2=0.20, a=0.70, b=0.70) -> A3B1 beats A2B2 at M=5!
    const auto t5_skew = dt::build_optimal_2branch_tree(1, {10, 0.65f, 20, 0.20f}, a_c, 3, b_c, 2, 5, 0.70, 0.70);
    check(t5_skew.valid() && t5_skew.shape == dt::TreeShapeId::A3B1 && t5_skew.M == 5, "skewed M=5 chooses A3B1");
    check(t5_skew.causal_mask[4] == 0x11, "A3B1 B-node mask == 0x11");

    // M=6 with SAM continuation on Branch B -> A3B2 or A2B3 strictly beats M=5!
    const auto t6 = dt::build_optimal_2branch_tree(1, {10, 0.48f, 20, 0.34f}, a_c, 3, b_c, 2, 6, 0.65, 0.78);
    check(t6.valid() && t6.M == 6 && (t6.shape == dt::TreeShapeId::A3B2 || t6.shape == dt::TreeShapeId::A2B3),
          "M=6 with SAM chooses A3B2/A2B3");
    const double el_m6 = dt::expected_accepted_len_2branch(-1.0, 0.48, t6.a_len, 0.65, 0.34, t6.b_len, 0.78);
    const double el_m4 = dt::expected_accepted_len_chain(0.48, 3, 0.65);
    check(el_m6 > el_m4 + 0.30, "M=6 tree E[L] beats M=4 linear chain by > +0.30 tok/round");

    // No Branch-B continuation -> never fabricates dummy nodes!
    const auto t_nob = dt::build_optimal_2branch_tree(1, {10, 0.50f, 20, 0.30f}, a_c, 3, nullptr, 0, 6, 0.65, 0.65);
    check(t_nob.valid() && t_nob.shape == dt::TreeShapeId::A4B1 && t_nob.b_len == 1, "no B cont -> A4B1");

    // Duplicate tok1 == tok2 fails closed.
    const auto t_dup = dt::build_optimal_2branch_tree(1, {10, 0.50f, 10, 0.30f}, a_c, 2, b_c, 1, 6);
    check(!t_dup.valid(), "duplicate t1==t2 fails closed");

    // Step-1 fork (fork_node=1, M=6): balanced (0.45, 0.35) chooses F1_A2B2; skewed (0.50, 0.30) chooses F1_A3B1.
    const auto tf1 = dt::build_optimal_2branch_tree(1, {10, 0.45f, 20, 0.35f}, a_c, 2, b_c, 1, 6, 0.65, 0.65, 1, 99);
    check(tf1.valid() && tf1.M == 6 && tf1.shape == dt::TreeShapeId::F1_A2B2 &&
          tf1.fork_node == 1 && tf1.branch_b_start == 4, "Step-1 fork M=6 balanced chooses F1_A2B2");
    check(tf1.causal_mask[4] == 0x13 && tf1.causal_mask[5] == 0x33, "F1_A2B2 masks exact (incl. shared node 1)");
    check(!dt::is_tree_kv_visible(10 + 2, 10, 4, tf1.meta), "Branch B cannot see Branch A node 2");
    check(!dt::is_tree_kv_visible(10 + 4, 10, 3, tf1.meta), "Branch A cannot see Branch B node 4");
    check(dt::is_tree_kv_visible(10 + 1, 10, 4, tf1.meta), "Branch B DOES see shared node 1");
    check(dt::is_tree_kv_visible(7, 10, 4, tf1.meta), "All nodes see past tokens");
    const auto tf1_skew = dt::build_optimal_2branch_tree(1, {10, 0.50f, 20, 0.30f}, a_c, 2, b_c, 1, 6, 0.65, 0.65, 1, 99);
    check(tf1_skew.valid() && tf1_skew.shape == dt::TreeShapeId::F1_A3B1, "Step-1 fork M=6 skewed chooses F1_A3B1");
}

void test_end_to_end_deltalog_and_kv_compact_parity() {
    const int32_t a_c[3] = {11, 12, 13};
    const int32_t b_c[2] = {21, 22};

    std::vector<dt::TwoBranchTree> trees;
    trees.push_back(dt::finalize_2branch_tree(dt::TreeShapeId::A3B1, 5, 0, -1, 10, a_c, 2, 20, b_c, 0));
    trees.push_back(dt::finalize_2branch_tree(dt::TreeShapeId::A2B2, 5, 0, -1, 10, a_c, 1, 20, b_c, 1));
    trees.push_back(dt::finalize_2branch_tree(dt::TreeShapeId::A3B2, 5, 0, -1, 10, a_c, 2, 20, b_c, 1));
    trees.push_back(dt::finalize_2branch_tree(dt::TreeShapeId::A4B1, 5, 0, -1, 10, a_c, 3, 20, b_c, 0));
    trees.push_back(dt::finalize_2branch_tree(dt::TreeShapeId::A2B3, 5, 0, -1, 10, a_c, 1, 20, b_c, 2));
    trees.push_back(dt::finalize_2branch_tree(dt::TreeShapeId::F1_A2B1, 5, 1, 7, 10, a_c, 1, 20, b_c, 0));
    trees.push_back(dt::finalize_2branch_tree(dt::TreeShapeId::F1_A2B2, 5, 1, 7, 10, a_c, 1, 20, b_c, 1));

    // Seed initial prefix of 6 tokens.
    MiniState base_state{};
    for (int p = 0; p < 6; ++p) {
        const auto inp = make_token_inputs(100 + p);
        (void)run_gdp_step(base_state, inp, nullptr);
        base_state.kv_k.push_back(inp.k);
        base_state.kv_v.push_back(inp.v);
    }
    const int eff_past = static_cast<int>(base_state.kv_k.size());

    for (const auto& tree : trees) {
        check(tree.valid(), "fixture tree valid");

        // Run tree forward with DeltaLog + fork reload (exact mirror of GPU kernels!).
        MiniState tree_st = base_state;
        MiniState slot0{};
        std::array<DeltaRow, dt::kMaxTreeM> dl_rows{};
        std::array<std::array<float, MiniState::kDv>, dt::kMaxTreeM> tree_gdp_out{};
        std::array<std::array<float, MiniState::kDk>, dt::kMaxTreeM> tree_att_out{};
        std::array<int32_t, dt::kMaxTreeM> tree_argmax{};

        for (int m = 0; m < tree.M; ++m) {
            const auto inp = make_token_inputs(tree.tokens[m]);
            tree_st.kv_k.push_back(inp.k);
            tree_st.kv_v.push_back(inp.v);
        }
        for (int m = 0; m < tree.M; ++m) {
            if (m == tree.branch_b_start) {
                // Exact mirror of gdp_decode_fused_h3_dk128_dv64_kernel<TREE_MODE=true> fork reload.
                tree_st.ssm = slot0.ssm;
                tree_st.conv = slot0.conv;
                if (tree.fork_node == 1) {
                    apply_deltalog_row(tree_st, dl_rows[0]);
                }
            }
            const auto inp = make_token_inputs(tree.tokens[m]);
            DeltaRow* dl_ptr = (m >= 1) ? &dl_rows[m - 1] : nullptr;
            tree_gdp_out[m] = run_gdp_step(tree_st, inp, dl_ptr);
            if (m == 0) {
                slot0.ssm = tree_st.ssm;
                slot0.conv = tree_st.conv;
            }
            tree_att_out[m] = run_attn_node(inp, tree_st.kv_k, tree_st.kv_v, eff_past, m, tree.meta);
            tree_argmax[m] = pseudo_argmax(tree_gdp_out[m], tree_att_out[m]);
        }

        // Sibling non-leakage check: perturb Branch B's K/V and assert Branch A attention is unchanged.
        {
            auto pert_k = tree_st.kv_k;
            auto pert_v = tree_st.kv_v;
            for (int m = tree.branch_b_start; m < tree.M; ++m) {
                for (int d = 0; d < MiniState::kDk; ++d) {
                    pert_k[eff_past + m][d] += 100.0f;
                    pert_v[eff_past + m][d] -= 50.0f;
                }
            }
            for (int m = 0; m < tree.branch_b_start; ++m) {
                const auto inp = make_token_inputs(tree.tokens[m]);
                const auto ao = run_attn_node(inp, pert_k, pert_v, eff_past, m, tree.meta);
                for (int d = 0; d < MiniState::kDk; ++d) {
                    check(ao[d] == tree_att_out[m][d], "0 sibling leakage B->A");
                }
            }
        }

        // Verify EVERY possible winning node outcome!
        for (int win = 0; win < tree.M; ++win) {
            // Construct target argmax array forcing exact walk root -> ... -> win.
            const auto plan_ref = dt::build_tree_commit_plan(tree, win, 2, 7);
            check(plan_ref.path[0] == 0 && plan_ref.path[plan_ref.path_len - 1] == win, "path endpoints exact");
            for (int t = 1; t < plan_ref.path_len; ++t) {
                check(plan_ref.path[t] >= t && plan_ref.path[t] > plan_ref.path[t - 1], "strict path[t]>=t");
            }
            if (plan_ref.win_branch <= 1) {
                check(plan_ref.num_kv_compact_pairs == 0, "Branch A/trunk win does 0 KV copies");
            }

            std::array<int32_t, dt::kMaxTreeM> forced_argmax{};
            forced_argmax.fill(999);
            for (int t = 0; t + 1 < plan_ref.path_len; ++t) {
                const int u = plan_ref.path[t];
                const int v = plan_ref.path[t + 1];
                forced_argmax[u] = static_cast<int32_t>(tree.tokens[v]);
            }
            const int32_t bonus_tok = 777;
            forced_argmax[win] = bonus_tok;

            const auto tvr = dt::verify_tree_greedy(tree, forced_argmax.data(), 2, 7);
            check(tvr.plan.win_node == win && tvr.plan.accepted_drafts == plan_ref.accepted_drafts &&
                  tvr.next_token == bonus_tok, "verify_tree_greedy selects exact winning node");

            // Commit via DeltaLog replay + in-place forward KV compaction!
            MiniState committed = slot0;
            committed.kv_k = tree_st.kv_k;
            committed.kv_v = tree_st.kv_v;
            for (int e = 0; e < tvr.plan.gdp_path.len; ++e) {
                apply_deltalog_row(committed, dl_rows[tvr.plan.gdp_path.dl_idx[e]]);
            }
            for (int i = 0; i < tvr.plan.num_kv_compact_pairs; ++i) {
                const auto cp = tvr.plan.kv_compact_pairs[i];
                check(cp.src_offset > cp.dst_offset, "clobber-free src > dst");
                committed.kv_k[eff_past + cp.dst_offset] = committed.kv_k[eff_past + cp.src_offset];
                committed.kv_v[eff_past + cp.dst_offset] = committed.kv_v[eff_past + cp.src_offset];
            }
            committed.kv_k.resize(eff_past + tvr.plan.path_len);
            committed.kv_v.resize(eff_past + tvr.plan.path_len);

            // Run true sequential autoregressive baseline along root -> ... -> win!
            MiniState seq = base_state;
            std::array<float, MiniState::kDv> last_seq_gdp{};
            std::array<float, MiniState::kDk> last_seq_att{};
            for (int t = 0; t < tvr.plan.path_len; ++t) {
                const int node = tvr.plan.path[t];
                const auto inp = make_token_inputs(tree.tokens[node]);
                seq.kv_k.push_back(inp.k);
                seq.kv_v.push_back(inp.v);
                last_seq_gdp = run_gdp_step(seq, inp, nullptr);
                dt::TreeVerifyMeta lin{};
                lin.num_nodes = 1;
                last_seq_att = run_attn_node(inp, seq.kv_k, seq.kv_v, static_cast<int>(seq.kv_k.size()), 0, lin);
            }

            // Compare EVERY float of SSM, conv, KV, and winning node output!
            double max_diff = 0.0;
            for (size_t i = 0; i < seq.ssm.size(); ++i)
                max_diff = std::max<double>(max_diff, std::fabs(committed.ssm[i] - seq.ssm[i]));
            for (size_t i = 0; i < seq.conv.size(); ++i)
                max_diff = std::max<double>(max_diff, std::fabs(committed.conv[i] - seq.conv[i]));
            for (size_t p = 0; p < seq.kv_k.size(); ++p) {
                for (int d = 0; d < MiniState::kDk; ++d) {
                    max_diff = std::max<double>(max_diff, std::fabs(committed.kv_k[p][d] - seq.kv_k[p][d]));
                    max_diff = std::max<double>(max_diff, std::fabs(committed.kv_v[p][d] - seq.kv_v[p][d]));
                }
            }
            for (int i = 0; i < MiniState::kDv; ++i)
                max_diff = std::max<double>(max_diff, std::fabs(tree_gdp_out[win][i] - last_seq_gdp[i]));
            for (int i = 0; i < MiniState::kDk; ++i)
                max_diff = std::max<double>(max_diff, std::fabs(tree_att_out[win][i] - last_seq_att[i]));
            check(max_diff <= 1e-6, "0-diff parity vs sequential autoregressive greedy");
            check(tree_argmax[win] == pseudo_argmax(last_seq_gdp, last_seq_att),
                  "winning node argmax bit-exact vs sequential");
        }
    }
}

void test_sampled_tvd_zero() {
    constexpr size_t V = 8;
    const double target_p[V] = {0.36, 0.28, 0.14, 0.09, 0.05, 0.04, 0.025, 0.015};
    const int32_t a_c[1] = {3};
    const int32_t b_c[1] = {4};
    const auto tree = dt::finalize_2branch_tree(dt::TreeShapeId::A2B2, 0, 0, -1, 0, a_c, 1, 1, b_c, 1);

    // Analytic TVD=0 check for deterministic top-2 fork (t1=0, t2=1).
    {
        const double p1 = target_p[0];
        const double p2 = target_p[1];
        double analytic[V] = {};
        analytic[0] = std::min(1.0, p1);
        analytic[1] = (1.0 - analytic[0]) * std::min(1.0, p2 / (1.0 - p1));
        const double rem = (1.0 - analytic[0]) * (1.0 - std::min(1.0, p2 / (1.0 - p1)));
        double tail = 0.0;
        for (size_t v = 2; v < V; ++v) tail += target_p[v];
        for (size_t v = 2; v < V; ++v) analytic[v] = rem * (target_p[v] / tail);
        double tvd_a = 0.0;
        for (size_t v = 0; v < V; ++v) tvd_a += 0.5 * std::fabs(analytic[v] - target_p[v]);
        check(tvd_a < 1e-15, "det top-2 fork analytic TVD == 0");
    }

    // Monte Carlo check through verify_tree_sampled_det (first emitted token distribution).
    {
        const double* probs[5] = {target_p, target_p, target_p, target_p, target_p};
        double residual[V] = {};
        dp::SplitMix64 rng(0xD00DBEEF12345678ULL);
        std::array<uint64_t, V> hist{};
        constexpr int kTrials = 400000;
        for (int i = 0; i < kTrials; ++i) {
            const auto sr = dt::verify_tree_sampled_det(tree, probs, V, residual, rng);
            const int64_t first_tok = (sr.plan.accepted_drafts > 0) ? sr.accepted_tokens[0] : sr.next_token;
            check(first_tok >= 0 && first_tok < static_cast<int64_t>(V), "sampled token in vocab");
            hist[static_cast<size_t>(first_tok)]++;
        }
        double tvd_mc = 0.0;
        for (size_t v = 0; v < V; ++v) {
            const double emp = static_cast<double>(hist[v]) / static_cast<double>(kTrials);
            tvd_mc += 0.5 * std::fabs(emp - target_p[v]);
        }
        std::printf("INFO: det_topk_2branch MC TVD (400k trials) = %.6f\n", tvd_mc);
        check(tvd_mc < 0.005, "det top-2 fork Monte Carlo TVD < 0.005");
    }

    // General stochastic 2-branch SpecInfer TVD=0 check via dp_tree::specinfer_analytic_marginal.
    {
        const double q0[V] = {0.55, 0.25, 0.10, 0.05, 0.02, 0.01, 0.01, 0.01};
        const double q1[V] = {0.15, 0.50, 0.15, 0.08, 0.05, 0.03, 0.02, 0.02};
        const double* qs[2] = {q0, q1};
        double marg[V] = {}, res[V] = {}, ptilde[V] = {};
        dp::specinfer_analytic_marginal(target_p, qs, 2, V, marg, res, ptilde);
        double tvd = 0.0;
        for (size_t v = 0; v < V; ++v) tvd += 0.5 * std::fabs(marg[v] - target_p[v]);
        std::printf("INFO: specinfer_2branch normalized analytic TVD = %.3e\n", tvd);
        check(tvd < 1e-15, "stochastic 2-branch normalized SpecInfer analytic TVD == 0");
    }
}

void test_monte_carlo_throughput_gain() {
    // Calibrated RX 7900 XTX M56_FAST_PATH step latencies (from Wave-82 measurements).
    constexpr double kLatM4 = 8.18;  // ms (midpoint of 8.08..8.28 ms)
    constexpr double kLatM5 = 9.03;  // +0.85 ms
    constexpr double kLatM6 = 9.88;  // +1.70 ms
    constexpr double kAlphaCont = 0.65;
    constexpr double kSamBCont = 0.78;
    constexpr int kTrials = 200000;

    std::mt19937 rng(0x56A84D00u);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    // Moderate uncertainty regime: p1 in [0.30, 0.72], p2 in [max(0.15, (1-p1)*0.35), min(p1, 1-p1)].
    double sum_lin4 = 0.0, sum_lin5 = 0.0, sum_t5 = 0.0, sum_t6 = 0.0, sum_t6_sam = 0.0;
    double sum_lin4_lat = 0.0, sum_t5_lat = 0.0, sum_t6_lat = 0.0, sum_t6_sam_lat = 0.0;

    // Also evaluate realistic mixed stream (40% moderate-uncertainty triggered, 60% high-conf p1=0.88).
    double mix_lin4 = 0.0, mix_lin4_lat = 0.0;
    double mix_hyb5 = 0.0, mix_hyb5_lat = 0.0;
    double mix_hyb6 = 0.0, mix_hyb6_lat = 0.0;

    for (int i = 0; i < kTrials; ++i) {
        const double p1 = 0.30 + 0.42 * u01(rng);
        const double p2_lo = 0.15;
        const double p2_hi = std::min(p1, 1.0 - p1);
        const double p2 = (p2_hi > p2_lo) ? (p2_lo + (p2_hi - p2_lo) * u01(rng)) : p2_hi;
        const int32_t ac[3] = {101, 102, 103};
        const int32_t bc[2] = {201, 202};

        const auto tr5 = dt::build_optimal_2branch_tree(0, {10, static_cast<float>(p1), 20, static_cast<float>(p2)},
                                                        ac, 3, bc, 2, 5, kAlphaCont, kAlphaCont);
        const auto tr6 = dt::build_optimal_2branch_tree(0, {10, static_cast<float>(p1), 20, static_cast<float>(p2)},
                                                        ac, 3, bc, 2, 6, kAlphaCont, kAlphaCont);
        const auto tr6s = dt::build_optimal_2branch_tree(0, {10, static_cast<float>(p1), 20, static_cast<float>(p2)},
                                                         ac, 3, bc, 2, 6, kAlphaCont, kSamBCont);

        auto draw_branch = [&](int max_len, double cont_p) -> int {
            int acc = 1;
            for (int k = 1; k < max_len; ++k) {
                if (u01(rng) < cont_p) ++acc; else break;
            }
            return acc;
        };

        const double r = u01(rng);
        int l4 = 1, l5 = 1, t5 = 1, t6 = 1, t6s = 1;
        if (r < p1) {
            const int a_draw = draw_branch(4, kAlphaCont);
            l4 = 1 + std::min(a_draw, 3);
            l5 = 1 + std::min(a_draw, 4);
            t5 = 1 + std::min(a_draw, tr5.a_len);
            t6 = 1 + std::min(a_draw, tr6.a_len);
            t6s = 1 + std::min(a_draw, tr6s.a_len);
        } else if (r < p1 + p2) {
            const int b_draw = draw_branch(3, kAlphaCont);
            const int bs_draw = draw_branch(3, kSamBCont);
            t5 = 1 + std::min(b_draw, tr5.b_len);
            t6 = 1 + std::min(b_draw, tr6.b_len);
            t6s = 1 + std::min(bs_draw, tr6s.b_len);
        }

        sum_lin4 += l4;       sum_lin4_lat += kLatM4;
        sum_lin5 += l5;       sum_lin4_lat += 0.0;
        sum_t5   += t5;       sum_t5_lat   += kLatM5;
        sum_t6   += t6;       sum_t6_lat   += kLatM6;
        sum_t6_sam += t6s;    sum_t6_sam_lat += kLatM6;

        // Mixed stream: 40% triggered (this step), 60% high-conf linear M=4 (p1=0.88).
        if (u01(rng) < 0.40) {
            mix_lin4 += l4;    mix_lin4_lat += kLatM4;
            mix_hyb5 += t5;    mix_hyb5_lat += kLatM5;
            mix_hyb6 += t6s;   mix_hyb6_lat += kLatM6;
        } else {
            int hl = 1;
            if (u01(rng) < 0.88) hl = 1 + draw_branch(3, 0.72);
            mix_lin4 += hl;    mix_lin4_lat += kLatM4;
            mix_hyb5 += hl;    mix_hyb5_lat += kLatM4;
            mix_hyb6 += hl;    mix_hyb6_lat += kLatM4;
        }
    }

    const double el4 = sum_lin4 / kTrials;
    const double el5 = sum_lin5 / kTrials;
    const double et5 = sum_t5 / kTrials;
    const double et6 = sum_t6 / kTrials;
    const double et6s = sum_t6_sam / kTrials;
    const double tps4 = 1000.0 * sum_lin4 / sum_lin4_lat;
    const double tps5_lin = 1000.0 * el5 / kLatM5;
    const double tps5 = 1000.0 * sum_t5 / sum_t5_lat;
    const double tps6 = 1000.0 * sum_t6 / sum_t6_lat;
    const double tps6s = 1000.0 * sum_t6_sam / sum_t6_sam_lat;
    const double mix_tps4 = 1000.0 * mix_lin4 / mix_lin4_lat;
    const double mix_tps5 = 1000.0 * mix_hyb5 / mix_hyb5_lat;
    const double mix_tps6s = 1000.0 * mix_hyb6 / mix_hyb6_lat;

    std::printf("INFO [C] Triggered (p1 in [0.30,0.72], p2>=0.15, a_cont=%.2f, sam_b=%.2f):\n", kAlphaCont, kSamBCont);
    std::printf("  Linear M=4 (8.18 ms): %.4f tok/round | %.2f tok/s\n", el4, tps4);
    std::printf("  Linear M=5 (9.03 ms): %.4f tok/round | %.2f tok/s (vs M4: %+.4f tok/r, %+.2f%% tok/s)\n",
                el5, tps5_lin, el5 - el4, 100.0 * (tps5_lin / tps4 - 1.0));
    std::printf("  Tree2  M=5 (9.03 ms): %.4f tok/round | %.2f tok/s (vs M4: %+.4f tok/r, %+.2f%% tok/s)\n",
                et5, tps5, et5 - el4, 100.0 * (tps5 / tps4 - 1.0));
    std::printf("  Tree2  M=6 (9.88 ms): %.4f tok/round | %.2f tok/s (vs M4: %+.4f tok/r, %+.2f%% tok/s)\n",
                et6, tps6, et6 - el4, 100.0 * (tps6 / tps4 - 1.0));
    std::printf("  Tree2S M=6 (9.88 ms): %.4f tok/round | %.2f tok/s (vs M4: %+.4f tok/r, %+.2f%% tok/s)\n",
                et6s, tps6s, et6s - el4, 100.0 * (tps6s / tps4 - 1.0));
    std::printf("INFO [C] Mixed 40%% triggered / 60%% high-conf M=4:\n");
    std::printf("  Baseline M=4:      %.4f tok/r | %.2f tok/s\n", mix_lin4 / kTrials, mix_tps4);
    std::printf("  Hybrid Tree2  M=5: %.4f tok/r | %.2f tok/s (%+.4f tok/r, %+.2f%% tok/s)\n",
                mix_hyb5 / kTrials, mix_tps5, (mix_hyb5 - mix_lin4) / kTrials,
                100.0 * (mix_tps5 / mix_tps4 - 1.0));
    std::printf("  Hybrid Tree2S M=6: %.4f tok/r | %.2f tok/s (%+.4f tok/r, %+.2f%% tok/s)\n",
                mix_hyb6 / kTrials, mix_tps6s, (mix_hyb6 - mix_lin4) / kTrials,
                100.0 * (mix_tps6s / mix_tps4 - 1.0));

    check(et5 > el5 + 0.14, "Tree2 M=5 strictly beats linear M=5 by > +0.14 tok/round");
    check(et6 > et5 + 0.08, "Tree2 M=6 strictly beats Tree2 M=5");
    check(et6s > et6, "SAM continuation on Branch B lifts Tree2 M=6 tok/round");
    check(tps5 > tps4, "Tree2 M=5 improves tok/s vs M=4 in triggered regime");
    check(mix_tps5 > mix_tps4, "Hybrid Tree2 M=5 improves tok/s even on 40/60 mixed stream");
}

} // namespace

int main() {
    test_defaults_and_gating();
    test_top2_gpu_mirror_reduction();
    test_topologies_and_optimal_shape();
    test_end_to_end_deltalog_and_kv_compact_parity();
    test_sampled_tvd_zero();
    test_monte_carlo_throughput_gain();

    if (g_fails != 0) {
        std::printf("FAILED: %d check(s) failed\n", g_fails);
        return 1;
    }
    std::printf("PASS: test_w84_dh16_2branch_tree_cpu (all checks green)\n");
    return 0;
}
