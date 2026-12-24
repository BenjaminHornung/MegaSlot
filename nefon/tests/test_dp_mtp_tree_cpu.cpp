// Standalone CPU verification suite for W9-4:
//   nefon/include/nemochonk_dp_mtp_tree.hpp
//
// Compile & run (0% GPU, ASan + UBSan):
//   HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" g++ -std=c++20 -O2 -Wall -Wextra -Werror
//     -fsanitize=address,undefined -Inefon/include nefon/tests/test_dp_mtp_tree_cpu.cpp -o /tmp/test_dp_mtp_tree_cpu
//   HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" /tmp/test_dp_mtp_tree_cpu

#include "nemochonk_dp_mtp_tree.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <vector>

using namespace hf::nemochonk::dp_tree;

namespace {

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const char* msg, int line) {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, msg);
    }
}

#define CHECK(cond) check((cond), #cond, __LINE__)

double compute_tvd(const std::vector<double>& p, const std::vector<double>& q) {
    double s = 0.0;
    for (size_t i = 0; i < p.size(); ++i) {
        s += std::fabs(p[i] - q[i]);
    }
    return 0.5 * s;
}

double rand_normal(SplitMix64& rng) {
    // Box-Muller (deterministic, stdlib-only).
    const double u1 = std::max(1e-12, rng.uniform_01());
    const double u2 = rng.uniform_01();
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2);
}

// ============================================================================
// 1. Topologies, Masks, v_regime Packing, Closed Forms & Calibrated Throughput
// ============================================================================
void test_topologies_and_masks() {
    std::printf("--- [1] Topologies, Masks, v_regime Tag, Closed Forms ---\n");

    // Exact PF-6 parents, widths, depths, ring_map.
    CHECK(kTopoChain7.num_nodes == 7 && kTopoChain7.max_depth == 6);
    CHECK(kTopoCodeTree7.num_nodes == 7 && kTopoCodeTree7.max_depth == 3);
    CHECK(kTopoCodeTree7.level_width[0] == 2 && kTopoCodeTree7.level_width[1] == 3 &&
          kTopoCodeTree7.level_width[2] == 1);
    CHECK(kTopoCodeTree7.mtp_batch[0] == 1 && kTopoCodeTree7.mtp_batch[1] == 2 &&
          kTopoCodeTree7.mtp_batch[2] == 1);

    CHECK(kTopoDeTree7.num_nodes == 7 && kTopoDeTree7.max_depth == 2);
    CHECK(kTopoDeTree7.level_width[0] == 3 && kTopoDeTree7.level_width[1] == 3);
    CHECK(kTopoDeTree7.mtp_batch[0] == 1 && kTopoDeTree7.mtp_batch[1] == 2);

    CHECK(kTopoDeTree6.num_nodes == 6 && kTopoDeTree6.max_depth == 2);
    CHECK(kTopoDeTree6.level_width[0] == 3 && kTopoDeTree6.level_width[1] == 2);

    CHECK(kTopoCodeTree9.num_nodes == 9 && kTopoCodeTree9.max_depth == 3);
    CHECK(kTopoCodeTree9.level_width[0] == 2 && kTopoCodeTree9.level_width[1] == 3 &&
          kTopoCodeTree9.level_width[2] == 3);

    // 0 B extra VRAM checks.
    CHECK(kTopoSingle1.has_zero_extra_vram());
    CHECK(kTopoChain2.has_zero_extra_vram());
    CHECK(kTopoChain7.has_zero_extra_vram());
    CHECK(kTopoCodeTree7.has_zero_extra_vram());
    CHECK(kTopoDeTree7.has_zero_extra_vram());
    CHECK(!kTopoCodeTree9.has_zero_extra_vram());
    CHECK(kSsmBytesPerSlot == 25165824ULL);
    CHECK(kConvBytesPerSlot == 6488064ULL);
    CHECK(kFp32SlotBytes == 31653888ULL);
    CHECK(kRing7Fp32Bytes == 221577216ULL);

    // v_regime bits 15..17 round-trip without clobbering any other bits.
    const uint32_t base_mask = 0xFFFC7FFFu; // all bits except 15..17 set
    for (uint8_t raw = 0; raw < 8; ++raw) {
        const auto id = static_cast<DpTreeTopoId>(raw);
        const uint32_t packed = pack_v_regime_topo(base_mask, id);
        CHECK(unpack_v_regime_topo(packed) == id);
        CHECK((packed & ~kVRegimeTopoMask) == base_mask);
        const uint32_t packed_zero = pack_v_regime_topo(0u, id);
        CHECK(unpack_v_regime_topo(packed_zero) == id);
        CHECK((packed_zero & ~kVRegimeTopoMask) == 0u);
    }
    CHECK(pack_v_regime_topo(0x123u, DpTreeTopoId::Chain7) !=
          pack_v_regime_topo(0x123u, DpTreeTopoId::DeTree7));
    CHECK(pack_v_regime_topo(0x123u, DpTreeTopoId::CodeTree7) !=
          pack_v_regime_topo(0x123u, DpTreeTopoId::DeTree7));

    // Exact zero cross-branch leakage across every topology.
    const std::array<const DpTreeTopology*, 7> all_topos = {
        &kTopoSingle1, &kTopoChain2, &kTopoChain7, &kTopoCodeTree7,
        &kTopoDeTree7, &kTopoDeTree6, &kTopoCodeTree9
    };
    for (const DpTreeTopology* topo : all_topos) {
        const int eff_past = 32;
        for (uint8_t q = 0; q < topo->num_nodes; ++q) {
            std::array<uint8_t, kMaxTreeNodes> path{};
            const uint8_t plen = topo->ancestor_path(q, path);
            CHECK(plen >= 1 && path[0] == 0 && path[plen - 1] == q);
            // Every prior KV position must be visible.
            CHECK(topo->is_tree_causal(0, eff_past, q));
            CHECK(topo->is_tree_causal(eff_past - 1, eff_past, q));
            CHECK(!topo->is_tree_causal(-1, eff_past, q));
            // Within current verify block, ONLY ancestors are visible (0 cross-branch leakage).
            for (uint8_t s = 0; s < topo->num_nodes; ++s) {
                bool on_path = false;
                for (uint8_t t = 0; t < plen; ++t) {
                    if (path[t] == s) on_path = true;
                }
                CHECK(topo->is_tree_causal(eff_past + s, eff_past, q) == on_path);
            }
            // Out-of-block positions must not be visible.
            CHECK(!topo->is_tree_causal(eff_past + topo->num_nodes, eff_past, q));
            CHECK(!topo->is_tree_causal(eff_past + 16, eff_past, q));
        }
    }

    // Closed-form E[L] polynomials verified against PF-6 Lean-4 theorems.
    SplitMix64 rng(42);
    for (int i = 0; i < 40; ++i) {
        const double a = 0.02 + 0.96 * rng.uniform_01();
        const double de7_cf = 1.0 + 3.0 * a - a * a * a;
        const double de6_cf = 1.0 + 3.0 * a - a * a;
        const double co9_cf = 1.0 + 2.0 * a + 2.0 * a * a + a * a * a - 2.0 * a * a * a * a;
        CHECK(std::fabs(kTopoDeTree7.expected_accepted_len(a) - de7_cf) < 1e-12);
        CHECK(std::fabs(kTopoDeTree6.expected_accepted_len(a) - de6_cf) < 1e-12);
        CHECK(std::fabs(kTopoCodeTree9.expected_accepted_len(a) - co9_cf) < 1e-12);
        CHECK(kTopoDeTree7.expected_accepted_len(a) > kTopoDeTree6.expected_accepted_len(a));
    }

    // Calibrated Core-v6 gains (eta = 0):
    constexpr double kAlphaDe = 0.4679;
    constexpr double kAlphaCode = 0.6552;
    const double de_gain = kTopoDeTree7.expected_throughput(kAlphaDe) /
                           kTopoChain7.expected_throughput(kAlphaDe) - 1.0;
    const double co_gain = kTopoCodeTree7.expected_throughput(kAlphaCode) /
                           kTopoChain7.expected_throughput(kAlphaCode) - 1.0;
    const double de_vs_k1 = kTopoDeTree7.expected_throughput(kAlphaDe) /
                            kTopoChain2.expected_throughput(kAlphaDe) - 1.0;
    const DpTreeTopology chain4 = make_linear_chain(4);
    const double co_vs_k3 = kTopoCodeTree7.expected_throughput(kAlphaCode) /
                            chain4.expected_throughput(kAlphaCode) - 1.0;
    std::printf("  DE   M=7 w=[3,3]   vs K=6: %+.2f%% | vs K*=1: %+.2f%%\n",
                de_gain * 100.0, de_vs_k1 * 100.0);
    std::printf("  Code M=7 w=[2,3,1] vs K=6: %+.2f%% | vs K*=3: %+.2f%%\n",
                co_gain * 100.0, co_vs_k3 * 100.0);
    CHECK(std::fabs(de_gain - 0.584) < 0.005);
    CHECK(std::fabs(co_gain - 0.261) < 0.005);
    CHECK(std::fabs(de_vs_k1 - 0.165) < 0.005);
    CHECK(std::fabs(co_vs_k3 - 0.103) < 0.005);

    // Alpha thresholds.
    CHECK(select_topo_for_alpha(0.90) == DpTreeTopoId::Chain7);
    CHECK(select_topo_for_alpha(0.78) == DpTreeTopoId::Chain7);
    CHECK(select_topo_for_alpha(0.779) == DpTreeTopoId::CodeTree7);
    CHECK(select_topo_for_alpha(0.52) == DpTreeTopoId::CodeTree7);
    CHECK(select_topo_for_alpha(0.519) == DpTreeTopoId::DeTree7);
    CHECK(select_topo_for_alpha(0.20) == DpTreeTopoId::DeTree7);
    CHECK(select_topo_for_alpha(0.199) == DpTreeTopoId::Chain2);
    CHECK(select_topo_for_alpha(0.05) == DpTreeTopoId::Single1);
    CHECK(select_topo_for_alpha(0.65, true) == DpTreeTopoId::CodeTree9);
}

// ============================================================================
// 2. Global (B, M*(B, alpha)) Pareto Switching Table & Hysteresis Policy
// ============================================================================
void test_pareto_and_policy() {
    std::printf("--- [2] Pareto Switching Table & Policy Hysteresis ---\n");

    // DE (alpha = 0.4679): B=1..8 -> 2, B>=11 -> 1.
    for (int b = 1; b <= 8; ++b) {
        CHECK(pareto_optimal_chain_m(b, 0.4679) == 2);
    }
    CHECK(pareto_optimal_chain_m(11, 0.4679) == 1);
    CHECK(pareto_optimal_chain_m(16, 0.4679) == 1);

    // Code (alpha = 0.6552): B=1 -> 4, B=2..4 -> 3, B=8..16 -> 2, B>=28 -> 1.
    CHECK(pareto_optimal_chain_m(1, 0.6552) == 4);
    for (int b = 2; b <= 4; ++b) {
        CHECK(pareto_optimal_chain_m(b, 0.6552) == 3);
    }
    for (int b = 8; b <= 16; ++b) {
        CHECK(pareto_optimal_chain_m(b, 0.6552) == 2);
    }
    CHECK(pareto_optimal_chain_m(28, 0.6552) == 1);
    CHECK(pareto_optimal_chain_m(32, 0.6552) == 1);

    // Easy (alpha = 0.90): B=1 -> 7, B=2 -> 6, B=4 -> 5, B=8 -> 4, B=16..32 -> 3.
    CHECK(pareto_optimal_chain_m(1, 0.90) == 7);
    CHECK(pareto_optimal_chain_m(2, 0.90) == 6);
    CHECK(pareto_optimal_chain_m(4, 0.90) == 5);
    CHECK(pareto_optimal_chain_m(8, 0.90) == 4);
    CHECK(pareto_optimal_chain_m(16, 0.90) == 3);
    CHECK(pareto_optimal_chain_m(32, 0.90) == 3);

    // Monotonicity: non-increasing in B, non-decreasing in alpha.
    const std::array<double, 3> alphas = {0.4679, 0.6552, 0.90};
    for (int b = 1; b < 64; ++b) {
        for (double a : alphas) {
            CHECK(pareto_optimal_chain_m(b + 1, a) <= pareto_optimal_chain_m(b, a));
        }
        CHECK(pareto_optimal_chain_m(b, alphas[0]) <= pareto_optimal_chain_m(b, alphas[1]));
        CHECK(pareto_optimal_chain_m(b, alphas[1]) <= pareto_optimal_chain_m(b, alphas[2]));
    }

    // B=1 with allow_trees=true upgrades to 0B DP trees.
    CHECK(pareto_select_topology(1, 0.4679, true).id == DpTreeTopoId::DeTree7);
    CHECK(pareto_select_topology(1, 0.6552, true).id == DpTreeTopoId::CodeTree7);
    CHECK(pareto_select_topology(1, 0.90, true).id == DpTreeTopoId::Chain7);
    CHECK(pareto_select_topology(8, 0.90, true).num_nodes == 4);

    // Policy phase shift test (Code -> DE -> Easy).
    DpMtpTreePolicy policy;
    CHECK(policy.current_topo_id() == DpTreeTopoId::CodeTree7);
    std::array<uint8_t, kMaxTreeNodes> miss_path{0};
    for (int i = 0; i < 20; ++i) {
        policy.observe_tree_step(miss_path, 1, 1);
    }
    CHECK(policy.current_topo_id() == DpTreeTopoId::DeTree7 ||
          policy.current_topo_id() == DpTreeTopoId::Chain2 ||
          policy.current_topo_id() == DpTreeTopoId::Single1);
    CHECK(unpack_v_regime_topo(policy.v_regime_with_topo(0x0041u)) == policy.current_topo_id());
    CHECK(policy.switch_count() >= 1);
}

// ============================================================================
// 3. CommitSlotPlan & In-Place KV Compaction + Rollback
// ============================================================================
void test_commit_slot_plans() {
    std::printf("--- [3] CommitSlotPlan, KV Compaction & Rollback ---\n");

    const std::array<const DpTreeTopology*, 5> topos = {
        &kTopoChain7, &kTopoCodeTree7, &kTopoDeTree7, &kTopoDeTree6, &kTopoCodeTree9
    };
    for (const DpTreeTopology* topo : topos) {
        for (uint8_t old_slot = 0; old_slot < kGdpRingSlots; ++old_slot) {
            for (uint8_t leaf = 0; leaf < topo->num_nodes; ++leaf) {
                const CommitSlotPlan plan = build_commit_plan(*topo, old_slot, leaf);
                CHECK(plan.committed_len == topo->depth[leaf] + 1);
                CHECK(plan.commit_node == leaf);
                CHECK(plan.num_kv_compact_pairs == plan.committed_len - 1);
                for (uint8_t i = 0; i < plan.num_kv_compact_pairs; ++i) {
                    const auto& pair = plan.kv_compact_pairs[i];
                    CHECK(pair.dst_offset == i + 1);
                    CHECK(pair.src_offset >= pair.dst_offset); // clobber-free forward copy!
                    CHECK(pair.src_offset < topo->num_nodes);
                }
                if (topo->ring_map[leaf] >= 0) {
                    CHECK(!plan.needs_replay);
                    CHECK(plan.commit_ring_slot ==
                          static_cast<int8_t>((old_slot + topo->ring_map[leaf]) % kGdpRingSlots));
                } else {
                    CHECK(plan.needs_replay);
                    CHECK(plan.commit_ring_slot == -1);
                    CHECK(plan.replay_parent_ring_slot < kGdpRingSlots);
                }
                // Rollback at every consumed index along path.
                for (uint8_t c = 0; c < plan.committed_len; ++c) {
                    const int8_t rb = rollback_ring_slot(*topo, plan, old_slot, c);
                    const uint8_t rb_node = plan.path[c];
                    if (topo->ring_map[rb_node] >= 0) {
                        CHECK(rb == static_cast<int8_t>(
                                        (old_slot + topo->ring_map[rb_node]) % kGdpRingSlots));
                    } else {
                        CHECK(rb == -1);
                    }
                }
            }
        }
    }
}

// ============================================================================
// 4. Unbiased Tree-MLE Estimator (|alpha_hat - alpha| < 0.01)
// ============================================================================
void test_unbiased_tree_mle() {
    std::printf("--- [4] Unbiased Tree-MLE alpha Estimator ---\n");

    SplitMix64 rng(20261224ULL);
    const int n_steps = 100000;

    auto simulate_tree = [&](const DpTreeTopology& topo, double true_alpha, const char* label) {
        UnbiasedTreeMleEstimator est(0.20, 0.50);
        double naive_succ = 0.0;
        double naive_trials = 0.0;

        for (int step = 0; step < n_steps; ++step) {
            std::array<uint8_t, kMaxTreeNodes> path{};
            uint8_t plen = 0;
            uint8_t cur = 0;
            path[plen++] = cur;

            while (topo.num_children[cur] > 0) {
                const uint8_t fc = topo.first_child[cur];
                const uint8_t w = topo.num_children[cur];
                int hit_rank = -1;
                for (uint8_t j = 0; j < w; ++j) {
                    if (rng.uniform_01() < true_alpha) {
                        hit_rank = static_cast<int>(j);
                        break;
                    }
                }
                if (hit_rank >= 0) {
                    cur = static_cast<uint8_t>(fc + hit_rank);
                    path[plen++] = cur;
                } else {
                    break;
                }
            }
            est.observe_tree_step(topo, path, plen);
            naive_succ += static_cast<double>(plen - 1);
            naive_trials += static_cast<double>(topo.max_depth);
        }

        const double alpha_hat = est.alpha_mle();
        const double err = alpha_hat - true_alpha;
        const double naive_hat = naive_succ / naive_trials;
        std::printf("  %s (true=%.4f): Tree-MLE=%.4f (err=%+.4f) | naive=%.4f (err=%+.4f)\n",
                    label, true_alpha, alpha_hat, err, naive_hat, naive_hat - true_alpha);
        CHECK(std::fabs(err) < 0.01);
        CHECK(std::fabs(err) < std::fabs(naive_hat - true_alpha));
    };

    simulate_tree(kTopoDeTree7, 0.4679, "DE   DeTree7 w=[3,3]  ");
    simulate_tree(kTopoCodeTree7, 0.6552, "Code CodeTree7 w=[2,3,1]");
}

// ============================================================================
// 5. Lossless Multi-Branch SpecInfer Tree Rejection Sampler (N = 200,000)
// ============================================================================
void test_specinfer_tvd() {
    std::printf("--- [5] SpecInfer Lossless Tree Rejection Sampling (N=200K) ---\n");

    SplitMix64 rng(99112233ULL);
    constexpr int N = 200000;

    // 5a. Analytic TVD = 0 proof check (V=8, w=3).
    {
        constexpr size_t V = 8;
        const std::array<double, V> p = {0.34, 0.21, 0.16, 0.10, 0.08, 0.05, 0.04, 0.02};
        const std::array<double, V> q0 = {0.20, 0.30, 0.10, 0.15, 0.05, 0.10, 0.05, 0.05};
        const std::array<double, V> q1 = {0.25, 0.15, 0.25, 0.05, 0.15, 0.05, 0.05, 0.05};
        const std::array<double, V> q2 = {0.10, 0.10, 0.30, 0.20, 0.10, 0.10, 0.05, 0.05};
        const std::array<const double*, 3> qs = {q0.data(), q1.data(), q2.data()};

        std::array<double, V> marg{}, res{}, pt{};
        specinfer_analytic_marginal(p.data(), qs.data(), 3, V, marg.data(), res.data(), pt.data());
        const double tvd_analytic = compute_tvd(
            std::vector<double>(p.begin(), p.end()),
            std::vector<double>(marg.begin(), marg.end()));
        std::printf("  Analytic SpecInfer w=3 V=8 TVD        = %.3e\n", tvd_analytic);
        CHECK(tvd_analytic < 1e-14);

        // MC single-node w=3, V=8, N=200K.
        std::vector<double> cnt(V, 0.0);
        for (int i = 0; i < N; ++i) {
            const NodeSampleResult r = specinfer_sample_node(
                p.data(), qs.data(), 3, V, res.data(), pt.data(), rng);
            cnt[r.token] += 1.0;
        }
        for (double& c : cnt) c /= static_cast<double>(N);
        const double tvd_mc = compute_tvd(cnt, std::vector<double>(p.begin(), p.end()));
        std::printf("  MC SpecInfer w=3 V=8 (200K) TVD       = %.5f\n", tvd_mc);
        CHECK(tvd_mc < 0.004);

        // MC deterministic top-3 candidates, V=8, N=200K.
        const std::array<uint32_t, 3> cands = {0u, 1u, 2u};
        std::vector<double> cnt_det(V, 0.0);
        int det_acc = 0;
        for (int i = 0; i < N; ++i) {
            const NodeSampleResult r = det_topk_sample_node(
                p.data(), cands.data(), 3, V, res.data(), rng);
            cnt_det[r.token] += 1.0;
            if (!r.from_residual) ++det_acc;
        }
        for (double& c : cnt_det) c /= static_cast<double>(N);
        const double tvd_det = compute_tvd(cnt_det, std::vector<double>(p.begin(), p.end()));
        const double exp_acc = p[0] + p[1] + p[2];
        std::printf("  MC Det top-3 V=8 (200K) TVD           = %.5f (acc=%.4f vs %.4f)\n",
                    tvd_det, static_cast<double>(det_acc) / N, exp_acc);
        CHECK(tvd_det < 0.004);
        CHECK(std::fabs(static_cast<double>(det_acc) / N - exp_acc) < 0.005);
    }

    // 5b. Full 2-level joint tree DeTree7 w=[3,3] (V=4 => 16 joint outcomes, N=200K).
    {
        constexpr size_t V = 4;
        const std::array<double, V> p1 = {0.46, 0.24, 0.18, 0.12};
        const std::array<std::array<double, V>, V> p2 = {{
            {0.45, 0.25, 0.20, 0.10},
            {0.20, 0.48, 0.17, 0.15},
            {0.15, 0.25, 0.40, 0.20},
            {0.30, 0.20, 0.20, 0.30},
        }};
        const std::array<double, V> q_d1 = {0.30, 0.30, 0.25, 0.15};
        const std::array<double, V> q_d2 = {0.25, 0.25, 0.25, 0.25};
        const std::array<const double*, 3> qs_3 = {q_d1.data(), q_d1.data(), q_d1.data()};
        const std::array<const double*, 2> qs_2 = {q_d2.data(), q_d2.data()};
        const std::array<const double*, 1> qs_1 = {q_d2.data()};

        std::vector<double> joint_true(V * V, 0.0);
        for (size_t a = 0; a < V; ++a) {
            for (size_t b = 0; b < V; ++b) {
                joint_true[a * V + b] = p1[a] * p2[a][b];
            }
        }
        std::vector<double> joint_cnt(V * V, 0.0);
        std::array<double, V> res{}, pt{};
        for (int i = 0; i < N; ++i) {
            // Root node 0 has 3 children (nodes 1, 2, 3).
            const NodeSampleResult r1 = specinfer_sample_node(
                p1.data(), qs_3.data(), kTopoDeTree7.num_children[0], V, res.data(), pt.data(), rng);
            const uint32_t t1 = r1.token;
            uint32_t t2 = 0;
            if (!r1.from_residual) {
                const uint8_t child_node = static_cast<uint8_t>(
                    kTopoDeTree7.first_child[0] + r1.accepted_branch);
                const uint8_t w2 = kTopoDeTree7.num_children[child_node];
                if (w2 == 2) {
                    t2 = specinfer_sample_node(p2[t1].data(), qs_2.data(), 2, V, res.data(), pt.data(), rng).token;
                } else if (w2 == 1) {
                    t2 = specinfer_sample_node(p2[t1].data(), qs_1.data(), 1, V, res.data(), pt.data(), rng).token;
                } else {
                    t2 = specinfer_sample_node(p2[t1].data(), nullptr, 0, V, res.data(), pt.data(), rng).token;
                }
            } else {
                t2 = specinfer_sample_node(p2[t1].data(), nullptr, 0, V, res.data(), pt.data(), rng).token;
            }
            joint_cnt[t1 * V + t2] += 1.0;
        }
        for (double& c : joint_cnt) c /= static_cast<double>(N);
        const double tvd_de = compute_tvd(joint_cnt, joint_true);
        std::printf("  MC Joint w=[3,3] (16 states, 200K) TVD= %.5f\n", tvd_de);
        CHECK(tvd_de < 0.004);
    }

    // 5c. Full 3-level joint tree CodeTree7 w=[2,3,1] (V=3 => 27 joint outcomes).
    //     Verify exact analytic 27-state TVD = 0 AND MC TVD < 0.004 at N=1,000,000
    //     (at N=200K, even exact IID 27-bin multinomial sampling has E[TVD] ~ 0.0042).
    {
        constexpr size_t V = 3;
        constexpr int N_JOINT3 = 1000000;
        const std::array<double, V> p1 = {0.50, 0.30, 0.20};
        const std::array<std::array<double, V>, V> p2 = {{
            {0.55, 0.30, 0.15},
            {0.25, 0.50, 0.25},
            {0.20, 0.30, 0.50},
        }};
        const std::array<std::array<double, V>, V> p3 = {{
            {0.40, 0.40, 0.20},
            {0.30, 0.45, 0.25},
            {0.25, 0.25, 0.50},
        }};
        const std::array<double, V> q_a = {0.40, 0.35, 0.25};
        const std::array<double, V> q_b = {0.30, 0.40, 0.30};
        const std::array<const double*, 2> qs_2 = {q_a.data(), q_b.data()};
        const std::array<const double*, 1> qs_1 = {q_a.data()};

        std::vector<double> joint_true(V * V * V, 0.0);
        for (size_t a = 0; a < V; ++a) {
            for (size_t b = 0; b < V; ++b) {
                for (size_t c = 0; c < V; ++c) {
                    joint_true[(a * V + b) * V + c] = p1[a] * p2[a][b] * p3[b][c];
                }
            }
        }
        // Analytic 3-level joint marginal TVD (exact 0).
        std::array<double, V> m1{}, res{}, pt{};
        specinfer_analytic_marginal(p1.data(), qs_2.data(), 2, V, m1.data(), res.data(), pt.data());
        std::vector<double> joint_analytic(V * V * V, 0.0);
        for (size_t a = 0; a < V; ++a) {
            std::array<double, V> m2{};
            specinfer_analytic_marginal(p2[a].data(), qs_2.data(), 2, V, m2.data(), res.data(), pt.data());
            for (size_t b = 0; b < V; ++b) {
                std::array<double, V> m3{};
                specinfer_analytic_marginal(p3[b].data(), qs_1.data(), 1, V, m3.data(), res.data(), pt.data());
                for (size_t c = 0; c < V; ++c) {
                    joint_analytic[(a * V + b) * V + c] = m1[a] * m2[b] * m3[c];
                }
            }
        }
        const double tvd_co_analytic = compute_tvd(joint_analytic, joint_true);
        std::printf("  Analytic Joint w=[2,3,1] (27 st) TVD  = %.3e\n", tvd_co_analytic);
        CHECK(tvd_co_analytic < 1e-14);

        std::vector<double> joint_cnt(V * V * V, 0.0);
        for (int i = 0; i < N_JOINT3; ++i) {
            const NodeSampleResult r1 = specinfer_sample_node(
                p1.data(), qs_2.data(), kTopoCodeTree7.num_children[0], V, res.data(), pt.data(), rng);
            const uint32_t t1 = r1.token;
            uint32_t t2 = 0, t3 = 0;
            if (!r1.from_residual) {
                const uint8_t n1 = static_cast<uint8_t>(
                    kTopoCodeTree7.first_child[0] + r1.accepted_branch);
                const uint8_t w2 = kTopoCodeTree7.num_children[n1];
                const NodeSampleResult r2 = specinfer_sample_node(
                    p2[t1].data(), (w2 == 2 ? qs_2.data() : qs_1.data()), w2, V, res.data(), pt.data(), rng);
                t2 = r2.token;
                if (!r2.from_residual) {
                    const uint8_t n2 = static_cast<uint8_t>(
                        kTopoCodeTree7.first_child[n1] + r2.accepted_branch);
                    const uint8_t w3 = kTopoCodeTree7.num_children[n2];
                    t3 = specinfer_sample_node(
                        p3[t2].data(), (w3 > 0 ? qs_1.data() : nullptr), w3, V, res.data(), pt.data(), rng).token;
                } else {
                    t3 = specinfer_sample_node(p3[t2].data(), nullptr, 0, V, res.data(), pt.data(), rng).token;
                }
            } else {
                t2 = specinfer_sample_node(p2[t1].data(), nullptr, 0, V, res.data(), pt.data(), rng).token;
                t3 = specinfer_sample_node(p3[t2].data(), nullptr, 0, V, res.data(), pt.data(), rng).token;
            }
            joint_cnt[(t1 * V + t2) * V + t3] += 1.0;
        }
        for (double& c : joint_cnt) c /= static_cast<double>(N_JOINT3);
        const double tvd_co = compute_tvd(joint_cnt, joint_true);
        std::printf("  MC Joint w=[2,3,1] (27 st, 1M) TVD    = %.5f\n", tvd_co);
        CHECK(tvd_co < 0.004);
    }

    // 5d. Counterexample: omitting 1/Z_k normalization produces large bias (TVD > 0.03).
    {
        const std::array<double, 2> p = {0.60, 0.40};
        const std::array<double, 2> q = {0.50, 0.50};
        int c0 = 0;
        constexpr int M = 20000;
        for (int i = 0; i < M; ++i) {
            std::array<double, 2> r = p;
            int out = -1;
            for (int k = 0; k < 2; ++k) {
                const uint32_t t = (rng.uniform_01() < q[0]) ? 0u : 1u;
                const double acc = std::min(1.0, r[t] / q[t]);
                if (rng.uniform_01() < acc) {
                    out = static_cast<int>(t);
                    break;
                }
                r[0] = std::max(0.0, r[0] - q[0]);
                r[1] = std::max(0.0, r[1] - q[1]);
            }
            if (out < 0) {
                const double rs = r[0] + r[1];
                const double p0 = (rs > 0.0) ? (r[0] / rs) : p[0];
                out = (rng.uniform_01() < p0) ? 0 : 1;
            }
            if (out == 0) ++c0;
        }
        const double tvd_bad = std::fabs(static_cast<double>(c0) / M - p[0]);
        std::printf("  Counterexample (unnorm w/o 1/Z) TVD   = %.5f (> 0.03)\n", tvd_bad);
        CHECK(tvd_bad > 0.03);
    }
}

// ============================================================================
// 6. Compact Rank-r GDP-H3 WY State-Delta (VRAM Budget & FP64 < 1e-13)
// ============================================================================
void test_gdp_wy_rank_r_delta() {
    std::printf("--- [6] GdpWyRankRDelta Budget & FP64 Exactness ---\n");

    using FullWy = GdpWyRankRDelta<kNumGdpHeads, 4, kHeadDv, kHeadDk, kHouseholderPerStep>;
    constexpr double kMiB = 1024.0 * 1024.0;
    const size_t full_bytes = kSsmBytesPerSlot; // 24.0 MiB
    const size_t b_fp8 = FullWy::total_model_bytes(1, 1, 4);   // 3r=12 @ 1B + gamma fp32
    const size_t b_fp16 = FullWy::total_model_bytes(2, 2, 4);  // 3r=12 @ 2B + gamma fp32
    const size_t b_fp32 = FullWy::total_model_bytes(4, 4, 4);  // 3r=12 @ 4B + gamma fp32
    const size_t b_k4_mix = wy_delta_bytes(kNumGdpLayers, kNumGdpHeads, kHeadDv, kHeadDk, 4, 4, 2, 4);

    std::printf("  Full FP32 SSM state (32L x 24H)       = %zu B (%.4f MiB)\n", full_bytes, full_bytes / kMiB);
    std::printf("  r=4 (3r=12) FP8/I8 + f32 gamma        = %zu B (%.4f MiB, %.2fx, B=8: %.2f MiB < 96)\n",
                b_fp8, b_fp8 / kMiB, FullWy::compression_vs_fp32_state(1, 1, 4),
                wy_sibling_read_bytes(full_bytes, 8, b_fp8) / kMiB);
    std::printf("  r=4 (3r=12) FP16   + f32 gamma        = %zu B (%.4f MiB, %.2fx, B=8: %.2f MiB < 96)\n",
                b_fp16, b_fp16 / kMiB, FullWy::compression_vs_fp32_state(2, 2, 4),
                wy_sibling_read_bytes(full_bytes, 8, b_fp16) / kMiB);
    std::printf("  r=4 (3r=12) FP32   + f32 gamma        = %zu B (%.4f MiB, %.2fx, B=8: %.2f MiB < 96)\n",
                b_fp32, b_fp32 / kMiB, FullWy::compression_vs_fp32_state(4, 4, 4),
                wy_sibling_read_bytes(full_bytes, 8, b_fp32) / kMiB);
    std::printf("  r=4 (k=4)   U:FP32, W:FP16 + gamma    = %zu B (%.4f MiB, %.2fx, B=8: %.2f MiB < 96)\n",
                b_k4_mix, b_k4_mix / kMiB, static_cast<double>(full_bytes) / b_k4_mix,
                wy_sibling_read_bytes(full_bytes, 8, b_k4_mix) / kMiB);

    CHECK(full_bytes == 25165824ULL);
    CHECK(b_fp8 == 1772544ULL);
    CHECK(b_fp16 == 3542016ULL);
    CHECK(b_fp32 == 7080960ULL);
    CHECK(b_k4_mix == 1575936ULL);
    CHECK(FullWy::fits_mall_for_batch(8, 1, 1, 4));
    CHECK(FullWy::fits_mall_for_batch(8, 2, 2, 4));
    CHECK(FullWy::fits_mall_for_batch(8, 4, 4, 4));

    // Exact FP64 parity: 4-step x 3-Householder = rank-12 delta across 4 heads vs full recurrence.
    constexpr size_t kTestHeads = 4;
    constexpr size_t kSteps = 4;
    using TestWy = GdpWyRankRDelta<kTestHeads, kSteps, kHeadDv, kHeadDk, kHouseholderPerStep>;
    auto wy = std::make_unique<TestWy>();
    wy->reset();

    const size_t head_elems = kHeadDv * kHeadDk;
    std::vector<double> s0(kTestHeads * head_elems, 0.0);
    std::vector<double> s_ref(kTestHeads * head_elems, 0.0);
    std::vector<double> s_wy(kTestHeads * head_elems, 0.0);

    SplitMix64 rng(777888999ULL);
    for (double& x : s0) x = 0.25 * rand_normal(rng);
    s_ref = s0;

    double max_state_err = 0.0;
    double max_out_err = 0.0;
    for (size_t h = 0; h < kTestHeads; ++h) {
        double* sh_ref = s_ref.data() + h * head_elems;
        const double* sh_0 = s0.data() + h * head_elems;

        for (size_t step = 0; step < kSteps; ++step) {
            const double decay_g = 0.70 + 0.28 * rng.uniform_01();
            // Reference decay
            for (size_t idx = 0; idx < head_elems; ++idx) sh_ref[idx] *= decay_g;
            // WY decay
            wy->heads[h].apply_decay(decay_g);

            for (size_t u = 0; u < kHouseholderPerStep; ++u) {
                std::array<double, kHeadDk> k{};
                std::array<double, kHeadDv> v{};
                double k2 = 0.0;
                for (double& kj : k) { kj = rand_normal(rng); k2 += kj * kj; }
                const double inv_k = 1.0 / std::sqrt(k2 + 1e-12);
                for (double& kj : k) kj *= inv_k;
                for (double& vi : v) vi = rand_normal(rng);
                const double beta = 0.05 + 0.90 * rng.uniform_01();

                // Reference sequential update: S <- S + beta * (v - S * k) * k^T
                for (size_t i = 0; i < kHeadDv; ++i) {
                    double pred = 0.0;
                    for (size_t j = 0; j < kHeadDk; ++j) {
                        pred += sh_ref[i * kHeadDk + j] * k[j];
                    }
                    const double delta = beta * (v[i] - pred);
                    for (size_t j = 0; j < kHeadDk; ++j) {
                        sh_ref[i * kHeadDk + j] += delta * k[j];
                    }
                }
                // WY rank-1 update against immutable S_0
                CHECK(wy->heads[h].append_rank1_from_anchor(sh_0, k.data(), v.data(), beta));
            }
        }
        // Capacity guard: 13th rank-1 update must fail cleanly.
        std::array<double, kHeadDk> dummy_k{};
        std::array<double, kHeadDv> dummy_v{};
        CHECK(!wy->heads[h].append_rank1_from_anchor(sh_0, dummy_k.data(), dummy_v.data(), 0.5));
        CHECK(wy->heads[h].rank == kSteps * kHouseholderPerStep);

        // Verify query matvec without materializing S_out.
        std::array<double, kHeadDk> q{};
        std::array<double, kHeadDv> o_ref{}, o_wy{};
        for (double& qj : q) qj = rand_normal(rng) / std::sqrt(static_cast<double>(kHeadDk));
        wy->heads[h].matvec_query(sh_0, q.data(), o_wy.data());
        for (size_t i = 0; i < kHeadDv; ++i) {
            double acc = 0.0;
            for (size_t j = 0; j < kHeadDk; ++j) acc += sh_ref[i * kHeadDk + j] * q[j];
            o_ref[i] = acc;
            max_out_err = std::max(max_out_err, std::fabs(o_wy[i] - o_ref[i]));
        }
    }

    wy->apply_all(s0.data(), s_wy.data());
    for (size_t idx = 0; idx < s_ref.size(); ++idx) {
        max_state_err = std::max(max_state_err, std::fabs(s_wy[idx] - s_ref[idx]));
    }
    std::printf("  FP64 max |S_wy - S_ref|               = %.3e (< 1e-13)\n", max_state_err);
    std::printf("  FP64 max |O_wy - O_ref|               = %.3e (< 1e-13)\n", max_out_err);
    CHECK(max_state_err < 1e-13);
    CHECK(max_out_err < 1e-13);
}

// ============================================================================
// 7. O(1) Streaming Online Loop e-Process (Ville Anytime-Valid Bound)
// ============================================================================
void test_online_loop_e_process() {
    std::printf("--- [7] OnlineLoopEProcess (Ville Anytime-Valid Bound) ---\n");

    auto ep = std::make_unique<OnlineLoopEProcess>();
    CHECK(OnlineLoopEProcess::kTableSlots == 16384);
    CHECK(OnlineLoopEProcess::table_bytes() == 16384ULL * sizeof(OnlineLoopEProcess::Slot));
    CHECK(ep->alpha() <= 0.01);

    // 7a. Synthetic loop "818181" (alternating tokens 8, 1).
    ep->reset();
    for (int t = 0; t < 150; ++t) {
        if (ep->observe_token((t % 2 == 0) ? 8u : 1u)) break;
    }
    std::printf("  Loop '818181' (alt 8,1) detected at   = %llu tokens (< 150)\n",
                static_cast<unsigned long long>(ep->detection_step()));
    CHECK(ep->is_loop_detected() && ep->detection_step() < 150);

    // 7b. Synthetic single repeated token 818181.
    ep->reset();
    for (int t = 0; t < 150; ++t) {
        if (ep->observe_token(818181u)) break;
    }
    std::printf("  Loop [818181]* detected at            = %llu tokens (< 150)\n",
                static_cast<unsigned long long>(ep->detection_step()));
    CHECK(ep->is_loop_detected() && ep->detection_step() < 150);

    // 7c. Synthetic counting loop 14..60 (period 47).
    ep->reset();
    for (int t = 0; t < 150; ++t) {
        const uint32_t tok = 14u + static_cast<uint32_t>(t % 47);
        if (ep->observe_token(tok)) break;
    }
    std::printf("  Loop 14..60 (period 47) detected at   = %llu tokens (< 150)\n",
                static_cast<unsigned long long>(ep->detection_step()));
    CHECK(ep->is_loop_detected() && ep->detection_step() < 150);

    // 7d. Synthetic repeated phrase (16 distinct tokens repeating).
    ep->reset();
    const std::array<uint32_t, 16> phrase = {
        101, 202, 303, 404, 505, 606, 707, 808,
        909, 1010, 1111, 1212, 1313, 1414, 1515, 1616
    };
    for (int t = 0; t < 150; ++t) {
        if (ep->observe_token(phrase[static_cast<size_t>(t) % phrase.size()])) break;
    }
    std::printf("  Repeated 16-tok phrase detected at    = %llu tokens (< 150)\n",
                static_cast<unsigned long long>(ep->detection_step()));
    CHECK(ep->is_loop_detected() && ep->detection_step() < 150);

    // 7e. Delayed loop after 500 healthy high-entropy tokens.
    SplitMix64 rng(55667788ULL);
    ep->reset();
    for (int t = 0; t < 500; ++t) {
        ep->observe_token(static_cast<uint32_t>(10000u + (rng.next_u64() % 50000u)));
    }
    CHECK(!ep->is_loop_detected());
    int delay_toks = 0;
    for (int t = 0; t < 150; ++t) {
        ++delay_toks;
        if (ep->observe_token(phrase[static_cast<size_t>(t) % phrase.size()])) break;
    }
    std::printf("  Delayed phrase after 500 healthy toks = +%d tokens (< 150)\n", delay_toks);
    CHECK(ep->is_loop_detected() && delay_toks < 150);

    // 7f. False-alarm rate on 1,000 healthy high-entropy streams (500 tokens each, V=4096).
    int fa_entropy = 0;
    constexpr int kTrials = 1000;
    for (int s = 0; s < kTrials; ++s) {
        ep->reset();
        for (int t = 0; t < 500; ++t) {
            if (ep->observe_token(static_cast<uint32_t>(rng.next_u64() % 4096u))) {
                ++fa_entropy;
                break;
            }
        }
    }
    const double far_entropy = static_cast<double>(fa_entropy) / kTrials;
    std::printf("  Healthy high-entropy FAR (1000x500)   = %.2f%% (<= 1.00%%)\n",
                far_entropy * 100.0);
    CHECK(far_entropy <= 0.01);

    // 7g. Worst-case Ville null-boundary test: 10,000 i.i.d. Bernoulli(p0=0.05) streams x 500 steps.
    constexpr int kNullTrials = 10000;
    int fa_null = 0;
    for (int s = 0; s < kNullTrials; ++s) {
        ep->reset();
        for (int t = 0; t < 500; ++t) {
            const bool hit = (rng.uniform_01() < 0.05);
            if (ep->observe_indicator(hit)) {
                ++fa_null;
                break;
            }
        }
    }
    const double far_null = static_cast<double>(fa_null) / kNullTrials;
    std::printf("  Ville null boundary p=0.05 FAR (10K)  = %.2f%% (alpha=1.00%%)\n",
                far_null * 100.0);
    CHECK(far_null <= 0.01);
}

} // namespace

int main() {
    std::printf("================================================================\n");
    std::printf("W9-4 DP-MTP Tree + Rank-r WY Delta + Online Loop e-Process Suite\n");
    std::printf("================================================================\n");

    test_topologies_and_masks();
    test_pareto_and_policy();
    test_commit_slot_plans();
    test_unbiased_tree_mle();
    test_specinfer_tvd();
    test_gdp_wy_rank_r_delta();
    test_online_loop_e_process();

    std::printf("================================================================\n");
    std::printf("RESULT: %d passed, %d failed\n", g_passed, g_failed);
    std::printf("================================================================\n");
    return (g_failed == 0) ? 0 : 1;
}
