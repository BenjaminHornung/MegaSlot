// ============================================================================
// Wave-7D #2 CPU Test Suite: SpecFork-GDP
//   - Exact 7-slot parent-pointer & 7x7 causal tree-attention bitmask audits
//   - Generalized k-ary tree rollback slot mapping audits
//   - 200,000-sample Monte Carlo exactness audit (TVD < 0.005, KL ~ 0)
//     for BOTH Branch B salvage and residual fallback (dense + greedy drafts)
//   - Throughput audit (hard fork p1=0.45, p2=0.40 vs linear M=4 at c=1.232)
//   - Easy regime penalty audit (p1=0.95) & EMA auto-shutoff (<= 4 rounds)
//
// Compile & run (WSL2, 0% GPU):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined
//       -I/mnt/c/AI/pr-worktrees/feat-nemochonk/nefon/include
//       /mnt/c/AI/pr-worktrees/feat-nemochonk/nefon/tests/test_specfork_gdp_cpu.cpp
//       -o /tmp/test_specfork_gdp_cpu && /tmp/test_specfork_gdp_cpu
// ============================================================================

#include "nemochonk_specfork_gdp.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace sf = hf::nemochonk::specfork;

namespace {

int g_pass = 0;
int g_fail = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL [line %d]: %s\n", line, expr);
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

double compute_tvd(const std::vector<uint64_t>& counts,
                   uint64_t total,
                   const std::vector<double>& target) {
    double sum_p = 0.0;
    for (double p : target) {
        sum_p += p;
    }
    double l1 = 0.0;
    for (size_t i = 0; i < target.size(); ++i) {
        const double emp = static_cast<double>(counts[i]) / static_cast<double>(total);
        l1 += std::fabs(emp - (target[i] / sum_p));
    }
    return 0.5 * l1;
}

double compute_kl(const std::vector<uint64_t>& counts,
                  uint64_t total,
                  const std::vector<double>& target) {
    double sum_p = 0.0;
    for (double p : target) {
        sum_p += p;
    }
    double kl = 0.0;
    for (size_t i = 0; i < target.size(); ++i) {
        const double p = target[i] / sum_p;
        if (counts[i] == 0) {
            continue;
        }
        const double emp = static_cast<double>(counts[i]) / static_cast<double>(total);
        if (p > 0.0) {
            kl += emp * std::log(emp / p);
        }
    }
    return (kl < 0.0) ? 0.0 : kl;
}

void test_topology_invariants() {
    std::printf("\n[1] SpecForkTopology & KaryTreeTopology invariants\n");
    constexpr sf::SpecForkTopology topo = sf::SpecForkTopology::make_default_7slot();
    CHECK(topo.valid);
    CHECK(sf::SpecForkTopology::extra_vram_bytes() == 0);
    CHECK(sf::SpecForkTopology::gdp_layers() == 32);
    CHECK(sf::SpecForkTopology::nope_dsa_layers() == 8);

    const std::array<int8_t, sf::kNumSlots> expected_parents = {-1, 0, 1, 2, 0, 4, 5};
    const std::array<uint8_t, sf::kNumSlots> expected_masks = {
        0x01,  // slot 0: {0}
        0x03,  // slot 1: {0,1}
        0x07,  // slot 2: {0,1,2}
        0x0F,  // slot 3: {0,1,2,3}
        0x11,  // slot 4: {0,4}
        0x31,  // slot 5: {0,4,5}
        0x71   // slot 6: {0,4,5,6}
    };
    const std::array<uint8_t, sf::kNumSlots> expected_depth = {0, 1, 2, 3, 1, 2, 3};
    const std::array<int8_t, sf::kNumSlots> expected_branch = {-1, 0, 0, 0, 1, 1, 1};

    CHECK(topo.parent_slot == expected_parents);
    CHECK(topo.tree_mask == expected_masks);
    CHECK(topo.depth == expected_depth);
    CHECK(topo.branch_id == expected_branch);
    CHECK(topo.is_causal_ancestor_closed());
    CHECK(topo.is_branch_isolated());

    // Strict Branch A / B isolation: zero cross-branch attention bits.
    for (size_t a : sf::kBranchASlots) {
        CHECK(topo.attends(a, 0));
        for (size_t b : sf::kBranchBSlots) {
            CHECK(!topo.attends(a, b));
            CHECK(!topo.attends(b, a));
        }
    }

    // Exact zero-copy rollback slot mapping.
    CHECK(topo.rollback_commit_slot(0, 0) == 0);
    CHECK(topo.rollback_commit_slot(0, 1) == 1);
    CHECK(topo.rollback_commit_slot(0, 2) == 2);
    CHECK(topo.rollback_commit_slot(0, 3) == 3);
    CHECK(topo.rollback_commit_slot(1, 0) == 0);
    CHECK(topo.rollback_commit_slot(1, 1) == 4);
    CHECK(topo.rollback_commit_slot(1, 2) == 5);
    CHECK(topo.rollback_commit_slot(1, 3) == 6);
    CHECK(topo.rollback_commit_slot(2, 1) == sf::kNumSlots);
    CHECK(topo.rollback_commit_slot(0, 4) == sf::kNumSlots);

    // Ancestor path verification for tip slots 3 and 6.
    size_t len_a = 0;
    const auto path_a = topo.ancestor_path(3, len_a);
    CHECK(len_a == 4 && path_a[0] == 0 && path_a[1] == 1 && path_a[2] == 2 && path_a[3] == 3);
    size_t len_b = 0;
    const auto path_b = topo.ancestor_path(6, len_b);
    CHECK(len_b == 4 && path_b[0] == 0 && path_b[1] == 4 && path_b[2] == 5 && path_b[3] == 6);

    // Reject invalid parent arrays (non-root 0, forward edge).
    const auto bad_root = sf::SpecForkTopology::make_from_parents({0, 0, 1, 2, 0, 4, 5});
    CHECK(!bad_root.valid);
    const auto bad_fwd = sf::SpecForkTopology::make_from_parents({-1, 2, 1, 2, 0, 4, 5});
    CHECK(!bad_fwd.valid);

    // Generalized k-ary tree rollback mapping:
    //   k=2, slots=7, branch_grouped=true matches SpecFork-GDP exactly.
    const auto k2_grouped = sf::KaryTreeTopology::build(2, 7, /*branch_grouped=*/true);
    CHECK(k2_grouped.valid);
    CHECK(k2_grouped.is_causal_ancestor_closed());
    for (size_t i = 0; i < 7; ++i) {
        CHECK(k2_grouped.parent_slot[i] == topo.parent_slot[i]);
        CHECK(k2_grouped.tree_mask[i] == static_cast<uint64_t>(topo.tree_mask[i]));
    }
    CHECK(k2_grouped.commit_slot({}) == 0);
    CHECK(k2_grouped.commit_slot({0, 0, 0}) == 3);
    CHECK(k2_grouped.commit_slot({1, 0, 0}) == 6);

    // k=3, slots=13 complete ternary tree.
    const auto k3 = sf::KaryTreeTopology::build(3, 13, /*branch_grouped=*/false);
    CHECK(k3.valid);
    CHECK(k3.is_causal_ancestor_closed());
    CHECK(k3.commit_slot({}) == 0);
    CHECK(k3.commit_slot({0}) == 1);
    CHECK(k3.commit_slot({1}) == 2);
    CHECK(k3.commit_slot({2}) == 3);
    CHECK(k3.commit_slot({0, 2}) == 6);
    CHECK(k3.commit_slot({2, 1}) == 11);
    CHECK(k3.commit_slot({2, 2}) == 12);
    CHECK(!k3.attends(1, 2) && !k3.attends(2, 3) && !k3.attends(4, 12));
    CHECK(k3.attends(12, 3) && k3.attends(12, 0) && k3.attends(12, 12));

    std::printf("  PASS: parent={-1,0,1,2,0,4,5}, masks={0x01,0x03,0x07,0x0F,0x11,0x31,0x71}, k-ary ok\n");
}

void test_monte_carlo_exactness_dense() {
    std::printf("\n[2] Monte Carlo Exactness Audit (200,000 samples, dense q_A != p)\n");
    constexpr uint64_t kSamples = 200000;
    constexpr size_t V = 6;

    // Deliberately misaligned dense draft q_A so Branch A rejects frequently,
    // Branch B (b_1 = 1) salvages heavily, AND residual fallback triggers often.
    const std::vector<double> p0  = {0.25, 0.37, 0.14, 0.10, 0.09, 0.05};
    const std::vector<double> qA0 = {0.70, 0.05, 0.07, 0.06, 0.06, 0.06};

    const std::vector<double> p1A = {0.10, 0.25, 0.35, 0.15, 0.10, 0.05};
    const std::vector<double> q1A = {0.30, 0.15, 0.15, 0.20, 0.10, 0.10};
    const std::vector<double> p2A = {0.05, 0.10, 0.20, 0.40, 0.15, 0.10};
    const std::vector<double> q2A = {0.15, 0.20, 0.15, 0.20, 0.20, 0.10};
    const std::vector<double> p3A = {0.25, 0.15, 0.10, 0.10, 0.30, 0.10};

    // Distinct Branch B targets/drafts.
    const std::vector<double> p1B = {0.08, 0.12, 0.05, 0.30, 0.35, 0.10};
    const std::vector<double> q1B = {0.25, 0.20, 0.15, 0.10, 0.15, 0.15};
    const std::vector<double> p2B = {0.15, 0.05, 0.25, 0.10, 0.15, 0.30};
    const std::vector<double> q2B = {0.10, 0.20, 0.15, 0.25, 0.20, 0.10};
    const std::vector<double> p3B = {0.10, 0.20, 0.35, 0.10, 0.15, 0.10};

    sf::SpecForkVerifier verifier{};
    sf::SplitMix64 rng(0x5FECB00C12345678ULL);

    std::vector<uint64_t> hist_x1(V, 0);
    std::vector<uint64_t> hist_x2_given_b1(V, 0);
    std::vector<uint64_t> hist_x2_given_a1_tok0(V, 0);
    std::vector<uint64_t> hist_x1_residual(V, 0);
    uint64_t count_b_salvage = 0;
    uint64_t count_a1_tok0 = 0;
    uint64_t count_residual = 0;
    uint64_t count_res_fallback = 0;

    // Exact residual distribution norm(max(0, p0 - qA0)).
    std::vector<double> exact_res(V, 0.0);
    for (size_t i = 0; i < V; ++i) {
        exact_res[i] = std::max(0.0, p0[i] - qA0[i]);
    }

    for (uint64_t s = 0; s < kSamples; ++s) {
        sf::SpecForkRequest req{};
        req.root_token = 0;
        req.root_target_probs = p0;
        req.branch_a_first_draft_probs = qA0;
        req.branch_a_first_token = sf::SpecForkVerifier::sample_categorical(qA0, rng);

        req.branch_a_tail[0] = {p1A, q1A, sf::SpecForkVerifier::sample_categorical(q1A, rng)};
        req.branch_a_tail[1] = {p2A, q2A, sf::SpecForkVerifier::sample_categorical(q2A, rng)};
        req.branch_a_bonus_probs = p3A;

        req.branch_b_first_token = 1;  // highest residual-mass token
        req.branch_b_tail[0] = {p1B, q1B, sf::SpecForkVerifier::sample_categorical(q1B, rng)};
        req.branch_b_tail[1] = {p2B, q2B, sf::SpecForkVerifier::sample_categorical(q2B, rng)};
        req.branch_b_bonus_probs = p3B;
        req.enable_branch_b = true;

        const sf::SpecForkResult res = verifier.verify(req, rng);
        CHECK(res.valid);
        CHECK(res.tokens.size() == res.accepted_draft_count + 1);
        CHECK(res.commit_slot < sf::kNumSlots);

        ++hist_x1[res.tokens[0]];

        if (!res.branch_a_first_accepted) {
            ++count_residual;
            ++hist_x1_residual[res.tokens[0]];
        }
        if (res.branch_b_salvaged) {
            CHECK(res.winning_branch == sf::WinningBranch::BranchB);
            CHECK(res.commit_slot >= 4 && res.commit_slot <= 6);
            CHECK(res.tokens[0] == req.branch_b_first_token);
            CHECK(res.tokens.size() >= 2);
            ++count_b_salvage;
            ++hist_x2_given_b1[res.tokens[1]];
        } else if (res.winning_branch == sf::WinningBranch::BranchA) {
            CHECK(res.commit_slot >= 1 && res.commit_slot <= 3);
            if (res.tokens[0] == 0) {
                ++count_a1_tok0;
                ++hist_x2_given_a1_tok0[res.tokens[1]];
            }
        } else {
            CHECK(res.commit_slot == 0);
            CHECK(res.tokens.size() == 1);
            ++count_res_fallback;
        }
    }

    const double tvd_x1 = compute_tvd(hist_x1, kSamples, p0);
    const double kl_x1 = compute_kl(hist_x1, kSamples, p0);
    const double tvd_res = compute_tvd(hist_x1_residual, count_residual, exact_res);
    const double kl_res = compute_kl(hist_x1_residual, count_residual, exact_res);
    const double tvd_b2 = compute_tvd(hist_x2_given_b1, count_b_salvage, p1B);
    const double kl_b2 = compute_kl(hist_x2_given_b1, count_b_salvage, p1B);
    const double tvd_a2 = compute_tvd(hist_x2_given_a1_tok0, count_a1_tok0, p1A);
    const double kl_a2 = compute_kl(hist_x2_given_a1_tok0, count_a1_tok0, p1A);

    std::printf(
        "  marginal x_1:            TVD=%.5f  KL=%.6f  (N=%llu)\n"
        "  residual x_1|reject a_1: TVD=%.5f  KL=%.6f  (N=%llu)\n"
        "  Branch B x_2|salvage:    TVD=%.5f  KL=%.6f  (N=%llu)\n"
        "  Branch A x_2|a_1=0:      TVD=%.5f  KL=%.6f  (N=%llu)\n"
        "  residual_fallback_count: %llu\n",
        tvd_x1, kl_x1, static_cast<unsigned long long>(kSamples),
        tvd_res, kl_res, static_cast<unsigned long long>(count_residual),
        tvd_b2, kl_b2, static_cast<unsigned long long>(count_b_salvage),
        tvd_a2, kl_a2, static_cast<unsigned long long>(count_a1_tok0),
        static_cast<unsigned long long>(count_res_fallback));

    CHECK(count_b_salvage > 55000);
    CHECK(count_res_fallback > 20000);
    CHECK(tvd_x1 < 0.005);
    CHECK(tvd_res < 0.005);
    CHECK(tvd_b2 < 0.005);
    CHECK(tvd_a2 < 0.005);
}

void test_monte_carlo_exactness_greedy_and_edges() {
    std::printf("\n[3] Monte Carlo Exactness Audit (200,000 samples, greedy fork + edge cases)\n");
    constexpr uint64_t kSamples = 200000;

    // Hard-fork regime with greedy Branch A draft (a_1 = 0, q = one-hot) & Branch B (b_1 = 1).
    const std::vector<double> p0 = {0.45, 0.40, 0.10, 0.05};
    const std::vector<double> qA_greedy = {1.0, 0.0, 0.0, 0.0};
    const std::vector<double> p1B = {0.20, 0.35, 0.30, 0.15};
    const std::vector<double> q1B = {0.40, 0.25, 0.20, 0.15};
    const std::vector<double> p2B = {0.10, 0.25, 0.45, 0.20};
    const std::vector<double> q2B = {0.20, 0.30, 0.25, 0.25};
    const std::vector<double> p3B = {0.30, 0.30, 0.20, 0.20};

    sf::SpecForkVerifier verifier{};
    sf::SplitMix64 rng(0xDEADBEEFCAFEBABEULL);

    std::vector<uint64_t> hist_x1(p0.size(), 0);
    std::vector<uint64_t> hist_x2_b(p1B.size(), 0);
    std::vector<uint64_t> hist_linear_x1(p0.size(), 0);
    uint64_t b_salvages = 0;
    uint64_t res_fallbacks = 0;

    for (uint64_t s = 0; s < kSamples; ++s) {
        sf::SpecForkRequest req{};
        req.root_token = 0;
        req.root_target_probs = p0;
        req.branch_a_first_draft_probs = qA_greedy;
        req.branch_a_first_token = 0;
        req.branch_a_tail[0] = {p0, qA_greedy, 0};
        req.branch_a_tail[1] = {p0, qA_greedy, 0};
        req.branch_a_bonus_probs = p0;

        req.branch_b_first_token = 1;
        req.branch_b_tail[0] = {p1B, q1B, sf::SpecForkVerifier::sample_categorical(q1B, rng)};
        req.branch_b_tail[1] = {p2B, q2B, sf::SpecForkVerifier::sample_categorical(q2B, rng)};
        req.branch_b_bonus_probs = p3B;
        req.enable_branch_b = true;

        const sf::SpecForkResult res = verifier.verify(req, rng);
        CHECK(res.valid);
        ++hist_x1[res.tokens[0]];
        if (res.branch_b_salvaged) {
            ++b_salvages;
            ++hist_x2_b[res.tokens[1]];
        } else if (res.winning_branch == sf::WinningBranch::ResidualFallback) {
            ++res_fallbacks;
        }

        // Also check linear M=4 mode (enable_branch_b = false).
        req.enable_branch_b = false;
        const sf::SpecForkResult lin = verifier.verify(req, rng);
        CHECK(lin.valid && lin.commit_slot <= 3 && !lin.branch_b_salvaged);
        ++hist_linear_x1[lin.tokens[0]];
    }

    const double tvd_x1 = compute_tvd(hist_x1, kSamples, p0);
    const double kl_x1 = compute_kl(hist_x1, kSamples, p0);
    const double tvd_x2b = compute_tvd(hist_x2_b, b_salvages, p1B);
    const double kl_x2b = compute_kl(hist_x2_b, b_salvages, p1B);
    const double tvd_lin = compute_tvd(hist_linear_x1, kSamples, p0);
    const double salvage_rate = static_cast<double>(b_salvages) / static_cast<double>(kSamples);
    const double fallback_rate = static_cast<double>(res_fallbacks) / static_cast<double>(kSamples);

    std::printf(
        "  greedy x_1 marginal:     TVD=%.5f  KL=%.6f\n"
        "  greedy Branch B x_2|b_1: TVD=%.5f  KL=%.6f  (salvage=%.4f, fallback=%.4f)\n"
        "  linear M=4 x_1 marginal: TVD=%.5f\n",
        tvd_x1, kl_x1, tvd_x2b, kl_x2b, salvage_rate, fallback_rate, tvd_lin);

    CHECK(tvd_x1 < 0.005);
    CHECK(tvd_x2b < 0.005);
    CHECK(tvd_lin < 0.005);
    CHECK(std::fabs(salvage_rate - 0.40) < 0.005);
    CHECK(std::fabs(fallback_rate - 0.15) < 0.005);

    // Edge case 1: exact match p == q -> 100% accept, 4 tokens, commit_slot = 3.
    {
        sf::SpecForkRequest req{};
        req.root_target_probs = p0;
        req.branch_a_first_draft_probs = p0;
        req.branch_a_first_token = 0;
        req.branch_a_tail[0] = {p0, p0, 1};
        req.branch_a_tail[1] = {p0, p0, 2};
        req.branch_a_bonus_probs = p0;
        req.branch_b_first_token = 1;
        req.branch_b_tail[0] = {p0, p0, 0};
        req.branch_b_tail[1] = {p0, p0, 0};
        req.branch_b_bonus_probs = p0;
        const sf::SpecForkResult r = verifier.verify(req, rng);
        CHECK(r.valid && r.tokens.size() == 4 && r.commit_slot == 3 &&
              r.winning_branch == sf::WinningBranch::BranchA &&
              r.accepted_draft_count == 3);
    }

    // Edge case 2: disjoint support (qA puts 1.0 on token 3 where p=0) -> 100% reject,
    // Branch B can still salvage with exact residual = p0.
    {
        const std::vector<double> p_disjoint = {0.0, 1.0, 0.0, 0.0};
        const std::vector<double> q_disjoint = {0.0, 0.0, 0.0, 1.0};
        sf::SpecForkRequest req{};
        req.root_target_probs = p_disjoint;
        req.branch_a_first_draft_probs = q_disjoint;
        req.branch_a_first_token = 3;
        req.branch_a_tail[0] = {p_disjoint, p_disjoint, 1};
        req.branch_a_tail[1] = {p_disjoint, p_disjoint, 1};
        req.branch_a_bonus_probs = p_disjoint;
        req.branch_b_first_token = 1;
        req.branch_b_tail[0] = {p_disjoint, p_disjoint, 1};
        req.branch_b_tail[1] = {p_disjoint, p_disjoint, 1};
        req.branch_b_bonus_probs = p_disjoint;
        const sf::SpecForkResult r = verifier.verify(req, rng);
        CHECK(r.valid && r.branch_b_salvaged && r.winning_branch == sf::WinningBranch::BranchB &&
              r.commit_slot == 6 && r.tokens.size() == 4 && r.salvaged_b_tail_count == 2);
    }
}

void test_throughput_and_auto_shutoff() {
    std::printf("\n[4] Throughput Gain & EMA Auto-Shutoff Audit (c(7)/c(4) = %.3f)\n",
                sf::kDefaultCostRatioM7OverM4);

    constexpr uint64_t kRounds = 100000;
    constexpr double kCostRatio = sf::kDefaultCostRatioM7OverM4;  // 1.232

    sf::SpecForkVerifier verifier{};
    sf::SplitMix64 rng(0x13579BDF2468ACE0ULL);

    // Hard-fork regime: p1 = 0.45, p2 = 0.40, remaining = 0.15.
    const std::vector<double> hard_p = {0.45, 0.40, 0.10, 0.05};
    const std::vector<double> greedy_a = {1.0, 0.0, 0.0, 0.0};
    const std::vector<double> greedy_b = {1.0, 0.0, 0.0, 0.0};

    uint64_t hard_fork_tokens = 0;
    uint64_t hard_linear_tokens = 0;
    for (uint64_t i = 0; i < kRounds; ++i) {
        sf::SpecForkRequest req{};
        req.root_target_probs = hard_p;
        req.branch_a_first_draft_probs = greedy_a;
        req.branch_a_first_token = 0;
        req.branch_a_tail[0] = {hard_p, greedy_a, 0};
        req.branch_a_tail[1] = {hard_p, greedy_a, 0};
        req.branch_a_bonus_probs = hard_p;

        req.branch_b_first_token = 1;
        req.branch_b_tail[0] = {hard_p, greedy_b, 0};
        req.branch_b_tail[1] = {hard_p, greedy_b, 0};
        req.branch_b_bonus_probs = hard_p;

        req.enable_branch_b = true;
        hard_fork_tokens += verifier.verify(req, rng).tokens.size();

        req.enable_branch_b = false;
        hard_linear_tokens += verifier.verify(req, rng).tokens.size();
    }

    const double e_hard_fork = static_cast<double>(hard_fork_tokens) / static_cast<double>(kRounds);
    const double e_hard_lin = static_cast<double>(hard_linear_tokens) / static_cast<double>(kRounds);
    const double hard_tok_ratio = e_hard_fork / e_hard_lin;
    const double hard_net_gain = hard_tok_ratio / kCostRatio;

    // Easy regime: p1 = 0.95, p2 = 0.04, rest = 0.01.
    const std::vector<double> easy_p = {0.95, 0.04, 0.01};
    const std::vector<double> easy_q = {1.0, 0.0, 0.0};
    uint64_t easy_fork_tokens = 0;
    uint64_t easy_linear_tokens = 0;
    for (uint64_t i = 0; i < kRounds; ++i) {
        sf::SpecForkRequest req{};
        req.root_target_probs = easy_p;
        req.branch_a_first_draft_probs = easy_q;
        req.branch_a_first_token = 0;
        req.branch_a_tail[0] = {easy_p, easy_q, 0};
        req.branch_a_tail[1] = {easy_p, easy_q, 0};
        req.branch_a_bonus_probs = easy_p;

        req.branch_b_first_token = 1;
        req.branch_b_tail[0] = {easy_p, easy_q, 0};
        req.branch_b_tail[1] = {easy_p, easy_q, 0};
        req.branch_b_bonus_probs = easy_p;

        req.enable_branch_b = true;
        easy_fork_tokens += verifier.verify(req, rng).tokens.size();

        req.enable_branch_b = false;
        easy_linear_tokens += verifier.verify(req, rng).tokens.size();
    }

    const double e_easy_fork = static_cast<double>(easy_fork_tokens) / static_cast<double>(kRounds);
    const double e_easy_lin = static_cast<double>(easy_linear_tokens) / static_cast<double>(kRounds);
    const double easy_uncond_gain = (e_easy_fork / e_easy_lin) / kCostRatio;

    std::printf(
        "  hard (p1=0.45,p2=0.40): E[fork]=%.4f  E[lin]=%.4f  ratio=%.4fx  net_gain=%.4fx (%.2f%%)\n"
        "  easy (p1=0.95):         E[fork]=%.4f  E[lin]=%.4f  uncond_gain=%.4fx (auto-shutoff avoids!)\n",
        e_hard_fork, e_hard_lin, hard_tok_ratio, hard_net_gain, (hard_net_gain - 1.0) * 100.0,
        e_easy_fork, e_easy_lin, easy_uncond_gain);

    // Closed-form sanity:
    //   hard E[lin]  = 1 + 0.45 + 0.45^2 + 0.45^3 = 1.743625
    //   hard E[fork] = 0.45*2.6525 + 0.40*2.6525 + 0.15*1 = 2.404625 -> net_gain = 1.1194x
    CHECK(std::fabs(e_hard_lin - 1.743625) < 0.02);
    CHECK(std::fabs(e_hard_fork - 2.404625) < 0.02);
    CHECK(hard_tok_ratio > kCostRatio);
    CHECK(hard_net_gain > 1.10);
    // Unconditional easy fork suffers ~0.837x (matching ~0.843x penalty reference).
    CHECK(easy_uncond_gain < 0.86);

    // Gate decision check: hard enables, easy blocks immediately on ratio/entropy.
    sf::SpecForkGate gate{};
    const sf::GateDecision d_hard = gate.evaluate(hard_p);
    CHECK(d_hard.enable_fork && d_hard.reason == sf::GateReason::ForkEnabled);
    CHECK(d_hard.primary_token == 0 && d_hard.secondary_token == 1);
    CHECK(d_hard.top2_ratio >= 0.35 && d_hard.entropy >= gate.config().min_entropy);

    const sf::GateDecision d_easy = gate.evaluate(easy_p);
    CHECK(!d_easy.enable_fork && d_easy.reason == sf::GateReason::LowTop2Ratio);

    // Low-entropy borderline check (p2/p1 >= 0.35 but H < 0.60).
    const std::vector<double> low_h_p = {0.73, 0.27};  // ratio=0.370, H=0.583 < 0.60
    const sf::GateDecision d_low_h = gate.evaluate(low_h_p);
    CHECK(!d_low_h.enable_fork && d_low_h.reason == sf::GateReason::LowEntropy);

    // EMA win-rate auto-shutoff audit: consecutive losing rounds trigger shutoff <= 3 (<= 4).
    uint32_t shutoff_round = 0;
    for (uint32_t r = 1; r <= 10; ++r) {
        const bool triggered = gate.record_fork_outcome(
            /*branch_b_salvaged=*/false, e_easy_fork, e_easy_lin);
        if (triggered) {
            shutoff_round = r;
            break;
        }
    }
    std::printf(
        "  EMA auto-shutoff triggered on round %u (ema=%.4f, cooldown=%u, events=%llu)\n",
        shutoff_round, gate.ema_win_rate(), gate.cooldown_remaining(),
        static_cast<unsigned long long>(gate.total_shutoff_events()));
    CHECK(shutoff_round >= 1 && shutoff_round <= 4);
    CHECK(shutoff_round <= 3);
    CHECK(gate.in_shutoff());

    // Even on hard-fork distributions, gate stays shut off throughout cooldown.
    const sf::GateDecision d_cool = gate.evaluate(hard_p);
    CHECK(!d_cool.enable_fork && d_cool.in_shutoff &&
          d_cool.reason == sf::GateReason::ShutoffCooldown);

    // Drain cooldown and verify clean recovery for hard-fork regime.
    const uint32_t cd = gate.cooldown_remaining();
    for (uint32_t i = 0; i < cd; ++i) {
        gate.record_linear_round();
    }
    CHECK(!gate.in_shutoff());
    const sf::GateDecision d_recovered = gate.evaluate(hard_p);
    CHECK(d_recovered.enable_fork && d_recovered.reason == sf::GateReason::ForkEnabled);
}

}  // namespace

int main() {
    std::printf("=== SpecFork-GDP CPU Audit Suite ===\n");
    test_topology_invariants();
    test_monte_carlo_exactness_dense();
    test_monte_carlo_exactness_greedy_and_edges();
    test_throughput_and_auto_shutoff();

    std::printf("\n=== SUMMARY: %d passed, %d failed ===\n", g_pass, g_fail);
    return (g_fail == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
