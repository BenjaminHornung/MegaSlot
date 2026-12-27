#include "evict_planner.hpp"

#include <array>
#include <chrono>
#include <cstdio>
#include <limits>

namespace {

using Planner = hf::CostBasedDraftPlanner;
using Tree = std::array<hf::TreeNodeSpec, Planner::MAX_K>;
static_assert(Planner::MAX_K == 7);
constexpr int kFullMask = (1 << Planner::MAX_K) - 1;
int checks = 0;
int failures = 0;

void check(bool pass, const char* message) {
    ++checks;
    if (!pass) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", message);
    }
}

bool closed(const Tree& tree, int mask) {
    for (int i = 0; i < Planner::MAX_K; ++i) {
        if (!(mask & (1 << i))) continue;
        for (int p = tree[i].parent; p >= 0; p = tree[p].parent) {
            if (!(mask & (1 << p))) return false;
        }
    }
    return true;
}

double utility(const Planner& p, const Tree& tree, unsigned mask) {
    double expected = 1.0;
    for (int i = 0; i < Planner::MAX_K; ++i) {
        if (!(mask & (1 << i))) continue;
        double mass = 1.0;
        for (int j = i; j >= 0; j = tree[j].parent) mass *= tree[j].accept_probability;
        expected += mass;
    }
    return 1000.0 * expected / (p.t_m1_ms + double(p.tree_row_ms) * std::popcount(mask));
}

double oracle(const Planner& p, const Tree& tree, int cap) {
    double best = 0.0;
    for (unsigned mask = 0; mask <= kFullMask; ++mask) {
        if (std::popcount(mask) < cap && closed(tree, mask)) best = std::max(best, utility(p, tree, mask));
    }
    return best;
}

bool optimal(const Planner& p, const Tree& tree, unsigned mask, int cap) {
    return closed(tree, mask) && std::popcount(mask) < cap &&
           std::abs(utility(p, tree, mask) - oracle(p, tree, cap)) < 1e-4;
}

constexpr Tree spine(float a, float b, float c, float d, float e, float f, float g) {
    return {{{-1, a}, {0, b}, {1, c}, {2, d}, {3, e}, {-1, f}, {0, g}}};
}

void regimes() {
    const Planner planner;
    const char* names[] = {"High-Entropy", "Technical", "Coding", "CH-DSG"};
    const Tree scenarios[] = {
        spine(.32f, .52f, .29f, .10f, .10f, .10f, .14f),
        spine(.64f, .65f, .62f, .99f, .18f, .12f, .13f),
        spine(.90f, .99f, .91f, .81f, .72f, .03f, .005f),
        spine(.47f, .98f, .35f, .23f, .99f, .18f, .02f),
    };
    std::puts("Regime         Selected M    Dynamic      M=1      M=4      M=8 (model tok/s)");
    for (int i = 0; i < 4; ++i) {
        const auto& tree = scenarios[i];
        const auto r = planner.select_optimal_tree(tree.data(), tree.size());
        const double best = oracle(planner, tree, 8);
        const double m1 = oracle(planner, tree, 1);
        double m4 = 0.0;
        for (unsigned mask = 0; mask <= kFullMask; ++mask) {
            if (std::popcount(mask) == 3 && closed(tree, mask))
                m4 = std::max(m4, utility(planner, tree, mask));
        }
        const double m8 = utility(planner, tree, kFullMask);
        std::printf("%-14s       %d      %7.2f  %7.2f  %7.2f  %7.2f\n",
                    names[i], r.verify_rows, 1000.0 * r.utility, m1, m4, m8);
        check(optimal(planner, tree, r.mask, 8), "regime matches exhaustive oracle");
        check(std::abs(1000.0 * r.utility - best) < 1e-4, "reported utility matches oracle");
        check(best > m1 && best > m4 && best > m8, "strict win against each static width");
    }
    const auto& coding = scenarios[2];
    check(!optimal(planner, coding, 4, 8), "oracle rejects mutant that drops ancestors");
    check(!optimal(planner, coding, 1, 8), "oracle rejects closed suboptimal mutant");
}

void exhaustive() {
    Planner planner;
    uint32_t seed = 8723;
    auto next = [&] {
        seed = 1664525u * seed + 1013904223u;
        return seed >> 10;
    };
    for (int trial = 0; trial < 512; ++trial) {
        Tree tree;
        float remaining[Planner::MAX_K + 1];
        std::fill_n(remaining, Planner::MAX_K + 1, 1.0f);
        for (int i = 0; i < Planner::MAX_K; ++i) {
            const int parent = int(next() % (i + 1)) - 1;
            const float edge = remaining[parent + 1] * (float(next() % 101) / 100.0f);
            remaining[parent + 1] -= edge;
            tree[i] = {parent, edge};
        }
        planner.tree_row_ms = .1f + float(next() % 500) / 100.0f;
        for (int cap = 1; cap <= 8; ++cap) {
            const auto r = planner.select_optimal_tree(tree.data(), tree.size(), cap);
            check(optimal(planner, tree, r.mask, cap) && r.verify_rows == 1 + std::popcount(r.mask),
                  "random tree optimum, capacity, row count and prefix closure");
        }
    }
}

void calibration() {
    Planner planner;
    Tree tree = spine(.70f, .80f, .90f, .95f, .95f, .00f, .00f);
    const auto cold = planner.select_optimal_tree(tree.data(), tree.size());
    check(cold.mask == 31, "cold planner takes the spine");
    check(!planner.update_tree_observation(tree.data(), tree.size(), 3, 1, 0,
          std::numeric_limits<float>::infinity()) && !planner.tree_accept_calibrated &&
          planner.tree_width_obs[2] == 0, "invalid timing leaves calibration untouched");
    for (int i = 0; i < 128; ++i)
        planner.update_tree_observation(tree.data(), tree.size(), 3, 1, 0, 9.03f);
    check(planner.select_optimal_tree(tree.data(), tree.size()).mask == 0,
          "observed root failures drive selection to M=1");
    check(planner.tree_accept_bias[1] == 0.0f, "unobserved child does not learn a failure");
    check(!planner.update_tree_observation(tree.data(), tree.size(), 2, 2, 0, 9.03f),
          "reject descendant-only verification");
    check(!planner.update_tree_observation(tree.data(), tree.size(), 3, 3, 0, 9.03f),
          "reject observed descendant of rejected ancestor");
    for (int i = 0; i < 128; ++i) {
        planner.update_tree_observation(tree.data(), tree.size(), 1, 1, 1, 8.53f);
        planner.update_tree_observation(tree.data(), tree.size(), 3, 3, 3, 10.03f);
    }
    check(std::abs(planner.tree_row_ms - 1.5f) < 1e-4f, "adjacent-width calibration recovers measured slope");
    check(planner.verify_obs[1] == 0 && planner.verify_obs[2] == 0, "tree costs do not leak to linear verifier");
    const float cost = planner.tree_row_ms;
    planner.reset_session();
    check(planner.tree_row_ms == cost && planner.tree_accept_bias[0] == 0.0f, "session reset scope");
    planner.reset_all();
    check(planner.tree_width_obs[1] == 0 && planner.tree_row_ms == 1.02f, "cold reset clears tree costs");
    const Tree forced = {{{-1, 1.0f}, {0, 1.0f}, {1, 1.0f}, {2, 1.0f},
                          {3, 1.0f}, {4, 1.0f}, {5, 1.0f}}};
    check(planner.select_optimal_tree(forced.data(), forced.size()).verify_rows == 8,
          "forced grammar path takes all eight rows");
    planner.tree_accept_calibrated = true;
    planner.tree_accept_bias[0] = 0.50f;
    const hf::TreeNodeSpec siblings[] = {{-1, .6f}, {-1, .4f}, {-1, 0.0f}};
    const auto siblings_r = planner.select_optimal_tree(siblings, 3);
    check(siblings_r.mask == 3 && std::abs(siblings_r.utility * (planner.t_m1_ms +
          2.0f * planner.tree_row_ms) - 2.0f) < 1e-6f, "normalized siblings preserve total reach mass");
    tree[0].accept_probability = std::numeric_limits<float>::quiet_NaN();
    check(planner.select_optimal_tree(tree.data(), tree.size()).mask == 0, "invalid probabilities fall back to M=1");
    tree[0] = {0, 1.0f};
    check(planner.select_optimal_tree(tree.data(), tree.size()).mask == 0, "invalid parent falls back to M=1");
    check(planner.select_optimal_tree(nullptr, 7).mask == 0, "null tree falls back to M=1");
    planner.reset_all();
    planner.t_m1_ms = 8.0f;
    planner.tree_row_ms = 1.0f;
    const hf::TreeNodeSpec tie{-1, .125f};
    check(planner.select_optimal_tree(&tie, 1).mask == 1, "inclusive Dinkelbach threshold keeps a tie");
}

void benchmark() {
    Planner planner;
    planner.tree_accept_calibrated = true;
    planner.tree_accept_bias[0] = -.02f;
    std::array<Tree, 256> fixtures;
    for (size_t i = 0; i < fixtures.size(); ++i)
        fixtures[i] = spine(float(i + 1) / 300.0f, .82f, .71f, .75f, .90f, .12f, .13f);
    constexpr int repeats = 1000000;
    unsigned sum = 0;
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < repeats; ++i) {
        const auto& tree = fixtures[i % fixtures.size()];
        sum += planner.select_optimal_tree(tree.data(), tree.size()).mask;
    }
    const auto elapsed = std::chrono::steady_clock::now() - start;
    std::printf("Selection mean %.2f ns/call (%d calls, checksum %u)\n",
                std::chrono::duration<double, std::nano>(elapsed).count() / repeats, repeats, sum);
}

} // namespace

int main() {
    regimes();
    exhaustive();
    calibration();
    benchmark();
    std::printf("%d checks, %d failures\n", checks, failures);
    return failures != 0;
}
