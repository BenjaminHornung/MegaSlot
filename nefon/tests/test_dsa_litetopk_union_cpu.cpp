#include "nemochonk_dsa_litetopk_union.hpp"

#include <array>
#include <cstdio>
#include <numeric>
#include <random>

namespace {
using namespace hf::nemochonk::dsa;
using Rows = std::array<std::vector<int32_t>, query_block>;
using Spans = std::array<std::span<const int32_t>, query_block>;
int checks = 0;

void check(bool ok, const char* message) {
    ++checks;
    if (!ok) throw std::runtime_error(message);
}

template<class F>
void must_reject(F fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("invalid input accepted");
}

void boundaries() {
    LiteTopK top(4, 2);
    top.offer(0, -3);
    top.offer(1, -2);
    check(top.threshold() == -3, "initial threshold");
    top.offer(2, -2);
    top.offer(3, -2);
    top.offer(4, -1);
    top.offer(5, 100);
    check(top.threshold() == -2 && top.ranked_keys() == std::vector<int32_t>({4, 1}), "tie or future");
    must_reject([&] { top.offer(5, 0); });
    must_reject([] { LiteTopK(3).offer(1, NAN); });
    must_reject([] { LiteTopK(3).offer(-1, 0); });
    must_reject([] { LiteTopK(3, 0); });
    int visits = 0;
    auto first = causal_topk(0, 100, [&](int k) { ++visits; return float(k); });
    check(visits == 1 && first == std::vector<int32_t>({0}), "causal callback");
    const int32_t two[] = {1, 0};
    std::span<const int32_t> rows[] = {first, two};
    auto u = build_union({0, 2}, rows);
    check(union_with_mask_is_exact({0, 2}, rows, u.view()) && u.masks[0] == 3 && u.masks[1] == 2,
          "partial block or inclusive causal boundary");
    u.masks[1] |= 1;
    check(!union_with_mask_is_exact({0, 2}, rows, u.view()), "future membership escaped");
    rows[0] = two;
    check(!union_with_mask_is_exact({0, 2}, rows, u.view()), "noncausal reference escaped");
    must_reject([&] { build_union({0, 2}, rows); });
    const int32_t dup[] = {0, 0};
    rows[0] = dup;
    must_reject([&] { build_union({0, 2}, rows); });
    must_reject([&] { build_union({INT32_MAX, 2}, rows); });
    rows[0] = {};
    auto tail = build_union({0, 2}, rows);
    tail.masks[0] |= 4;
    check(!union_with_mask_is_exact({0, 2}, rows, tail.view()), "padding bit escaped");
}

// Independent partial sort, allocating one dense row only in the test oracle.
std::vector<int32_t> oracle(const std::vector<float>& scores, int query) {
    std::vector<int32_t> keys(query + 1);
    std::iota(keys.begin(), keys.end(), 0);
    std::partial_sort(keys.begin(), keys.begin() + topk_limit, keys.end(), [&](int a, int b) {
        return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
    });
    keys.resize(topk_limit);
    return keys;
}

// Packet 17 §4.3: Gumbel background, shared/independent boosted spans, 40 local pages.
void correlated(int shared, float scatter) {
    constexpr int n = 120000;
    constexpr QueryBlock block{n - query_block, query_block};
    std::mt19937 rng(5);
    std::extreme_value_distribution<float> noise(0, 1);
    std::uniform_real_distribution<float> uniform(0, 1);
    std::array<int, 60> starts{};
    for (auto& s : starts) s = rng() % (n - 64);
    Rows selected, reference;
    Spans actual{}, expected{};
    std::vector<float> scores(n);
    for (int q = 0; q < query_block; ++q) {
        const int pos = block.first + q;
        for (int i = 0; i < n; ++i) scores[i] = noise(rng) + (i >= n - 640 ? 4.f : 0.f);
        for (int span = 0; span < 60; ++span) {
            int start = span < shared ? starts[span] : int(rng() % (n - 64));
            int len = uniform(rng) < scatter ? 1 + rng() % 2 : 8 + rng() % 25;
            float boost = 5 + 4 * uniform(rng);
            for (int i = 0; i < len; ++i) scores[start + i] += boost;
        }
        // Future keys outscore every visible one. Even a one-position leak changes the oracle.
        std::fill(scores.begin() + pos + 1, scores.end(), 1e6f);
        selected[q] = causal_topk(pos, n, [&](int key) { return scores[key]; });
        reference[q] = oracle(scores, pos);
        check(selected[q] == reference[q], "ranking differs from dense oracle");
        actual[q] = selected[q];
        expected[q] = reference[q];
    }
    auto u = build_union(block, actual);
    check(union_with_mask_is_exact(block, expected, u.view()), "union recall or causal failure");
    const double ratio = double(u.keys.size()) / (query_block * topk_limit);
    std::printf("120K shared=%d/60 scatter=%.1f recall=100.00%% KV rows=%zu/32768 (%.2f%%) causal errors=0\n",
                shared, scatter, u.keys.size(), 100 * ratio);
    // Fewer reads are valid once the independent oracle proves every membership.
    check(ratio <= 0.76, "correlated KV row budget");
    u.masks[u.keys.size()/2] ^= 0x8000;
    check(!union_with_mask_is_exact(block, expected, u.view()), "flipped membership escaped");
}

void needles() {
    constexpr QueryBlock block{65535, query_block};
    Rows selected;
    Spans refs{};
    std::vector<float> pooled(4096, -1);
    // Each query has 199 louder keys on distinct pages. Each needle is unique to one query.
    for (int q = 0; q < query_block; ++q) {
        int needle = (300 + q) * 16;
        selected[q] = causal_topk(block.first + q, 65536, [&](int key) {
            float s = (key % 16 == q && key / 16 < 199) ? 10.f : key == needle ? 9.f : 0.f;
            pooled[key / 16] = std::max(pooled[key / 16], s);
            return s;
        });
        check(selected[q][199] == needle, "rank-200 needle missed");
        refs[q] = selected[q];
    }
    auto u = build_union(block, refs);
    check(union_with_mask_is_exact(block, refs, u.view()), "needle union failed");
    auto pages = causal_topk(4095, 4096, [&](int page) { return pooled[page]; }, 128);
    for (int q = 0; q < query_block; ++q) {
        const int page = 300 + q;
        check(std::find(pages.begin(), pages.end(), page) == pages.end(), "pooled control kept needle");
        auto it = std::lower_bound(u.keys.begin(), u.keys.end(), page * 16);
        check(it != u.keys.end() && *it == page * 16 && u.masks[it-u.keys.begin()] == (1u << q),
              "needle attribution");
    }
    auto i = std::lower_bound(u.keys.begin(), u.keys.end(), 300 * 16) - u.keys.begin();
    u.keys.erase(u.keys.begin() + i);
    u.masks.erase(u.masks.begin() + i);
    check(!union_with_mask_is_exact(block, refs, u.view()), "dropped needle escaped");
    std::puts("Rank-200 recall: pooled max 0/16, exact masked union 16/16");
}

void disjoint() {
    Rows rows;
    Spans refs{};
    for (int q = 0; q < query_block; ++q) {
        rows[q].resize(topk_limit);
        std::iota(rows[q].begin(), rows[q].end(), q * topk_limit);
        refs[q] = rows[q];
    }
    auto u = build_union({32767, 16}, refs);
    check(u.keys.size() == 32768 && union_with_mask_is_exact({32767, 16}, refs, u.view()),
          "worst-case union truncated");
}
} // namespace

int main() {
    try {
        boundaries();
        needles();
        disjoint();
        correlated(48, .1f);
        correlated(48, .7f);
        correlated(12, .3f);
        std::printf("%d LiteTopK checks passed\n", checks);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
