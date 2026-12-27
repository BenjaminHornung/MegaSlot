// Standalone host model for the Wave-58 two-launch tile planner. No GPU runtime.
// The legacy reference enumerates PB=16 in warp/round/column/lane order.
// Hardware parity (including same-address atomic lane order) is a separate gate.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
constexpr int G = 48, E = 512;
using List = std::vector<int>;
using Counts = std::array<int, E>;
struct Tile {
    int expert, count, base, ordinal;
    bool operator==(const Tile&) const = default;
};
struct Plan {
    std::vector<Tile> tiles;
    List pairs, reverse;
    std::array<List, 4> buckets;
    Plan(int n, int tm, int limit) : pairs(limit * tm, -1), reverse(n, -1) {}
    bool operator==(const Plan&) const = default;
};

Plan legacy(const List& ids, int experts, int tm, int limit) {
    std::array<List, E> by_expert;
    const int n = int(ids.size());
    for (int w = 0; w < 8; ++w)
        for (int b = w * 512; b < n; b += 4096)
            for (int col = 0; col < 16; ++col)
                for (int lane = 0; lane < 32; ++lane) {
                    const int p = b + lane * 16 + col;
                    if (p < n && ids[p] >= 0 && ids[p] < experts)
                        by_expert[ids[p]].push_back(p);
                }
    Plan plan(n, tm, limit);
    int base = 0;
    for (int e = 0; e < experts; ++e) {
        const auto& group = by_expert[e];
        for (int i = 0; i < int(group.size()); i += tm) {
            const int tile = int(plan.tiles.size());
            if (tile == limit) return plan;
            int len = std::min(int(group.size()) - i, tm);
            plan.tiles.push_back({e, len, base, i / tm});
            plan.buckets[(len > 16) + (len > 32) + (len > 64)].push_back(tile);
            for (int j = 0; j < len; ++j) {
                const int p = group[i + j];
                plan.pairs.at(tile * tm + j) = p;
                plan.reverse.at(p) = base++;
            }
        }
    }
    return plan;
}

// Simulate disjoint CTA and wave ranges, then execute scatter in reverse CTA
// order. No CTA can depend on tile metadata having already been published.
Plan multi(const List& ids, int experts, int tm, int limit, bool mutate = false) {
    const int n = int(ids.size());
    const int columns = ((n + 4095) >> 12) * 16;
    auto visit = [&](int g, int w, auto fn) {
        const int part = (g % 6) * 8 + w;
        for (int j = columns * part / 48; j < columns * (part + 1) / 48; ++j) {
            std::array<int, 32> experts_by_lane{};
            const int base = (g / 6) * 512 + (j >> 4) * 4096 + (j & 15);
            for (int l = 0; l < 32; ++l) {
                const int p = base + l * 16;
                experts_by_lane[l] = p < n && unsigned(ids.at(p)) < unsigned(experts) ? ids[p] : -1;
            }
            fn(experts_by_lane, base);
        }
    };
    auto histogram = [&](int g, int w, Counts& bins) {
        visit(g, w, [&](const auto& lanes, int) {
            for (int e : lanes) if (e >= 0) ++bins.at(e);
        });
    };
    std::vector<Counts> hist(G);
    static_assert(G * sizeof(Counts) == 98304);
    for (int g = 0; g < G; ++g)
        for (int w = 0; w < 8; ++w)
            histogram(g, w, hist[g]);

    Plan out(n, tm, limit);
    for (int g = G - 1; g >= 0; --g) {
        Counts tile_off{}, pair_off{}, prior{}, count{};
        for (int b = 0; b < G; ++b)
            for (int e = 0; e < E; ++e) {
                count[e] += hist[b][e];
                if (b < g) prior[e] += hist[b][e];
            }
        int tiles = 0, pairs = 0;
        for (int e = 0; e < E; ++e) {
            tile_off[e] = tiles;
            pair_off[e] = pairs;
            const int nt = (count[e] + tm - 1) / tm;
            if (g == 0) {
                for (int t = 0; t < nt && tiles + t < limit; ++t) {
                    const int len = std::min(tm, count[e] - t * tm);
                    out.tiles.push_back({e, len, pairs + t * tm, t});
                    out.buckets[len <= 16 ? 0 : len <= 32 ? 1 : len <= 64 ? 2 : 3].push_back(tiles + t);
                }
            }
            tiles += nt;
            pairs += count[e];
        }
        std::array<Counts, 8> cursor{};
        for (int w = 0; w < 8; ++w) {
            cursor[w] = prior;
            histogram(g, w, prior);
        }
        for (int w = 7; w >= 0; --w) {
            visit(g, w, [&](const auto& lanes, int base) {
                uint32_t valid = 0, ones[9]{};
                for (int l = 0; l < 32; ++l) {
                    if (lanes[l] < 0) continue;
                    valid |= 1u << l;
                    for (int b = 0; b < 9; ++b)
                        if (lanes[l] & (1 << b)) ones[b] |= 1u << l;
                }
                int start[32]{};
                for (int l = 0; l < 32; ++l) {
                    const int e = lanes[l];
                    if (e < 0) continue;
                    auto peers = valid;
                    for (int b = 0; b < 9; ++b)
                        peers &= (e & (1 << b)) ? ones[b] : ~ones[b];
                    const int leader = std::countr_zero(peers);
                    if (leader == l) {
                        start[l] = cursor[w][e];
                        cursor[w][e] += std::popcount(peers);
                    }
                    const int rank = start[leader] + std::popcount(peers & ((1u << l) - 1));
                    const int tile = tile_off[e] + rank / tm;
                    if (tile >= limit) continue;
                    const int p = base + l * 16;
                    int& pair = out.pairs.at(tile * tm + (rank & (tm - 1)));
                    if (pair != -1 || out.reverse.at(p) != -1) throw std::logic_error("overlapping scatter");
                    pair = p;
                    out.reverse[p] = pair_off[e] + rank + int(mutate && g > 0);
                }
            });
        }
    }
    return out;
}

int checks = 0, failures = 0;
void check(bool pass, const char* name, int tm = 0, int limit = 0) {
    ++checks;
    if (!pass) {
        ++failures;
        std::fprintf(stderr, "FAIL %s tm=%d limit=%d\n", name, tm, limit);
    }
}
void exercise(const char* label, const List& ids, int experts) {
    for (int tm : {32, 64, 128, 256}) {
        const int cap = std::min(int(ids.size()), experts + int(ids.size()) / tm);
        const auto full = legacy(ids, experts, tm, cap);
        const int exact = int(full.tiles.size());
        for (int limit : {0, 1, exact / 2, std::max(0, exact - 1), exact, cap}) {
            const auto result = multi(ids, experts, tm, limit);
            check(result == legacy(ids, experts, tm, limit), label, tm, limit);
            check(int(result.tiles.size()) == std::min(exact, limit), "tile limit", tm, limit);
        }
    }
}
} // namespace

int main() {
    List zipf(81920);
    std::mt19937 rng(58);
    std::vector<double> weights(E);
    for (int i = 0; i < E; ++i) weights[i] = 1.0 / std::pow(i + 1, 1.12);
    std::discrete_distribution<int> sample(weights.begin(), weights.end());
    // Distinct top-10 per token, as required by the legacy max_expert_pairs bound.
    for (int p = 0; p < int(zipf.size()); ++p) {
        const auto first = zipf.begin() + p - p % 10, last = zipf.begin() + p;
        do { zipf[p] = sample(rng); } while (std::find(first, last, zipf[p]) != last);
    }
    exercise("Zipf 8192 x top10", zipf, E);
    exercise("empty", {}, E);
    exercise("one", {511}, E);
    exercise("all in last expert", List(8192, 511), E);
    exercise("invalid IDs", {-1, 0, 510, 511, 512, INT32_MIN, INT32_MAX}, 511);
    for (int n : {4095, 4096, 4097, 65535, 65536, 65537, 81919}) {
        List ragged(zipf.begin(), zipf.begin() + n);
        for (int i = 0; i < n; i += 29) ragged[i] = -1;
        exercise("ragged", ragged, 509);
    }
    for (int tm : {32, 64, 128, 256}) {
        const int cap = E + 81920 / tm;
        check(multi(zipf, E, tm, cap, true) != legacy(zipf, E, tm, cap), "mutated reverse offset", tm);
    }
    // Verify the exact conversion identity for every reachable signed byte dot.
    constexpr float magic = 12582912.f;
    constexpr int bound = 64 * 128 * 255;
    bool exact = true;
    for (int i = -bound; i <= bound; ++i)
        exact &= std::bit_cast<float>(std::bit_cast<int32_t>(magic) + i) - magic == float(i);
    check(exact, "plain fold");
    std::printf("W58: %d passed, %d failed (%d dot values)\n", checks - failures, failures, 2 * bound + 1);
    return failures != 0;
}
