#include "nemochonk_w142_b_deltakv_2q_cache.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <list>
#include <random>
#include <unordered_map>
#include <vector>

using namespace hf::nemochonk::w142b;
using Bytes = std::vector<std::uint8_t>;
constexpr DeltaKv2QLayout tight({true, 4096});
static_assert(DeltaKv2QLayout({}).bytes() == 0);
static_assert(tight.bytes() == 34078720);
static_assert(DeltaKv2QLayout({true, 8192}).bytes() == 68157440);

static void check(bool ok, int line) {
    if (!ok) {
        std::fprintf(stderr, "failure at line %d\n", line);
        std::abort();
    }
}
#define CHECK(x) check((x), __LINE__)

static void parity(DeltaKv2QLayout layout) {
    constexpr int cap = 2048, n = 16384, M = 16;
    std::mt19937 rng(142);
    std::vector<Set> tags(layout.count());
    for (int i = 0; i < 4; ++i) tags[i].slot_gen = 1;
    Bytes data(layout.bytes() - layout.tag_bytes()), kv(n * 256);
    for (auto& b : kv) b = rng();
    Bytes out(M * cap * 256), expected(out.size());
    std::vector<int> idx(M * cap);
    int counts[M], lens[M], prefix[M], base[M];
    Row rows[M];
    unsigned long long hits = 0;
    for (int t = 0; t < cap + 65; ++t) {
        const int size = t <= cap ? 1 : M;
        const int layer = t <= cap ? 0 : t % 8;
        if (t == 1536 || t == cap + 32) {
            for (int i = 0; i < 4; ++i) bump(tags.data(), i);
            for (auto& b : kv) b ^= 0x5a;
        }
        for (int m = 0; m < size; ++m) {
            const int slot = m / 4;
            rows[m] = {slot, 2900, m % 4 == 0};
            counts[m] = size == 1 ? t : int(rng() % 2300) - 20;
            lens[m] = size == 1 ? 3000 : int(rng() % 5000);
            prefix[m] = 128;
            base[m] = 128 + slot * 4000;
            for (int k = 0; k < cap; ++k)
                idx[m * cap + k] = k % 5 == 0 ? 256 * (k % 12) : int(rng() % 3100) - 4;
        }
        if (size > 1) {
            lens[1] = lens[0];
            counts[1] = counts[0];
            std::copy_n(idx.begin(), cap, idx.begin() + cap);
        }
        const Gather g{size > 1 && t % 7 == 0 ? nullptr : idx.data(),
                       size > 1 && t % 5 == 0 ? nullptr : counts, lens,
                       t % 3 ? prefix : nullptr, base, n, size, cap};
        const int bytes = size * cap * 256;
        std::fill_n(out.begin(), bytes, 0xab);
        std::fill_n(expected.begin(), bytes, 0xab);
        int valid = 0;
        for (int m = 0; m < size; ++m) {
            const bool sparse = lens[m] > cap && g.idx;
            const int count = sparse ? (g.counts ? std::min(cap, counts[m]) : cap) : lens[m];
            for (int k = 0; k < cap && k < count; ++k) {
                const int e = m * cap + k;
                const int p = sparse ? idx[e] : k;
                const int a = g.prefix && p >= prefix[m] ? base[m] + (p - prefix[m]) : p;
                if (p < 0 || p >= lens[m] || a < 0 || a >= n) continue;
                std::memcpy(&expected[e * 256], &kv[a * 256], 256);
                ++valid;
            }
        }
        const Stats s = reference(layout, tags.data(), data.data(), layer, rows, g,
                                  kv.data(), out.data());
        CHECK(std::memcmp(out.data(), expected.data(), bytes) == 0);
        CHECK(s.hits + s.misses == static_cast<unsigned>(valid));
        if (t == 1536 || t == cap + 32) CHECK(!s.hits);
        hits += s.hits;
    }
    CHECK(hits > 0);
    std::printf("memcmp PASS sets=%d hits=%llu counts=0..2048\n", layout.sets, hits);
}

static void rewrite() {
    // Both rows select the same physical pair. Only position zero is committed.
    int lens[] = {2, 2};
    Row rows[] = {{0, 1, true}, {0, 1, false}};
    const Gather g{nullptr, nullptr, lens, nullptr, nullptr, 0, 2, 2};
    std::vector<Set> tags(tight.sets);
    tags[0].slot_gen = 1;
    Bytes data(tight.sets * 4096), kv(512, 1), out(1024);
    auto run = [&] {
        const auto stats = reference(tight, tags.data(), data.data(), 0, rows, g,
                                     kv.data(), out.data());
        for (int i : {0, 512}) CHECK(std::memcmp(out.data() + i, kv.data(), 512) == 0);
        return stats.hits;
    };
    CHECK(run() == 0);
    kv[300] = 2;
    CHECK(run() == 2);
    rows[1].slot = -1;
    CHECK(run() == 1);
    bump(tags.data(), 0);
    kv[1] = 3;
    CHECK(run() == 0);
    std::fill(out.begin(), out.end(), 0);
    CHECK(reference(DeltaKv2QLayout({}), nullptr, nullptr, 0, rows, g,
                    kv.data(), out.data()).misses == 4);
    CHECK(std::memcmp(out.data(), kv.data(), 512) == 0);
}

static void policy() {
    Set tags[4]{};
    auto& set = tags[0];
    set.slot_gen = 1;
    CHECK(set.admit(1, 0, 0) == 0);
    CHECK(set.admit(1, 1, 1) == 1);
    CHECK(set.admit(1, 2, -1) == 2);
    CHECK(set.admit(1, 2, -1) == 8);
    for (int i = 3; i < 100; ++i) set.admit(1, i, -1);
    CHECK(set.find(1, 0) == 0 && set.find(1, 1) == 1 && set.find(1, 2) == 8);
    CHECK(set.find(1, 65536) < 0 && set.admit(1, 65536, 0) < 0);
    bump(tags, 1);
    CHECK(set.find(set.slot_gen, 2) == 8);
    set.slot_gen = UINT32_MAX;
    bump(tags, 0);
    bump(tags, 0);
    CHECK(!set.slot_gen && set.find(set.slot_gen, 2) < 0);
}

// A 256K context. Each step samples one third of the pinned positions,
// a Zipf(1) working set without replacement and a disjoint sequential scan.
static void simulate() {
    constexpr int n = 262144, cap = 2048, steps = 120;
    std::mt19937 rng(142);
    std::vector<double> weights(4096);
    for (int i = 0; i < 4096; ++i) weights[i] = 1.0 / (i + 1);
    std::discrete_distribution<int> zipf(weights.begin(), weights.end());
    std::vector<Set> tags(tight.count());
    tags[0].slot_gen = 1;
    Bytes data(tight.bytes() - tight.tag_bytes()), kv(n * 256), out(cap * 256);
    std::list<int> lru;
    std::unordered_map<int, std::list<int>::iterator> pos;
    int scan = 8192, lru_hits = 0, hits = 0;
    for (int t = 0; t < steps; ++t) {
        std::vector<int> idx;
        for (int j = t % 3; j < 256; j += 3) {
            idx.push_back(j);
            idx.push_back(n - 256 + j);
        }
        std::vector<bool> used(4096);
        while (idx.size() < 1152) {
            const int j = zipf(rng);
            if (!used[j]) idx.push_back(1024 + j);
            used[j] = true;
        }
        while (idx.size() < cap) idx.push_back(scan++);
        for (int p : idx) {
            if (pos.contains(p)) {
                ++lru_hits;
                lru.erase(pos.at(p));
            } else if (pos.size() == 4096) {
                pos.erase(lru.back());
                lru.pop_back();
            }
            lru.push_front(p);
            pos[p] = lru.begin();
        }
        const Row row{0, n, true};
        const Gather g{idx.data(), nullptr, &n, nullptr, nullptr, n, 1, cap};
        hits += reference(tight, tags.data(), data.data(), 0, &row, g,
                          kv.data(), out.data()).hits;
    }
    constexpr double total = cap * steps;
    std::printf("[SIM] 2Q=%d/%.0f %.8f LRU=%d/%.0f %.8f\n",
                hits, total, hits / total, lru_hits, total, lru_hits / total);
    CHECK(hits > lru_hits && hits / total > 0.2645077589);
}

int main() {
    rewrite();
    policy();
    parity(tight);
    parity(DeltaKv2QLayout({true, 8192}));
    simulate();
}
