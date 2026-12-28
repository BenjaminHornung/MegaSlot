// Native-Linux pack / C: runs the phases of dsa_eu_bitmap_union_kernel lane by lane on the CPU and compares them with the
// CPU reference of the sort-based union (exact_union_run_cpu).
#include "nemochonk_bitmap_union.hpp"
#include "nemochonk_exact_union.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <set>
#include <vector>

using namespace hf::nemochonk;
static int g_fail = 0;
static long g_checks = 0;
#define CHECK(c, ...) do { ++g_checks; if (!(c)) { if (g_fail++ < 10) { std::printf("FAIL %d: ", __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } } while (0)

static void run(const bmu::Args& a, int n_tiles, std::mt19937& rng) {
    std::vector<int> tiles(size_t(n_tiles), 0), lane(bmu::kLanes);
    for (int i = 0; i < n_tiles; ++i) tiles[size_t(i)] = i;
    std::shuffle(tiles.begin(), tiles.end(), rng);          // no order between workgroups is assumed
    for (int i = 0; i < bmu::kLanes; ++i) lane[size_t(i)] = i;
    auto s = std::make_unique<bmu::Lds>();
    std::vector<uint32_t> add(bmu::kLanes);
    for (int tile : tiles) {
        std::shuffle(lane.begin(), lane.end(), rng);        // nor between lanes inside a phase
        std::memset(static_cast<void*>(s.get()), 0xA5, sizeof(bmu::Lds));  // LDS starts undefined
        for (int t : lane) bmu::phase_clear(*s, t);
        for (int t : lane) bmu::phase_mark(*s, a, tile, n_tiles, t);
        for (int t : lane) bmu::phase_count(*s, t);
        for (int off = 1; off < bmu::kLanes; off <<= 1) {
            for (int t : lane) add[size_t(t)] = bmu::phase_scan_read(*s, t, off);
            for (int t : lane) bmu::phase_scan_add(*s, t, add[size_t(t)]);
        }
        for (int t : lane) bmu::phase_rank(*s, t);
        for (int t : lane) bmu::phase_emit(*s, a, tile, n_tiles, t);
    }
}

int main() {
    std::mt19937 rng(7);
    long gaps_seen = 0, dense_cases = 0;
    for (int trial = 0; trial < 700; ++trial) {
        const int M = 1 + int(rng() % 11);
        const int Ks[] = {8, 64, 299, 1027, 2048, 4096};
        const int K = Ks[rng() % 6];
        const int caps[] = {4096, 65536, 262144, 262145, 524288, 1048576, 8388608};
        const int cap = caps[rng() % 7];
        const int past = int(rng() % unsigned(std::max(1, cap - M)));
        const int N = M * K, mode = int(rng() % 5);
        std::vector<int32_t> topk(static_cast<size_t>(N)), counts(static_cast<size_t>(M));
        for (int m = 0; m < M; ++m) {
            const int len = past + m + 1;
            counts[size_t(m)] = rng() % 3 == 0 ? int(rng() % unsigned(K + 1)) : rng() % 3 == 0 ? int(rng() % 9) : K;
            for (int j = 0; j < K; ++j) {
                int p = mode == 0 ? int(rng() % unsigned(len))                                    // scattered
                      : mode == 1 ? std::max(0, len - 1 - int(rng() % 3000))                      // recent rows
                      : mode == 2 ? int(rng() % unsigned(std::min(len, 5000)))                    // heavy overlap
                      : mode == 4 ? std::max(0, len + 1 - int(rng() % 4))                         // around the row limit
                                  : (rng() % 5 ? std::max(0, len - 1 - int(rng() % 600)) : int(rng() % unsigned(len)));
                if (rng() % 50 == 0) p = -1 - int(rng() % 3);
                if (rng() % 50 == 0) p = len + int(rng() % 5);                                    // not in the sequence yet
                topk[size_t(m * K + j)] = p;
            }
            if (rng() % 2) std::sort(topk.begin() + m * K, topk.begin() + (m + 1) * K);
        }
        const int32_t* cnt = (rng() % 4) ? counts.data() : nullptr;
        const int T = bmu::tiles(cap);
        std::vector<int32_t> uniq(static_cast<size_t>(N), 0x7EEEEEEE), remap(static_cast<size_t>(N), 0x7EEEEEEE);
        int32_t n_slots = -7;
        run({topk.data(), cnt, past, M, K, uniq.data(), remap.data(), &n_slots}, T, rng);
        const auto ref = exact_union_run_cpu(topk.data(), cnt, past, M, K, cap);
        if (T == 1) {                                        // one tile: identical output
            ++dense_cases;
            CHECK(n_slots == ref.union_count, "count %d vs %d", n_slots, ref.union_count);
            for (int i = 0; i < ref.union_count; ++i) CHECK(uniq[size_t(i)] == ref.unique_pos[size_t(i)], "trial %d slot %d", trial, i);
            for (int i = 0; i < N; ++i) CHECK(remap[size_t(i)] == ref.remapped_topk[size_t(i)], "trial %d remap %d", trial, i);
        } else {                                             // several tiles: same rows, gaps allowed
            CHECK(n_slots >= ref.union_count && n_slots <= N, "slots %d union %d N %d", n_slots, ref.union_count, N);
            std::vector<int32_t> rows;
            for (int i = 0; i < n_slots; ++i) {
                CHECK(uniq[size_t(i)] == -1 || (uniq[size_t(i)] >= 0 && uniq[size_t(i)] < cap), "slot %d holds %d", i, uniq[size_t(i)]);
                if (uniq[size_t(i)] >= 0) rows.push_back(uniq[size_t(i)]); else ++gaps_seen;
            }
            CHECK(rows == ref.unique_pos, "trial %d: row set differs (%zu vs %d)", trial, rows.size(), ref.union_count);
            for (int i = 0; i < N; ++i) {
                const int r = ref.remapped_topk[size_t(i)];
                if (r < 0) CHECK(remap[size_t(i)] == -1, "trial %d: invalid entry %d mapped to %d", trial, i, remap[size_t(i)]);
                else CHECK(remap[size_t(i)] >= 0 && remap[size_t(i)] < n_slots && uniq[size_t(remap[size_t(i)])] == topk[size_t(i)],
                           "trial %d: entry %d reads the wrong row", trial, i);
            }
        }
        for (int i = n_slots; i < N; ++i) CHECK(uniq[size_t(i)] == 0x7EEEEEEE, "trial %d: write beyond the last slot", trial);
    }
    std::printf("%s: %ld checks, %d failures (%ld single-tile cases, %ld gap slots seen, %zu B of LDS)\n",
                g_fail ? "FAIL" : "PASS", g_checks, g_fail, dense_cases, gaps_seen, sizeof(bmu::Lds));
    return g_fail ? 1 : 0;
}
