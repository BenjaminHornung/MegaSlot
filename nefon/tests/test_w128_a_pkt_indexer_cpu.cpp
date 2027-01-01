#include "nemochonk_w128_a_pkt_indexer.hpp"
#include "nemochonk_w111_b4_turbo.hpp"
#include "settings_registry.hpp"

#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <map>
#include <set>

using namespace hf::nemochonk;
using namespace hf::nemochonk::w128a;

static void policy() {
    int32_t lengths[16];
    std::fill_n(lengths, 16, 2048);
    constexpr size_t bytes = 17 * 2048 * 8;
    for (int mask = 0; mask < 32; ++mask)
        assert(b4_pkt_indexer_eligible(mask & 1, mask & 2, mask & 4, mask & 8, mask & 16,
                                     16, lengths, bytes, 2048, 4096) == (mask == 15));
    auto ok = [&](int m, size_t n) {
        return b4_pkt_indexer_eligible(true, true, true, true, false, m, lengths, n, 2048, 4096);
    };
    assert(!ok(1, bytes) && ok(2, bytes) && !ok(17, bytes) && !ok(16, bytes - 1));
    lengths[15] = 2047;
    assert(!ok(16, bytes));
    std::fill_n(lengths, 16, 2047);
    assert(ok(16, bytes));
    std::set<std::string_view> names;
    constexpr auto flag = "NEFON_B4_PKT_DRIVEN_INDEXER";
    for (const auto& s : hf::settings::registry()) {
        assert(names.insert(s.name).second);
        if (std::string_view(s.name) == flag) assert(std::string_view(s.default_value) == "0");
    }
    assert(names.contains(flag));
    std::printf("registry=%zu duplicate=0 default=0\n", names.size());
}

static void layouts(int low, int choices) {
    std::map<int, std::set<uint64_t>> before, after;
    int legal = 0;
    for (int i = 0; i < choices * choices * choices * choices; ++i) {
        int n = i, m = 0;
        uint64_t legacy = 0;
        for (int b = 0; b < 4; ++b) {
            const int dk = low + n % choices;
            n /= choices;
            for (int r = 0; r <= dk; ++r, ++m)
                if (m < 16) legacy |= uint64_t(12 + b) << (4 * m);
        }
        if (m > 16) continue;
        ++legal;
        before[m].insert(legacy);
        for (int h = 0; h <= 1; ++h) {
            for (int bits = 0; bits < 64; ++bits) {
                const auto k = collapsed_perm_key(bits & 1, h, bits & 2, bits & 4,
                                                  bits & 8, (bits & 16) ? 0x10000 : 0, bits & 32);
                const bool safe = (bits & 57) == 33 && (bits & 6) != 2;
                assert(k == (safe ? uint64_t(1 + h) : 0));
                if (safe && h) after[m].insert(k);
            }
        }
    }
    int distinct = 0;
    std::printf("dk=%d..%d", low, low + choices - 1);
    for (const auto& [m, keys] : before) {
        distinct += int(keys.size());
        assert(after[m].size() == 1);
        std::printf(" M%d=%zu->1", m, keys.size());
    }
    assert(distinct == legal && legal == (choices == 2 ? 16 : choices == 3 ? 81 : 221));
    std::printf(" legal=%d\n", legal);
}

// Synthetic INT4-128 rows, power-of-two scales, four signed head weights.
// Cache recurring scores to make long-context sanitizer runs practical.
static float score(int slot, int j, int row) {
    float head[4]{};
    for (int h = 0; h < 4; ++h) {
        float lane[32]{};
        for (int l = 0; l < 32; ++l) {
            for (int d = 4*l + 3; d >= 4*l; --d) {
                const unsigned nib = ((unsigned(j + 17 * slot) * (d + 3) ^ (j >> 3) ^ d) & 15u);
                const float k = (float(nib) - 7.5f) * (1 << (l / 8));
                const float q = float((row + h * d + d * d) % 13 - 6) / 8;
                lane[l] = std::fma(q, k, lane[l]);
            }
        }
        for (int s = 16; s; s /= 2)
            for (int l = 0; l < s; ++l) lane[l] += lane[l+s];
        head[h] = std::max(0.f, lane[0]);
    }
    return std::fma(-0.5f, head[0], std::fma(0.25f, head[1], std::fma(1.f, head[2], -head[3])));
}

using Pair = std::pair<uint32_t, int>; // descending sortable bits, ascending token ID
constexpr int K = 2048;
static void select(std::vector<Pair>& v) {
    if (v.size() > K) {
        std::nth_element(v.begin(), v.begin() + K, v.end(), std::greater<Pair>());
        v.resize(K);
    }
}
static void parity(std::array<int,4> order, int p) {
    constexpr int stride = 2097152;
    constexpr int len[] = {8192, 68*1024, 183*1024, 240*1024};
    int32_t base[16], lens[16], last[16];
    int M = 0;
    for (int b : order) {
        for (int r = 0; r <= b + 1; ++r, ++M) {
            base[M] = b * stride;
            lens[M] = len[b] + r;
            last[M] = lens[M] - 1;
        }
    }
    w111::B4SlabIdxRun runs[16];
    const int count = w111::plan_b4_slab_indexer_runs(base, lens, last, M, 8, runs, 16);
    assert(count == 4);
    for (int i = 0; i < count; ++i) {
        const auto& run = runs[i];
        for (int r = 0; r < run.count; ++r) {
            const int m = run.start + r;
            const int bound = last[run.start] + r + 1;
            const size_t addr = size_t(base[m]) * 72;
            assert(addr == size_t(run.slot_phys_base) * 72);
            std::array<uint32_t,512> keys{};
            for (int j = 0; j < 512; ++j) {
                uint32_t bits = std::bit_cast<uint32_t>(score(int(addr / (stride * 72)), j, m));
                keys[j] = bits ^ ((bits >> 31) ? ~0u : 0x80000000u);
            }
            // Force the last legal token to win and make an off-by-one visible.
            auto pair = [&](int j) { return Pair{j >= bound-1 ? 0xff800000u : keys[j % 512], -j}; };
            std::vector<Pair> ref, pkt, part;
            for (int j = 0; j < bound; ++j) ref.push_back(pair(j));
            std::partial_sort(ref.begin(), ref.begin()+K, ref.end(), std::greater<Pair>());
            ref.resize(K);
            const int seq = last[m] + 1;
            const int tiles = (seq + 63) / 64;
            for (int x = 0; x < p; ++x) {
                part.clear();
                for (int j = tiles*x/p*64; j < std::min(seq, tiles*(x+1)/p*64); ++j)
                    part.push_back(pair(j));
                select(part);
                pkt.insert(pkt.end(), part.begin(), part.end());
            }
            select(pkt);
            std::sort(pkt.begin(), pkt.end(), std::greater<Pair>());
            assert(pkt == ref && int(pkt.size()) == std::min(seq, K));
        }
    }
}

int main() {
    policy();
    layouts(2, 2);
    layouts(1, 3);
    layouts(1, 4);
    parity({3, 0, 2, 1}, 192);
    parity({1, 3, 0, 2}, 1);
    parity({2, 1, 3, 0}, 7);
    std::puts("PASS packet vs planner canonical score bits, token IDs and counts");
}
