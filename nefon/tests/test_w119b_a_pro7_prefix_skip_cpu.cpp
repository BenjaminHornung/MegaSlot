#include "nemochonk_w119_pro7_prefix_skip.hpp"
#include <array>
#include <cstdio>
#include <numeric>

using hf::Hash128;
using namespace hf::nemochonk::w119b;

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); return 1; } } while (0)

// Deterministic chain fixture. The engine supplies hf::blake3_128_chain.
static Hash128 step(Hash128 h, const int64_t* ids, int n) {
    for (int i = 0; i < n; ++i) h.lo = (h.lo ^ uint64_t(ids[i])) * 1099511628211ULL;
    return h;
}

int main() {
    constexpr uint32_t rows = 432384, block = ResidentPrefix::block;
    constexpr Hash128 seed{7, 9};
    std::vector<int64_t> ids(rows + 37);
    std::iota(ids.begin(), ids.end(), int64_t{1});
    std::array<uint32_t, 8> synced;
    synced.fill(rows);
    std::vector<Hash128> hashes;
    auto restore = [&] {
        hashes.clear();
        Hash128 h = seed;
        for (size_t i = 0; i + block <= ids.size(); i += block) {
            h = step(h, ids.data() + i, block);
            hashes.push_back(h);
        }
    };
    restore();
    ResidentPrefix tracker;
    auto match = [&](uint32_t slot = 0, uint64_t epoch = 5) {
        return tracker.match(slot, epoch, synced, rows, hashes, [](size_t) { return true; });
    };
    tracker.stage(0, 5, seed, ids, true, step);
    tracker.finish(0);
    CHECK(!tracker.available() && match() == 0);
    CHECK(!tracker.hits && !tracker.saved && !tracker.fallbacks);

    tracker.enabled = true;
    tracker.stage(0, 5, seed, std::span(ids).first(4096), true, step);
    CHECK(match() == 4096);
    tracker.stage(0, 5, seed, ids, false, step);
    CHECK(match() == rows && ids.size() - match() == 37);
    tracker.finish(match());
    CHECK(tracker.hits == 1 && tracker.saved == rows);
    synced.back() -= 1;
    CHECK(match() == rows - block);
    synced.back() = 0;
    CHECK(match() == 0);
    synced.back() = rows;
    CHECK(match(1) == 0 && match(0, 6) == 0);
    ids[100 * block + 7] ^= 1;
    restore();
    CHECK(match() == 100 * block);
    ids[100 * block + 7] ^= 1;
    restore();
    CHECK(tracker.match(0, 5, synced, rows, hashes, [](size_t b) { return b != 100; }) == 0);
    tracker.invalidate(); // truncate/reset must revoke even if frontiers later regrow
    tracker.stage(0, 5, seed, ids, false, step);
    CHECK(match() == 0);
    tracker.finish(0);
    CHECK(tracker.fallbacks == 1);
    tracker.stage(1, 6, seed, ids, true, step);
    CHECK(match(1, 6) == rows && match(0, 6) == 0);

    // Two layers, block 1 of 3, different KV/index strides and nonzero offsets.
    std::array<uint8_t, 24> kv{};
    std::array<uint8_t, 12> idx{};
    std::array<uint8_t, 12> payload{1,2,3,4,5,6,7,8,9,10,11,12};
    std::copy_n(payload.begin(), 4, kv.begin() + 4);
    std::copy_n(payload.begin() + 4, 4, kv.begin() + 16);
    std::copy_n(payload.begin() + 8, 2, idx.begin() + 2);
    std::copy_n(payload.begin() + 10, 2, idx.begin() + 8);
    auto same = [&] { return same_block(payload, 1, 2, kv.data(), 12, 4, idx.data(), 6, 2); };
    CHECK(same());
    ++idx[9];
    CHECK(!same());
    --idx[9];
    ++kv[16];
    CHECK(!same());
    std::puts("PASS warm=432384 tail=37 mutation=25600 frontier epoch slot reset KV/Idx default-off");
}
