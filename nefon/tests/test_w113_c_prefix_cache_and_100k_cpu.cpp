#include "nemochonk_cow_prefix_arena.hpp"
#include "nemochonk_ingraph_step0.hpp"
#include "mtp_compose_policy.hpp"
#include "prefix_disk_spill.hpp"
#include <condition_variable>
#include <filesystem>
#include <cstdlib>
#include <thread>

namespace hf::nemochonk {
#include "w113_c_policy.inc"
}
using namespace hf;
using namespace hf::nemochonk;
namespace fs = std::filesystem;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); std::abort(); } } while (0)

static void check_decode() {
    using mtp_compose::allow_v3_aql_bridge_for_step;
    for (bool mapped : {false, true}) {
        const bool copy = w113c::entropy_copy(true, mapped);
        CHECK(allow_v3_aql_bridge_for_step(false, copy, true, true) == mapped);
        CHECK(!allow_v3_aql_bridge_for_step(true, copy, true, true));
        CHECK(!allow_v3_aql_bridge_for_step(false, copy, false, true));
        CHECK(!allow_v3_aql_bridge_for_step(false, copy, true, false));
        CHECK(!w113c::entropy_copy(false, mapped));
    }
    ingraph_step0::EligibilityInput in{};
    in.enabled = in.v_mtp_spec = in.has_ingraph_commit = true;
    in.has_dev_emb = in.has_turbo_v3_ctrl = in.v4_active = in.allow_v4 = true;
    in.past_len = 100479;
    in.max_seq_len = 131072;
    in.regime_at_min_acc = in.regime_at_max_acc = 3;
    in.M = 4;
    CHECK(ingraph_step0::eligible(in));
    in.v4_dh_active = true;
    CHECK(!ingraph_step0::eligible(in));
    in.v4_dh_active = false;
    in.past_len = 131069;
    CHECK(!ingraph_step0::eligible(in));
}

static void check_pressure() {
    // At 8402 common tokens a 256-token chain can only restore through 8192.
    CHECK(8402 / 256 * 256 == w113c::root_tokens);
    CHECK(w113c::small_prefix(16384) && !w113c::small_prefix(16640));
    CHECK(w113c::older_kv(false, 200, true, 1));
    CHECK(!w113c::older_kv(true, 1, false, 200));
    std::vector<cow_prefix::EvictionCandidate> states{{0, 1, 0, true, 1}};
    for (unsigned i = 1; i <= 20; ++i) states.push_back({i, i + 1, 0, false, 1});
    auto order = cow_prefix::plan_eviction_order(states, 12);
    CHECK(order.front().node_id == 1 && order.back().node_id == 0);
    CHECK(order[8].tier == cow_prefix::EvictionTier::RecentTurn);
}

static void check_cow(const fs::path& dir) {
    cow_prefix::CowNvmeSpillStore cow;
    PrefixDiskSpill disk;
    CHECK(cow.init(dir.string(), 113, 0));
    Hash128 key{1, 2}, restored{};
    cow_prefix::CowNvmeSpillStore::BlockMeta meta{};
    meta.prefix_tokens = 256;
    CHECK(cow.write_block_atomic(key, meta, &key, sizeof(key)));
    CHECK(w113c::has_spilled_kv(disk, cow, key));
    CHECK(cow.read_block_verified(key, &restored, sizeof(restored), &meta));
    CHECK(restored == key && meta.prefix_tokens == 256);
    CHECK(!cow.read_block_verified(key, &restored, sizeof(restored) - 1));
    cow_prefix::CowPrefixArena arena;
    arena.configure(true, 400000, 256, 72);
    cow_prefix::CowPrefixContextTag tag{};
    std::vector<Hash128> chain(150000 / 256, key);
    arena.on_reset_preserve_spilled(tag, chain.data(), int(chain.size()), 150000, 131072, 0, false);
    CHECK(arena.block_matches(584, key, tag));
    ++tag.v4_class_id;
    CHECK(!arena.block_matches(584, key, tag));
    --tag.v4_class_id;
    arena.invalidate_from(8192);
    CHECK(arena.block_matches(31, key, tag) && !arena.block_matches(32, key, tag));
    std::vector<int> candidates;
    CHECK(w113c::collect_checkpoints(600, [](int b){ return b != 32; },
          [](int b){ return b == 31 || b == 584; }, candidates));
    CHECK(candidates == std::vector<int>{31});
}

// Eight simultaneous clients, serialized as on the solo engine. Keys stand in
// for token chains. The first 32 blocks are shared, then each client diverges.
// Keep a tiny RAM ring and spill real checked payloads instead of allocating GiB.
static void rotate(const fs::path& dir) {
    PrefixDiskSpill disk;
    cow_prefix::CowNvmeSpillStore cow;
    CHECK(disk.init(dir.string(), 64ULL << 20, sizeof(Hash128), sizeof(Hash128), 0, 113));
    struct Entry { bool shared; uint64_t stamp; };
    std::unordered_map<Hash128, Entry, Hash128Hasher> ram;
    uint64_t clock = 0, total = 0, reused = 0, warm = 0, warm_reused = 0;
    int spills = 0, reads = 0, hits = 0, turn = 0;
    std::mutex mutex;
    std::condition_variable cv;
    auto session = [&](int id) {
        const int start = 150000 + id * 34500;
        auto key = [=](int b) { return Hash128{b < 32 ? 0u : unsigned(id + 1), unsigned(b + 1)}; };
        for (int round = 0; round < 24; ++round) {
            std::unique_lock lock(mutex);
            cv.wait(lock, [&]{ return turn == 8 * round + id; });
            const int n = start + 257 * round;
            const int blocks = (n - 1) / 256;
            std::vector<int> candidates;
            const bool gap = w113c::collect_checkpoints(blocks, [&](int b) {
                return ram.count(key(b)) || w113c::has_spilled_kv(disk, cow, key(b));
            }, [&](int b){ return disk.has_state(key(b)); }, candidates);
            CHECK(!gap);
            const int matched = candidates.empty() ? 0 : candidates.back() + 1;
            if (matched) {
                Hash128 state{};
                PrefixDiskSpill::StateDiskMeta sm{};
                CHECK(disk.read_state(key(matched - 1), &state, sizeof(state), &sm));
                CHECK(state == key(matched - 1) && sm.prefix_tokens == matched * 256);
                ++hits;
            }
            for (int b = 0; b < matched; ++b) {
                if (auto it = ram.find(key(b)); it != ram.end()) {
                    it->second = {w113c::small_prefix(256 * (b + 1)), ++clock};
                } else {
                    Hash128 data{};
                    CHECK(disk.read_kv(key(b), &data, sizeof(data)) && data == key(b));
                    ++reads;
                }
            }
            if (round) {
                CHECK(matched == (n - 257) / 256);
                warm += n;
                warm_reused += matched * 256;
            } else CHECK(matched == (id ? 32 : 0));
            total += n;
            reused += matched * 256;
            for (int b = matched; b < n / 256; ++b) {
                if (ram.size() == 640) {
                    const auto victim = std::min_element(ram.begin(), ram.end(), [](auto& a, auto& b) {
                        return w113c::older_kv(a.second.shared, a.second.stamp, b.second.shared, b.second.stamp);
                    });
                    CHECK(!victim->second.shared);
                    PrefixDiskSpill::KvDiskMeta km{};
                    km.prefix_tokens = int(victim->first.lo) * 256;
                    CHECK(disk.enqueue_kv(victim->first, km, &victim->first, sizeof(Hash128)));
                    ram.erase(victim);
                    ++spills;
                }
                const auto h = key(b);
                ram.emplace(h, Entry{false, ++clock});
                const int pos = (b + 1) * 256;
                if (w113c::capture_root(pos, n) || b + 1 == n / 256) {
                    PrefixDiskSpill::StateDiskMeta sm{};
                    sm.prefix_tokens = pos;
                    CHECK(disk.enqueue_state(h, sm, &h, sizeof(h)));
                }
            }
            if (id > 0 || round > 0) {
                for (int b = 0; b < 32; ++b) CHECK(ram.at(key(b)).shared);
            }
            CHECK(disk.flush());
            ++turn;
            lock.unlock();
            cv.notify_all();
        }
    };
    {
        std::vector<std::jthread> clients;
        for (int i = 0; i < 8; ++i) clients.emplace_back(session, i);
    }
    CHECK(turn == 192 && hits == 191 && reads > 0 && spills > 0);
    CHECK(100 * reused > 95 * total && 100 * warm_reused > 99 * warm);
    std::printf("hits %d/%d, reuse %.3f%%, warm %.3f%%, KV spills %d, reads %d, lost checkpoints 0\n",
                hits, turn, 100.0 * reused / total, 100.0 * warm_reused / warm, spills, reads);
}

int main() {
    check_decode();
    check_pressure();
    char name[] = "w113c-XXXXXX";
    CHECK(mkdtemp(name));
    check_cow(fs::path(name) / "cow");
    rotate(fs::path(name) / "disk");
    fs::remove_all(name);
}
