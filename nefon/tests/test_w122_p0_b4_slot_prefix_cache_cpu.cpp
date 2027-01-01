// CPU-only. Model recurrent lanes with deterministic integers and use the real
// disk reader/writer, slot offsets, selection policy and W120 depth guard.
#include "nemochonk_slot_prefix.hpp"
#include "prefix_disk_spill.hpp"
#include <array>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <unordered_map>
#include <unistd.h>

namespace hf {
struct PrefixDiskSpillTestAccess {
    static auto kv(PrefixDiskSpill& d, Hash128 h) { return d.kv_path(h); }
    static auto state(PrefixDiskSpill& d, Hash128 h) { return d.state_path(h); }
};
}

namespace sp = hf::nemochonk::slot_prefix;
using hf::Hash128;
using hf::PrefixDiskSpill;
using hf::PrefixDiskSpillTestAccess;
using State = std::array<uint64_t, 4>; // GDP, conv, V4 GDP, V4 conv
using Wire = std::array<uint8_t, 3 * sp::block>;
using Prompt = std::vector<int64_t>;

static Prompt prompt(int agent, int n) {
    Prompt ids(n);
    for (int i = 0; i < n; ++i) ids[i] = agent * 1000000 + i;
    return ids;
}

static auto keys(const Prompt& ids) {
    return sp::hashes({42, 17}, ids.data(), int(ids.size()), [](Hash128 h, const int64_t* p, int n) {
        return Hash128{h.lo ^ hf::PrefixDiskSpill::compute_payload_checksum(p, n * sizeof(*p)), h.hi + 1};
    });
}

struct Bank {
    int cap;
    int depth = 0;
    std::vector<uint8_t> rows;
    std::array<State, 4> states{};
    explicit Bank(int stride) : cap(stride), rows(12 * stride, 0xcc) {}

    void forward(int slot, const Prompt& p, int start, int end) {
        sp::Scope scope(depth);
        auto& state = states[slot];
        if (!start) state = {};
        for (int i = start; i < end; ++i) {
            assert(depth > 0 && i < cap);
            for (int k = 0; k < 4; ++k)
                state[k] = state[k] * (131 + k) + uint64_t(p[i]) + k;
            for (int l = 0; l < 3; ++l)
                rows[(4 * l + slot) * cap + i] = uint8_t(state[l] >> 9);
        }
    }

    void transfer(int slot, int b, Wire& wire, bool restore, bool solo) {
        size_t cursor = 0;
        // Independent, contiguous solo reference, two KV layers and one index.
        if (solo) {
            assert(slot == 0);
            for (int l = 0; l < 3; ++l) {
                auto* plane = rows.data() + l * 4 * cap + b * sp::block;
                auto* part = wire.data() + l * sp::block;
                std::memcpy(restore ? plane : part, restore ? part : plane, sp::block);
            }
            return;
        }
        for (int layers : {2, 1}) {
            auto* base = rows.data() + (layers == 2 ? 0 : 8 * cap);
            sp::plane(slot, cap, b, layers, 4 * cap, 1, cursor, wire.size(),
                [&](size_t offset, size_t pos, size_t bytes) {
                    assert(depth > 0);
                    auto* a = base + offset;
                    auto* z = wire.data() + pos;
                    std::memcpy(restore ? a : z, restore ? z : a, bytes);
                });
        }
        assert(cursor == wire.size());
    }

    Bank spill() const {
        Bank paged(262144);
        paged.states = states;
        for (int l = 0; l < 3; ++l)
            for (int slot = 0; slot < 4; ++slot) {
                const int ix = 4 * l + slot;
                std::memcpy(&paged.rows[ix * paged.cap], &rows[ix * cap], cap);
            }
        return paged;
    }

    void same(const Bank& other) const {
        assert(states == other.states && rows == other.rows && depth == 0);
    }
};

struct Cache {
    PrefixDiskSpill disk;
    std::unordered_map<Hash128, Wire, hf::Hash128Hasher> ram;
    int reads = 0;

    void save(Bank& bank, int s, const Prompt& p, bool solo = false) {
        sp::Scope guard(bank.depth);
        const int n = sp::boundary(int(p.size()));
        bank.forward(s, p, 0, n);
        const auto h = keys(p);
        for (int b = 0; b < int(h.size()); ++b) {
            Wire wire{};
            bank.transfer(s, b, wire, false, solo);
            PrefixDiskSpill::KvDiskMeta m{};
            m.prefix_tokens = (b + 1) * sp::block;
            if (b % 2) ram[h[b]] = wire;
            else assert(disk.enqueue_kv(h[b], m, wire.data(), wire.size()));
        }
        PrefixDiskSpill::StateDiskMeta m{};
        m.prefix_tokens = n;
        assert(disk.enqueue_state(h.back(), m, &bank.states[s], sizeof(State)));
        bank.forward(s, p, n, int(p.size()));
    }

    int restore(Bank& bank, int s, const Prompt& p, bool enabled = true, bool solo = false, int shared = 0) {
        sp::Scope guard(bank.depth);
        const auto h = keys(p);
        const int n = sp::deepest(enabled, int(p.size()), shared, [&](int b) {
            ++reads;
            return disk.has_state(h[b]);
        });
        if (!n) return 0;
        State state{};
        PrefixDiskSpill::StateDiskMeta sm{};
        if (!disk.read_state(h[n / sp::block - 1], &state, sizeof(state), &sm) || sm.prefix_tokens != n) return 0;
        for (int b = 0; b < n / sp::block; ++b) {
            Wire wire{};
            if (ram.count(h[b])) wire = ram.at(h[b]);
            else if (!disk.read_kv(h[b], wire.data(), wire.size())) return 0;
            bank.transfer(s, b, wire, true, solo);
        }
        bank.states[s] = state;
        return n;
    }
};

int main() {
    namespace fs = std::filesystem;
    char path[] = "./w122-cache-XXXXXX";
    assert(mkdtemp(path));
    Cache c;
    assert(c.disk.init(path, 64ULL << 20, sizeof(Wire), sizeof(State), 3, 122));
    for (int cap : {32768, 262144}) {
        Bank source(cap), actual(cap), expected(cap);
        const int lengths[] = {52684, 68551, 100049, 149901};
        std::array<Prompt, 4> turns;
        for (int s = 0; s < 4; ++s) {
            const int len = cap == 32768 ? 20001 + s * 3000 : lengths[s];
            const int agent = s + cap / 32768;
            c.save(source, s, prompt(agent, len));
            turns[s] = prompt(agent, len + 47);
        }
        assert(c.disk.flush());
        for (int s : {1, 2, 3, 0}) {
            const auto& p = turns[(s + 1) % 4];
            const int n = c.restore(actual, s, p, true, false, 1024);
            assert(n == sp::boundary(int(p.size()) - 47));
            if (cap > 32768) assert(size_t(n) * 100 >= 99 * p.size());
            actual.forward(s, p, n, int(p.size()));
            expected.forward(s, p, 0, int(p.size()));
            actual.same(expected);
            std::printf("stride=%d slot=%d reused=%d/%zu exact\n", cap, s, n, p.size());
        }
        if (cap == 32768) {
            // Migrate a live cohort and restore across the old hot boundary.
            const auto long_turn = prompt(77, 68129);
            auto migrated = actual.spill();
            auto reference = expected.spill();
            Bank writer(262144);
            c.save(writer, 2, long_turn);
            assert(c.disk.flush());
            const int hit = c.restore(migrated, 3, long_turn);
            assert(hit == sp::boundary(int(long_turn.size())));
            migrated.forward(3, long_turn, hit, int(long_turn.size()));
            reference.forward(3, long_turn, 0, int(long_turn.size()));
            migrated.same(reference);
        }
        const int before = c.reads;
        assert(!c.restore(actual, 3, turns[0], false));
        assert(!c.restore(actual, 3, turns[0], true, false, int(turns[0].size())));
        assert(before == c.reads);
        actual.same(expected);

        const auto solo = prompt(32 + cap / 32768, 12345);
        c.save(source, 0, solo, true);
        assert(c.disk.flush());
        for (int s : {2, 0}) {
            const auto& p = s ? solo : turns[1];
            int n = c.restore(actual, s, p, true, s == 0);
            assert(n > 0);
            actual.forward(s, p, n, int(p.size()));
            expected.forward(s, p, 0, int(p.size()));
            actual.same(expected);
        }
        const auto h = keys(solo);
        const auto file = PrefixDiskSpillTestAccess::kv(c.disk, h[6]);
        {
            std::fstream f(file, std::ios::in | std::ios::out | std::ios::binary);
            f.seekg(-1, std::ios::end);
            const int last = f.get();
            assert(last >= 0);
            f.seekp(-1, std::ios::end);
            f.put(char(last ^ 1));
            assert(f.good());
        }
        assert(!c.restore(actual, 1, solo));
        actual.forward(1, solo, 0, int(solo.size()));
        expected.forward(1, solo, 0, int(solo.size()));
        actual.same(expected);
        const auto other_key = keys(turns[2])[sp::boundary(int(turns[2].size()) - 47) / sp::block - 1];
        fs::resize_file(PrefixDiskSpillTestAccess::state(c.disk, other_key), 5);
        assert(!c.restore(actual, 0, turns[2]));
        actual.same(expected);
    }
    c.disk.release();
    fs::remove_all(path);
    std::puts("PASS slot swaps, solo exchange, corrupt KV, truncated state, disabled, CoW and depth");
}
