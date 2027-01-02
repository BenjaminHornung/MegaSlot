#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace hf::nemochonk::w142b {
#if defined(__CUDACC__) || defined(__HIPCC__)
#define W142B_HD __host__ __device__
#else
#define W142B_HD
#endif

struct DeltaKv2QConfig {
    bool enabled = false;
    int C_entries = 4096;
};

struct DeltaKv2QLayout {
    int sets;
    static constexpr int layers = 8, slots = 4, ways = 16;
    static constexpr int anchor = 2, fifo = 6, hot = ways - anchor - fifo;
    constexpr explicit DeltaKv2QLayout(DeltaKv2QConfig c)
        : sets(c.enabled && (c.C_entries == 4096 || c.C_entries == 8192)
                   ? c.C_entries / ways : 0) {}
    constexpr int count() const { return sets * layers * slots; }
    constexpr std::size_t tag_bytes() const { return count() * 64u; }
    constexpr std::size_t bytes() const { return count() * ways * 260u; }
};

// Each set owns 16 contiguous rows. Low address bits are implicit in the set.
// The first four sets also house the independent slot generation words.
struct alignas(16) Set {
    std::uint32_t slot_gen, epoch, valid, next_fifo, next_hot;
    std::uint16_t key[16];

    W142B_HD int find(std::uint32_t gen, unsigned q) const {
        if (!gen || epoch != gen || q > 65535u) return -1;
        for (int i = 0; i < 16; ++i)
            if ((valid & (1u << i)) && key[i] == q) return i;
        return -1;
    }

    // Only the root admits. Sink and recent positions have separate reserved
    // ways. A second reference in A1 moves into Am, which scans cannot evict.
    W142B_HD int admit(std::uint32_t gen, unsigned q, int pin) {
        if (!gen || q > 65535u) return -1;
        if (epoch != gen) {
            epoch = gen;
            valid = next_fifo = next_hot = 0;
        }
        const int old = find(gen, q);
        int dst = pin;
        if (pin >= 0) {
            if (old == pin) return -1;
        } else if (old < 0) {
            dst = 2 + next_fifo;
            next_fifo = (next_fifo + 1) % 6;
        } else if (old >= 2 && old < 8) {
            dst = 8 + next_hot;
            next_hot = (next_hot + 1) % 8;
        } else {
            return -1;
        }
        if (old >= 0) valid &= ~(1u << old);
        key[dst] = static_cast<std::uint16_t>(q);
        valid |= 1u << dst;
        return dst;
    }
};
static_assert(sizeof(Set) == 64);

// One descriptor per flat row. Slot IDs must remain stable across reordering.
// committed is an immutable logical prefix, excluding speculative writes.
// Unmapped slots bypass the cache. Use one root per active slot.
struct Row {
    int slot, committed;
    bool root;
};
struct Gather {
    const std::int32_t *idx, *counts, *lens, *prefix, *base;
    int row_cap, M, cap;

    W142B_HD int physical(int m, int k, int& p) const {
        const int n = lens[m];
        const bool sparse = n > cap && idx;
        if (k >= cap || k >= (sparse ? (counts ? counts[m] : cap) : n)) return -1;
        p = sparse ? idx[m * cap + k] : k;
        if (p < 0 || p >= n) return -1;
        const auto phys = prefix && base && p >= prefix[m]
            ? static_cast<std::int64_t>(base[m]) + p - prefix[m] : p;
        return phys >= 0 && phys <= 2147483647 && (row_cap <= 0 || phys < row_cap)
            ? static_cast<int>(phys) : -1;
    }
};
W142B_HD inline int anchor_way(int p, int committed, int sets) {
    return p < sets ? 0 : (p >= committed - sets ? 1 : -1);
}
// Zero permanently bypasses after wrap until a full metadata init.
W142B_HD inline void bump(Set* tags, int slot) {
    if (tags[slot].slot_gen) ++tags[slot].slot_gen;
}
#undef W142B_HD

struct Stats { unsigned long long hits = 0, misses = 0; };

// Caller supplies zeroed tags with the four slot_gen words initialized to one.
inline Stats reference(DeltaKv2QLayout layout, Set* tags, std::uint8_t* data,
                       int layer, const Row* rows, Gather g,
                       const std::uint8_t* kv, std::uint8_t* stash) {
    Stats stats;
    const int sets = layout.sets;
    for (int phase = 0; phase < 2; ++phase) {
        for (int m = 0; m < g.M; ++m) {
            const auto row = rows[m];
            const bool mapped = sets && unsigned(row.slot) < 4;
            if (phase && (!mapped || !row.root)) continue;
            for (int k = 0; k < g.cap; ++k) {
                int p = 0;
                const int a = g.physical(m, k, p);
                if (a < 0) continue;
                auto* out = stash + (m * g.cap + k) * 256;
                if (!mapped) {
                    ++stats.misses;
                    std::memcpy(out, kv + std::size_t(a) * 256, 256);
                    continue;
                }
                const auto gen = tags[row.slot].slot_gen;
                const int s = (layer * 4 + row.slot) * sets + a % sets;
                auto* group = data + s * 4096;
                if (!phase) {
                    const int w = p < row.committed ? tags[s].find(gen, a / sets) : -1;
                    if (w >= 0) ++stats.hits;
                    else ++stats.misses;
                    std::memcpy(out, w >= 0 ? group + w * 256 : kv + std::size_t(a) * 256, 256);
                } else if (p < row.committed) {
                    const int w = tags[s].admit(gen, a / sets, anchor_way(p, row.committed, sets));
                    if (w >= 0) std::memcpy(group + w * 256, out, 256);
                }
            }
        }
    }
    return stats;
}
} // namespace hf::nemochonk::w142b
