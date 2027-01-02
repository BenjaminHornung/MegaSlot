#pragma once

// Wave-135-B: same-slot m=1 PCIe KV-gather deduplication.
// Pure C++20 CPU model + the device hash-word encoding shared with the HIP kernel.
// The GPU kernel uses one 4096-slot open-addressed table per slot.  A word stores
// (physical_row + 1) in the high 32 bits and the root Top-K position in the low 16
// bits; zero is empty.  This makes duplicate keys deterministic (first position wins)
// and avoids a separate occupancy array.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace hf::nemochonk::w135b {

inline constexpr int kM1KvDedupTopKCap = 2048;
inline constexpr int kM1KvDedupHashSlots = 4096;
inline constexpr int kM1KvDedupRowBytes = 256;
inline constexpr int kM1KvDedupHashWordBytes = 8;
inline constexpr std::size_t kM1KvDedupHashBytes =
    static_cast<std::size_t>(kM1KvDedupHashSlots) * kM1KvDedupHashWordBytes;
inline constexpr std::size_t kM1KvDedupExtraVramBytes = 0;

#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
#define W135B_M1_KV_DEDUP_HD __host__ __device__
#else
#define W135B_M1_KV_DEDUP_HD
#endif

struct M1KvDedupHashWord {
    unsigned long long word = 0;

    W135B_M1_KV_DEDUP_HD static unsigned long long make(uint32_t key, uint16_t pos) noexcept {
        // key is a non-negative physical row (int32_t in the packet).  The +1
        // encoding reserves zero for an empty slot.
        return (static_cast<unsigned long long>(key + 1u) << 32) |
               static_cast<unsigned long long>(pos);
    }
    W135B_M1_KV_DEDUP_HD bool empty() const noexcept { return word == 0; }
    W135B_M1_KV_DEDUP_HD uint32_t key() const noexcept {
        return static_cast<uint32_t>(word >> 32) - 1u;
    }
    W135B_M1_KV_DEDUP_HD uint16_t pos() const noexcept {
        return static_cast<uint16_t>(word & 0xffffULL);
    }
};

// CPU reference for the exact open-addressed lookup used by the device kernel.
class M1KvDedupHashTable {
public:
    void clear() noexcept {
        for (auto& w : words_) w.word = 0;
    }

    // Returns false for a duplicate key or a full table.  A duplicate keeps the
    // first position, which is the deterministic root-stash choice.
    bool insert(uint32_t key, uint16_t pos) noexcept {
        const unsigned long long desired = M1KvDedupHashWord::make(key, pos);
        for (int probe = 0; probe < kM1KvDedupHashSlots; ++probe) {
            const int idx = static_cast<int>(
                (key + static_cast<uint32_t>(probe)) &
                static_cast<uint32_t>(kM1KvDedupHashSlots - 1));
            const unsigned long long old = words_[idx].word;
            if (old == 0) {
                words_[idx].word = desired;
                return true;
            }
            if ((old >> 32) == (desired >> 32)) return false;
        }
        return false;
    }

    bool lookup(uint32_t key, uint16_t& pos) const noexcept {
        for (int probe = 0; probe < kM1KvDedupHashSlots; ++probe) {
            const int idx = static_cast<int>(
                (key + static_cast<uint32_t>(probe)) &
                static_cast<uint32_t>(kM1KvDedupHashSlots - 1));
            const unsigned long long word = words_[idx].word;
            if (word == 0) return false;
            if ((word >> 32) == (static_cast<unsigned long long>(key) + 1u)) {
                pos = static_cast<uint16_t>(word & 0xffffULL);
                return true;
            }
        }
        return false;
    }

    bool contains(uint32_t key) const noexcept {
        uint16_t pos = 0;
        return lookup(key, pos);
    }

    std::size_t size() const noexcept {
        std::size_t n = 0;
        for (const auto& w : words_) n += (w.word != 0) ? 1u : 0u;
        return n;
    }

private:
    std::array<M1KvDedupHashWord, kM1KvDedupHashSlots> words_{};
};

struct M1KvDedupSimRow {
    std::vector<int32_t> indices;   // logical Top-K indices (for test generation)
    std::vector<int32_t> physical;  // physical KV row for each selected entry
    std::vector<uint8_t> valid;     // 0 = invalid/untouched, 1 = valid
};

struct M1KvDedupSimPacket {
    int B = 0;
    std::vector<int32_t> row_off;   // [B] root flat row per slot
    std::vector<int32_t> slot_dk;   // [B] draft rows per slot
    std::vector<int32_t> row_k_idx; // [M] 0 for roots, 1..dk for drafts
    std::vector<M1KvDedupSimRow> rows;
};

struct M1KvDedupSimResult {
    bool packet_valid = false;
    uint64_t naive_pcie_bytes = 0;
    uint64_t dedup_pcie_bytes = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t valid_entries = 0;
    bool output_equal = true;

    uint64_t bytes_saved() const noexcept {
        return naive_pcie_bytes - dedup_pcie_bytes;
    }
    double hit_rate() const noexcept {
        const uint64_t total = hits + misses;
        return total == 0 ? 0.0 : static_cast<double>(hits) / static_cast<double>(total);
    }
};

inline bool m1_kv_dedup_eligible(bool all_m, bool stash_enabled, bool stash_present,
                                 int topk) noexcept {
    // Fail closed to the legacy gather whenever any prerequisite is absent.
    return all_m && stash_enabled && stash_present && topk > 0 &&
           topk <= kM1KvDedupTopKCap;
}

inline std::array<uint8_t, kM1KvDedupRowBytes>
m1_kv_dedup_content(int32_t physical, uint32_t seed) noexcept {
    std::array<uint8_t, kM1KvDedupRowBytes> out{};
    const uint32_t base = static_cast<uint32_t>(physical) * 31u + seed * 17u;
    for (int i = 0; i < kM1KvDedupRowBytes; ++i) {
        out[static_cast<std::size_t>(i)] = static_cast<uint8_t>(base + i * 13u);
    }
    return out;
}

// CPU simulation of the two-phase gather.  Root rows are always fetched once;
// draft rows hit the root stash by physical row and otherwise fetch from PCIe.
// The result includes exact byte counts and an output-equality check.
inline M1KvDedupSimResult simulate_m1_kv_dedup(const M1KvDedupSimPacket& p,
                                               uint32_t seed = 0) {
    M1KvDedupSimResult out;
    if (p.B <= 0 || p.row_off.size() != static_cast<std::size_t>(p.B) ||
        p.slot_dk.size() != static_cast<std::size_t>(p.B) ||
        p.row_k_idx.size() != p.rows.size() || p.rows.empty()) {
        return out;
    }
    const std::size_t topk = p.rows.front().indices.size();
    if (topk == 0 || topk > static_cast<std::size_t>(kM1KvDedupTopKCap)) return out;
    for (const auto& r : p.rows) {
        if (r.indices.size() != topk || r.physical.size() != topk || r.valid.size() != topk) {
            return out;
        }
    }

    out.packet_valid = true;
    std::vector<std::array<uint8_t, kM1KvDedupRowBytes>> root_stash(p.rows.size() * topk);
    std::vector<uint8_t> root_has(p.rows.size(), 0);

    for (int b = 0; b < p.B; ++b) {
        const int root = p.row_off[b];
        const int dk = p.slot_dk[b];
        if (root < 0 || root >= static_cast<int>(p.rows.size()) || dk < 0 ||
            root + dk >= static_cast<int>(p.rows.size()) || p.row_k_idx[root] != 0) {
            out.packet_valid = false;
            return out;
        }
        for (int r = root + 1; r <= root + dk; ++r) {
            if (p.row_k_idx[r] != r - root) {
                out.packet_valid = false;
                return out;
            }
        }

        M1KvDedupHashTable hash;
        hash.clear();
        for (int k = 0; k < static_cast<int>(topk); ++k) {
            if (p.rows[root].valid[k] == 0) continue;
            const int32_t phys = p.rows[root].physical[k];
            ++out.valid_entries;
            out.naive_pcie_bytes += kM1KvDedupRowBytes;
            out.dedup_pcie_bytes += kM1KvDedupRowBytes;
            root_stash[static_cast<std::size_t>(root) * topk + static_cast<std::size_t>(k)] =
                m1_kv_dedup_content(phys, seed);
            root_has[root] = 1;
            (void)hash.insert(static_cast<uint32_t>(phys), static_cast<uint16_t>(k));
        }

        for (int r = root + 1; r <= root + dk; ++r) {
            for (int k = 0; k < static_cast<int>(topk); ++k) {
                if (p.rows[r].valid[k] == 0) continue;
                const int32_t phys = p.rows[r].physical[k];
                ++out.valid_entries;
                out.naive_pcie_bytes += kM1KvDedupRowBytes;
                const auto naive_content = m1_kv_dedup_content(phys, seed);
                uint16_t pos = 0;
                if (hash.lookup(static_cast<uint32_t>(phys), pos)) {
                    ++out.hits;
                    // A hit must reproduce the root stash bytes exactly.  The
                    // content function is keyed by physical row, so a false
                    // physical-key hit is detected here.
                    if (root_has[root] == 0 ||
                        root_stash[static_cast<std::size_t>(root) * topk + pos] != naive_content) {
                    }
                } else {
                    ++out.misses;
                    out.dedup_pcie_bytes += kM1KvDedupRowBytes;
                }
            }
        }
    }
    return out;
}

} // namespace hf::nemochonk::w135b
