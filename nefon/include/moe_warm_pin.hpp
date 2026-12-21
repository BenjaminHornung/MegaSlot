#pragma once

#include "env_compat.hpp"

// Warm-Pin: bounded pinned host-RAM mirror of the top cold experts.
// Opt-in: NEFON_MOE_WARM_PIN_MIB=<MiB> (default 0 = off, zero-overhead).
//
// The Qwen4-Express MoE pool keeps Tier-0 experts in VRAM and everything else in
// SSD mmap. On a miss the promotion path has to fault the expert pages in from
// disk before it can DMA them, which lands directly on the decode critical path.
// Warm-Pin reserves a slice of pinned host RAM and pre-packs copies of the
// highest-ranked experts that are *not* resident in VRAM, so a miss becomes one
// pinned H2D copy into Tier-0: no repack, no disk fault, no page-cache lottery.
//
// The planner owns only the bookkeeping (which (layer, expert) sits in which
// fixed-size pinned slot, budget accounting, LRU/LFU-style victim choice). The
// pool owns the bytes. Header-only and CUDA-free so the CPU unit test
// (tests/test_poly_batch_spec_moe.cpp) exercises exactly this code.
//
// Ranking contract: `rank` is the expert's hotness order within its layer,
// 0 = hottest. Eviction removes the *coldest* entry (largest rank), breaking
// ties on least-recent use, so an admitted hot expert is never the first victim.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <vector>

namespace hf::moepin {

struct Config {
    int    budget_mib  = 0;      // NEFON_MOE_WARM_PIN_MIB
    size_t granule     = 0;      // bytes per pinned slot (one packed expert)
    int    max_entries = 4096;   // hard cap independent of the budget

    bool enabled() const { return budget_mib > 0 && granule > 0; }
};

inline int parse_env_int(const char* value, int fallback) noexcept {
    if (value == nullptr || *value == '\0') return fallback;
    char* end = nullptr;
    const long v = std::strtol(value, &end, 10);
    if (end == value) return fallback;
    return static_cast<int>(v);
}

inline Config from_env(size_t granule_bytes = 0) {
    Config c;
    c.granule = granule_bytes;
    const int mib = parse_env_int(hf::env::get("NEFON_MOE_WARM_PIN_MIB"), 0);
    c.budget_mib = (mib > 0) ? mib : 0;
    c.max_entries = std::clamp(parse_env_int(hf::env::get("NEFON_MOE_WARM_PIN_MAX"), 4096), 1, 1 << 20);
    return c;
}

struct Stats {
    uint64_t lookups    = 0;
    uint64_t hits        = 0;
    uint64_t admissions  = 0;
    uint64_t evictions   = 0;
    uint64_t promotions  = 0;   // promotions served straight out of the pinned mirror
    uint64_t rejected    = 0;   // blobs that could not be admitted (too large / disabled)
    size_t   used_bytes  = 0;
    size_t   peak_bytes  = 0;
    size_t   budget_bytes = 0;
    int      entries     = 0;
};

class WarmPinPlanner {
public:
    WarmPinPlanner() = default;

    // Reserves `capacity` fixed-size slots. Called once by the pool after it
    // knows the packed expert size. Returns the number of slots (0 = disabled).
    int configure(const Config& cfg) {
        cfg_        = cfg;
        stats_      = Stats{};
        entries_.clear();
        capacity_   = 0;
        if (!cfg_.enabled()) return 0;
        const size_t budget = static_cast<size_t>(cfg_.budget_mib) << 20;
        capacity_ = static_cast<int>(std::min<size_t>(budget / cfg_.granule,
                                                      static_cast<size_t>(cfg_.max_entries)));
        stats_.budget_bytes = budget;
        return capacity_;
    }

    void configure_from_env(size_t granule_bytes) { (void)configure(from_env(granule_bytes)); }

    bool   enabled() const noexcept { return capacity_ > 0; }
    int    capacity() const noexcept { return capacity_; }
    size_t granule() const noexcept { return cfg_.granule; }
    size_t budget_bytes() const noexcept { return stats_.budget_bytes; }
    size_t used_bytes() const noexcept { return stats_.used_bytes; }
    size_t capacity_bytes() const noexcept {
        return static_cast<size_t>(capacity_) * cfg_.granule;
    }
    int    entry_count() const noexcept { return static_cast<int>(entries_.size()); }
    const Stats& stats() const noexcept { return stats_; }
    void reset_counters() noexcept {
        const size_t used = stats_.used_bytes, peak = stats_.peak_bytes, budget = stats_.budget_bytes;
        const int n = stats_.entries;
        stats_ = Stats{};
        stats_.used_bytes = used;
        stats_.peak_bytes = peak;
        stats_.budget_bytes = budget;
        stats_.entries = n;
    }

    // Offset of a pinned slot inside the pool's host mirror (slot * granule).
    size_t slot_offset(int slot) const noexcept {
        return (slot >= 0) ? static_cast<size_t>(slot) * cfg_.granule : 0;
    }

    // Zero-overhead when disabled: one branch, no map/scan.
    bool lookup(int layer, int expert, int* out_slot = nullptr) const noexcept {
        if (capacity_ == 0) return false;
        for (const auto& e : entries_) {
            if (e.layer == layer && e.expert == expert) {
                if (out_slot != nullptr) *out_slot = e.slot;
                return true;
            }
        }
        return false;
    }

    // Lookup variant that also bumps the LRU clock / hit counters.
    bool acquire(int layer, int expert, int* out_slot = nullptr) noexcept {
        if (capacity_ == 0) return false;
        ++stats_.lookups;
        for (auto& e : entries_) {
            if (e.layer == layer && e.expert == expert) {
                e.last_use = ++clock_;
                if (out_slot != nullptr) *out_slot = e.slot;
                ++stats_.hits;
                return true;
            }
        }
        return false;
    }

    // Copies a promotion straight out of the pinned mirror (counter only).
    void note_promotion() noexcept { ++stats_.promotions; }

    // Admits (layer, expert) as the pinned mirror of its packed blob. When the
    // mirror is full the coldest entry is evicted first; `evicted_layer` /
    // `evicted_expert` report that victim so the pool can drop its bookkeeping.
    // Returns the slot index, or -1 when disabled or when the blob cannot fit.
    int admit(int layer, int expert, int rank,
              int* evicted_layer = nullptr, int* evicted_expert = nullptr) {
        if (capacity_ == 0) return -1;
        if (evicted_layer != nullptr) *evicted_layer = -1;
        if (evicted_expert != nullptr) *evicted_expert = -1;

        for (auto& e : entries_) {
            if (e.layer == layer && e.expert == expert) {
                e.last_use = ++clock_;
                e.rank     = std::min(e.rank, rank); // keep the hottest known rank
                return e.slot;
            }
        }

        int slot = -1;
        if (static_cast<int>(entries_.size()) < capacity_) {
            slot = next_free_slot();
        } else {
            const int victim = pick_victim();
            if (victim < 0) { ++stats_.rejected; return -1; }
            if (evicted_layer != nullptr)  *evicted_layer  = entries_[static_cast<size_t>(victim)].layer;
            if (evicted_expert != nullptr) *evicted_expert = entries_[static_cast<size_t>(victim)].expert;
            slot = entries_[static_cast<size_t>(victim)].slot;
            entries_.erase(entries_.begin() + victim);
            ++stats_.evictions;
            stats_.used_bytes -= cfg_.granule;
        }
        if (slot < 0) { ++stats_.rejected; return -1; }

        Entry e{};
        e.layer    = layer;
        e.expert   = expert;
        e.rank     = std::max(0, rank);
        e.slot     = slot;
        e.last_use = ++clock_;
        entries_.push_back(e);
        ++stats_.admissions;
        stats_.used_bytes += cfg_.granule;
        stats_.peak_bytes = std::max(stats_.peak_bytes, stats_.used_bytes);
        stats_.entries = static_cast<int>(entries_.size());
        return slot;
    }

    bool erase(int layer, int expert) noexcept {
        if (capacity_ == 0) return false;
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].layer == layer && entries_[i].expert == expert) {
                entries_.erase(entries_.begin() + static_cast<long>(i));
                stats_.used_bytes -= cfg_.granule;
                stats_.entries = static_cast<int>(entries_.size());
                return true;
            }
        }
        return false;
    }

    void clear() noexcept {
        entries_.clear();
        stats_.used_bytes = 0;
        stats_.entries = 0;
    }

    // Coldest resident entry: largest rank, then least recently used.
    int pick_victim() const noexcept {
        int victim = -1;
        int worst_rank = std::numeric_limits<int>::min();
        uint64_t worst_use = std::numeric_limits<uint64_t>::max();
        for (size_t i = 0; i < entries_.size(); ++i) {
            const auto& e = entries_[i];
            if (e.rank > worst_rank || (e.rank == worst_rank && e.last_use < worst_use)) {
                worst_rank = e.rank;
                worst_use  = e.last_use;
                victim     = static_cast<int>(i);
            }
        }
        return victim;
    }

    // Smallest free slot index in [0, capacity).
    int next_free_slot() const noexcept {
        for (int s = 0; s < capacity_; ++s) {
            bool taken = false;
            for (const auto& e : entries_) {
                if (e.slot == s) { taken = true; break; }
            }
            if (!taken) return s;
        }
        return -1;
    }

private:
    struct Entry {
        int      layer    = 0;
        int      expert   = 0;
        int      rank     = 0;
        int      slot     = -1;
        uint64_t last_use = 0;
    };

    Config cfg_{};
    Stats  stats_{};
    int    capacity_ = 0;
    uint64_t clock_  = 0;
    std::vector<Entry> entries_;
};

} // namespace hf::moepin
