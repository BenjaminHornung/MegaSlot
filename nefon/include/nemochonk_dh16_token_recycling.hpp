#pragma once

// ============================================================================
// Wave-65 Track 3: DH16 Token Recycling (arXiv:2408.08696v3)
// ============================================================================
// Cache-friendly, zero-allocation, 0 B VRAM adjacency matrix storing up to 4
// candidate next-token local DH16 IDs per DH16 token harvested from rejected
// draft proposals.
//
// Exact footprint proof:
//   24,576 * 4 * sizeof(uint16_t) = 196,608 bytes = 192 KiB (L2-resident!).
//
// Recency/LRU replacement:
//   Slot 0 is MRU, slot 3 is LRU. Hits promote to slot 0; misses shift right
//   and evict slot 3. Zero metadata bytes, zero heap allocations on hot path.
//
// Break-Even Gate (throughput-positive injection only):
//   p_accept_ema > (delta_t_moe_ms * tps_ema / 1000.0f) * safety_margin
//
// Lossless guarantee:
//   100% lossless (TVD = 0) because the target model verifies every recycled
//   candidate identically to any other speculative draft token.
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace hf::nemochonk::dh16_recycling {

// Supports 16K, 20K, and 24K draft heads (24,576 * 4 * 2 B = 192 KiB, L2-resident on host).
inline constexpr std::size_t kDh16Vocab = 24576u;
inline constexpr std::size_t kRecycleWays = 4u;
inline constexpr uint16_t kEmptyId = 0xFFFFu;
inline constexpr bool kLosslessTvdZero = true;

// ============================================================================
// 192 KiB Adjacency Matrix (24,576 x 4 x uint16_t, MRU-to-LRU order)
// ============================================================================

struct alignas(64) Dh16AdjacencyTable {
    std::array<std::array<uint16_t, kRecycleWays>, kDh16Vocab> rows{};

    Dh16AdjacencyTable() noexcept { reset(); }

    void reset() noexcept {
        std::memset(rows.data(), 0xFF, sizeof(rows));
    }

    static constexpr bool valid_local_id(uint16_t id) noexcept {
        return static_cast<std::size_t>(id) < kDh16Vocab;
    }

    // Record (prev_local -> candidate_local) with O(1) MRU promotion / LRU eviction.
    bool record(uint16_t prev_local, uint16_t candidate_local) noexcept {
        if (!valid_local_id(prev_local) || !valid_local_id(candidate_local)) {
            return false;
        }
        auto& row = rows[static_cast<std::size_t>(prev_local)];
        // Hit check: promote existing entry to slot 0 (MRU).
        for (std::size_t i = 0u; i < kRecycleWays; ++i) {
            if (row[i] == candidate_local) {
                for (std::size_t j = i; j > 0u; --j) {
                    row[j] = row[j - 1u];
                }
                row[0] = candidate_local;
                return true;
            }
            if (row[i] == kEmptyId) {
                break;
            }
        }
        // Miss: shift [0..2] -> [1..3] (evicting LRU slot 3) and insert at slot 0.
        for (std::size_t j = kRecycleWays - 1u; j > 0u; --j) {
            row[j] = row[j - 1u];
        }
        row[0] = candidate_local;
        return true;
    }

    // Lookup up to 4 candidates in MRU-to-LRU order. Returns count in [0, 4].
    std::size_t lookup(uint16_t prev_local, uint16_t out[kRecycleWays]) const noexcept {
        if (!out || !valid_local_id(prev_local)) return 0u;
        const auto& row = rows[static_cast<std::size_t>(prev_local)];
        std::size_t n = 0u;
        for (std::size_t i = 0u; i < kRecycleWays; ++i) {
            const uint16_t id = row[i];
            if (!valid_local_id(id)) break;
            out[n++] = id;
        }
        return n;
    }

    // Zero-alloc depth-2 BFS tree expansion (root -> level-1 -> level-2), deduplicated.
    std::size_t lookup_tree(uint16_t prev_local,
                            uint16_t* out,
                            std::size_t max_out) const noexcept {
        if (!out || max_out == 0u || !valid_local_id(prev_local)) return 0u;
        uint16_t lvl1[kRecycleWays]{};
        const std::size_t n1 = lookup(prev_local, lvl1);
        std::size_t count = 0u;
        auto push_unique = [&](uint16_t id) noexcept {
            if (count >= max_out || !valid_local_id(id)) return;
            for (std::size_t i = 0u; i < count; ++i) {
                if (out[i] == id) return;
            }
            out[count++] = id;
        };
        for (std::size_t i = 0u; i < n1; ++i) {
            push_unique(lvl1[i]);
        }
        if (count >= max_out) return count;
        uint16_t lvl2[kRecycleWays]{};
        for (std::size_t i = 0u; i < n1 && count < max_out; ++i) {
            const std::size_t n2 = lookup(lvl1[i], lvl2);
            for (std::size_t j = 0u; j < n2 && count < max_out; ++j) {
                push_unique(lvl2[j]);
            }
        }
        return count;
    }
};

static_assert(sizeof(Dh16AdjacencyTable) == 196608u,
              "DH16 token recycling adjacency table must be exactly 192 KiB");
static_assert(sizeof(Dh16AdjacencyTable) == kDh16Vocab * kRecycleWays * sizeof(uint16_t),
              "Exact 24576 x 4 x uint16_t layout check");

// ============================================================================
// Break-Even Gate: p_accept_ema > delta_t_moe_ms * tps_ema / 1000.0f
// ============================================================================

struct BreakEvenGateConfig {
    float ema_alpha = 0.05f;
    float safety_margin = 1.0f;       // >= 1.0f; scales required threshold conservatively
    float init_p_accept = 0.0f;
    float init_delta_t_moe_ms = 0.0f;
    float init_tps = 0.0f;
    uint32_t min_observations = 16u;  // fail-closed until enough outcomes observed
};

class BreakEvenGate {
public:
    explicit BreakEvenGate(const BreakEvenGateConfig& cfg = BreakEvenGateConfig{}) noexcept
        : cfg_(cfg) {
        reset();
    }

    void reset() noexcept {
        p_accept_ema_ = cfg_.init_p_accept;
        delta_t_moe_ms_ema_ = cfg_.init_delta_t_moe_ms;
        tps_ema_ = cfg_.init_tps;
        outcome_count_ = 0ull;
        metrics_count_ = 0ull;
    }

    void set_config(const BreakEvenGateConfig& cfg) noexcept { cfg_ = cfg; }
    const BreakEvenGateConfig& config() const noexcept { return cfg_; }

    static constexpr float break_even_threshold(float delta_t_moe_ms,
                                                  float tps_ema,
                                                  float safety_margin = 1.0f) noexcept {
        if (!(delta_t_moe_ms >= 0.0f) || !(tps_ema >= 0.0f) || !(safety_margin >= 1.0f)) {
            return 1.0e30f; // fail-closed on NaN/Inf/negative inputs
        }
        return ((delta_t_moe_ms * tps_ema) / 1000.0f) * safety_margin;
    }

    void observe_outcome(bool accepted) noexcept {
        const float x = accepted ? 1.0f : 0.0f;
        const float a = std::clamp(cfg_.ema_alpha, 1.0e-4f, 1.0f);
        if (outcome_count_ == 0ull && cfg_.init_p_accept <= 0.0f) {
            p_accept_ema_ = x;
        } else {
            p_accept_ema_ = (1.0f - a) * p_accept_ema_ + a * x;
        }
        ++outcome_count_;
    }

    void observe_step_metrics(float delta_t_moe_ms, float tps) noexcept {
        if (!std::isfinite(delta_t_moe_ms) || !std::isfinite(tps) ||
            delta_t_moe_ms < 0.0f || tps < 0.0f) {
            return;
        }
        const float a = std::clamp(cfg_.ema_alpha, 1.0e-4f, 1.0f);
        if (metrics_count_ == 0ull && cfg_.init_delta_t_moe_ms <= 0.0f && cfg_.init_tps <= 0.0f) {
            delta_t_moe_ms_ema_ = delta_t_moe_ms;
            tps_ema_ = tps;
        } else {
            delta_t_moe_ms_ema_ = (1.0f - a) * delta_t_moe_ms_ema_ + a * delta_t_moe_ms;
            tps_ema_ = (1.0f - a) * tps_ema_ + a * tps;
        }
        ++metrics_count_;
    }

    bool should_inject(float delta_t_moe_ms, float tps_ema) const noexcept {
        if (outcome_count_ < static_cast<uint64_t>(cfg_.min_observations)) return false;
        if (!std::isfinite(p_accept_ema_) || !std::isfinite(delta_t_moe_ms) ||
            !std::isfinite(tps_ema) || delta_t_moe_ms < 0.0f || tps_ema < 0.0f) {
            return false;
        }
        const float thresh = break_even_threshold(delta_t_moe_ms, tps_ema, cfg_.safety_margin);
        return p_accept_ema_ > thresh;
    }

    bool should_inject() const noexcept {
        if (metrics_count_ == 0ull) return false;
        return should_inject(delta_t_moe_ms_ema_, tps_ema_);
    }

    float p_accept_ema() const noexcept { return p_accept_ema_; }
    float delta_t_moe_ms_ema() const noexcept { return delta_t_moe_ms_ema_; }
    float tps_ema() const noexcept { return tps_ema_; }
    uint64_t outcome_count() const noexcept { return outcome_count_; }
    uint64_t metrics_count() const noexcept { return metrics_count_; }

private:
    BreakEvenGateConfig cfg_{};
    float p_accept_ema_ = 0.0f;
    float delta_t_moe_ms_ema_ = 0.0f;
    float tps_ema_ = 0.0f;
    uint64_t outcome_count_ = 0ull;
    uint64_t metrics_count_ = 0ull;
};

// ============================================================================
// Combined Zero-Alloc DH16 Token Recycler (192 KiB Table + Break-Even Gate)
// ============================================================================

struct RecyclingStats {
    uint64_t recorded = 0ull;
    uint64_t rejected_records = 0ull;
    uint64_t lookups = 0ull;
    uint64_t hits = 0ull;
    uint64_t gate_skips = 0ull;
    uint64_t proposed_candidates = 0ull;
    uint64_t accepted_recycled = 0ull;
    float p_accept_ema = 0.0f;
    float last_threshold = 0.0f;
};

class Dh16TokenRecycler {
public:
    explicit Dh16TokenRecycler(const BreakEvenGateConfig& gate_cfg = BreakEvenGateConfig{}) noexcept
        : gate_(gate_cfg) {}

    void reset_session() noexcept {
        table_.reset();
        gate_.reset();
        stats_ = RecyclingStats{};
    }

    static constexpr std::size_t table_bytes() noexcept { return sizeof(Dh16AdjacencyTable); }
    static constexpr bool is_lossless_tvd_zero() noexcept { return kLosslessTvdZero; }

    bool record_rejected_draft(uint16_t prev_local, uint16_t rejected_draft_local) noexcept {
        if (!table_.record(prev_local, rejected_draft_local)) {
            ++stats_.rejected_records;
            return false;
        }
        ++stats_.recorded;
        return true;
    }

    void observe_recycled_outcome(bool accepted) noexcept {
        gate_.observe_outcome(accepted);
        if (accepted) ++stats_.accepted_recycled;
        stats_.p_accept_ema = gate_.p_accept_ema();
    }

    void observe_step_metrics(float delta_t_moe_ms, float tps) noexcept {
        gate_.observe_step_metrics(delta_t_moe_ms, tps);
    }

    // Returns true iff break-even gate passes AND at least 1 candidate was written.
    bool try_propose(uint16_t prev_local,
                     uint16_t out[kRecycleWays],
                     std::size_t& out_count,
                     float delta_t_moe_ms,
                     float tps_ema) noexcept {
        out_count = 0u;
        ++stats_.lookups;
        stats_.last_threshold = BreakEvenGate::break_even_threshold(
            delta_t_moe_ms, tps_ema, gate_.config().safety_margin);
        if (!gate_.should_inject(delta_t_moe_ms, tps_ema)) {
            ++stats_.gate_skips;
            return false;
        }
        const std::size_t n = table_.lookup(prev_local, out);
        if (n == 0u) return false;
        out_count = n;
        ++stats_.hits;
        stats_.proposed_candidates += static_cast<uint64_t>(n);
        return true;
    }

    bool try_propose(uint16_t prev_local,
                     uint16_t out[kRecycleWays],
                     std::size_t& out_count) noexcept {
        if (gate_.metrics_count() == 0ull) {
            out_count = 0u;
            ++stats_.lookups;
            ++stats_.gate_skips;
            return false;
        }
        return try_propose(prev_local, out, out_count,
                           gate_.delta_t_moe_ms_ema(), gate_.tps_ema());
    }

    const Dh16AdjacencyTable& table() const noexcept { return table_; }
    BreakEvenGate& gate() noexcept { return gate_; }
    const BreakEvenGate& gate() const noexcept { return gate_; }
    RecyclingStats stats() const noexcept { return stats_; }

private:
    Dh16AdjacencyTable table_{};
    BreakEvenGate gate_{};
    RecyclingStats stats_{};
};

} // namespace hf::nemochonk::dh16_recycling
