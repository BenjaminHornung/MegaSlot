#pragma once

// ============================================================================
// Wave-7D #2 (Paket #6 Invention 2): SpecFork-GDP
//   Zero-Extra-VRAM 7-Slot 2-Branch Speculative Forking for Core v6
//
// Context:
//   Core v6 allocates 7 GDP-H3 state ring slots (211.31 MiB). Linear M=4
//   verification leaves 3 slots idle, while U(7)/U(4) costs only 1.232x
//   wall-clock. SpecFork-GDP fills the 3 idle slots with a forked Branch B:
//     - slot 0:     root x_0
//     - slots 1..3: Branch A [a_1, a_2, a_3]
//     - slots 4..6: Branch B [b_1, b_2, b_3]
//   giving 0 extra VRAM, exact causal tree-attention masks for the 8 NoPE-DSA
//   layers, exact parent-pointer arrays for the 32 GDP-H3 layers, entropy +
//   top-2 ratio + EMA win-rate auto-shutoff gating, and exact lossless
//   distribution-preserving verification (KL = 0, Lean:
//   specfork_exact_distribution_preserving).
//
// Standalone, stdlib-only, pure C++20 header (0% GPU / host-safe).
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace hf {
namespace nemochonk {
namespace specfork {

// ----------------------------------------------------------------------------
// Core v6 SpecFork-GDP Architectural Constants
// ----------------------------------------------------------------------------
inline constexpr size_t kNumSlots = 7;
inline constexpr size_t kBranchDepth = 3;
inline constexpr size_t kNumBranches = 2;
inline constexpr size_t kNumGdpLayers = 32;
inline constexpr size_t kNumNoPeDsaLayers = 8;
inline constexpr size_t kRootSlot = 0;

inline constexpr double kDefaultCostRatioM7OverM4 = 1.232;
inline constexpr double kDefaultGdpRingMiB = 211.31;
inline constexpr double kUnconditionalEasyPenaltyRef = 0.843;

inline constexpr std::array<int8_t, kNumSlots> kDefaultParentSlot = {
    -1, 0, 1, 2, 0, 4, 5
};
inline constexpr std::array<size_t, kBranchDepth> kBranchASlots = {1, 2, 3};
inline constexpr std::array<size_t, kBranchDepth> kBranchBSlots = {4, 5, 6};

// ----------------------------------------------------------------------------
// Deterministic SplitMix64 PRNG (portable across standard libraries)
// ----------------------------------------------------------------------------
struct SplitMix64 {
    uint64_t state = 0;

    explicit constexpr SplitMix64(uint64_t seed) noexcept : state(seed) {}

    constexpr uint64_t next_u64() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    // Uniform sample in [0, 1) with 53-bit significand precision.
    double next_unit() noexcept {
        const uint64_t r = next_u64() >> 11;
        return static_cast<double>(r) * (1.0 / 9007199254740992.0);
    }
};

// ----------------------------------------------------------------------------
// 7-Slot 2-Branch Tree Topology & Attention Bitmask
// ----------------------------------------------------------------------------
struct SpecForkTopology {
    // Parent pointer per slot for the 32 GDP-H3 state-ring layers.
    // Default: {-1, 0, 1, 2, 0, 4, 5}.
    std::array<int8_t, kNumSlots> parent_slot{};

    // Exact 7x7 causal tree-attention bitmask for the 8 NoPE-DSA layers.
    // Bit k of tree_mask[q] is 1 iff query slot q may attend to KV slot k.
    std::array<uint8_t, kNumSlots> tree_mask{};

    // Distance from root x_0 (root = 0, a_1/b_1 = 1, a_2/b_2 = 2, a_3/b_3 = 3).
    std::array<uint8_t, kNumSlots> depth{};

    // Branch membership (-1 = root, 0 = Branch A, 1 = Branch B, ...).
    std::array<int8_t, kNumSlots> branch_id{};

    bool valid = false;

    static constexpr size_t extra_vram_bytes() noexcept { return 0; }
    static constexpr double gdp_ring_mib() noexcept { return kDefaultGdpRingMiB; }
    static constexpr size_t gdp_layers() noexcept { return kNumGdpLayers; }
    static constexpr size_t nope_dsa_layers() noexcept { return kNumNoPeDsaLayers; }

    static constexpr bool validate_parents(
        const std::array<int8_t, kNumSlots>& parents) noexcept {
        if (parents[0] != -1) {
            return false;
        }
        for (size_t i = 1; i < kNumSlots; ++i) {
            if (parents[i] < 0 || static_cast<size_t>(parents[i]) >= i) {
                return false;
            }
        }
        return true;
    }

    static constexpr SpecForkTopology make_from_parents(
        const std::array<int8_t, kNumSlots>& parents) noexcept {
        SpecForkTopology topo{};
        if (!validate_parents(parents)) {
            topo.valid = false;
            return topo;
        }

        topo.parent_slot = parents;
        topo.branch_id[0] = -1;
        topo.depth[0] = 0;
        topo.tree_mask[0] = static_cast<uint8_t>(1U << 0U);

        int8_t next_branch = 0;
        for (size_t i = 1; i < kNumSlots; ++i) {
            const size_t p = static_cast<size_t>(parents[i]);
            topo.depth[i] = static_cast<uint8_t>(topo.depth[p] + 1U);
            if (p == kRootSlot) {
                topo.branch_id[i] = next_branch++;
            } else {
                topo.branch_id[i] = topo.branch_id[p];
            }
            topo.tree_mask[i] = static_cast<uint8_t>(
                topo.tree_mask[p] | static_cast<uint8_t>(1U << i));
        }

        topo.valid = true;
        return topo;
    }

    static constexpr SpecForkTopology make_default_7slot() noexcept {
        return make_from_parents(kDefaultParentSlot);
    }

    constexpr bool attends(size_t q_slot, size_t kv_slot) const noexcept {
        if (q_slot >= kNumSlots || kv_slot >= kNumSlots) {
            return false;
        }
        return ((tree_mask[q_slot] >> kv_slot) & 1U) != 0U;
    }

    // Strict mutual isolation between distinct root-emanating branches.
    constexpr bool is_branch_isolated() const noexcept {
        if (!valid) {
            return false;
        }
        for (size_t q = 0; q < kNumSlots; ++q) {
            for (size_t kv = 0; kv < kNumSlots; ++kv) {
                if (branch_id[q] >= 0 && branch_id[kv] >= 0 &&
                    branch_id[q] != branch_id[kv] && attends(q, kv)) {
                    return false;
                }
            }
        }
        return true;
    }

    // Verifies reflexivity, strict causality (kv <= q), and exact ancestor closure.
    constexpr bool is_causal_ancestor_closed() const noexcept {
        if (!valid || !validate_parents(parent_slot)) {
            return false;
        }
        for (size_t q = 0; q < kNumSlots; ++q) {
            uint8_t expected_mask = 0;
            int8_t cur = static_cast<int8_t>(q);
            while (cur >= 0) {
                expected_mask |= static_cast<uint8_t>(1U << static_cast<size_t>(cur));
                cur = parent_slot[static_cast<size_t>(cur)];
            }
            if (tree_mask[q] != expected_mask) {
                return false;
            }
            if (!attends(q, q)) {
                return false;
            }
            for (size_t kv = q + 1; kv < kNumSlots; ++kv) {
                if (attends(q, kv)) {
                    return false;
                }
            }
        }
        return true;
    }

    // Maps (branch_idx, accepted_draft_count) to the exact GDP ring slot [0..6]
    // for zero-copy commit. Returns kNumSlots on invalid input.
    constexpr size_t rollback_commit_slot(uint8_t branch_idx,
                                          size_t accepted_count) const noexcept {
        if (!valid) {
            return kNumSlots;
        }
        if (accepted_count == 0) {
            return kRootSlot;
        }
        if (accepted_count > kBranchDepth || branch_idx >= kNumBranches) {
            return kNumSlots;
        }
        if (branch_idx == 0) {
            return kBranchASlots[accepted_count - 1];
        }
        return kBranchBSlots[accepted_count - 1];
    }

    // Walks from slot up to root and writes the causal path root..slot into out.
    constexpr std::array<int8_t, kNumSlots> ancestor_path(
        size_t slot, size_t& out_len) const noexcept {
        std::array<int8_t, kNumSlots> path{};
        path.fill(-1);
        out_len = 0;
        if (!valid || slot >= kNumSlots) {
            return path;
        }
        std::array<int8_t, kNumSlots> rev{};
        size_t n = 0;
        int8_t cur = static_cast<int8_t>(slot);
        while (cur >= 0 && n < kNumSlots) {
            rev[n++] = cur;
            cur = parent_slot[static_cast<size_t>(cur)];
        }
        for (size_t i = 0; i < n; ++i) {
            path[i] = rev[n - 1 - i];
        }
        out_len = n;
        return path;
    }
};

// ----------------------------------------------------------------------------
// Generalized k-ary Tree Topology & Rollback Slot Mapping (up to 64 slots)
// ----------------------------------------------------------------------------
struct KaryTreeTopology {
    size_t branch_factor = 0;
    size_t num_slots = 0;
    std::vector<int8_t> parent_slot;
    std::vector<uint64_t> tree_mask;
    std::vector<uint8_t> depth;
    bool valid = false;

    // Builds a breadth-first or branch-grouped k-ary tree of `total_slots`
    // (root = slot 0). For `k=2, total_slots=7, branch_grouped=true`, produces
    // the exact SpecFork-GDP layout: parent_slot = {-1, 0, 1, 2, 0, 4, 5}.
    static KaryTreeTopology build(size_t k, size_t total_slots,
                                  bool branch_grouped = false) {
        KaryTreeTopology topo{};
        if (k == 0 || total_slots == 0 || total_slots > 64) {
            return topo;
        }
        topo.branch_factor = k;
        topo.num_slots = total_slots;
        topo.parent_slot.assign(total_slots, -1);
        topo.tree_mask.assign(total_slots, 0ULL);
        topo.depth.assign(total_slots, 0);

        topo.parent_slot[0] = -1;
        topo.tree_mask[0] = 1ULL;
        topo.depth[0] = 0;

        if (branch_grouped) {
            // Allocate k top-level chains sequentially (matching SpecFork-GDP
            // layout when k=2, total_slots=7).
            const size_t remaining = total_slots - 1;
            const size_t base_len = remaining / k;
            const size_t extra = remaining % k;
            size_t slot = 1;
            for (size_t b = 0; b < k && slot < total_slots; ++b) {
                const size_t chain_len = base_len + (b < extra ? 1 : 0);
                int8_t prev = 0;
                for (size_t d = 0; d < chain_len && slot < total_slots; ++d) {
                    topo.parent_slot[slot] = prev;
                    prev = static_cast<int8_t>(slot);
                    ++slot;
                }
            }
        } else {
            // Standard complete k-ary heap indexing: parent(i) = (i - 1) / k.
            for (size_t i = 1; i < total_slots; ++i) {
                topo.parent_slot[i] = static_cast<int8_t>((i - 1) / k);
            }
        }

        for (size_t i = 1; i < total_slots; ++i) {
            const size_t p = static_cast<size_t>(topo.parent_slot[i]);
            topo.depth[i] = static_cast<uint8_t>(topo.depth[p] + 1U);
            topo.tree_mask[i] = topo.tree_mask[p] | (1ULL << i);
        }
        topo.valid = true;
        return topo;
    }

    bool attends(size_t q_slot, size_t kv_slot) const noexcept {
        if (!valid || q_slot >= num_slots || kv_slot >= num_slots) {
            return false;
        }
        return ((tree_mask[q_slot] >> kv_slot) & 1ULL) != 0ULL;
    }

    bool is_causal_ancestor_closed() const noexcept {
        if (!valid || parent_slot.size() != num_slots ||
            tree_mask.size() != num_slots) {
            return false;
        }
        if (parent_slot[0] != -1) {
            return false;
        }
        for (size_t q = 0; q < num_slots; ++q) {
            if (q > 0 && (parent_slot[q] < 0 ||
                          static_cast<size_t>(parent_slot[q]) >= q)) {
                return false;
            }
            uint64_t expected = 0ULL;
            int8_t cur = static_cast<int8_t>(q);
            while (cur >= 0) {
                expected |= (1ULL << static_cast<size_t>(cur));
                cur = parent_slot[static_cast<size_t>(cur)];
            }
            if (tree_mask[q] != expected) {
                return false;
            }
            for (size_t kv = q + 1; kv < num_slots; ++kv) {
                if (attends(q, kv)) {
                    return false;
                }
            }
        }
        return true;
    }

    // Walks from root along `child_choices` (0..k-1 at each level) and returns
    // the exact committed slot index. Stops cleanly if empty (returns root 0).
    // Returns `num_slots` if a requested child does not exist in the tree.
    size_t commit_slot(const std::vector<size_t>& child_choices) const noexcept {
        if (!valid) {
            return num_slots;
        }
        size_t cur = 0;
        for (size_t choice : child_choices) {
            size_t seen = 0;
            bool found = false;
            for (size_t s = cur + 1; s < num_slots; ++s) {
                if (parent_slot[s] == static_cast<int8_t>(cur)) {
                    if (seen == choice) {
                        cur = s;
                        found = true;
                        break;
                    }
                    ++seen;
                }
            }
            if (!found) {
                return num_slots;
            }
        }
        return cur;
    }
};

// ----------------------------------------------------------------------------
// Probability Distribution Utilities
// ----------------------------------------------------------------------------
namespace detail {

inline bool validate_and_sum(const std::vector<double>& probs,
                             double& out_sum) noexcept {
    if (probs.empty()) {
        out_sum = 0.0;
        return false;
    }
    double sum = 0.0;
    for (double p : probs) {
        if (!std::isfinite(p) || p < 0.0) {
            out_sum = 0.0;
            return false;
        }
        sum += p;
    }
    if (!std::isfinite(sum) || sum <= 0.0) {
        out_sum = 0.0;
        return false;
    }
    out_sum = sum;
    return true;
}

}  // namespace detail

inline double compute_entropy_nats(const std::vector<double>& probs) noexcept {
    double sum = 0.0;
    if (!detail::validate_and_sum(probs, sum)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const double inv = 1.0 / sum;
    double h = 0.0;
    for (double raw : probs) {
        const double p = raw * inv;
        if (p > 0.0) {
            h -= p * std::log(p);
        }
    }
    return (h < 0.0) ? 0.0 : h;
}

struct Top2Summary {
    double p1 = 0.0;
    double p2 = 0.0;
    uint32_t idx1 = 0;
    uint32_t idx2 = 0;
    bool valid = false;

    double ratio() const noexcept {
        return (valid && p1 > 0.0) ? (p2 / p1) : 0.0;
    }
};

inline Top2Summary compute_top2(const std::vector<double>& probs) noexcept {
    Top2Summary out{};
    double sum = 0.0;
    if (!detail::validate_and_sum(probs, sum)) {
        return out;
    }
    const double inv = 1.0 / sum;
    out.p1 = -1.0;
    out.p2 = -1.0;
    for (size_t i = 0; i < probs.size(); ++i) {
        const double p = probs[i] * inv;
        if (p > out.p1) {
            out.p2 = out.p1;
            out.idx2 = out.idx1;
            out.p1 = p;
            out.idx1 = static_cast<uint32_t>(i);
        } else if (p > out.p2) {
            out.p2 = p;
            out.idx2 = static_cast<uint32_t>(i);
        }
    }
    if (probs.size() == 1) {
        out.p2 = 0.0;
        out.idx2 = out.idx1;
    }
    out.valid = true;
    return out;
}

// ----------------------------------------------------------------------------
// SpecForkGate: Entropy + Top-2 Ratio Gate + EMA Win-Rate Auto-Shutoff
// ----------------------------------------------------------------------------
struct SpecForkGateConfig {
    // Hard-fork eligibility thresholds.
    double min_top2_ratio = 0.35;          // p2 / p1 >= 0.35
    double min_entropy = 0.60;             // H_draft >= H_min (nats)

    // EMA win-rate auto-shutoff:
    //   With ema_init=0.60, ema_alpha=0.50, shutoff_threshold=0.15:
    //     loss 1 -> 0.30, loss 2 -> 0.15, loss 3 -> 0.075 < 0.15 (shutoff!).
    //   Prevents easy tokens from suffering the 0.843x unconditional penalty.
    double ema_alpha = 0.50;
    double ema_init = 0.60;
    double shutoff_threshold = 0.15;
    uint32_t max_consecutive_losses = 3;
    uint32_t cooldown_rounds = 16;

    // Measured Core v6 wall-clock cost ratio U(7) / U(4).
    double cost_ratio_m7_over_m4 = kDefaultCostRatioM7OverM4;
};

enum class GateReason : uint8_t {
    ForkEnabled = 0,
    ShutoffCooldown = 1,
    LowTop2Ratio = 2,
    LowEntropy = 3,
    InvalidDistribution = 4
};

struct GateDecision {
    bool enable_fork = false;
    bool in_shutoff = false;
    GateReason reason = GateReason::InvalidDistribution;
    double entropy = 0.0;
    double top1_prob = 0.0;
    double top2_prob = 0.0;
    double top2_ratio = 0.0;
    double ema_win_rate = 0.0;
    uint32_t primary_token = 0;    // Branch A root draft a_1
    uint32_t secondary_token = 0;  // Branch B root draft b_1
};

class SpecForkGate {
public:
    explicit SpecForkGate(SpecForkGateConfig cfg = {}) noexcept
        : cfg_(cfg), ema_win_rate_(cfg.ema_init) {}

    const SpecForkGateConfig& config() const noexcept { return cfg_; }
    double ema_win_rate() const noexcept { return ema_win_rate_; }
    bool in_shutoff() const noexcept { return cooldown_remaining_ > 0; }
    uint32_t cooldown_remaining() const noexcept { return cooldown_remaining_; }
    uint32_t consecutive_losses() const noexcept { return consecutive_losses_; }
    uint64_t total_fork_rounds() const noexcept { return total_fork_rounds_; }
    uint64_t total_fork_wins() const noexcept { return total_fork_wins_; }
    uint64_t total_shutoff_events() const noexcept { return total_shutoff_events_; }

    void reset() noexcept {
        ema_win_rate_ = cfg_.ema_init;
        consecutive_losses_ = 0;
        cooldown_remaining_ = 0;
        total_fork_rounds_ = 0;
        total_fork_wins_ = 0;
        total_shutoff_events_ = 0;
    }

    // Pure evaluation (idempotent): checks shutoff cooldown, top-2 ratio,
    // and draft entropy.
    GateDecision evaluate(const std::vector<double>& draft_probs) const noexcept {
        GateDecision d{};
        d.ema_win_rate = ema_win_rate_;

        if (cooldown_remaining_ > 0) {
            d.enable_fork = false;
            d.in_shutoff = true;
            d.reason = GateReason::ShutoffCooldown;
            return d;
        }

        const Top2Summary top2 = compute_top2(draft_probs);
        if (!top2.valid || draft_probs.size() < 2) {
            d.reason = GateReason::InvalidDistribution;
            return d;
        }
        const double h = compute_entropy_nats(draft_probs);
        if (!std::isfinite(h)) {
            d.reason = GateReason::InvalidDistribution;
            return d;
        }

        d.entropy = h;
        d.top1_prob = top2.p1;
        d.top2_prob = top2.p2;
        d.top2_ratio = top2.ratio();
        d.primary_token = top2.idx1;
        d.secondary_token = top2.idx2;

        if (d.top2_ratio < cfg_.min_top2_ratio) {
            d.enable_fork = false;
            d.reason = GateReason::LowTop2Ratio;
            return d;
        }
        if (d.entropy < cfg_.min_entropy) {
            d.enable_fork = false;
            d.reason = GateReason::LowEntropy;
            return d;
        }

        d.enable_fork = true;
        d.reason = GateReason::ForkEnabled;
        return d;
    }

    // Records whether a forked round beat linear M=4 (or salvaged Branch B).
    // Returns true if this update triggered EMA auto-shutoff.
    bool record_fork_win(bool won) noexcept {
        ++total_fork_rounds_;
        if (won) {
            ++total_fork_wins_;
            consecutive_losses_ = 0;
        } else {
            ++consecutive_losses_;
        }
        const double obs = won ? 1.0 : 0.0;
        ema_win_rate_ = cfg_.ema_alpha * obs + (1.0 - cfg_.ema_alpha) * ema_win_rate_;

        if (cooldown_remaining_ == 0 &&
            (ema_win_rate_ < cfg_.shutoff_threshold ||
             consecutive_losses_ >= cfg_.max_consecutive_losses)) {
            cooldown_remaining_ = cfg_.cooldown_rounds;
            ++total_shutoff_events_;
            return true;
        }
        return false;
    }

    // Convenience helper scoring net throughput win:
    //   fork_tokens / (U(7)/U(4)) > expected_linear_tokens
    bool record_fork_outcome(bool branch_b_salvaged, double fork_tokens,
                             double expected_linear_tokens) noexcept {
        const double cost =
            (cfg_.cost_ratio_m7_over_m4 > 0.0) ? cfg_.cost_ratio_m7_over_m4 : 1.0;
        const bool throughput_win = (fork_tokens / cost) >= expected_linear_tokens;
        return record_fork_win(branch_b_salvaged && throughput_win);
    }

    // Advances cooldown by one linear M=4 round; when cooldown expires, resets
    // EMA to `ema_init` so a subsequent hard-fork regime can probe cleanly.
    void record_linear_round() noexcept {
        if (cooldown_remaining_ > 0) {
            --cooldown_remaining_;
            if (cooldown_remaining_ == 0) {
                ema_win_rate_ = cfg_.ema_init;
                consecutive_losses_ = 0;
            }
        }
    }

private:
    SpecForkGateConfig cfg_{};
    double ema_win_rate_ = 0.60;
    uint32_t consecutive_losses_ = 0;
    uint32_t cooldown_remaining_ = 0;
    uint64_t total_fork_rounds_ = 0;
    uint64_t total_fork_wins_ = 0;
    uint64_t total_shutoff_events_ = 0;
};

// ----------------------------------------------------------------------------
// SpecForkVerifier: Exact Distribution-Preserving Lossless Verification (KL=0)
//
// Lean theorem: `specfork_exact_distribution_preserving`
//
// Proof sketch:
//   1. At position 1 (root slot 0), accept a_1 ~ q_A with prob
//      min(1, p_0(a_1) / q_A(a_1)).
//      If rejected, draw x_1 from exact residual:
//        r_0(v) = max(0, p_0(v) - q_A(v)) / sum_w max(0, p_0(w) - q_A(w)).
//      Then P(x_1 = v) = min(p_0(v), q_A(v)) + max(0, p_0(v) - q_A(v)) = p_0(v).
//      Exact (KL = 0, TVD = 0)!
//   2. If a_1 is accepted, run standard lossless speculative rejection sampling
//      on Branch A slots [1 -> 2 -> 3].
//   3. If a_1 is rejected AND x_1 == b_1 (and b_1 != a_1), immediately salvage
//      Branch B slots [4 -> 5 -> 6] with exact lossless rejection sampling on
//      [b_2, b_3] (plus bonus from slot 6 if both accept).
//      Because acceptance/residual coins at position 1 are independent of
//      subsequent drafts (b_2, b_3) conditioned on (x_0, b_1), the conditional
//      marginals at positions 2, 3, 4 match p_1^B, p_2^B, p_3^B identically!
// ----------------------------------------------------------------------------
struct VerificationStep {
    std::vector<double> target_probs;  // p(. | context)
    std::vector<double> draft_probs;   // q(. | context)
    uint32_t draft_token = 0;
};

struct SpecForkRequest {
    uint32_t root_token = 0;  // x_0 (slot 0)

    // Root position 1 verification against Branch A's draft (q_A, a_1).
    std::vector<double> root_target_probs;         // p_0(. | x_0)
    std::vector<double> branch_a_first_draft_probs; // q_A(. | x_0)
    uint32_t branch_a_first_token = 0;             // a_1 (slot 1)

    // Branch A tail: [0] = a_2 (verified by slot 1), [1] = a_3 (verified by slot 2).
    std::array<VerificationStep, 2> branch_a_tail{};
    std::vector<double> branch_a_bonus_probs;      // p_3^A(. | x_0, a_1, a_2, a_3) from slot 3

    // Branch B fork at position 1:
    uint32_t branch_b_first_token = 0;             // b_1 (slot 4)
    // Branch B tail: [0] = b_2 (verified by slot 4), [1] = b_3 (verified by slot 5).
    std::array<VerificationStep, 2> branch_b_tail{};
    std::vector<double> branch_b_bonus_probs;      // p_3^B(. | x_0, b_1, b_2, b_3) from slot 6

    // When false, disables Branch B salvage (linear M=4 fallback using slots 0..3).
    bool enable_branch_b = true;
};

enum class WinningBranch : uint8_t {
    ResidualFallback = 0,  // x_1 drawn from residual and x_1 != b_1; commit_slot = 0
    BranchA = 1,           // a_1 accepted; commit_slot in {1, 2, 3}
    BranchB = 2            // a_1 rejected & x_1 == b_1; commit_slot in {4, 5, 6}
};

struct SpecForkResult {
    bool valid = false;

    // Emitted tokens in exact decoding order: [committed_branch_tokens..., next_token].
    // Size is in [1, 4].
    std::vector<uint32_t> tokens;

    // Zero-copy GDP-H3 state ring commit slot in [0..6]:
    //   - ResidualFallback: 0
    //   - BranchA:          1 (a_1), 2 (a_1, a_2), or 3 (a_1, a_2, a_3)
    //   - BranchB:          4 (b_1), 5 (b_1, b_2), or 6 (b_1, b_2, b_3)
    size_t commit_slot = 0;

    // Number of branch draft tokens committed into `commit_slot` (0..3).
    // Note: tokens.size() == accepted_draft_count + 1 (the trailing token is
    // either a residual correction or the bonus token to feed next round).
    size_t accepted_draft_count = 0;

    // Number of Branch B continuation tokens [b_2, b_3] salvaged (0..2).
    size_t salvaged_b_tail_count = 0;

    bool branch_a_first_accepted = false;
    bool branch_b_salvaged = false;
    WinningBranch winning_branch = WinningBranch::ResidualFallback;
};

class SpecForkVerifier {
public:
    explicit constexpr SpecForkVerifier(
        SpecForkTopology topo = SpecForkTopology::make_default_7slot()) noexcept
        : topo_(topo) {}

    const SpecForkTopology& topology() const noexcept { return topo_; }

    // Exact categorical sampling from a nonnegative (possibly unnormalized) PMF.
    static uint32_t sample_categorical(const std::vector<double>& probs,
                                       SplitMix64& rng) noexcept {
        double total = 0.0;
        size_t last_pos = 0;
        for (size_t i = 0; i < probs.size(); ++i) {
            if (probs[i] > 0.0 && std::isfinite(probs[i])) {
                total += probs[i];
                last_pos = i;
            }
        }
        if (total <= 0.0) {
            return 0;
        }
        const double threshold = rng.next_unit() * total;
        double acc = 0.0;
        for (size_t i = 0; i < probs.size(); ++i) {
            const double w = probs[i];
            if (w > 0.0 && std::isfinite(w)) {
                acc += w;
                if (threshold < acc) {
                    return static_cast<uint32_t>(i);
                }
            }
        }
        return static_cast<uint32_t>(last_pos);
    }

    // Exact residual sampling: r(v) proportional to max(0, p(v) - q(v)).
    // Normalizes p and q first so slight floating-point drift cannot bias r.
    static uint32_t sample_residual(const std::vector<double>& target_probs,
                                    const std::vector<double>& draft_probs,
                                    SplitMix64& rng) noexcept {
        const size_t n = target_probs.size();
        if (n == 0 || draft_probs.size() != n) {
            return 0;
        }
        double sum_p = 0.0;
        double sum_q = 0.0;
        if (!detail::validate_and_sum(target_probs, sum_p) ||
            !detail::validate_and_sum(draft_probs, sum_q)) {
            return 0;
        }
        const double inv_p = 1.0 / sum_p;
        const double inv_q = 1.0 / sum_q;

        double total_res = 0.0;
        size_t last_pos = 0;
        bool has_pos = false;
        for (size_t i = 0; i < n; ++i) {
            const double r = target_probs[i] * inv_p - draft_probs[i] * inv_q;
            if (r > 0.0) {
                total_res += r;
                last_pos = i;
                has_pos = true;
            }
        }
        if (!has_pos || total_res <= 0.0) {
            // Exact match p == q (floating-point fallback only).
            return sample_categorical(target_probs, rng);
        }

        const double threshold = rng.next_unit() * total_res;
        double acc = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double r = target_probs[i] * inv_p - draft_probs[i] * inv_q;
            if (r > 0.0) {
                acc += r;
                if (threshold < acc) {
                    return static_cast<uint32_t>(i);
                }
            }
        }
        return static_cast<uint32_t>(last_pos);
    }

    // Exact lossless rejection test: accept iff u < min(1, p(tok) / q(tok)).
    static bool accept_draft_token(const std::vector<double>& target_probs,
                                   const std::vector<double>& draft_probs,
                                   uint32_t token,
                                   SplitMix64& rng) noexcept {
        if (token >= target_probs.size() ||
            target_probs.size() != draft_probs.size()) {
            return false;
        }
        double sum_p = 0.0;
        double sum_q = 0.0;
        if (!detail::validate_and_sum(target_probs, sum_p) ||
            !detail::validate_and_sum(draft_probs, sum_q)) {
            return false;
        }
        const double p = target_probs[token] / sum_p;
        const double q = draft_probs[token] / sum_q;
        if (q <= 0.0) {
            return false;
        }
        if (p >= q) {
            return true;
        }
        return (rng.next_unit() * q) < p;
    }

    // Full 7-slot SpecFork-GDP verification step.
    SpecForkResult verify(const SpecForkRequest& req, SplitMix64& rng) const {
        SpecForkResult res{};
        if (!topo_.valid) {
            return res;
        }
        const size_t vocab = req.root_target_probs.size();
        if (vocab == 0 || req.branch_a_first_draft_probs.size() != vocab ||
            req.branch_a_first_token >= vocab) {
            return res;
        }
        double sp = 0.0;
        double sq = 0.0;
        if (!detail::validate_and_sum(req.root_target_probs, sp) ||
            !detail::validate_and_sum(req.branch_a_first_draft_probs, sq)) {
            return res;
        }

        res.tokens.reserve(4);

        // Step 1: Lossless speculative verify of Branch A's first token a_1.
        if (accept_draft_token(req.root_target_probs,
                               req.branch_a_first_draft_probs,
                               req.branch_a_first_token, rng)) {
            res.branch_a_first_accepted = true;
            res.winning_branch = WinningBranch::BranchA;
            res.tokens.push_back(req.branch_a_first_token);
            res.accepted_draft_count = 1;

            if (!run_branch_tail(req.branch_a_tail, req.branch_a_bonus_probs,
                                 /*branch_idx=*/0, rng, res)) {
                res.valid = false;
                return res;
            }
            res.valid = true;
            return res;
        }

        // Step 2: a_1 rejected -> draw x_1 from EXACT residual r(v) ~ max(0, p_0 - q_A).
        const uint32_t x1 = sample_residual(req.root_target_probs,
                                            req.branch_a_first_draft_probs, rng);
        res.tokens.push_back(x1);

        // Step 3: Salvage Branch B immediately whenever x_1 == b_1 (distinct from a_1).
        if (req.enable_branch_b && x1 == req.branch_b_first_token &&
            req.branch_b_first_token != req.branch_a_first_token) {
            res.branch_b_salvaged = true;
            res.winning_branch = WinningBranch::BranchB;
            res.accepted_draft_count = 1;  // b_1 committed in slot 4

            const size_t before_tail = res.accepted_draft_count;
            if (!run_branch_tail(req.branch_b_tail, req.branch_b_bonus_probs,
                                 /*branch_idx=*/1, rng, res)) {
                res.valid = false;
                return res;
            }
            res.salvaged_b_tail_count = res.accepted_draft_count - before_tail;
            res.valid = true;
            return res;
        }

        // Step 4: Residual fallback (no branch matched) -> commit root slot 0.
        res.winning_branch = WinningBranch::ResidualFallback;
        res.accepted_draft_count = 0;
        res.commit_slot = topo_.rollback_commit_slot(0, 0);
        res.valid = true;
        return res;
    }

private:
    bool run_branch_tail(const std::array<VerificationStep, 2>& tail,
                         const std::vector<double>& bonus_probs,
                         uint8_t branch_idx,
                         SplitMix64& rng,
                         SpecForkResult& res) const {
        for (size_t s = 0; s < tail.size(); ++s) {
            const VerificationStep& step = tail[s];
            const size_t v = step.target_probs.size();
            if (v == 0 || step.draft_probs.size() != v || step.draft_token >= v) {
                return false;
            }
            if (accept_draft_token(step.target_probs, step.draft_probs,
                                   step.draft_token, rng)) {
                res.tokens.push_back(step.draft_token);
                ++res.accepted_draft_count;
            } else {
                const uint32_t corrected =
                    sample_residual(step.target_probs, step.draft_probs, rng);
                res.tokens.push_back(corrected);
                res.commit_slot =
                    topo_.rollback_commit_slot(branch_idx, res.accepted_draft_count);
                return res.commit_slot < kNumSlots;
            }
        }

        // All 3 branch draft tokens accepted -> draw bonus token from tip slot (3 or 6).
        double sb = 0.0;
        if (!detail::validate_and_sum(bonus_probs, sb)) {
            return false;
        }
        res.tokens.push_back(sample_categorical(bonus_probs, rng));
        res.commit_slot =
            topo_.rollback_commit_slot(branch_idx, res.accepted_draft_count);
        return res.commit_slot < kNumSlots;
    }

    SpecForkTopology topo_{};
};

}  // namespace specfork
}  // namespace nemochonk
}  // namespace hf
