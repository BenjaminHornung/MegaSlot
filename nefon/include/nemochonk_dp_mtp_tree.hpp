#pragma once

// W9-4: Global DP-MTP Tree Verify Engine + Rank-r GDP-H3 WY State-Delta
//       + O(1) Streaming Online Loop e-Process
//
// Implements:
//   Part A (DpMtpTreePolicy):
//     - PF-6 Zero-Extra-VRAM DP-MTP Tree topologies (M <= 7 -> 0 B extra GDP ring VRAM):
//         * Chain7    (alpha >= 0.78,         M=7, D=6)
//         * CodeTree7 (0.52 <= alpha < 0.78,  M=7, D=3, w=[2,3,1], +26.1% vs K=6 / +10.3% vs K*=3)
//         * DeTree7   (0.20 <= alpha < 0.52,  M=7, D=2, w=[3,3],   +58.4% vs K=6 / +16.5% vs K*=1)
//         * Chain2 / Single1 (alpha < 0.20,   M=1..2)
//       Plus exact PF-6 reference topologies DeTree6 (M=6, w=[3,2]) and CodeTree9 (M=9, w=[2,3,3]).
//     - 3-bit topo_id tag packed into v_regime bits 15..17 (avoids HIP-graph cache collisions).
//     - Exact unbiased Tree-MLE alpha estimator (dual-EMA + cumulative MLE):
//         success = hit ? 1 : 0,  trials = hit ? (rank + 1) : w
//       eliminating the +0.18 upward bias of naive (path_len / D).
//     - Exact SpecInfer lossless multi-branch tree rejection sampler (normalized recursive
//       residual p_tilde_k = r_k / Z_k, r_{k+1} = max(0, p_tilde_k - q_k), analytic TVD = 0)
//       plus deterministic distinct top-w candidate verifier and CommitSlotPlan builder
//       (guaranteed path[t] >= t for clobber-free in-place KV compaction, 0 cross-branch leakage).
//     - Global (B, M*(B, alpha)) Pareto switching table from Modell's Lean-4 proof.
//
//   Part B (GdpWyRankRDelta):
//     - Compact rank-3r Householder/WY state-delta (U[H, d_v, 3r], W[H, d_k, 3r], gamma[H])
//       anchored at committed state S_0, with exact FP64 apply: S_out = gamma * S_0 + U W^T.
//     - Exact byte-accounting helpers across storage precisions (FP8/INT8, FP16/BF16, FP32, FP64)
//       and MALL-cache (96 MiB) sibling-read budget checks for Core-v6 (32L x 24H, d_v=64, d_k=128).
//
//   Part C (OnlineLoopEProcess):
//     - O(1)-per-token, zero-allocation streaming loop detector using a fixed 16,384-slot
//       FNV-1a n-gram hash table and a strictly F_{t-1}-predictable Kelly log-wealth martingale.
//     - Anytime-valid Ville bound: P_{H0}(exists t >= 1 : E_t >= 1/alpha) <= alpha (alpha <= 0.01).
//
// Pure C++20 header-only, stdlib only (0% GPU, zero heap allocations in decode hot loops).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace hf::nemochonk::dp_tree {

// ============================================================================
// Core-v6 Architectural & Graph-Cache Constants
// ============================================================================

inline constexpr uint32_t kMaxTreeNodes = 9;          // M <= 9 (primary 0B tier uses M <= 7)
inline constexpr uint32_t kMaxTreeDepth = 6;          // Chain7 has D = 6
inline constexpr uint32_t kGdpRingSlots = 7;          // Legacy 7-slot FP32 ring = 211.3125 MiB
inline constexpr uint32_t kNumGdpLayers = 32;
inline constexpr uint32_t kNumGdpHeads = 24;
inline constexpr uint32_t kHeadDk = 128;
inline constexpr uint32_t kHeadDv = 64;
inline constexpr uint32_t kHouseholderPerStep = 3;    // GDP-H3: 3 rank-1 Householder updates/token
inline constexpr uint32_t kConvStateLen = 3;          // conv1d k=4 => state len 3
inline constexpr uint32_t kConvDim = kNumGdpHeads * kHeadDk +
                                     kNumGdpHeads * kHouseholderPerStep * kHeadDk +
                                     kNumGdpHeads * kHouseholderPerStep * kHeadDv; // 16,896

inline constexpr size_t kSsmBytesPerSlot =
    static_cast<size_t>(kNumGdpLayers) * kNumGdpHeads * kHeadDv * kHeadDk * sizeof(float); // 25,165,824 B (24.0 MiB)
inline constexpr size_t kConvBytesPerSlot =
    static_cast<size_t>(kNumGdpLayers) * kConvDim * kConvStateLen * sizeof(float);         // 6,488,064 B (6.1875 MiB)
inline constexpr size_t kFp32SlotBytes = kSsmBytesPerSlot + kConvBytesPerSlot;             // 31,653,888 B (30.1875 MiB)
inline constexpr size_t kRing7Fp32Bytes = kGdpRingSlots * kFp32SlotBytes;                  // 221,577,216 B (211.3125 MiB)
inline constexpr size_t kMallBudgetBytes = 96ULL * 1024ULL * 1024ULL;                      // 96.0 MiB RDNA3 MALL

// Free 3-bit topology tag inside v_regime bits [15..17] (avoids HIP-graph cache collisions).
inline constexpr uint32_t kVRegimeTopoShift = 15u;
inline constexpr uint32_t kVRegimeTopoMask = 0x7u << kVRegimeTopoShift;

// Core-v6 calibrated latency model (matching nemochonk_adaptive_mtp_k.hpp / PF-6).
inline constexpr double kDefaultGammaMoe = 0.7325;
inline constexpr double kDefaultCBase = 7.40;
inline constexpr double kDefaultCMoe = 1.00;
inline constexpr double kDefaultCDraft = 0.97;

// ============================================================================
// Part A: Zero-Extra-VRAM DP-MTP Tree Topologies & Adaptive Switcher
// ============================================================================

enum class DpTreeTopoId : uint8_t {
    Single1     = 0, // M=1, D=0, parents={-1}
    Chain2      = 1, // M=2, D=1, parents={-1,0}
    Chain7      = 2, // M=7, D=6, parents={-1,0,1,2,3,4,5}
    CodeTree7   = 3, // M=7, D=3, w=[2,3,1], parents={-1,0,0,1,1,2,3}  (0 B extra VRAM)
    DeTree7     = 4, // M=7, D=2, w=[3,3],   parents={-1,0,0,0,1,1,2}  (0 B extra VRAM)
    DeTree6     = 5, // M=6, D=2, w=[3,2],   parents={-1,0,0,0,1,2}    (0 B extra VRAM, PF-6 alt)
    CodeTree9   = 6, // M=9, D=3, w=[2,3,3], parents={-1,0,0,1,1,2,3,3,4} (Opt R1: 2-leaf replay)
    LinearChain = 7, // Generic linear chain M in [3..6] for Pareto switching
};

static_assert(static_cast<uint8_t>(DpTreeTopoId::LinearChain) <= 7u,
              "DpTreeTopoId must fit in 3-bit v_regime[15..17] tag");

constexpr uint32_t pack_v_regime_topo(uint32_t base_v_regime, DpTreeTopoId id) noexcept {
    return (base_v_regime & ~kVRegimeTopoMask) |
           ((static_cast<uint32_t>(id) & 0x7u) << kVRegimeTopoShift);
}

constexpr DpTreeTopoId unpack_v_regime_topo(uint32_t v_regime) noexcept {
    return static_cast<DpTreeTopoId>((v_regime & kVRegimeTopoMask) >> kVRegimeTopoShift);
}

struct DpTreeTopology {
    DpTreeTopoId id = DpTreeTopoId::Single1;
    uint8_t num_nodes = 1;                             // M
    uint8_t max_depth = 0;                             // D
    std::array<int8_t, kMaxTreeNodes> parent{};        // -1 for root, else 0..i-1
    std::array<uint8_t, kMaxTreeNodes> depth{};        // distance from root
    std::array<uint16_t, kMaxTreeNodes> causal_mask{}; // ancestor bitmask (bit s=1 iff s is ancestor of m, incl self)
    std::array<int8_t, kMaxTreeNodes> ring_map{};      // GDP ring offset [0..6], or -1 if unstored leaf requiring replay
    std::array<uint8_t, kMaxTreeNodes> first_child{};  // index of first child (contiguous in BFS/topo order)
    std::array<uint8_t, kMaxTreeNodes> num_children{}; // out-degree w_u
    std::array<uint8_t, kMaxTreeNodes> child_rank{};   // rank j in parent's child list (0..w_p-1)
    std::array<uint8_t, kMaxTreeDepth> level_width{};  // w[d-1] = count of nodes at depth d (d=1..D)
    std::array<uint8_t, kMaxTreeDepth> mtp_batch{};    // b_d = count of internal nodes expanded at depth d (d=0..D-1)

    constexpr bool has_zero_extra_vram() const noexcept {
        return num_nodes <= kGdpRingSlots;
    }

    constexpr bool is_tree_causal(int key_pos, int eff_past, int query_node) const noexcept {
        if (key_pos < 0 || query_node < 0 || query_node >= static_cast<int>(num_nodes)) {
            return false;
        }
        if (key_pos < eff_past) {
            return true;
        }
        const int s = key_pos - eff_past;
        return (s < 16) && (((causal_mask[static_cast<size_t>(query_node)] >> s) & 1u) != 0u);
    }

    constexpr bool has_ancestor(uint8_t node, uint8_t candidate_ancestor) const noexcept {
        if (node >= num_nodes || candidate_ancestor >= num_nodes) return false;
        return ((causal_mask[node] >> candidate_ancestor) & 1u) != 0u;
    }

    // Writes root-to-node path into out_path[0..len-1] and returns len.
    constexpr uint8_t ancestor_path(uint8_t node,
                                    std::array<uint8_t, kMaxTreeNodes>& out_path) const noexcept {
        if (node >= num_nodes) return 0;
        std::array<uint8_t, kMaxTreeNodes> rev{};
        uint8_t len = 0;
        int cur = static_cast<int>(node);
        while (cur >= 0 && len < kMaxTreeNodes) {
            rev[len++] = static_cast<uint8_t>(cur);
            cur = parent[static_cast<size_t>(cur)];
        }
        for (uint8_t i = 0; i < len; ++i) {
            out_path[i] = rev[len - 1 - i];
        }
        return len;
    }

    // Exact expected emitted tokens E[L(alpha)] under sibling-rank acceptance
    // p(child_j | parent) = alpha * (1 - alpha)^j (matches PF-6 closed forms).
    constexpr double expected_accepted_len(double alpha) const noexcept {
        const double a = (alpha < 0.0) ? 0.0 : (alpha > 1.0 ? 1.0 : alpha);
        std::array<double, kMaxTreeNodes> prob{};
        prob[0] = 1.0;
        double total = 1.0;
        for (uint8_t i = 1; i < num_nodes; ++i) {
            const int p = parent[i];
            if (p < 0 || p >= static_cast<int>(i)) continue;
            const uint8_t r = child_rank[i];
            double mult = a;
            for (uint8_t j = 0; j < r; ++j) {
                mult *= (1.0 - a);
            }
            prob[i] = prob[static_cast<size_t>(p)] * mult;
            total += prob[i];
        }
        return total;
    }

    // Modeled step latency: c_base + c_moe * M^gamma + sum_{d=0..D-1} c_draft * b_d^eta.
    double step_latency(double eta = 0.0,
                        double gamma_moe = kDefaultGammaMoe,
                        double c_base = kDefaultCBase,
                        double c_moe = kDefaultCMoe,
                        double c_draft = kDefaultCDraft) const noexcept {
        double draft_cost = 0.0;
        for (uint8_t d = 0; d < max_depth; ++d) {
            const uint8_t b_d = mtp_batch[d];
            if (b_d > 0) {
                draft_cost += (eta == 0.0)
                    ? c_draft
                    : c_draft * std::pow(static_cast<double>(b_d), eta);
            }
        }
        return c_base + c_moe * std::pow(static_cast<double>(num_nodes), gamma_moe) + draft_cost;
    }

    double expected_throughput(double alpha,
                               double eta = 0.0,
                               double gamma_moe = kDefaultGammaMoe,
                               double c_base = kDefaultCBase,
                               double c_moe = kDefaultCMoe,
                               double c_draft = kDefaultCDraft) const noexcept {
        const double lat = step_latency(eta, gamma_moe, c_base, c_moe, c_draft);
        return (lat > 0.0) ? (expected_accepted_len(alpha) / lat) : 0.0;
    }
};

namespace detail {

constexpr DpTreeTopology build_topology(DpTreeTopoId id,
                                        uint8_t m,
                                        const std::array<int8_t, kMaxTreeNodes>& parents,
                                        const std::array<int8_t, kMaxTreeNodes>& ring_map) noexcept {
    DpTreeTopology t{};
    t.id = id;
    t.num_nodes = m;
    t.parent.fill(-1);
    t.ring_map.fill(-1);
    t.first_child.fill(0);
    t.num_children.fill(0);
    t.child_rank.fill(0);
    t.depth.fill(0);
    t.causal_mask.fill(0);
    t.level_width.fill(0);
    t.mtp_batch.fill(0);

    t.parent[0] = -1;
    t.depth[0] = 0;
    t.causal_mask[0] = 1u;
    t.ring_map[0] = ring_map[0];

    uint8_t max_d = 0;
    for (uint8_t i = 1; i < m; ++i) {
        const int8_t p = parents[i];
        t.parent[i] = p;
        t.ring_map[i] = ring_map[i];
        if (p >= 0 && p < static_cast<int8_t>(i)) {
            const size_t pu = static_cast<size_t>(p);
            const uint8_t d = static_cast<uint8_t>(t.depth[pu] + 1);
            t.depth[i] = d;
            if (d > max_d) max_d = d;
            t.causal_mask[i] = static_cast<uint16_t>(t.causal_mask[pu] | (1u << i));
            if (t.num_children[pu] == 0) {
                t.first_child[pu] = i;
            }
            t.child_rank[i] = t.num_children[pu];
            t.num_children[pu] = static_cast<uint8_t>(t.num_children[pu] + 1);
            if (d >= 1 && d <= kMaxTreeDepth) {
                t.level_width[d - 1] = static_cast<uint8_t>(t.level_width[d - 1] + 1);
            }
        }
    }
    t.max_depth = max_d;
    for (uint8_t i = 0; i < m; ++i) {
        if (t.num_children[i] > 0 && t.depth[i] < kMaxTreeDepth) {
            t.mtp_batch[t.depth[i]] = static_cast<uint8_t>(t.mtp_batch[t.depth[i]] + 1);
        }
    }
    return t;
}

} // namespace detail

// Exact PF-6 topology catalog (constexpr, zero runtime cost).
inline constexpr DpTreeTopology kTopoSingle1 = detail::build_topology(
    DpTreeTopoId::Single1, 1,
    {-1, -1, -1, -1, -1, -1, -1, -1, -1},
    { 0, -1, -1, -1, -1, -1, -1, -1, -1});

inline constexpr DpTreeTopology kTopoChain2 = detail::build_topology(
    DpTreeTopoId::Chain2, 2,
    {-1,  0, -1, -1, -1, -1, -1, -1, -1},
    { 0,  1, -1, -1, -1, -1, -1, -1, -1});

inline constexpr DpTreeTopology kTopoChain7 = detail::build_topology(
    DpTreeTopoId::Chain7, 7,
    {-1,  0,  1,  2,  3,  4,  5, -1, -1},
    { 0,  1,  2,  3,  4,  5,  6, -1, -1});

inline constexpr DpTreeTopology kTopoCodeTree7 = detail::build_topology(
    DpTreeTopoId::CodeTree7, 7,
    {-1,  0,  0,  1,  1,  2,  3, -1, -1},
    { 0,  1,  2,  3,  4,  5,  6, -1, -1});

inline constexpr DpTreeTopology kTopoDeTree7 = detail::build_topology(
    DpTreeTopoId::DeTree7, 7,
    {-1,  0,  0,  0,  1,  1,  2, -1, -1},
    { 0,  1,  2,  3,  4,  5,  6, -1, -1});

inline constexpr DpTreeTopology kTopoDeTree6 = detail::build_topology(
    DpTreeTopoId::DeTree6, 6,
    {-1,  0,  0,  0,  1,  2, -1, -1, -1},
    { 0,  1,  2,  3,  4,  5, -1, -1, -1});

inline constexpr DpTreeTopology kTopoCodeTree9 = detail::build_topology(
    DpTreeTopoId::CodeTree9, 9,
    {-1,  0,  0,  1,  1,  2,  3,  3,  4},
    { 0,  1,  2,  3,  4,  5,  6, -1, -1}); // Opt R1: leaves 7,8 use 1-step FP32 replay

// Compile-time verification against PF-6 Lean-4 exact bitmasks.
static_assert(kTopoDeTree7.causal_mask[0] == 0x001u && kTopoDeTree7.causal_mask[1] == 0x003u &&
              kTopoDeTree7.causal_mask[2] == 0x005u && kTopoDeTree7.causal_mask[3] == 0x009u &&
              kTopoDeTree7.causal_mask[4] == 0x013u && kTopoDeTree7.causal_mask[5] == 0x023u &&
              kTopoDeTree7.causal_mask[6] == 0x045u,
              "DeTree7 masks must match PF-6 Lean-4 proof verbatim");
static_assert(kTopoCodeTree7.causal_mask[0] == 0x001u && kTopoCodeTree7.causal_mask[1] == 0x003u &&
              kTopoCodeTree7.causal_mask[2] == 0x005u && kTopoCodeTree7.causal_mask[3] == 0x00Bu &&
              kTopoCodeTree7.causal_mask[4] == 0x013u && kTopoCodeTree7.causal_mask[5] == 0x025u &&
              kTopoCodeTree7.causal_mask[6] == 0x04Bu,
              "CodeTree7 masks must match PF-6 Lean-4 proof verbatim");
static_assert(kTopoDeTree6.causal_mask[0] == 0x001u && kTopoDeTree6.causal_mask[1] == 0x003u &&
              kTopoDeTree6.causal_mask[2] == 0x005u && kTopoCodeTree7.max_depth == 3 &&
              kTopoDeTree7.max_depth == 2 && kTopoDeTree6.causal_mask[5] == 0x025u,
              "DeTree6 masks/depths must match PF-6 Lean-4 proof");
static_assert(kTopoCodeTree9.causal_mask[7] == 0x08Bu && kTopoCodeTree9.causal_mask[8] == 0x113u &&
              kTopoCodeTree9.ring_map[6] == 6 && kTopoCodeTree9.ring_map[7] == -1 &&
              kTopoCodeTree9.ring_map[8] == -1,
              "CodeTree9 masks/ring_map must match PF-6 Lean-4 proof");
static_assert(kTopoChain7.has_zero_extra_vram() && kTopoCodeTree7.has_zero_extra_vram() &&
              kTopoDeTree7.has_zero_extra_vram() && kTopoDeTree6.has_zero_extra_vram() &&
              !kTopoCodeTree9.has_zero_extra_vram(),
              "Only M <= 7 topologies use 0 B extra ring VRAM without replay");

constexpr DpTreeTopology make_linear_chain(uint8_t m) noexcept {
    if (m <= 1) return kTopoSingle1;
    if (m == 2) return kTopoChain2;
    if (m >= 7) return kTopoChain7;
    std::array<int8_t, kMaxTreeNodes> parents{};
    std::array<int8_t, kMaxTreeNodes> ring{};
    parents.fill(-1);
    ring.fill(-1);
    ring[0] = 0;
    for (uint8_t i = 1; i < m; ++i) {
        parents[i] = static_cast<int8_t>(i - 1);
        ring[i] = static_cast<int8_t>(i);
    }
    return detail::build_topology(DpTreeTopoId::LinearChain, m, parents, ring);
}

constexpr const DpTreeTopology& topology_by_id(DpTreeTopoId id) noexcept {
    switch (id) {
        case DpTreeTopoId::Single1:   return kTopoSingle1;
        case DpTreeTopoId::Chain2:    return kTopoChain2;
        case DpTreeTopoId::Chain7:    return kTopoChain7;
        case DpTreeTopoId::CodeTree7: return kTopoCodeTree7;
        case DpTreeTopoId::DeTree7:   return kTopoDeTree7;
        case DpTreeTopoId::DeTree6:   return kTopoDeTree6;
        case DpTreeTopoId::CodeTree9: return kTopoCodeTree9;
        case DpTreeTopoId::LinearChain:
        default:                      return kTopoChain7;
    }
}

// Single-stream (B=1) alpha -> optimal 0B-extra-VRAM topology selector.
constexpr DpTreeTopoId select_topo_for_alpha(double alpha, bool allow_m9 = false) noexcept {
    if (alpha >= 0.78) return DpTreeTopoId::Chain7;
    if (alpha >= 0.52) return allow_m9 ? DpTreeTopoId::CodeTree9 : DpTreeTopoId::CodeTree7;
    if (alpha >= 0.20) return DpTreeTopoId::DeTree7;
    if (alpha >= 0.10) return DpTreeTopoId::Chain2;
    return DpTreeTopoId::Single1;
}

// Global (B, M*(B, alpha)) Pareto Switching Table (Modell Helium-XHigh Lean-4 proof):
//   DE   (alpha < 0.52):         B=1..8 -> M*=2,  B>=11 -> M*=1 (B=9..10 -> 2)
//   Code (0.52 <= alpha < 0.78): B=1 -> 4, B=2..4 -> 3, B=8..16 -> 2, B>=28 -> 1
//   Easy (alpha >= 0.78):        B=1 -> 7, B=2 -> 6, B=4 -> 5, B=8 -> 4, B=16..32 -> 3
constexpr uint8_t pareto_optimal_chain_m(int batch_b, double alpha) noexcept {
    const int b = (batch_b < 1) ? 1 : batch_b;
    if (alpha < 0.52) {
        // DE regime
        if (b >= 11) return 1;
        return 2;
    }
    if (alpha < 0.78) {
        // Code regime
        if (b == 1) return 4;
        if (b <= 4) return 3;
        if (b <= 27) return 2;
        return 1;
    }
    // Easy regime (alpha >= 0.78)
    if (b == 1) return 7;
    if (b == 2) return 6;
    if (b <= 4) return 5;
    if (b <= 8) return 4;
    if (b <= 32) return 3;
    return 2;
}

// Combined Pareto + DP-MTP Tree selector.
// When B == 1 and allow_trees == true, upgrades to the 0B-extra-VRAM DP trees (M=7).
// When B >= 2, returns the Pareto-optimal linear chain M*(B, alpha).
constexpr DpTreeTopology pareto_select_topology(int batch_b,
                                                double alpha,
                                                bool allow_trees = true,
                                                bool allow_m9 = false) noexcept {
    const int b = (batch_b < 1) ? 1 : batch_b;
    if (b == 1 && allow_trees) {
        return topology_by_id(select_topo_for_alpha(alpha, allow_m9));
    }
    return make_linear_chain(pareto_optimal_chain_m(b, alpha));
}

// ============================================================================
// Exact Unbiased Tree-MLE alpha Estimator (eliminates +0.18 path_len/D bias)
// ============================================================================

struct TreeMleObservation {
    uint32_t successes = 0;
    uint32_t trials = 0;
};

// For a node u with w = num_children(u) > 0:
//   success = hit ? 1 : 0
//   trials  = hit ? (rank + 1) : w
constexpr TreeMleObservation make_node_mle_obs(bool hit, uint8_t rank, uint8_t w) noexcept {
    if (w == 0) return {0u, 0u};
    if (hit) {
        const uint32_t r = (rank < w) ? rank : static_cast<uint32_t>(w - 1);
        return {1u, r + 1u};
    }
    return {0u, static_cast<uint32_t>(w)};
}

class UnbiasedTreeMleEstimator {
public:
    explicit constexpr UnbiasedTreeMleEstimator(double ema_alpha = 0.20,
                                                double init_alpha = 0.65) noexcept
        : ema_alpha_(ema_alpha), init_alpha_(init_alpha) {
        reset();
    }

    constexpr void reset() noexcept {
        const double init_a = (init_alpha_ < 0.0) ? 0.0 : (init_alpha_ > 1.0 ? 1.0 : init_alpha_);
        total_successes_ = 0;
        total_trials_ = 0;
        trial_ema_ = 1.0;
        success_ema_ = init_a * trial_ema_;
        alpha_ema_ = init_a;
    }

    // Observe a single visited internal node u with out-degree w.
    constexpr void observe_node(bool hit, uint8_t rank, uint8_t w) noexcept {
        const TreeMleObservation obs = make_node_mle_obs(hit, rank, w);
        if (obs.trials == 0) return;
        total_successes_ += obs.successes;
        total_trials_ += obs.trials;
        const double ema = (ema_alpha_ > 0.0 && ema_alpha_ < 1.0) ? ema_alpha_ : 0.20;
        success_ema_ = (1.0 - ema) * success_ema_ + ema * static_cast<double>(obs.successes);
        trial_ema_ = (1.0 - ema) * trial_ema_ + ema * static_cast<double>(obs.trials);
        if (trial_ema_ > 1e-12) {
            const double est = success_ema_ / trial_ema_;
            alpha_ema_ = (est < 0.0) ? 0.0 : (est > 1.0 ? 1.0 : est);
        }
    }

    // Observe an entire accepted root-to-node path from a verified tree step.
    constexpr TreeMleObservation observe_tree_step(const DpTreeTopology& topo,
                                                   const std::array<uint8_t, kMaxTreeNodes>& path,
                                                   uint8_t path_len) noexcept {
        TreeMleObservation step_obs{0u, 0u};
        if (path_len == 0) return step_obs;
        for (uint8_t t = 0; t < path_len; ++t) {
            const uint8_t u = path[t];
            if (u >= topo.num_nodes) break;
            const uint8_t w = topo.num_children[u];
            if (w == 0) break; // leaf: no children tested
            if (t + 1 < path_len) {
                const uint8_t child = path[t + 1];
                const uint8_t rank = (child < topo.num_nodes) ? topo.child_rank[child] : 0;
                observe_node(true, rank, w);
                step_obs.successes += 1u;
                step_obs.trials += static_cast<uint32_t>(rank + 1u);
            } else {
                observe_node(false, 0u, w);
                step_obs.trials += static_cast<uint32_t>(w);
            }
        }
        return step_obs;
    }

    constexpr double alpha_mle() const noexcept {
        if (total_trials_ == 0) return init_alpha_;
        return static_cast<double>(total_successes_) / static_cast<double>(total_trials_);
    }

    constexpr double alpha_ema() const noexcept { return alpha_ema_; }
    constexpr uint64_t total_successes() const noexcept { return total_successes_; }
    constexpr uint64_t total_trials() const noexcept { return total_trials_; }

private:
    double ema_alpha_ = 0.20;
    double init_alpha_ = 0.65;
    uint64_t total_successes_ = 0;
    uint64_t total_trials_ = 0;
    double success_ema_ = 0.65;
    double trial_ema_ = 1.0;
    double alpha_ema_ = 0.65;
};

// ============================================================================
// CommitSlotPlan & Zero-Leakage In-Place KV Compaction
// ============================================================================

struct KvCompactPair {
    uint8_t dst_offset = 0; // relative to eff_past
    uint8_t src_offset = 0; // relative to eff_past (guaranteed >= dst_offset)
};

struct CommitSlotPlan {
    uint8_t committed_len = 1;                       // nodes on accepted path (1..M)
    uint8_t commit_node = 0;                         // final accepted node id
    int8_t  commit_ring_slot = 0;                    // (old + ring_map[commit_node]) % 7, or -1 if replay needed
    bool    needs_replay = false;                    // true for unstored leaves (e.g. CodeTree9 leaves 7,8)
    uint8_t replay_parent_ring_slot = 0;             // parent slot to replay from if needs_replay
    uint8_t num_kv_compact_pairs = 0;                // count of forward copy pairs (t = 1..committed_len-1)
    std::array<uint8_t, kMaxTreeNodes> path{};       // root-to-commit_node ids
    std::array<KvCompactPair, kMaxTreeNodes> kv_compact_pairs{};
};

constexpr CommitSlotPlan build_commit_plan(const DpTreeTopology& topo,
                                           uint8_t old_ring_slot,
                                           uint8_t accepted_node,
                                           uint8_t ring_slots = kGdpRingSlots) noexcept {
    CommitSlotPlan plan{};
    const uint8_t target = (accepted_node < topo.num_nodes) ? accepted_node : 0;
    const uint8_t len = topo.ancestor_path(target, plan.path);
    plan.committed_len = len;
    plan.commit_node = target;

    const int8_t rmap = topo.ring_map[target];
    if (rmap >= 0 && ring_slots > 0) {
        plan.commit_ring_slot = static_cast<int8_t>((old_ring_slot + static_cast<uint8_t>(rmap)) % ring_slots);
        plan.needs_replay = false;
    } else {
        plan.commit_ring_slot = -1;
        plan.needs_replay = true;
        const int8_t p = topo.parent[target];
        if (p >= 0 && topo.ring_map[static_cast<size_t>(p)] >= 0 && ring_slots > 0) {
            plan.replay_parent_ring_slot = static_cast<uint8_t>(
                (old_ring_slot + static_cast<uint8_t>(topo.ring_map[static_cast<size_t>(p)])) % ring_slots);
        }
    }

    uint8_t npairs = 0;
    for (uint8_t t = 1; t < len; ++t) {
        // Safe in-place forward compaction: in topological numbering path[t] >= t.
        plan.kv_compact_pairs[npairs++] = KvCompactPair{t, plan.path[t]};
    }
    plan.num_kv_compact_pairs = npairs;
    return plan;
}

constexpr int8_t rollback_ring_slot(const DpTreeTopology& topo,
                                    const CommitSlotPlan& plan,
                                    uint8_t old_ring_slot,
                                    uint8_t consumed_idx,
                                    uint8_t ring_slots = kGdpRingSlots) noexcept {
    if (plan.committed_len == 0 || ring_slots == 0) return static_cast<int8_t>(old_ring_slot);
    const uint8_t idx = (consumed_idx < plan.committed_len)
        ? consumed_idx
        : static_cast<uint8_t>(plan.committed_len - 1);
    const uint8_t node = plan.path[idx];
    const int8_t rmap = topo.ring_map[node];
    if (rmap < 0) return -1; // unstored leaf requires replay from parent
    return static_cast<int8_t>((old_ring_slot + static_cast<uint8_t>(rmap)) % ring_slots);
}

// ============================================================================
// Exact SpecInfer Lossless Multi-Branch Tree Rejection Sampler (TVD = 0)
// ============================================================================

// Fast deterministic, allocation-free SplitMix64 PRNG for lossless rejection sampling.
struct SplitMix64 {
    uint64_t state = 0x9E3779B97F4A7C15ULL;

    constexpr explicit SplitMix64(uint64_t seed = 0x20261224ULL) noexcept : state(seed) {}

    constexpr uint64_t next_u64() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    // Uniform in [0, 1) with full 53-bit mantissa precision.
    constexpr double uniform_01() noexcept {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
};

struct NodeSampleResult {
    uint32_t token = 0;
    int32_t accepted_branch = -1; // 0..w-1 if draft branch accepted, -1 if residual emitted
    bool from_residual = true;
};

namespace detail {

inline uint32_t sample_categorical(const double* weights, size_t vocab_size, SplitMix64& rng) noexcept {
    double sum = 0.0;
    for (size_t v = 0; v < vocab_size; ++v) {
        if (weights[v] > 0.0) sum += weights[v];
    }
    if (!(sum > 0.0)) {
        return 0u;
    }
    const double u = rng.uniform_01() * sum;
    double cdf = 0.0;
    uint32_t last_pos = 0;
    for (size_t v = 0; v < vocab_size; ++v) {
        const double w = (weights[v] > 0.0) ? weights[v] : 0.0;
        if (w > 0.0) {
            last_pos = static_cast<uint32_t>(v);
            cdf += w;
            if (u < cdf) {
                return static_cast<uint32_t>(v);
            }
        }
    }
    return last_pos;
}

} // namespace detail

// Exact SpecInfer recursive normalized-residual sampling over arbitrary sibling PMFs q_0..q_{w-1}.
// NOTE: As proved in PF-6 Lean-4, omitting the 1/Z_k normalization introduces bias (TVD ~ 0.039).
// Uses caller-supplied scratch buffers residual_buf[vocab_size] and p_tilde_buf[vocab_size]
// for ZERO heap allocations in the decode hot loop.
inline NodeSampleResult specinfer_sample_node(const double* target_p,
                                              const double* const* draft_qs,
                                              size_t num_branches,
                                              size_t vocab_size,
                                              double* residual_buf,
                                              double* p_tilde_buf,
                                              SplitMix64& rng) noexcept {
    for (size_t v = 0; v < vocab_size; ++v) {
        residual_buf[v] = (target_p[v] > 0.0) ? target_p[v] : 0.0;
    }
    for (size_t k = 0; k < num_branches; ++k) {
        double z = 0.0;
        for (size_t v = 0; v < vocab_size; ++v) {
            z += residual_buf[v];
        }
        if (!(z > 1e-15)) {
            break;
        }
        const double inv_z = 1.0 / z;
        for (size_t v = 0; v < vocab_size; ++v) {
            p_tilde_buf[v] = residual_buf[v] * inv_z;
        }
        const double* qk = draft_qs[k];
        const uint32_t tok = detail::sample_categorical(qk, vocab_size, rng);
        const double qt = qk[tok];
        const double pt = p_tilde_buf[tok];
        const double acc_prob = (qt > 0.0) ? std::min(1.0, pt / qt) : 0.0;
        if (rng.uniform_01() < acc_prob) {
            return NodeSampleResult{tok, static_cast<int32_t>(k), false};
        }
        for (size_t v = 0; v < vocab_size; ++v) {
            const double diff = p_tilde_buf[v] - ((qk[v] > 0.0) ? qk[v] : 0.0);
            residual_buf[v] = (diff > 0.0) ? diff : 0.0;
        }
    }
    const uint32_t tok = detail::sample_categorical(residual_buf, vocab_size, rng);
    return NodeSampleResult{tok, -1, true};
}

// Exact lossless verification for deterministic distinct top-w candidate tokens.
// Zero heap allocations (uses caller-supplied residual_buf[vocab_size]).
inline NodeSampleResult det_topk_sample_node(const double* target_p,
                                             const uint32_t* cand_tokens,
                                             size_t num_cands,
                                             size_t vocab_size,
                                             double* residual_buf,
                                             SplitMix64& rng) noexcept {
    double z = 1.0;
    for (size_t k = 0; k < num_cands; ++k) {
        if (!(z > 1e-15)) break;
        const uint32_t tok = cand_tokens[k];
        if (tok >= vocab_size) continue;
        const double pt = (target_p[tok] > 0.0) ? target_p[tok] : 0.0;
        const double acc_prob = std::min(1.0, pt / z);
        if (rng.uniform_01() < acc_prob) {
            return NodeSampleResult{tok, static_cast<int32_t>(k), false};
        }
        z -= pt;
    }
    for (size_t v = 0; v < vocab_size; ++v) {
        residual_buf[v] = (target_p[v] > 0.0) ? target_p[v] : 0.0;
    }
    for (size_t k = 0; k < num_cands; ++k) {
        const uint32_t tok = cand_tokens[k];
        if (tok < vocab_size) residual_buf[tok] = 0.0;
    }
    const uint32_t tok = detail::sample_categorical(residual_buf, vocab_size, rng);
    return NodeSampleResult{tok, -1, true};
}

// Compute analytic marginal distribution of specinfer_sample_node (used to prove TVD = 0).
inline void specinfer_analytic_marginal(const double* target_p,
                                        const double* const* draft_qs,
                                        size_t num_branches,
                                        size_t vocab_size,
                                        double* out_marginal,
                                        double* residual_buf,
                                        double* p_tilde_buf) noexcept {
    for (size_t v = 0; v < vocab_size; ++v) {
        out_marginal[v] = 0.0;
        residual_buf[v] = (target_p[v] > 0.0) ? target_p[v] : 0.0;
    }
    double z_surv = 1.0;
    for (size_t k = 0; k < num_branches; ++k) {
        double z = 0.0;
        for (size_t v = 0; v < vocab_size; ++v) z += residual_buf[v];
        if (!(z > 1e-15)) break;
        const double inv_z = 1.0 / z;
        const double* qk = draft_qs[k];
        double r_sum = 0.0;
        for (size_t v = 0; v < vocab_size; ++v) {
            p_tilde_buf[v] = residual_buf[v] * inv_z;
            const double qv = (qk[v] > 0.0) ? qk[v] : 0.0;
            out_marginal[v] += z_surv * std::min(p_tilde_buf[v], qv);
            const double diff = p_tilde_buf[v] - qv;
            residual_buf[v] = (diff > 0.0) ? diff : 0.0;
            r_sum += residual_buf[v];
        }
        z_surv *= r_sum;
    }
    double r_sum = 0.0;
    for (size_t v = 0; v < vocab_size; ++v) r_sum += residual_buf[v];
    if (r_sum > 0.0) {
        const double scale = z_surv / r_sum;
        for (size_t v = 0; v < vocab_size; ++v) {
            out_marginal[v] += scale * residual_buf[v];
        }
    }
}

// ============================================================================
// Stateful Adaptive DP-MTP Tree Policy (zero heap allocations)
// ============================================================================

struct DpMtpTreePolicyConfig {
    double ema_alpha = 0.20;
    double init_alpha = 0.65;
    int warmup_steps = 4;
    int hysteresis_steps = 2;
    bool allow_trees = true;
    bool allow_m9 = false; // Keep false until measured silicon eta < 0.22
};

class DpMtpTreePolicy {
public:
    explicit constexpr DpMtpTreePolicy(const DpMtpTreePolicyConfig& cfg = {}) noexcept
        : cfg_(cfg), mle_(cfg.ema_alpha, cfg.init_alpha) {
        reset(1);
    }

    constexpr void reset(int batch_b = 1) noexcept {
        mle_.reset();
        current_topo_ = pareto_select_topology(batch_b, mle_.alpha_ema(),
                                               cfg_.allow_trees, cfg_.allow_m9);
        cand_id_ = current_topo_.id;
        cand_m_ = current_topo_.num_nodes;
        cand_count_ = 0;
        step_count_ = 0;
        switch_count_ = 0;
    }

    constexpr const DpTreeTopology& observe_tree_step(const std::array<uint8_t, kMaxTreeNodes>& path,
                                                      uint8_t path_len,
                                                      int batch_b = 1) noexcept {
        ++step_count_;
        mle_.observe_tree_step(current_topo_, path, path_len);

        const DpTreeTopology target = pareto_select_topology(batch_b, mle_.alpha_ema(),
                                                             cfg_.allow_trees, cfg_.allow_m9);
        const bool differs = (target.id != current_topo_.id) ||
                             (target.num_nodes != current_topo_.num_nodes);
        const int req_hyst = (cfg_.hysteresis_steps < 1) ? 1 : cfg_.hysteresis_steps;

        if (static_cast<int>(step_count_) <= cfg_.warmup_steps) {
            if (differs) {
                current_topo_ = target;
                ++switch_count_;
            }
            cand_id_ = current_topo_.id;
            cand_m_ = current_topo_.num_nodes;
            cand_count_ = 0;
        } else if (differs) {
            if (target.id == cand_id_ && target.num_nodes == cand_m_) {
                ++cand_count_;
            } else {
                cand_id_ = target.id;
                cand_m_ = target.num_nodes;
                cand_count_ = 1;
            }
            if (cand_count_ >= req_hyst) {
                current_topo_ = target;
                cand_count_ = 0;
                ++switch_count_;
            }
        } else {
            cand_id_ = current_topo_.id;
            cand_m_ = current_topo_.num_nodes;
            cand_count_ = 0;
        }
        return current_topo_;
    }

    constexpr CommitSlotPlan build_commit(uint8_t old_ring_slot,
                                          uint8_t accepted_node,
                                          uint8_t ring_slots = kGdpRingSlots) const noexcept {
        return build_commit_plan(current_topo_, old_ring_slot, accepted_node, ring_slots);
    }

    constexpr uint32_t v_regime_with_topo(uint32_t base_v_regime) const noexcept {
        return pack_v_regime_topo(base_v_regime, current_topo_.id);
    }

    constexpr const DpTreeTopology& current_topology() const noexcept { return current_topo_; }
    constexpr DpTreeTopoId current_topo_id() const noexcept { return current_topo_.id; }
    constexpr double alpha_ema() const noexcept { return mle_.alpha_ema(); }
    constexpr double alpha_mle() const noexcept { return mle_.alpha_mle(); }
    constexpr uint64_t step_count() const noexcept { return step_count_; }
    constexpr uint64_t switch_count() const noexcept { return switch_count_; }
    constexpr const UnbiasedTreeMleEstimator& estimator() const noexcept { return mle_; }

private:
    DpMtpTreePolicyConfig cfg_{};
    UnbiasedTreeMleEstimator mle_{};
    DpTreeTopology current_topo_{};
    DpTreeTopoId cand_id_ = DpTreeTopoId::Single1;
    uint8_t cand_m_ = 1;
    int cand_count_ = 0;
    uint64_t step_count_ = 0;
    uint64_t switch_count_ = 0;
};

// ============================================================================
// Part B: Compact Rank-r GDP-H3 WY State-Delta (S_out = gamma * S_in + U W^T)
// ============================================================================

// Exact byte-accounting for rank-k WY factors (U[H, d_v, k], W[H, d_k, k], gamma[H]) across L layers.
// For Core-v6 GDP-H3 (L=32, H=24, d_v=64, d_k=128, r_hh=3):
//   Full FP32 state S:          25,165,824 B (24.0000 MiB)
//   r=4 (3r=12) @ 1B (FP8/I8):   1,772,544 B ( 1.6904 MiB, 14.20x smaller, B=8 reads 37.52 MiB < 96 MiB MALL)
//   r=4 (3r=12) @ 2B (FP16):     3,542,016 B ( 3.3779 MiB,  7.11x smaller, B=8 reads 51.02 MiB < 96 MiB MALL)
//   r=4 (3r=12) @ 4B (FP32):     7,080,960 B ( 6.7529 MiB,  3.55x smaller, B=8 reads 78.02 MiB < 96 MiB MALL)
//   r=4 (k=4, U:4B, W:2B):       1,575,936 B ( 1.5029 MiB, 15.97x smaller, B=8 reads 36.02 MiB < 96 MiB MALL)
//   r=4 (k=4, U:2B, W:2B):       1,182,720 B ( 1.1279 MiB, 21.28x smaller, B=8 reads 33.02 MiB < 96 MiB MALL)
constexpr size_t wy_delta_bytes(uint32_t layers,
                                uint32_t heads,
                                uint32_t dv,
                                uint32_t dk,
                                uint32_t rank_cols,
                                size_t u_elem_bytes,
                                size_t w_elem_bytes,
                                size_t gamma_elem_bytes = sizeof(float)) noexcept {
    const size_t per_head = static_cast<size_t>(dv) * rank_cols * u_elem_bytes +
                            static_cast<size_t>(dk) * rank_cols * w_elem_bytes +
                            gamma_elem_bytes;
    return static_cast<size_t>(layers) * static_cast<size_t>(heads) * per_head;
}

constexpr size_t wy_sibling_read_bytes(size_t anchor_state_bytes,
                                       uint32_t batch_b,
                                       size_t delta_bytes) noexcept {
    return anchor_state_bytes + static_cast<size_t>(batch_b) * delta_bytes;
}

// Per-head exact FP64 Householder/WY delta anchored at S_0:
//   S_out = gamma * S_0 + U * W^T,   U in R^{Dv x 3r}, W in R^{Dk x 3r}.
// Zero heap allocations; stores exact rank-3r factors for up to MaxSteps tokens.
template <size_t MaxSteps = 4, size_t Dv = kHeadDv, size_t Dk = kHeadDk, size_t Rhh = kHouseholderPerStep>
struct GdpWyHeadDelta {
    static constexpr size_t kMaxRank = MaxSteps * Rhh;

    std::array<double, Dv * kMaxRank> U{}; // row-major [Dv, kMaxRank]
    std::array<double, Dk * kMaxRank> W{}; // row-major [Dk, kMaxRank]
    double gamma = 1.0;
    size_t rank = 0;

    constexpr void reset() noexcept {
        U.fill(0.0);
        W.fill(0.0);
        gamma = 1.0;
        rank = 0;
    }

    // Apply scalar decay S <- g * S directly to (gamma, U). W is unchanged.
    constexpr void apply_decay(double g) noexcept {
        gamma *= g;
        for (size_t i = 0; i < Dv; ++i) {
            double* u_row = &U[i * kMaxRank];
            for (size_t c = 0; c < rank; ++c) {
                u_row[c] *= g;
            }
        }
    }

    // Append one exact rank-1 Householder/DeltaNet update:
    //   S <- S + beta * (v - S * k) * k^T
    // computed against immutable anchor state s0[Dv, Dk] (row-major).
    // Returns false if rank capacity is full.
    constexpr bool append_rank1_from_anchor(const double* s0,
                                            const double* k,
                                            const double* v,
                                            double beta) noexcept {
        if (rank >= kMaxRank) return false;

        // Compute current projection w_dot_k[c] = sum_j W[j, c] * k[j]
        std::array<double, kMaxRank> wt_k{};
        for (size_t j = 0; j < Dk; ++j) {
            const double kj = k[j];
            const double* w_row = &W[j * kMaxRank];
            for (size_t c = 0; c < rank; ++c) {
                wt_k[c] += w_row[c] * kj;
            }
        }

        const size_t col = rank;
        for (size_t i = 0; i < Dv; ++i) {
            const double* s_row = &s0[i * Dk];
            double s0_k = 0.0;
            for (size_t j = 0; j < Dk; ++j) {
                s0_k += s_row[j] * k[j];
            }
            double u_wt_k = 0.0;
            const double* u_row = &U[i * kMaxRank];
            for (size_t c = 0; c < rank; ++c) {
                u_wt_k += u_row[c] * wt_k[c];
            }
            const double pred = gamma * s0_k + u_wt_k;
            U[i * kMaxRank + col] = beta * (v[i] - pred);
        }
        for (size_t j = 0; j < Dk; ++j) {
            W[j * kMaxRank + col] = k[j];
        }
        ++rank;
        return true;
    }

    // Apply exact delta to anchor state: s_out = gamma * s_in + U * W^T.
    constexpr void apply(const double* s_in, double* s_out) const noexcept {
        for (size_t i = 0; i < Dv; ++i) {
            const double* u_row = &U[i * kMaxRank];
            const double* in_row = &s_in[i * Dk];
            double* out_row = &s_out[i * Dk];
            for (size_t j = 0; j < Dk; ++j) {
                double acc = gamma * in_row[j];
                const double* w_row = &W[j * kMaxRank];
                for (size_t c = 0; c < rank; ++c) {
                    acc += u_row[c] * w_row[c];
                }
                out_row[j] = acc;
            }
        }
    }

    // Query output vector o = S_out * q without materializing S_out.
    constexpr void matvec_query(const double* s_in, const double* q, double* out) const noexcept {
        std::array<double, kMaxRank> wt_q{};
        for (size_t j = 0; j < Dk; ++j) {
            const double qj = q[j];
            const double* w_row = &W[j * kMaxRank];
            for (size_t c = 0; c < rank; ++c) {
                wt_q[c] += w_row[c] * qj;
            }
        }
        for (size_t i = 0; i < Dv; ++i) {
            const double* in_row = &s_in[i * Dk];
            double s0_q = 0.0;
            for (size_t j = 0; j < Dk; ++j) {
                s0_q += in_row[j] * q[j];
            }
            double u_wt_q = 0.0;
            const double* u_row = &U[i * kMaxRank];
            for (size_t c = 0; c < rank; ++c) {
                u_wt_q += u_row[c] * wt_q[c];
            }
            out[i] = gamma * s0_q + u_wt_q;
        }
    }
};

// Multi-head layer container: (U[H, d_v, 3r], W[H, d_k, 3r], gamma[H]).
template <size_t Heads = kNumGdpHeads,
          size_t MaxSteps = 4,
          size_t Dv = kHeadDv,
          size_t Dk = kHeadDk,
          size_t Rhh = kHouseholderPerStep>
struct GdpWyRankRDelta {
    static constexpr size_t kHeads = Heads;
    static constexpr size_t kMaxSteps = MaxSteps;
    static constexpr size_t kMaxRank = MaxSteps * Rhh;
    static constexpr size_t kDv = Dv;
    static constexpr size_t kDk = Dk;

    std::array<GdpWyHeadDelta<MaxSteps, Dv, Dk, Rhh>, Heads> heads{};

    constexpr void reset() noexcept {
        for (size_t h = 0; h < Heads; ++h) heads[h].reset();
    }

    // Apply all heads against immutable anchor state s_in[Heads, Dv, Dk] -> s_out[Heads, Dv, Dk].
    constexpr void apply_all(const double* s_in, double* s_out) const noexcept {
        constexpr size_t kHeadStride = Dv * Dk;
        for (size_t h = 0; h < Heads; ++h) {
            heads[h].apply(s_in + h * kHeadStride, s_out + h * kHeadStride);
        }
    }

    static constexpr size_t total_model_bytes(size_t u_elem_bytes,
                                              size_t w_elem_bytes,
                                              size_t gamma_elem_bytes = sizeof(float),
                                              uint32_t layers = kNumGdpLayers) noexcept {
        return wy_delta_bytes(layers,
                              static_cast<uint32_t>(Heads),
                              static_cast<uint32_t>(Dv),
                              static_cast<uint32_t>(Dk),
                              static_cast<uint32_t>(kMaxRank),
                              u_elem_bytes,
                              w_elem_bytes,
                              gamma_elem_bytes);
    }

    static constexpr double compression_vs_fp32_state(size_t u_elem_bytes,
                                                      size_t w_elem_bytes,
                                                      size_t gamma_elem_bytes = sizeof(float),
                                                      uint32_t layers = kNumGdpLayers) noexcept {
        const size_t full = static_cast<size_t>(layers) * Heads * Dv * Dk * sizeof(float);
        const size_t compact = total_model_bytes(u_elem_bytes, w_elem_bytes, gamma_elem_bytes, layers);
        return (compact > 0) ? (static_cast<double>(full) / static_cast<double>(compact)) : 0.0;
    }

    static constexpr bool fits_mall_for_batch(uint32_t batch_b,
                                              size_t u_elem_bytes,
                                              size_t w_elem_bytes,
                                              size_t gamma_elem_bytes = sizeof(float),
                                              uint32_t layers = kNumGdpLayers,
                                              size_t mall_bytes = kMallBudgetBytes) noexcept {
        const size_t anchor = static_cast<size_t>(layers) * Heads * Dv * Dk * sizeof(float);
        const size_t delta = total_model_bytes(u_elem_bytes, w_elem_bytes, gamma_elem_bytes, layers);
        return wy_sibling_read_bytes(anchor, batch_b, delta) < mall_bytes;
    }
};

// ============================================================================
// Part C: O(1) Streaming Online Loop e-Process (Ville Anytime-Valid Bound)
// ============================================================================

struct OnlineLoopEProcessConfig {
    double alpha = 0.01;        // Anytime-valid Ville false-alarm bound (<= 0.01)
    double null_p0 = 0.05;      // Conservative upper bound on benign n-gram repeat probability
    double ema_beta = 0.15;     // Predictable hit-rate EMA smoothing factor (F_{t-1}-measurable!)
    double lambda_max = 0.70;   // Max Kelly bet fraction (strictly < 1 keeps e_t >= 0)
};

// Fixed 16,384-slot FNV-1a n-gram table + strictly predictable Kelly martingale.
// O(1) per token, 0 heap allocations per token.
// By Ville's inequality, for any process with P(repeat_t | F_{t-1}) <= null_p0:
//   P(exists t >= 1 : E_t >= 1 / alpha) <= alpha.
class OnlineLoopEProcess {
public:
    static constexpr size_t kTableSlots = 16384; // 2^14
    static constexpr size_t kTableMask = kTableSlots - 1;
    static constexpr size_t kNgramLen = 4;
    static_assert((kTableSlots & kTableMask) == 0, "kTableSlots must be power of 2");

    struct Slot {
        uint64_t tag = 0;       // full 64-bit FNV-1a digest
        uint32_t last_step = 0; // 1-indexed last seen step (0 = empty)
        uint32_t hits = 0;      // repeat count for diagnostics
    };

    explicit OnlineLoopEProcess(const OnlineLoopEProcessConfig& cfg = {}) noexcept
        : cfg_(cfg) {
        const double a = (cfg_.alpha > 0.0 && cfg_.alpha <= 1.0) ? cfg_.alpha : 0.01;
        threshold_log_ = -std::log(a);
        reset();
    }

    void reset() noexcept {
        table_.fill(Slot{});
        ngram_ring_.fill(0);
        ring_len_ = 0;
        ring_pos_ = 0;
        tokens_observed_ = 0;
        repeat_hits_ = 0;
        log_e_value_ = 0.0;
        p_hat_ema_ = std::clamp(cfg_.null_p0, 1e-6, 0.99);
        lambda_ = 0.0;
        detected_ = false;
        detection_step_ = 0;
    }

    // O(1) per-token update, zero heap allocations.
    // Returns true iff the anytime-valid Ville threshold E_t >= 1/alpha has been crossed.
    bool observe_token(uint32_t token_id) noexcept {
        ++tokens_observed_;
        ngram_ring_[ring_pos_] = token_id;
        ring_pos_ = (ring_pos_ + 1) % kNgramLen;
        if (ring_len_ < kNgramLen) {
            ++ring_len_;
            return detected_;
        }

        const uint64_t digest = fnv1a_current_ngram();
        Slot& slot = table_[static_cast<size_t>(digest) & kTableMask];
        const bool is_repeat = (slot.last_step != 0) && (slot.tag == digest);
        if (is_repeat) {
            ++repeat_hits_;
            ++slot.hits;
            slot.last_step = static_cast<uint32_t>(tokens_observed_);
        } else {
            slot.tag = digest;
            slot.last_step = static_cast<uint32_t>(tokens_observed_);
            slot.hits = 1;
        }

        observe_indicator(is_repeat);
        return detected_;
    }

    // Direct Bernoulli repeat-indicator step (useful for exact Ville null-boundary testing).
    // Strictly predictable: uses lambda_ computed from F_{t-1} BEFORE updating p_hat_ema_.
    bool observe_indicator(bool repeat_hit) noexcept {
        const double p0 = std::clamp(cfg_.null_p0, 1e-6, 0.99);
        const double lam = lambda_; // F_{t-1}-measurable!
        if (lam > 0.0) {
            const double e_t = repeat_hit
                ? (1.0 + lam * (1.0 - p0) / p0)
                : (1.0 - lam);
            log_e_value_ += std::log(std::max(e_t, 1e-300));
            if (!detected_ && log_e_value_ >= threshold_log_) {
                detected_ = true;
                detection_step_ = tokens_observed_;
            }
        }
        // Update predictable Kelly fraction AFTER betting on X_t.
        const double beta = std::clamp(cfg_.ema_beta, 1e-4, 0.99);
        p_hat_ema_ = (1.0 - beta) * p_hat_ema_ + beta * (repeat_hit ? 1.0 : 0.0);
        const double raw_lam = (p_hat_ema_ - p0) / (1.0 - p0);
        lambda_ = std::clamp(raw_lam, 0.0, std::clamp(cfg_.lambda_max, 0.0, 0.99));
        return detected_;
    }

    bool is_loop_detected() const noexcept { return detected_; }
    double log_e_value() const noexcept { return log_e_value_; }
    double e_value() const noexcept {
        return (log_e_value_ >= 700.0) ? std::numeric_limits<double>::infinity()
                                       : std::exp(log_e_value_);
    }
    double threshold_log() const noexcept { return threshold_log_; }
    double alpha() const noexcept { return cfg_.alpha; }
    double current_lambda() const noexcept { return lambda_; }
    double p_hat_ema() const noexcept { return p_hat_ema_; }
    uint64_t tokens_observed() const noexcept { return tokens_observed_; }
    uint64_t repeat_hits() const noexcept { return repeat_hits_; }
    uint64_t detection_step() const noexcept { return detection_step_; }
    static constexpr size_t table_bytes() noexcept { return kTableSlots * sizeof(Slot); }

private:
    uint64_t fnv1a_current_ngram() const noexcept {
        uint64_t h = 14695981039346656037ULL;
        for (size_t i = 0; i < kNgramLen; ++i) {
            const uint32_t tok = ngram_ring_[(ring_pos_ + i) % kNgramLen];
            h ^= static_cast<uint64_t>(tok & 0xFFu);
            h *= 1099511628211ULL;
            h ^= static_cast<uint64_t>((tok >> 8) & 0xFFu);
            h *= 1099511628211ULL;
            h ^= static_cast<uint64_t>((tok >> 16) & 0xFFu);
            h *= 1099511628211ULL;
            h ^= static_cast<uint64_t>((tok >> 24) & 0xFFu);
            h *= 1099511628211ULL;
        }
        return h;
    }

    OnlineLoopEProcessConfig cfg_{};
    double threshold_log_ = 4.605170185988092; // -log(0.01)
    std::array<Slot, kTableSlots> table_{};
    std::array<uint32_t, kNgramLen> ngram_ring_{};
    size_t ring_len_ = 0;
    size_t ring_pos_ = 0;
    uint64_t tokens_observed_ = 0;
    uint64_t repeat_hits_ = 0;
    double log_e_value_ = 0.0;
    double p_hat_ema_ = 0.05;
    double lambda_ = 0.0;
    bool detected_ = false;
    uint64_t detection_step_ = 0;
};

} // namespace hf::nemochonk::dp_tree
