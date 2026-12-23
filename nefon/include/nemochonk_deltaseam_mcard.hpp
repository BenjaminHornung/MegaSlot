#pragma once

// ============================================================================
// Block 7A: Delta-Seam W=32..128 (SA-HYPIC), .mcard Disjoint K_card=256..768
//           Isolated Heap, and NVMe Block Cache Container (NMDSEAM1)
// ----------------------------------------------------------------------------
// Pure C++20 header-only (zero CUDA/HIP/GPU deps, zero subprocess helpers).
//
// Feature Gates (MEGASLOT_* takes precedence over NEFON_* via hf::env::get()):
//   - NEFON_DELTA_SEAM_INJECT    (default 0)
//   - NEFON_MCARD_ISOLATED_HEAP  (default 0)
//
// Core Invariants (External Carbon D1-D7 + Model Team 12:00 Sync):
//   1. .mcard anchors live in a strictly disjoint K_card in [0, 768] indexer
//      heap beside K_live = 2048 — never mixed into the K_live heap.
//   2. Scaled NNLS log-mass prior +eta * beta_c^{TopK} (eta in [0, 2]) is
//      applied ONLY in the isolated K_card heap and K_card attention logits.
//      K_card = 0 returns the live branch bit-for-bit unchanged.
//   3. Exact two-heap online softmax merge matches monolithic softmax over
//      I_live U I_card (bias 0 on I_live, +eta * beta_c on I_card).
//   4. Delta-Seam W in {32, 64, 128} (default 32) folds GDP-H3 affine steps
//      S_t = S_{t-1} A_t + U_t as S_end = S_seam * Phi_{W->end} + B_W (exact
//      at Layer 0; conv_k=4 state fully flushed for W >= 3).
//   5. SA-HYPIC spectral dead-head pruning drops Phi_h (0 B, 0 FLOPs) whenever
//      ||Phi_h||_F < eps_prune (default 1e-3), with exact Frobenius error
//      bound ||S_exact - S_pruned||_F <= ||S_seam||_F * ||Phi_h||_F.
//   6. Deterministic little-endian NMDSEAM1 NVMe container (128-byte header)
//      with strict geometry bounds, zero-reserved checks, overflow guards,
//      and dual 64-bit checksums (FNV-1a-64 + keyed SplitMix-fold64).
// ============================================================================

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "env_compat.hpp"

namespace hf {
namespace nemochonk {
namespace deltaseam {

// ----------------------------------------------------------------------------
// Constants (Aligned with Core v6 / nemochonk_config.hpp / nemochonk_kernels.cuh)
// ----------------------------------------------------------------------------

inline constexpr char     kDeltaSeamMagic[8]                  = {'N','M','D','S','E','A','M','1'};
inline constexpr uint32_t kDeltaSeamFormatVersion             = 1u;
inline constexpr uint32_t kDeltaSeamHeaderBytes               = 128u;

inline constexpr int      kLiveTopKDefault                    = 2048;
inline constexpr int      kDefaultMcardQuotaPerCard           = 256;
inline constexpr int      kMaxMcardQuota                      = 768;
inline constexpr int      kMaxActiveMcards                    = 3;
inline constexpr float    kDefaultMcardEta                    = 1.0f;
inline constexpr int      kManifestMinTokens                  = 64;
inline constexpr int      kManifestMaxTokens                  = 128;

inline constexpr uint32_t kDefaultSeamW                       = 32u;
inline constexpr uint32_t kAnchor16Tokens                     = 16u;
inline constexpr uint32_t kLast4KTailTokens                   = 4096u;
inline constexpr uint32_t kDefaultBlockTokens                 = 32768u;

inline constexpr uint32_t kCoreV6BackboneDsaLayers            = 8u;
inline constexpr uint32_t kCoreV6TotalDsaLayers               = 9u;   // 8 backbone + 1 FastMTP
inline constexpr uint32_t kCoreV6GdpLayers                    = 32u;
inline constexpr uint32_t kCoreV6GdpHeads                     = 24u;
inline constexpr uint32_t kCoreV6GdpDk                        = 128u;
inline constexpr uint32_t kCoreV6GdpDv                        = 64u;
inline constexpr uint32_t kCoreV6GdpConvK                     = 4u;
inline constexpr uint32_t kCoreV6GdpHouseholder               = 3u;
inline constexpr int      kCoreV6MqaQHeads                    = 16;
inline constexpr int      kCoreV6MqaKvHeads                   = 1;
inline constexpr int      kCoreV6MqaHeadDim                   = 256;

inline constexpr uint64_t kCoreV6KvBytesPerTokPerLayer        = 240ULL; // K4V2
inline constexpr uint64_t kCoreV6Int4IdxBytesPerTokPerLayer   = 72ULL;  // INT4 WHT-128
inline constexpr uint64_t kCoreV6WBalsaIdxBytesPerTokPerLayer = 38ULL;  // W-BALSA-38

inline constexpr double   kDefaultSaHypicPruneEps             = 1e-3;
inline constexpr double   kDefaultKlGateThresholdNats         = 0.03;
inline constexpr double   kDefaultTtftTargetMs                = 1500.0;

// Header flags
inline constexpr uint32_t kFlagAnchor16Verified               = 1u << 0;
inline constexpr uint32_t kFlagSaHypicPruned                  = 1u << 1;
inline constexpr uint32_t kFlagPhiInt8                        = 1u << 2;
inline constexpr uint32_t kFlagBiasFp16                       = 1u << 3;

enum class IdxBlockFormat : uint32_t {
    Int4_72B            = 0u, // dsa_layers * 72 * block_tokens
    WBalsa_38B          = 1u, // dsa_layers * 38 * block_tokens
    WBalsa_38B_Backbone8 = 2u, // 8 * 38 * block_tokens (valid when dsa_layers == 9)
};

// ----------------------------------------------------------------------------
// Feature Gates (Pure Parser + Immutable Process-Cached Accessors)
// ----------------------------------------------------------------------------

inline bool parse_bool_flag(const char* raw, bool default_val) noexcept {
    if (raw == nullptr || raw[0] == '\0') {
        return default_val;
    }
    auto lower = [](unsigned char c) noexcept -> char {
        return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : static_cast<char>(c);
    };
    const std::string_view s(raw);
    if (s.size() == 1) {
        if (s[0] == '1') return true;
        if (s[0] == '0') return false;
        return default_val;
    }
    std::string norm;
    norm.reserve(s.size());
    for (unsigned char c : s) {
        if (!std::isspace(c)) {
            norm.push_back(lower(c));
        }
    }
    if (norm == "1" || norm == "true" || norm == "yes" || norm == "on") {
        return true;
    }
    if (norm == "0" || norm == "false" || norm == "no" || norm == "off") {
        return false;
    }
    return default_val;
}

inline bool parse_delta_seam_inject_env() noexcept {
    return parse_bool_flag(hf::env::get("NEFON_DELTA_SEAM_INJECT"), false);
}

inline bool parse_mcard_isolated_heap_env() noexcept {
    return parse_bool_flag(hf::env::get("NEFON_MCARD_ISOLATED_HEAP"), false);
}

inline bool delta_seam_inject_enabled() noexcept {
    static const bool enabled = parse_delta_seam_inject_env();
    return enabled;
}

inline bool mcard_isolated_heap_enabled() noexcept {
    static const bool enabled = parse_mcard_isolated_heap_env();
    return enabled;
}

// ----------------------------------------------------------------------------
// Deterministic Hashes (FNV-1a-64 & SplitMix-Keyed Streaming Fold-64)
// ----------------------------------------------------------------------------

inline constexpr uint64_t kFnv1a64Offset = 14695981039346656037ULL;
inline constexpr uint64_t kFnv1a64Prime  = 1099511628211ULL;

inline uint64_t fnv1a64_update(uint64_t h, const void* data, size_t len) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= kFnv1a64Prime;
    }
    return h;
}

inline uint64_t fnv1a64(const void* data, size_t len) noexcept {
    return fnv1a64_update(kFnv1a64Offset, data, len);
}

inline uint64_t splitmix64_mix(uint64_t z) noexcept {
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Independent second 64-bit integrity tag (128-bit combined with FNV-1a-64).
inline uint64_t keyed_fold64(const void* data, size_t len, uint64_t seed = 0xD7A5E4A16B2C903BULL) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t h = splitmix64_mix(seed ^ static_cast<uint64_t>(len));
    size_t i = 0;
    while (i + 8u <= len) {
        uint64_t w = 0;
        std::memcpy(&w, p + i, 8u);
        h = splitmix64_mix(h ^ w);
        i += 8u;
    }
    if (i < len) {
        uint64_t tail = 0;
        std::memcpy(&tail, p + i, len - i);
        h = splitmix64_mix(h ^ (tail | (static_cast<uint64_t>(len - i) << 56)));
    }
    return splitmix64_mix(h ^ 0xA5A55A5AF0F00F0FULL);
}

// Canonical little-endian wire helpers (strict-aliasing & alignment safe).
inline void put_u32_le(uint8_t* dst, uint32_t v) noexcept {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    dst[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    dst[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

inline void put_u64_le(uint8_t* dst, uint64_t v) noexcept {
    for (int i = 0; i < 8; ++i) {
        dst[i] = static_cast<uint8_t>((v >> (i * 8)) & 0xFFULL);
    }
}

inline uint32_t get_u32_le(const uint8_t* src) noexcept {
    return static_cast<uint32_t>(src[0]) |
           (static_cast<uint32_t>(src[1]) << 8) |
           (static_cast<uint32_t>(src[2]) << 16) |
           (static_cast<uint32_t>(src[3]) << 24);
}

inline uint64_t get_u64_le(const uint8_t* src) noexcept {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(src[i]) << (i * 8);
    }
    return v;
}

// ----------------------------------------------------------------------------
// Component 7A-1: .mcard Disjoint K_card in [0, 768] Isolated Heap & Manifest
// ----------------------------------------------------------------------------

inline float clamp_eta(float eta) noexcept {
    if (!std::isfinite(eta)) return 0.0f;
    if (eta < 0.0f) return 0.0f;
    if (eta > 2.0f) return 2.0f;
    return eta;
}

inline int clamp_k_card_quota(int quota, int max_quota = kMaxMcardQuota) noexcept {
    const int hard_cap = std::min(kMaxMcardQuota, std::max(0, max_quota));
    if (quota <= 0) return 0;
    return std::min(quota, hard_cap);
}

struct LiveCandidate {
    int32_t slot_id = -1;
    float   score   = -std::numeric_limits<float>::infinity();
};

struct McardCandidate {
    int32_t  slot_id   = -1;
    uint16_t card_id   = 0;
    float    score     = -std::numeric_limits<float>::infinity();
    float    beta_topk = 0.0f;  // offline context-free NNLS-calibrated log-mass prior
    float    eta       = kDefaultMcardEta; // clamped strictly to [0.0, 2.0]
};

struct McardMeta {
    std::string card_id;
    std::string title;
    uint64_t    content_hash    = 0;
    uint32_t    original_tokens = 0;
    uint32_t    anchor_count    = 0;
    uint32_t    quota_requested = static_cast<uint32_t>(kDefaultMcardQuotaPerCard);
    float       eta             = kDefaultMcardEta;
};

struct McardMountPlan {
    bool             valid        = false;
    int              active_cards = 0; // <= kMaxActiveMcards (3)
    int              dropped_cards = 0;
    int              total_k_card = 0; // strictly in [0, kMaxMcardQuota (768)]
    std::vector<int> mounted_indices;  // indices into input vector
    std::vector<int> per_card_quota;   // aligned with mounted_indices
};

// Fair proportional cap across at most max_cards <= 3 active cards, strictly
// clamping total K_card <= max_total_quota <= 768.
inline McardMountPlan build_mcard_mount_plan(
    const std::vector<McardMeta>& cards,
    int max_cards       = kMaxActiveMcards,
    int max_total_quota = kMaxMcardQuota)
{
    McardMountPlan plan;
    const int card_cap  = std::min(kMaxActiveMcards, std::max(0, max_cards));
    const int quota_cap = clamp_k_card_quota(max_total_quota, kMaxMcardQuota);
    plan.valid = true;

    std::vector<int> eligible;
    eligible.reserve(cards.size());
    for (size_t i = 0; i < cards.size(); ++i) {
        if (cards[i].anchor_count == 0u || cards[i].quota_requested == 0u) {
            continue;
        }
        eligible.push_back(static_cast<int>(i));
    }

    if (static_cast<int>(eligible.size()) > card_cap) {
        plan.dropped_cards = static_cast<int>(eligible.size()) - card_cap;
        eligible.resize(static_cast<size_t>(card_cap));
    }
    if (eligible.empty() || quota_cap == 0) {
        return plan;
    }

    std::vector<int> wanted(eligible.size(), 0);
    int total_wanted = 0;
    for (size_t k = 0; k < eligible.size(); ++k) {
        const McardMeta& c = cards[static_cast<size_t>(eligible[k])];
        const uint32_t w = std::min(c.anchor_count, c.quota_requested);
        wanted[k] = static_cast<int>(std::min<uint32_t>(w, static_cast<uint32_t>(quota_cap)));
        total_wanted += wanted[k];
    }

    plan.mounted_indices = eligible;
    plan.per_card_quota.assign(eligible.size(), 0);
    plan.active_cards = static_cast<int>(eligible.size());

    if (total_wanted <= quota_cap) {
        plan.per_card_quota = wanted;
        plan.total_k_card = total_wanted;
        return plan;
    }

    // Fair water-filling / round-robin allocation up to quota_cap so no active
    // card is starved (e.g. 3 x 256 = 768, or 3 x 300 -> 256 + 256 + 256 = 768).
    int remaining = quota_cap;
    std::vector<int> cap_left = wanted;
    while (remaining > 0) {
        int active_with_room = 0;
        for (int r : cap_left) {
            if (r > 0) ++active_with_room;
        }
        if (active_with_room == 0) break;
        const int share = std::max(1, remaining / active_with_room);
        int distributed = 0;
        for (size_t k = 0; k < cap_left.size() && remaining > 0; ++k) {
            if (cap_left[k] <= 0) continue;
            const int take = std::min({cap_left[k], share, remaining});
            plan.per_card_quota[k] += take;
            cap_left[k] -= take;
            remaining -= take;
            distributed += take;
        }
        if (distributed == 0) break;
    }
    plan.total_k_card = quota_cap - remaining;
    return plan;
}

struct McardSelectionResult {
    std::vector<int32_t> live_indices;
    std::vector<float>   live_scores;
    std::vector<int32_t> card_indices;
    std::vector<float>   card_raw_scores;
    std::vector<float>   card_adj_scores;
    std::vector<float>   card_betas;
    std::vector<float>   card_etas;
    int                  rejected_overlap_count      = 0;
    int                  rejected_duplicate_count    = 0;
    int                  rejected_invalid_beta_count = 0;
    int                  rejected_invalid_id_count   = 0;
};

// Strictly disjoint two-heap selection:
//   1. Live heap selects I_live (|I_live| <= k_live) with ZERO .mcard input.
//   2. Isolated .mcard heap selects I_card (|I_card| <= clamp(k_card, 0, 768))
//      ranked by score_card(c) + eta * beta_c^{TopK}, rejecting any slot ID
//      present in I_live so I_card \cap I_live = \emptyset always holds.
// Deterministic ordering: (score DESC, slot_id ASC).
inline McardSelectionResult select_disjoint_heaps(
    const std::vector<LiveCandidate>&  live_cands,
    int                                k_live,
    const std::vector<McardCandidate>& card_cands,
    int                                k_card,
    float                              global_eta_override = -1.0f)
{
    McardSelectionResult out;
    const int k_live_eff = std::max(0, k_live);
    const int k_card_eff = clamp_k_card_quota(k_card, kMaxMcardQuota);

    // Step 1: Select I_live from live candidates ONLY (zero .mcard interference).
    if (k_live_eff > 0 && !live_cands.empty()) {
        std::vector<LiveCandidate> valid_live;
        valid_live.reserve(live_cands.size());
        for (const auto& c : live_cands) {
            if (c.slot_id < 0 || !std::isfinite(c.score)) {
                ++out.rejected_invalid_id_count;
                continue;
            }
            valid_live.push_back(c);
        }
        std::sort(valid_live.begin(), valid_live.end(), [](const LiveCandidate& a, const LiveCandidate& b) {
            if (a.score != b.score) return a.score > b.score;
            return a.slot_id < b.slot_id;
        });
        std::unordered_set<int32_t> seen_live;
        seen_live.reserve(static_cast<size_t>(k_live_eff) * 2u + 16u);
        for (const auto& c : valid_live) {
            if (static_cast<int>(out.live_indices.size()) >= k_live_eff) break;
            if (!seen_live.insert(c.slot_id).second) {
                ++out.rejected_duplicate_count;
                continue;
            }
            out.live_indices.push_back(c.slot_id);
            out.live_scores.push_back(c.score);
        }
    }

    // Fast path for K_card == 0: strictly empty card branch.
    if (k_card_eff == 0 || card_cands.empty()) {
        return out;
    }

    // Step 2: Build lookup of I_live for strict disjointness I_card \cap I_live = \emptyset.
    std::unordered_set<int32_t> live_set(out.live_indices.begin(), out.live_indices.end());

    struct RankedCard {
        int32_t slot_id   = -1;
        float   raw_score = 0.0f;
        float   adj_score = 0.0f;
        float   beta_topk = 0.0f;
        float   eta       = 0.0f;
    };
    const bool use_global_eta = (global_eta_override >= 0.0f);
    std::vector<RankedCard> valid_cards;
    valid_cards.reserve(card_cands.size());
    for (const auto& c : card_cands) {
        if (c.slot_id < 0 || !std::isfinite(c.score)) {
            ++out.rejected_invalid_id_count;
            continue;
        }
        if (!std::isfinite(c.beta_topk)) {
            ++out.rejected_invalid_beta_count;
            continue;
        }
        if (live_set.find(c.slot_id) != live_set.end()) {
            ++out.rejected_overlap_count;
            continue;
        }
        const float eta = use_global_eta ? clamp_eta(global_eta_override) : clamp_eta(c.eta);
        const float adj = static_cast<float>(
            static_cast<double>(c.score) + static_cast<double>(eta) * static_cast<double>(c.beta_topk));
        if (!std::isfinite(adj)) {
            ++out.rejected_invalid_beta_count;
            continue;
        }
        valid_cards.push_back(RankedCard{c.slot_id, c.score, adj, c.beta_topk, eta});
    }

    std::sort(valid_cards.begin(), valid_cards.end(), [](const RankedCard& a, const RankedCard& b) {
        if (a.adj_score != b.adj_score) return a.adj_score > b.adj_score;
        return a.slot_id < b.slot_id;
    });

    std::unordered_set<int32_t> seen_card;
    seen_card.reserve(static_cast<size_t>(k_card_eff) * 2u + 16u);
    for (const auto& c : valid_cards) {
        if (static_cast<int>(out.card_indices.size()) >= k_card_eff) break;
        if (!seen_card.insert(c.slot_id).second) {
            ++out.rejected_duplicate_count;
            continue;
        }
        out.card_indices.push_back(c.slot_id);
        out.card_raw_scores.push_back(c.raw_score);
        out.card_adj_scores.push_back(c.adj_score);
        out.card_betas.push_back(c.beta_topk);
        out.card_etas.push_back(c.eta);
    }

    return out;
}

inline bool verify_disjoint_heaps(
    const std::vector<int32_t>& live_indices,
    const std::vector<int32_t>& card_indices,
    int k_live_max = kLiveTopKDefault,
    int k_card_max = kMaxMcardQuota) noexcept
{
    if (k_live_max < 0 || k_card_max < 0 || k_card_max > kMaxMcardQuota) return false;
    if (static_cast<int>(live_indices.size()) > k_live_max) return false;
    if (static_cast<int>(card_indices.size()) > k_card_max) return false;

    std::unordered_set<int32_t> live_set;
    live_set.reserve(live_indices.size() * 2u + 8u);
    for (int32_t id : live_indices) {
        if (id < 0 || !live_set.insert(id).second) return false;
    }
    std::unordered_set<int32_t> card_set;
    card_set.reserve(card_indices.size() * 2u + 8u);
    for (int32_t id : card_indices) {
        if (id < 0 || !card_set.insert(id).second) return false;
        if (live_set.find(id) != live_set.end()) return false;
    }
    return true;
}

// ----------------------------------------------------------------------------
// Exact Two-Heap Online Softmax Composition (FP64 Exact & FP32 Kernel Mirror)
// ----------------------------------------------------------------------------

struct OnlineSoftmaxBranchF64 {
    double              m = -std::numeric_limits<double>::infinity();
    double              l = 0.0;
    std::vector<double> o; // normalized weighted average over branch indices
};

// Computes (m, l, O) over `indices` for query `q[0..d_k)` and flat row-major
// KV tables `keys[slot * d_k ..]`, `vals[slot * d_v ..]`.
// Live branch passes biases == nullptr (0 bias).
// Card branch passes beta_c^{TopK} in `biases` and per-card/global `etas` (or uniform eta).
inline OnlineSoftmaxBranchF64 compute_online_softmax_branch_f64(
    const double*               q,
    const double*               keys,
    const double*               vals,
    const std::vector<int32_t>& indices,
    const float*                biases,
    const float*                etas,
    double                      uniform_eta,
    int                         d_k,
    int                         d_v,
    int32_t                     max_slots)
{
    OnlineSoftmaxBranchF64 st;
    st.o.assign(static_cast<size_t>(std::max(0, d_v)), 0.0);
    if (indices.empty() || d_k <= 0 || d_v <= 0) {
        return st;
    }
    const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(d_k));
    std::vector<double> num(static_cast<size_t>(d_v), 0.0);

    for (size_t i = 0; i < indices.size(); ++i) {
        const int32_t slot = indices[i];
        if (slot < 0 || slot >= max_slots) {
            continue;
        }
        const double* k = keys + static_cast<size_t>(slot) * static_cast<size_t>(d_k);
        const double* v = vals + static_cast<size_t>(slot) * static_cast<size_t>(d_v);
        double dot = 0.0;
        for (int c = 0; c < d_k; ++c) {
            dot += q[c] * k[c];
        }
        double logit = dot * inv_sqrt_d;
        if (biases != nullptr) {
            const double eta_i = (etas != nullptr)
                ? static_cast<double>(clamp_eta(etas[i]))
                : static_cast<double>(clamp_eta(static_cast<float>(uniform_eta)));
            logit += eta_i * static_cast<double>(biases[i]);
        }
        if (st.l == 0.0) {
            st.m = logit;
            st.l = 1.0;
            for (int c = 0; c < d_v; ++c) {
                num[static_cast<size_t>(c)] = v[c];
            }
        } else if (logit > st.m) {
            const double scale = std::exp(st.m - logit);
            st.m = logit;
            st.l = st.l * scale + 1.0;
            for (int c = 0; c < d_v; ++c) {
                num[static_cast<size_t>(c)] = num[static_cast<size_t>(c)] * scale + v[c];
            }
        } else {
            const double w = std::exp(logit - st.m);
            st.l += w;
            for (int c = 0; c < d_v; ++c) {
                num[static_cast<size_t>(c)] += w * v[c];
            }
        }
    }

    if (st.l > 0.0) {
        const double inv_l = 1.0 / st.l;
        for (int c = 0; c < d_v; ++c) {
            st.o[static_cast<size_t>(c)] = num[static_cast<size_t>(c)] * inv_l;
        }
    }
    return st;
}

// Exact log-sum-exp merge of two disjoint online softmax branches.
// Bit-exact fallback guarantee: if card.l == 0.0 (e.g. K_card == 0), returns
// `live` completely untouched (0.0 ULP difference from baseline K_live!).
inline OnlineSoftmaxBranchF64 merge_two_heap_softmax_f64(
    const OnlineSoftmaxBranchF64& live,
    const OnlineSoftmaxBranchF64& card)
{
    if (card.l == 0.0 || !std::isfinite(card.m)) {
        return live;
    }
    if (live.l == 0.0 || !std::isfinite(live.m)) {
        return card;
    }
    const size_t d_v = live.o.size();
    OnlineSoftmaxBranchF64 merged;
    merged.o.assign(d_v, 0.0);

    const double m = std::max(live.m, card.m);
    const double w_live = std::exp(live.m - m) * live.l;
    const double w_card = std::exp(card.m - m) * card.l;
    const double denom  = w_live + w_card;

    merged.m = m;
    merged.l = denom;
    if (denom > 0.0 && card.o.size() == d_v) {
        const double inv_denom = 1.0 / denom;
        for (size_t c = 0; c < d_v; ++c) {
            merged.o[c] = (w_live * live.o[c] + w_card * card.o[c]) * inv_denom;
        }
    }
    return merged;
}

// FP32 kernel-mirror variant (computes logits/exp/merge in FP32 to match GPU path).
struct OnlineSoftmaxBranchF32 {
    float              m = -std::numeric_limits<float>::infinity();
    float              l = 0.0f;
    std::vector<float> o;
};

inline OnlineSoftmaxBranchF32 compute_online_softmax_branch_f32(
    const float*                q,
    const float*                keys,
    const float*                vals,
    const std::vector<int32_t>& indices,
    const float*                biases,
    const float*                etas,
    float                       uniform_eta,
    int                         d_k,
    int                         d_v,
    int32_t                     max_slots)
{
    OnlineSoftmaxBranchF32 st;
    st.o.assign(static_cast<size_t>(std::max(0, d_v)), 0.0f);
    if (indices.empty() || d_k <= 0 || d_v <= 0) {
        return st;
    }
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(d_k));
    std::vector<float> num(static_cast<size_t>(d_v), 0.0f);

    for (size_t i = 0; i < indices.size(); ++i) {
        const int32_t slot = indices[i];
        if (slot < 0 || slot >= max_slots) {
            continue;
        }
        const float* k = keys + static_cast<size_t>(slot) * static_cast<size_t>(d_k);
        const float* v = vals + static_cast<size_t>(slot) * static_cast<size_t>(d_v);
        float dot = 0.0f;
        for (int c = 0; c < d_k; ++c) {
            dot += q[c] * k[c];
        }
        float logit = dot * inv_sqrt_d;
        if (biases != nullptr) {
            const float eta_i = (etas != nullptr) ? clamp_eta(etas[i]) : clamp_eta(uniform_eta);
            logit += eta_i * biases[i];
        }
        if (st.l == 0.0f) {
            st.m = logit;
            st.l = 1.0f;
            for (int c = 0; c < d_v; ++c) num[static_cast<size_t>(c)] = v[c];
        } else if (logit > st.m) {
            const float scale = std::exp(st.m - logit);
            st.m = logit;
            st.l = st.l * scale + 1.0f;
            for (int c = 0; c < d_v; ++c) {
                num[static_cast<size_t>(c)] = num[static_cast<size_t>(c)] * scale + v[c];
            }
        } else {
            const float w = std::exp(logit - st.m);
            st.l += w;
            for (int c = 0; c < d_v; ++c) {
                num[static_cast<size_t>(c)] += w * v[c];
            }
        }
    }

    if (st.l > 0.0f) {
        const float inv_l = 1.0f / st.l;
        for (int c = 0; c < d_v; ++c) {
            st.o[static_cast<size_t>(c)] = num[static_cast<size_t>(c)] * inv_l;
        }
    }
    return st;
}

inline OnlineSoftmaxBranchF32 merge_two_heap_softmax_f32(
    const OnlineSoftmaxBranchF32& live,
    const OnlineSoftmaxBranchF32& card)
{
    if (card.l == 0.0f || !std::isfinite(card.m)) {
        return live;
    }
    if (live.l == 0.0f || !std::isfinite(live.m)) {
        return card;
    }
    const size_t d_v = live.o.size();
    OnlineSoftmaxBranchF32 merged;
    merged.o.assign(d_v, 0.0f);
    const float m = std::max(live.m, card.m);
    const float w_live = std::exp(live.m - m) * live.l;
    const float w_card = std::exp(card.m - m) * card.l;
    const float denom  = w_live + w_card;
    merged.m = m;
    merged.l = denom;
    if (denom > 0.0f && card.o.size() == d_v) {
        const float inv_denom = 1.0f / denom;
        for (size_t c = 0; c < d_v; ++c) {
            merged.o[c] = (w_live * live.o[c] + w_card * card.o[c]) * inv_denom;
        }
    }
    return merged;
}

// ----------------------------------------------------------------------------
// [MOUNTED MCARD] Structured 64-128 Token Manifest Metadata Generator
// ----------------------------------------------------------------------------

inline int estimate_manifest_tokens(const std::string& text) noexcept {
    int count = 0;
    bool in_word = false;
    for (unsigned char ch : text) {
        if (std::isspace(ch)) {
            in_word = false;
        } else if (std::isalnum(ch) || ch == '_' || ch == '-') {
            if (!in_word) {
                ++count;
                in_word = true;
            }
        } else {
            // Treat punctuation/delimiters conservatively as separate sub-tokens.
            ++count;
            in_word = false;
        }
    }
    return count;
}

struct McardManifest {
    std::string text;
    int         approx_tokens = 0;
    bool        within_budget = true;
};

// Generates a deterministic [MOUNTED MCARD] manifest for GDP-H3 awareness
// without mixing .mcard anchors into K_live. For 1..3 mounted cards, targets
// [64, 128] tokens strictly.
inline McardManifest generate_mounted_mcard_manifest(
    const std::vector<McardMeta>& cards,
    const McardMountPlan&         plan,
    int                           min_tokens = kManifestMinTokens,
    int                           max_tokens = kManifestMaxTokens)
{
    McardManifest out;
    if (plan.active_cards == 0 || plan.mounted_indices.empty()) {
        out.within_budget = true;
        return out;
    }

    auto sanitize_token = [](const std::string& s, size_t max_len) {
        std::string r;
        r.reserve(std::min(s.size(), max_len));
        for (char c : s) {
            if (r.size() >= max_len) break;
            if (std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-') {
                r.push_back(c);
            } else if (c == ' ' || c == '.') {
                if (!r.empty() && r.back() != '_') r.push_back('_');
            }
        }
        if (r.empty()) r = "card";
        return r;
    };

    auto build_with_title_cap = [&](size_t title_cap, bool include_hash, bool include_verbose_footer) {
        std::ostringstream os;
        os << "[MOUNTED MCARD] active " << plan.active_cards
           << " quota " << plan.total_k_card
           << " live " << kLiveTopKDefault
           << " isolated disjoint\n";
        for (size_t k = 0; k < plan.mounted_indices.size(); ++k) {
            const McardMeta& c = cards[static_cast<size_t>(plan.mounted_indices[k])];
            const int q = plan.per_card_quota[k];
            os << "card " << (k + 1)
               << " id " << sanitize_token(c.card_id, 12)
               << " title " << sanitize_token(c.title, title_cap)
               << " tok " << c.original_tokens
               << " q " << q
               << " eta " << static_cast<int>(std::lround(clamp_eta(c.eta) * 100.0f));
            if (include_hash) {
                char hex[17];
                std::snprintf(hex, sizeof(hex), "%08x", static_cast<unsigned>(c.content_hash & 0xFFFFFFFFULL));
                os << " h " << hex;
            }
            os << "\n";
        }
        os << "mode sparse topk nnls prior disjoint heap no live mix\n";
        if (include_verbose_footer) {
            os << "policy query mounted domain anchors through isolated card heap only\n";
            os << "awareness linear state holds manifest while live window stays exact\n";
            os << "bounds card quota capped seven hundred sixty eight live heap fixed two thousand forty eight\n";
            os << "safety zero beta bias on live keys prior applied strictly on mounted card slots\n";
        }
        os << "[/MOUNTED MCARD]";
        return os.str();
    };

    // Start compact, then expand or tighten to land strictly inside [min_tokens, max_tokens].
    std::string best = build_with_title_cap(16, true, false);
    int tok = estimate_manifest_tokens(best);
    if (tok < min_tokens) {
        best = build_with_title_cap(16, true, true);
        tok = estimate_manifest_tokens(best);
    }
    if (tok > max_tokens) {
        best = build_with_title_cap(10, true, false);
        tok = estimate_manifest_tokens(best);
    }
    if (tok > max_tokens) {
        best = build_with_title_cap(8, false, false);
        tok = estimate_manifest_tokens(best);
    }
    // Fine-grain deterministic filler (single word descriptors) if still under min_tokens.
    static constexpr const char* kPadWords[] = {
        "anchor", "scope", "static", "domain", "verified", "readonly",
        "nnls", "calibrated", "disjoint", "heap", "isolation", "active",
        "sink", "safe", "quota", "guarded", "prior", "bounded",
        "routing", "ready", "manifest", "stable", "cache", "mounted"
    };
    size_t pad_idx = 0;
    if (tok < min_tokens) {
        const std::string close_tag = "[/MOUNTED MCARD]";
        const size_t pos = best.rfind(close_tag);
        if (pos != std::string::npos) {
            std::string body = best.substr(0, pos);
            while (tok < min_tokens && pad_idx < 128) {
                if (pad_idx % 8 == 0) body += "meta ";
                body += kPadWords[pad_idx % (sizeof(kPadWords) / sizeof(kPadWords[0]))];
                body += " ";
                ++pad_idx;
                tok = estimate_manifest_tokens(body + close_tag);
            }
            best = body + close_tag;
        }
    }
    // Deterministic trim if still above max_tokens.
    if (tok > max_tokens) {
        const std::string close_tag = " [/MOUNTED MCARD]";
        std::istringstream is(best);
        std::string word;
        std::string trimmed;
        int kept = 0;
        const int close_toks = estimate_manifest_tokens(close_tag);
        while (is >> word) {
            const int wt = estimate_manifest_tokens(word);
            if (kept + wt + close_toks > max_tokens) break;
            if (!trimmed.empty()) trimmed.push_back(' ');
            trimmed += word;
            kept += wt;
        }
        best = trimmed + close_tag;
        tok = estimate_manifest_tokens(best);
    }

    out.text = std::move(best);
    out.approx_tokens = tok;
    out.within_budget = (tok >= min_tokens && tok <= max_tokens);
    return out;
}

// ----------------------------------------------------------------------------
// Component 7A-2: Delta-Seam W in {32, 64, 128} (SA-HYPIC) Affine Fold
// ----------------------------------------------------------------------------

inline constexpr bool is_valid_seam_w(uint32_t w) noexcept {
    return w == 32u || w == 64u || w == 128u;
}

// Dense row-major matrix helper (small/medium FP64 matrices for exact math & proofs).
inline std::vector<double> matmul_f64(
    const double* A, int M, int K,
    const double* B, int N)
{
    std::vector<double> C(static_cast<size_t>(M) * static_cast<size_t>(N), 0.0);
    for (int i = 0; i < M; ++i) {
        const double* ai = A + static_cast<size_t>(i) * static_cast<size_t>(K);
        double* ci = C.data() + static_cast<size_t>(i) * static_cast<size_t>(N);
        for (int k = 0; k < K; ++k) {
            const double aik = ai[k];
            if (aik == 0.0) continue;
            const double* bk = B + static_cast<size_t>(k) * static_cast<size_t>(N);
            for (int j = 0; j < N; ++j) {
                ci[j] += aik * bk[j];
            }
        }
    }
    return C;
}

inline double frobenius_norm_f64(const std::vector<double>& M) noexcept {
    double sum_sq = 0.0;
    for (double x : M) {
        sum_sq += x * x;
    }
    return std::sqrt(sum_sq);
}

inline double frobenius_diff_f64(const std::vector<double>& A, const std::vector<double>& B) noexcept {
    if (A.size() != B.size()) return std::numeric_limits<double>::infinity();
    double sum_sq = 0.0;
    for (size_t i = 0; i < A.size(); ++i) {
        const double d = A[i] - B[i];
        sum_sq += d * d;
    }
    return std::sqrt(sum_sq);
}

// Exact Layer-0 GDP-H3 single-token affine step:
//   S_t = S_{t-1} * A_t + U_t
// where S_t in R^{d_v x d_k}, A_t in R^{d_k x d_k}, U_t in R^{d_v x d_k}.
struct GdpAffineStep {
    int                 d_k = 0;
    int                 d_v = 0;
    std::vector<double> A; // [d_k, d_k]
    std::vector<double> U; // [d_v, d_k]
};

// Direct Householder-R GDP-H3 recurrence step (matches nemochonk_kernels.cuh):
//   S <- alpha * S   (where alpha = exp(g_t) in (0, 1])
//   for u = 0..R-1:
//     S <- S * (I - beta_u * k_u k_u^T) + beta_u * v_u k_u^T
inline void apply_gdp_householder_direct_f64(
    std::vector<double>& S, // [d_v, d_k] updated in-place
    int                  d_k,
    int                  d_v,
    double               alpha,
    const double*        betas, // [R]
    const double*        ks,    // [R, d_k]
    const double*        vs,    // [R, d_v]
    int                  R)
{
    for (double& x : S) {
        x *= alpha;
    }
    std::vector<double> s_dot_k(static_cast<size_t>(d_v), 0.0);
    for (int u = 0; u < R; ++u) {
        const double beta_u = betas[u];
        const double* ku = ks + static_cast<size_t>(u) * static_cast<size_t>(d_k);
        const double* vu = vs + static_cast<size_t>(u) * static_cast<size_t>(d_v);
        for (int r = 0; r < d_v; ++r) {
            double acc = 0.0;
            const double* sr = S.data() + static_cast<size_t>(r) * static_cast<size_t>(d_k);
            for (int c = 0; c < d_k; ++c) {
                acc += sr[c] * ku[c];
            }
            s_dot_k[static_cast<size_t>(r)] = acc;
        }
        for (int r = 0; r < d_v; ++r) {
            const double coeff = beta_u * (vu[r] - s_dot_k[static_cast<size_t>(r)]);
            double* sr = S.data() + static_cast<size_t>(r) * static_cast<size_t>(d_k);
            for (int c = 0; c < d_k; ++c) {
                sr[c] += coeff * ku[c];
            }
        }
    }
}

// Constructs exact affine transition (A_t, U_t) equivalent to
// apply_gdp_householder_direct_f64 for ANY incoming state S_{t-1}.
inline GdpAffineStep build_gdp_householder_step_f64(
    int           d_k,
    int           d_v,
    double        alpha,
    const double* betas,
    const double* ks,
    const double* vs,
    int           R)
{
    GdpAffineStep step;
    step.d_k = d_k;
    step.d_v = d_v;
    step.A.assign(static_cast<size_t>(d_k) * static_cast<size_t>(d_k), 0.0);
    step.U.assign(static_cast<size_t>(d_v) * static_cast<size_t>(d_k), 0.0);
    for (int i = 0; i < d_k; ++i) {
        step.A[static_cast<size_t>(i) * static_cast<size_t>(d_k) + static_cast<size_t>(i)] = alpha;
    }
    std::vector<double> col(static_cast<size_t>(d_k), 0.0);
    std::vector<double> dot_u(static_cast<size_t>(d_v), 0.0);
    for (int u = 0; u < R; ++u) {
        const double beta_u = betas[u];
        const double* ku = ks + static_cast<size_t>(u) * static_cast<size_t>(d_k);
        const double* vu = vs + static_cast<size_t>(u) * static_cast<size_t>(d_v);

        // Right-multiply A by (I - beta_u k_u k_u^T)
        for (int r = 0; r < d_k; ++r) {
            double acc = 0.0;
            double* ar = step.A.data() + static_cast<size_t>(r) * static_cast<size_t>(d_k);
            for (int c = 0; c < d_k; ++c) acc += ar[c] * ku[c];
            col[static_cast<size_t>(r)] = acc * beta_u;
        }
        for (int r = 0; r < d_k; ++r) {
            const double cr = col[static_cast<size_t>(r)];
            double* ar = step.A.data() + static_cast<size_t>(r) * static_cast<size_t>(d_k);
            for (int c = 0; c < d_k; ++c) ar[c] -= cr * ku[c];
        }

        // Update U <- U * (I - beta_u k_u k_u^T) + beta_u * v_u k_u^T
        for (int r = 0; r < d_v; ++r) {
            double acc = 0.0;
            const double* ur = step.U.data() + static_cast<size_t>(r) * static_cast<size_t>(d_k);
            for (int c = 0; c < d_k; ++c) acc += ur[c] * ku[c];
            dot_u[static_cast<size_t>(r)] = acc;
        }
        for (int r = 0; r < d_v; ++r) {
            const double coeff = beta_u * (vu[r] - dot_u[static_cast<size_t>(r)]);
            double* ur = step.U.data() + static_cast<size_t>(r) * static_cast<size_t>(d_k);
            for (int c = 0; c < d_k; ++c) ur[c] += coeff * ku[c];
        }
    }
    return step;
}

inline GdpAffineStep identity_gdp_affine(int d_k, int d_v) {
    GdpAffineStep op;
    op.d_k = d_k;
    op.d_v = d_v;
    op.A.assign(static_cast<size_t>(d_k) * static_cast<size_t>(d_k), 0.0);
    op.U.assign(static_cast<size_t>(d_v) * static_cast<size_t>(d_k), 0.0);
    for (int i = 0; i < d_k; ++i) {
        op.A[static_cast<size_t>(i) * static_cast<size_t>(d_k) + static_cast<size_t>(i)] = 1.0;
    }
    return op;
}

// Associative monoid composition: apply `first` then `second`.
//   S_end = (S_0 * A_1 + U_1) * A_2 + U_2 = S_0 * (A_1 A_2) + (U_1 A_2 + U_2)
inline GdpAffineStep compose_gdp_affine(const GdpAffineStep& first, const GdpAffineStep& second) {
    GdpAffineStep out;
    out.d_k = first.d_k;
    out.d_v = first.d_v;
    out.A = matmul_f64(first.A.data(), first.d_k, first.d_k, second.A.data(), second.d_k);
    out.U = matmul_f64(first.U.data(), first.d_v, first.d_k, second.A.data(), second.d_k);
    for (size_t i = 0; i < out.U.size(); ++i) {
        out.U[i] += second.U[i];
    }
    return out;
}

// Fold sequence of steps [start_idx, end_idx) into (Phi, B).
inline GdpAffineStep fold_gdp_affine_range(
    const std::vector<GdpAffineStep>& steps,
    size_t                            start_idx,
    size_t                            end_idx,
    int                               d_k,
    int                               d_v)
{
    GdpAffineStep acc = identity_gdp_affine(d_k, d_v);
    for (size_t t = start_idx; t < end_idx; ++t) {
        acc = compose_gdp_affine(acc, steps[t]);
    }
    return acc;
}

inline std::vector<double> apply_gdp_affine_state(
    const std::vector<double>& S_in,
    const GdpAffineStep&       op)
{
    std::vector<double> out = matmul_f64(S_in.data(), op.d_v, op.d_k, op.A.data(), op.d_k);
    for (size_t i = 0; i < out.size(); ++i) {
        out[i] += op.U[i];
    }
    return out;
}

// Compiled SA-HYPIC per-head seam operator with spectral dead-head pruning.
// If ||Phi_h||_F < eps_prune, Phi_h is dropped (0 B stored, 0 FLOPs executed)
// and S_end_h = B_{W,h} directly, with provable error bound:
//   ||S_exact - S_pruned||_F = ||S_seam * Phi_h||_F <= ||S_seam||_F * ||Phi_h||_F.
struct SaHypicHeadOp {
    int                 d_k          = 0;
    int                 d_v          = 0;
    double              phi_fro_norm = 0.0;
    double              eps_prune    = kDefaultSaHypicPruneEps;
    bool                pruned_dead  = false;
    std::vector<double> phi;  // empty (0 B) when pruned_dead == true
    std::vector<double> bias; // B_{W,h} [d_v, d_k]
};

inline SaHypicHeadOp compile_sa_hypic_head_op(
    const GdpAffineStep& suffix_op,
    double               eps_prune = kDefaultSaHypicPruneEps)
{
    SaHypicHeadOp h;
    h.d_k = suffix_op.d_k;
    h.d_v = suffix_op.d_v;
    h.eps_prune = eps_prune;
    h.phi_fro_norm = frobenius_norm_f64(suffix_op.A);
    h.bias = suffix_op.U;
    if (h.phi_fro_norm < eps_prune) {
        h.pruned_dead = true;
        h.phi.clear();
        h.phi.shrink_to_fit();
    } else {
        h.pruned_dead = false;
        h.phi = suffix_op.A;
    }
    return h;
}

inline std::vector<double> apply_sa_hypic_head(
    const std::vector<double>& S_seam,
    const SaHypicHeadOp&       op)
{
    if (op.pruned_dead) {
        return op.bias; // 0 FLOPs!
    }
    std::vector<double> out = matmul_f64(S_seam.data(), op.d_v, op.d_k, op.phi.data(), op.d_k);
    for (size_t i = 0; i < out.size(); ++i) {
        out[i] += op.bias[i];
    }
    return out;
}

inline constexpr double sa_hypic_prune_error_bound(double s_seam_fro_norm, double phi_fro_norm) noexcept {
    return s_seam_fro_norm * phi_fro_norm;
}

struct SaHypicHeadStats {
    size_t total_heads     = 0;
    size_t live_heads      = 0;
    size_t pruned_heads    = 0;
    size_t phi_bytes_dense = 0; // INT8 Phi if unpruned
    size_t phi_bytes_kept  = 0; // INT8 Phi after dead-head pruning (0 B for dead heads)
    size_t bias_bytes      = 0; // FP16 or INT8 B_W
    size_t meta_bytes      = 0; // bitmask + per-head scales
    size_t total_bytes     = 0;
};

inline SaHypicHeadStats compute_sa_hypic_bytes(
    uint32_t gdp_layers,
    uint32_t gdp_heads,
    uint32_t live_heads_total,
    uint32_t d_k       = kCoreV6GdpDk,
    uint32_t d_v       = kCoreV6GdpDv,
    bool     phi_int8  = true,
    bool     bias_fp16 = true) noexcept
{
    SaHypicHeadStats s;
    s.total_heads = static_cast<size_t>(gdp_layers) * static_cast<size_t>(gdp_heads);
    s.live_heads = std::min<size_t>(s.total_heads, static_cast<size_t>(live_heads_total));
    s.pruned_heads = s.total_heads - s.live_heads;
    const size_t phi_elems = static_cast<size_t>(d_k) * static_cast<size_t>(d_k);
    const size_t bias_elems = static_cast<size_t>(d_v) * static_cast<size_t>(d_k);
    const size_t phi_bpe = phi_int8 ? 1u : 2u;
    const size_t bias_bpe = bias_fp16 ? 2u : 1u;
    s.phi_bytes_dense = s.total_heads * phi_elems * phi_bpe;
    s.phi_bytes_kept  = s.live_heads * phi_elems * phi_bpe;
    s.bias_bytes      = s.total_heads * bias_elems * bias_bpe;
    // Metadata: 1-bit pruned mask per head (rounded to bytes/layer) + 4B FP32 scale per live Phi + 4B scale per B_W.
    const size_t mask_bytes = static_cast<size_t>(gdp_layers) * ((static_cast<size_t>(gdp_heads) + 7u) / 8u);
    s.meta_bytes = mask_bytes + (phi_int8 ? s.live_heads * 4u : 0u) + (bias_fp16 ? 0u : s.total_heads * 4u);
    s.total_bytes = s.phi_bytes_kept + s.bias_bytes + s.meta_bytes;
    return s;
}

// ----------------------------------------------------------------------------
// [Anchor_16] BOS-Anchored Caching Descriptor & Last-4K Window / TTFT Planner
// ----------------------------------------------------------------------------

struct Anchor16Descriptor {
    std::array<int32_t, kAnchor16Tokens> bos_tokens{};
    uint64_t anchor16_hash = 0;
    uint32_t dsa_layers    = kCoreV6BackboneDsaLayers; // 8 backbone DSA layers
    bool     sink_anchored = false;
};

inline uint64_t compute_anchor16_hash(const std::array<int32_t, kAnchor16Tokens>& bos_tokens) noexcept {
    uint8_t buf[kAnchor16Tokens * 4];
    for (size_t i = 0; i < kAnchor16Tokens; ++i) {
        put_u32_le(buf + i * 4, static_cast<uint32_t>(bos_tokens[i]));
    }
    return fnv1a64(buf, sizeof(buf));
}

inline Anchor16Descriptor make_anchor16_descriptor(
    const std::array<int32_t, kAnchor16Tokens>& bos_tokens,
    uint64_t                                    canonical_bos_hash,
    uint32_t                                    dsa_layers = kCoreV6BackboneDsaLayers) noexcept
{
    Anchor16Descriptor d;
    d.bos_tokens = bos_tokens;
    d.anchor16_hash = compute_anchor16_hash(bos_tokens);
    d.dsa_layers = dsa_layers;
    d.sink_anchored = (d.anchor16_hash == canonical_bos_hash && dsa_layers >= kCoreV6BackboneDsaLayers);
    return d;
}

inline bool validate_anchor16(
    const Anchor16Descriptor& desc,
    uint64_t                  expected_hash,
    uint32_t                  required_dsa_layers = kCoreV6BackboneDsaLayers) noexcept
{
    return desc.sink_anchored &&
           desc.dsa_layers >= required_dsa_layers &&
           desc.anchor16_hash == expected_hash &&
           compute_anchor16_hash(desc.bos_tokens) == expected_hash;
}

struct InjectionPlannerParams {
    size_t   total_injected_tokens = 262144u; // 256K
    uint32_t block_tokens          = kDefaultBlockTokens; // 32K
    uint32_t seam_w                = kDefaultSeamW;       // 32
    uint32_t last_tail_tokens      = kLast4KTailTokens;   // 4096
    uint32_t avg_live_heads_layer  = 9u;                  // 7-11 of 24 heads survive
    IdxBlockFormat idx_format      = IdxBlockFormat::WBalsa_38B_Backbone8;
    double   prefill_tok_per_s     = 3200.0; // Core v6 measured range: 2800-3200 tok/s
    double   nvme_gb_per_s         = 5.5;    // Gen4 NVMe ext4 O_DIRECT sustained read
    double   pcie_gb_per_s         = 25.0;   // PCIe 4.0 x16 H2D DMA sustained
    double   matmul_gflops_per_s   = 10000.0; // 10 TFLOP/s conservative FP32 matmul throughput
};

struct InjectionWindowPlan {
    bool     valid                  = false;
    uint32_t num_blocks             = 0;
    uint32_t seam_w                 = 0;
    uint32_t anchor16_per_block     = kAnchor16Tokens;
    uint32_t last_tail_tokens       = 0;
    size_t   total_seam_tokens      = 0;
    uint64_t bytes_per_block_kv_idx = 0;
    uint64_t total_nvme_bytes       = 0;
    double   seam_replay_ms         = 0.0;
    double   sa_hypic_fold_ms       = 0.0;
    double   nvme_read_ms           = 0.0;
    double   pcie_dma_ms            = 0.0;
    double   last_tail_replay_ms    = 0.0;
    double   tail_512_ms            = 0.0; // reference for 512-tok tail (~160 ms @ 3200 tok/s)
    double   total_ttft_serial_ms   = 0.0;
    double   total_ttft_pipelined_ms = 0.0; // NVMe overlapped behind replay/tail
    bool     meets_ttft_1500ms_pipelined = false;
};

inline InjectionWindowPlan plan_delta_seam_injection(const InjectionPlannerParams& p) noexcept {
    InjectionWindowPlan plan;
    if (!is_valid_seam_w(p.seam_w) || p.block_tokens == 0u ||
        p.prefill_tok_per_s <= 0.0 || p.nvme_gb_per_s <= 0.0 ||
        p.pcie_gb_per_s <= 0.0 || p.matmul_gflops_per_s <= 0.0) {
        return plan;
    }
    plan.valid = true;
    plan.seam_w = p.seam_w;
    plan.last_tail_tokens = p.last_tail_tokens;
    plan.num_blocks = static_cast<uint32_t>(
        (p.total_injected_tokens + static_cast<size_t>(p.block_tokens) - 1u) /
        static_cast<size_t>(p.block_tokens));
    plan.total_seam_tokens = static_cast<size_t>(plan.num_blocks) * static_cast<size_t>(p.seam_w);

    const uint64_t kv_b = kCoreV6TotalDsaLayers * kCoreV6KvBytesPerTokPerLayer * p.block_tokens;
    uint64_t idx_b = 0;
    if (p.idx_format == IdxBlockFormat::Int4_72B) {
        idx_b = kCoreV6TotalDsaLayers * kCoreV6Int4IdxBytesPerTokPerLayer * p.block_tokens;
    } else if (p.idx_format == IdxBlockFormat::WBalsa_38B) {
        idx_b = kCoreV6TotalDsaLayers * kCoreV6WBalsaIdxBytesPerTokPerLayer * p.block_tokens;
    } else {
        idx_b = kCoreV6BackboneDsaLayers * kCoreV6WBalsaIdxBytesPerTokPerLayer * p.block_tokens;
    }
    const uint32_t live_total = kCoreV6GdpLayers * std::min(p.avg_live_heads_layer, kCoreV6GdpHeads);
    const SaHypicHeadStats hypic = compute_sa_hypic_bytes(
        kCoreV6GdpLayers, kCoreV6GdpHeads, live_total, kCoreV6GdpDk, kCoreV6GdpDv, true, false);
    plan.bytes_per_block_kv_idx = kv_b + idx_b;
    plan.total_nvme_bytes = static_cast<uint64_t>(plan.num_blocks) * (kv_b + idx_b + hypic.total_bytes);

    plan.seam_replay_ms      = 1000.0 * static_cast<double>(plan.total_seam_tokens) / p.prefill_tok_per_s;
    plan.last_tail_replay_ms = 1000.0 * static_cast<double>(p.last_tail_tokens) / p.prefill_tok_per_s;
    plan.tail_512_ms         = 1000.0 * 512.0 / p.prefill_tok_per_s;
    // FLOPs for S_seam * Phi + B across live heads: 2 * d_v * d_k * d_k per live head per block.
    const double flops = static_cast<double>(plan.num_blocks) * static_cast<double>(live_total) *
                         2.0 * static_cast<double>(kCoreV6GdpDv) *
                         static_cast<double>(kCoreV6GdpDk) * static_cast<double>(kCoreV6GdpDk);
    plan.sa_hypic_fold_ms = 1000.0 * flops / (p.matmul_gflops_per_s * 1e9);
    plan.nvme_read_ms     = 1000.0 * static_cast<double>(plan.total_nvme_bytes) / (p.nvme_gb_per_s * 1e9);
    plan.pcie_dma_ms      = 1000.0 * static_cast<double>(plan.total_nvme_bytes) / (p.pcie_gb_per_s * 1e9);

    plan.total_ttft_serial_ms =
        plan.nvme_read_ms + plan.pcie_dma_ms + plan.seam_replay_ms + plan.sa_hypic_fold_ms + plan.last_tail_replay_ms;
    // Pipelined critical path over N blocks: block 0 must be read from NVMe before
    // seam 0 runs, then subsequent NVMe reads + PCIe DMAs overlap with seam/tail compute.
    const double n_blk = static_cast<double>(std::max<uint32_t>(1u, plan.num_blocks));
    const double compute_ms = plan.seam_replay_ms + plan.sa_hypic_fold_ms + plan.last_tail_replay_ms;
    const double io_bound_ms = plan.nvme_read_ms + (plan.pcie_dma_ms / n_blk);
    const double compute_bound_ms = (plan.nvme_read_ms / n_blk) + (plan.pcie_dma_ms / n_blk) + compute_ms;
    plan.total_ttft_pipelined_ms = std::max(io_bound_ms, compute_bound_ms);
    plan.meets_ttft_1500ms_pipelined = (plan.total_ttft_pipelined_ms <= kDefaultTtftTargetMs);
    return plan;
}

// ----------------------------------------------------------------------------
// 40-Layer End-Logit-KL Gate Evaluator (KL(P_full || P_seam) <= 0.03 nats)
// ----------------------------------------------------------------------------

inline double kl_divergence_logits_f64(
    const double* logits_full,
    const double* logits_seam,
    size_t        vocab_size) noexcept
{
    if (logits_full == nullptr || logits_seam == nullptr || vocab_size == 0u) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    double max_f = -std::numeric_limits<double>::infinity();
    double max_s = -std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < vocab_size; ++i) {
        if (!std::isfinite(logits_full[i]) || !std::isfinite(logits_seam[i])) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        max_f = std::max(max_f, logits_full[i]);
        max_s = std::max(max_s, logits_seam[i]);
    }
    double sum_f = 0.0;
    double sum_s = 0.0;
    for (size_t i = 0; i < vocab_size; ++i) {
        sum_f += std::exp(logits_full[i] - max_f);
        sum_s += std::exp(logits_seam[i] - max_s);
    }
    const double lse_f = max_f + std::log(sum_f);
    const double lse_s = max_s + std::log(sum_s);
    double kl = 0.0;
    for (size_t i = 0; i < vocab_size; ++i) {
        const double log_pf = logits_full[i] - lse_f;
        const double log_ps = logits_seam[i] - lse_s;
        const double pf = std::exp(log_pf);
        if (pf > 0.0) {
            kl += pf * (log_pf - log_ps);
        }
    }
    if (kl < 0.0 && kl > -1e-12) {
        kl = 0.0;
    }
    return kl;
}

struct KlGateReport {
    bool     pass         = false;
    bool     valid_seam_w = false;
    uint32_t seam_w       = 0;
    size_t   num_blocks   = 0;
    double   mean_kl      = 0.0;
    double   max_kl       = 0.0;
    double   p95_kl       = 0.0;
    double   threshold    = kDefaultKlGateThresholdNats;
};

inline KlGateReport evaluate_40layer_kl_gate(
    const std::vector<double>& block_kls,
    uint32_t                   seam_w,
    double                     threshold = kDefaultKlGateThresholdNats)
{
    KlGateReport r;
    r.seam_w = seam_w;
    r.valid_seam_w = is_valid_seam_w(seam_w);
    r.num_blocks = block_kls.size();
    r.threshold = threshold;
    if (!r.valid_seam_w || block_kls.empty() || !std::isfinite(threshold) || threshold < 0.0) {
        return r;
    }
    std::vector<double> sorted = block_kls;
    double sum = 0.0;
    for (double v : sorted) {
        if (!std::isfinite(v) || v < 0.0) {
            return r;
        }
        sum += v;
    }
    std::sort(sorted.begin(), sorted.end());
    r.mean_kl = sum / static_cast<double>(sorted.size());
    r.max_kl  = sorted.back();
    const size_t p95_idx = std::min<size_t>(
        sorted.size() - 1u,
        static_cast<size_t>(std::ceil(0.95 * static_cast<double>(sorted.size()))) - 1u);
    r.p95_kl = sorted[p95_idx];
    r.pass = (r.max_kl <= threshold);
    return r;
}

// ----------------------------------------------------------------------------
// Component 7A-3: NVMe Block Cache Container (NMDSEAM1, 128-Byte Header)
// ----------------------------------------------------------------------------
// Fixed little-endian wire layout (128 bytes):
//   [  0..  8) magic[8]               = "NMDSEAM1"
//   [  8.. 12) format_version         = 1
//   [ 12.. 16) header_bytes           = 128
//   [ 16.. 24) model_fingerprint      (uint64)
//   [ 24.. 32) anchor16_hash          (uint64)
//   [ 32.. 36) block_tokens           (uint32, e.g. 32768)
//   [ 36.. 40) seam_w                 (uint32, in {32, 64, 128})
//   [ 40.. 44) dsa_layers             (uint32, 8 or 9)
//   [ 44.. 48) gdp_layers             (uint32, 32)
//   [ 48.. 52) idx_format             (uint32, IdxBlockFormat)
//   [ 52.. 56) flags                  (uint32, kFlag*)
//   [ 56.. 64) dsa_kv_bytes           (uint64)
//   [ 64.. 72) dsa_idx_bytes          (uint64)
//   [ 72.. 80) sa_hypic_bytes         (uint64)
//   [ 80.. 88) total_payload_bytes    (uint64)
//   [ 88.. 96) payload_fnv1a64        (uint64)
//   [ 96..104) header_fnv1a64         (uint64 over [0..96) || [104..128))
//   [104..112) payload_fold64         (uint64 secondary keyed integrity tag)
//   [112..128) reserved[16]           (must be all zero in v1)

struct DeltaSeamBlockHeader {
    uint8_t  magic[8]{'N','M','D','S','E','A','M','1'};
    uint32_t format_version      = kDeltaSeamFormatVersion;
    uint32_t header_bytes        = kDeltaSeamHeaderBytes;
    uint64_t model_fingerprint   = 0;
    uint64_t anchor16_hash       = 0;
    uint32_t block_tokens        = kDefaultBlockTokens;
    uint32_t seam_w              = kDefaultSeamW;
    uint32_t dsa_layers          = kCoreV6TotalDsaLayers;
    uint32_t gdp_layers          = kCoreV6GdpLayers;
    uint32_t idx_format          = static_cast<uint32_t>(IdxBlockFormat::WBalsa_38B_Backbone8);
    uint32_t flags               = kFlagAnchor16Verified | kFlagSaHypicPruned | kFlagPhiInt8;
    uint64_t dsa_kv_bytes        = 0;
    uint64_t dsa_idx_bytes       = 0;
    uint64_t sa_hypic_bytes      = 0;
    uint64_t total_payload_bytes = 0;
    uint64_t payload_fnv1a64     = 0;
    uint64_t header_fnv1a64      = 0;
    uint64_t payload_fold64      = 0;
    uint8_t  reserved[16]{};
};

enum class BlockError : uint8_t {
    Ok = 0,
    TruncatedHeader,
    BadMagic,
    BadVersion,
    BadHeaderSize,
    NonZeroReserved,
    BadHeaderChecksum,
    BadSeamW,
    ZeroBlockTokens,
    BadLayerCounts,
    BadIdxFormat,
    SizeOverflow,
    PayloadSizeMismatch,
    BadKvBytes,
    BadIdxBytes,
    TruncatedPayload,
    TrailingBytes,
    BadPayloadChecksum,
    AnchorMismatch,
    ModelMismatch,
};

inline const char* block_error_cstr(BlockError e) noexcept {
    switch (e) {
        case BlockError::Ok:                  return "ok";
        case BlockError::TruncatedHeader:     return "truncated_header";
        case BlockError::BadMagic:            return "bad_magic";
        case BlockError::BadVersion:          return "bad_version";
        case BlockError::BadHeaderSize:       return "bad_header_size";
        case BlockError::NonZeroReserved:     return "nonzero_reserved";
        case BlockError::BadHeaderChecksum:   return "bad_header_checksum";
        case BlockError::BadSeamW:            return "bad_seam_w";
        case BlockError::ZeroBlockTokens:     return "zero_block_tokens";
        case BlockError::BadLayerCounts:      return "bad_layer_counts";
        case BlockError::BadIdxFormat:        return "bad_idx_format";
        case BlockError::SizeOverflow:        return "size_overflow";
        case BlockError::PayloadSizeMismatch: return "payload_size_mismatch";
        case BlockError::BadKvBytes:          return "bad_kv_bytes";
        case BlockError::BadIdxBytes:         return "bad_idx_bytes";
        case BlockError::TruncatedPayload:    return "truncated_payload";
        case BlockError::TrailingBytes:       return "trailing_bytes";
        case BlockError::BadPayloadChecksum:  return "bad_payload_checksum";
        case BlockError::AnchorMismatch:      return "anchor_mismatch";
        case BlockError::ModelMismatch:       return "model_mismatch";
    }
    return "unknown";
}

inline uint64_t compute_header_fnv1a64(const uint8_t raw[kDeltaSeamHeaderBytes]) noexcept {
    uint64_t h = kFnv1a64Offset;
    h = fnv1a64_update(h, raw, 96u);
    h = fnv1a64_update(h, raw + 104u, kDeltaSeamHeaderBytes - 104u);
    return h;
}

inline void encode_header_le(const DeltaSeamBlockHeader& hdr, uint8_t out[kDeltaSeamHeaderBytes]) noexcept {
    std::memset(out, 0, kDeltaSeamHeaderBytes);
    std::memcpy(out + 0, hdr.magic, 8u);
    put_u32_le(out + 8, hdr.format_version);
    put_u32_le(out + 12, hdr.header_bytes);
    put_u64_le(out + 16, hdr.model_fingerprint);
    put_u64_le(out + 24, hdr.anchor16_hash);
    put_u32_le(out + 32, hdr.block_tokens);
    put_u32_le(out + 36, hdr.seam_w);
    put_u32_le(out + 40, hdr.dsa_layers);
    put_u32_le(out + 44, hdr.gdp_layers);
    put_u32_le(out + 48, hdr.idx_format);
    put_u32_le(out + 52, hdr.flags);
    put_u64_le(out + 56, hdr.dsa_kv_bytes);
    put_u64_le(out + 64, hdr.dsa_idx_bytes);
    put_u64_le(out + 72, hdr.sa_hypic_bytes);
    put_u64_le(out + 80, hdr.total_payload_bytes);
    put_u64_le(out + 88, hdr.payload_fnv1a64);
    put_u64_le(out + 104, hdr.payload_fold64);
    std::memcpy(out + 112, hdr.reserved, 16u);
    const uint64_t hsum = compute_header_fnv1a64(out);
    put_u64_le(out + 96, hsum);
}

inline DeltaSeamBlockHeader decode_header_le(const uint8_t raw[kDeltaSeamHeaderBytes]) noexcept {
    DeltaSeamBlockHeader hdr;
    std::memcpy(hdr.magic, raw + 0, 8u);
    hdr.format_version      = get_u32_le(raw + 8);
    hdr.header_bytes        = get_u32_le(raw + 12);
    hdr.model_fingerprint   = get_u64_le(raw + 16);
    hdr.anchor16_hash       = get_u64_le(raw + 24);
    hdr.block_tokens        = get_u32_le(raw + 32);
    hdr.seam_w              = get_u32_le(raw + 36);
    hdr.dsa_layers          = get_u32_le(raw + 40);
    hdr.gdp_layers          = get_u32_le(raw + 44);
    hdr.idx_format          = get_u32_le(raw + 48);
    hdr.flags               = get_u32_le(raw + 52);
    hdr.dsa_kv_bytes        = get_u64_le(raw + 56);
    hdr.dsa_idx_bytes       = get_u64_le(raw + 64);
    hdr.sa_hypic_bytes      = get_u64_le(raw + 72);
    hdr.total_payload_bytes = get_u64_le(raw + 80);
    hdr.payload_fnv1a64     = get_u64_le(raw + 88);
    hdr.header_fnv1a64      = get_u64_le(raw + 96);
    hdr.payload_fold64      = get_u64_le(raw + 104);
    std::memcpy(hdr.reserved, raw + 112, 16u);
    return hdr;
}

inline bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a > std::numeric_limits<uint64_t>::max() - b) return false;
    out = a + b;
    return true;
}

inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a != 0ULL && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

inline BlockError compute_expected_kv_idx_bytes(
    const DeltaSeamBlockHeader& hdr,
    uint64_t&                   exp_kv,
    uint64_t&                   exp_idx) noexcept
{
    uint64_t per_tok_kv = 0;
    if (!checked_mul_u64(hdr.dsa_layers, kCoreV6KvBytesPerTokPerLayer, per_tok_kv) ||
        !checked_mul_u64(per_tok_kv, hdr.block_tokens, exp_kv)) {
        return BlockError::SizeOverflow;
    }
    uint64_t idx_layers = hdr.dsa_layers;
    uint64_t bpe = 0;
    if (hdr.idx_format == static_cast<uint32_t>(IdxBlockFormat::Int4_72B)) {
        bpe = kCoreV6Int4IdxBytesPerTokPerLayer;
    } else if (hdr.idx_format == static_cast<uint32_t>(IdxBlockFormat::WBalsa_38B)) {
        bpe = kCoreV6WBalsaIdxBytesPerTokPerLayer;
    } else if (hdr.idx_format == static_cast<uint32_t>(IdxBlockFormat::WBalsa_38B_Backbone8)) {
        if (hdr.dsa_layers != kCoreV6TotalDsaLayers) {
            return BlockError::BadLayerCounts;
        }
        idx_layers = kCoreV6BackboneDsaLayers;
        bpe = kCoreV6WBalsaIdxBytesPerTokPerLayer;
    } else {
        return BlockError::BadIdxFormat;
    }
    uint64_t per_tok_idx = 0;
    if (!checked_mul_u64(idx_layers, bpe, per_tok_idx) ||
        !checked_mul_u64(per_tok_idx, hdr.block_tokens, exp_idx)) {
        return BlockError::SizeOverflow;
    }
    return BlockError::Ok;
}

inline BlockError serialize_block_container(
    DeltaSeamBlockHeader  hdr,
    const uint8_t*        kv_data,
    size_t                kv_len,
    const uint8_t*        idx_data,
    size_t                idx_len,
    const uint8_t*        hypic_data,
    size_t                hypic_len,
    std::vector<uint8_t>& out_bytes,
    bool                  strict_core_v6_geometry = true)
{
    if (!is_valid_seam_w(hdr.seam_w)) return BlockError::BadSeamW;
    if (hdr.block_tokens == 0u) return BlockError::ZeroBlockTokens;
    if (hdr.dsa_layers == 0u || hdr.gdp_layers == 0u) return BlockError::BadLayerCounts;
    if (hdr.idx_format > static_cast<uint32_t>(IdxBlockFormat::WBalsa_38B_Backbone8)) {
        return BlockError::BadIdxFormat;
    }
    std::memcpy(hdr.magic, kDeltaSeamMagic, 8u);
    hdr.format_version = kDeltaSeamFormatVersion;
    hdr.header_bytes   = kDeltaSeamHeaderBytes;
    std::memset(hdr.reserved, 0, sizeof(hdr.reserved));

    hdr.dsa_kv_bytes   = static_cast<uint64_t>(kv_len);
    hdr.dsa_idx_bytes  = static_cast<uint64_t>(idx_len);
    hdr.sa_hypic_bytes = static_cast<uint64_t>(hypic_len);

    if (strict_core_v6_geometry) {
        if (hdr.dsa_layers != kCoreV6BackboneDsaLayers && hdr.dsa_layers != kCoreV6TotalDsaLayers) {
            return BlockError::BadLayerCounts;
        }
        if (hdr.gdp_layers != kCoreV6GdpLayers) {
            return BlockError::BadLayerCounts;
        }
        uint64_t exp_kv = 0, exp_idx = 0;
        const BlockError ge = compute_expected_kv_idx_bytes(hdr, exp_kv, exp_idx);
        if (ge != BlockError::Ok) return ge;
        if (hdr.dsa_kv_bytes != exp_kv) return BlockError::BadKvBytes;
        if (hdr.dsa_idx_bytes != exp_idx) return BlockError::BadIdxBytes;
    }

    uint64_t sum0 = 0, total_payload = 0, total_file = 0;
    if (!checked_add_u64(hdr.dsa_kv_bytes, hdr.dsa_idx_bytes, sum0) ||
        !checked_add_u64(sum0, hdr.sa_hypic_bytes, total_payload) ||
        !checked_add_u64(kDeltaSeamHeaderBytes, total_payload, total_file)) {
        return BlockError::SizeOverflow;
    }
    hdr.total_payload_bytes = total_payload;

    out_bytes.resize(static_cast<size_t>(total_file));
    size_t off = kDeltaSeamHeaderBytes;
    if (kv_len > 0 && kv_data != nullptr) {
        std::memcpy(out_bytes.data() + off, kv_data, kv_len);
        off += kv_len;
    }
    if (idx_len > 0 && idx_data != nullptr) {
        std::memcpy(out_bytes.data() + off, idx_data, idx_len);
        off += idx_len;
    }
    if (hypic_len > 0 && hypic_data != nullptr) {
        std::memcpy(out_bytes.data() + off, hypic_data, hypic_len);
        off += hypic_len;
    }

    const uint8_t* payload_ptr = out_bytes.data() + kDeltaSeamHeaderBytes;
    hdr.payload_fnv1a64 = fnv1a64(payload_ptr, static_cast<size_t>(total_payload));
    hdr.payload_fold64  = keyed_fold64(payload_ptr, static_cast<size_t>(total_payload));

    encode_header_le(hdr, out_bytes.data());
    return BlockError::Ok;
}

inline BlockError deserialize_and_validate_block_container(
    const uint8_t*        bytes,
    size_t                len,
    uint64_t              expected_model_fingerprint,
    uint64_t              expected_anchor16_hash,
    DeltaSeamBlockHeader& out_hdr,
    bool                  strict_core_v6_geometry = true,
    bool                  check_identities        = true) noexcept
{
    if (bytes == nullptr || len < kDeltaSeamHeaderBytes) {
        return BlockError::TruncatedHeader;
    }
    if (std::memcmp(bytes, kDeltaSeamMagic, 8u) != 0) {
        return BlockError::BadMagic;
    }
    const DeltaSeamBlockHeader hdr = decode_header_le(bytes);
    if (hdr.format_version != kDeltaSeamFormatVersion) {
        return BlockError::BadVersion;
    }
    if (hdr.header_bytes != kDeltaSeamHeaderBytes) {
        return BlockError::BadHeaderSize;
    }
    for (uint8_t b : hdr.reserved) {
        if (b != 0u) return BlockError::NonZeroReserved;
    }
    if (compute_header_fnv1a64(bytes) != hdr.header_fnv1a64) {
        return BlockError::BadHeaderChecksum;
    }
    if (!is_valid_seam_w(hdr.seam_w)) {
        return BlockError::BadSeamW;
    }
    if (hdr.block_tokens == 0u) {
        return BlockError::ZeroBlockTokens;
    }
    if (hdr.dsa_layers == 0u || hdr.gdp_layers == 0u) {
        return BlockError::BadLayerCounts;
    }
    if (hdr.idx_format > static_cast<uint32_t>(IdxBlockFormat::WBalsa_38B_Backbone8)) {
        return BlockError::BadIdxFormat;
    }
    if (strict_core_v6_geometry) {
        if (hdr.dsa_layers != kCoreV6BackboneDsaLayers && hdr.dsa_layers != kCoreV6TotalDsaLayers) {
            return BlockError::BadLayerCounts;
        }
        if (hdr.gdp_layers != kCoreV6GdpLayers) {
            return BlockError::BadLayerCounts;
        }
        uint64_t exp_kv = 0, exp_idx = 0;
        const BlockError ge = compute_expected_kv_idx_bytes(hdr, exp_kv, exp_idx);
        if (ge != BlockError::Ok) return ge;
        if (hdr.dsa_kv_bytes != exp_kv) return BlockError::BadKvBytes;
        if (hdr.dsa_idx_bytes != exp_idx) return BlockError::BadIdxBytes;
    }

    uint64_t sum0 = 0, sum_payload = 0, total_file = 0;
    if (!checked_add_u64(hdr.dsa_kv_bytes, hdr.dsa_idx_bytes, sum0) ||
        !checked_add_u64(sum0, hdr.sa_hypic_bytes, sum_payload) ||
        !checked_add_u64(kDeltaSeamHeaderBytes, sum_payload, total_file)) {
        return BlockError::SizeOverflow;
    }
    if (sum_payload != hdr.total_payload_bytes) {
        return BlockError::PayloadSizeMismatch;
    }
    if (static_cast<uint64_t>(len) < total_file) {
        return BlockError::TruncatedPayload;
    }
    if (static_cast<uint64_t>(len) > total_file) {
        return BlockError::TrailingBytes;
    }
    if (check_identities) {
        if (hdr.model_fingerprint != expected_model_fingerprint) {
            return BlockError::ModelMismatch;
        }
        if (hdr.anchor16_hash != expected_anchor16_hash) {
            return BlockError::AnchorMismatch;
        }
    }
    const uint8_t* payload_ptr = bytes + kDeltaSeamHeaderBytes;
    if (fnv1a64(payload_ptr, static_cast<size_t>(sum_payload)) != hdr.payload_fnv1a64) {
        return BlockError::BadPayloadChecksum;
    }
    if (keyed_fold64(payload_ptr, static_cast<size_t>(sum_payload)) != hdr.payload_fold64) {
        return BlockError::BadPayloadChecksum;
    }
    out_hdr = hdr;
    return BlockError::Ok;
}

struct Block32KByteBudget {
    uint64_t kv_9x240_bytes       = 0;
    uint64_t idx_int4_9x72_bytes  = 0;
    uint64_t idx_wbalsa_9x38_bytes = 0;
    uint64_t idx_wbalsa_8x38_bytes = 0;
    uint64_t total_kv_int4_bytes  = 0;
    uint64_t total_kv_wbalsa8_bytes = 0;
    uint64_t total_kv_wbalsa9_bytes = 0;
    uint64_t sa_hypic_phi_dense_bytes  = 0;
    uint64_t sa_hypic_phi_pruned_bytes = 0; // e.g. 9/24 avg live heads
    uint64_t sa_hypic_bias_int8_bytes  = 0;
    uint64_t sa_hypic_bias_fp16_bytes  = 0;
};

inline Block32KByteBudget compute_32k_byte_budget(
    uint32_t block_tokens         = kDefaultBlockTokens,
    uint32_t avg_live_heads_layer = 9u) noexcept
{
    Block32KByteBudget b;
    b.kv_9x240_bytes        = kCoreV6TotalDsaLayers * kCoreV6KvBytesPerTokPerLayer * block_tokens;
    b.idx_int4_9x72_bytes   = kCoreV6TotalDsaLayers * kCoreV6Int4IdxBytesPerTokPerLayer * block_tokens;
    b.idx_wbalsa_9x38_bytes = kCoreV6TotalDsaLayers * kCoreV6WBalsaIdxBytesPerTokPerLayer * block_tokens;
    b.idx_wbalsa_8x38_bytes = kCoreV6BackboneDsaLayers * kCoreV6WBalsaIdxBytesPerTokPerLayer * block_tokens;
    b.total_kv_int4_bytes   = b.kv_9x240_bytes + b.idx_int4_9x72_bytes;
    b.total_kv_wbalsa8_bytes = b.kv_9x240_bytes + b.idx_wbalsa_8x38_bytes;
    b.total_kv_wbalsa9_bytes = b.kv_9x240_bytes + b.idx_wbalsa_9x38_bytes;
    const uint32_t live_tot = kCoreV6GdpLayers * std::min(avg_live_heads_layer, kCoreV6GdpHeads);
    const SaHypicHeadStats s_i8 = compute_sa_hypic_bytes(
        kCoreV6GdpLayers, kCoreV6GdpHeads, live_tot, kCoreV6GdpDk, kCoreV6GdpDv, true, false);
    const SaHypicHeadStats s_f16 = compute_sa_hypic_bytes(
        kCoreV6GdpLayers, kCoreV6GdpHeads, live_tot, kCoreV6GdpDk, kCoreV6GdpDv, true, true);
    b.sa_hypic_phi_dense_bytes  = s_i8.phi_bytes_dense;
    b.sa_hypic_phi_pruned_bytes = s_i8.phi_bytes_kept;
    b.sa_hypic_bias_int8_bytes  = s_i8.bias_bytes;
    b.sa_hypic_bias_fp16_bytes  = s_f16.bias_bytes;
    return b;
}

} // namespace deltaseam
} // namespace nemochonk
} // namespace hf
