#pragma once

// Wave-99 Patch 01 — Deliverable 2: `UAM-Tree x WSS-MoE` Balanced M=6 Sibling Tree (`A3B2`)
// Pure C++20 header (zero CUDA/HIP dependencies; ASan/UBSan/LSan clean; 0 B extra VRAM).
//
// Design (ZOOMOUT_NEON2_ALGO_SPEC_AND_512K_QUALITY.md §3.3 / §4):
//   - Exact M=6 balanced sibling tree topology `A3B2`:
//       slot 0: root
//       slot 1, 2, 3: primary Branch A (a1, a2, a3)
//       slot 4, 5:    top-2 sibling Branch B (b1, b2)
//       parent = {-1, 0, 1, 2, 0, 4}
//       causal mask 6x6:
//         row 0: [1, 0, 0, 0, 0, 0]  (0x01)
//         row 1: [1, 1, 0, 0, 0, 0]  (0x03)
//         row 2: [1, 1, 1, 0, 0, 0]  (0x07)
//         row 3: [1, 1, 1, 1, 0, 0]  (0x0F)
//         row 4: [1, 0, 0, 0, 1, 0]  (0x11)
//         row 5: [1, 0, 0, 0, 1, 1]  (0x31)
//   - MoE Expert-Union Economics:
//       * Siblings (a1, b1) share identical prefix hidden state h_0 -> ~45-65% Jaccard
//         expert overlap -> U_tree(6) ~ 39.0 vs U_chain(6) ~ 46.5 (-16.1% MoE DRAM!).
//       * Super-additive with WSS-MoE (eps >= 0.25): shared multi-row experts stay 100%
//         intact while singletons shrink -20% -> U_tree+WSS(6) ~ 31.2 < 33.5 unpruned M=4!
//   - Cost-Benefit Gate (`should_use_uam_tree_a3b2`):
//       Enables A3B2 ONLY when `NEFON_UAM_TREE_A3B2=1` AND
//         (WSS-MoE active with eps >= 0.25 OR (p_top1 in [0.30, 0.72] && p_top2 >= 0.15))
//       AND expected utility E[L_A3B2] / T_A3B2 beats M=4 linear chain.
//   - Exact Lossless Verification (TVD = 0.0):
//       Coupled greedy (T <= 0) AND coupled Gumbel-Max/DICE (T > 0) sharing one step seed
//       per tree depth d in {0, 1, 2, 3}, returning exact accepted tokens + clobber-free
//       forward KV compaction pairs (dst < src, 0 copies when Branch A wins!) + exact
//       GDP DeltaLog winning-path indices.
//
// Default OFF (NEFON_UAM_TREE_A3B2=0): zero overhead, 100% bit-identical.

#include "nemochonk_dh16_tree2.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace hf::nemochonk::uam_tree {

inline constexpr bool  kDefaultEnabled               = false;
inline constexpr int   kNumNodes                     = 6;  // M = 6 (root + A[3] + B[2])
inline constexpr int   kBranchALen                   = 3;  // slots 1, 2, 3
inline constexpr int   kBranchBLen                   = 2;  // slots 4, 5
inline constexpr int   kBranchAStart                 = 1;
inline constexpr int   kBranchBStart                 = 4;
inline constexpr int   kMaxDepth                     = 3;
inline constexpr int   kNumDepthSeeds                = 4;  // depths 0, 1, 2, 3

// Exact parent array & causal tree attention mask for balanced sibling tree A3B2.
inline constexpr std::array<int8_t, kNumNodes>   kParent         = {-1, 0, 1, 2, 0, 4};
inline constexpr std::array<uint8_t, kNumNodes>  kDepth          = {0, 1, 2, 3, 1, 2};
inline constexpr std::array<uint8_t, kNumNodes>  kBranchId       = {0, 1, 1, 1, 2, 2};
inline constexpr std::array<uint16_t, kNumNodes> kCausalMaskBits = {
    0x01u, // slot 0 (root): {0}
    0x03u, // slot 1 (a1):   {0, 1}
    0x07u, // slot 2 (a2):   {0, 1, 2}
    0x0Fu, // slot 3 (a3):   {0, 1, 2, 3}
    0x11u, // slot 4 (b1):   {0, 4}
    0x31u, // slot 5 (b2):   {0, 4, 5}
};

inline constexpr std::array<std::array<uint8_t, kNumNodes>, kNumNodes> kCausalMask6x6 = {{
    {{1, 0, 0, 0, 0, 0}},
    {{1, 1, 0, 0, 0, 0}},
    {{1, 1, 1, 0, 0, 0}},
    {{1, 1, 1, 1, 0, 0}},
    {{1, 0, 0, 0, 1, 0}},
    {{1, 0, 0, 0, 1, 1}},
}};

// Compile-time structural invariants on A3B2 topology & 6x6 causal mask.
static_assert(kParent[0] == -1 && kParent[1] == 0 && kParent[2] == 1 &&
              kParent[3] == 2 && kParent[4] == 0 && kParent[5] == 4,
              "A3B2 parent array must be {-1, 0, 1, 2, 0, 4}");
static_assert(kCausalMaskBits[0] == 0x01u && kCausalMaskBits[1] == 0x03u &&
              kCausalMaskBits[2] == 0x07u && kCausalMaskBits[3] == 0x0Fu &&
              kCausalMaskBits[4] == 0x11u && kCausalMaskBits[5] == 0x31u,
              "A3B2 causal bitmasks mismatch");
static_assert(kCausalMask6x6[4][1] == 0 && kCausalMask6x6[4][2] == 0 && kCausalMask6x6[4][3] == 0 &&
              kCausalMask6x6[5][1] == 0 && kCausalMask6x6[5][4] == 1 && kCausalMask6x6[5][5] == 1,
              "Branch B must never attend to Branch A");

// Core v7.5-S MoE expert-union & cost-benefit constants (ZOOMOUT_NEON2 §3.3).
inline constexpr float kUniqueExpertsM4Unpruned = 33.5f;
inline constexpr float kUniqueExpertsM6Chain    = 46.5f;
inline constexpr float kUniqueExpertsA3B2Raw    = 39.0f; // -16.1% vs M=6 chain
inline constexpr float kWssMoeEpsGateMin        = 0.25f;
inline constexpr float kWssMoeEpsMax            = 0.35f;
inline constexpr float kForkP1Lo                = 0.30f;
inline constexpr float kForkP1Hi                = 0.72f;
inline constexpr float kForkP2Min               = 0.15f;
inline constexpr float kWssGateP2Min            = 0.05f;
inline constexpr float kMsPerUniqueExpert       = 0.062f; // 28 * 1.3553 MiB = 37.95 MiB
inline constexpr float kBaseM4VerifyMs          = 6.25f;  // Post-W92 Base M=4
inline constexpr float kBaseA3B2FixedOverheadMs = 0.28f;  // Non-MoE attention/dense delta M=4->6
inline constexpr float kDefaultContProb         = 0.65f;

inline constexpr uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

inline bool parse_bool_env(const char* s) noexcept {
    if (!s || s[0] == '\0') return false;
    char buf[8]{};
    int n = 0;
    for (const char* p = s; *p != '\0' && n < 7; ++p) {
        buf[n++] = static_cast<char>(std::tolower(static_cast<unsigned char>(*p)));
    }
    buf[n] = '\0';
    return std::strcmp(buf, "1") == 0 ||
           std::strcmp(buf, "true") == 0 ||
           std::strcmp(buf, "on") == 0 ||
           std::strcmp(buf, "yes") == 0;
}

// Estimated incremental unique experts added by Branch B sibling pair (ZOOMOUT_NEON2 §3.3):
//   Delta_U_hat(t1, t2) = 10 * (1 - 0.65 * max(0, cos(e(t1), e(t2))))
inline float estimate_sibling_delta_u(float embed_cos) noexcept {
    if (!std::isfinite(embed_cos)) return 10.0f;
    const float c = std::clamp(embed_cos, 0.0f, 1.0f);
    return 10.0f * (1.0f - 0.65f * c);
}

// Estimated unique experts per MoE layer for A3B2 (M=6):
//   - Without WSS-MoE: ~39.0 (adjusted by sibling cosine overlap) vs 46.5 for M=6 chain (-16.1%).
//   - With WSS-MoE (eps=0.35): singleton reduction (-20%) yields ~31.2 < 33.5 unpruned M=4!
inline float estimate_a3b2_unique_experts(
    bool wss_moe_enabled,
    float wss_moe_eps,
    float embed_cos = 0.0f) noexcept
{
    const float cos_clamped = std::isfinite(embed_cos) ? std::clamp(embed_cos, 0.0f, 1.0f) : 0.0f;
    // Neutral embed_cos=0 gives exact 39.0; higher sibling overlap reduces further down to ~35.0.
    const float u_raw = kUniqueExpertsA3B2Raw - 4.0f * cos_clamped;
    if (!wss_moe_enabled || !std::isfinite(wss_moe_eps) || wss_moe_eps <= 0.0f) {
        return u_raw;
    }
    const float eps_c = std::clamp(wss_moe_eps, 0.0f, kWssMoeEpsMax);
    const float singleton_shrink = 0.20f * (eps_c / kWssMoeEpsMax);
    return u_raw * (1.0f - singleton_shrink);
}

// Exact closed-form expected emitted tokens (including root bonus):
//   M=4 chain (K=3): E[L_M4]   = 1 + p1 * (1 + a + a^2)
//   A3B2 tree (M=6): E[L_A3B2] = 1 + p1 * (1 + a + a^2) + p2 * (1 + b)
inline constexpr double expected_accepted_len_m4_chain(
    double p_top1,
    double a_cont = static_cast<double>(kDefaultContProb)) noexcept
{
    const double p1 = std::clamp(p_top1, 0.0, 1.0);
    const double a  = std::clamp(a_cont, 0.0, 1.0);
    return 1.0 + p1 * (1.0 + a + a * a);
}

inline constexpr double expected_accepted_len_a3b2(
    double p_top1,
    double p_top2,
    double a_cont = static_cast<double>(kDefaultContProb),
    double b_cont = static_cast<double>(kDefaultContProb)) noexcept
{
    const double p1 = std::clamp(p_top1, 0.0, 1.0);
    const double p2 = std::clamp(p_top2, 0.0, 1.0);
    const double a  = std::clamp(a_cont, 0.0, 1.0);
    const double b  = std::clamp(b_cont, 0.0, 1.0);
    return 1.0 + p1 * (1.0 + a + a * a) + p2 * (1.0 + b);
}

// ---------------------------------------------------------------------------
// Cost-Benefit Activation Gate (`should_use_uam_tree_a3b2`)
// ---------------------------------------------------------------------------
struct UamTreeGateInput {
    bool  enabled         = kDefaultEnabled;
    bool  wss_moe_enabled = false;
    float wss_moe_eps     = 0.0f;
    float p_top1          = 0.0f;
    float p_top2          = 0.0f;
    float a_cont          = kDefaultContProb;
    float b_cont          = kDefaultContProb;
    float embed_cos       = 0.0f;
    float t_m4_ms         = 0.0f; // <= 0 => use calibrated Core v7.5-S model
    float t_a3b2_ms       = 0.0f; // <= 0 => use MoE-union modeled cost
};

struct UamTreeGateDecision {
    bool   use_a3b2             = false;
    bool   wss_gate_hit         = false;
    bool   fork_gate_hit        = false;
    double expected_m4_tokens   = 1.0;
    double expected_a3b2_tokens = 1.0;
    float  est_unique_experts   = kUniqueExpertsA3B2Raw;
    double est_m4_ms            = kBaseM4VerifyMs;
    double est_a3b2_ms          = kBaseM4VerifyMs;
    double m4_tok_per_ms        = 0.0;
    double a3b2_tok_per_ms      = 0.0;
};

inline UamTreeGateDecision evaluate_uam_tree_a3b2_gate(const UamTreeGateInput& in) noexcept {
    UamTreeGateDecision d{};
    if (!in.enabled) return d;

    // Strict finiteness & probability-simplex validation (fail-closed on NaN/Inf).
    if (!std::isfinite(in.wss_moe_eps) || !std::isfinite(in.p_top1) || !std::isfinite(in.p_top2) ||
        !std::isfinite(in.a_cont) || !std::isfinite(in.b_cont) || !std::isfinite(in.embed_cos) ||
        !std::isfinite(in.t_m4_ms) || !std::isfinite(in.t_a3b2_ms)) {
        return d;
    }
    if (in.p_top1 <= 0.0f || in.p_top2 <= 0.0f ||
        in.p_top1 > 1.0001f || in.p_top2 > 1.0001f ||
        in.p_top2 > in.p_top1 + 1e-5f ||
        in.p_top1 + in.p_top2 > 1.0002f) {
        return d;
    }

    // Two primary eligibility triggers:
    //   1. WSS-MoE (eps >= 0.25) active (keeps U_tree+WSS(6) < U_chain(4) unpruned)
    //   2. Uncertain prose/German fork: p_top1 in [0.30, 0.72] && p_top2 >= 0.15
    d.wss_gate_hit =
        in.wss_moe_enabled && (in.wss_moe_eps >= kWssMoeEpsGateMin) && (in.p_top2 >= kWssGateP2Min);
    d.fork_gate_hit =
        (in.p_top1 >= kForkP1Lo) && (in.p_top1 <= kForkP1Hi) && (in.p_top2 >= kForkP2Min);
    if (!d.wss_gate_hit && !d.fork_gate_hit) {
        return d;
    }

    const double a_c = std::clamp(static_cast<double>(in.a_cont), 0.0, 1.0);
    const double b_c = std::clamp(static_cast<double>(in.b_cont), 0.0, 1.0);
    d.expected_m4_tokens = expected_accepted_len_m4_chain(in.p_top1, a_c);
    d.expected_a3b2_tokens = expected_accepted_len_a3b2(in.p_top1, in.p_top2, a_c, b_c);

    const float u_m4 = in.wss_moe_enabled && in.wss_moe_eps > 0.0f
        ? kUniqueExpertsM4Unpruned * (1.0f - 0.20f * (std::clamp(in.wss_moe_eps, 0.0f, kWssMoeEpsMax) / kWssMoeEpsMax))
        : kUniqueExpertsM4Unpruned;
    d.est_unique_experts = estimate_a3b2_unique_experts(in.wss_moe_enabled, in.wss_moe_eps, in.embed_cos);

    const double t_m4 = (in.t_m4_ms > 0.05f)
        ? static_cast<double>(in.t_m4_ms)
        : (static_cast<double>(kBaseM4VerifyMs) -
           static_cast<double>(kUniqueExpertsM4Unpruned - u_m4) * static_cast<double>(kMsPerUniqueExpert));
    const double delta_u_pos = std::max(0.0, static_cast<double>(d.est_unique_experts - u_m4));
    const double t_a3b2 = (in.t_a3b2_ms > 0.05f)
        ? static_cast<double>(in.t_a3b2_ms)
        : (t_m4 + static_cast<double>(kBaseA3B2FixedOverheadMs) +
           static_cast<double>(kMsPerUniqueExpert) * delta_u_pos);

    if (!(t_m4 > 0.05 && t_a3b2 > 0.05 && std::isfinite(t_m4) && std::isfinite(t_a3b2))) {
        return d;
    }

    d.est_m4_ms = t_m4;
    d.est_a3b2_ms = t_a3b2;
    d.m4_tok_per_ms = d.expected_m4_tokens / t_m4;
    d.a3b2_tok_per_ms = d.expected_a3b2_tokens / t_a3b2;
    d.use_a3b2 = (d.a3b2_tok_per_ms > d.m4_tok_per_ms + 1e-9);
    return d;
}

inline bool should_use_uam_tree_a3b2(const UamTreeGateInput& in) noexcept {
    return evaluate_uam_tree_a3b2_gate(in).use_a3b2;
}

// ---------------------------------------------------------------------------
// Exact M=6 Balanced Sibling Tree Topology (`A3B2`) & Bridge to Engine
// ---------------------------------------------------------------------------
struct UamTreeA3B2 {
    std::array<int64_t, kNumNodes> tokens = {-1, -1, -1, -1, -1, -1};

    static constexpr UamTreeA3B2 build(
        int64_t root_tok,
        int64_t a1, int64_t a2, int64_t a3,
        int64_t b1, int64_t b2) noexcept
    {
        UamTreeA3B2 t{};
        t.tokens = {root_tok, a1, a2, a3, b1, b2};
        return t;
    }

    constexpr bool valid() const noexcept {
        for (int i = 0; i < kNumNodes; ++i) {
            if (tokens[static_cast<size_t>(i)] < 0) return false;
        }
        // Depth-1 siblings a1 (slot 1) and b1 (slot 4) MUST be distinct.
        if (tokens[1] == tokens[4]) return false;
        return true;
    }

    static constexpr bool is_causal_visible(int query_slot, int key_slot) noexcept {
        if (query_slot < 0 || query_slot >= kNumNodes || key_slot < 0 || key_slot >= kNumNodes) {
            return false;
        }
        return kCausalMask6x6[static_cast<size_t>(query_slot)][static_cast<size_t>(key_slot)] != 0u;
    }

    static constexpr bool is_kv_visible(int key_pos, int eff_past, int query_slot) noexcept {
        if (key_pos < 0 || query_slot < 0 || query_slot >= kNumNodes) return false;
        if (key_pos < eff_past) return true;
        const int s = key_pos - eff_past;
        if (s < 0 || s >= kNumNodes) return false;
        return ((kCausalMaskBits[static_cast<size_t>(query_slot)] >> s) & 1u) != 0u;
    }

    // Zero-copy conversion to dh16_tree2::TwoBranchTree (Shape A3B2, M=6, fork=0)
    // for direct dispatch into NemoChonkEngine::verify_draft_tree().
    dh16_tree2::TwoBranchTree to_dh16_two_branch_tree() const noexcept {
        if (!valid()) return {};
        const int32_t a_cont[2] = {
            static_cast<int32_t>(tokens[2]),
            static_cast<int32_t>(tokens[3]),
        };
        const int32_t b_cont[1] = {
            static_cast<int32_t>(tokens[5]),
        };
        return dh16_tree2::finalize_2branch_tree(
            dh16_tree2::TreeShapeId::A3B2,
            tokens[0],
            /*fork_node=*/0,
            /*shared_tok=*/-1,
            tokens[1], a_cont, 2,
            tokens[4], b_cont, 1);
    }
};

// ---------------------------------------------------------------------------
// Winning-Path KV & GDP DeltaLog Compaction Plan (strictly dst < src)
// ---------------------------------------------------------------------------
struct UamKvCompactCopy {
    uint8_t dst_slot = 0; // relative to base_pos
    uint8_t src_slot = 0; // relative to base_pos (strictly > dst_slot)
};

struct UamTreeCompactionPlan {
    int32_t win_node        = 0;  // winning slot in [0..5]
    int32_t win_branch      = 0;  // 0=root/trunk, 1=Branch A, 2=Branch B
    int32_t path_len        = 1;  // nodes on root->win_node path (1..4)
    int32_t accepted_drafts = 0;  // path_len - 1 (0..3)
    std::array<uint8_t, kNumNodes>          path{};
    int32_t                                 num_kv_copies = 0; // 0 if Branch A or root wins!
    std::array<UamKvCompactCopy, kNumNodes> kv_copies{};
    int32_t                                 gdp_dl_len = 0;    // == accepted_drafts
    std::array<int8_t, kNumNodes>           gdp_dl_indices{};  // DeltaLog index = path[t] - 1
};

inline constexpr UamTreeCompactionPlan build_a3b2_compaction_plan(int win_node) noexcept {
    UamTreeCompactionPlan p{};
    const int wn = (win_node >= 0 && win_node < kNumNodes) ? win_node : 0;
    std::array<uint8_t, kNumNodes> rev{};
    int len = 0;
    int cur = wn;
    while (cur >= 0 && len < kNumNodes) {
        rev[static_cast<size_t>(len++)] = static_cast<uint8_t>(cur);
        cur = kParent[static_cast<size_t>(cur)];
    }
    for (int i = 0; i < len; ++i) {
        p.path[static_cast<size_t>(i)] = rev[static_cast<size_t>(len - 1 - i)];
    }
    p.win_node = wn;
    p.win_branch = kBranchId[static_cast<size_t>(wn)];
    p.path_len = len;
    p.accepted_drafts = len - 1;
    p.gdp_dl_len = len - 1;

    int nc = 0;
    for (int t = 1; t < len; ++t) {
        const uint8_t src = p.path[static_cast<size_t>(t)];
        p.gdp_dl_indices[static_cast<size_t>(t - 1)] = static_cast<int8_t>(static_cast<int>(src) - 1);
        if (src != static_cast<uint8_t>(t)) {
            p.kv_copies[static_cast<size_t>(nc++)] = UamKvCompactCopy{static_cast<uint8_t>(t), src};
        }
    }
    p.num_kv_copies = nc;
    return p;
}

// ---------------------------------------------------------------------------
// Exact Coupled Greedy (T=0) & Coupled Gumbel-Max / DICE (T>0) Tree Verifier
// ---------------------------------------------------------------------------
inline double uam_uniform_open01(uint64_t step_seed, int token_id) noexcept {
    const uint64_t r = splitmix64(
        step_seed ^ (static_cast<uint64_t>(static_cast<uint32_t>(token_id)) * 0x9E3779B97F4A7C15ULL));
    const uint64_t mant = r >> 11; // [0, 2^53)
    return (static_cast<double>(mant) + 0.5) * (1.0 / 9007199254740992.0);
}

inline double uam_gumbel_noise(uint64_t step_seed, int token_id) noexcept {
    const double u = uam_uniform_open01(step_seed, token_id);
    return -std::log(-std::log(u));
}

// Exact coupled single-step sampler:
//   - temperature <= 0.0f: exact deterministic argmax (tie-break smallest token id)
//   - temperature >  0.0f: exact Gumbel-Max / DICE draw ~ softmax(logits / T) (TVD = 0.0)
// Fail-closed: returns -1 on null logits, vocab <= 0, or any non-finite logit / temperature.
inline int32_t sample_coupled_dice(
    const float* logits,
    int vocab,
    float temperature,
    uint64_t step_seed) noexcept
{
    if (!logits || vocab <= 0 || !std::isfinite(temperature)) return -1;
    const bool greedy = (temperature <= 0.0f);
    const double inv_t = greedy ? 1.0 : (1.0 / static_cast<double>(temperature));
    if (!std::isfinite(inv_t)) return -1;

    int32_t best_id = -1;
    double best_score = -std::numeric_limits<double>::infinity();
    for (int v = 0; v < vocab; ++v) {
        const float z = logits[v];
        if (!std::isfinite(z)) return -1;
        const double score = greedy
            ? static_cast<double>(z)
            : (static_cast<double>(z) * inv_t + uam_gumbel_noise(step_seed, v));
        if (best_id < 0 || score > best_score) {
            best_score = score;
            best_id = static_cast<int32_t>(v);
        }
    }
    return best_id;
}

struct UamTreeVerifyResult {
    bool                          valid           = false;
    UamTreeCompactionPlan         plan{};
    int64_t                       next_token      = -1; // replacement or bonus token
    int32_t                       total_emitted   = 0;  // accepted_drafts + 1 (in [1..4])
    std::array<int64_t, 3>        accepted_tokens = {-1, -1, -1};
    std::array<int64_t, 4>        emitted_tokens  = {-1, -1, -1, -1};
};

// Direct greedy verification given target argmax at each of the 6 tree slots.
inline UamTreeVerifyResult verify_a3b2_greedy_argmax(
    const UamTreeA3B2& tree,
    const int32_t argmax_per_slot[kNumNodes]) noexcept
{
    UamTreeVerifyResult out{};
    if (!tree.valid() || !argmax_per_slot) return out;

    const int64_t y0 = static_cast<int64_t>(argmax_per_slot[0]);
    if (y0 < 0) return out;

    int win_node = 0;
    int64_t next_tok = y0;

    if (y0 == tree.tokens[1]) {
        // Branch A won depth 0: follow 1 -> 2 -> 3.
        win_node = 1;
        const int64_t y1 = static_cast<int64_t>(argmax_per_slot[1]);
        if (y1 < 0) return out;
        if (y1 == tree.tokens[2]) {
            win_node = 2;
            const int64_t y2 = static_cast<int64_t>(argmax_per_slot[2]);
            if (y2 < 0) return out;
            if (y2 == tree.tokens[3]) {
                win_node = 3;
                const int64_t y3 = static_cast<int64_t>(argmax_per_slot[3]);
                if (y3 < 0) return out;
                next_tok = y3;
            } else {
                next_tok = y2;
            }
        } else {
            next_tok = y1;
        }
    } else if (y0 == tree.tokens[4]) {
        // Branch B won depth 0: follow 4 -> 5.
        win_node = 4;
        const int64_t y1 = static_cast<int64_t>(argmax_per_slot[4]);
        if (y1 < 0) return out;
        if (y1 == tree.tokens[5]) {
            win_node = 5;
            const int64_t y2 = static_cast<int64_t>(argmax_per_slot[5]);
            if (y2 < 0) return out;
            next_tok = y2;
        } else {
            next_tok = y1;
        }
    }

    out.valid = true;
    out.plan = build_a3b2_compaction_plan(win_node);
    out.next_token = next_tok;
    out.total_emitted = out.plan.accepted_drafts + 1;
    for (int t = 1; t < out.plan.path_len; ++t) {
        const int64_t tok = tree.tokens[static_cast<size_t>(out.plan.path[static_cast<size_t>(t)])];
        out.accepted_tokens[static_cast<size_t>(t - 1)] = tok;
        out.emitted_tokens[static_cast<size_t>(t - 1)] = tok;
    }
    out.emitted_tokens[static_cast<size_t>(out.plan.accepted_drafts)] = next_tok;
    return out;
}

// Exact coupled tree verification for BOTH greedy (T <= 0) and Gumbel-Max/DICE (T > 0).
// `logits_6xV` holds 6 contiguous rows of length `vocab` evaluated under exact causal mask `kCausalMask6x6`.
// `depth_seeds[d]` (d in 0..3) is the shared DICE seed S_{t + d} at tree depth d.
//
// Proof of TVD = 0.0 exactness:
//   - At depth 0, y0 = GumbelMax(logits[0]/T, S_{t+0}) has exact marginal softmax(logits[0]/T).
//   - If y0 == a1, logits[1] matches exact autoregressive logits after (past || root || a1)
//     by causal mask {0, 1}, and y1 uses S_{t+1} -> identical sample path to unaccelerated decode!
//   - If y0 == b1, logits[4] matches exact autoregressive logits after (past || root || b1)
//     by causal mask {0, 4}, and y1 uses S_{t+1} -> identical sample path to unaccelerated decode!
//   - By induction along the winning path, every emitted token matches sequential autoregressive
//     decoding under (S_{t+0}, S_{t+1}, ...) with 0 mismatches and exact TVD = 0.0!
inline UamTreeVerifyResult verify_a3b2_coupled(
    const UamTreeA3B2& tree,
    const float* logits_6xV,
    int vocab,
    float temperature,
    const uint64_t depth_seeds[kNumDepthSeeds]) noexcept
{
    UamTreeVerifyResult out{};
    if (!tree.valid() || !logits_6xV || vocab <= 0 || !depth_seeds || !std::isfinite(temperature)) {
        return out;
    }

    auto row_ptr = [&](int slot) noexcept -> const float* {
        return logits_6xV + static_cast<size_t>(slot) * static_cast<size_t>(vocab);
    };

    const int32_t y0 = sample_coupled_dice(row_ptr(0), vocab, temperature, depth_seeds[0]);
    if (y0 < 0) return out;

    int win_node = 0;
    int64_t next_tok = static_cast<int64_t>(y0);

    if (static_cast<int64_t>(y0) == tree.tokens[1]) {
        // Branch A won depth 0 -> evaluate depth 1 on slot 1 with depth_seeds[1].
        win_node = 1;
        const int32_t y1 = sample_coupled_dice(row_ptr(1), vocab, temperature, depth_seeds[1]);
        if (y1 < 0) return out;
        if (static_cast<int64_t>(y1) == tree.tokens[2]) {
            win_node = 2;
            const int32_t y2 = sample_coupled_dice(row_ptr(2), vocab, temperature, depth_seeds[2]);
            if (y2 < 0) return out;
            if (static_cast<int64_t>(y2) == tree.tokens[3]) {
                win_node = 3;
                const int32_t y3 = sample_coupled_dice(row_ptr(3), vocab, temperature, depth_seeds[3]);
                if (y3 < 0) return out;
                next_tok = static_cast<int64_t>(y3);
            } else {
                next_tok = static_cast<int64_t>(y2);
            }
        } else {
            next_tok = static_cast<int64_t>(y1);
        }
    } else if (static_cast<int64_t>(y0) == tree.tokens[4]) {
        // Branch B won depth 0 -> evaluate depth 1 on slot 4 with depth_seeds[1].
        win_node = 4;
        const int32_t y1 = sample_coupled_dice(row_ptr(4), vocab, temperature, depth_seeds[1]);
        if (y1 < 0) return out;
        if (static_cast<int64_t>(y1) == tree.tokens[5]) {
            win_node = 5;
            const int32_t y2 = sample_coupled_dice(row_ptr(5), vocab, temperature, depth_seeds[2]);
            if (y2 < 0) return out;
            next_tok = static_cast<int64_t>(y2);
        } else {
            next_tok = static_cast<int64_t>(y1);
        }
    }

    out.valid = true;
    out.plan = build_a3b2_compaction_plan(win_node);
    out.next_token = next_tok;
    out.total_emitted = out.plan.accepted_drafts + 1;
    for (int t = 1; t < out.plan.path_len; ++t) {
        const int64_t tok = tree.tokens[static_cast<size_t>(out.plan.path[static_cast<size_t>(t)])];
        out.accepted_tokens[static_cast<size_t>(t - 1)] = tok;
        out.emitted_tokens[static_cast<size_t>(t - 1)] = tok;
    }
    out.emitted_tokens[static_cast<size_t>(out.plan.accepted_drafts)] = next_tok;
    return out;
}

} // namespace hf::nemochonk::uam_tree
