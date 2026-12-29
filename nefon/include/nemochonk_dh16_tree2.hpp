#pragma once

// ============================================================================
// Wave-84 Track D: Hybrid 2-Branch DH16/SAM Speculative Tree Verification
//                  on M56_FAST_PATH (pure C++20, hipcc-safe, zero GPU deps)
//
// Core idea:
//   On RX 7900 XTX with NEFON_M56_FAST_PATH=1, moving verify M=4 -> M=5..6
//   costs only ~0.85 ms/row. When DH16 Step-0 (or Step-1) uncertainty is
//   moderate (p1 in [p_lo, p_hi] and p2 >= p2_min), a single 2-branch tree
//   (root + Branch A [t1, ...] + Branch B [t2, ...], optionally extended with
//   zero-GPU-cost LiveTokenSAM suffix continuations) verifies both candidates
//   in one forward pass while preserving:
//     - 100% bit-exact greedy parity (T = 0)
//     - Exact TVD = 0 lossless multi-branch verification for sampled decode
//       via recursively normalized residuals (p_tilde_k = r_k / Z_k, reusing
//       hf::nemochonk::dp_tree::{det_topk_sample_node, specinfer_sample_node})
//     - Zero extra GDP ring VRAM (fork reload from slot0 / ring slot / dl[0])
//     - Strict topological numbering (0 <= parent[m] < m, path[t] >= t) for
//       clobber-free forward in-place KV compaction (0 copies if Branch A wins)
//
// Opt-in gate: NEFON_DH16_TREE2_ENABLE=0 (default OFF).
// ============================================================================

#include "env_compat.hpp"
#include "nemochonk_dp_mtp_tree.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__HIP__)
#define DH16_TREE2_HD __host__ __device__
#else
#define DH16_TREE2_HD
#endif

namespace hf::nemochonk::dh16_tree2 {

inline constexpr int kMaxTreeM = 6;
inline constexpr int kMetaCap  = 8;
inline constexpr uint32_t kInvalidGid = 0xFFFFFFFFu;

// ============================================================================
// POD Metadata Passed By Value to GPU Kernels (0 B extra VRAM / 0 H2D allocs)
// ============================================================================

struct TreeVerifyMeta {
    uint8_t  active = 0;           // 0 = linear chain (exact legacy path), 1 = 2-branch tree
    uint8_t  num_nodes = 0;        // M in [2..kMaxTreeM]
    uint8_t  fork_node = 0;        // 0 (Step-0 fork) or 1 (Step-1 fork)
    uint8_t  branch_b_start = 0;   // first node index of Branch B (fork_node + 2 <= b0 < M)
    int8_t   parent[kMetaCap]{};   // parent[0] = -1, else 0 <= parent[m] < m
    uint16_t causal_mask[kMetaCap]{}; // bit s = 1 iff s is ancestor of m (incl. self)
};
static_assert(sizeof(TreeVerifyMeta) == 28u, "TreeVerifyMeta must remain compact 28-byte POD");

struct GdpTreePath {
    int32_t len = 0;               // number of draft edges (path_len - 1), in [0..kMaxTreeM-1]
    int8_t  dl_idx[kMetaCap]{};    // dl_idx[t] = path[t + 1] - 1 (DeltaLog row index)
};
static_assert(sizeof(GdpTreePath) == 12u, "GdpTreePath must remain compact 12-byte POD");

// Exact causal visibility check for tree query_node attending to key_pos.
DH16_TREE2_HD inline bool is_tree_kv_visible(
    int key_pos,
    int eff_past,
    int query_node,
    const TreeVerifyMeta& meta) noexcept
{
    if (key_pos < 0 || query_node < 0 || query_node >= static_cast<int>(meta.num_nodes)) {
        return false;
    }
    if (key_pos < eff_past) return true;
    const int s = key_pos - eff_past;
    if (s < 0 || s >= static_cast<int>(meta.num_nodes) || s >= kMetaCap) return false;
    return ((meta.causal_mask[query_node] >> s) & 1u) != 0u;
}

// ============================================================================
// Runtime Config & Env Parsing (default OFF: NEFON_DH16_TREE2_ENABLE=0)
// ============================================================================

struct Dh16Tree2Config {
    bool  enabled = false;
    float p_lo = 0.30f;
    float p_hi = 0.72f;
    float p2_min = 0.15f;
    float alpha_cont_default = 0.65f;
    float sam_cont_prob = 0.78f;
    bool  allow_m6 = true;
};

inline bool parse_bool_env_str(const char* s) noexcept {
    if (!s || s[0] == '\0') return false;
    if (s[0] == '0' || s[0] == 'n' || s[0] == 'N' || s[0] == 'f' || s[0] == 'F') return false;
    if (std::strcmp(s, "off") == 0 || std::strcmp(s, "OFF") == 0) return false;
    return true;
}

inline float parse_float_clamped(const char* s, float def_val, float lo, float hi) noexcept {
    if (!s || s[0] == '\0') return def_val;
    char* end = nullptr;
    const float v = std::strtof(s, &end);
    if (end == s || !std::isfinite(v)) return def_val;
    return std::clamp(v, lo, hi);
}

inline Dh16Tree2Config load_config_from_env() noexcept {
    Dh16Tree2Config cfg{};
    cfg.enabled = parse_bool_env_str(hf::env::get("NEFON_DH16_TREE2_ENABLE"));
    cfg.p_lo = parse_float_clamped(hf::env::get("NEFON_DH16_TREE2_P_LO"), 0.30f, 0.0f, 1.0f);
    cfg.p_hi = parse_float_clamped(hf::env::get("NEFON_DH16_TREE2_P_HI"), 0.72f, 0.0f, 1.0f);
    if (cfg.p_lo > cfg.p_hi) std::swap(cfg.p_lo, cfg.p_hi);
    cfg.p2_min = parse_float_clamped(hf::env::get("NEFON_DH16_TREE2_P2_MIN"), 0.15f, 0.0f, 1.0f);
    return cfg;
}

// ============================================================================
// Exact DH16 Top-2 Extraction Mirror (matches GPU stage1/stage2 byte-for-byte)
// ============================================================================

struct Dh16Top2 {
    int32_t tok1 = -1;
    float   p1 = 0.0f;
    int32_t tok2 = -1;
    float   p2 = 0.0f;

    DH16_TREE2_HD constexpr bool valid() const noexcept {
        if (tok1 < 0 || tok2 < 0 || tok1 == tok2) return false;
        if (!(p1 > 0.0f) || !(p2 >= 0.0f) || p1 > 1.0001f || p2 > 1.0001f) return false;
        if (p2 > p1 + 1e-5f) return false;
        if (p1 + p2 > 1.0002f) return false;
        return true;
    }

    inline bool finite_valid() const noexcept {
        return std::isfinite(p1) && std::isfinite(p2) && valid();
    }

    inline bool should_branch(const Dh16Tree2Config& cfg) const noexcept {
        if (!cfg.enabled || !finite_valid()) return false;
        return (p1 >= cfg.p_lo) && (p1 <= cfg.p_hi) && (p2 >= cfg.p2_min);
    }
};

struct Dh16Top2Pair {
    float    v1 = -std::numeric_limits<float>::infinity();
    uint32_t g1 = kInvalidGid;
    float    v2 = -std::numeric_limits<float>::infinity();
    uint32_t g2 = kInvalidGid;
};

// Strict total order: higher value wins; exact ties break toward smaller global token ID.
DH16_TREE2_HD constexpr bool dh16_top2_better(float va, uint32_t ga, float vb, uint32_t gb) noexcept {
    if (ga == kInvalidGid) return false;
    if (gb == kInvalidGid) return true;
    return (va > vb) || (va == vb && ga < gb);
}

// Insert candidate (cv, cg) into (v1, g1, v2, g2) with duplicate suppression (g1 != g2).
DH16_TREE2_HD constexpr void dh16_top2_push(
    float cv, uint32_t cg,
    float& v1, uint32_t& g1,
    float& v2, uint32_t& g2) noexcept
{
    if (cg == kInvalidGid || cg == g1 || cg == g2 ||
        cv == -std::numeric_limits<float>::infinity() || !(cv == cv)) return;
    if (dh16_top2_better(cv, cg, v1, g1)) {
        v2 = v1;
        g2 = g1;
        v1 = cv;
        g1 = cg;
    } else if (dh16_top2_better(cv, cg, v2, g2)) {
        v2 = cv;
        g2 = cg;
    }
}

// Associative, commutative merge of two WG/lane Top-2 summaries.
DH16_TREE2_HD constexpr void dh16_top2_merge(
    Dh16Top2Pair& dst, const Dh16Top2Pair& src) noexcept
{
    dh16_top2_push(src.v1, src.g1, dst.v1, dst.g1, dst.v2, dst.g2);
    dh16_top2_push(src.v2, src.g2, dst.v1, dst.g1, dst.v2, dst.g2);
}

inline Dh16Top2 extract_top2_from_logits(const float* logits, const uint32_t* local_to_global, int vocab) noexcept {
    Dh16Top2 out{};
    if (!logits || vocab <= 0) return out;
    Dh16Top2Pair acc{};
    double m_run = -std::numeric_limits<double>::infinity();
    double s_run = 0.0;
    for (int i = 0; i < vocab; ++i) {
        const float v = logits[i];
        if (!std::isfinite(v)) continue;
        const uint32_t gid = local_to_global ? local_to_global[i] : static_cast<uint32_t>(i);
        dh16_top2_push(v, gid, acc.v1, acc.g1, acc.v2, acc.g2);
        const double vd = static_cast<double>(v);
        if (vd > m_run) {
            s_run = s_run * std::exp(m_run - vd) + 1.0;
            m_run = vd;
        } else {
            s_run += std::exp(vd - m_run);
        }
    }
    if (acc.g1 != kInvalidGid && s_run > 0.0) {
        out.tok1 = static_cast<int32_t>(acc.g1);
        out.p1 = static_cast<float>(std::clamp(std::exp(static_cast<double>(acc.v1) - m_run) / s_run, 0.0, 1.0));
    }
    if (acc.g2 != kInvalidGid && s_run > 0.0) {
        out.tok2 = static_cast<int32_t>(acc.g2);
        out.p2 = static_cast<float>(std::clamp(std::exp(static_cast<double>(acc.v2) - m_run) / s_run, 0.0, 1.0));
    }
    return out;
}

// ============================================================================
// 2-Branch Speculative Tree Topology & Optimal Shape Selection
// ============================================================================

enum class TreeShapeId : uint8_t {
    Invalid = 0,
    A1B1    = 1, // M=3, fork=0, A=[1],       B=[2]
    A2B1    = 2, // M=4, fork=0, A=[1,2],     B=[3]
    A1B2    = 3, // M=4, fork=0, A=[1],       B=[2,3]
    A3B1    = 4, // M=5, fork=0, A=[1,2,3],   B=[4]
    A2B2    = 5, // M=5, fork=0, A=[1,2],     B=[3,4]
    A4B1    = 6, // M=6, fork=0, A=[1,2,3,4], B=[5]
    A3B2    = 7, // M=6, fork=0, A=[1,2,3],   B=[4,5]
    A2B3    = 8, // M=6, fork=0, A=[1,2],     B=[3,4,5] (when SAM gives strong 2-tok continuation)
    F1_A1B1 = 9, // M=4, fork=1, shared=[1],  A=[2],   B=[3]
    F1_A2B1 = 10, // M=5, fork=1, shared=[1], A=[2,3], B=[4]
    F1_A2B2 = 11, // M=6, fork=1, shared=[1], A=[2,3], B=[4,5]
    F1_A3B1 = 12, // M=6, fork=1, shared=[1], A=[2,3,4], B=[5]
};

inline constexpr const char* shape_name(TreeShapeId id) noexcept {
    switch (id) {
        case TreeShapeId::A1B1:    return "A1B1(M=3,f=0)";
        case TreeShapeId::A2B1:    return "A2B1(M=4,f=0)";
        case TreeShapeId::A1B2:    return "A1B2(M=4,f=0)";
        case TreeShapeId::A3B1:    return "A3B1(M=5,f=0)";
        case TreeShapeId::A2B2:    return "A2B2(M=5,f=0)";
        case TreeShapeId::A4B1:    return "A4B1(M=6,f=0)";
        case TreeShapeId::A3B2:    return "A3B2(M=6,f=0)";
        case TreeShapeId::A2B3:    return "A2B3(M=6,f=0)";
        case TreeShapeId::F1_A1B1: return "F1_A1B1(M=4,f=1)";
        case TreeShapeId::F1_A2B1: return "F1_A2B1(M=5,f=1)";
        case TreeShapeId::F1_A2B2: return "F1_A2B2(M=6,f=1)";
        case TreeShapeId::F1_A3B1: return "F1_A3B1(M=6,f=1)";
        case TreeShapeId::Invalid:
        default:                   return "Invalid";
    }
}

struct TwoBranchTree {
    TreeShapeId shape = TreeShapeId::Invalid;
    int32_t     M = 0;
    int32_t     fork_node = 0;       // 0 or 1
    int32_t     branch_b_start = 0;  // first node of Branch B
    int32_t     a_len = 0;           // nodes in Branch A
    int32_t     b_len = 0;           // nodes in Branch B
    std::array<int64_t,  kMaxTreeM> tokens{};
    std::array<int8_t,   kMaxTreeM> parent{};
    std::array<uint8_t,  kMaxTreeM> depth{};
    std::array<uint8_t,  kMaxTreeM> branch_id{}; // 0=trunk, 1=A, 2=B
    std::array<uint16_t, kMaxTreeM> causal_mask{};
    TreeVerifyMeta meta{};

    constexpr bool valid() const noexcept {
        if (M < 3 || M > kMaxTreeM || shape == TreeShapeId::Invalid) return false;
        if (fork_node < 0 || fork_node > 1) return false;
        if (a_len < 1 || b_len < 1) return false;
        if (fork_node + 1 + a_len + b_len != M) return false;
        if (branch_b_start != fork_node + 1 + a_len) return false;
        if (parent[0] != -1) return false;
        for (int i = 1; i < M; ++i) {
            if (parent[i] < 0 || parent[i] >= i) return false;
        }
        // Fork children must have distinct token IDs (prevents double-counting / greedy ambiguity).
        if (tokens[fork_node + 1] == tokens[branch_b_start]) return false;
        return meta.active == 1 && meta.num_nodes == static_cast<uint8_t>(M);
    }
};

// Exact expected emitted tokens E[L] (incl. root verification token) for a 2-branch tree
// with fork probabilities (p1, p2) and per-step continuation acceptance (a_cont, b_cont).
constexpr double expected_accepted_len_2branch(
    double shared_prob,
    double p1, double a_len, double a_cont,
    double p2, double b_len, double b_cont) noexcept
{
    auto geom = [](int len, double r) noexcept -> double {
        double sum = 0.0;
        double cur = 1.0;
        for (int i = 0; i < len; ++i) {
            sum += cur;
            cur *= r;
        }
        return sum;
    };
    const int na = static_cast<int>(a_len);
    const int nb = static_cast<int>(b_len);
    if (na <= 0 || nb <= 0) return 1.0;
    const double branch_e = p1 * geom(na, a_cont) + p2 * geom(nb, b_cont);
    return (shared_prob >= 0.0) ? (1.0 + shared_prob * (1.0 + branch_e)) : (1.0 + branch_e);
}

// Closed-form E[L] for an arbitrary linear chain of length K (M = K + 1) with p_0 = p1.
constexpr double expected_accepted_len_chain(double p1, int k_draft, double a_cont) noexcept {
    if (k_draft <= 0) return 1.0;
    double sum = 0.0;
    double cur = p1;
    for (int i = 0; i < k_draft; ++i) {
        sum += cur;
        cur *= a_cont;
    }
    return 1.0 + sum;
}

inline TwoBranchTree finalize_2branch_tree(
    TreeShapeId shape,
    int64_t root_tok,
    int fork_node,
    int64_t shared_tok,
    int64_t t1, const int32_t* a_cont, int a_extra,
    int64_t t2, const int32_t* b_cont, int b_extra) noexcept
{
    TwoBranchTree tr{};
    if (fork_node < 0 || fork_node > 1 || a_extra < 0 || b_extra < 0) return tr;
    if (t1 < 0 || t2 < 0 || t1 == t2) return tr;
    const int a_len = 1 + a_extra;
    const int b_len = 1 + b_extra;
    const int M = fork_node + 1 + a_len + b_len;
    if (M < 3 || M > kMaxTreeM) return tr;

    tr.shape = shape;
    tr.M = M;
    tr.fork_node = fork_node;
    tr.a_len = a_len;
    tr.b_len = b_len;
    tr.branch_b_start = fork_node + 1 + a_len;
    tr.parent.fill(-1);
    tr.depth.fill(0);
    tr.branch_id.fill(0);
    tr.causal_mask.fill(0);

    tr.tokens[0] = root_tok;
    tr.parent[0] = -1;
    tr.depth[0] = 0;
    tr.branch_id[0] = 0;
    tr.causal_mask[0] = 1u;

    if (fork_node == 1) {
        tr.tokens[1] = shared_tok;
        tr.parent[1] = 0;
        tr.depth[1] = 1;
        tr.branch_id[1] = 0;
        tr.causal_mask[1] = 0x3u;
    }

    // Branch A: contiguous [fork_node + 1 .. branch_b_start - 1]
    for (int i = 0; i < a_len; ++i) {
        const int idx = fork_node + 1 + i;
        const int p = (i == 0) ? fork_node : (idx - 1);
        tr.tokens[idx] = (i == 0) ? t1 : static_cast<int64_t>(a_cont[i - 1]);
        tr.parent[idx] = static_cast<int8_t>(p);
        tr.depth[idx] = static_cast<uint8_t>(tr.depth[p] + 1);
        tr.branch_id[idx] = 1;
        tr.causal_mask[idx] = static_cast<uint16_t>(tr.causal_mask[p] | (1u << idx));
    }

    // Branch B: contiguous [branch_b_start .. M - 1]
    for (int i = 0; i < b_len; ++i) {
        const int idx = tr.branch_b_start + i;
        const int p = (i == 0) ? fork_node : (idx - 1);
        tr.tokens[idx] = (i == 0) ? t2 : static_cast<int64_t>(b_cont[i - 1]);
        tr.parent[idx] = static_cast<int8_t>(p);
        tr.depth[idx] = static_cast<uint8_t>(tr.depth[p] + 1);
        tr.branch_id[idx] = 2;
        tr.causal_mask[idx] = static_cast<uint16_t>(tr.causal_mask[p] | (1u << idx));
    }

    tr.meta.active = 1;
    tr.meta.num_nodes = static_cast<uint8_t>(M);
    tr.meta.fork_node = static_cast<uint8_t>(fork_node);
    tr.meta.branch_b_start = static_cast<uint8_t>(tr.branch_b_start);
    for (int i = 0; i < kMetaCap; ++i) {
        tr.meta.parent[i] = (i < M) ? tr.parent[i] : static_cast<int8_t>(-1);
        tr.meta.causal_mask[i] = (i < M) ? tr.causal_mask[i] : static_cast<uint16_t>(0);
    }
    return tr;
}

// Builds the E[L]-optimal 2-branch speculative tree fitting inside max_m (5 or 6).
// Only uses actual provided continuation tokens (never pads with dummy tokens).
inline TwoBranchTree build_optimal_2branch_tree(
    int64_t root_tok,
    const Dh16Top2& top2,
    const int32_t* a_cont_toks,
    int a_cont_len,
    const int32_t* b_cont_toks,
    int b_cont_len,
    int max_m,
    double a_cont_prob = 0.65,
    double b_cont_prob = 0.65,
    int fork_node = 0,
    int64_t shared_tok = -1) noexcept
{
    TwoBranchTree invalid{};
    if (!top2.finite_valid()) return invalid;
    const int cap_m = std::min(max_m, kMaxTreeM);
    if (cap_m < 3) return invalid;
    if (fork_node == 1 && shared_tok < 0) return invalid;
    if (fork_node < 0 || fork_node > 1) return invalid;

    const double ac = std::clamp(a_cont_prob, 0.0, 1.0);
    const double bc = std::clamp(b_cont_prob, 0.0, 1.0);
    const int avail_a_extra = (a_cont_toks && a_cont_len > 0) ? a_cont_len : 0;
    const int avail_b_extra = (b_cont_toks && b_cont_len > 0) ? b_cont_len : 0;

    struct Cand {
        TreeShapeId id;
        int a_extra;
        int b_extra;
    };
    static constexpr Cand kCandsF0[] = {
        {TreeShapeId::A3B1, 2, 0},
        {TreeShapeId::A2B2, 1, 1},
        {TreeShapeId::A4B1, 3, 0},
        {TreeShapeId::A3B2, 2, 1},
        {TreeShapeId::A2B3, 1, 2},
    };
    static constexpr Cand kCandsF1[] = {
        {TreeShapeId::F1_A2B1, 1, 0},
        {TreeShapeId::F1_A2B2, 1, 1},
        {TreeShapeId::F1_A3B1, 2, 0},
    };

    const Cand* cands = (fork_node == 0) ? kCandsF0 : kCandsF1;
    const int n_cands = (fork_node == 0)
        ? static_cast<int>(sizeof(kCandsF0) / sizeof(kCandsF0[0]))
        : static_cast<int>(sizeof(kCandsF1) / sizeof(kCandsF1[0]));

    double best_el = -1.0;
    Cand best_c{TreeShapeId::Invalid, 0, 0};
    for (int i = 0; i < n_cands; ++i) {
        const Cand& c = cands[i];
        const int need_m = fork_node + 1 + (1 + c.a_extra) + (1 + c.b_extra);
        if (need_m > cap_m) continue;
        if (c.a_extra > avail_a_extra || c.b_extra > avail_b_extra) continue;
        const double el = expected_accepted_len_2branch(
            /*shared_prob=*/(fork_node == 1) ? 1.0 : -1.0,
            top2.p1, static_cast<double>(1 + c.a_extra), ac,
            top2.p2, static_cast<double>(1 + c.b_extra), bc);
        if (el > best_el + 1e-12) {
            best_el = el;
            best_c = c;
        }
    }

    // Fallback when fewer continuation tokens are available than full M=5/6 shapes:
    // maximize (a_extra, b_extra) within available budget (minimum valid tree is M = fork_node + 3).
    if (best_c.id == TreeShapeId::Invalid) {
        const int rem = cap_m - (fork_node + 3);
        int ae = std::min(avail_a_extra, rem);
        int be = std::min(avail_b_extra, rem - ae);
        if (be == 0 && avail_b_extra > 0 && ae > 0) {
            const double el_a = expected_accepted_len_2branch(-1.0, top2.p1, 1 + ae, ac, top2.p2, 1, bc);
            const double el_b = expected_accepted_len_2branch(-1.0, top2.p1, ae, ac, top2.p2, 2, bc);
            if (el_b > el_a) { --ae; be = 1; }
        }
        TreeShapeId sid = TreeShapeId::Invalid;
        if (fork_node == 0) {
            if (ae == 0 && be == 0)      sid = TreeShapeId::A1B1;
            else if (ae == 1 && be == 0) sid = TreeShapeId::A2B1;
            else if (ae == 0 && be == 1) sid = TreeShapeId::A1B2;
            else if (ae == 2 && be == 0) sid = TreeShapeId::A3B1;
            else if (ae == 1 && be == 1) sid = TreeShapeId::A2B2;
            else if (ae == 3 && be == 0) sid = TreeShapeId::A4B1;
            else if (ae == 2 && be == 1) sid = TreeShapeId::A3B2;
            else                         sid = TreeShapeId::A2B3;
        } else {
            if (ae == 0 && be == 0)      sid = TreeShapeId::F1_A1B1;
            else if (ae == 1 && be == 0) sid = TreeShapeId::F1_A2B1;
            else if (ae == 2 && be == 0) sid = TreeShapeId::F1_A3B1;
            else                         sid = TreeShapeId::F1_A2B2;
        }
        best_c = {sid, ae, be};
    }

    return finalize_2branch_tree(
        best_c.id, root_tok, fork_node, shared_tok,
        top2.tok1, a_cont_toks, best_c.a_extra,
        top2.tok2, b_cont_toks, best_c.b_extra);
}

// ============================================================================
// Commit Plan, Clobber-Free KV Compaction & Exact Greedy/Sampled Verifiers
// ============================================================================

struct KvCompactPair {
    uint8_t dst_offset = 0; // relative to base_pos
    uint8_t src_offset = 0; // relative to base_pos (strictly > dst_offset)
};

struct TreeCommitPlan {
    int32_t win_node = 0;
    int32_t path_len = 1;                      // committed tokens (1..M)
    int32_t accepted_drafts = 0;               // path_len - 1 (0..M-1)
    int32_t win_branch = 0;                    // 0=trunk, 1=A, 2=B
    int32_t commit_ring_slot = 0;              // (old_ring_slot + win_node) % ring_slots
    int32_t num_kv_compact_pairs = 0;          // 0 when Branch A or trunk wins!
    std::array<uint8_t, kMaxTreeM> path{};     // root-to-win_node (strictly increasing, path[t] >= t)
    std::array<KvCompactPair, kMaxTreeM> kv_compact_pairs{};
    GdpTreePath gdp_path{};
};

constexpr TreeCommitPlan build_tree_commit_plan(
    const TwoBranchTree& tree,
    int win_node,
    int old_ring_slot,
    int ring_slots) noexcept
{
    TreeCommitPlan plan{};
    if (!tree.valid()) return plan;
    const int wn = (win_node >= 0 && win_node < tree.M) ? win_node : 0;
    std::array<uint8_t, kMaxTreeM> rev{};
    int len = 0;
    int cur = wn;
    while (cur >= 0 && len < kMaxTreeM) {
        rev[static_cast<size_t>(len++)] = static_cast<uint8_t>(cur);
        cur = tree.parent[static_cast<size_t>(cur)];
    }
    for (int i = 0; i < len; ++i) {
        plan.path[static_cast<size_t>(i)] = rev[static_cast<size_t>(len - 1 - i)];
    }
    plan.win_node = wn;
    plan.path_len = len;
    plan.accepted_drafts = len - 1;
    plan.win_branch = tree.branch_id[static_cast<size_t>(wn)];
    plan.commit_ring_slot = (ring_slots > 0) ? ((old_ring_slot + wn) % ring_slots) : 0;

    int np = 0;
    plan.gdp_path.len = len - 1;
    for (int t = 1; t < len; ++t) {
        const uint8_t src = plan.path[static_cast<size_t>(t)];
        plan.gdp_path.dl_idx[t - 1] = static_cast<int8_t>(static_cast<int>(src) - 1);
        if (src != static_cast<uint8_t>(t)) {
            plan.kv_compact_pairs[static_cast<size_t>(np++)] = KvCompactPair{
                static_cast<uint8_t>(t), src};
        }
    }
    plan.num_kv_compact_pairs = np;
    return plan;
}

struct TreeVerifyResult {
    TreeCommitPlan plan{};
    int64_t next_token = 0;
    std::array<int64_t, kMaxTreeM> accepted_tokens{}; // draft tokens along winning path [0..accepted_drafts-1]
};

// Exact greedy verifier (100% bit-exact parity with sequential autoregressive greedy decode).
// `argmax_per_node[m]` is the target model's exact argmax at node `m` given past U ancestors(m).
inline TreeVerifyResult verify_tree_greedy(
    const TwoBranchTree& tree,
    const int32_t* argmax_per_node,
    int old_ring_slot = 0,
    int ring_slots = 1) noexcept
{
    TreeVerifyResult out{};
    if (!tree.valid() || !argmax_per_node) return out;

    int cur = 0;
    while (cur < tree.M) {
        const int32_t pred = argmax_per_node[cur];
        int matched = -1;
        // Scan children in topological order (Branch A checked before Branch B; distinct by invariant).
        for (int c = cur + 1; c < tree.M; ++c) {
            if (tree.parent[static_cast<size_t>(c)] == cur &&
                tree.tokens[static_cast<size_t>(c)] == static_cast<int64_t>(pred)) {
                matched = c;
                break;
            }
        }
        if (matched < 0) {
            out.next_token = static_cast<int64_t>(pred);
            break;
        }
        cur = matched;
    }
    // If we exited on a leaf (no children), emit the target prediction at that leaf.
    bool has_child = false;
    for (int c = cur + 1; c < tree.M; ++c) {
        if (tree.parent[static_cast<size_t>(c)] == cur) { has_child = true; break; }
    }
    if (!has_child) {
        out.next_token = static_cast<int64_t>(argmax_per_node[cur]);
    }
    out.plan = build_tree_commit_plan(tree, cur, old_ring_slot, ring_slots);
    for (int t = 1; t < out.plan.path_len; ++t) {
        out.accepted_tokens[static_cast<size_t>(t - 1)] =
            tree.tokens[static_cast<size_t>(out.plan.path[static_cast<size_t>(t)])];
    }
    return out;
}

// Exact lossless multi-branch verification for deterministic distinct candidates (TVD = 0).
// Delegates directly to dp_tree::det_topk_sample_node (normalized recursive residual p_tilde_k = r_k / Z_k).
inline TreeVerifyResult verify_tree_sampled_det(
    const TwoBranchTree& tree,
    const double* const* target_probs_per_node,
    size_t vocab_size,
    double* residual_buf,
    hf::nemochonk::dp_tree::SplitMix64& rng,
    int old_ring_slot = 0,
    int ring_slots = 1) noexcept
{
    TreeVerifyResult out{};
    if (!tree.valid() || !target_probs_per_node || !residual_buf || vocab_size == 0) return out;

    int cur = 0;
    while (cur < tree.M) {
        uint32_t cand_toks[2] = {};
        uint8_t  cand_nodes[2] = {};
        size_t n_c = 0;
        for (int c = cur + 1; c < tree.M && n_c < 2; ++c) {
            if (tree.parent[static_cast<size_t>(c)] == cur) {
                cand_toks[n_c] = static_cast<uint32_t>(tree.tokens[static_cast<size_t>(c)]);
                cand_nodes[n_c] = static_cast<uint8_t>(c);
                ++n_c;
            }
        }
        if (n_c == 0) {
            out.next_token = static_cast<int64_t>(
                hf::nemochonk::dp_tree::detail::sample_categorical(
                    target_probs_per_node[cur], vocab_size, rng));
            break;
        }
        const auto sr = hf::nemochonk::dp_tree::det_topk_sample_node(
            target_probs_per_node[cur], cand_toks, n_c, vocab_size, residual_buf, rng);
        if (sr.accepted_branch >= 0 && static_cast<size_t>(sr.accepted_branch) < n_c) {
            cur = cand_nodes[sr.accepted_branch];
            continue;
        }
        out.next_token = static_cast<int64_t>(sr.token);
        break;
    }
    out.plan = build_tree_commit_plan(tree, cur, old_ring_slot, ring_slots);
    for (int t = 1; t < out.plan.path_len; ++t) {
        out.accepted_tokens[static_cast<size_t>(t - 1)] =
            tree.tokens[static_cast<size_t>(out.plan.path[static_cast<size_t>(t)])];
    }
    return out;
}

} // namespace hf::nemochonk::dh16_tree2
