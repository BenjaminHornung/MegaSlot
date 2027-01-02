#pragma once

// CONTRACT_09 / Wave-134-B
//   (a) JCGA-EXL3 Dual-Guarded Scale & Cold-Tier Verifier (0 B VRAM, 0 kernel changes)
//   (b) B4-ZeroWeight-Think Hybrid Branch Selector & Headroom Controller (0 B extra weights)
//
// Header-only C++20, 0 external deps (stdlib only). No GPU code.
// Source of truth: /home/hornung/AI/scratch/CONTRACT_09_N55_JCGA_EXL3_AND_B4_THINK.md

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace hf::w134b {

// ------------------------------------------------------------------------------------------------
// (a) JCGA-EXL3 — Dual-Guarded Scale & Cold-Tier Verifier
//     "0 B VRAM / 0 C++20/HIP-Kernel-Änderungen / 0 extra FLOPs" [C]
// ------------------------------------------------------------------------------------------------

inline constexpr float kJcgaScaleLo = 1.0e-2f;   // [1e-2, 1e2] FP16/WHT-Overflow-Schutz
inline constexpr float kJcgaScaleHi = 1.0e2f;
inline constexpr double kJcgaHnmseEps = 1.0e-12;  // h_opt <= h_base + 1e-12

// Validates JCGA suh/svh diagonal scales (FP16-domain values passed as float).
// Fail-closed: rejects NaN, Inf, exact 0, and any magnitude outside [1e-2, 1e2].
// Zero NaN/Inf/underflow/overflow by construction.
inline bool validate_jcga_scales(float suh, float svh) noexcept {
    const auto ok = [](float v) noexcept -> bool {
        if (!std::isfinite(v)) return false;
        const float av = std::fabs(v);
        if (av == 0.0f) return false;                 // exact 0 rejected fail-closed
        if (av < kJcgaScaleLo) return false;           // underflow / out-of-range
        if (av > kJcgaScaleHi) return false;           // overflow / out-of-range
        return true;
    };
    return ok(suh) && ok(svh);
}

// Dual-Guard (PFLICHT): candidate (suh_new, svh_new, Q_new) is accepted only when
//   (1) w_nmse_new <= w_nmse_base * (1 + w_tol)
//   (2) h_nmse_new <= h_nmse_base + 1e-12
// Fail-closed on any non-finite input or negative tolerance.
inline bool dual_guard_accept(double w_nmse_base, double h_nmse_base,
                              double w_nmse_new, double h_nmse_new,
                              double w_tol) noexcept {
    if (!std::isfinite(w_nmse_base) || !std::isfinite(h_nmse_base) ||
        !std::isfinite(w_nmse_new)  || !std::isfinite(h_nmse_new)  ||
        !std::isfinite(w_tol)) {
        return false;
    }
    if (w_tol < 0.0) return false;
    if (w_nmse_base < 0.0 || h_nmse_base < 0.0 || w_nmse_new < 0.0 || h_nmse_new < 0.0) {
        return false; // NMSE is non-negative by definition; negative is fail-closed
    }
    const bool w_ok = (w_nmse_new <= w_nmse_base * (1.0 + w_tol));
    const bool h_ok = (h_nmse_new <= h_nmse_base + kJcgaHnmseEps);
    return w_ok && h_ok;
}

// Cold-Tier VRAM budget (exact integer arithmetic, 607,780 B/cold-expert, v26-kompatibel).
// Floor n_cold >= 1228 (4x256K LastKV2L K4V2 + 450-MiB-XTX-Floor; 1227 fail-closed).
// Coupled with CONTRACT_07(a) router hit counts (zero-hit first, then ascending hits).
inline constexpr std::int64_t kColdExpertBytes = 607780;      // B/cold-expert
inline constexpr std::int32_t kMinColdExpertsFloor = 1228;    // hard floor
inline constexpr std::int32_t kColdExpertsRejected = 1227;    // fail-closed witness

inline constexpr std::int64_t kColdTierBytes2601 = 1580835780; // 2601 * 607780
inline constexpr std::int64_t kColdTierBytes3324 = 2020260720; // 3324 * 607780

inline constexpr std::int64_t cold_tier_budget_bytes(std::int32_t n_cold) noexcept {
    if (n_cold < 0) return -1;
    return static_cast<std::int64_t>(n_cold) * kColdExpertBytes;
}

inline constexpr bool validate_cold_tier_floor(std::int32_t n_cold) noexcept {
    return n_cold >= kMinColdExpertsFloor;
}

struct ExpertHitCount {
    std::int32_t expert_id = -1;
    std::int64_t hit_count = 0; // CONTRACT_07(a) router hit count
};

// CONTRACT_07(a) eviction order: zero-hit experts first, then ascending hit counts.
// Deterministic tie-break by expert_id.
inline bool cold_tier_evict_before(const ExpertHitCount& a, const ExpertHitCount& b) noexcept {
    const bool a_zero = (a.hit_count == 0);
    const bool b_zero = (b.hit_count == 0);
    if (a_zero != b_zero) return a_zero; // zero-hit first
    if (a.hit_count != b.hit_count) return a.hit_count < b.hit_count; // then ascending hits
    return a.expert_id < b.expert_id;
}

// In-place ordering helper (stdlib sort; no external deps).
inline void order_cold_tier_evict(std::vector<ExpertHitCount>& experts) {
    std::sort(experts.begin(), experts.end(), cold_tier_evict_before);
}

// ------------------------------------------------------------------------------------------------
// (b) B4-ZeroWeight-Think — Hybrid Branch Selector & Headroom Controller
//     "0 B Extra-Gewichte" on 3 idle B=4 slots at B=1-User [C]
// ------------------------------------------------------------------------------------------------

inline constexpr std::int32_t kB4Branches = 3;
inline constexpr std::int64_t kGdpStateBytesPerBranch = 31653888; // 31,653,888 B
inline constexpr std::int64_t kKvBytesPerTokLastKv2lK4v2 = 656;   // LastKV2L K4V2
inline constexpr std::int64_t kKvBytesPerTok8L = 2624;            // 8L
inline constexpr std::int32_t kB4MaxThinkTokens = 2048;
inline constexpr std::int64_t kB4HeadroomLimitBytes = 95LL * 1024LL * 1024LL; // 95 MiB

// Exact headroom math:
//   extra_bytes = 3 * L_think * kv_bytes_per_tok + 3 * 31,653,888
inline constexpr std::int64_t b4_extra_bytes(std::int32_t l_think,
                                             std::int64_t kv_bytes_per_tok) noexcept {
    if (l_think < 0 || kv_bytes_per_tok < 0) return -1;
    return static_cast<std::int64_t>(kB4Branches) * static_cast<std::int64_t>(l_think) * kv_bytes_per_tok
         + static_cast<std::int64_t>(kB4Branches) * kGdpStateBytesPerBranch;
}

// Fail-closed headroom check (before every think start).
inline bool fits_headroom(std::int64_t extra_bytes, std::int64_t available_bytes) noexcept {
    if (extra_bytes < 0 || available_bytes < 0) return false;
    return extra_bytes <= available_bytes;
}

inline bool fits_b4_think_headroom(std::int32_t l_think,
                                   std::int64_t kv_bytes_per_tok,
                                   std::int64_t available_bytes) noexcept {
    const std::int64_t extra = b4_extra_bytes(l_think, kv_bytes_per_tok);
    return fits_headroom(extra, available_bytes);
}

enum class SelectionMode : std::uint8_t {
    HybridExecMoeCd = 0,   // DEFAULT (PFLICHT)
    BlindMajorityVote = 1  // LOCKED OUT in production default
};

struct BranchCandidate {
    std::int32_t branch_id = -1;
    bool exec_passed = false;          // Exec/AST/Schema-Pass (hard gate)
    double moe_cd_agreement = 0.0;     // calibrated [0,1]
    double normalized_logprob = 0.0;   // finite (typically <= 0)
    double self_cost_penalty = 0.0;    // finite, >= 0
    std::int32_t vote_count = 0;       // only meaningful for blind majority mode
};

struct SelectionResult {
    std::int32_t selected_branch_id = -1;
    SelectionMode mode_used = SelectionMode::HybridExecMoeCd;
    bool trap_vulnerable = false;
    bool ok = false;
    const char* reason = "unset";
};

inline bool score_components_valid(const BranchCandidate& c) noexcept {
    if (!std::isfinite(c.moe_cd_agreement) || !std::isfinite(c.normalized_logprob) ||
        !std::isfinite(c.self_cost_penalty)) {
        return false;
    }
    if (c.moe_cd_agreement < 0.0 || c.moe_cd_agreement > 1.0) return false;
    if (c.self_cost_penalty < 0.0) return false;
    const double s = c.moe_cd_agreement + c.normalized_logprob - c.self_cost_penalty;
    return std::isfinite(s);
}

// Calibrated finite score: MoE-CD agreement + normalized logprob - self-cost penalty.
inline double calibrated_score(const BranchCandidate& c) noexcept {
    return c.moe_cd_agreement + c.normalized_logprob - c.self_cost_penalty;
}

inline bool better_hybrid_candidate(const BranchCandidate& lhs, const BranchCandidate& rhs) noexcept {
    // Hard Exec/AST/Schema-Pass Filter:
    // ANY exec_passed == true branch strictly dominates ALL exec_passed == false branches.
    if (lhs.exec_passed != rhs.exec_passed) return lhs.exec_passed;

    // Tie-break/fallback via calibrated finite score (strict finite/range checks).
    const bool lsv = score_components_valid(lhs);
    const bool rsv = score_components_valid(rhs);
    if (lsv != rsv) return lsv; // valid score dominates invalid
    if (lsv && rsv) {
        const double ls = calibrated_score(lhs);
        const double rs = calibrated_score(rhs);
        if (ls != rs) return ls > rs;
    }
    // Deterministic final tie-break: lower branch_id (stable).
    return lhs.branch_id < rhs.branch_id;
}

inline bool better_majority_candidate(const BranchCandidate& lhs, const BranchCandidate& rhs) noexcept {
    if (lhs.vote_count != rhs.vote_count) return lhs.vote_count > rhs.vote_count;
    // Deterministic tie-break (does NOT use exec_passed; blind by definition).
    return lhs.branch_id < rhs.branch_id;
}

// Select branch. Default is HybridExecMoeCd.
// BlindMajorityVote is LOCKED OUT unless allow_blind_majority == true.
// When blind majority is explicitly unlocked, result.trap_vulnerable == true.
inline SelectionResult select_branch(const std::vector<BranchCandidate>& branches,
                                     SelectionMode mode = SelectionMode::HybridExecMoeCd,
                                     bool allow_blind_majority = false) noexcept {
    SelectionResult r;
    r.mode_used = mode;
    r.trap_vulnerable = false;
    r.ok = false;
    r.selected_branch_id = -1;

    if (branches.empty()) {
        r.reason = "no_branches";
        return r;
    }

    if (mode == SelectionMode::BlindMajorityVote) {
        if (!allow_blind_majority) {
            r.reason = "blind_majority_locked_out";
            r.trap_vulnerable = false;
            r.ok = false;
            return r;
        }
        // Explicitly unlocked: mark trap-vulnerable and run blind majority.
        r.trap_vulnerable = true;
        std::size_t best = 0;
        for (std::size_t i = 1; i < branches.size(); ++i) {
            if (better_majority_candidate(branches[i], branches[best])) best = i;
        }
        r.selected_branch_id = branches[best].branch_id;
        r.ok = (r.selected_branch_id >= 0);
        r.reason = r.ok ? "blind_majority_unlocked_trap_vulnerable" : "invalid_branch_id";
        return r;
    }

    // HybridExecMoeCd (default): hard exec/AST/schema-pass filter, then score tie-break/fallback.
    r.mode_used = SelectionMode::HybridExecMoeCd;
    r.trap_vulnerable = false;
    std::size_t best = 0;
    for (std::size_t i = 1; i < branches.size(); ++i) {
        if (better_hybrid_candidate(branches[i], branches[best])) best = i;
    }
    r.selected_branch_id = branches[best].branch_id;
    r.ok = (r.selected_branch_id >= 0);
    r.reason = r.ok ? "hybrid_exec_moecd" : "invalid_branch_id";
    return r;
}

// ------------------------------------------------------------------------------------------------
// Early-Kill Pruning (after 25 % think length)
// Prunes extreme divergence/self-cost branches while structurally enforcing
// active_branches >= 2 ALWAYS.
// ------------------------------------------------------------------------------------------------

inline constexpr float kB4PruneMinProgress = 0.25f;      // 25% think length
inline constexpr std::int32_t kB4MinActiveBranches = 2;   // ALWAYS >= 2
inline constexpr double kB4PruneDivergenceLimit = 2.0;    // extreme divergence
inline constexpr double kB4PruneSelfCostLimit = 2.0;      // extreme self-cost

struct PruneCandidate {
    std::int32_t branch_id = -1;
    double divergence = 0.0;
    double self_cost_penalty = 0.0;
    bool active = true;
};

struct PruneResult {
    std::int32_t active_count = 0;
    std::int32_t pruned_count = 0;
    bool progress_gate_open = false;
};

inline double prune_badness(const PruneCandidate& c) noexcept {
    const double d = std::isfinite(c.divergence) ? c.divergence : std::numeric_limits<double>::infinity();
    const double s = std::isfinite(c.self_cost_penalty) ? c.self_cost_penalty : std::numeric_limits<double>::infinity();
    return d + s;
}

inline bool is_extreme_prune_candidate(const PruneCandidate& c) noexcept {
    if (!std::isfinite(c.divergence) || !std::isfinite(c.self_cost_penalty)) return true;
    return (c.divergence >= kB4PruneDivergenceLimit) || (c.self_cost_penalty >= kB4PruneSelfCostLimit);
}

// Early-kill pruning. Only prunes when think_progress >= 25%.
// Structurally enforces >= 2 active branches ALWAYS (keeps the 2 lowest-badness branches).
inline PruneResult early_kill_prune(std::vector<PruneCandidate>& branches,
                                     float think_progress) noexcept {
    PruneResult out;
    out.progress_gate_open = std::isfinite(think_progress) && (think_progress >= kB4PruneMinProgress);

    auto count_active = [&]() -> std::int32_t {
        std::int32_t n = 0;
        for (const auto& b : branches) {
            if (b.active) ++n;
        }
        return n;
    };

    if (!out.progress_gate_open) {
        out.active_count = count_active();
        out.pruned_count = 0;
        // Structural safety: if caller passed fewer than 2 actives, do not invent branches;
        // report the count honestly (caller must respect kB4MinActiveBranches at setup).
        return out;
    }

    // Collect active indices sorted by badness descending (worst first).
    std::vector<std::size_t> active_idx;
    active_idx.clear();
    active_idx.reserve(branches.size());
    for (std::size_t i = 0; i < branches.size(); ++i) {
        if (branches[i].active) active_idx.push_back(i);
    }
    std::sort(active_idx.begin(), active_idx.end(), [&](std::size_t a, std::size_t b) {
        const double ba = prune_badness(branches[a]);
        const double bb = prune_badness(branches[b]);
        if (ba != bb) return ba > bb; // worst first
        return branches[a].branch_id > branches[b].branch_id;
    });

    std::int32_t active = static_cast<std::int32_t>(active_idx.size());
    for (std::size_t k = 0; k < active_idx.size(); ++k) {
        if (active <= kB4MinActiveBranches) break; // ALWAYS >= 2
        const std::size_t idx = active_idx[k];
        if (!branches[idx].active) continue;
        if (is_extreme_prune_candidate(branches[idx])) {
            branches[idx].active = false;
            --active;
            ++out.pruned_count;
        }
    }

    // Structural enforcement: if somehow still < 2 (e.g. caller started with <2), reactivate
    // the best inactive branches by badness to guarantee >= 2 whenever possible.
    if (active < kB4MinActiveBranches) {
        std::vector<std::size_t> inactive_idx;
        inactive_idx.reserve(branches.size());
        for (std::size_t i = 0; i < branches.size(); ++i) {
            if (!branches[i].active) inactive_idx.push_back(i);
        }
        std::sort(inactive_idx.begin(), inactive_idx.end(), [&](std::size_t a, std::size_t b) {
            const double ba = prune_badness(branches[a]);
            const double bb = prune_badness(branches[b]);
            if (ba != bb) return ba < bb; // best first
            return branches[a].branch_id < branches[b].branch_id;
        });
        for (std::size_t k = 0; k < inactive_idx.size() && active < kB4MinActiveBranches; ++k) {
            branches[inactive_idx[k]].active = true;
            ++active;
            if (out.pruned_count > 0) --out.pruned_count;
        }
    }

    out.active_count = count_active();
    // Final structural invariant.
    if (out.active_count < kB4MinActiveBranches) {
        // Cannot satisfy if fewer than 2 branches exist total; keep honest count.
        // Callers must provide >= 2 branches.
    }
    return out;
}

} // namespace hf::w134b
