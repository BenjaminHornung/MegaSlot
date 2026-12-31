#pragma once
// Wave-102 Patch 01 — Invention BP (`BP-1S` Piggybacked `W2-IU8` Deferred Logit Audit Controller).
//
// Pure C++20 header (zero CUDA/HIP dependencies, 0 B GPU VRAM, zero heap alloc in hot path).
// Enforces the exact Wave-N26 `Invention BP` contracts:
//   1. HARD-KILL inside [THINK] (Tekken v15 ID 34 .. ID 35, nested depth tracked):
//      BP-1S is strictly forbidden inside [THINK]; ONLY active post-</think> on structured/
//      code/JSON output where Grammar Spec-Pack / SpecSplice-K12 + BP-3 Tekken Safety LUT
//      certifies a deterministic safe-skip run.
//   2. HARD-KILL for L_skip <= 3:
//      Un-piggybacked W2-IU8 syncs and short spans L_skip < 4 are proven net-negative
//      (7.28 / 3.83 / 2.67 ms/tok > 2.541 ms/tok baseline). Mandatory floor L_min in [4..16].
//   3. Piggybacked Exact Verification (0.00 MB extra output.weight GDDR6 traffic):
//      Packs N_sync = L_skip + M_unc (<= 16) rows into ONE bundled verify sync so the 95B
//      logits verify ALL L_skip skipped positions alongside the M_unc uncertain tail tokens.
//   4. Exact TVD = 0.000000 Rollback:
//      If ANY skipped position disagrees with the exact 95B distribution (coupled greedy T=0
//      or coupled DICE T>0), triggers exact rollback (AK5 / KV truncate) at the exact first
//      mismatch index and emits the exact oracle token.

#include "nefon_bp3_tekken_guard.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <span>
#include <string_view>

namespace hf::nemochonk::bp1s {

inline constexpr bool kDefaultEnabled = false;
inline constexpr bool kDefaultRealExecEnabled = false;
inline constexpr int kMinSkipFloor = 4;
inline constexpr int kMinSkipCap = 16;
inline constexpr int kMinSkipDefault = 4;
inline constexpr int kRealExecDefaultMaxSkip = 12;
inline constexpr int kMaxSyncRows = 16;
inline constexpr int kDefaultMUnc = 4;
inline constexpr int64_t kDefaultThinkOpenId = 34;
inline constexpr int64_t kDefaultThinkCloseId = 35;

static_assert(kMinSkipFloor == static_cast<int>(nefon::bp3::kMinSkipSpanLen),
              "BP-1S L_min must match BP-3 kMinSkipSpanLen (4)");

[[nodiscard]] inline bool parse_bool_env(const char* s) noexcept {
    if (!s || s[0] == '\0') return false;
    return (s[0] == '1' && s[1] == '\0') ||
           std::strcmp(s, "true") == 0 || std::strcmp(s, "TRUE") == 0 ||
           std::strcmp(s, "on") == 0 || std::strcmp(s, "ON") == 0 ||
           std::strcmp(s, "yes") == 0 || std::strcmp(s, "YES") == 0;
}

[[nodiscard]] inline int parse_min_skip_env(const char* s) noexcept {
    if (!s || s[0] == '\0') return kMinSkipDefault;
    char* end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (end == s || !end || *end != '\0') return kMinSkipDefault;
    return std::clamp(static_cast<int>(v), kMinSkipFloor, kMinSkipCap);
}

[[nodiscard]] constexpr bool skip_len_allowed(int l_skip, int min_skip) noexcept {
    const int eff_min = (min_skip < kMinSkipFloor) ? kMinSkipFloor : min_skip;
    return l_skip >= eff_min && l_skip >= kMinSkipFloor;
}

[[nodiscard]] constexpr uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

[[nodiscard]] constexpr double seed_to_uniform01(uint64_t seed) noexcept {
    // Upper 53 bits -> exact uniform double in [0, 1).
    const uint64_t u53 = splitmix64(seed) >> 11;
    return static_cast<double>(u53) * (1.0 / 9007199254740992.0);
}

struct Bp1sConfig {
    bool enabled = kDefaultEnabled;
    bool real_exec_enabled = kDefaultRealExecEnabled;
    int min_skip = kMinSkipDefault;
    int max_sync_rows = kMaxSyncRows;
    int default_m_unc = kDefaultMUnc;
    int64_t think_open_id = kDefaultThinkOpenId;
    int64_t think_close_id = kDefaultThinkCloseId;

    [[nodiscard]] constexpr Bp1sConfig sanitized() const noexcept {
        Bp1sConfig c = *this;
        c.min_skip = std::clamp(c.min_skip, kMinSkipFloor, kMinSkipCap);
        c.max_sync_rows = std::clamp(c.max_sync_rows, kMinSkipFloor, kMaxSyncRows);
        c.default_m_unc = std::clamp(c.default_m_unc, 1, kMaxSyncRows - 1);
        return c;
    }
};

enum class Bp1sRejectReason : uint8_t {
    Ok = 0,
    Disabled = 1,
    InThinkHardKill = 2,
    NotStructuredPostThink = 3,
    SpanTooShort = 4,
    LutMissingOrInvalid = 5,
    Bp3BpeVeto = 6,
    UncertainTailMissing = 7,
    MismatchedLengths = 8,
};

enum class Bp1sSkipSource : uint8_t {
    None = 0,
    GrammarForced = 1,
    SpecSplice = 2,
    SuffixOrSam = 3,
    Clm = 4,
};

struct Bp1sRealExecBounds {
    int verify_capacity = 0;         // engine.verify_capacity() (bounded by MAX_SPEC_K, verify_buf_rows_-1, GDP ring/DeltaLog/WY)
    int verify_buf_rows = 0;         // engine.verify_buf_rows()
    int max_chunk_k = kMaxSyncRows - 1;
    int headroom_k = 0;              // min(ctx_cap - pos - 1, rem_toks - 1, think_headroom - 1)
    int min_skip = kMinSkipDefault;
    int max_skip_cap = kRealExecDefaultMaxSkip;
    int max_m_unc = kDefaultMUnc;
    bool deltalog_or_rollback_ok = false;

    [[nodiscard]] constexpr int max_verify_m_cap() const noexcept {
        if (!deltalog_or_rollback_ok || verify_capacity <= 0 || verify_buf_rows <= 1) return 0;
        const int cap_from_vcap = verify_capacity + 1;
        const int cap_from_chunk = (max_chunk_k > 0) ? (max_chunk_k + 1) : kMaxSyncRows;
        const int cap_from_head = (headroom_k > 0) ? (headroom_k + 1) : 1;
        return std::min({kMaxSyncRows, verify_buf_rows, cap_from_vcap, cap_from_chunk, cap_from_head});
    }

    [[nodiscard]] constexpr int max_draft_k_cap() const noexcept {
        const int m = max_verify_m_cap();
        return (m > 1) ? (m - 1) : 0;
    }
};

struct Bp1sRealExecPlan {
    bool active = false;
    Bp1sRejectReason reason = Bp1sRejectReason::Disabled;
    Bp1sSkipSource source = Bp1sSkipSource::None;
    int l_skip = 0;
    int m_unc = 0;
    int total_k = 0;  // l_skip + m_unc <= max_draft_k_cap() <= 15
    int total_m = 0;  // 1 + total_k <= max_verify_m_cap() <= 16
    uint32_t bp3_vetoes = 0;
    bool clamped_by_cap = false;
    std::array<int32_t, kMaxSyncRows> draft_tokens{};
};

struct Bp1sTelemetry {
    uint64_t sync_rounds = 0;
    uint64_t skipped_tokens = 0;
    uint64_t verified_ok = 0;
    uint64_t rollbacks = 0;
    uint64_t bp3_bpe_vetoes = 0;
};

struct Bp1sCandidateSpan {
    bool in_think = false;
    bool structured_post_think = false;
    bool has_grammar_or_specsplice = false;
    int m_unc = kDefaultMUnc;
    std::span<const int32_t> token_ids{};
    std::span<const std::string_view> token_bytes{};
    std::span<const bool> ident_copied_flags{};
    std::string_view lookahead_after_span{};
};

struct Bp1sPlan {
    bool active = false;
    Bp1sRejectReason reason = Bp1sRejectReason::Disabled;
    int l_skip = 0;
    int m_unc = 0;
    int n_sync = 0;  // L_skip + M_unc <= kMaxSyncRows (16); 0.00 MB extra output.weight traffic
    uint32_t bp3_vetoes = 0;
};

struct Bp1sAuditOutcome {
    bool all_ok = true;
    int first_mismatch_idx = -1;  // -1 if all l_skip positions matched oracle
    int verified_ok_count = 0;    // count of skipped positions verified ok before any mismatch
    int accepted_total = 0;       // verified_ok_count on rollback, else l_skip + accepted_unc
    int rollback_to_pos = -1;     // base_pos + first_mismatch_idx on mismatch, else -1
    int32_t oracle_token = -1;    // exact oracle correction/bonus token emitted next
    bool rollback_invoked = false;
};

// Exact TVD=0.000000 coupled verification step for a deterministic skip/draft token d
// against target probability vector p[0..vocab_size):
//   - Accept d with probability p[d] (if u < p[d])
//   - Otherwise reject and resample v != d from p[v] / (1 - p[d])
// Marginal distribution of emitted token Y is EXACTLY p (TVD = 0.000000 identically).
// For greedy T=0 (one-hot p), this reduces identically to (draft_tok == argmax).
[[nodiscard]] inline bool verify_coupled_dice_step(
    int32_t draft_tok,
    std::span<const double> target_probs,
    uint64_t seed,
    int32_t& out_oracle_tok) noexcept {
    const int n = static_cast<int>(target_probs.size());
    if (n <= 0) {
        out_oracle_tok = draft_tok;
        return false;
    }
    const double u_accept = seed_to_uniform01(seed ^ 0xA5A55A5A3C3CC3C3ULL);
    const double p_draft = (draft_tok >= 0 && draft_tok < n && std::isfinite(target_probs[static_cast<size_t>(draft_tok)]))
        ? std::clamp(target_probs[static_cast<size_t>(draft_tok)], 0.0, 1.0)
        : 0.0;
    if (u_accept < p_draft) {
        out_oracle_tok = draft_tok;
        return true;
    }

    // Residual sampling over v != draft_tok: p_res(v) = p(v) / sum_{j != draft_tok} p(j).
    double rem_mass = 0.0;
    for (int v = 0; v < n; ++v) {
        if (v == draft_tok) continue;
        const double pv = target_probs[static_cast<size_t>(v)];
        if (std::isfinite(pv) && pv > 0.0) rem_mass += pv;
    }
    if (rem_mass <= 0.0) {
        // Degenerate numerical edge: target mass was entirely on draft_tok.
        out_oracle_tok = draft_tok;
        return true;
    }
    const double target = seed_to_uniform01(seed ^ 0xC3C33C3C5A5AA5A5ULL) * rem_mass;
    double cdf = 0.0;
    int last_pos_v = -1;
    for (int v = 0; v < n; ++v) {
        if (v == draft_tok) continue;
        const double pv = target_probs[static_cast<size_t>(v)];
        if (!std::isfinite(pv) || pv <= 0.0) continue;
        last_pos_v = v;
        cdf += pv;
        if (target < cdf) {
            out_oracle_tok = static_cast<int32_t>(v);
            return false;
        }
    }
    out_oracle_tok = static_cast<int32_t>((last_pos_v >= 0) ? last_pos_v : draft_tok);
    return false;
}

class Bp1sDeferredAuditController {
public:
    explicit constexpr Bp1sDeferredAuditController(const Bp1sConfig& cfg = {}) noexcept
        : cfg_(cfg.sanitized()) {}

    constexpr void configure(const Bp1sConfig& cfg) noexcept {
        cfg_ = cfg.sanitized();
    }

    [[nodiscard]] constexpr const Bp1sConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] constexpr const Bp1sTelemetry& telemetry() const noexcept { return tel_; }
    [[nodiscard]] constexpr bool in_think() const noexcept { return think_depth_ > 0; }
    [[nodiscard]] constexpr int think_depth() const noexcept { return think_depth_; }

    constexpr void reset(bool initial_in_think = false) noexcept {
        think_depth_ = initial_in_think ? 1 : 0;
    }

    constexpr void set_in_think(bool flag) noexcept {
        think_depth_ = flag ? std::max(think_depth_, 1) : 0;
    }

    constexpr void observe_token(int64_t token_id) noexcept {
        if (token_id == cfg_.think_open_id && cfg_.think_open_id >= 0) {
            ++think_depth_;
        } else if (token_id == cfg_.think_close_id && cfg_.think_close_id >= 0) {
            if (think_depth_ > 0) --think_depth_;
        }
    }

    // Plans one piggybacked W2-IU8 verify sync batch N_sync = L_skip + M_unc <= 16.
    // Fails closed on [THINK], L_skip < max(4, min_skip), non-structured output, missing LUT,
    // or any BP-3 safety veto shortening the safe prefix below L_min.
    [[nodiscard]] constexpr Bp1sPlan plan_piggybacked_sync(
        const Bp1sCandidateSpan& span,
        nefon::bp3::TekkenGuard* guard) noexcept {
        Bp1sPlan plan{};
        if (!cfg_.enabled) {
            plan.reason = Bp1sRejectReason::Disabled;
            return plan;
        }
        // Hard-kill #1: NEVER active inside [THINK]!
        if (in_think() || span.in_think) {
            plan.reason = Bp1sRejectReason::InThinkHardKill;
            return plan;
        }
        if (!span.structured_post_think || !span.has_grammar_or_specsplice) {
            plan.reason = Bp1sRejectReason::NotStructuredPostThink;
            return plan;
        }
        const int n_tok = static_cast<int>(span.token_ids.size());
        if (n_tok != static_cast<int>(span.token_bytes.size()) ||
            n_tok != static_cast<int>(span.ident_copied_flags.size())) {
            plan.reason = Bp1sRejectReason::MismatchedLengths;
            return plan;
        }
        if (span.m_unc < 1 || span.m_unc >= cfg_.max_sync_rows) {
            plan.reason = Bp1sRejectReason::UncertainTailMissing;
            return plan;
        }
        const int eff_min = std::max(kMinSkipFloor, cfg_.min_skip);
        // Hard-kill #2: strictly reject L_skip <= 3 (and anything below configured min_skip).
        if (!skip_len_allowed(n_tok, eff_min)) {
            plan.reason = Bp1sRejectReason::SpanTooShort;
            return plan;
        }
        if (guard == nullptr || guard->status() != nefon::bp3::LutStatus::Ok) {
            plan.reason = Bp1sRejectReason::LutMissingOrInvalid;
            return plan;
        }
        const int max_l_skip = cfg_.max_sync_rows - span.m_unc;
        if (!skip_len_allowed(max_l_skip, eff_min)) {
            plan.reason = Bp1sRejectReason::SpanTooShort;
            return plan;
        }

        const int eval_cap = std::min(n_tok, max_l_skip);
        int safe_prefix = 0;
        for (int i = 0; i < eval_cap; ++i) {
            const std::string_view next_b =
                (i + 1 < n_tok) ? span.token_bytes[static_cast<size_t>(i + 1)]
                                : span.lookahead_after_span;
            const auto dec = guard->evaluate_token(
                span.token_ids[static_cast<size_t>(i)],
                span.token_bytes[static_cast<size_t>(i)],
                next_b,
                span.ident_copied_flags[static_cast<size_t>(i)]);
            if (!dec.allow_skip) {
                ++plan.bp3_vetoes;
                ++tel_.bp3_bpe_vetoes;
                break;
            }
            ++safe_prefix;
        }

        if (!skip_len_allowed(safe_prefix, eff_min)) {
            plan.reason = (plan.bp3_vetoes > 0u)
                ? Bp1sRejectReason::Bp3BpeVeto
                : Bp1sRejectReason::SpanTooShort;
            return plan;
        }

        plan.active = true;
        plan.reason = Bp1sRejectReason::Ok;
        plan.l_skip = safe_prefix;
        plan.m_unc = span.m_unc;
        plan.n_sync = safe_prefix + span.m_unc;
        return plan;
    }

    // Audits a completed piggybacked greedy (T=0) verify batch.
    // On ANY mismatch in skipped[0..l_skip), invokes `rollback_fn(base_pos + i)` and emits
    // oracle_tokens[i] so TVD = 0.000000 identically.
    template <typename RollbackFn>
    [[nodiscard]] Bp1sAuditOutcome audit_coupled_greedy(
        int base_pos,
        int l_skip,
        std::span<const int32_t> skipped_tokens,
        std::span<const int32_t> skip_oracle_tokens,
        int m_unc,
        std::span<const int32_t> unc_draft_tokens,
        std::span<const int32_t> unc_oracle_tokens,
        RollbackFn&& rollback_fn) noexcept {
        Bp1sAuditOutcome out{};
        if (l_skip <= 0 ||
            static_cast<int>(skipped_tokens.size()) < l_skip ||
            static_cast<int>(skip_oracle_tokens.size()) < l_skip ||
            m_unc < 0 ||
            static_cast<int>(unc_draft_tokens.size()) < m_unc ||
            static_cast<int>(unc_oracle_tokens.size()) < m_unc) {
            out.all_ok = false;
            return out;
        }

        ++tel_.sync_rounds;
        tel_.skipped_tokens += static_cast<uint64_t>(l_skip);

        for (int i = 0; i < l_skip; ++i) {
            const int32_t got = skipped_tokens[static_cast<size_t>(i)];
            const int32_t oracle = skip_oracle_tokens[static_cast<size_t>(i)];
            if (got != oracle) {
                out.all_ok = false;
                out.first_mismatch_idx = i;
                out.verified_ok_count = i;
                out.accepted_total = i;
                out.rollback_to_pos = base_pos + i;
                out.oracle_token = oracle;
                rollback_fn(out.rollback_to_pos);
                out.rollback_invoked = true;
                tel_.verified_ok += static_cast<uint64_t>(i);
                ++tel_.rollbacks;
                return out;
            }
        }

        out.verified_ok_count = l_skip;
        tel_.verified_ok += static_cast<uint64_t>(l_skip);

        int acc_unc = 0;
        for (int j = 0; j < m_unc; ++j) {
            const int32_t got = unc_draft_tokens[static_cast<size_t>(j)];
            const int32_t oracle = unc_oracle_tokens[static_cast<size_t>(j)];
            if (got != oracle) {
                out.all_ok = false;
                out.first_mismatch_idx = l_skip + j;
                out.accepted_total = l_skip + j;
                out.rollback_to_pos = base_pos + l_skip + j;
                out.oracle_token = oracle;
                rollback_fn(out.rollback_to_pos);
                out.rollback_invoked = true;
                ++tel_.rollbacks;
                return out;
            }
            ++acc_unc;
        }
        out.all_ok = true;
        out.accepted_total = l_skip + acc_unc;
        out.oracle_token = -1;
        return out;
    }

    // Audits a completed piggybacked coupled-DICE (T > 0) verify batch.
    // `row_prob_fn(row_idx)` returns std::span<const double> exact 95B probability vector for
    // row `row_idx` in [0, l_skip + m_unc). On ANY mismatch, invokes `rollback_fn(base_pos + i)`
    // and returns the exact residual-sampled oracle token -> TVD = 0.000000 identically.
    template <typename RowProbFn, typename RollbackFn>
    [[nodiscard]] Bp1sAuditOutcome audit_coupled_dice(
        int base_pos,
        int l_skip,
        std::span<const int32_t> skipped_tokens,
        int m_unc,
        std::span<const int32_t> unc_draft_tokens,
        std::span<const uint64_t> row_seeds,
        RowProbFn&& row_prob_fn,
        RollbackFn&& rollback_fn) noexcept {
        Bp1sAuditOutcome out{};
        const int total_rows = l_skip + m_unc;
        if (l_skip <= 0 || m_unc < 0 ||
            static_cast<int>(skipped_tokens.size()) < l_skip ||
            static_cast<int>(unc_draft_tokens.size()) < m_unc ||
            static_cast<int>(row_seeds.size()) < total_rows) {
            out.all_ok = false;
            return out;
        }

        ++tel_.sync_rounds;
        tel_.skipped_tokens += static_cast<uint64_t>(l_skip);

        for (int i = 0; i < l_skip; ++i) {
            int32_t oracle_tok = -1;
            const bool ok = verify_coupled_dice_step(
                skipped_tokens[static_cast<size_t>(i)],
                row_prob_fn(i),
                row_seeds[static_cast<size_t>(i)],
                oracle_tok);
            if (!ok) {
                out.all_ok = false;
                out.first_mismatch_idx = i;
                out.verified_ok_count = i;
                out.accepted_total = i;
                out.rollback_to_pos = base_pos + i;
                out.oracle_token = oracle_tok;
                rollback_fn(out.rollback_to_pos);
                out.rollback_invoked = true;
                tel_.verified_ok += static_cast<uint64_t>(i);
                ++tel_.rollbacks;
                return out;
            }
        }

        out.verified_ok_count = l_skip;
        tel_.verified_ok += static_cast<uint64_t>(l_skip);

        for (int j = 0; j < m_unc; ++j) {
            const int row = l_skip + j;
            int32_t oracle_tok = -1;
            const bool ok = verify_coupled_dice_step(
                unc_draft_tokens[static_cast<size_t>(j)],
                row_prob_fn(row),
                row_seeds[static_cast<size_t>(row)],
                oracle_tok);
            if (!ok) {
                out.all_ok = false;
                out.first_mismatch_idx = row;
                out.accepted_total = row;
                out.rollback_to_pos = base_pos + row;
                out.oracle_token = oracle_tok;
                rollback_fn(out.rollback_to_pos);
                out.rollback_invoked = true;
                ++tel_.rollbacks;
                return out;
            }
        }
        out.all_ok = true;
        out.accepted_total = total_rows;
        out.oracle_token = -1;
        return out;
    }

    // Records telemetry from an engine verify_draft_tokens() call that already performed
    // internal exact KV/GDP3 rollback to (base_pos + n_accepted).
    constexpr Bp1sAuditOutcome record_engine_verify_outcome(
        int base_pos,
        int l_skip,
        int n_accepted,
        int32_t bonus_or_oracle_tok) noexcept {
        Bp1sAuditOutcome out{};
        if (l_skip <= 0) {
            out.all_ok = false;
            return out;
        }
        const int clamped_acc = std::max(0, n_accepted);
        ++tel_.sync_rounds;
        tel_.skipped_tokens += static_cast<uint64_t>(l_skip);
        if (clamped_acc < l_skip) {
            out.all_ok = false;
            out.first_mismatch_idx = clamped_acc;
            out.verified_ok_count = clamped_acc;
            out.accepted_total = clamped_acc;
            out.rollback_to_pos = base_pos + clamped_acc;
            out.oracle_token = bonus_or_oracle_tok;
            tel_.verified_ok += static_cast<uint64_t>(clamped_acc);
            ++tel_.rollbacks;
        } else {
            out.all_ok = true;
            out.verified_ok_count = l_skip;
            out.accepted_total = clamped_acc;
            out.oracle_token = bonus_or_oracle_tok;
            tel_.verified_ok += static_cast<uint64_t>(l_skip);
        }
        return out;
    }

    // Wave-108 D: Real piggybacked M<=16 speculative skip planner (TVD = 0.000000).
    // Collects contiguous BP-3-safe prefix from grammar/SpecSplice/SAM/CLM candidate chain
    // up to N_skip in [min_skip, min(max_verify_m_cap() - 1, 12)], leaving headroom inside
    // max_verify_m_cap() <= 16 for trailing M_unc MTP drafts.
    [[nodiscard]] constexpr Bp1sRealExecPlan plan_real_exec_skip(
        const Bp1sRealExecBounds& bounds,
        Bp1sSkipSource source,
        bool in_think_now,
        std::span<const int32_t> cand_ids,
        std::span<const std::string_view> cand_bytes,
        std::span<const bool> cand_copied_flags,
        std::string_view lookahead_after_span,
        nefon::bp3::TekkenGuard* guard) noexcept {
        Bp1sRealExecPlan plan{};
        plan.source = source;
        if (!cfg_.enabled || !cfg_.real_exec_enabled || !bounds.deltalog_or_rollback_ok) {
            plan.reason = Bp1sRejectReason::Disabled;
            return plan;
        }
        if (in_think() || in_think_now) {
            plan.reason = Bp1sRejectReason::InThinkHardKill;
            return plan;
        }
        if (source == Bp1sSkipSource::None) {
            plan.reason = Bp1sRejectReason::NotStructuredPostThink;
            return plan;
        }
        const int n_cand = static_cast<int>(cand_ids.size());
        if (n_cand != static_cast<int>(cand_bytes.size()) ||
            n_cand != static_cast<int>(cand_copied_flags.size())) {
            plan.reason = Bp1sRejectReason::MismatchedLengths;
            return plan;
        }
        const int max_k = bounds.max_draft_k_cap();
        const int eff_min = std::max({kMinSkipFloor, cfg_.min_skip, bounds.min_skip});
        if (max_k < eff_min || n_cand < eff_min) {
            plan.reason = Bp1sRejectReason::SpanTooShort;
            return plan;
        }
        if (guard == nullptr || guard->status() != nefon::bp3::LutStatus::Ok) {
            plan.reason = Bp1sRejectReason::LutMissingOrInvalid;
            return plan;
        }
        const int max_skip_cap = std::clamp(bounds.max_skip_cap, kMinSkipFloor, kRealExecDefaultMaxSkip);
        const int max_l_skip = std::min({max_skip_cap, kRealExecDefaultMaxSkip, max_k});
        if (max_l_skip < eff_min) {
            plan.reason = Bp1sRejectReason::SpanTooShort;
            return plan;
        }
        const int eval_cap = std::min(n_cand, max_l_skip);
        if (n_cand > max_l_skip) {
            plan.clamped_by_cap = true;
        }
        guard->reset();
        int safe_prefix = 0;
        for (int i = 0; i < eval_cap; ++i) {
            const std::string_view next_b =
                (i + 1 < n_cand) ? cand_bytes[static_cast<size_t>(i + 1)] : lookahead_after_span;
            const auto dec = guard->evaluate_token(
                cand_ids[static_cast<size_t>(i)],
                cand_bytes[static_cast<size_t>(i)],
                next_b,
                cand_copied_flags[static_cast<size_t>(i)]);
            if (!dec.allow_skip) {
                ++plan.bp3_vetoes;
                ++tel_.bp3_bpe_vetoes;
                break;
            }
            plan.draft_tokens[static_cast<size_t>(safe_prefix)] = cand_ids[static_cast<size_t>(i)];
            ++safe_prefix;
        }
        if (!skip_len_allowed(safe_prefix, eff_min)) {
            plan.reason = (plan.bp3_vetoes > 0u)
                ? Bp1sRejectReason::Bp3BpeVeto
                : Bp1sRejectReason::SpanTooShort;
            return plan;
        }
        plan.active = true;
        plan.reason = Bp1sRejectReason::Ok;
        plan.l_skip = safe_prefix;
        plan.m_unc = 0;
        plan.total_k = safe_prefix;
        plan.total_m = 1 + safe_prefix;
        return plan;
    }

    // Appends trailing uncertain MTP draft tokens strictly within max_verify_m_cap() <= 16.
    constexpr int append_real_exec_tail(
        Bp1sRealExecPlan& plan,
        const Bp1sRealExecBounds& bounds,
        std::span<const int32_t> tail_tokens) const noexcept {
        if (!plan.active || plan.l_skip <= 0) return 0;
        const int max_k = bounds.max_draft_k_cap();
        const int room = std::max(0, max_k - plan.l_skip);
        const int unc_cap = std::min({std::max(0, bounds.max_m_unc), room, static_cast<int>(tail_tokens.size())});
        if (static_cast<int>(tail_tokens.size()) > unc_cap && room < bounds.max_m_unc) {
            plan.clamped_by_cap = true;
        }
        for (int j = 0; j < unc_cap; ++j) {
            plan.draft_tokens[static_cast<size_t>(plan.l_skip + j)] = tail_tokens[static_cast<size_t>(j)];
        }
        plan.m_unc = unc_cap;
        plan.total_k = plan.l_skip + unc_cap;
        plan.total_m = 1 + plan.total_k;
        return unc_cap;
    }

    // Executes one piggybacked TVD=0 verify round against an engine callback (exact rollback on mismatch).
    // `verify_fn(pending_tok, draft_span)` must return `{n_accepted, oracle_or_bonus_tok}` after
    // verifying EVERY row in `draft_span` against exact target logits and rolling back to
    // `base_pos + 1 + n_accepted` on any mismatch.
    template <typename VerifyFn>
    [[nodiscard]] Bp1sAuditOutcome execute_real_exec_round(
        int base_pos,
        int32_t pending_tok,
        const Bp1sRealExecPlan& plan,
        VerifyFn&& verify_fn) noexcept {
        if (!plan.active || plan.total_k <= 0 || plan.l_skip <= 0 || plan.total_m != 1 + plan.total_k ||
            plan.total_m > kMaxSyncRows) {
            return Bp1sAuditOutcome{.all_ok = false};
        }
        const auto [raw_acc, oracle_tok] = verify_fn(
            pending_tok,
            std::span<const int32_t>(plan.draft_tokens.data(), static_cast<size_t>(plan.total_k)));
        const int n_acc = std::clamp(static_cast<int>(raw_acc), 0, plan.total_k);
        auto out = record_engine_verify_outcome(base_pos, plan.l_skip, n_acc, oracle_tok);
        if (n_acc < plan.total_k) {
            out.rollback_invoked = true;
            if (n_acc >= plan.l_skip) {
                out.all_ok = false;
                out.first_mismatch_idx = n_acc;
                out.rollback_to_pos = base_pos + n_acc;
                ++tel_.rollbacks;
            }
        }
        return out;
    }

private:
    Bp1sConfig cfg_{};
    Bp1sTelemetry tel_{};
    int think_depth_ = 0;
};

}  // namespace hf::nemochonk::bp1s
