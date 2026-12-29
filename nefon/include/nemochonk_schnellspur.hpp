#pragma once

// Wave-70 Track A: Schnellspur (Opus #20) — Lossless Long-Copy Burst Controller & Verifier.
//
// Pure C++20, zero CUDA/HIP headers, pure LF.
// Implements the exact state machine and decision math proved in SchnellspurBeweise.lean
// (Lean 4.37.1, 7/7 theorems, standard axioms only):
//   1. round_is_greedy       : burst verify emits exact greedy AR tokens [d_0..d_{a-1}, t_a].
//   2. round_progress        : every round emits >= 1 token (1 <= a + 1 <= K + 1).
//   3. replay_exact          : restoring pre_burst_state and replaying [p, d_0..d_{a-1}] yields
//                              the exact state of token-by-token AR; 2 snapshots suffice (~60-75 MiB).
//   4. full_match_commits    : when a == K, burst-end state is already exact (0 replay tokens).
//   5. doubling_waste        : doubling K (16 -> 32 -> 64) bounds the failing burst to
//                              already_copied + k_init.
//   6. doubling_rounds       : r full doubling rounds cover k_init * (2^r - 1) tokens.
//   7. turn_speculation_exact: speculative tool-turn state commits iff guess == real exactly.
//
// Note: Lean proofs cover exact deterministic transitions; floating-point batch-width
// rounding differences between decode (M=1..8) and prefill (M=17..65) must still be gated
// on silicon parity (default NEFON_SCHNELLSPUR=0 opt-in).

#include "env_compat.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace hf {
namespace nemochonk {
namespace schnellspur {

inline constexpr int kMinBurstK = 16;
inline constexpr int kMidBurstK = 32;
inline constexpr int kMaxBurstK = 64;
inline constexpr int kDefaultMinMatchLen = 32;
inline constexpr std::array<int, 3> kBurstKCandidates = {kMinBurstK, kMidBurstK, kMaxBurstK};

// Default Opus #20 midpoint latencies (ms): T(16)=27, T(32)=41, T(64)=57 (GO threshold: T(64) <= 85 ms).
inline constexpr double kDefaultBurstMs16 = 27.0;
inline constexpr double kDefaultBurstMs32 = 41.0;
inline constexpr double kDefaultBurstMs64 = 57.0;
// Opus #20 baseline: 16 rounds of K<=6 at 11.6 ms = 185.6 ms (~64 tokens, ~345 tok/s).
inline constexpr double kDefaultBaselineMsPerTok = 185.6 / 64.0;
inline constexpr double kDefaultBaselineTokPerMs = 64.0 / 185.6;

enum class CommitStateSource : uint8_t {
    BurstEndState = 0,   // Theorem 4: full match (a == K), zero replay needed.
    PreBurstReplay = 1,  // Theorem 3: restore pre_burst_state and replay prefix.
};

enum class SkipReason : uint8_t {
    None = 0,
    Disabled,
    NonGreedyUnsupported,
    GrammarActive,
    PenaltiesActive,
    LogitBiasActive,
    ForceToolActive,
    V4Guard,
    Cooldown,
    MatchTooShort,
    DraftTooShort,
    InsufficientHeadroom,
    BelowBreakEven,
};

inline constexpr const char* skip_reason_name(SkipReason r) noexcept {
    switch (r) {
        case SkipReason::None:                 return "none";
        case SkipReason::Disabled:             return "disabled";
        case SkipReason::NonGreedyUnsupported: return "non_greedy_unsupported";
        case SkipReason::GrammarActive:        return "grammar_active";
        case SkipReason::PenaltiesActive:      return "penalties_active";
        case SkipReason::LogitBiasActive:      return "logit_bias_active";
        case SkipReason::ForceToolActive:      return "force_tool_active";
        case SkipReason::V4Guard:              return "v4_guard";
        case SkipReason::Cooldown:             return "cooldown";
        case SkipReason::MatchTooShort:        return "match_too_short";
        case SkipReason::DraftTooShort:        return "draft_too_short";
        case SkipReason::InsufficientHeadroom: return "insufficient_headroom";
        case SkipReason::BelowBreakEven:       return "below_break_even";
        default:                               return "unknown";
    }
}

// ============================================================================
// Pure Lean-4-proved Schnellspur math (SchnellspurBeweise.lean, 7/7 theorems)
// ============================================================================

struct GreedyVerifyOutcome {
    int accepted_len = 0;         // a in [0..draft_k]
    int32_t bonus_token = 0;      // target_argmax[a]
    int emitted_len = 1;          // a + 1 (Theorem 2: >= 1)
    bool full_match = false;      // a == draft_k (Theorem 4)
    bool needs_replay = true;     // a < draft_k (Theorem 3)
};

// Theorems 1 & 2: Exact greedy verification over draft[0..draft_k-1] and
// target_argmax[0..draft_k] (length draft_k + 1, produced by forwarding [pending, draft...]).
template <typename DraftInt, typename ArgmaxInt>
inline GreedyVerifyOutcome verify_burst_greedy(
    const DraftInt* draft,
    int draft_k,
    const ArgmaxInt* target_argmax) noexcept
{
    GreedyVerifyOutcome out{};
    if (draft_k <= 0 || !target_argmax) {
        out.bonus_token = target_argmax ? static_cast<int32_t>(target_argmax[0]) : 0;
        out.full_match = (draft_k == 0);
        out.needs_replay = (draft_k < 0);
        return out;
    }
    int a = 0;
    while (a < draft_k && draft &&
           static_cast<int64_t>(target_argmax[a]) == static_cast<int64_t>(draft[a])) {
        ++a;
    }
    out.accepted_len = a;
    out.bonus_token = static_cast<int32_t>(target_argmax[a]);
    out.emitted_len = a + 1;
    out.full_match = (a == draft_k);
    out.needs_replay = (a < draft_k);
    return out;
}

// Optional exact lossless speculative sampling verification (Leviathan/Chen rule).
// For row i in [0..draft_k-1]:
//   - accept d_i if u_i <= min(1, p_target(d_i) / p_draft(d_i))
//   - on first rejection at i=a, caller resamples bonus token from norm(max(0, p_target - p_draft)).
// When p_draft is one-hot on draft[i] and p_target is one-hot on target_argmax[i], this reduces
// identically to verify_burst_greedy().
struct SampledVerifyOutcome {
    int accepted_len = 0;
    int32_t bonus_token = 0;
    int emitted_len = 1;
    bool full_match = false;
    bool needs_replay = true;
};

inline SampledVerifyOutcome verify_burst_sampled(
    const int64_t* draft,
    int draft_k,
    const double* target_prob_of_draft,   // [draft_k], p_target(draft[i])
    const double* draft_prob_of_draft,    // [draft_k], p_draft(draft[i]) > 0
    const double* uniform_u,              // [draft_k], u_i in [0, 1)
    int32_t (*resample_bonus)(int row_idx, void* ctx),
    void* ctx) noexcept
{
    SampledVerifyOutcome out{};
    if (draft_k <= 0) {
        out.bonus_token = resample_bonus ? resample_bonus(0, ctx) : 0;
        out.full_match = true;
        out.needs_replay = false;
        return out;
    }
    int a = 0;
    while (a < draft_k && draft && target_prob_of_draft && draft_prob_of_draft && uniform_u) {
        const double pd = draft_prob_of_draft[a];
        const double pt = target_prob_of_draft[a];
        if (pd <= 0.0 || !std::isfinite(pd) || !std::isfinite(pt) || pt <= 0.0) break;
        const double accept_p = std::min(1.0, pt / pd);
        if (uniform_u[a] <= accept_p) {
            ++a;
        } else {
            break;
        }
    }
    out.accepted_len = a;
    out.bonus_token = resample_bonus ? resample_bonus(a, ctx) : 0;
    out.emitted_len = a + 1;
    out.full_match = (a == draft_k);
    out.needs_replay = (a < draft_k);
    return out;
}

// Compute the exact residual bonus distribution norm(max(0, p_target - p_draft)).
// Returns false if degenerate (caller should fall back to normalized p_target).
inline bool compute_speculative_residual(
    const double* p_target,
    const double* p_draft,
    size_t vocab_size,
    std::vector<double>& out_residual)
{
    out_residual.assign(vocab_size, 0.0);
    double sum = 0.0;
    for (size_t i = 0; i < vocab_size; ++i) {
        const double d = std::max(0.0, p_target[i] - p_draft[i]);
        out_residual[i] = d;
        sum += d;
    }
    if (!(sum > 0.0) || !std::isfinite(sum)) return false;
    const double inv = 1.0 / sum;
    for (double& v : out_residual) v *= inv;
    return true;
}

// Theorems 3 & 4: Commit / Replay plan for a burst of `draft_k` draft tokens (+1 pending token).
//   - If `accepted_len == draft_k` and `keep_accepted == draft_k` (no truncation):
//       BurstEndState is already exact at pos + draft_k + 1; replay_tokens == 0.
//   - Otherwise:
//       Restore pre_burst_state (pos) and replay [pending_token, draft[0..keep_accepted-1]]
//       unless `reeval_last_emitted` is true (e.g. mid-burst stop/budget/grammar transition where
//       the last emitted token draft[keep_accepted-1] stays pending for M=1 re-evaluation).
struct CommitReplayPlan {
    CommitStateSource state_source = CommitStateSource::PreBurstReplay;
    bool needs_replay = true;
    int replay_tokens = 0;   // Number of tokens to feed from pre_burst_state (includes pending token).
    int next_pos_delta = 0;  // Engine cursor advance from pre-burst `pos`.
};

inline CommitReplayPlan plan_commit_replay(
    int draft_k,
    int accepted_len,
    int keep_accepted,
    bool reeval_last_emitted = false) noexcept
{
    const int k = std::max(0, draft_k);
    const int a = std::clamp(accepted_len, 0, k);
    const int keep = std::clamp(keep_accepted, 0, a);

    CommitReplayPlan p{};
    if (!reeval_last_emitted && a == k && keep == k) {
        // Theorem 4: full_match_commits — burst-end state is exact, 0 replay!
        p.state_source = CommitStateSource::BurstEndState;
        p.needs_replay = false;
        p.replay_tokens = 0;
        p.next_pos_delta = k + 1;
        return p;
    }
    // Theorem 3: replay_exact — restore pre_burst_state and replay prefix.
    const int feed_len = reeval_last_emitted ? keep : (keep + 1);
    p.state_source = CommitStateSource::PreBurstReplay;
    p.needs_replay = true;
    p.replay_tokens = std::max(0, feed_len);
    p.next_pos_delta = p.replay_tokens;
    return p;
}

// Theorem 5 & 6: covered(k, r) = k * (2^r - 1).
inline uint64_t covered_tokens(int k_init, int full_rounds) noexcept {
    if (k_init <= 0 || full_rounds <= 0) return 0ULL;
    const uint64_t k = static_cast<uint64_t>(k_init);
    if (full_rounds >= 63) return std::numeric_limits<uint64_t>::max();
    const uint64_t pow2 = 1ULL << static_cast<unsigned>(full_rounds);
    const uint64_t mult = pow2 - 1ULL;
    if (k > std::numeric_limits<uint64_t>::max() / mult) {
        return std::numeric_limits<uint64_t>::max();
    }
    return k * mult;
}

// Theorem 5: doubling_waste — returns the next burst length k_init * 2^full_rounds,
// guaranteed <= covered_tokens(k_init, full_rounds) + k_init.
inline uint64_t doubling_draft_len(int k_init, int full_rounds) noexcept {
    if (k_init <= 0) return 0ULL;
    const int r = std::max(0, full_rounds);
    if (r >= 62) return std::numeric_limits<uint64_t>::max();
    const uint64_t k = static_cast<uint64_t>(k_init);
    const uint64_t mult = 1ULL << static_cast<unsigned>(r);
    if (k > std::numeric_limits<uint64_t>::max() / mult) {
        return std::numeric_limits<uint64_t>::max();
    }
    return k * mult;
}

// Theorem 6: minimum number of full doubling rounds `r` such that copy_len <= covered(k_init, r).
inline int doubling_rounds_needed(int k_init, uint64_t copy_len) noexcept {
    if (copy_len == 0ULL) return 0;
    if (k_init <= 0) return 63;
    int r = 0;
    while (r < 63 && covered_tokens(k_init, r) < copy_len) {
        ++r;
    }
    return r;
}

// Theorem 7: turn_speculation_exact — prepared state is safe to commit iff guess == real identically.
inline bool can_commit_turn_speculation(
    const int64_t* guess_tokens, size_t guess_len,
    const int64_t* real_tokens, size_t real_len) noexcept
{
    if (guess_len != real_len) return false;
    if (guess_len == 0) return true;
    if (!guess_tokens || !real_tokens) return false;
    return std::equal(guess_tokens, guess_tokens + guess_len, real_tokens);
}

// ============================================================================
// 2-Snapshot Memory Contract (~60-75 MiB instead of ~1.9-2.4 GiB for K=64)
// ============================================================================

struct SnapshotBytesPlan {
    size_t per_snapshot_bytes = 0;
    size_t total_two_snapshot_bytes = 0;
    size_t naive_ring_bytes = 0;
};

inline SnapshotBytesPlan estimate_snapshot_bytes(
    size_t gdp_state_bytes,
    size_t gdp_conv_bytes,
    size_t v4_extra_bytes,
    size_t trunk_hidden_bytes = 0,
    int max_burst_k = kMaxBurstK) noexcept
{
    const size_t one = gdp_state_bytes + gdp_conv_bytes + v4_extra_bytes + trunk_hidden_bytes;
    SnapshotBytesPlan plan{};
    plan.per_snapshot_bytes = one;
    plan.total_two_snapshot_bytes = one * 2ULL;
    plan.naive_ring_bytes = one * static_cast<size_t>(std::max(1, max_burst_k + 1));
    return plan;
}

// Generic 2-snapshot container modeling (pre_burst_state, committed_state).
template <typename State>
struct StateSnapshotPair {
    State pre_burst_state{};
    State committed_state{};
    bool pre_burst_valid = false;
    bool committed_valid = false;

    void capture_pre_burst(const State& live) {
        pre_burst_state = live;
        pre_burst_valid = true;
        committed_valid = false;
    }

    void commit_burst_end(const State& burst_end_live) {
        committed_state = burst_end_live;
        committed_valid = true;
    }

    bool restore_pre_burst(State& live) const {
        if (!pre_burst_valid) return false;
        live = pre_burst_state;
        return true;
    }

    void commit_replayed(const State& replayed_live) {
        committed_state = replayed_live;
        committed_valid = true;
    }

    void clear() noexcept {
        pre_burst_valid = false;
        committed_valid = false;
    }
};

// ============================================================================
// V4 effort guard + Opus #20 empirical survival curve
// ============================================================================

// V4 Nested-Exact guard: allow Schnellspur when V4 is off, effort is "none",
// or zero V4 rows are active.
inline bool v4_effort_allowed(
    bool v4_enabled,
    std::string_view effort,
    int active_v4_rows,
    bool allow_only_when_inactive = true) noexcept
{
    if (!v4_enabled || !allow_only_when_inactive) return true;
    if (effort == "none") return true;
    return active_v4_rows <= 0;
}

// Empirical 8-token hit probability from Opus #20 (hebel_bericht.md §1.3, Suchen/Ersetzen):
//   match 4 -> 14%, 6-7 -> 16%, 8-11 -> 23%, 16-31 -> 44%, >= 32 -> 81%.
// Converts to per-token conditional survival probability q = p_8^(1/8).
inline double prior_token_survival_for_match_len(int matched_len) noexcept {
    double p8 = 0.05;
    if (matched_len >= 32)      p8 = 0.81;
    else if (matched_len >= 16) p8 = 0.44;
    else if (matched_len >= 8)  p8 = 0.23;
    else if (matched_len >= 6)  p8 = 0.16;
    else if (matched_len >= 4)  p8 = 0.14;
    return std::pow(p8, 1.0 / 8.0);
}

// Closed-form expected emitted tokens E[L(K)] = 1 + sum_{j=1..K} q^j (includes bonus token).
inline double expected_burst_emitted_tokens(int burst_k, double q) noexcept {
    if (burst_k <= 0) return 1.0;
    const double qc = std::clamp(q, 0.0, 1.0);
    if (qc >= 1.0 - 1e-9) return static_cast<double>(burst_k + 1);
    return (1.0 - std::pow(qc, static_cast<double>(burst_k + 1))) / (1.0 - qc);
}

// Expected replay length E[a + 1 | a < K] given per-token survival q.
inline double expected_replay_len_given_miss(int burst_k, double q) noexcept {
    if (burst_k <= 0) return 1.0;
    const double qc = std::clamp(q, 0.0, 1.0 - 1e-9);
    const double p_full = std::pow(qc, static_cast<double>(burst_k));
    const double p_miss = 1.0 - p_full;
    if (p_miss <= 1e-9) return 1.0;
    double weighted = 0.0;
    double cur = 1.0;
    for (int a = 0; a < burst_k; ++a) {
        const double pa = cur * (1.0 - qc);
        weighted += pa * static_cast<double>(a + 1);
        cur *= qc;
    }
    return std::clamp(weighted / p_miss, 1.0, static_cast<double>(burst_k));
}

// ============================================================================
// Engine Burst Output Contract (shared by nemochonk_http_server.cpp & Engine)
// ============================================================================

struct EngineBurstOut {
    int draft_k = 0;
    int accepted_len = 0;        // a in [0..draft_k]
    int32_t bonus_token = 0;     // argmax[a]
    bool replayed = false;       // true iff a < draft_k required pre_burst replay
    double burst_ms = 0.0;       // wall ms for M = draft_k + 1 burst pass
    double replay_ms = 0.0;      // wall ms for replay pass (0.0 when full match)
};

// ============================================================================
// Dynamic Schnellspur Controller (K in {16, 32, 64})
// ============================================================================

struct Config {
    bool enabled = false;                   // NEFON_SCHNELLSPUR (default 0 until silicon parity)
    int min_match_len = kDefaultMinMatchLen;
    int min_burst_k = kMinBurstK;
    int max_burst_k = kMaxBurstK;
    int miss_cooldown_steps = 4;
    int max_cooldown_steps = 16;
    double min_accept_ratio_to_continue = 0.50;
    double accept_ema_alpha = 0.25;
    double timing_ema_alpha = 0.20;
    double baseline_tok_per_ms = kDefaultBaselineTokPerMs;
    double burst_ms_16 = kDefaultBurstMs16;
    double burst_ms_32 = kDefaultBurstMs32;
    double burst_ms_64 = kDefaultBurstMs64;
    double replay_base_ms = 3.8;            // D2D restore + fixed launch overhead
    double replay_scale_ms = 5.1;           // Opus #20 T(L) ≈ 3.6 + 5.1 * L^0.545
    double replay_exponent = 0.545;
    bool allow_v4_only_when_inactive = true;
    bool allow_v4_two_stage = false;        // NEFON_SCHNELLSPUR_V4_ROUTE_A (default 0 for clean A/B)
    bool allow_sampled_verify = false;      // Greedy temp==0 first
};

inline bool parse_env_bool_default_false(const char* s) noexcept {
    if (!s || !s[0]) return false;
    return std::strcmp(s, "1") == 0 ||
           std::strcmp(s, "true") == 0 ||
           std::strcmp(s, "TRUE") == 0 ||
           std::strcmp(s, "on") == 0 ||
           std::strcmp(s, "ON") == 0 ||
           std::strcmp(s, "yes") == 0;
}

inline Config config_from_env() noexcept {
    Config cfg{};
    cfg.enabled = parse_env_bool_default_false(hf::env::get("NEFON_SCHNELLSPUR"));
    cfg.allow_v4_two_stage = parse_env_bool_default_false(hf::env::get("NEFON_SCHNELLSPUR_V4_ROUTE_A"));
    if (const char* mm = hf::env::get("NEFON_SCHNELLSPUR_MIN_MATCH"); mm && mm[0]) {
        cfg.min_match_len = std::clamp(std::atoi(mm), 4, 256);
    }
    if (const char* mk = hf::env::get("NEFON_SCHNELLSPUR_MAX_K"); mk && mk[0]) {
        const int v = std::atoi(mk);
        if (v >= kMaxBurstK)      cfg.max_burst_k = kMaxBurstK;
        else if (v >= kMidBurstK) cfg.max_burst_k = kMidBurstK;
        else                      cfg.max_burst_k = kMinBurstK;
    }
    return cfg;
}

// Lossless Route A chunk size for verifying draft_ids[off..burst_k-1] via M <= 7 V4 decode graphs.
inline int v4_two_stage_next_step_k(int off, int burst_k, int max_verify_k) noexcept {
    if (off < 0 || off >= burst_k || max_verify_k <= 0) return 0;
    const int rem = burst_k - off;
    const int cap = std::min(max_verify_k, 6);
    return (rem < cap) ? rem : cap;
}

struct GateInput {
    int matched_len = 0;            // Raw match length from PromptSuffixIndex (up to 32+)
    int available_draft_len = 0;    // Draft tokens available after phase-barrier trimming
    int headroom = 0;               // Max draft tokens allowed by ctx / max_new / think_budget (-1 for bonus)
    bool is_sticky_source = false;  // Came from PromptSuffixIndex::query_source continuity
    float temperature = 0.0f;
    bool has_grammar = false;
    bool has_penalties = false;
    bool has_logit_bias = false;
    bool force_tool_active = false;
    bool v4_enabled = false;
    std::string_view effort = "none";
    int active_v4_rows = 0;
    double baseline_tok_per_ms = 0.0; // <= 0 uses cfg.baseline_tok_per_ms
};

struct Decision {
    bool trigger = false;
    bool two_stage_v4 = false;      // Route A: verify draft tokens via M<=7 V4 decode graphs (100% exact)
    int burst_k = 0;                // 0, 16, 32, or 64
    double expected_tokens = 0.0;
    double expected_tok_per_ms = 0.0;
    double est_burst_ms = 0.0;
    SkipReason reason = SkipReason::None;
};

struct Stats {
    uint64_t bursts_attempted = 0;
    uint64_t bursts_accepted_tokens = 0;
    uint64_t bursts_emitted_tokens = 0;
    uint64_t bursts_drafted_tokens = 0;
    uint64_t bursts_aborted = 0;
    uint64_t bursts_full_match = 0;
    uint64_t bursts_partial_match = 0;
    uint64_t bursts_zero_match = 0;
    uint64_t bursts_replayed = 0;
    uint64_t bursts_skipped_cooldown = 0;
    uint64_t bursts_skipped_v4 = 0;
    uint64_t bursts_skipped_gate = 0;
    double total_burst_ms = 0.0;
    double total_replay_ms = 0.0;

    double avg_burst_accept_len() const noexcept {
        return (bursts_attempted > 0)
            ? (static_cast<double>(bursts_accepted_tokens) / static_cast<double>(bursts_attempted))
            : 0.0;
    }

    double accept_rate() const noexcept {
        return (bursts_drafted_tokens > 0)
            ? (static_cast<double>(bursts_accepted_tokens) / static_cast<double>(bursts_drafted_tokens))
            : 0.0;
    }

    double effective_tok_per_ms() const noexcept {
        const double ms = total_burst_ms + total_replay_ms;
        return (ms > 0.0) ? (static_cast<double>(bursts_emitted_tokens) / ms) : 0.0;
    }
};

class SchnellspurController {
public:
    explicit SchnellspurController(Config cfg = config_from_env()) noexcept : cfg_(cfg) {
        init_costs();
    }

    void reset_session() noexcept {
        cooldown_remaining_ = 0;
        consecutive_full_matches_ = 0;
        consecutive_misses_ = 0;
        // Keep learned hardware burst timings & stats across session resets only if caller doesn't call reset_all().
    }

    void reset_all() noexcept {
        reset_session();
        stats_ = Stats{};
        ema_accept_ratio_ = 0.0;
        has_ema_ = false;
        init_costs();
    }

    const Config& config() const noexcept { return cfg_; }
    void set_config(const Config& cfg) noexcept {
        cfg_ = cfg;
        init_costs();
    }
    bool enabled() const noexcept { return cfg_.enabled; }
    const Stats& stats() const noexcept { return stats_; }
    int cooldown_remaining() const noexcept { return cooldown_remaining_; }
    int consecutive_full_matches() const noexcept { return consecutive_full_matches_; }
    double ema_accept_ratio() const noexcept { return has_ema_ ? ema_accept_ratio_ : 0.0; }

    double estimate_burst_ms(int burst_k) const noexcept {
        return burst_ms_[idx_for_k(burst_k)];
    }

    double estimate_replay_ms(double replay_len) const noexcept {
        const double l = std::max(1.0, replay_len);
        return cfg_.replay_base_ms + cfg_.replay_scale_ms * std::pow(l, cfg_.replay_exponent);
    }

    // Current Lean-4 doubling ceiling: 16 -> 32 -> 64 (bounded by cfg_.max_burst_k).
    int current_doubling_cap() const noexcept {
        const uint64_t dk = doubling_draft_len(cfg_.min_burst_k, std::min(consecutive_full_matches_, 8));
        const uint64_t cap = static_cast<uint64_t>(std::max(cfg_.min_burst_k, cfg_.max_burst_k));
        return static_cast<int>(std::min(dk, cap));
    }

    Decision evaluate(const GateInput& in) noexcept {
        Decision d{};
        if (!cfg_.enabled) {
            d.reason = SkipReason::Disabled;
            return d;
        }
        if (in.temperature > 0.0f && !cfg_.allow_sampled_verify) {
            ++stats_.bursts_skipped_gate;
            d.reason = SkipReason::NonGreedyUnsupported;
            return d;
        }
        if (in.has_grammar) {
            ++stats_.bursts_skipped_gate;
            d.reason = SkipReason::GrammarActive;
            return d;
        }
        if (in.has_penalties) {
            ++stats_.bursts_skipped_gate;
            d.reason = SkipReason::PenaltiesActive;
            return d;
        }
        if (in.has_logit_bias) {
            ++stats_.bursts_skipped_gate;
            d.reason = SkipReason::LogitBiasActive;
            return d;
        }
        if (in.force_tool_active) {
            ++stats_.bursts_skipped_gate;
            d.reason = SkipReason::ForceToolActive;
            return d;
        }
        const bool v4_active_for_req = in.v4_enabled && in.effort != "none" && in.active_v4_rows > 0;
        bool use_two_stage_v4 = false;
        if (!v4_effort_allowed(in.v4_enabled, in.effort, in.active_v4_rows,
                               cfg_.allow_v4_only_when_inactive)) {
            if (cfg_.allow_v4_two_stage && v4_active_for_req) {
                use_two_stage_v4 = true;
            } else {
                ++stats_.bursts_skipped_v4;
                d.reason = SkipReason::V4Guard;
                return d;
            }
        }
        if (cooldown_remaining_ > 0) {
            ++stats_.bursts_skipped_cooldown;
            d.reason = SkipReason::Cooldown;
            return d;
        }
        if (in.matched_len < cfg_.min_match_len) {
            ++stats_.bursts_skipped_gate;
            d.reason = SkipReason::MatchTooShort;
            return d;
        }
        if (in.available_draft_len < cfg_.min_burst_k) {
            ++stats_.bursts_skipped_gate;
            d.reason = SkipReason::DraftTooShort;
            return d;
        }
        if (in.headroom < cfg_.min_burst_k) {
            ++stats_.bursts_skipped_gate;
            d.reason = SkipReason::InsufficientHeadroom;
            return d;
        }

        const int hard_cap = std::min({cfg_.max_burst_k, in.available_draft_len, in.headroom});
        const int dbl_cap = in.is_sticky_source
            ? current_doubling_cap()
            : ((has_ema_ && ema_accept_ratio_ >= 0.90 && stats_.bursts_attempted >= 2)
                   ? std::max(cfg_.min_burst_k, current_doubling_cap())
                   : cfg_.min_burst_k);
        const int eff_cap = std::min(hard_cap, dbl_cap);

        if (use_two_stage_v4) {
            int chosen_k = 0;
            for (int cand_k : kBurstKCandidates) {
                if (cand_k >= cfg_.min_burst_k && cand_k <= eff_cap) {
                    chosen_k = cand_k;
                }
            }
            if (chosen_k < cfg_.min_burst_k) {
                ++stats_.bursts_skipped_gate;
                d.reason = SkipReason::InsufficientHeadroom;
                return d;
            }
            Decision best{};
            best.trigger = true;
            best.two_stage_v4 = true;
            best.burst_k = chosen_k;
            best.reason = SkipReason::None;
            return best;
        }

        const double base_tpm = (in.baseline_tok_per_ms > 0.0 && std::isfinite(in.baseline_tok_per_ms))
            ? in.baseline_tok_per_ms
            : cfg_.baseline_tok_per_ms;

        // Per-token survival estimate blends Opus #20 empirical prior with observed Schnellspur EMA.
        const double prior_q = prior_token_survival_for_match_len(in.matched_len);
        double q = prior_q;
        if (has_ema_) {
            // Convert acceptance ratio EMA on bursts to a smooth per-token survival estimate.
            const double ema_q = std::clamp(ema_accept_ratio_, 0.50, 0.999);
            const double w = std::min(0.75, 0.25 * static_cast<double>(stats_.bursts_attempted));
            q = (1.0 - w) * prior_q + w * ema_q;
        }
        if (consecutive_full_matches_ >= 1) {
            q = std::max(q, 0.985);
        }

        Decision best{};
        best.reason = SkipReason::BelowBreakEven;
        double best_tpm = base_tpm;

        for (int cand_k : kBurstKCandidates) {
            if (cand_k < cfg_.min_burst_k || cand_k > eff_cap) continue;
            const double exp_tok = expected_burst_emitted_tokens(cand_k, q);
            const double p_full = std::pow(std::clamp(q, 0.0, 1.0), static_cast<double>(cand_k));
            const double p_miss = 1.0 - p_full;
            const double est_b_ms = estimate_burst_ms(cand_k);
            const double est_r_ms = (p_miss > 1e-6)
                ? (p_miss * estimate_replay_ms(expected_replay_len_given_miss(cand_k, q)))
                : 0.0;
            const double est_total_ms = est_b_ms + est_r_ms;
            if (!(est_total_ms > 0.0)) continue;
            const double tpm = exp_tok / est_total_ms;
            if (tpm > best_tpm) {
                best_tpm = tpm;
                best.trigger = true;
                best.burst_k = cand_k;
                best.expected_tokens = exp_tok;
                best.expected_tok_per_ms = tpm;
                best.est_burst_ms = est_b_ms;
                best.reason = SkipReason::None;
            }
        }
        if (!best.trigger) {
            ++stats_.bursts_skipped_gate;
        }
        return best;
    }

    // Call on every non-burst decode step so cooldown expires cleanly.
    void tick_non_burst_step() noexcept {
        if (cooldown_remaining_ > 0) --cooldown_remaining_;
    }

    void record_outcome(
        int draft_k,
        int accepted_len,
        double burst_ms,
        double replay_ms,
        bool truncated_early = false) noexcept
    {
        if (draft_k <= 0) return;
        const int a = std::clamp(accepted_len, 0, draft_k);
        ++stats_.bursts_attempted;
        stats_.bursts_drafted_tokens += static_cast<uint64_t>(draft_k);
        stats_.bursts_accepted_tokens += static_cast<uint64_t>(a);
        stats_.bursts_emitted_tokens += static_cast<uint64_t>(a + 1);
        if (burst_ms > 0.0 && std::isfinite(burst_ms)) {
            stats_.total_burst_ms += burst_ms;
            const size_t idx = idx_for_k(draft_k);
            const double alpha = std::clamp(cfg_.timing_ema_alpha, 0.01, 1.0);
            burst_ms_[idx] = (1.0 - alpha) * burst_ms_[idx] + alpha * burst_ms;
        }
        if (replay_ms > 0.0 && std::isfinite(replay_ms)) {
            stats_.total_replay_ms += replay_ms;
        }

        const double ratio = static_cast<double>(a) / static_cast<double>(draft_k);
        if (!has_ema_) {
            ema_accept_ratio_ = ratio;
            has_ema_ = true;
        } else {
            const double alpha = std::clamp(cfg_.accept_ema_alpha, 0.01, 1.0);
            ema_accept_ratio_ = (1.0 - alpha) * ema_accept_ratio_ + alpha * ratio;
        }

        if (a == draft_k && !truncated_early) {
            ++stats_.bursts_full_match;
            ++consecutive_full_matches_;
            consecutive_misses_ = 0;
            cooldown_remaining_ = 0;
        } else if (a == 0) {
            ++stats_.bursts_zero_match;
            ++stats_.bursts_replayed;
            consecutive_full_matches_ = 0;
            ++consecutive_misses_;
            const int shift = std::min(consecutive_misses_ - 1, 2);
            cooldown_remaining_ = std::min(cfg_.max_cooldown_steps, cfg_.miss_cooldown_steps << shift);
        } else {
            ++stats_.bursts_partial_match;
            if (a < draft_k || truncated_early) ++stats_.bursts_replayed;
            consecutive_full_matches_ = 0;
            if (ratio < cfg_.min_accept_ratio_to_continue * 0.5 || truncated_early) {
                ++consecutive_misses_;
                const int shift = std::min(consecutive_misses_ - 1, 2);
                cooldown_remaining_ = std::min(cfg_.max_cooldown_steps, cfg_.miss_cooldown_steps << shift);
            } else {
                consecutive_misses_ = 0;
                cooldown_remaining_ = 0;
            }
        }
    }

    void record_abort() noexcept {
        ++stats_.bursts_aborted;
        consecutive_full_matches_ = 0;
        ++consecutive_misses_;
        const int shift = std::min(consecutive_misses_ - 1, 2);
        cooldown_remaining_ = std::min(cfg_.max_cooldown_steps, cfg_.miss_cooldown_steps << shift);
    }

private:
    static constexpr size_t idx_for_k(int burst_k) noexcept {
        if (burst_k >= kMaxBurstK) return 2u;
        if (burst_k >= kMidBurstK) return 1u;
        return 0u;
    }

    void init_costs() noexcept {
        burst_ms_[0] = cfg_.burst_ms_16;
        burst_ms_[1] = cfg_.burst_ms_32;
        burst_ms_[2] = cfg_.burst_ms_64;
    }

    Config cfg_{};
    Stats stats_{};
    std::array<double, 3> burst_ms_ = {kDefaultBurstMs16, kDefaultBurstMs32, kDefaultBurstMs64};
    double ema_accept_ratio_ = 0.0;
    bool has_ema_ = false;
    int cooldown_remaining_ = 0;
    int consecutive_full_matches_ = 0;
    int consecutive_misses_ = 0;
};

}  // namespace schnellspur
}  // namespace nemochonk
}  // namespace hf
