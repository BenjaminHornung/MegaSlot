#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace hf {

// Explicit thinking-budget mode so 0 (zero think / direct answer) is never confused
// with Unlimited (-1) or Off (thinking disabled).
enum class ThinkBudgetMode : uint8_t {
    Off       = 0,
    Zero      = 1,
    Limited   = 2,
    Unlimited = 3,
};

struct ThinkBudgetPlan {
    ThinkBudgetMode mode           = ThinkBudgetMode::Unlimited;
    int             limit          = -1; // -1 = unlimited, 0 = zero think, >0 = max think tokens
    int             answer_reserve = 0;
    int             close_cost     = 0;

    bool is_unlimited() const noexcept { return mode == ThinkBudgetMode::Unlimited; }
    bool is_zero_or_off() const noexcept {
        return mode == ThinkBudgetMode::Off ||
               mode == ThinkBudgetMode::Zero ||
               (mode == ThinkBudgetMode::Limited && limit == 0);
    }
};

// Monotonic answer reserve: reserve = min(256, ceil(2N/3)).
// Ensures N - reserve = floor(N/3) for N <= 384 and N - 256 for N > 384 (no cliff at 256->257).
inline int monotonic_answer_reserve(int max_tokens) noexcept {
    if (max_tokens <= 0) return 0;
    const int64_t n = static_cast<int64_t>(max_tokens);
    const int64_t ceil_two_thirds = (2 * n + 2) / 3;
    return static_cast<int>(std::min<int64_t>(256, ceil_two_thirds));
}

// Explicit budget planner distinguishing Off, Zero (0 = direct answer, zero think),
// Limited (>0), and Unlimited (-1 = no cap).
inline ThinkBudgetPlan plan_think_budget(
    bool thinking_enabled,
    int requested_budget,
    int max_tokens,
    int close_cost = 0) noexcept
{
    ThinkBudgetPlan plan;
    plan.close_cost = std::max(0, close_cost);
    plan.answer_reserve = monotonic_answer_reserve(max_tokens);
    if (!thinking_enabled) {
        plan.mode = ThinkBudgetMode::Off;
        plan.limit = 0;
        return plan;
    }
    if (requested_budget == 0) {
        plan.mode = ThinkBudgetMode::Zero;
        plan.limit = 0;
        return plan;
    }
    if (requested_budget < 0) {
        plan.mode = ThinkBudgetMode::Unlimited;
        plan.limit = -1;
        return plan;
    }
    const int64_t avail = static_cast<int64_t>(max_tokens) -
                          static_cast<int64_t>(plan.answer_reserve) -
                          static_cast<int64_t>(plan.close_cost);
    const int cap = static_cast<int>(std::max<int64_t>(0, avail));
    const int lim = std::max(0, std::min(requested_budget, cap));
    plan.mode = (lim == 0) ? ThinkBudgetMode::Zero : ThinkBudgetMode::Limited;
    plan.limit = lim;
    return plan;
}

// Combine server default `cfg` and optional `client` budget into an explicit ThinkBudgetPlan:
//   cfg:    >0 fixed budget, 0 = half of max_tokens, <0 unlimited (no server cap).
//   client: >0 tightens server default (or applies on its own when cfg < 0); 0 = unset.
inline ThinkBudgetPlan resolve_think_budget_plan(
    bool thinking_enabled,
    int cfg,
    int client,
    int max_tokens,
    int close_cost = 0) noexcept
{
    if (!thinking_enabled) {
        return plan_think_budget(false, 0, max_tokens, close_cost);
    }
    bool unlimited = (cfg < 0);
    int requested = (cfg > 0) ? cfg : (max_tokens > 0 ? max_tokens / 2 : 0);
    if (client > 0) {
        requested = unlimited ? client : std::min(requested, client);
        unlimited = false;
    }
    if (unlimited) {
        return plan_think_budget(true, -1, max_tokens, close_cost);
    }
    return plan_think_budget(true, requested, max_tokens, close_cost);
}

// Legacy reasoning-token limit helper; returns 0 when no cap applies (cfg < 0 && client <= 0).
// Reserve is now monotonic across all max_tokens: min(256, ceil(2N/3)).
inline int think_limit(int cfg, int client, int max_tokens, int close_cost = 0) noexcept {
    const ThinkBudgetPlan plan = resolve_think_budget_plan(true, cfg, client, max_tokens, close_cost);
    if (plan.is_unlimited()) return 0;
    return plan.limit;
}

// Explicit handling of `pending` when force-closing a thinking block.
enum class PendingForceCloseKind : uint8_t {
    AlreadyEmitted     = 0, // `pending` is already in ConfirmedStreamedIDs, not yet evaluated into KV.
    UnemittedCandidate = 1, // `pending` is an unemitted next-token candidate (drop/replace, never eval into KV).
};

// Header-only, GPU-free force-close executor preserving the invariant:
//   KV_IDs == Prompt + ConfirmedStreamedIDs
// On every stop point (capacity error, reject token 0, reject mid-sequence, or complete),
// no token is evaluated into KV unless it has already been confirmed by emit().
// Phase flip (`in_think = false`) happens only when `close_id` (or `tool_calls_id`) is emitted.
template <class EngineT, class EvalNextFn, class EmitFn>
inline bool think_force_close_exec(
    EngineT& eng,
    int64_t& pending,
    int max_ctx,
    EvalNextFn&& eval_next,
    EmitFn&& emit,
    const std::vector<int64_t>& close_toks,
    const std::vector<int64_t>* extra_after,
    PendingForceCloseKind pending_kind,
    bool& in_think,
    bool& fired,
    int64_t close_id,
    int64_t tool_calls_id)
{
    std::vector<int64_t> to_emit;
    to_emit.reserve(close_toks.size() + (extra_after ? extra_after->size() : 0));
    to_emit.insert(to_emit.end(), close_toks.begin(), close_toks.end());
    if (extra_after) {
        to_emit.insert(to_emit.end(), extra_after->begin(), extra_after->end());
    }

    const bool commit_pending = (pending_kind == PendingForceCloseKind::AlreadyEmitted);
    const size_t kv_needed = (commit_pending ? size_t{1} : size_t{0}) + to_emit.size();
    if (eng.current_seq_len() + static_cast<int>(kv_needed) + 1 > max_ctx) {
        return false;
    }

    if (to_emit.empty()) {
        if (!commit_pending) return false;
        pending = eval_next(pending, eng.current_seq_len(), /*is_last=*/true);
        fired = true;
        return true;
    }

    if (commit_pending) {
        // Commit the already-streamed pending token once before emitting close tokens.
        (void)eval_next(pending, eng.current_seq_len(), /*is_last=*/false);
    }

    int64_t next_tok = pending;
    for (size_t i = 0; i < to_emit.size(); ++i) {
        if (eng.current_seq_len() >= max_ctx) return false;
        const int64_t t = to_emit[i];
        if (!emit(t)) return false;
        if (t == close_id || (i + 1 == close_toks.size())) {
            fired = true;
        }
        if (t == close_id || (in_think && tool_calls_id >= 0 && t == tool_calls_id)) {
            in_think = false;
        }
        const bool is_last = (i + 1 == to_emit.size());
        next_tok = eval_next(t, eng.current_seq_len(), is_last);
    }
    pending = next_tok;
    return true;
}

// Share of max_tokens that an OpenAI-style reasoning_effort stands for as a thinking budget.
// 0 = no budget: "xhigh"/"max", "off", an empty or unknown effort leave thinking uncapped by effort.
inline int effort_think_budget(const std::string& effort, int max_tokens) {
    if (effort == "minimal") return max_tokens / 8;
    if (effort == "low") return max_tokens / 4;
    if (effort == "medium") return max_tokens / 2;
    if (effort == "high") return max_tokens / 4 * 3;
    return 0;
}

} // namespace hf
