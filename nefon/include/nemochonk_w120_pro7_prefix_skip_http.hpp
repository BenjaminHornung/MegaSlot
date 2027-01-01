#pragma once

// ============================================================================
// Wave-120 Track B: HTTP `reset_before_prefill` <-> W119b-A Pro VII prefix skip
//
// Pure C++20 header (no HIP/CUDA). Shared by nemochonk_engine.cu,
// nemochonk_http_server.cpp and the CPU ASan+UBSan test
// test_w120_b_prefix_skip_http_and_diag_cpu.cpp.
//
// [M] Live finding (cf400f4, NEFON_PRO7_PREFIX_SKIP_REUPLOAD=1): three 432K
// turns sharing the same 432,128-token document prefix produced
// prefix_skip_hits=0 / prefix_skip_fallbacks=3 and a 274,175 us join upload.
// [C] Root cause: nemochonk_http_server.cpp executes
// `if (prefill_plan.reset_before_prefill) engine_.reset_sequence();` BEFORE
// eval_prefill(). That reset sends ResetSeq to the sidecar, zeroes
// pro7_synced_rows_ and calls pro7_prefix_.invalidate(). eval_prefill_impl
// then starts with cur_pos_==0, so last_prefill_common_==0, `preserve` is false
// and ResidentPrefix::match() is bounded by common==0: the candidate that
// W119b-A was supposed to evaluate is already gone.
//
// The HTTP pre-reset exists for exactly one reason (nemochonk_http_server.hpp,
// plan_nemochonk_prefill): when the live history is a STRICT prefix of the new
// prompt and the disk snapshot is longer, reset first so eval_prefill restores
// the longer snapshot instead of only extending the shorter live prefix. That
// case must keep the eager reset. In every other case (the live session
// diverges from, or is longer than, the new prompt) eval_prefill_impl performs
// the identical reset internally (`if (cur_pos_ > 0) reset_sequence_impl(preserve)`),
// fail-closed through RestoreGuard. Deferring the HTTP reset there therefore
// changes nothing on the XTX side and only lets W119b-A's exact BLAKE3-128
// block-chain + byte-for-byte KV/idx verification run.
//
// NEFON_PRO7_PREFIX_SKIP_REUPLOAD=0 (default) => decide_http_reset() returns
// kEagerReset on its first branch: bit-identical to the previous behaviour.
// ============================================================================

#include "nemochonk_w119_pro7_prefix_skip.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <span>

namespace hf {
namespace nemochonk {
namespace w120b {

// Exact mirror of eval_prefill_impl's `already_matches` core (the live-extend
// test), evaluated at HTTP time. True => the eager reset MUST run so the longer
// disk snapshot is restored instead of extending the shorter live prefix.
constexpr bool live_is_strict_prefix(int cur_pos, int n_tokens, int common_toks) noexcept {
    return cur_pos > 0 && cur_pos < n_tokens && common_toks == cur_pos;
}

// Same loop as eval_prefill_impl's start_pos==0 branch. `history` is only read
// up to min(history.size(), tokens.size(), cur_pos) so a mismatch between the
// history vector and cur_pos can never read out of bounds.
constexpr int common_prefix_len(std::span<const int64_t> history, std::span<const int64_t> tokens,
                                int cur_pos) noexcept {
    const int lim = std::min<int>({static_cast<int>(history.size()),
                                   static_cast<int>(tokens.size()), cur_pos});
    int c = 0;
    while (c < lim && history[static_cast<size_t>(c)] == tokens[static_cast<size_t>(c)]) ++c;
    return c;
}

enum class HttpResetDecision : uint8_t { kEagerReset = 0, kDeferToEvalPrefill = 1 };

struct HttpResetDeferQuery {
    bool flag_enabled       = false;  // pro7_prefix_.enabled (NEFON_PRO7_PREFIX_SKIP_REUPLOAD)
    bool candidate_available = false; // pro7_prefix_.available(): a staged chain is alive
    bool has_mm             = false;  // multimodal overrides present
    bool ag_hybrid_enabled  = false;  // NEFON_AG_HYBRID_TRANSPORT
    bool mtp_window_active  = false;  // mtp_window_tokens_ > 0
    int  cur_pos            = 0;      // engine_.current_seq_len()
    int  n_tokens           = 0;      // incoming prompt length
    int  common_toks        = 0;      // common_prefix_len(history, tokens, cur_pos)
};

// Pure decision. Every "no" below is bit-identical to the old eager reset; the
// only "yes" is the case in which eval_prefill_impl would reset anyway.
constexpr HttpResetDecision decide_http_reset(const HttpResetDeferQuery& q) noexcept {
    if (!q.flag_enabled) return HttpResetDecision::kEagerReset;
    if (!q.candidate_available) return HttpResetDecision::kEagerReset;
    if (q.has_mm || q.ag_hybrid_enabled || q.mtp_window_active) return HttpResetDecision::kEagerReset;
    if (q.cur_pos <= 0 || q.n_tokens <= 0) return HttpResetDecision::kEagerReset;
    if (q.common_toks < static_cast<int>(w119b::ResidentPrefix::block)) {
        return HttpResetDecision::kEagerReset; // eval_prefill_impl's `preserve` can never be true
    }
    if (live_is_strict_prefix(q.cur_pos, q.n_tokens, q.common_toks)) {
        return HttpResetDecision::kEagerReset; // keep the longer disk restore
    }
    return HttpResetDecision::kDeferToEvalPrefill;
}

// Tiny lock-free counters exposed through /api/stats.pro7_dual_gpu.
struct HttpResetDeferCounters {
    std::atomic<uint64_t> defers{0};   // HTTP reset deferred into eval_prefill_impl
    std::atomic<uint64_t> fallbacks{0}; // deferred, but eval_prefill_impl still reset eagerly
    void reset() noexcept {
        defers.store(0, std::memory_order_relaxed);
        fallbacks.store(0, std::memory_order_relaxed);
    }
};

} // namespace w120b
} // namespace nemochonk
} // namespace hf
