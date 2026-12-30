#pragma once
// Speculative decoding under an active grammar (packet #18, moonshot 3D). Header-only, CPU-only.
//
// Today `step_grammar` forces M = 1, a full-logit D2H copy and host sampling (nemochonk_http_server.cpp:5043-5057, 5862).
// The verifier only needs one legal-token mask per row. Row i of a drafted path holds the legal set after drafts[0 .. i).
//
// Lossless in all three sampling modes, for any drafter (Packet18Proofs.lean):
//   greedy and DICE: the emitted token is f(target logits, mask, noise(position)) and does not depend on the drafts
//                    (mid_pass_pruning_lossless_when_coupled);
//   default sampler: a fixed draft d is accepted with probability p(d), otherwise the token comes from p without d. The law is p for
//                    every d and for no draft (fixed_draft_exact). The drafts must be fixed before the noise of the row is drawn: they are.
// An illegal draft has target probability 0: the path is cut there and the pass runs with fewer rows.

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <vector>

#include "constrained_grammar.hpp"

namespace hf::nemochonk::spec_grammar {

// Strict opt-in parser for NEFON_GRAMMAR_SPEC_PACK (default OFF = fail closed).
inline bool grammar_spec_pack_env_enabled(const char* value) noexcept {
    if (!value || !value[0]) return false;
    auto eq_ci = [](const char* a, const char* b) noexcept {
        while (*a && *b) {
            if (std::tolower(static_cast<unsigned char>(*a)) !=
                std::tolower(static_cast<unsigned char>(*b))) {
                return false;
            }
            ++a;
            ++b;
        }
        return *a == '\0' && *b == '\0';
    };
    return eq_ci(value, "1") || eq_ci(value, "true") || eq_ci(value, "on") || eq_ci(value, "yes");
}

inline bool legal(const uint32_t* mask, int32_t id) noexcept { return ((mask[id >> 5] >> (id & 31)) & 1u) != 0u; }

// Strict H=0 singleton query over ALL mask bits (INCLUDING eos_token).
// Returns:
//   1  : exactly one legal token exists in the full vocabulary and it is packable (not banned/reserved)
//   0  : ambiguous (>= 2 legal tokens, e.g. {tok, eos}, or a legal bit lies >= vocab_limit)
//  -1  : dead end (0 legal tokens) or the sole legal token is banned/reserved
inline int32_t forced_token_strict(
    const ConstrainedGrammar& g,
    const uint32_t* mask_words,
    int vocab_limit,
    int32_t banned_tok,
    int32_t banned_tok2,
    bool mask_reserved_992_995,
    int64_t& out_token) noexcept
{
    if (!mask_words) return -1;
    const int nwords = g.mask_words();
    int64_t found = -1;
    for (int w = 0; w < nwords; ++w) {
        const uint32_t bits = mask_words[w];
        if (bits == 0u) continue;
        if (std::popcount(bits) > 1 || found >= 0) return 0;
        const int64_t tid = static_cast<int64_t>(w) * 32 + static_cast<int64_t>(std::countr_zero(bits));
        if (vocab_limit > 0 && tid >= static_cast<int64_t>(vocab_limit)) return 0;
        found = tid;
    }
    if (found < 0) return -1;
    if ((banned_tok >= 0 && found == static_cast<int64_t>(banned_tok)) ||
        (banned_tok2 >= 0 && found == static_cast<int64_t>(banned_tok2)) ||
        (mask_reserved_992_995 && found >= 992 && found <= 995)) {
        return -1;
    }
    out_token = found;
    return 1;
}

inline constexpr int kMaxForcedCollect = 16;

struct ForcedRunResult {
    int n_forced = 0;
    std::array<int32_t, kMaxForcedCollect> tokens{};
    bool hit_barrier = false;
    bool hit_ambiguous = false;
    bool hit_dead_end = false;
    bool hit_budget = false;
};

// Inspects the grammar up to `budget` consecutive steps, packing strictly H=0 forced
// tokens (singleton mask including EOS, not banned/reserved, not a barrier token).
// Always restores `g` to its exact entry state on exit.
template <typename BarrierPred>
inline ForcedRunResult collect_forced_run(
    ConstrainedGrammar& g,
    int budget,
    int vocab_limit,
    int32_t banned_tok,
    int32_t banned_tok2,
    bool mask_reserved_992_995,
    BarrierPred&& is_barrier,
    std::vector<uint32_t>& scratch_mask)
{
    ForcedRunResult res{};
    const int cap = std::clamp(budget, 0, kMaxForcedCollect);
    if (cap <= 0 || g.finished() || g.failed()) return res;

    const int nwords = g.mask_words();
    if (nwords <= 0) return res;
    if (static_cast<int>(scratch_mask.size()) < nwords) {
        scratch_mask.resize(static_cast<size_t>(nwords), 0u);
    }

    ConstrainedGrammar::Checkpoint cp;
    g.save(cp);
    struct RestoreGuard {
        ConstrainedGrammar& grammar;
        const ConstrainedGrammar::Checkpoint& saved;
        ~RestoreGuard() noexcept { grammar.restore(saved); }
    } guard{g, cp};

    for (int i = 0; i < cap; ++i) {
        if (g.finished() || g.failed()) break;
        g.fill_mask(scratch_mask.data());
        int64_t forced = -1;
        const int32_t rc = forced_token_strict(
            g, scratch_mask.data(), vocab_limit, banned_tok, banned_tok2, mask_reserved_992_995, forced);
        if (rc != 1) {
            if (rc == 0) res.hit_ambiguous = true;
            else res.hit_dead_end = true;
            break;
        }
        if (is_barrier(forced)) {
            res.hit_barrier = true;
            break;
        }
        if (!g.accept_token(forced)) {
            res.hit_dead_end = true;
            break;
        }
        res.tokens[static_cast<size_t>(res.n_forced++)] = static_cast<int32_t>(forced);
    }
    if (res.n_forced == cap) {
        res.hit_budget = true;
    }
    return res;
}

// Safely clear banned_tok / banned_tok2 bits on live row masks without creating an all-zero row.
inline void clear_disallowed_bits_safe(
    uint32_t* row_mask,
    int stride_words,
    int vocab_limit,
    int32_t banned_tok,
    int32_t banned_tok2) noexcept
{
    if (!row_mask || stride_words <= 0) return;
    auto can_clear = [&](int32_t tid) noexcept -> bool {
        if (tid < 0) return false;
        if (vocab_limit > 0 && tid >= vocab_limit) return false;
        const int w = tid >> 5;
        if (w >= stride_words) return false;
        return ((row_mask[w] >> (tid & 31)) & 1u) != 0u;
    };
    const bool c1 = can_clear(banned_tok);
    const bool c2 = (banned_tok2 != banned_tok) && can_clear(banned_tok2);
    if (!c1 && !c2) return;
    int total_bits = 0;
    for (int w = 0; w < stride_words && total_bits <= 2; ++w) {
        total_bits += std::popcount(row_mask[w]);
    }
    const int remove_cnt = (c1 ? 1 : 0) + (c2 ? 1 : 0);
    if (total_bits <= remove_cnt) return;
    if (c1) row_mask[banned_tok >> 5] &= ~(1u << (banned_tok & 31));
    if (c2) row_mask[banned_tok2 >> 5] &= ~(1u << (banned_tok2 & 31));
}

// Update the free-slot acceptance EMA strictly from trailing non-forced draft tokens
// so H=0 forced grammar tokens never bias Theorem AD4 early-flush decisions.
inline float update_free_alpha_ema(
    float alpha_ema,
    int n_forced,
    int n_free,
    int n_accepted,
    float decay = 0.85f) noexcept
{
    float a = (alpha_ema >= 0.0f && alpha_ema <= 1.0f) ? alpha_ema : 0.55f;
    if (n_free <= 0 || n_accepted < n_forced) return a;
    const float d = (decay >= 0.0f && decay <= 1.0f) ? decay : 0.85f;
    const float w = 1.0f - d;
    const int free_acc = std::clamp(n_accepted - n_forced, 0, n_free);
    for (int i = 0; i < free_acc; ++i) {
        a = d * a + w * 1.0f;
    }
    if (free_acc < n_free) {
        a = d * a;
    }
    return std::clamp(a, 0.0f, 1.0f);
}

// Number of leading drafts that the grammar allows. Only byte steps of the automaton, no mask: well below a microsecond per draft.
// Call it before the verify pass: rows behind an illegal draft are wasted. An end token is kept as the last draft.
inline int legal_prefix(ConstrainedGrammar& g, const int32_t* drafts, int K) {
    ConstrainedGrammar::Checkpoint cp;
    g.save(cp);
    int n = 0;
    while (n < K && !g.finished() && g.accept_token(drafts[n])) ++n;
    g.restore(cp);
    return n;
}

// Writes masks for rows 0 .. K, `stride` words apart (stride >= g.mask_words(), words beyond the grammar vocabulary are cleared).
// Returns the number of rows that can be reached; the rows behind it are left unconstrained (never read, but no all -inf row for the sampler).
// The grammar is left exactly where it was.
// Costs one mask computation per new automaton state (~0.2 ms for 109K tokens, cached states ~0.1 us): run it while the GPU verifies.
inline int plan_rows(ConstrainedGrammar& g, const int32_t* drafts, int K, uint32_t* masks, int stride) {
    ConstrainedGrammar::Checkpoint cp;
    g.save(cp);
    const size_t W = static_cast<size_t>(g.mask_words()), S = static_cast<size_t>(stride);
    int rows = 0;
    for (bool live = true; rows <= K && live; ) {
        uint32_t* m = masks + static_cast<size_t>(rows) * S;
        g.fill_mask(m);
        std::memset(m + W, 0, (S - W) * sizeof(uint32_t));
        live = rows < K && !g.finished() && legal(m, drafts[rows]) && g.accept_token(drafts[rows]);
        ++rows;
    }
    std::memset(masks + static_cast<size_t>(rows) * S, 0xFF, static_cast<size_t>(K + 1 - rows) * S * sizeof(uint32_t));
    g.restore(cp);
    return rows;
}

// Commit of one verified step: emitted[0 .. n) are the accepted drafts plus the correction token.
inline bool commit(ConstrainedGrammar& g, const int32_t* emitted, int n) {
    for (int i = 0; i < n; ++i) if (!g.accept_token(emitted[i])) return false;
    return true;
}

}  // namespace hf::nemochonk::spec_grammar
