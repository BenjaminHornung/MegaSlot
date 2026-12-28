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

#include <cstdint>
#include <cstring>
#include <vector>

#include "constrained_grammar.hpp"

namespace hf::nemochonk::spec_grammar {

inline bool legal(const uint32_t* mask, int32_t id) noexcept { return ((mask[id >> 5] >> (id & 31)) & 1u) != 0u; }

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
