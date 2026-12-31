#pragma once

// ============================================================================
// Wave-106: keep the V4 prefill tail out of a one-off sliver at a prefix snapshot boundary.
//
// With NEFON_V4_PREFILL_TAIL_TOKENS=T the last T tokens of a prompt run through the V4 pair loop
// (v4_tail_start = final - T; eval_prefill_impl). A fresh prompt also checkpoints at its last
// 256-token boundary final_aligned = final - final % 256, and whenever final % 256 != 0 that boundary
// lies strictly inside the tail. The tail is then issued as two V4 forward passes,
// (final_aligned - v4_tail_start) and (final - final_aligned) tokens, where one would do; on the live
// :4481 a small V4 pass costs ~50 ms of fixed launch overhead (16 tokens: 56 ms, 83 tokens: 71 ms).
//
// NEFON_V4_TAIL_SNAP_ALIGN=N (default 0 = off): when moving v4_tail_start up to final_aligned leaves
// a tail of at least N tokens that still fits one V4 pass, do it. The K=1 prefix then ends exactly on
// the checkpoint and the whole tail is one pass. Tokens between the old and the new v4_tail_start are
// computed with K=1 instead of V4, so Token-0 logits change: a quality/speed trade the operator opts
// into (e.g. 128 keeps at least half of the configured tail).
// ============================================================================

namespace hf::nemochonk::v4_tail_snap {

struct Plan {
    int v4_tail_start;
    bool aligned;
};

// `final_aligned_is_snap`: the boundary is really a snap target (want_prefix_snap, mid-turn split not
// skipped). `v4_scratch_rows`: rows one V4 pass can hold; the new tail must fit.
inline constexpr Plan plan(int cur_pos, int final_pos, int v4_tail_start, int final_aligned_pos,
                           bool final_aligned_is_snap, int v4_scratch_rows, int min_tail_tokens) noexcept {
    if (min_tail_tokens <= 0 || v4_scratch_rows <= 0 || !final_aligned_is_snap) return {v4_tail_start, false};
    // The boundary must lie inside this pass's prompt and strictly inside the K=1/V4 switch.
    if (!(final_aligned_pos > cur_pos && final_aligned_pos < final_pos)) return {v4_tail_start, false};
    if (!(final_aligned_pos > v4_tail_start)) return {v4_tail_start, false};  // already at or past the boundary
    const int tail = final_pos - final_aligned_pos;
    if (tail < min_tail_tokens || tail > v4_scratch_rows) return {v4_tail_start, false};
    return {final_aligned_pos, true};
}

}  // namespace hf::nemochonk::v4_tail_snap
