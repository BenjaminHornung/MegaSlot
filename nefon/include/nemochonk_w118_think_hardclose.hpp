#pragma once
// Wave-118 Track C: [THINK] loop hard-close escalation (CPU-only, header-only, zero heap
// allocation on the per-token path).
//
// Four live :4481 incidents [M] motivated this header:
//   Bug A  (req_id=68, 43,016 [THINK] tokens): inline_ordinal fired once and armed
//          spectral_anchor. The loop then went on ("4641 bash grep append ...\n4642 multi_tool
//          parallel read 3\n...") with per-line text that differed, so the reset
//          PersistentContentLoopGuard never matched 8 identical skeleton cycles again and
//          [/THINK] was never forced. Fix: a per-turn anchor latch plus a line-ordinal
//          progression tracker that is NOT reset by the anchor. If the same +1 ordinal run
//          keeps going for >= 256 tokens after the anchor, [/THINK] is forced. Any guard
//          re-trigger after the anchor also forces it, even after a [THINK] re-entry in the
//          same turn.
//   Bug B1 (req_id=46, 28,984 tokens, loop_guard_reason=""): a ~450-token verbatim paragraph
//          loop was longer than the short-period windows. Fix: LongPeriodLoop, an exact
//          per-stride token-identity streak over a 4096-token ring, P in [64, 1024]. It
//          triggers once the tail is P-periodic over >= 3 copies. In [THINK] the caller
//          force-closes. In content the caller hard-aborts cleanly.
//   Bug B2 (1..3-token oscillations such as " ?_ ?_" or "will will will"): Prong 1b needs
//          >= 300 per mille letter tokens, so symbol motifs slip through. Fix:
//          ShortMotifStreak, >= 16 consecutive repeats of a 1..3-token motif that contains
//          one meaningful (non-whitespace, non-divider, non-digit) byte. This forces the
//          close at once and skips the futile spectral_anchor retry.
//   Bug B3 (req_id=39, 58,614 unclosed [THINK] tokens): fix is the registered
//          NEFON_THINK_SAFETY_MAX_TOKENS cap (default 16384) and
//          NEFON_THINK_SAFETY_MAX_TOKENS_PERSISTENT (default 32768); 0 disables the cap. Any
//          finite think budget (> 0) from the request or from /api/config takes precedence,
//          so the cap is then off and the explicit budget behaves exactly as before.
//
// Control switch: NEFON_THINK_LOOP_HARDCLOSE (default 1). Set 0 to restore the exact
// pre-W118 anchor and close semantics. The safety cap has its own 0 switch.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <string_view>

namespace hf::nemochonk::w118 {

enum class HardCloseTrigger : uint8_t {
    None = 0,
    PostAnchorRetrigger,  // guard re-fired after spectral_anchor in the same turn (Bug A a)
    PostAnchorOrdinal,    // same +1 ordinal run kept going >= 256 tokens after the anchor (Bug A)
    OrdinalRunaway,       // >= 256 consecutive +1 line-leading ordinals, no anchor needed
    LongPeriodBlock,      // verbatim period-P paragraph loop, P in [64, 1024] (Bug B1)
    ShortMotif,           // 1..3-token motif x16 streak (Bug B2)
    SafetyCap,            // NEFON_THINK_SAFETY_MAX_TOKENS reached (Bug B3)
};

inline const char* hard_close_reason(HardCloseTrigger t) noexcept {
    switch (t) {
        case HardCloseTrigger::PostAnchorRetrigger: return "think_loop:post_anchor_retrigger";
        case HardCloseTrigger::PostAnchorOrdinal:   return "think_loop:post_anchor_ordinal";
        case HardCloseTrigger::OrdinalRunaway:      return "think_loop:ordinal_runaway";
        case HardCloseTrigger::LongPeriodBlock:     return "think_loop:long_period_block";
        case HardCloseTrigger::ShortMotif:          return "think_loop:short_motif";
        case HardCloseTrigger::SafetyCap:           return "think_safety_cap";
        case HardCloseTrigger::None:
        default:                                    return "";
    }
}

// ---------------------------------------------------------------------------------------
// Piece classification
// ---------------------------------------------------------------------------------------
inline bool w118_is_ws(unsigned char c) noexcept {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}
// Rulers, table pipes, brackets and punctuation runs ("-----", "====", "|---|", "))))").
inline bool w118_is_divider(unsigned char c) noexcept {
    switch (c) {
        case '-': case '=': case '_': case '*': case '#': case '~': case '.': case '|':
        case '+': case ':': case '`': case '\'': case '"': case '/': case '\\': case '(':
        case ')': case '[': case ']': case '{': case '}': case '<': case '>': case ',':
        case ';': case '^':
            return true;
        default:
            return false;
    }
}
// True when the piece holds at least one byte that is not whitespace, a divider or a digit
// (letters, '?', '!', '@', '$', '%', '&', non-ASCII UTF-8 bytes, ...).
inline bool piece_is_meaningful(std::string_view p) noexcept {
    for (unsigned char c : p) {
        if (w118_is_ws(c) || w118_is_divider(c) || (c >= '0' && c <= '9')) continue;
        return true;
    }
    return false;
}
inline bool piece_has_letter(std::string_view p) noexcept {
    for (unsigned char c : p) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c >= 0x80) return true;
    }
    return false;
}

// ---------------------------------------------------------------------------------------
// Bug B2: 1..3-token short-motif oscillation streak breaker
// ---------------------------------------------------------------------------------------
struct ShortMotifStreak {
    static constexpr int kMaxPeriod = 3;
    static constexpr int kMinRepeats = 16;
    static constexpr int kRing = 4;  // power of two, >= kMaxPeriod + 1

    std::array<int64_t, kRing> tok_{};
    std::array<uint8_t, kRing> meaningful_{};
    std::array<int32_t, kMaxPeriod + 1> run_{};  // consecutive i with tok[i] == tok[i-p]
    int64_t seen_ = 0;
    int period_ = 0;
    int repeats_ = 0;

    void reset() noexcept {
        tok_.fill(0);
        meaningful_.fill(0);
        run_.fill(0);
        seen_ = 0;
        period_ = 0;
        repeats_ = 0;
    }

    // Longest current repeat count over p in [1, 3] (for the guard verdict).
    int current_max_repeats() const noexcept {
        int best = 0;
        for (int p = 1; p <= kMaxPeriod; ++p) {
            if (seen_ < p) break;
            best = std::max(best, (run_[static_cast<size_t>(p)] + p) / p);
        }
        return best;
    }

    bool observe(int64_t tok, std::string_view piece) noexcept {
        const size_t slot = static_cast<size_t>(seen_ & (kRing - 1));
        tok_[slot] = tok;
        meaningful_[slot] = piece_is_meaningful(piece) ? 1 : 0;
        ++seen_;
        for (int p = 1; p <= kMaxPeriod; ++p) {
            if (seen_ <= p) {
                run_[static_cast<size_t>(p)] = 0;
                continue;
            }
            const size_t prev = static_cast<size_t>((seen_ - 1 - p) & (kRing - 1));
            if (tok_[prev] == tok) {
                ++run_[static_cast<size_t>(p)];
            } else {
                run_[static_cast<size_t>(p)] = 0;
            }
        }
        for (int p = 1; p <= kMaxPeriod; ++p) {
            const int reps = (run_[static_cast<size_t>(p)] + p) / p;
            if (reps < kMinRepeats) continue;
            bool any_meaningful = false;
            for (int k = 0; k < p; ++k) {
                if (meaningful_[static_cast<size_t>((seen_ - 1 - k) & (kRing - 1))]) {
                    any_meaningful = true;
                    break;
                }
            }
            if (!any_meaningful) continue;
            period_ = p;
            repeats_ = reps;
            return true;
        }
        return false;
    }
    int period() const noexcept { return period_; }
    int repeats() const noexcept { return repeats_; }
};

// ---------------------------------------------------------------------------------------
// Line state (BOL / code fence / line-leading ordinal), byte-level, tokenization agnostic
// ---------------------------------------------------------------------------------------
struct LineOrdinalTracker {
    static constexpr int kMaxNonNumLines = 4;   // multi-line list items stay one run
    static constexpr int kMaxDigits = 12;

    // byte state
    bool at_bol_ = true;
    bool in_prefix_ = true;   // still in leading ws / list markers of the current line
    bool in_num_ = false;
    int num_digits_ = 0;
    uint64_t num_val_ = 0;
    bool line_has_text_ = false;
    bool line_had_num_ = false;
    int bol_ticks_ = 0;       // backticks seen at line start (``` fence)
    bool in_fence_ = false;

    // run state
    int64_t last_val_ = -1;
    int32_t run_len_ = 0;         // lines in the current consecutive +1 run
    int32_t non_num_lines_ = 0;
    uint64_t run_id_ = 0;         // increments whenever a run restarts

    void reset() noexcept { *this = LineOrdinalTracker{}; }

    bool in_fence() const noexcept { return in_fence_; }
    int32_t run_len() const noexcept { return run_len_; }
    uint64_t run_id() const noexcept { return run_id_; }
    int64_t last_value() const noexcept { return last_val_; }

    void finalize_number() noexcept {
        in_num_ = false;
        line_had_num_ = true;
        if (in_fence_) return;
        const int64_t v = static_cast<int64_t>(num_val_);
        if (last_val_ >= 0 && v == last_val_ + 1) {
            ++run_len_;
        } else {
            run_len_ = 1;
            ++run_id_;
        }
        last_val_ = v;
        non_num_lines_ = 0;
    }

    void end_line() noexcept {
        if (in_num_) finalize_number();
        if (!in_fence_ && line_has_text_ && !line_had_num_) {
            if (++non_num_lines_ > kMaxNonNumLines) {
                run_len_ = 0;
                last_val_ = -1;
                ++run_id_;
            }
        }
        at_bol_ = true;
        in_prefix_ = true;
        line_has_text_ = false;
        line_had_num_ = false;
        bol_ticks_ = 0;
    }

    void observe(std::string_view piece) noexcept {
        for (unsigned char c : piece) {
            if (c == '\n') {
                end_line();
                continue;
            }
            if (at_bol_ && c == '`') {
                if (++bol_ticks_ == 3) in_fence_ = !in_fence_;
                line_has_text_ = true;
                in_prefix_ = false;
                continue;
            }
            at_bol_ = false;
            if (in_num_) {
                if (c >= '0' && c <= '9') {
                    if (num_digits_ < kMaxDigits) {
                        num_val_ = num_val_ * 10u + static_cast<uint64_t>(c - '0');
                        ++num_digits_;
                    }
                    continue;
                }
                finalize_number();
            }
            if (in_prefix_) {
                if (c == ' ' || c == '\t' || c == '\r') continue;
                if (c == '#' || c == '-' || c == '*' || c == '>') continue;  // list / heading markers
                in_prefix_ = false;
                if (c >= '0' && c <= '9') {
                    in_num_ = true;
                    num_digits_ = 1;
                    num_val_ = static_cast<uint64_t>(c - '0');
                    line_has_text_ = true;
                    continue;
                }
            }
            if (!w118_is_ws(c)) line_has_text_ = true;
        }
    }
};

// ---------------------------------------------------------------------------------------
// Bug B1: long-period verbatim paragraph loop detector
// ---------------------------------------------------------------------------------------
// Exact per-stride token-identity streaks: streak[P] = number of consecutive newest positions
// i with tok[i] == tok[i-P]. streak[P] >= (copies-1)*P means that the last copies*P tokens are
// exactly P-periodic, which implies >= `copies` identical 32-token blocks at stride P with zero
// hash-collision risk. Each token costs O(961) integer compares and no allocation.
struct LongPeriodLoop {
    static constexpr int kRingCap = 4096;          // power of two, >= 3 * kMaxPeriod
    static constexpr int kMinPeriod = 64;
    static constexpr int kMaxPeriod = 1024;
    static constexpr int kMinCopies = 3;
    static constexpr int kThinkMinStreak = 384;
    static constexpr int kContentMinStreak = 768;
    static constexpr int kMinDistinct = 24;
    static constexpr int kMinMeaningfulPermille = 500;
    static constexpr int kContentMinLetterPermille = 300;

    bool content_mode = false;
    std::array<int64_t, kRingCap> ring_{};
    std::array<uint8_t, kRingCap> flags_{};        // bit0 meaningful, bit1 letter, bit2 fence
    std::array<int32_t, kMaxPeriod + 1> streak_{};
    mutable std::array<int64_t, kMaxPeriod> scratch_{};
    int64_t seen_ = 0;
    int period_ = 0;
    int copies_ = 0;
    bool hit_ = false;

    void reset() noexcept {
        ring_.fill(0);
        flags_.fill(0);
        streak_.fill(0);
        seen_ = 0;
        period_ = 0;
        copies_ = 0;
        hit_ = false;
    }

    int min_streak_for(int P) const noexcept {
        return std::max((kMinCopies - 1) * P, content_mode ? kContentMinStreak : kThinkMinStreak);
    }

    bool hit() const noexcept { return hit_; }
    int period() const noexcept { return period_; }
    int copies() const noexcept { return copies_; }

    // `in_fence` lets the content caller exempt fenced code blocks.
    bool observe(int64_t tok, std::string_view piece, bool in_fence = false) noexcept {
        if (hit_) return true;
        const size_t slot = static_cast<size_t>(seen_ & (kRingCap - 1));
        ring_[slot] = tok;
        uint8_t f = 0;
        if (piece_is_meaningful(piece)) f |= 1u;
        if (piece_has_letter(piece)) f |= 2u;
        if (in_fence) f |= 4u;
        flags_[slot] = f;
        ++seen_;
        const int maxP = static_cast<int>(std::min<int64_t>(kMaxPeriod, seen_ - 1));
        for (int P = kMinPeriod; P <= maxP; ++P) {
            const size_t prev = static_cast<size_t>((seen_ - 1 - P) & (kRingCap - 1));
            int32_t& s = streak_[static_cast<size_t>(P)];
            if (ring_[prev] == tok) {
                ++s;
            } else {
                s = 0;
                continue;
            }
            if (s < min_streak_for(P)) continue;
            if (!qualifies(P)) continue;
            period_ = P;
            copies_ = (s + P) / P;
            hit_ = true;
            return true;
        }
        return false;
    }

private:
    bool qualifies(int P) const noexcept {
        int meaningful = 0, letters = 0, fenced = 0;
        for (int k = 0; k < P; ++k) {
            const size_t idx = static_cast<size_t>((seen_ - 1 - k) & (kRingCap - 1));
            scratch_[static_cast<size_t>(k)] = ring_[idx];
            const uint8_t f = flags_[idx];
            meaningful += (f & 1u) ? 1 : 0;
            letters += (f & 2u) ? 1 : 0;
            fenced += (f & 4u) ? 1 : 0;
        }
        if (meaningful * 1000 < kMinMeaningfulPermille * P) return false;
        if (content_mode) {
            if (letters * 1000 < kContentMinLetterPermille * P) return false;
            if (fenced * 2 >= P) return false;
        }
        std::sort(scratch_.begin(), scratch_.begin() + P);
        const int distinct = static_cast<int>(
            std::unique(scratch_.begin(), scratch_.begin() + P) - scratch_.begin());
        return distinct >= kMinDistinct;
    }
};

// ---------------------------------------------------------------------------------------
// Bug B3: think safety cap resolution
// ---------------------------------------------------------------------------------------
inline constexpr int64_t kThinkSafetyDefault = 16384;
inline constexpr int64_t kThinkSafetyPersistentDefault = 32768;
inline constexpr int64_t kThinkSafetyMax = 16777216;

// null / empty / unparsable -> dflt; negative -> dflt; 0 -> 0 (disabled); clamp to kThinkSafetyMax.
inline int64_t parse_think_safety_tokens(const char* s, int64_t dflt) noexcept {
    if (!s) return dflt;
    while (*s == ' ' || *s == '\t') ++s;
    if (!*s) return dflt;
    int64_t v = 0;
    int digits = 0;
    const char* p = s;
    for (; *p >= '0' && *p <= '9'; ++p) {
        if (digits < 10) v = v * 10 + (*p - '0');
        ++digits;
    }
    while (*p == ' ' || *p == '\t') ++p;
    if (digits == 0 || *p != '\0') return dflt;
    return std::min(v, kThinkSafetyMax);
}

// Finite think budget (> 0, request or /api/config) takes precedence: cap disabled (0).
inline int64_t resolve_think_safety_cap(bool persistent,
                                        int think_budget_limit,
                                        const char* env_std,
                                        const char* env_persistent) noexcept {
    if (think_budget_limit > 0) return 0;
    return persistent ? parse_think_safety_tokens(env_persistent, kThinkSafetyPersistentDefault)
                      : parse_think_safety_tokens(env_std, kThinkSafetyDefault);
}

inline bool parse_hardclose_switch(const char* s) noexcept {
    if (!s || !s[0]) return true;
    char b[8] = {};
    int n = 0;
    for (const char* p = s; *p && n < 7; ++p) {
        char c = *p;
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        b[n++] = c;
    }
    const std::string_view v(b, static_cast<size_t>(n));
    return !(v == "0" || v == "off" || v == "false" || v == "no");
}

// ---------------------------------------------------------------------------------------
// Per-request [THINK] hard-close controller
// ---------------------------------------------------------------------------------------
struct ThinkHardClose {
    static constexpr int kPostAnchorMinTokens = 256;
    static constexpr int kPostAnchorMinIncrements = 4;
    static constexpr int kPostAnchorMinRunAtAnchor = 4;
    static constexpr int kOrdinalRunawayLines = 256;
    static constexpr int kMotifVerdictRepeats = 8;  // guard fired on a >= 8x 1..3-token motif

    enum class Verdict : uint8_t { ArmAnchor = 0, ForceClose = 1 };

    bool enabled = true;           // NEFON_THINK_LOOP_HARDCLOSE
    int64_t safety_cap = 0;        // 0 = disabled

    // per-request / per-turn (NOT reset on [THINK] re-entry)
    bool anchor_fired_in_turn = false;
    int64_t think_tokens_total = 0;
    HardCloseTrigger last = HardCloseTrigger::None;
    bool last_verdict_post_anchor = false;

    // per [THINK] segment
    ShortMotifStreak motif;
    LongPeriodLoop long_period;
    LineOrdinalTracker ordinal;
    int64_t tokens_since_anchor = -1;
    uint64_t anchor_run_id = 0;
    int32_t anchor_run_len = 0;

    void configure(bool enable, int64_t cap) noexcept {
        enabled = enable;
        safety_cap = cap < 0 ? 0 : cap;
    }

    void reset_request() noexcept {
        anchor_fired_in_turn = false;
        think_tokens_total = 0;
        last = HardCloseTrigger::None;
        last_verdict_post_anchor = false;
        begin_think_segment();
    }

    void begin_think_segment() noexcept {
        motif.reset();
        long_period.reset();
        long_period.content_mode = false;
        ordinal.reset();
        tokens_since_anchor = -1;
        anchor_run_id = 0;
        anchor_run_len = 0;
    }

    // Decide what to do when PersistentContentLoopGuard fires inside [THINK].
    //   pure_1tok_streak  : server's Wave-110 byte-level streak probe
    //   anchor_available  : engine_.gdp_spectral_anchor_enabled()
    //   legacy_anchor_tried: server's per-segment think_loop_anchor_tried (legacy semantics)
    Verdict on_guard_trigger(bool pure_1tok_streak, bool anchor_available,
                             bool legacy_anchor_tried) noexcept {
        last_verdict_post_anchor = false;
        if (!enabled) {
            return (!pure_1tok_streak && anchor_available && !legacy_anchor_tried)
                ? Verdict::ArmAnchor : Verdict::ForceClose;
        }
        if (pure_1tok_streak || motif.current_max_repeats() >= kMotifVerdictRepeats) {
            return Verdict::ForceClose;
        }
        if (anchor_fired_in_turn || legacy_anchor_tried) {
            last_verdict_post_anchor = true;
            last = HardCloseTrigger::PostAnchorRetrigger;
            return Verdict::ForceClose;
        }
        return anchor_available ? Verdict::ArmAnchor : Verdict::ForceClose;
    }

    void note_anchor_armed() noexcept {
        anchor_fired_in_turn = true;
        tokens_since_anchor = 0;
        anchor_run_id = ordinal.run_id();
        anchor_run_len = ordinal.run_len();
    }

    // Feed one model-generated [THINK] token (exclude injected cues / forced close tokens and
    // the [THINK]/[/THINK] specials). Returns the trigger that demands a hard close, or None.
    HardCloseTrigger observe_think(int64_t tok, std::string_view piece) noexcept {
        ++think_tokens_total;
        if (safety_cap > 0 && think_tokens_total >= safety_cap) {
            return last = HardCloseTrigger::SafetyCap;
        }
        if (!enabled) return HardCloseTrigger::None;
        if (motif.observe(tok, piece)) return last = HardCloseTrigger::ShortMotif;
        ordinal.observe(piece);
        if (long_period.observe(tok, piece)) return last = HardCloseTrigger::LongPeriodBlock;
        if (ordinal.run_len() >= kOrdinalRunawayLines) return last = HardCloseTrigger::OrdinalRunaway;
        if (tokens_since_anchor >= 0) {
            ++tokens_since_anchor;
            if (tokens_since_anchor >= kPostAnchorMinTokens &&
                anchor_run_len >= kPostAnchorMinRunAtAnchor &&
                ordinal.run_id() == anchor_run_id &&
                ordinal.run_len() - anchor_run_len >= kPostAnchorMinIncrements) {
                return last = HardCloseTrigger::PostAnchorOrdinal;
            }
        }
        return HardCloseTrigger::None;
    }
};

// Content-phase long-period hard abort (answer text, outside tool calls and code fences).
struct ContentLongPeriodAbort {
    bool enabled = true;
    LongPeriodLoop lp;
    LineOrdinalTracker line;  // fence tracking only

    ContentLongPeriodAbort() noexcept { lp.content_mode = true; }
    void reset() noexcept {
        lp.reset();
        lp.content_mode = true;
        line.reset();
    }
    bool observe(int64_t tok, std::string_view piece, bool tool_call_active) noexcept {
        if (!enabled || tool_call_active) return false;
        const bool fence_before = line.in_fence();
        line.observe(piece);
        return lp.observe(tok, piece, fence_before || line.in_fence());
    }
    bool hit() const noexcept { return lp.hit(); }
};

}  // namespace hf::nemochonk::w118
