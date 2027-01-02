#pragma once

// Wave-97: SpecSplice-K12 — Prompt/Context Suffix-Match Splicer (K in [4..15], default max_k=12).
// Closes the K in [4..15] dead zone between MTP (K <= 3) and Schnellspur (K >= 16).
//
// Pure C++20 header, zero CUDA/HIP dependencies, zero heap allocations in the hot lookup loop.
// Runtime opt-in: NEFON_SPECSPLICE_K12=1 (default "0"), NEFON_SPECSPLICE_MAX_K in [5..15] (default "12").
//
// Guarantees:
//   - Bounded O(1) lookup per decode step over trailing n-gram anchors; K12 defaults to {4, 5, 6},
//     while the B4 turbo can opt into 2/3-token anchors through its explicit config.
//   - Exact token-for-token equality verification on anchors before proposing any continuation.
//   - Strict fail-closed guards: OFF, grammar/Spec-Pack, return_logprobs, batch_slab_mode,
//     deepconf_active, in_guest_mode, persistent_enabled, force_tool_active, or max_verify_m < K+1.
//   - Clamps emitted K strictly to <= min(max_k, max_verify_m - 1, headroom_k, 15).
//   - TVD = 0 exactness: coupled greedy (T=0) and coupled DICE / point-mass rejection (T>0)
//     never alter the target model's output distribution.
//   - Isolated acceptance tracking: never poisons EVICT MTP acceptance EMA.

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace hf {
namespace nemochonk {
namespace specsplice_k12 {

inline constexpr int kMinSpliceK = 4;
inline constexpr int kMinMaxKEnv = 5;
inline constexpr int kMaxMaxKEnv = 15;
inline constexpr int kDefaultMaxK = 12;
inline constexpr int kAnchorMinN = 4;
inline constexpr int kAnchorMaxN = 6;
inline constexpr int kDefaultMtpPrefixCap = 3;
inline constexpr uint32_t kTableBuckets = 1u << 16;  // 65,536 * 8 B = 512 KiB host RAM
inline constexpr uint32_t kTableMask = kTableBuckets - 1u;
inline constexpr int32_t kEmptyPos = -1;

// Strict opt-in bool parser: true iff 1/on/true/yes (case-insensitive).
inline bool parse_bool_env(const char* raw) noexcept {
    if (!raw || raw[0] == '\0') return false;
    char buf[8];
    int n = 0;
    for (const char* p = raw; *p != '\0' && n < 7; ++p) {
        buf[n++] = static_cast<char>(std::tolower(static_cast<unsigned char>(*p)));
    }
    buf[n] = '\0';
    auto eq = [&](const char* lit) noexcept -> bool {
        int i = 0;
        while (i < n && lit[i] != '\0' && buf[i] == lit[i]) ++i;
        return i == n && lit[i] == '\0';
    };
    return eq("1") || eq("on") || eq("true") || eq("yes");
}

// Parse NEFON_SPECSPLICE_MAX_K strictly clamped into [5..15]; invalid/empty returns 12.
inline int parse_max_k_env(const char* raw) noexcept {
    if (!raw || raw[0] == '\0') return kDefaultMaxK;
    char* end = nullptr;
    const long v = std::strtol(raw, &end, 10);
    if (end == raw || (end && *end != '\0')) return kDefaultMaxK;
    if (v < kMinMaxKEnv) return kMinMaxKEnv;
    if (v > kMaxMaxKEnv) return kMaxMaxKEnv;
    return static_cast<int>(v);
}

enum class SpecSpliceSkipReason : uint8_t {
    None = 0,
    Disabled,
    GrammarOrSpecPackActive,
    ReturnLogprobs,
    BatchSlabMode,
    DeepConfActive,
    InGuestMode,
    PersistentEnabled,
    ForceToolActive,
    InsufficientVerifyM,
    InsufficientHeadroom,
    InvalidConfig,
};

inline constexpr const char* skip_reason_name(SpecSpliceSkipReason r) noexcept {
    switch (r) {
        case SpecSpliceSkipReason::None:                    return "none";
        case SpecSpliceSkipReason::Disabled:                return "disabled";
        case SpecSpliceSkipReason::GrammarOrSpecPackActive: return "grammar_or_spec_pack";
        case SpecSpliceSkipReason::ReturnLogprobs:          return "return_logprobs";
        case SpecSpliceSkipReason::BatchSlabMode:           return "batch_slab_mode";
        case SpecSpliceSkipReason::DeepConfActive:          return "deepconf_active";
        case SpecSpliceSkipReason::InGuestMode:             return "in_guest_mode";
        case SpecSpliceSkipReason::PersistentEnabled:      return "persistent_enabled";
        case SpecSpliceSkipReason::ForceToolActive:         return "force_tool_active";
        case SpecSpliceSkipReason::InsufficientVerifyM:     return "insufficient_verify_m";
        case SpecSpliceSkipReason::InsufficientHeadroom:    return "insufficient_headroom";
        case SpecSpliceSkipReason::InvalidConfig:           return "invalid_config";
    }
    return "unknown";
}

struct SpecSpliceConfig {
    bool enabled = false;
    int max_k = kDefaultMaxK;
    int min_k = kMinSpliceK;
    int min_anchor_n = kAnchorMinN;
    int max_anchor_n = kAnchorMaxN;
    int mtp_prefix_cap = kDefaultMtpPrefixCap;
    bool skip_mtp_on_strong_anchor = true;  // anchor_len >= 5 bypasses MTP draft GPU cost

    bool is_valid() const noexcept {
        return min_k >= kMinSpliceK &&
               max_k >= kMinMaxKEnv &&
               max_k <= kMaxMaxKEnv &&
               min_k <= max_k &&
               min_anchor_n >= kAnchorMinN &&
               max_anchor_n <= kAnchorMaxN &&
               min_anchor_n <= max_anchor_n &&
               mtp_prefix_cap >= 0 &&
               mtp_prefix_cap <= kDefaultMtpPrefixCap;
    }
};

struct SpecSpliceGateInput {
    bool enabled = false;
    bool grammar_or_spec_pack_active = false;
    bool return_logprobs = false;
    bool batch_slab_mode = false;
    bool deepconf_active = false;
    bool in_guest_mode = false;
    bool persistent_enabled = false;
    bool force_tool_active = false;
    int max_verify_m = 0;  // engine's safe maximum verify batch width M = K + 1
    int headroom_k = 0;    // min(chunk_cap, ctx_cap-pos-1, rem_toks-1, think_headroom-1)
    int max_k = kDefaultMaxK;
    int min_k = kMinSpliceK;
};

struct SpecSpliceGateResult {
    bool allowed = false;
    bool clamped_by_verify_m = false;
    int eff_max_k = 0;
    SpecSpliceSkipReason reason = SpecSpliceSkipReason::Disabled;
};

inline SpecSpliceGateResult evaluate_specsplice_gate(const SpecSpliceGateInput& in) noexcept {
    SpecSpliceGateResult out{};
    if (!in.enabled) {
        out.reason = SpecSpliceSkipReason::Disabled;
        return out;
    }
    if (in.min_k < kMinSpliceK || in.max_k < kMinMaxKEnv || in.max_k > kMaxMaxKEnv || in.min_k > in.max_k) {
        out.reason = SpecSpliceSkipReason::InvalidConfig;
        return out;
    }
    if (in.grammar_or_spec_pack_active) {
        out.reason = SpecSpliceSkipReason::GrammarOrSpecPackActive;
        return out;
    }
    if (in.return_logprobs) {
        out.reason = SpecSpliceSkipReason::ReturnLogprobs;
        return out;
    }
    if (in.batch_slab_mode) {
        out.reason = SpecSpliceSkipReason::BatchSlabMode;
        return out;
    }
    if (in.deepconf_active) {
        out.reason = SpecSpliceSkipReason::DeepConfActive;
        return out;
    }
    if (in.in_guest_mode) {
        out.reason = SpecSpliceSkipReason::InGuestMode;
        return out;
    }
    if (in.persistent_enabled) {
        out.reason = SpecSpliceSkipReason::PersistentEnabled;
        return out;
    }
    if (in.force_tool_active) {
        out.reason = SpecSpliceSkipReason::ForceToolActive;
        return out;
    }
    const int verify_max_k = in.max_verify_m - 1;
    if (verify_max_k < in.min_k) {
        out.reason = SpecSpliceSkipReason::InsufficientVerifyM;
        return out;
    }
    if (in.headroom_k < in.min_k) {
        out.reason = SpecSpliceSkipReason::InsufficientHeadroom;
        return out;
    }
    const int clamped_k = std::min({in.max_k, verify_max_k, in.headroom_k, kMaxMaxKEnv});
    out.allowed = (clamped_k >= in.min_k);
    out.clamped_by_verify_m = (verify_max_k < in.max_k);
    out.eff_max_k = clamped_k;
    out.reason = out.allowed ? SpecSpliceSkipReason::None : SpecSpliceSkipReason::InsufficientVerifyM;
    return out;
}

// Bounded O(1) n-gram hash-indexed suffix anchor table over prompt + generated history.
// Stores the 2 most recent end positions per 2/3/4-gram bucket (3 * 512 KiB host RAM,
// 0 per-step allocs). Supports exact anchor verification for n in [2..6].
class BoundedSuffixAnchorTable {
public:
    struct Slot2 {
        int32_t p0 = kEmptyPos;  // most recent end index (inclusive)
        int32_t p1 = kEmptyPos;  // second most recent end index
    };

    BoundedSuffixAnchorTable()
        : table_(kTableBuckets), table2_(kTableBuckets), table3_(kTableBuckets) {}

    void reset() noexcept {
        std::fill(table_.begin(), table_.end(), Slot2{});
        std::fill(table2_.begin(), table2_.end(), Slot2{});
        std::fill(table3_.begin(), table3_.end(), Slot2{});
        indexed_len_ = 0;
        last_prefix_len_ = 0;
        last_end_tok_ = 0;
    }

    size_t memory_bytes() const noexcept {
        return sizeof(*this) +
               (table_.capacity() + table2_.capacity() + table3_.capacity()) * sizeof(Slot2);
    }

    size_t indexed_len() const noexcept { return indexed_len_; }

    static inline uint32_t hash4(int64_t a, int64_t b, int64_t c, int64_t d) noexcept {
        uint64_t h = static_cast<uint64_t>(a) * 0x9E3779B97F4A7C15ULL;
        h ^= static_cast<uint64_t>(b) * 0xBF58476D1CE4E5B9ULL;
        h ^= static_cast<uint64_t>(c) * 0x94D049BB133111EBULL;
        h ^= static_cast<uint64_t>(d) * 0xD6E8FEB86659FD93ULL;
        h ^= h >> 30;
        h *= 0xBF58476D1CE4E5B9ULL;
        return static_cast<uint32_t>(h ^ (h >> 27)) & kTableMask;
    }
    static inline uint32_t hash3(int64_t a, int64_t b, int64_t c) noexcept {
        return hash4(a, b, c, 0);
    }
    static inline uint32_t hash2(int64_t a, int64_t b) noexcept {
        return hash4(a, b, 0, 0);
    }

    void sync(const int64_t* history, size_t n) noexcept {
        if (!history || n < 2) {
            if (n < indexed_len_) reset();
            return;
        }
        // Handle rollback/truncation or prefix replacement cleanly.
        if (n < indexed_len_) reset();
        if (indexed_len_ >= 2 && last_prefix_len_ > 0) {
            const size_t chk = last_prefix_len_ - 1u;
            if (chk >= n || history[chk] != last_end_tok_) reset();
        }
        // Index every new end position for all three supported n-gram widths.
        // The first position is 1 for a 2-gram, 2 for a 3-gram, and 3 for a
        // 4-gram; positions before those are not valid end positions.
        const size_t start = (indexed_len_ >= 2) ? indexed_len_ : 1u;
        for (size_t i = start; i < n; ++i) {
            if (i >= 1) {
                const uint32_t h = hash2(history[i - 1], history[i]);
                Slot2& s = table2_[h];
                if (s.p0 != static_cast<int32_t>(i)) {
                    s.p1 = s.p0;
                    s.p0 = static_cast<int32_t>(i);
                }
            }
            if (i >= 2) {
                const uint32_t h = hash3(history[i - 2], history[i - 1], history[i]);
                Slot2& s = table3_[h];
                if (s.p0 != static_cast<int32_t>(i)) {
                    s.p1 = s.p0;
                    s.p0 = static_cast<int32_t>(i);
                }
            }
            if (i >= 3) {
                const uint32_t h = hash4(history[i - 3], history[i - 2], history[i - 1], history[i]);
                Slot2& s = table_[h];
                if (s.p0 != static_cast<int32_t>(i)) {
                    s.p1 = s.p0;
                    s.p0 = static_cast<int32_t>(i);
                }
            }
        }
        indexed_len_ = n;
        last_prefix_len_ = n;
        last_end_tok_ = history[n - 1];
    }

    void sync(const std::vector<int64_t>& history) noexcept {
        sync(history.data(), history.size());
    }

    // Bounded O(1) lookup for the longest exact n-gram anchor match (n in
    // [min_anchor_n..max_anchor_n], subset of [2..6]) strictly prior to
    // history_len - 1, returning up to max_k continuation tokens.
    int query_longest_continuation(
        const int64_t* history,
        size_t hist_len,
        int min_anchor_n,
        int max_anchor_n,
        int max_k,
        int32_t* out_draft,
        int* out_anchor_len = nullptr,
        int* out_match_end_pos = nullptr) const noexcept
    {
        if (out_anchor_len) *out_anchor_len = 0;
        if (out_match_end_pos) *out_match_end_pos = kEmptyPos;
        if (!history || !out_draft || max_k <= 0) return 0;
        const int lo_n = std::clamp(min_anchor_n, 2, kAnchorMaxN);
        const int hi_n = std::clamp(max_anchor_n, lo_n, kAnchorMaxN);
        if (hist_len < static_cast<size_t>(lo_n)) return 0;

        const size_t tail = hist_len - 1u;
        const uint32_t h = lo_n == 2
            ? hash2(history[tail - 1], history[tail])
            : lo_n == 3
            ? hash3(history[tail - 2], history[tail - 1], history[tail])
            : hash4(history[tail - 3], history[tail - 2], history[tail - 1], history[tail]);
        const Slot2 slot = lo_n == 2 ? table2_[h] : lo_n == 3 ? table3_[h] : table_[h];
        const int32_t cands[2] = {slot.p0, slot.p1};

        int best_anchor = 0;
        int best_len = 0;
        int32_t best_pos = kEmptyPos;
        for (int ci = 0; ci < 2; ++ci) {
            const int32_t p = cands[ci];
            if (p < lo_n - 1) continue;
            const size_t pu = static_cast<size_t>(p);
            if (pu >= tail) continue;  // must strictly precede the live tail
            const size_t avail = tail - pu;
            if (avail == 0u) continue;
            // Verify exact anchor length up to hi_n in strict O(hi_n) time.
            const int max_chk = static_cast<int>(std::min<size_t>(
                static_cast<size_t>(hi_n), std::min(pu + 1u, hist_len)));
            int matched = 0;
            while (matched < max_chk && history[pu - static_cast<size_t>(matched)] ==
                                            history[tail - static_cast<size_t>(matched)]) {
                ++matched;
            }
            if (matched < lo_n) continue;
            // Prefer strictly longer anchor; on equal anchor length prefer longer continuation
            // (bounded by max_k), and on full tie keep the more recent position (ci == 0).
            const int cont_len = static_cast<int>(std::min<size_t>(avail, static_cast<size_t>(max_k)));
            if (matched > best_anchor ||
                (matched == best_anchor && cont_len > best_len)) {
                best_anchor = matched;
                best_len = cont_len;
                best_pos = p;
            }
        }
        if (best_len <= 0 || best_pos < 0) return 0;
        const size_t src = static_cast<size_t>(best_pos) + 1u;
        for (int i = 0; i < best_len; ++i) {
            out_draft[i] = static_cast<int32_t>(history[src + static_cast<size_t>(i)]);
        }
        if (out_anchor_len) *out_anchor_len = best_anchor;
        if (out_match_end_pos) *out_match_end_pos = best_pos;
        return best_len;
    }

private:
    std::vector<Slot2> table_;   // 4-gram table (legacy default)
    std::vector<Slot2> table2_;  // 2-gram table for min_anchor=2
    std::vector<Slot2> table3_;  // 3-gram table for min_anchor=3
    size_t indexed_len_ = 0;
    size_t last_prefix_len_ = 0;
    int64_t last_end_tok_ = 0;
};

// Optional adapter for querying any CompactTokenSAM-like automaton (e.g. hf::nemochonk::agspec::CompactTokenSAM)
// without introducing a header dependency.
template <typename SamT>
inline int query_sam_continuation_k12(
    const SamT& sam,
    const int32_t* ctx,
    size_t ctx_len,
    int min_anchor_n,
    int max_k,
    int32_t* out_draft,
    int* out_anchor_len = nullptr) noexcept
{
    if (out_anchor_len) *out_anchor_len = 0;
    if (!ctx || !out_draft || max_k <= 0 || ctx_len < static_cast<size_t>(std::max(1, min_anchor_n))) {
        return 0;
    }
    const auto m = sam.longest_suffix_match(ctx, ctx_len, 64);
    if (m.state <= 0 || m.len < min_anchor_n) return 0;
    const size_t k = sam.continuation(m.state, out_draft, static_cast<size_t>(std::min(max_k, kMaxMaxKEnv)));
    if (out_anchor_len) *out_anchor_len = m.len;
    return static_cast<int>(k);
}

struct SpecSplicePlan {
    bool applied = false;
    int draft_k = 0;
    int mtp_prefix_k = 0;
    int suffix_tail_k = 0;
    int anchor_len = 0;
    bool skipped_mtp = false;
    bool used_exact_anchor = false;
    std::array<int32_t, kMaxMaxKEnv> tokens{};
};

// Splice an optional MTP draft prefix (0..3 tokens) with an exact suffix continuation (length <= eff_max_k).
//   - If MTP draft is provided (mtp_k > 0):
//       * Counts leading token agreement p between mtp_draft and suf_draft.
//       * If p == 0 (MTP explicitly disagrees at token 0), fails closed (applied = false) so MTP keeps control.
//       * If p == mtp_k (full prefix agreement) OR (p >= 1 && anchor_len >= 5), splices
//         MTP[0..p-1] + Suffix[p..K-1] where K = min(eff_max_k, suf_k) in [min_k..eff_max_k].
//   - If no MTP draft is provided (mtp_k == 0):
//       * Accepts exact anchor hit (anchor_len >= min_anchor_n && suf_k >= min_k) directly,
//         bypassing MTP draft GPU cost (skipped_mtp = true).
inline SpecSplicePlan splice_mtp_and_suffix(
    const int32_t* mtp_draft,
    int mtp_k,
    const int32_t* suf_draft,
    int suf_k,
    int anchor_len,
    int min_k,
    int eff_max_k,
    int min_anchor_n = kAnchorMinN) noexcept
{
    SpecSplicePlan plan{};
    if (!suf_draft || suf_k <= 0 || min_k < kMinSpliceK) return plan;
    const int safe_max_k = std::min(eff_max_k, kMaxMaxKEnv);
    if (safe_max_k < min_k) return plan;
    if (anchor_len < min_anchor_n) return plan;
    const int target_k = std::min(suf_k, safe_max_k);
    if (target_k < min_k) return plan;

    if (mtp_draft && mtp_k > 0) {
        const int cmp_lim = std::min(mtp_k, target_k);
        int agree = 0;
        while (agree < cmp_lim && mtp_draft[agree] == suf_draft[agree]) {
            ++agree;
        }
        if (agree == 0) {
            return plan;  // Fail closed when MTP disagrees on token 0
        }
        if (agree < mtp_k && anchor_len < 5) {
            return plan;  // Weak 4-gram anchor requires full MTP prefix agreement
        }
        for (int i = 0; i < agree; ++i) plan.tokens[static_cast<size_t>(i)] = mtp_draft[i];
        for (int i = agree; i < target_k; ++i) plan.tokens[static_cast<size_t>(i)] = suf_draft[i];
        plan.applied = true;
        plan.draft_k = target_k;
        plan.mtp_prefix_k = agree;
        plan.suffix_tail_k = target_k - agree;
        plan.anchor_len = anchor_len;
        plan.skipped_mtp = false;
        plan.used_exact_anchor = false;
        return plan;
    }

    for (int i = 0; i < target_k; ++i) plan.tokens[static_cast<size_t>(i)] = suf_draft[i];
    plan.applied = true;
    plan.draft_k = target_k;
    plan.mtp_prefix_k = 0;
    plan.suffix_tail_k = target_k;
    plan.anchor_len = anchor_len;
    plan.skipped_mtp = true;
    plan.used_exact_anchor = true;
    return plan;
}

// ============================================================================
// Pure TVD=0 Reference Verification Helpers (greedy T=0 & coupled DICE T>0)
// ============================================================================

inline uint64_t splitmix64_next(uint64_t& x) noexcept {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

inline double uniform01_open(uint64_t& rng) noexcept {
    // Strictly in (0, 1) to avoid log(0) in Gumbel-Max.
    const uint64_t r = splitmix64_next(rng) >> 11;
    return (static_cast<double>(r) + 0.5) * (1.0 / 9007199254740992.0);
}

inline int32_t sample_gumbel_max_exact(
    const double* logits,
    int vocab_size,
    double temperature,
    uint64_t seed) noexcept
{
    uint64_t rng = seed;
    int32_t best_id = 0;
    double best_score = -std::numeric_limits<double>::infinity();
    const double inv_t = (temperature > 0.0) ? (1.0 / temperature) : 1.0;
    for (int v = 0; v < vocab_size; ++v) {
        const double u = uniform01_open(rng);
        const double g = -std::log(-std::log(u));
        const double s = logits[v] * inv_t + g;
        if (s > best_score) {
            best_score = s;
            best_id = static_cast<int32_t>(v);
        }
    }
    return best_id;
}

struct ExactVerifyOutcome {
    int accepted = 0;
    int32_t bonus_token = 0;
};

// Exact greedy (T=0) verification against target argmax[0..draft_k].
inline ExactVerifyOutcome verify_exact_greedy(
    const int32_t* draft,
    int draft_k,
    const int32_t* target_argmax) noexcept
{
    ExactVerifyOutcome out{};
    if (!target_argmax || draft_k < 0) return out;
    int a = 0;
    while (a < draft_k && draft && target_argmax[a] == draft[a]) {
        ++a;
    }
    out.accepted = a;
    out.bonus_token = target_argmax[a];
    return out;
}

// Exact coupled Gumbel-Max (DICE, T>0) verification: target and draft share round seed[i],
// accepting iff target_sample(seed[i]) == draft[i], guaranteeing 0-mismatch token identity
// against unaccelerated target Gumbel-Max sampling (TVD = 0 identically).
inline ExactVerifyOutcome verify_coupled_dice(
    const int32_t* draft,
    int draft_k,
    const double* const* target_logits_rows,
    int vocab_size,
    double temperature,
    const uint64_t* row_seeds) noexcept
{
    ExactVerifyOutcome out{};
    if (!target_logits_rows || !row_seeds || vocab_size <= 0 || draft_k < 0) return out;
    int a = 0;
    while (a < draft_k && draft) {
        const int32_t tgt = sample_gumbel_max_exact(
            target_logits_rows[a], vocab_size, temperature, row_seeds[a]);
        if (tgt != draft[a]) {
            out.accepted = a;
            out.bonus_token = tgt;
            return out;
        }
        ++a;
    }
    out.accepted = a;
    out.bonus_token = sample_gumbel_max_exact(
        target_logits_rows[a], vocab_size, temperature, row_seeds[a]);
    return out;
}

// Exact point-mass rejection sampling verification for arbitrary suffix drafts (T>0):
// accepts draft[i] with probability p_i(draft[i]); on first reject resamples from
// exact residual p_i(x) * 1_{x != draft[i]} / (1 - p_i(draft[i])) -> TVD = 0 identically.
inline ExactVerifyOutcome verify_point_mass_rejection(
    const int32_t* draft,
    int draft_k,
    const double* const* target_probs_rows,
    int vocab_size,
    uint64_t& rng) noexcept
{
    ExactVerifyOutcome out{};
    if (!target_probs_rows || vocab_size <= 0 || draft_k < 0) return out;
    auto sample_full = [&](const double* p) noexcept -> int32_t {
        const double u = static_cast<double>(splitmix64_next(rng) >> 11) * (1.0 / 9007199254740992.0);
        double c = 0.0;
        for (int v = 0; v < vocab_size; ++v) {
            c += p[v];
            if (u < c) return static_cast<int32_t>(v);
        }
        return static_cast<int32_t>(vocab_size - 1);
    };
    auto sample_residual = [&](const double* p, int32_t excl) noexcept -> int32_t {
        const double denom = 1.0 - p[excl];
        if (!(denom > 0.0)) return sample_full(p);
        const double u = (static_cast<double>(splitmix64_next(rng) >> 11) * (1.0 / 9007199254740992.0)) * denom;
        double c = 0.0;
        int32_t last_ok = 0;
        for (int v = 0; v < vocab_size; ++v) {
            if (v == excl) continue;
            last_ok = static_cast<int32_t>(v);
            c += p[v];
            if (u < c) return last_ok;
        }
        return last_ok;
    };
    int a = 0;
    while (a < draft_k && draft) {
        const int32_t d = draft[a];
        const double* p = target_probs_rows[a];
        const double pd = (d >= 0 && d < vocab_size) ? p[d] : 0.0;
        const double u = static_cast<double>(splitmix64_next(rng) >> 11) * (1.0 / 9007199254740992.0);
        if (u < pd) {
            ++a;
        } else {
            out.accepted = a;
            out.bonus_token = sample_residual(p, d);
            return out;
        }
    }
    out.accepted = a;
    out.bonus_token = sample_full(target_probs_rows[a]);
    return out;
}

// Isolated telemetry tracker (never touches EVICT planner EMAs).
struct SpecSpliceTracker {
    uint64_t steps = 0;
    uint64_t drafted_tokens = 0;
    uint64_t accepted_tokens = 0;
    uint64_t mtp_splices = 0;
    uint64_t anchor_hits = 0;
    uint64_t skipped_mtp_steps = 0;
    uint64_t clamped_steps = 0;
    uint64_t gate_rejected_steps = 0;
    int max_k_seen = 0;

    void reset() noexcept { *this = SpecSpliceTracker{}; }

    void record_outcome(const SpecSplicePlan& plan, int accepted, bool clamped) noexcept {
        if (!plan.applied) return;
        ++steps;
        drafted_tokens += static_cast<uint64_t>(std::max(0, plan.draft_k));
        accepted_tokens += static_cast<uint64_t>(std::clamp(accepted, 0, plan.draft_k));
        if (plan.used_exact_anchor) ++anchor_hits;
        else ++mtp_splices;
        if (plan.skipped_mtp) ++skipped_mtp_steps;
        if (clamped) ++clamped_steps;
        if (plan.draft_k > max_k_seen) max_k_seen = plan.draft_k;
    }

    double accept_rate() const noexcept {
        return (drafted_tokens > 0u)
            ? (static_cast<double>(accepted_tokens) / static_cast<double>(drafted_tokens))
            : 0.0;
    }

    double avg_k() const noexcept {
        return (steps > 0u)
            ? (static_cast<double>(drafted_tokens) / static_cast<double>(steps))
            : 0.0;
    }
};

}  // namespace specsplice_k12
}  // namespace nemochonk
}  // namespace hf
