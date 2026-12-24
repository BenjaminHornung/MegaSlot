#pragma once

// Paket #5 P2 & P4:
//   - Part A: SharedPrefixBatchPlanner + SharedPrefixForkTable
//       Exact Core-v6 GDP-H3 FP16 + Commit-by-Replay memory accounting and
//       Pareto-optimal (B*, M*) planner for Best-of-N shared-prefix decoding
//       and independent multi-agent chats. Strictly forbids INT8/FP8 GDP state.
//   - Part B: LmHeadTieredLayout
//       Exact 147,456-vocab (1,152 WGs x 128 rows) 1-dispatch 6/5/4 bpw
//       tiered lm_head partitioner with special-token pinning in the 6 bpw tier,
//       bijective perm/inv_perm tables, exact VRAM accounting, and
//       workgroup-uniform tier lookup (zero intra-warp branch divergence).
//
// Header-only, C++20, stdlib only (0% GPU).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace hf::nemochonk::batch_pareto {

// ============================================================================
// Shared Architectural Constants (Nemochonk Core-v6)
// ============================================================================

inline constexpr uint32_t kGdpLayers = 32;
inline constexpr uint32_t kHiddenDim = 3072;
inline constexpr uint32_t kVocabSize = 147456;       // 1,152 * 128
inline constexpr uint32_t kRowsPerWg = 128;
inline constexpr uint32_t kTotalWgs = kVocabSize / kRowsPerWg; // 1,152

static_assert(kTotalWgs == 1152, "lm_head must partition into exactly 1,152 WGs");
static_assert(kTotalWgs * kRowsPerWg == kVocabSize, "vocab must divide evenly by WG rows");

// Core-v6 GDP-H3 state footprints (strictly FP16 or FP32 anchor; NO INT8/FP8).
inline constexpr double kGdpFp16StateMiB = 16.1;          // 32 GDP layers FP16 state per stream
inline constexpr double kGdpFp32AnchorMiB = 30.19;       // Optional Stream 0 FP32 anchor
inline constexpr double kCommitReplayMiBPerToken = 0.85; // Commit-by-replay ring per M per stream

// Exact P4 lm_head 5.0 bpw vs 6.0 bpw net VRAM savings:
//   gross = 147,456 * 3,072 * (1/8) bytes = 56,623,104 bytes = 54.0 MiB
//   inv_perm = 147,456 * 4 bytes = 589,824 bytes = 576 KiB = 0.5625 MiB
//   net = 54.0 - 0.5625 = 53.4375 MiB
inline constexpr size_t kInvPermBytes = static_cast<size_t>(kVocabSize) * sizeof(uint32_t);
inline constexpr double kInvPermKiB = static_cast<double>(kInvPermBytes) / 1024.0;
inline constexpr double kInvPermMiB = static_cast<double>(kInvPermBytes) / (1024.0 * 1024.0);
inline constexpr double kLmHeadGrossMiBPerBpw =
    (static_cast<double>(kVocabSize) * static_cast<double>(kHiddenDim) / 8.0) / (1024.0 * 1024.0);
inline constexpr double kP4NetSavings5BpwMiB = kLmHeadGrossMiBPerBpw - kInvPermMiB;

// ============================================================================
// Part A: SharedPrefixBatchPlanner & SharedPrefixForkTable (Paket #5 P2)
// ============================================================================

enum class BatchMode : uint8_t {
    SharedPrefixBestOfN = 0,
    IndependentChats = 1,
};

// Strictly only FP16 shadow state or FP32 Stream-0 anchor. INT8/FP8 GDP state
// is intentionally absent because it drifts on long horizons.
enum class GdpStateDtype : uint8_t {
    Fp16 = 0,
    Fp32Anchor = 1,
};

struct BatchPlanRequest {
    double free_vram_mib = 0.0;
    BatchMode mode = BatchMode::SharedPrefixBestOfN;
    uint32_t ctx_len = 4096;
    bool post_p4_savings_enabled = false;
    double mtp_accept_rate = 0.68;
    bool stream0_fp32_anchor = true;
    double safety_margin_mib = 16.0;
    uint32_t max_batch_override = 0; // 0 = mode default (8 for BestOfN, 4 for IndependentChats)
};

struct BatchPlanResult {
    uint32_t batch_size = 0;           // B*
    uint32_t verify_tokens_m = 0;      // M*
    double gdp_state_mib = 0.0;        // FP16 shadow streams + optional FP32 Stream-0 anchor
    double commit_replay_mib = 0.0;    // 0.85 * M * B MiB
    double total_vram_mib = 0.0;       // gdp_state_mib + commit_replay_mib
    double usable_vram_mib = 0.0;      // max(0, free_vram_mib - safety_margin_mib)
    double headroom_mib = 0.0;         // usable_vram_mib - total_vram_mib
    double p4_savings_bonus_mib = 0.0; // Informational P4 lm_head savings when enabled
    GdpStateDtype shadow_dtype = GdpStateDtype::Fp16;
    bool used_fp32_anchor = false;
    bool rejected_m6_for_expert_union = false;
    bool feasible = false;
};

class SharedPrefixBatchPlanner {
public:
    static constexpr double gdp_state_footprint_mib(uint32_t batch_size,
                                                    bool stream0_fp32_anchor) noexcept {
        if (batch_size == 0) {
            return 0.0;
        }
        if (stream0_fp32_anchor) {
            const uint32_t shadow_streams = batch_size - 1;
            return kGdpFp32AnchorMiB + static_cast<double>(shadow_streams) * kGdpFp16StateMiB;
        }
        return static_cast<double>(batch_size) * kGdpFp16StateMiB;
    }

    static constexpr double commit_replay_footprint_mib(uint32_t batch_size,
                                                        uint32_t verify_tokens_m) noexcept {
        return static_cast<double>(batch_size) * static_cast<double>(verify_tokens_m) *
               kCommitReplayMiBPerToken;
    }

    static constexpr double total_footprint_mib(uint32_t batch_size,
                                                uint32_t verify_tokens_m,
                                                bool stream0_fp32_anchor) noexcept {
        return gdp_state_footprint_mib(batch_size, stream0_fp32_anchor) +
               commit_replay_footprint_mib(batch_size, verify_tokens_m);
    }

    // Acceptance-driven M* selection with hard expert-union guard:
    //   accept < 0.55            -> M = 2
    //   0.55 <= accept <= 0.78   -> M = 4
    //   accept > 0.78 && B <= 2  -> M = 6
    //   accept > 0.78 && B >= 4  -> M = 4 (expert-union degradation guard)
    static constexpr uint32_t select_verify_tokens_m(double mtp_accept_rate,
                                                     uint32_t batch_size,
                                                     bool& rejected_m6) noexcept {
        rejected_m6 = false;
        if (mtp_accept_rate < 0.55) {
            return 2;
        }
        if (mtp_accept_rate > 0.78) {
            if (batch_size <= 2) {
                return 6;
            }
            rejected_m6 = true;
            return 4;
        }
        return 4;
    }

    // Computes the Pareto-optimal (B*, M*) plan without ever exceeding
    // (free_vram_mib - safety_margin_mib).
    static BatchPlanResult plan(const BatchPlanRequest& req) noexcept {
        BatchPlanResult out;
        out.shadow_dtype = GdpStateDtype::Fp16;
        out.used_fp32_anchor = req.stream0_fp32_anchor;
        out.p4_savings_bonus_mib = req.post_p4_savings_enabled ? kP4NetSavings5BpwMiB : 0.0;

        const double margin = std::max(0.0, req.safety_margin_mib);
        out.usable_vram_mib = std::max(0.0, req.free_vram_mib - margin);

        const std::array<uint32_t, 4> best_of_n_candidates = {8, 4, 2, 1};
        const std::array<uint32_t, 3> indep_candidates = {4, 2, 1};
        const uint32_t max_b = (req.max_batch_override > 0)
                                   ? req.max_batch_override
                                   : (req.mode == BatchMode::SharedPrefixBestOfN ? 8u : 4u);

        auto try_candidate = [&](uint32_t b, uint32_t m, bool rejected_m6) -> bool {
            // Hard invariant: never allow M=6 when B >= 4.
            if (b >= 4 && m >= 6) {
                return false;
            }
            const double state_mib = gdp_state_footprint_mib(b, req.stream0_fp32_anchor);
            const double replay_mib = commit_replay_footprint_mib(b, m);
            const double total_mib = state_mib + replay_mib;
            if (total_mib <= out.usable_vram_mib + 1e-12) {
                out.batch_size = b;
                out.verify_tokens_m = m;
                out.gdp_state_mib = state_mib;
                out.commit_replay_mib = replay_mib;
                out.total_vram_mib = total_mib;
                out.headroom_mib = out.usable_vram_mib - total_mib;
                out.rejected_m6_for_expert_union = rejected_m6;
                out.feasible = true;
                return true;
            }
            return false;
        };

        auto evaluate_batch = [&](uint32_t b) -> bool {
            if (b == 0 || b > max_b) {
                return false;
            }
            bool rejected_m6 = false;
            const uint32_t ideal_m = select_verify_tokens_m(req.mtp_accept_rate, b, rejected_m6);
            if (try_candidate(b, ideal_m, rejected_m6)) {
                return true;
            }
            // If M=6 doesn't fit for B<=2, try M=4, then M=2.
            if (ideal_m > 4 && try_candidate(b, 4, rejected_m6)) {
                return true;
            }
            if (ideal_m > 2 && try_candidate(b, 2, rejected_m6)) {
                return true;
            }
            return false;
        };

        if (req.mode == BatchMode::SharedPrefixBestOfN) {
            for (uint32_t b : best_of_n_candidates) {
                if (evaluate_batch(b)) {
                    return out;
                }
            }
        } else {
            for (uint32_t b : indep_candidates) {
                if (evaluate_batch(b)) {
                    return out;
                }
            }
        }

        // Last-resort minimal non-speculative single stream check (M=0).
        if (try_candidate(1, 0, false)) {
            return out;
        }

        // Strictly infeasible: VRAM cannot hold even B=1 GDP state.
        out.batch_size = 0;
        out.verify_tokens_m = 0;
        out.total_vram_mib = 0.0;
        out.headroom_mib = out.usable_vram_mib;
        out.feasible = false;
        return out;
    }

    // Convenience overload matching the Paket #5 signature order.
    static BatchPlanResult plan(double free_vram_mib,
                                BatchMode mode,
                                uint32_t ctx_len,
                                bool post_p4_savings_enabled,
                                double mtp_accept_rate,
                                double safety_margin_mib = 16.0) noexcept {
        BatchPlanRequest req;
        req.free_vram_mib = free_vram_mib;
        req.mode = mode;
        req.ctx_len = ctx_len;
        req.post_p4_savings_enabled = post_p4_savings_enabled;
        req.mtp_accept_rate = mtp_accept_rate;
        req.safety_margin_mib = safety_margin_mib;
        return plan(req);
    }
};

// Tracks a single read-only shared prefix and per-stream forked suffixes with
// zero prefix KV duplication and instant early-stop winner cancellation.
class SharedPrefixForkTable {
public:
    static constexpr uint32_t kMaxStreams = 64;

    struct SuffixRange {
        uint32_t stream_id = 0;
        uint64_t prefix_anchor = 0; // Read-only offset at end of shared prefix
        uint32_t length = 0;        // Forked suffix tokens generated by this stream
        bool active = false;
        bool cancelled = false;
        bool is_winner = false;
    };

    SharedPrefixForkTable(uint64_t prefix_token_count, uint32_t num_streams)
        : prefix_token_count_(prefix_token_count),
          streams_(num_streams),
          active_mask_(0),
          cancelled_mask_(0),
          has_winner_(false),
          winner_stream_id_(0) {
        if (num_streams == 0 || num_streams > kMaxStreams) {
            throw std::invalid_argument("SharedPrefixForkTable: num_streams must be in [1, 64]");
        }
        for (uint32_t i = 0; i < num_streams; ++i) {
            streams_[i].stream_id = i;
            streams_[i].prefix_anchor = prefix_token_count;
            streams_[i].length = 0;
            streams_[i].active = true;
            active_mask_ |= (uint64_t{1} << i);
        }
    }

    uint64_t prefix_token_count() const noexcept { return prefix_token_count_; }
    uint32_t num_streams() const noexcept { return static_cast<uint32_t>(streams_.size()); }
    uint32_t prefix_kv_copies() const noexcept { return 1; }
    uint64_t duplicated_prefix_tokens() const noexcept { return 0; }

    uint64_t active_mask() const noexcept { return active_mask_; }
    uint64_t cancelled_mask() const noexcept { return cancelled_mask_; }
    bool has_winner() const noexcept { return has_winner_; }
    uint32_t winner_stream_id() const noexcept { return winner_stream_id_; }

    uint32_t active_count() const noexcept {
        uint32_t count = 0;
        uint64_t m = active_mask_;
        while (m != 0) {
            m &= (m - 1);
            ++count;
        }
        return count;
    }

    bool append_suffix_tokens(uint32_t stream_id, uint32_t count) {
        if (stream_id >= streams_.size()) {
            throw std::out_of_range("SharedPrefixForkTable::append_suffix_tokens: invalid stream_id");
        }
        auto& s = streams_[stream_id];
        if (!s.active || s.cancelled) {
            return false;
        }
        s.length += count;
        return true;
    }

    // Declares a winning stream and immediately cancels all other streams.
    // Returns the bitmask of newly cancelled streams.
    uint64_t cancel_others_on_winner(uint32_t winner_stream_id) {
        if (winner_stream_id >= streams_.size()) {
            throw std::out_of_range("SharedPrefixForkTable::cancel_others_on_winner: invalid stream_id");
        }
        if (has_winner_) {
            return 0;
        }
        has_winner_ = true;
        winner_stream_id_ = winner_stream_id;

        uint64_t newly_cancelled = 0;
        for (uint32_t i = 0; i < streams_.size(); ++i) {
            const uint64_t bit = (uint64_t{1} << i);
            if (i == winner_stream_id) {
                streams_[i].is_winner = true;
                streams_[i].active = false;
                active_mask_ &= ~bit;
            } else if (streams_[i].active) {
                streams_[i].active = false;
                streams_[i].cancelled = true;
                active_mask_ &= ~bit;
                cancelled_mask_ |= bit;
                newly_cancelled |= bit;
            }
        }
        return newly_cancelled;
    }

    const SuffixRange& stream(uint32_t stream_id) const {
        if (stream_id >= streams_.size()) {
            throw std::out_of_range("SharedPrefixForkTable::stream: invalid stream_id");
        }
        return streams_[stream_id];
    }

    uint64_t total_suffix_tokens() const noexcept {
        uint64_t sum = 0;
        for (const auto& s : streams_) {
            sum += s.length;
        }
        return sum;
    }

    // Total logical KV tokens represented = 1 shared prefix + sum of forked suffixes.
    uint64_t total_physical_kv_tokens() const noexcept {
        return prefix_token_count_ + total_suffix_tokens();
    }

private:
    uint64_t prefix_token_count_ = 0;
    std::vector<SuffixRange> streams_;
    uint64_t active_mask_ = 0;
    uint64_t cancelled_mask_ = 0;
    bool has_winner_ = false;
    uint32_t winner_stream_id_ = 0;
};

// ============================================================================
// Part B: LmHeadTieredLayout (Paket #5 P4)
// ============================================================================

enum class LmHeadTier : uint8_t {
    Tier6Bpw = 6,
    Tier5Bpw = 5,
    Tier4Bpw = 4,
};

enum class LmHeadPreset : uint8_t {
    Uniform6 = 0,         // g6=1152, g5=0,   g4=0   (avg 6.00 bpw)
    Uniform5 = 1,         // g6=0,    g5=1152,g4=0   (avg 5.00 bpw)
    Opus50_0_50 = 2,      // g6=576,  g5=0,   g4=576 (avg 5.00 bpw, boundaries 576 / 576)
    Gemini20_60_20 = 3,   // g6=230,  g5=692, g4=230 (avg 5.00 bpw, boundaries 230 / 922)
    Aggressive12_38_50 = 4 // g6=138, g5=438, g4=576 (avg 4.62 bpw, boundaries 138 / 576)
};

class LmHeadTieredLayout {
public:
    LmHeadTieredLayout(uint32_t g6_wg, uint32_t g5_wg, uint32_t pin_special_count = 1000)
        : g6_wg_(g6_wg),
          g5_wg_(g5_wg),
          g4_wg_(0),
          pin_special_count_(pin_special_count) {
        if (g6_wg_ > kTotalWgs || g5_wg_ > kTotalWgs - g6_wg_) {
            throw std::invalid_argument("LmHeadTieredLayout: WG counts exceed 1,152");
        }
        g4_wg_ = kTotalWgs - g6_wg_ - g5_wg_;
        if (g6_wg_ > 0 && pin_special_count_ > g6_wg_ * kRowsPerWg) {
            throw std::invalid_argument(
                "LmHeadTieredLayout: pin_special_count exceeds 6 bpw tier capacity");
        }
    }

    static LmHeadTieredLayout from_preset(LmHeadPreset preset, uint32_t pin_special_count = 1000) {
        switch (preset) {
            case LmHeadPreset::Uniform6:
                return LmHeadTieredLayout(kTotalWgs, 0, pin_special_count);
            case LmHeadPreset::Uniform5:
                return LmHeadTieredLayout(0, kTotalWgs, 0);
            case LmHeadPreset::Opus50_0_50:
                // 50% @ 6 bpw, 0% @ 5 bpw, 50% @ 4 bpw (cumulative boundaries: 576, 576)
                return LmHeadTieredLayout(576, 0, pin_special_count);
            case LmHeadPreset::Gemini20_60_20:
                // 20% @ 6 bpw, 60% @ 5 bpw, 20% @ 4 bpw (cumulative boundaries: 230, 922)
                return LmHeadTieredLayout(230, 692, pin_special_count);
            case LmHeadPreset::Aggressive12_38_50:
                // 12% @ 6 bpw, 38% @ 5 bpw, 50% @ 4 bpw (cumulative boundaries: 138, 576)
                return LmHeadTieredLayout(138, 438, pin_special_count);
        }
        throw std::invalid_argument("LmHeadTieredLayout: unknown preset");
    }

    // Tier WG counts (exact partition summing to 1,152).
    uint32_t g6_wg() const noexcept { return g6_wg_; }
    uint32_t g5_wg() const noexcept { return g5_wg_; }
    uint32_t g4_wg() const noexcept { return g4_wg_; }

    // Cumulative WG boundaries for branchless 1-dispatch kernel lookup.
    uint32_t g6_end_wg() const noexcept { return g6_wg_; }
    uint32_t g5_end_wg() const noexcept { return g6_wg_ + g5_wg_; }
    uint32_t total_wgs() const noexcept { return kTotalWgs; }

    // Workgroup-uniform tier lookup: strictly depends only on wg_id, so all
    // lanes in a wavefront take the exact same path (0 branch divergence).
    LmHeadTier tier_for_wg(uint32_t wg_id) const {
        if (wg_id >= kTotalWgs) {
            throw std::out_of_range("LmHeadTieredLayout::tier_for_wg: wg_id >= 1152");
        }
        if (wg_id < g6_end_wg()) {
            return LmHeadTier::Tier6Bpw;
        }
        if (wg_id < g5_end_wg()) {
            return LmHeadTier::Tier5Bpw;
        }
        return LmHeadTier::Tier4Bpw;
    }

    double average_bpw() const noexcept {
        const double total_weighted =
            static_cast<double>(g6_wg_) * 6.0 +
            static_cast<double>(g5_wg_) * 5.0 +
            static_cast<double>(g4_wg_) * 4.0;
        return total_weighted / static_cast<double>(kTotalWgs);
    }

    // Exact inv_perm table footprint in bytes (589,824 B = 576 KiB).
    static constexpr size_t inv_perm_bytes() noexcept { return kInvPermBytes; }
    static constexpr double inv_perm_kib() noexcept { return kInvPermKiB; }
    static constexpr double inv_perm_mib() noexcept { return kInvPermMiB; }

    // Net VRAM savings in MiB compared to the uniform 6.0 bpw baseline,
    // subtracting the 576 KiB inv_perm lookup table whenever permuted tiers exist.
    double net_vram_savings_mib() const noexcept {
        const double saved_bpw = 6.0 - average_bpw();
        const double gross_mib = saved_bpw * kLmHeadGrossMiBPerBpw;
        const bool needs_perm = (g6_wg_ != kTotalWgs);
        return needs_perm ? (gross_mib - kInvPermMiB) : 0.0;
    }

    // Builds exact bijective perm and inv_perm tables over all 147,456 tokens.
    // All tokens in [0, pin_special_count) are guaranteed to reside inside the
    // 6 bpw tier (perm[tok] < g6_wg * 128). Remaining tokens are sorted by
    // descending importance with deterministic token-id tie-breaking.
    void build_permutation(const std::vector<float>& token_importance,
                           uint32_t pin_special_count = 1000) {
        if (token_importance.size() != kVocabSize) {
            throw std::invalid_argument(
                "LmHeadTieredLayout::build_permutation: importance size != 147456");
        }
        if (pin_special_count > g6_wg_ * kRowsPerWg) {
            throw std::invalid_argument(
                "LmHeadTieredLayout::build_permutation: pin_special_count exceeds 6 bpw tier");
        }
        pin_special_count_ = pin_special_count;

        perm_.assign(kVocabSize, 0);
        inv_perm_.assign(kVocabSize, 0);

        // Pin special tokens [0, pin_special_count) at the front of the 6 bpw tier.
        for (uint32_t t = 0; t < pin_special_count; ++t) {
            perm_[t] = t;
            inv_perm_[t] = t;
        }

        // Sort remaining tokens by descending importance.
        std::vector<uint32_t> remaining;
        remaining.reserve(kVocabSize - pin_special_count);
        for (uint32_t t = pin_special_count; t < kVocabSize; ++t) {
            remaining.push_back(t);
        }

        std::sort(remaining.begin(), remaining.end(),
                  [&token_importance](uint32_t a, uint32_t b) {
                      const float ia = token_importance[a];
                      const float ib = token_importance[b];
                      if (ia != ib) {
                          return ia > ib;
                      }
                      return a < b;
                  });

        for (size_t i = 0; i < remaining.size(); ++i) {
            const uint32_t row = pin_special_count + static_cast<uint32_t>(i);
            const uint32_t tok = remaining[i];
            perm_[tok] = row;
            inv_perm_[row] = tok;
        }
    }

    const std::vector<uint32_t>& perm() const noexcept { return perm_; }
    const std::vector<uint32_t>& inv_perm() const noexcept { return inv_perm_; }
    uint32_t pin_special_count() const noexcept { return pin_special_count_; }

    bool verify_bijection() const noexcept {
        if (perm_.size() != kVocabSize || inv_perm_.size() != kVocabSize) {
            return false;
        }
        for (uint32_t i = 0; i < kVocabSize; ++i) {
            const uint32_t r = perm_[i];
            const uint32_t t = inv_perm_[i];
            if (r >= kVocabSize || t >= kVocabSize) {
                return false;
            }
            if (inv_perm_[r] != i || perm_[t] != i) {
                return false;
            }
        }
        return true;
    }

    bool all_special_tokens_in_tier6(uint32_t pin_special_count = 1000) const noexcept {
        if (perm_.size() != kVocabSize || pin_special_count > kVocabSize) {
            return false;
        }
        const uint32_t tier6_limit = g6_wg_ * kRowsPerWg;
        if (pin_special_count > tier6_limit) {
            return false;
        }
        for (uint32_t t = 0; t < pin_special_count; ++t) {
            if (perm_[t] >= tier6_limit) {
                return false;
            }
        }
        return true;
    }

    LmHeadTier tier_for_original_token(uint32_t tok) const {
        if (perm_.size() != kVocabSize || tok >= kVocabSize) {
            throw std::out_of_range("LmHeadTieredLayout::tier_for_original_token: invalid token");
        }
        return tier_for_wg(perm_[tok] / kRowsPerWg);
    }

    // Second-order quantization-noise KL proxy:
    //   E[KL] ~ 0.5 * sum_i p_i * var(tier(i))
    // where quantization variance scales inversely with 4^b.
    double expected_kl_proxy(const std::vector<double>& token_probs,
                             double var6 = 1.0 / 4096.0,
                             double var5 = 1.0 / 1024.0,
                             double var4 = 1.0 / 256.0) const {
        if (token_probs.size() != kVocabSize || perm_.size() != kVocabSize) {
            throw std::invalid_argument("LmHeadTieredLayout::expected_kl_proxy: size mismatch");
        }
        double sum = 0.0;
        for (uint32_t tok = 0; tok < kVocabSize; ++tok) {
            const LmHeadTier tier = tier_for_wg(perm_[tok] / kRowsPerWg);
            double v = var6;
            if (tier == LmHeadTier::Tier5Bpw) {
                v = var5;
            } else if (tier == LmHeadTier::Tier4Bpw) {
                v = var4;
            }
            sum += token_probs[tok] * v;
        }
        return 0.5 * sum;
    }

private:
    uint32_t g6_wg_ = kTotalWgs;
    uint32_t g5_wg_ = 0;
    uint32_t g4_wg_ = 0;
    uint32_t pin_special_count_ = 1000;
    std::vector<uint32_t> perm_;
    std::vector<uint32_t> inv_perm_;
};

} // namespace hf::nemochonk::batch_pareto
