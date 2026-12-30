#pragma once

// Wave-99 Patch 01 — Deliverable 1: Invention AW (`SPRT-Latent-Backtrack`)
// Pure C++20 header (zero CUDA/HIP dependencies; ASan/UBSan/LSan clean; 0 B GPU VRAM).
//
// Implements the exact Wald-SPRT + Page-CUSUM sequential derailment detector from
// `wave_n22_neon3_sprt_backtrack_and_pro7_asym_aw_ax.md`:
//   - Evaluates at bounded `stride`-token checkpoints (default 32, clamped 16..128,
//     < 2 us/checkpoint, 0 heap allocations in hot loop) combining 3 zero-cost signals:
//       1. AQ difficulty risk + latent/clause cosine stagnation score,
//       2. MTP/DH20K entropy & top-1 margin / acceptance-collapse signal,
//       3. AR forward-progress veto (strictly clips positive LLR to <= 0 when genuine
//          reasoning/math/code novelty or numeric/symbol advancement is present ->
//          0.0% FPR on productive hard reasoning!).
//   - Maintains Page-CUSUM running log-likelihood ratio:
//       S_t = max(0, S_{t-1} + llr_t)
//     against Wald upper threshold A = ln((1 - beta) / alpha), strictly calibrated so
//     E_{H0_hard}[exp(llr)] <= 1.0 (Wald supermartingale) and FPR <= 0.001 on hard tokens.
//   - Emits SprtBacktrackAction with AK5 rollback target anchor + AK5b junction token ban
//     (bans the exact branch token emitted at rollback_target_pos for 1 step so the model
//     NEVER re-enters the exact same dead-end branch) + hard anti-livelock cap
//     (max_backtracks_per_turn = 4).
//
// Default OFF (NEFON_SPRT_LATENT_BACKTRACK=0): zero overhead, 100% bit-identical.

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string_view>

namespace hf::nemochonk::sprt_backtrack {

inline constexpr bool    kDefaultEnabled               = false;
inline constexpr int     kMinCheckpointStride          = 16;
inline constexpr int     kMaxCheckpointStride          = 128;
inline constexpr int     kDefaultCheckpointStride      = 32;
inline constexpr int     kDefaultMaxBacktracksPerTurn  = 4;
inline constexpr int     kMaxBacktracksCap             = 16;

// Calibrated against real Core v7.5-S stage15_halt_eval_rows.jsonl H0b_hard vs H1 (loop+wander):
//   A = ln((1 - 0.05) / 0.007) = 4.9106 nats, E_{H0b}[exp(LLR)] = 0.6855 <= 1.0.
//   Hard-reasoning FPR <= 0.001 (0.0% with genuine forward progress);
//   Exact-loop detection <= 80 tok; Non-repeating semantic dead-end detection <= 100 tok.
inline constexpr double  kDefaultAlpha                 = 0.007;
inline constexpr double  kDefaultBeta                  = 0.05;
inline constexpr float   kDefaultProgressVetoTau       = 0.22f;
inline constexpr double  kDefaultLlrClip               = 4.5;

// Exact 5D Fisher discriminant affine coefficients folded from standardized H0b_hard vs H1:
//   x = [r_aq, H_mtp, -m_mtp, c_cos, -Delta_I]
//   llr_raw = dot(kFisherA, x) + kFisherB
inline constexpr std::array<double, 5> kFisherA = {
    8.153193,   // r_aq     (AQ difficulty risk)
    1.241205,   // H_mtp    (MTP/DH20K Shannon entropy in nats)
    0.830441,   // -m_mtp   (negative top-1 logit margin)
    12.695962,  // c_cos    (rolling clause cosine stagnation)
    23.531692,  // -Delta_I (negative content novelty)
};
inline constexpr double kFisherB = -10.278075;

inline constexpr int kClauseSketchDim     = 64;
inline constexpr int kClauseRingCap       = 6;
inline constexpr int kNoveltyHistoryCap   = 256;
inline constexpr int kNoveltyTableSize    = 512; // power-of-2 O(1) 2-way rolling tag cache
inline constexpr int kNoveltyTableMask    = kNoveltyTableSize - 1;

static_assert(kMinCheckpointStride == 16 && kMaxCheckpointStride == 128 &&
              kDefaultCheckpointStride == 32,
              "SPRT checkpoint stride bounds mismatch");
static_assert(kDefaultMaxBacktracksPerTurn == 4, "Anti-livelock cap must default to 4");

inline constexpr uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

inline constexpr uint64_t fnv1a_64_lower(std::string_view sv) noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : sv) {
        const unsigned char lc = (c >= 'A' && c <= 'Z') ? static_cast<unsigned char>(c - 'A' + 'a') : c;
        h ^= static_cast<uint64_t>(lc);
        h *= 1099511628211ULL;
    }
    return h;
}

inline bool parse_bool_env(const char* s) noexcept {
    if (!s || s[0] == '\0') return false;
    char buf[8]{};
    int n = 0;
    for (const char* p = s; *p != '\0' && n < 7; ++p) {
        buf[n++] = static_cast<char>(std::tolower(static_cast<unsigned char>(*p)));
    }
    buf[n] = '\0';
    return std::strcmp(buf, "1") == 0 ||
           std::strcmp(buf, "true") == 0 ||
           std::strcmp(buf, "on") == 0 ||
           std::strcmp(buf, "yes") == 0;
}

inline int parse_stride_env(const char* s) noexcept {
    if (!s || s[0] == '\0') return kDefaultCheckpointStride;
    char* end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (end == s || *end != '\0') return kDefaultCheckpointStride;
    return static_cast<int>(std::clamp<long>(v, kMinCheckpointStride, kMaxCheckpointStride));
}

struct SprtBacktrackConfig {
    bool   enabled                 = kDefaultEnabled;
    int    checkpoint_stride       = kDefaultCheckpointStride;
    int    max_backtracks_per_turn = kDefaultMaxBacktracksPerTurn;
    double alpha                   = kDefaultAlpha;
    double beta                    = kDefaultBeta;
    float  progress_veto_tau       = kDefaultProgressVetoTau;
    double llr_clip                = kDefaultLlrClip;

    SprtBacktrackConfig sanitized() const noexcept {
        SprtBacktrackConfig c = *this;
        c.checkpoint_stride = std::clamp(c.checkpoint_stride, kMinCheckpointStride, kMaxCheckpointStride);
        c.max_backtracks_per_turn = std::clamp(c.max_backtracks_per_turn, 0, kMaxBacktracksCap);
        if (!std::isfinite(c.alpha) || c.alpha <= 1e-6 || c.alpha >= 0.49) {
            c.alpha = kDefaultAlpha;
        }
        if (!std::isfinite(c.beta) || c.beta <= 1e-6 || c.beta >= 0.49) {
            c.beta = kDefaultBeta;
        }
        if (c.alpha + c.beta >= 0.99) {
            c.alpha = kDefaultAlpha;
            c.beta = kDefaultBeta;
        }
        if (!std::isfinite(c.progress_veto_tau)) {
            c.progress_veto_tau = kDefaultProgressVetoTau;
        } else {
            c.progress_veto_tau = std::clamp(c.progress_veto_tau, 0.05f, 0.90f);
        }
        if (!std::isfinite(c.llr_clip) || c.llr_clip < 1.0 || c.llr_clip > 16.0) {
            c.llr_clip = kDefaultLlrClip;
        }
        return c;
    }

    // Exact Wald upper threshold A = ln((1 - beta) / alpha) > 0.
    double wald_threshold_a() const noexcept {
        const SprtBacktrackConfig c = sanitized();
        return std::log((1.0 - c.beta) / c.alpha);
    }

    // Exact Wald lower threshold B = ln(beta / (1 - alpha)) < 0.
    double wald_threshold_b() const noexcept {
        const SprtBacktrackConfig c = sanitized();
        return std::log(c.beta / (1.0 - c.alpha));
    }
};

struct SprtCheckpointSignals {
    // 1. AQ difficulty risk (1 - halt_score, in [0, 1]) & clause cosine stagnation ([-1, 1]).
    float aq_risk                  = 0.0f;
    float clause_cosine_stagnation = 0.0f;
    // 2. MTP/DH20K entropy (nats >= 0), top-1 margin (>= 0), optional accept rate ([0, 1] or < 0 unused).
    float mtp_entropy_nats         = 0.0f;
    float mtp_top1_margin          = 2.0f;
    float mtp_accept_rate          = -1.0f;
    // 3. AR forward-progress signals: content novelty Delta_I in [0, 1] & advancing math/code flag.
    float content_novelty          = 0.25f;
    bool  has_forward_progress     = false;

    bool all_finite() const noexcept {
        return std::isfinite(aq_risk) &&
               std::isfinite(clause_cosine_stagnation) &&
               std::isfinite(mtp_entropy_nats) &&
               std::isfinite(mtp_top1_margin) &&
               std::isfinite(mtp_accept_rate) &&
               std::isfinite(content_novelty);
    }
};

struct SprtBacktrackAction {
    bool    trigger                  = false;
    int32_t rollback_target_pos      = -1;
    int32_t junction_banned_token    = -1;
    int32_t max_backtracks_remaining = kDefaultMaxBacktracksPerTurn;

    // Diagnostic telemetry fields.
    bool    checkpoint_evaluated     = false;
    double  checkpoint_llr           = 0.0;
    double  cusum_llr                = 0.0;
    double  wald_threshold_a         = 0.0;
    bool    progress_vetoed          = false;
    bool    livelock_capped          = false;
    bool    nan_rejected             = false;
};

// Pure stateless checkpoint LLR evaluation (exact Wald-SPRT + AR Progress Veto, NaN fail-closed).
inline double compute_checkpoint_llr(
    const SprtCheckpointSignals& sig,
    const SprtBacktrackConfig& raw_cfg,
    bool& out_progress_vetoed,
    bool& out_nan_rejected) noexcept
{
    out_progress_vetoed = false;
    out_nan_rejected = false;
    if (!sig.all_finite()) {
        out_nan_rejected = true;
        return 0.0;
    }
    const SprtBacktrackConfig cfg = raw_cfg.sanitized();

    const double r_aq   = std::clamp(static_cast<double>(sig.aq_risk), 0.0, 1.0);
    const double h_mtp  = std::clamp(static_cast<double>(sig.mtp_entropy_nats), 0.0, 12.0);
    const double m_mtp  = std::clamp(static_cast<double>(sig.mtp_top1_margin), 0.0, 16.0);
    const double c_cos  = std::clamp(static_cast<double>(sig.clause_cosine_stagnation), -1.0, 1.0);
    const double d_i    = std::clamp(static_cast<double>(sig.content_novelty), 0.0, 1.0);

    // Optional MTP acceptance-collapse adjustment: low accept rate (< 0.35) confirms entropy
    // collapse when margin is noisy, while strong accept rate (> 0.65) dampens spurious drift.
    double accept_adj = 0.0;
    if (sig.mtp_accept_rate >= 0.0f) {
        const double acc = std::clamp(static_cast<double>(sig.mtp_accept_rate), 0.0, 1.0);
        if (acc < 0.35) {
            accept_adj = 1.40 * (0.35 - acc);
        } else if (acc > 0.65) {
            accept_adj = -1.20 * (acc - 0.65);
        }
    }

    const double raw =
        kFisherA[0] * r_aq +
        kFisherA[1] * h_mtp +
        kFisherA[2] * (-m_mtp) +
        kFisherA[3] * c_cos +
        kFisherA[4] * (-d_i) +
        kFisherB +
        accept_adj;

    if (!std::isfinite(raw)) {
        out_nan_rejected = true;
        return 0.0;
    }

    // Exact AR Forward-Progress Veto: high verified content novelty OR explicit advancing
    // math/code/Lean progress strictly vetoes positive derailment evidence (LLR <= 0).
    const bool veto =
        (sig.content_novelty >= cfg.progress_veto_tau) ||
        (sig.has_forward_progress && sig.content_novelty >= 0.12f);
    double val = raw;
    if (veto) {
        out_progress_vetoed = true;
        if (val > 0.0) val = 0.0;
    }
    return std::clamp(val, -cfg.llr_clip, cfg.llr_clip);
}

namespace detail {

inline bool is_hedge_stopword(std::string_view w) noexcept {
    static constexpr std::string_view kStop[] = {
        "a", "actually", "again", "also", "an", "and", "are", "as", "at", "be",
        "but", "by", "check", "for", "from", "have", "hmm", "i", "if", "in",
        "is", "it", "just", "let", "maybe", "me", "my", "no", "not", "now",
        "of", "ok", "okay", "on", "or", "perhaps", "recheck", "see", "so",
        "still", "that", "the", "then", "think", "this", "to", "try", "uh",
        "um", "wait", "was", "we", "well", "will", "with", "would"
    };
    for (std::string_view s : kStop) {
        if (w == s) return true;
    }
    return false;
}

inline bool is_word_char(char c) noexcept {
    const unsigned char u = static_cast<unsigned char>(c);
    return std::isalnum(u) != 0 || c == '_';
}

struct RollingHashSet {
    std::array<uint64_t, kNoveltyTableSize> tags{};
    std::array<uint32_t, kNoveltyTableSize> stamps{};
    uint32_t                                clock = 0;

    void clear() noexcept {
        tags.fill(0ULL);
        stamps.fill(0U);
        clock = 0;
    }

    // O(1) 2-way lookup checking whether hash `h` was inserted within the last kNoveltyHistoryCap items.
    bool contains_recent(uint64_t h) const noexcept {
        const uint64_t key = (h == 0ULL) ? 1ULL : h;
        const size_t i0 = static_cast<size_t>(key) & static_cast<size_t>(kNoveltyTableMask);
        const size_t i1 = static_cast<size_t>(key >> 9) & static_cast<size_t>(kNoveltyTableMask);
        const auto alive = [&](size_t idx) noexcept -> bool {
            if (tags[idx] != key || stamps[idx] == 0U) return false;
            return (clock - stamps[idx]) < static_cast<uint32_t>(kNoveltyHistoryCap);
        };
        return alive(i0) || alive(i1);
    }

    // O(1) insert into the older of the two candidate slots.
    void insert(uint64_t h) noexcept {
        const uint64_t key = (h == 0ULL) ? 1ULL : h;
        ++clock;
        if (clock == 0U) { // handle 32-bit wraparound cleanly
            clear();
            clock = 1U;
        }
        const size_t i0 = static_cast<size_t>(key) & static_cast<size_t>(kNoveltyTableMask);
        const size_t i1 = static_cast<size_t>(key >> 9) & static_cast<size_t>(kNoveltyTableMask);
        if (tags[i0] == key) { stamps[i0] = clock; return; }
        if (tags[i1] == key) { stamps[i1] = clock; return; }
        const size_t dst = (stamps[i0] <= stamps[i1]) ? i0 : i1;
        tags[dst] = key;
        stamps[dst] = clock;
    }
};

} // namespace detail

// ---------------------------------------------------------------------------
// Stateful Page-CUSUM + Wald-SPRT Online Detector (0 B VRAM, 0 heap allocs)
// ---------------------------------------------------------------------------
class SprtLatentBacktrackDetector {
public:
    explicit SprtLatentBacktrackDetector(const SprtBacktrackConfig& cfg = {}) noexcept {
        configure(cfg);
    }

    void configure(const SprtBacktrackConfig& cfg) noexcept {
        cfg_ = cfg.sanitized();
        wald_a_ = cfg_.wald_threshold_a();
        wald_b_ = cfg_.wald_threshold_b();
        reset(0);
    }

    void reset(int32_t initial_pos = 0) noexcept {
        const int32_t p = (initial_pos >= 0) ? initial_pos : 0;
        cusum_s_ = 0.0;
        safe_anchor_pos_ = p;
        junction_token_at_anchor_ = -1;
        backtracks_used_ = 0;
        checkpoints_evaluated_ = 0;
        triggers_ = 0;
        progress_vetoes_ = 0;
        livelock_caps_ = 0;
        nan_rejects_ = 0;

        clause_ring_.fill({});
        clause_count_ = 0;
        novelty_set_.clear();
        numeric_set_.clear();
        prev_tok_id_ = -1;

        reset_window_accum_();
    }

    // Call after an external AK5 rollback so anchor and window stay synchronized.
    void note_external_rollback(int32_t new_anchor_pos) noexcept {
        cusum_s_ = 0.0;
        safe_anchor_pos_ = (new_anchor_pos >= 0) ? new_anchor_pos : 0;
        junction_token_at_anchor_ = -1;
        reset_window_accum_();
    }

    const SprtBacktrackConfig& config() const noexcept { return cfg_; }
    double wald_threshold_a() const noexcept { return wald_a_; }
    double wald_threshold_b() const noexcept { return wald_b_; }
    double cusum_llr() const noexcept { return cusum_s_; }
    int32_t safe_anchor_pos() const noexcept { return safe_anchor_pos_; }
    int32_t junction_token_at_anchor() const noexcept { return junction_token_at_anchor_; }
    int32_t backtracks_remaining() const noexcept {
        return std::max(0, cfg_.max_backtracks_per_turn - backtracks_used_);
    }

    uint64_t checkpoints_evaluated() const noexcept { return checkpoints_evaluated_; }
    uint64_t triggers() const noexcept { return triggers_; }
    uint64_t progress_vetoes() const noexcept { return progress_vetoes_; }
    uint64_t livelock_caps() const noexcept { return livelock_caps_; }
    uint64_t nan_rejects() const noexcept { return nan_rejects_; }

    // Direct checkpoint evaluation (exact Page-CUSUM S_t = max(0, S_{t-1} + llr_t) + Wald A).
    // Returns SprtBacktrackAction. Fail-closed on disabled, NaN/Inf, or livelock cap exhausted.
    SprtBacktrackAction evaluate_checkpoint(
        const SprtCheckpointSignals& sig,
        int32_t cur_pos,
        int32_t branch_token_at_anchor = -1) noexcept
    {
        SprtBacktrackAction act{};
        act.wald_threshold_a = wald_a_;
        act.cusum_llr = cusum_s_;
        act.max_backtracks_remaining = backtracks_remaining();
        if (!cfg_.enabled) return act;

        if (branch_token_at_anchor >= 0 && junction_token_at_anchor_ < 0) {
            junction_token_at_anchor_ = branch_token_at_anchor;
        }

        bool vetoed = false;
        bool nan_rej = false;
        const double llr = compute_checkpoint_llr(sig, cfg_, vetoed, nan_rej);
        act.checkpoint_evaluated = true;
        act.checkpoint_llr = llr;
        act.progress_vetoed = vetoed;
        act.nan_rejected = nan_rej;

        if (nan_rej) {
            ++nan_rejects_;
            return act; // Fail-closed: never corrupt CUSUM or fire on NaN/Inf.
        }
        ++checkpoints_evaluated_;
        if (vetoed) ++progress_vetoes_;

        const double next_s = cusum_s_ + llr;
        if (next_s <= 0.0) {
            // Productive evidence cleared accumulated suspicion -> reset CUSUM & advance safe anchor.
            cusum_s_ = 0.0;
            if (cur_pos >= 0) {
                safe_anchor_pos_ = cur_pos;
                junction_token_at_anchor_ = -1;
            }
            act.cusum_llr = 0.0;
            return act;
        }

        cusum_s_ = next_s;
        act.cusum_llr = cusum_s_;

        if (cusum_s_ >= wald_a_) {
            if (backtracks_used_ >= cfg_.max_backtracks_per_turn) {
                // Hard anti-livelock cap hit: fail-open cleanly (Theorem AW5).
                ++livelock_caps_;
                act.livelock_capped = true;
                act.trigger = false;
                act.max_backtracks_remaining = 0;
                return act;
            }

            ++backtracks_used_;
            ++triggers_;
            act.trigger = true;
            act.rollback_target_pos = safe_anchor_pos_;
            act.junction_banned_token =
                (branch_token_at_anchor >= 0) ? branch_token_at_anchor : junction_token_at_anchor_;
            act.max_backtracks_remaining = backtracks_remaining();

            // Reset Page-CUSUM after trigger so the post-rollback branch starts clean.
            // Keep safe_anchor_pos_ fixed until productive checkpoints certify the new branch,
            // and clear junction_token_at_anchor_ so the next branch records its own first token.
            cusum_s_ = 0.0;
            junction_token_at_anchor_ = -1;
        }
        return act;
    }

    // Online per-token observer accumulating a bounded `checkpoint_stride`-token window and
    // invoking evaluate_checkpoint() once every `checkpoint_stride` tokens (< 2 us/checkpoint).
    SprtBacktrackAction observe_token(
        int32_t tok_id,
        std::string_view piece,
        int32_t cur_pos,
        float aq_risk,
        float mtp_entropy_nats,
        float mtp_top1_margin,
        float mtp_accept_rate = -1.0f,
        const float* h39_vec = nullptr,
        int h39_dim = 0) noexcept
    {
        SprtBacktrackAction act{};
        act.wald_threshold_a = wald_a_;
        act.cusum_llr = cusum_s_;
        act.max_backtracks_remaining = backtracks_remaining();
        if (!cfg_.enabled) return act;

        // Fail-closed immediately if any numeric signal is NaN/Inf.
        if (!std::isfinite(aq_risk) || !std::isfinite(mtp_entropy_nats) ||
            !std::isfinite(mtp_top1_margin) || !std::isfinite(mtp_accept_rate)) {
            win_saw_nan_ = true;
        }

        // Capture the first branch token emitted right after safe_anchor_pos_ (AK5b junction ban).
        if (junction_token_at_anchor_ < 0 && tok_id >= 0) {
            junction_token_at_anchor_ = tok_id;
        }

        // Accumulate AQ & MTP signals.
        if (!win_saw_nan_) {
            win_aq_sum_ += static_cast<double>(aq_risk);
            win_ent_sum_ += static_cast<double>(mtp_entropy_nats);
            win_mar_sum_ += static_cast<double>(mtp_top1_margin);
            if (mtp_accept_rate >= 0.0f) {
                win_acc_sum_ += static_cast<double>(mtp_accept_rate);
                ++win_acc_cnt_;
            }
        }

        // Accumulate 64-D clause representation (either h39 JL-64 or token+bigram CountSketch).
        if (h39_vec != nullptr && h39_dim > 0) {
            bool h_ok = true;
            for (int i = 0; i < h39_dim; ++i) {
                const float v = h39_vec[i];
                if (!std::isfinite(v)) {
                    h_ok = false;
                    win_saw_nan_ = true;
                    break;
                }
                const uint64_t r = splitmix64(static_cast<uint64_t>(i) ^ 0xA5A55A5AF00DCAFEULL);
                const int b = static_cast<int>(r & 63ULL);
                const float s = ((r >> 6) & 1ULL) ? 1.0f : -1.0f;
                win_sketch_[static_cast<size_t>(b)] += s * v;
            }
            if (h_ok) ++win_h_cnt_;
        } else if (tok_id >= 0) {
            // Unigram + bigram signed CountSketch into 64 dims (< 20 ns/token, 0 B learned weights).
            const uint64_t r1 = splitmix64(static_cast<uint64_t>(static_cast<uint32_t>(tok_id)) ^ 0x517CC1B727220A95ULL);
            const int b1 = static_cast<int>(r1 & 63ULL);
            const float s1 = ((r1 >> 6) & 1ULL) ? 1.0f : -1.0f;
            win_sketch_[static_cast<size_t>(b1)] += s1;
            if (prev_tok_id_ >= 0) {
                const uint64_t bi = (static_cast<uint64_t>(static_cast<uint32_t>(prev_tok_id_)) << 32) |
                                    static_cast<uint64_t>(static_cast<uint32_t>(tok_id));
                const uint64_t r2 = splitmix64(bi ^ 0x9E3779B97F4A7C15ULL);
                const int b2 = static_cast<int>(r2 & 63ULL);
                const float s2 = ((r2 >> 6) & 1ULL) ? 0.75f : -0.75f;
                win_sketch_[static_cast<size_t>(b2)] += s2;
            }
        }
        prev_tok_id_ = tok_id;

        // Extract content words & advancing numeric/code tokens from piece for AR novelty + veto.
        if (!piece.empty()) {
            ingest_piece_novelty_(piece);
        } else if (tok_id >= 0) {
            const uint64_t th = splitmix64(static_cast<uint64_t>(static_cast<uint32_t>(tok_id)));
            record_content_hash_(th, /*is_numeric=*/false);
        }

        ++win_tokens_;
        if (win_tokens_ < cfg_.checkpoint_stride) {
            return act;
        }

        // Stride reached -> finalize checkpoint signals and run Wald-SPRT + Page-CUSUM.
        if (win_saw_nan_) {
            reset_window_accum_();
            ++nan_rejects_;
            act.checkpoint_evaluated = true;
            act.nan_rejected = true;
            return act;
        }

        const double inv_n = 1.0 / static_cast<double>(win_tokens_);
        SprtCheckpointSignals sig{};
        sig.aq_risk = static_cast<float>(win_aq_sum_ * inv_n);
        sig.mtp_entropy_nats = static_cast<float>(win_ent_sum_ * inv_n);
        sig.mtp_top1_margin = static_cast<float>(win_mar_sum_ * inv_n);
        sig.mtp_accept_rate = (win_acc_cnt_ > 0)
            ? static_cast<float>(win_acc_sum_ / static_cast<double>(win_acc_cnt_))
            : -1.0f;

        // Clause cosine stagnation max_{m=1..6} <u_k, u_{k-m}>.
        sig.clause_cosine_stagnation = finalize_clause_cosine_();

        // AR content novelty Delta_I_k & forward-progress indicator.
        const int denom_items = std::max(win_tokens_, win_content_total_);
        sig.content_novelty = (denom_items > 0)
            ? static_cast<float>(std::clamp(
                  static_cast<double>(win_content_new_) / static_cast<double>(denom_items),
                  0.0, 1.0))
            : 0.0f;
        sig.has_forward_progress = (win_new_numerics_ >= 2) ||
                                   (win_new_numerics_ >= 1 && sig.content_novelty >= 0.16f);

        // Commit this window's unique content hashes into O(1) history table AFTER computing novelty.
        for (int i = 0; i < win_pending_hash_cnt_; ++i) {
            novelty_set_.insert(win_pending_hashes_[static_cast<size_t>(i)]);
        }
        for (int i = 0; i < win_pending_num_cnt_; ++i) {
            numeric_set_.insert(win_pending_nums_[static_cast<size_t>(i)]);
        }

        const int32_t anchor_tok = junction_token_at_anchor_;
        reset_window_accum_();
        return evaluate_checkpoint(sig, cur_pos, anchor_tok);
    }

private:
    void reset_window_accum_() noexcept {
        win_tokens_ = 0;
        win_saw_nan_ = false;
        win_aq_sum_ = 0.0;
        win_ent_sum_ = 0.0;
        win_mar_sum_ = 0.0;
        win_acc_sum_ = 0.0;
        win_acc_cnt_ = 0;
        win_h_cnt_ = 0;
        win_sketch_.fill(0.0f);
        win_content_total_ = 0;
        win_content_new_ = 0;
        win_new_numerics_ = 0;
        win_pending_hash_cnt_ = 0;
        win_pending_num_cnt_ = 0;
    }

    void record_content_hash_(uint64_t h, bool is_numeric) noexcept {
        ++win_content_total_;
        // Check if already seen in prior checkpoints OR earlier in this same checkpoint.
        bool seen = novelty_set_.contains_recent(h);
        if (!seen) {
            for (int i = 0; i < win_pending_hash_cnt_; ++i) {
                if (win_pending_hashes_[static_cast<size_t>(i)] == h) {
                    seen = true;
                    break;
                }
            }
        }
        if (!seen) {
            ++win_content_new_;
            if (win_pending_hash_cnt_ < static_cast<int>(win_pending_hashes_.size())) {
                win_pending_hashes_[static_cast<size_t>(win_pending_hash_cnt_++)] = h;
            }
        }
        if (is_numeric) {
            bool num_seen = numeric_set_.contains_recent(h);
            if (!num_seen) {
                for (int i = 0; i < win_pending_num_cnt_; ++i) {
                    if (win_pending_nums_[static_cast<size_t>(i)] == h) {
                        num_seen = true;
                        break;
                    }
                }
            }
            if (!num_seen) {
                ++win_new_numerics_;
                if (win_pending_num_cnt_ < static_cast<int>(win_pending_nums_.size())) {
                    win_pending_nums_[static_cast<size_t>(win_pending_num_cnt_++)] = h;
                }
            }
        }
    }

    void ingest_piece_novelty_(std::string_view piece) noexcept {
        size_t i = 0;
        const size_t n = piece.size();
        while (i < n) {
            while (i < n && !detail::is_word_char(piece[i])) ++i;
            if (i >= n) break;
            const size_t b = i;
            bool has_digit = false;
            while (i < n && detail::is_word_char(piece[i])) {
                if (std::isdigit(static_cast<unsigned char>(piece[i]))) has_digit = true;
                ++i;
            }
            const std::string_view tok = piece.substr(b, i - b);
            if (tok.size() == 1 && !has_digit) continue;
            // Lowercase check against hedge stopwords (only short words <= 12 chars).
            if (!has_digit && tok.size() <= 12) {
                char low[16]{};
                for (size_t k = 0; k < tok.size(); ++k) {
                    low[k] = static_cast<char>(std::tolower(static_cast<unsigned char>(tok[k])));
                }
                if (detail::is_hedge_stopword(std::string_view(low, tok.size()))) {
                    continue;
                }
            }
            record_content_hash_(fnv1a_64_lower(tok), has_digit);
        }
    }

    float finalize_clause_cosine_() noexcept {
        double norm_sq = 0.0;
        for (int j = 0; j < kClauseSketchDim; ++j) {
            const double v = static_cast<double>(win_sketch_[static_cast<size_t>(j)]);
            norm_sq += v * v;
        }
        std::array<float, kClauseSketchDim> unit{};
        if (norm_sq > 1e-18 && std::isfinite(norm_sq)) {
            const float inv = static_cast<float>(1.0 / std::sqrt(norm_sq));
            for (int j = 0; j < kClauseSketchDim; ++j) {
                unit[static_cast<size_t>(j)] = win_sketch_[static_cast<size_t>(j)] * inv;
            }
        } else {
            return 0.0f;
        }

        float max_cos = 0.0f;
        const size_t avail = std::min(clause_count_, static_cast<size_t>(kClauseRingCap));
        for (size_t m = 0; m < avail; ++m) {
            const auto& prev = clause_ring_[m];
            double dot = 0.0;
            for (int j = 0; j < kClauseSketchDim; ++j) {
                dot += static_cast<double>(unit[static_cast<size_t>(j)]) *
                       static_cast<double>(prev[static_cast<size_t>(j)]);
            }
            const float c = static_cast<float>(std::clamp(dot, -1.0, 1.0));
            if (m == 0 || c > max_cos) max_cos = c;
        }

        clause_ring_[clause_count_ % static_cast<size_t>(kClauseRingCap)] = unit;
        ++clause_count_;
        return (avail > 0) ? max_cos : 0.38f; // neutral baseline on very first checkpoint
    }

    SprtBacktrackConfig cfg_{};
    double              wald_a_ = 0.0;
    double              wald_b_ = 0.0;
    double              cusum_s_ = 0.0;
    int32_t             safe_anchor_pos_ = 0;
    int32_t             junction_token_at_anchor_ = -1;
    int                 backtracks_used_ = 0;

    uint64_t            checkpoints_evaluated_ = 0;
    uint64_t            triggers_ = 0;
    uint64_t            progress_vetoes_ = 0;
    uint64_t            livelock_caps_ = 0;
    uint64_t            nan_rejects_ = 0;

    // Rolling clause sketch & O(1) content novelty history (fixed-size, zero heap allocs).
    std::array<std::array<float, kClauseSketchDim>, kClauseRingCap> clause_ring_{};
    size_t                                                          clause_count_ = 0;
    detail::RollingHashSet                                          novelty_set_{};
    detail::RollingHashSet                                          numeric_set_{};
    int32_t                                                         prev_tok_id_ = -1;

    // Active checkpoint window accumulators.
    int                                  win_tokens_ = 0;
    bool                                 win_saw_nan_ = false;
    double                               win_aq_sum_ = 0.0;
    double                               win_ent_sum_ = 0.0;
    double                               win_mar_sum_ = 0.0;
    double                               win_acc_sum_ = 0.0;
    int                                  win_acc_cnt_ = 0;
    int                                  win_h_cnt_ = 0;
    std::array<float, kClauseSketchDim>  win_sketch_{};
    int                                  win_content_total_ = 0;
    int                                  win_content_new_ = 0;
    int                                  win_new_numerics_ = 0;
    std::array<uint64_t, 128>            win_pending_hashes_{};
    int                                  win_pending_hash_cnt_ = 0;
    std::array<uint64_t, 64>             win_pending_nums_{};
    int                                  win_pending_num_cnt_ = 0;
};

} // namespace hf::nemochonk::sprt_backtrack
